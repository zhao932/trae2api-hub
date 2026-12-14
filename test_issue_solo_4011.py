# -*- coding: utf-8 -*-
"""SOLO 4011 rate-limit rotation regressions.

Context
-------
The v1.11.0 "rate-limit 4011 handling" fix mapped Trae's 4011 to HTTP 429 and
cooled the offending account for 60s. That fix was correct but only covered
half the transports: the SOLO path (every CN model such as DeepSeek-V4.1-Flash,
MiMo-V2.6-Flash and GLM-5.3-Flash) picked its account with

    POOL.pick(realm="cn", session_key=session_key)

which (a) never passed the model, so ready(model=...) skipped model-level
cooldowns, (b) had no exclude/rotation loop, so a 4011 ended the whole client
request instead of trying the next account, and (c) never took an inflight
slot, so max_inflight was dead code for SOLO.

The visible symptom was a cooled account being picked again one second later:

    16:11:02 account 34716364 cooled 60s after Trae 4011 (rate limited)
    16:11:03 account 34716364 cooled 60s after Trae 4011 (rate limited)

These tests pin the fixed behaviour so a future upgrade cannot silently
regress it again.

Run with: python -m unittest test_issue_solo_4011
"""
import io
import json
import tempfile
import threading
import time
import unittest
from email.message import Message
from http.server import ThreadingHTTPServer
import http.client
from unittest import mock

import trae_accounts as A
import trae_proxy as P


MODEL = "GLM-5.3"
SOLO_KEY = "glm-5.3"
MESSAGES = [{"role": "user", "content": "hi"}]


def solo_frames(*objects):
    return b"".join(("data: " + json.dumps(obj) + "\n\n").encode()
                    for obj in objects)


RATE_LIMIT_FRAME = solo_frames({"code": 4011, "message": "fixture rate limit"})
SUCCESS_FRAME = solo_frames({"response": "fixture reply",
                              "finish_reason": "stop",
                              "prompt_tokens": 3, "completion_tokens": 2,
                              "total_tokens": 5})


def mk_account(uid, realm="cn", enabled=True):
    """Build a real Account object backed by a temporary directory."""
    directory = tempfile.mkdtemp(prefix="solo-4011-")
    account = A.Account({
        "uid": uid,
        "realm": realm,
        "token": "fixture-token",
        "refresh_token": "fixture-refresh",
        "enabled": enabled,
        "extra": {"device_id": "fixture-device",
                  "machine_id": "fixture-machine"},
    }, directory=directory)
    return account


class SoloRotateFixture(unittest.TestCase):
    """Drive the real Handler SOLO path against a scripted upstream."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="solo-4011-pool-")
        self.accounts = [mk_account("acc-a", realm="cn"),
                         mk_account("acc-b", realm="cn")]
        for account in self.accounts:
            account.directory = self.dir
        self.pool = A.AccountPool(self.dir)
        self.pool.load()
        for account in self.accounts:
            self.pool.add(account)

        self.upstreams = []
        self.attempts = []

        def fake_open(account, body, timeout):
            self.attempts.append(account.uid)
            frame = self.next_frame()
            response = io.BytesIO(frame)
            self.upstreams.append(response)
            return response

        patches = [
            mock.patch.object(P, "POOL", self.pool),
            mock.patch.object(P, "_open_solo_chat", side_effect=fake_open),
            mock.patch.object(P, "record_usage"),
            mock.patch.object(P, "record_error"),
            mock.patch.object(P, "log"),
            mock.patch.object(P, "ACCOUNTS_DIR", self.dir),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def next_frame(self):
        """Scripted upstream frames; the last one repeats."""
        if not self.upstreams:
            self.script = getattr(self, "script", [RATE_LIMIT_FRAME])
        index = min(len(self.attempts) - 1, len(self.script) - 1)
        return self.script[index]

    def handler(self, payload=None, path="/v1/chat/completions"):
        handler = P.Handler.__new__(P.Handler)
        handler.path = path
        handler.headers = Message()
        handler.payload = payload or {"model": MODEL, "messages": MESSAGES,
                                      "stream": False}
        handler.frames = []
        handler.result = None
        handler.status = None
        handler.ended = False
        handler.close_connection = False
        handler._authorized = lambda: True
        handler._payload_or_error = lambda **kwargs: handler.payload
        handler._effective_realm = lambda *args: "cn"
        handler._model_precheck = lambda *args, **kwargs: None
        handler._json = lambda status, obj: (setattr(handler, "status", status),
                                             setattr(handler, "result", obj),
                                             setattr(handler, "ended", True))[-1]
        handler._sse_begin = lambda: setattr(handler, "status", 200)
        handler._sse_write = lambda frame: handler.frames.append(frame)
        handler._sse_end = lambda: setattr(handler, "ended", True)
        return handler


class RateLimitRotatesToNextAccount(SoloRotateFixture):
    """A 4011 on one account must rotate to the next ready account."""

    def test_second_account_serves_the_request(self):
        self.script = [RATE_LIMIT_FRAME, SUCCESS_FRAME]
        handler = self.handler()
        handler._handle_agent_solo(handler.payload)

        self.assertEqual(self.attempts, ["acc-a", "acc-b"])
        self.assertEqual(handler.status, 200, handler.result)
        self.assertEqual(handler.result["choices"][0]["message"]["content"],
                         "fixture reply")

    def test_rate_limited_account_is_cooled_and_not_retried(self):
        self.script = [RATE_LIMIT_FRAME, SUCCESS_FRAME]
        handler = self.handler()
        handler._handle_agent_solo(handler.payload)

        first = self.pool.get("acc-a")
        self.assertEqual(first.last_error, "Trae 4011: rate limited")
        self.assertGreater(first.cooldown_until, time.time())
        # The rate limit is model-scoped: it must also land in model_cooldowns
        # so ready(model=...) can exclude this account for that model.
        self.assertIn(SOLO_KEY, first.model_cooldowns)

    def test_exhausted_rotation_reports_the_business_code(self):
        # Every account refuses with 4011.
        self.script = [RATE_LIMIT_FRAME]
        handler = self.handler()
        handler._handle_agent_solo(handler.payload)

        self.assertEqual(len(self.attempts), 2)
        self.assertEqual(handler.status, 429, handler.result)
        error = handler.result["error"]
        self.assertEqual((error["code"], error["type"]),
                         (4011, "rate_limited"))

    def test_no_usable_account_is_still_503(self):
        for account in self.accounts:
            account.enabled = False
        handler = self.handler()
        handler._handle_agent_solo(handler.payload)

        self.assertEqual(handler.status, 503, handler.result)
        self.assertEqual(self.attempts, [])


class ModelCooldownIsHonoured(SoloRotateFixture):
    """A model-level cooldown must keep an account out of that model's pool."""

    def test_account_cooling_a_model_is_not_usable_for_that_model(self):
        account = self.pool.get("acc-a")
        account.note_error("Trae 4011: rate limited", code=4011,
                           model=SOLO_KEY, cooldown=60)

        self.assertFalse(account.ready(model=SOLO_KEY))

    def test_picker_excludes_accounts_cooling_for_the_model(self):
        account = self.pool.get("acc-a")
        account.note_error("Trae 4011: rate limited", code=4011,
                           model=SOLO_KEY, cooldown=60)

        picked, occupied = P._pick_and_occupy_for_solo("cn", model=SOLO_KEY)
        self.assertIsNotNone(picked)
        self.assertNotEqual(picked.uid, "acc-a")
        if occupied:
            picked.release_inflight()


class InflightSlotIsTaken(SoloRotateFixture):
    """SOLO must respect max_inflight; it used to take no slot at all."""

    def test_slot_is_released_after_the_request(self):
        self.script = [SUCCESS_FRAME]
        handler = self.handler()
        handler._handle_agent_solo(handler.payload)

        for account in self.pool.accounts:
            self.assertEqual(account.inflight, 0)

    def test_slot_is_released_after_a_rate_limit_rotation(self):
        self.script = [RATE_LIMIT_FRAME, SUCCESS_FRAME]
        handler = self.handler()
        handler._handle_agent_solo(handler.payload)

        for account in self.pool.accounts:
            self.assertEqual(account.inflight, 0)

    def test_slot_is_released_when_the_request_fails(self):
        def boom(account, body, timeout):
            self.attempts.append(account.uid)
            raise RuntimeError("fixture upstream failure")

        with mock.patch.object(P, "_open_solo_chat", side_effect=boom):
            handler = self.handler()
            handler._handle_agent_solo(handler.payload)

        self.assertEqual(handler.status, 502, handler.result)
        for account in self.pool.accounts:
            self.assertEqual(account.inflight, 0)

    def test_concurrent_requests_do_not_share_one_account(self):
        # Selecting and then occupying left a window where two concurrent
        # requests both picked the same account and both hit the same upstream
        # rate limit (two 4011 rows for one account in the same second).
        for account in self.accounts:
            account.enabled = account.uid == "acc-a"
        picked = []
        held = []
        barrier = threading.Barrier(4)
        release = threading.Event()

        def worker():
            barrier.wait()
            account, occupied = P._pick_and_occupy_for_solo(
                "cn", model=SOLO_KEY)
            if account is not None:
                picked.append(account.uid)
                if occupied:
                    # Hold the slot until every worker finished: releasing it
                    # immediately would let the next thread pick the same
                    # account again and hide the race the test is about.
                    held.append(account)
                    release.wait(2)
                    account.release_inflight()

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for thread in threads:
            thread.start()
        # Give the workers time to pick; they block on `release` afterwards.
        deadline = time.monotonic() + 2
        while len(picked) < 4 and time.monotonic() < deadline:
            time.sleep(0.01)
        release.set()
        for thread in threads:
            thread.join()

        # max_inflight is 2, so at most two requests may hold the account.
        self.assertEqual(len(picked), self.pool.max_inflight)
        self.assertEqual(len(held), self.pool.max_inflight)

    def test_pick_and_occupy_never_exceeds_max_inflight(self):
        for account in self.accounts:
            account.enabled = account.uid == "acc-a"
        held = []
        for _ in range(4):
            account, occupied = P._pick_and_occupy_for_solo(
                "cn", model=SOLO_KEY)
            if account is not None and occupied:
                held.append(account)
        self.assertEqual(len(held), self.pool.max_inflight)
        for account in held:
            account.release_inflight()


class ErrorRowsAreAttributedToTheAccount(SoloRotateFixture):
    """Failed SOLO requests must name the account they hit.

    The SOLO failure paths called record_error() without `account=`, so every
    4011 row landed in the usage log with an empty account. The panel then
    could not attribute the failure to an account and the per-account traffic
    view showed "unattributed" instead.
    """

    def setUp(self):
        super().setUp()
        self.errors = []
        P.record_error = lambda model, status, message, **kwargs: \
            self.errors.append(dict(kwargs, model=model, status=status,
                                    message=message))

    def test_rate_limit_error_row_carries_the_account(self):
        self.script = [RATE_LIMIT_FRAME, SUCCESS_FRAME]
        handler = self.handler()
        handler._handle_agent_solo(handler.payload)

        self.assertTrue(self.errors)
        for row in self.errors:
            self.assertEqual(row.get("account"), self.attempts[0])

    def test_transport_failure_row_carries_the_account(self):
        def boom(account, body, timeout):
            self.attempts.append(account.uid)
            raise RuntimeError("fixture upstream failure")

        with mock.patch.object(P, "_open_solo_chat", side_effect=boom):
            handler = self.handler()
            handler._handle_agent_solo(handler.payload)

        self.assertTrue(self.errors)
        self.assertEqual(self.errors[0].get("account"), self.attempts[0])


class NoteErrorSemantics(unittest.TestCase):
    """note_error must treat 4011 as a model-scoped limit."""

    def setUp(self):
        self.directory = tempfile.mkdtemp(prefix="solo-4011-note-")
        self.account = mk_account("acc-note")
        self.account.directory = self.directory

    def test_4011_writes_model_and_account_cooldown(self):
        now = time.time()
        self.account.note_error("Trae 4011: rate limited", code=4011,
                                model=SOLO_KEY, cooldown=60, persist=False)
        # Model-scoped: ready(model=...) must exclude this account.
        self.assertGreater(self.account.model_cooldowns[SOLO_KEY], now)
        # Account-scoped as well: upstream rate limits are shared per account,
        # and this is what stops the pool from reusing the account when the
        # model name is unknown to the caller.
        self.assertGreater(self.account.cooldown_until, now)

    def test_4011_does_not_touch_the_breaker(self):
        self.account.note_error("Trae 4011: rate limited", code=4011,
                                model=SOLO_KEY, cooldown=60, persist=False)
        self.assertEqual(self.account.breaker_until, 0)

    def test_4011_without_a_model_still_cools_the_account(self):
        now = time.time()
        self.account.note_error("Trae 4011: rate limited", code=4011,
                                cooldown=60, persist=False)
        self.assertGreater(self.account.cooldown_until, now)
        self.assertEqual(self.account.model_cooldowns, {})


if __name__ == "__main__":
    unittest.main()
