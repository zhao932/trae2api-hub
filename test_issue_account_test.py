# -*- coding: utf-8 -*-
"""Account test endpoint: success clears stale errors; failures stay observational."""
import io
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import trae_proxy as P


def make_account(directory, realm="cn", last_error=""):
    return P.trae_accounts.Account({
        "uid": "fixture-account",
        "realm": realm,
        "token": "fixture-token",
        "last_error": last_error,
        "last_error_at": 1 if last_error else 0,
    }, directory=directory)


def solo_ok():
    return {"content": "hi", "reasoning": "", "tool_calls": [],
            "finish_reason": "stop", "usage": {"total_tokens": 1}}


class AccountTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_cn_default_uses_solo_and_clears_stale_error(self):
        account = make_account(self.tmp.name, last_error="envelope HTTP 400: trae 4023")
        with patch.object(P, "trae_solo_chat", return_value=solo_ok()) as solo:
            result = P.test_account_live(account)
        self.assertTrue(result["ok"])
        self.assertEqual(result["transport"], "solo")
        # The merged behaviour prefers a catalog model the SOLO router serves,
        # instead of the old hardcoded name that upstream could retire (#25).
        self.assertIsNotNone(P._routed_solo_key(result["model"]))
        self.assertEqual(account.last_error, "")
        solo.assert_called_once()

    def test_auto_maps_to_the_solo_default(self):
        account = make_account(self.tmp.name)
        with patch.object(P, "trae_solo_chat", return_value=solo_ok()) as solo:
            result = P.test_account_live(account, "auto")
        self.assertTrue(result["ok"])
        self.assertIsNotNone(P._routed_solo_key(result["model"]))
        self.assertEqual(result["transport"], "solo")
        solo.assert_called_once()

    def test_model_400_is_not_written_to_the_account(self):
        account = make_account(self.tmp.name)
        before = account.to_dict()
        error = HTTPError("https://fixture.invalid/", 400, "bad request", {},
                          io.BytesIO(b'{"code": 4023, "message": "model_unknown"}'))
        with patch.object(P, "open_upstream", side_effect=error):
            result = P.test_account_live(account, "no-such-model")
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], 400)
        self.assertEqual(account.to_dict(), before)

    def test_solo_failure_is_not_written_to_the_account(self):
        account = make_account(self.tmp.name)
        before = account.to_dict()
        with patch.object(P, "trae_solo_chat",
                          side_effect=P.SoloRequestError("bad request")):
            result = P.test_account_live(account)
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], 400)
        self.assertEqual(account.to_dict(), before)


if __name__ == "__main__":
    unittest.main()
