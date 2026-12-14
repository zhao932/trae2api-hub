# -*- coding: utf-8 -*-
"""The account test probe uses a real catalog model and the right transport."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import trae_proxy as P


class _Resp:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def close(self):
        pass


class ProbeModel(unittest.TestCase):
    def test_picks_the_first_available_catalog_model(self):
        rows = [("gone", {"available": False}), ("live-model", {})]
        with patch.object(P, "fetch_models", return_value=rows):
            self.assertEqual(P._probe_model_for_realm("cn"), "live-model")

    def test_falls_back_when_the_catalog_is_unusable(self):
        with patch.object(P, "fetch_models", side_effect=RuntimeError("no catalog")):
            self.assertEqual(P._probe_model_for_realm("cn"), "Doubao-1.5-pro")
            self.assertEqual(P._probe_model_for_realm("intl"), "gpt-4o")
        with patch.object(P, "fetch_models", return_value=[]):
            self.assertEqual(P._probe_model_for_realm("cn"), "Doubao-1.5-pro")


class AccountTestRoute(unittest.TestCase):
    def handler(self):
        handler = P.Handler.__new__(P.Handler)
        handler.key_entry = None
        handler.path = "/accounts/test"
        handler.result = None
        handler._json = lambda code, obj: setattr(handler, "result", (code, obj))
        handler._error = lambda code, message, err_type="server_error": \
            setattr(handler, "result", (code, {"error": message}))
        return handler

    def probe(self, realm, model, solo_result=None):
        calls = {}

        def opener(payload, **kwargs):
            calls["payload"] = payload
            calls["kwargs"] = kwargs
            return _Resp(), SimpleNamespace(uid="fixture", clear_error=lambda: None), b"{}"

        def solo(account, payload, **kwargs):
            calls["solo_payload"] = payload
            calls["solo_kwargs"] = kwargs
            return solo_result or {"content": "ok", "reasoning": "",
                                   "tool_calls": [], "finish_reason": "stop",
                                   "usage": {"total_tokens": 1}}

        account = SimpleNamespace(uid="fixture", realm=realm,
                                  clear_error=lambda: calls.setdefault("cleared", True),
                                  note_error=lambda *a, **k: calls.setdefault("noted", True))
        pool = SimpleNamespace(get=lambda uid: account)
        handler = self.handler()
        with patch.object(P, "POOL", pool), patch.object(P, "open_upstream", opener), \
                patch.object(P, "trae_solo_chat", solo), \
                patch.object(P, "aggregate_stream",
                             return_value={"choices": [{"message": {"content": "ok"}}]}), \
                patch.object(P, "acc_realm", lambda a: realm), \
                patch.object(P, "_probe_model_for_realm", return_value=model), \
                patch.object(P, "log"):
            handler._handle_accounts("/accounts/test", {"uid": "fixture"})
        # The merged route is `test_account_live`: CN models are dispatched through
        # the SOLO transport, intl models stay on raw chat.
        calls["prompt"] = "solo" if "solo_payload" in calls else "raw"
        return handler, calls

    def test_cn_solo_model_is_probed_through_solo(self):
        handler, calls = self.probe("cn", "Doubao-Seed-Code")
        self.assertEqual(calls["prompt"], "solo")
        self.assertEqual(calls["solo_payload"]["model"], "Doubao-Seed-Code")
        self.assertEqual(handler.result[0], 200)
        self.assertTrue(handler.result[1]["ok"])
        self.assertEqual(handler.result[1]["transport"], "solo")

    def test_intl_model_stays_on_the_raw_transport(self):
        handler, calls = self.probe("intl", "gemini-2.5-pro-latest")
        self.assertEqual(calls["prompt"], "raw")
        self.assertIsNone(calls["kwargs"].get("solo_model"))
        self.assertEqual(calls["kwargs"].get("target_realm"), "intl")
        self.assertEqual(handler.result[0], 200)
        self.assertEqual(handler.result[1]["transport"], "raw")

    def test_auto_model_is_replaced_by_a_catalog_model(self):
        handler = self.handler()
        calls = {}

        def solo(account, payload, **kwargs):
            calls["payload"] = payload
            return {"content": "ok", "reasoning": "", "tool_calls": [],
                    "finish_reason": "stop", "usage": {"total_tokens": 1}}

        account = SimpleNamespace(uid="fixture", realm="cn", clear_error=lambda: None,
                                  note_error=lambda *a, **k: None)
        with patch.object(P, "POOL", SimpleNamespace(get=lambda uid: account)), \
                patch.object(P, "trae_solo_chat", solo), \
                patch.object(P, "acc_realm", lambda a: "cn"), \
                patch.object(P, "fetch_models", return_value=[("kimi-k3", {})]), \
                patch.object(P, "log"):
            handler._handle_accounts("/accounts/test", {"uid": "fixture", "model": "auto"})
        self.assertEqual(calls["payload"]["model"], "kimi-k3")


if __name__ == "__main__":
    unittest.main()
