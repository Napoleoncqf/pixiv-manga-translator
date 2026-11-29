import unittest

import requests

import fallback_llm as F

ENV = {"TRANSLATE_FALLBACK_MODEL": "Kimi/Slow, Qwen/Test-VL ,", "LLM_BASE_URL": "https://sf.example/v1/",
       "LLM_API_KEY": "sk-SECRET"}


class _Resp:
    def __init__(self, status=200, content='{"ok": 1}', finish="stop", body=None):
        self.status_code = status
        self._body = body if body is not None else {"choices": [{"finish_reason": finish,
                                                                 "message": {"content": content}}]}

    def json(self):
        return self._body


class _Session:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append((url, json, headers, timeout))
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def _call(*outcomes, **kw):
    s = _Session(*outcomes)
    sleeps = []
    res = F.fallback_json([{"role": "user", "content": [{"type": "text", "text": "hi"}]}], model="Qwen/Test-VL",
                          schema_hint="只输出 JSON", session=s, sleep=sleeps.append, env=ENV, **kw)
    return res, s, sleeps


class FallbackTests(unittest.TestCase):
    def test_configured_needs_model_url_and_key(self):
        self.assertTrue(F.fallback_configured(ENV))
        self.assertFalse(F.fallback_configured({**ENV, "TRANSLATE_FALLBACK_MODEL": " "}))
        self.assertFalse(F.fallback_configured({k: v for k, v in ENV.items() if k != "LLM_API_KEY"}))

    def test_model_list_and_timeout(self):
        self.assertEqual(F.fallback_models(ENV), ["Kimi/Slow", "Qwen/Test-VL"])
        self.assertEqual(F.fallback_timeout(ENV), F.DEFAULT_TIMEOUT)
        self.assertEqual(F.fallback_timeout({"TRANSLATE_FALLBACK_TIMEOUT": "600"}), 600)
        self.assertEqual(F.fallback_timeout({"TRANSLATE_FALLBACK_TIMEOUT": "abc"}), F.DEFAULT_TIMEOUT)

    def test_request_shape(self):
        res, s, _ = _call(_Resp())
        self.assertEqual(res, {"ok": 1})
        url, payload, headers, timeout = s.calls[0]
        self.assertEqual(timeout, F.DEFAULT_TIMEOUT)
        self.assertEqual(url, "https://sf.example/v1/chat/completions")
        self.assertEqual(payload["model"], "Qwen/Test-VL")
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        self.assertEqual(payload["messages"][-1]["content"][-1], {"type": "text", "text": "只输出 JSON"})
        self.assertEqual(headers["Authorization"], "Bearer sk-SECRET")

    def test_schema_hint_does_not_mutate_caller_messages(self):
        msgs = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
        F.fallback_json(msgs, model="Qwen/Test-VL", schema_hint="x", session=_Session(_Resp()), env=ENV)
        self.assertEqual(len(msgs[0]["content"]), 1)

    def test_parses_fenced_and_thinking_output(self):
        text = '<think>想一想</think>\n```json\n{"regions": []}\n```'
        self.assertEqual(_call(_Resp(content=text))[0], {"regions": []})
        self.assertEqual(F.parse_json_text('结果如下：{"a": 1} 完'), {"a": 1})
        with self.assertRaises(F.FallbackError):
            F.parse_json_text("不是 JSON")

    def test_connection_drop_retried_then_gives_up_without_secret(self):
        drop = requests.exceptions.SSLError("EOF https://sf.example/?key=sk-SECRET")
        res, s, sleeps = _call(drop, _Resp())
        self.assertEqual((res, len(s.calls), sleeps), ({"ok": 1}, 2, [F.NETWORK_RETRY_DELAYS[0]]))
        with self.assertRaises(F.FallbackError) as cm:
            _call(drop, drop, drop)
        self.assertNotIn("SECRET", str(cm.exception))
        self.assertIn("SSLError", str(cm.exception))

    def test_http_error_and_truncation_fail_without_body(self):
        with self.assertRaises(F.FallbackError) as cm:
            _call(_Resp(status=401, body={"error": {"message": "bad key sk-SECRET"}}))
        self.assertIn("401", str(cm.exception))
        self.assertNotIn("SECRET", str(cm.exception))
        with self.assertRaises(F.FallbackError):
            _call(_Resp(finish="length", content='{"a":'))

    def test_malformed_responses_become_fallback_error(self):
        for body in ({"choices": [None]}, {"choices": [{"message": ["x"]}]},
                     {"choices": [{"message": {"content": ["x"]}}]}, {"choices": []}, ["x"]):
            with self.subTest(body=body), self.assertRaises(F.FallbackError):
                _call(_Resp(body=body))

    def test_chunked_drop_retried_and_header_error_hides_secret(self):
        res, s, _ = _call(requests.exceptions.ChunkedEncodingError("cut"), _Resp())
        self.assertEqual((res, len(s.calls)), ({"ok": 1}, 2))
        with self.assertRaises(F.FallbackError) as cm:
            _call(requests.exceptions.InvalidHeader("Bearer sk-SECRET\n"))
        self.assertNotIn("SECRET", str(cm.exception))

    def test_session_ignores_system_proxy(self):
        self.assertFalse(F._session().trust_env)

    def test_not_configured_raises(self):
        with self.assertRaises(F.FallbackError):
            F.fallback_json([{"role": "user", "content": "hi"}], model="Qwen/Test-VL", env={})


class TranslateUnitsFallbackTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from unittest.mock import patch
        import translate_manga as tm
        self.tm, self.patch = tm, patch
        self.img = np.full((200, 160, 3), 255, dtype=np.uint8)
        self.units = [{"id": 1, "box": [20, 20, 80, 80], "bubble": None}]
        self.good = {"regions": [{"id": 1, "source": "あ", "translation": "啊", "type": "dialogue"}],
                     "missed": [{"box_2d": [1, 2, 3, 4], "text": "x"}], "glossary_additions": ["坏条目"]}
        self.stats0 = dict(tm.STATS)

    def tearDown(self):
        self.tm.STATS.update(self.stats0)

    def _run(self, gemini, fallback, models=("Kimi/Slow", "Qwen/Test-VL"), configured=True):
        tm, patch = self.tm, self.patch
        calls = []

        def fake_fallback(messages, *, model, schema_hint):
            calls.append((model, messages[0]["content"][0]["text"], schema_hint))
            out = fallback[len(calls) - 1]
            if isinstance(out, Exception):
                raise out
            return out

        with patch.object(tm, "gemini_json", side_effect=gemini), \
                patch.object(tm, "fallback_configured", return_value=configured), \
                patch.object(tm, "fallback_models", return_value=list(models)), \
                patch.object(tm, "fallback_json", side_effect=fake_fallback), patch("builtins.print"):
            return tm.translate_units(self.img, self.units, {1: "黑"}, "", ask_missed=True), calls

    def test_gemini_ok_never_calls_fallback(self):
        (regions, missed, _, used), calls = self._run(lambda *a, **k: self.good, [])
        self.assertEqual((used, calls, missed), (self.tm.MODEL, [], self.good["missed"]))

    def test_falls_back_in_order_without_missed_check(self):
        boom = self.tm.GeminiError("空")
        (regions, missed, additions, used), calls = self._run(
            boom, [F.FallbackError("超时"), self.good])
        self.assertEqual(used, "Qwen/Test-VL")
        self.assertEqual([c[0] for c in calls], ["Kimi/Slow", "Qwen/Test-VL"])
        self.assertEqual(missed, [])                       # 备用模型不查漏，返回的 missed 也不用
        self.assertIn("missed 返回空数组", calls[0][1])     # 提示词里关掉了查漏
        self.assertIn("只输出一个 JSON", calls[0][2])
        self.assertEqual(regions[0]["translation"], "啊")
        self.assertEqual(self.tm.STATS["fallback_calls"] - self.stats0["fallback_calls"], 2)

    def test_invalid_fallback_result_tries_next_then_fails(self):
        bad = {"regions": [], "missed": [], "glossary_additions": []}
        with self.assertRaises(self.tm.GeminiError) as cm:
            self._run(self.tm.GeminiError("空"), [bad, F.FallbackError("HTTP 500")])
        self.assertIn("备用模型也失败", str(cm.exception))

    def test_unexpected_error_in_first_model_still_tries_next(self):
        good = dict(self.good, glossary_additions=123)
        (regions, _, additions, used), calls = self._run(self.tm.GeminiError("空"), [AttributeError("x"), good])
        self.assertEqual((used, additions), ("Qwen/Test-VL", []))

    def test_validation_rejects_bool_id_and_non_string_translation(self):
        tm = self.tm
        for region in ({"id": True, "source": "あ", "translation": "啊", "type": "dialogue"},
                       {"id": 1, "source": "あ", "translation": {"x": 1}, "type": "dialogue"},
                       {"id": 1, "source": ["あ"], "translation": "啊", "type": "dialogue"}):
            with self.subTest(region=region), self.assertRaises(tm.GeminiError):
                tm.validate_page_result({"regions": [region]}, 1)

    def test_not_configured_keeps_old_behaviour(self):
        with self.assertRaises(self.tm.GeminiError) as cm:
            self._run(self.tm.GeminiError("空"), [], configured=False)
        self.assertNotIn("备用", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
