import unittest
from unittest.mock import patch

import requests
from google.auth.transport.requests import AuthorizedSession

import translate_manga
from vertex_auth import VertexClient


class FakeCredentials:
    token = "adc-token"
    valid = True
    expired = False
    expiry = None

    def before_request(self, request, method, url, headers):
        headers["authorization"] = f"Bearer {self.token}"


class FakeResponse:
    def __init__(self, data=None, status_code=200):
        self.status_code = status_code
        self._data = data if data is not None else {
            "candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]
        }

    def json(self):
        return self._data


class FakeClient:
    def __init__(self, response=None):
        self.calls = []
        self.response = response or FakeResponse()

    def post(self, model, payload, timeout):
        self.calls.append((model, payload, timeout))
        return self.response


class VertexAuthTests(unittest.TestCase):
    def test_adc_endpoint_and_bearer_use_project_url(self):
        credentials = FakeCredentials()
        session = AuthorizedSession(credentials)
        captured = {}

        def fake_request(_session, method, url, **kwargs):
            captured.update(method=method, url=url, kwargs=kwargs)
            return FakeResponse()

        with patch.object(requests.Session, "request", fake_request):
            client = VertexClient(
                {
                    "VERTEX_PROJECT_ID": "project-d86f1c5d-bf94-42c9-9c9",
                    "VERTEX_LOCATION": "global",
                    "VERTEX_API_KEY": "legacy-key-must-not-win",
                },
                credentials=credentials,
                session=session,
            )
            client.post("gemini-2.5-flash", {"contents": []}, timeout=4)

        self.assertEqual(client.mode, "adc")
        self.assertEqual(
            captured["url"],
            "https://aiplatform.googleapis.com/v1/projects/"
            "project-d86f1c5d-bf94-42c9-9c9/locations/global/"
            "publishers/google/models/gemini-2.5-flash:generateContent",
        )
        self.assertEqual(captured["kwargs"]["headers"]["authorization"], "Bearer adc-token")
        self.assertNotIn("key", captured["kwargs"])

    def test_regional_endpoint_uses_location_host(self):
        client = VertexClient(
            {"VERTEX_PROJECT_ID": "p", "VERTEX_LOCATION": "us-central1"},
            credentials=FakeCredentials(),
            session=object(),
        )
        self.assertEqual(
            client.endpoint("gemini-test"),
            "https://us-central1-aiplatform.googleapis.com/v1/projects/p/"
            "locations/us-central1/publishers/google/models/gemini-test:generateContent",
        )

    def test_chat_payload_keeps_text_and_image_parts(self):
        fake_client = FakeClient()
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "translate"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,AQ=="},
                    },
                ],
            }
        ]
        with patch.object(translate_manga, "build_vertex_client", return_value=fake_client):
            response = translate_manga.chat_create(
                model="gemini-2.5-flash",
                messages=messages,
                temperature=0.1,
                max_tokens=2500,
                timeout=7,
            )

        self.assertEqual(response, "ok")
        self.assertEqual(
            fake_client.calls[0],
            (
                "gemini-2.5-flash",
                {
                    "contents": [
                        {
                            "role": "user",
                            "parts": [
                                {"text": "translate"},
                                {"inline_data": {"mime_type": "image/png", "data": "AQ=="}},
                            ],
                        }
                    ],
                    "generationConfig": {
                        "temperature": 0.1,
                        "maxOutputTokens": 2500,
                        "thinkingConfig": {"thinkingBudget": 1536},
                    },
                },
                7,
            ),
        )


def _call(response, **kwargs):
    fake_client = FakeClient(response)
    with patch.object(translate_manga, "build_vertex_client", return_value=fake_client):
        result = translate_manga.chat_create(
            model=kwargs.pop("model", "gemini-2.5-flash"),
            messages=[{"role": "user", "content": "hi"}],
            **kwargs,
        )
    return result, fake_client.calls[0][1]


class _FlakyClient:
    """前 fail 次抛连接断开（异常文本里带 key，模拟旧 key 方式的 URL），之后正常返回。"""

    def __init__(self, fail):
        self.fail = fail
        self.calls = 0

    def post(self, model, payload, timeout):
        import requests
        self.calls += 1
        if self.calls <= self.fail:
            raise requests.exceptions.SSLError("EOF for url https://x/?key=SECRET")
        return FakeResponse({"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "ok"}]}}]})


class NetworkRetryTests(unittest.TestCase):
    def _chat(self, client):
        with patch.object(translate_manga, "build_vertex_client", return_value=client), \
                patch.object(translate_manga.time, "sleep") as sleep, patch("builtins.print"):
            try:
                return translate_manga.chat_create(model="gemini-2.5-flash",
                                                   messages=[{"role": "user", "content": "hi"}])
            finally:
                self.sleeps = [c.args[0] for c in sleep.call_args_list]

    def test_connection_drop_is_retried(self):
        client = _FlakyClient(fail=1)
        self.assertEqual(self._chat(client), "ok")
        self.assertEqual(client.calls, 2)
        self.assertEqual(self.sleeps, [translate_manga.NETWORK_RETRY_DELAYS[0]])

    def test_read_timeout_and_auth_failure_become_gemini_error(self):
        import requests

        class Slow:
            def post(self, *a, **k):
                raise requests.exceptions.ReadTimeout("read timed out https://x/?key=SECRET")

        with self.assertRaises(translate_manga.GeminiError) as cm:
            self._chat(Slow())
        self.assertIn("ReadTimeout", str(cm.exception))
        self.assertNotIn("SECRET", str(cm.exception))
        self.assertEqual(self.sleeps, [])  # 读超时不在这里重连
        with patch.object(translate_manga, "build_vertex_client", side_effect=RuntimeError("token SECRET")), \
                self.assertRaises(translate_manga.GeminiError) as cm:
            translate_manga.chat_create(model="m", messages=[{"role": "user", "content": "hi"}])
        self.assertNotIn("SECRET", str(cm.exception))

    def test_gives_up_with_gemini_error_without_url(self):
        client = _FlakyClient(fail=99)
        with self.assertRaises(translate_manga.GeminiError) as cm:
            self._chat(client)
        self.assertEqual(client.calls, len(translate_manga.NETWORK_RETRY_DELAYS) + 1)
        self.assertIn("SSLError", str(cm.exception))
        self.assertNotIn("SECRET", str(cm.exception))
        self.assertIsNone(cm.exception.__cause__)


class GeminiMalformedResponseTests(unittest.TestCase):
    def test_odd_shapes_become_gemini_error(self):
        for data, status in (({"candidates": [None]}, 200), (["x"], 200), ({"error": ["x"]}, 500),
                             ({"candidates": [{"finishReason": "STOP", "content": {"parts": "x"}}]}, 200),
                             ({"promptFeedback": {"blockReason": "secret text"}}, 200)):
            with self.subTest(data=data), self.assertRaises(translate_manga.GeminiError) as cm:
                _call(FakeResponse(data, status_code=status))
            self.assertNotIn("secret", str(cm.exception))


class GeminiResponseTests(unittest.TestCase):
    def test_gemini3_uses_thinking_level_and_schema(self):
        schema = {"type": "OBJECT", "properties": {"1": {"type": "STRING"}}}
        _, payload = _call(None, model="gemini-3.1-pro-preview",
                           response_schema=schema, thinking="high")
        cfg = payload["generationConfig"]
        self.assertEqual(cfg["thinkingConfig"], {"thinkingLevel": "HIGH"})
        self.assertEqual(cfg["responseMimeType"], "application/json")
        self.assertEqual(cfg["responseSchema"], schema)

    def test_block_reason_raises(self):
        resp = FakeResponse({"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}})
        with self.assertRaisesRegex(translate_manga.GeminiError, "PROHIBITED_CONTENT"):
            _call(resp)

    def test_truncated_output_raises(self):
        resp = FakeResponse({"candidates": [
            {"content": {"parts": [{"text": '{"1": "半'}]}, "finishReason": "MAX_TOKENS"}]})
        with self.assertRaisesRegex(translate_manga.GeminiError, "MAX_TOKENS"):
            _call(resp)

    def test_http_error_reports_status_only(self):
        resp = FakeResponse({"error": {"status": "RESOURCE_EXHAUSTED",
                                       "message": "details with key=secret"}}, status_code=429)
        with self.assertRaises(translate_manga.GeminiError) as ctx:
            _call(resp)
        self.assertIn("RESOURCE_EXHAUSTED", str(ctx.exception))
        self.assertNotIn("secret", str(ctx.exception))

    def test_thought_parts_are_dropped(self):
        resp = FakeResponse({"candidates": [{"content": {"parts": [
            {"text": "思考中", "thought": True}, {"text": "答案"}]}, "finishReason": "STOP"}]})
        text, _ = _call(resp)
        self.assertEqual(text, "答案")


if __name__ == "__main__":
    unittest.main()
