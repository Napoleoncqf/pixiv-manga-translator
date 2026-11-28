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
    status_code = 200

    def json(self):
        return {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}


class FakeClient:
    def __init__(self):
        self.calls = []

    def post(self, model, payload, timeout):
        self.calls.append((model, payload, timeout))
        return FakeResponse()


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

        self.assertEqual(response.choices[0].message.content, "ok")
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


if __name__ == "__main__":
    unittest.main()
