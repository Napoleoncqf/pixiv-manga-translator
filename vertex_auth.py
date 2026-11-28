"""Small Vertex AI auth adapter used by the manga translation scripts.

ADC is selected whenever the project configuration is present.  The old
query-key endpoint remains available only for callers that have not been
migrated yet; it is never selected when ADC configuration is present.
"""

import os
from urllib.parse import quote

import requests


SCOPES = ("https://www.googleapis.com/auth/cloud-platform",)
ADC_BASE_URL = "https://aiplatform.googleapis.com"
LEGACY_BASE_URL = "https://aiplatform.googleapis.com/v1beta1/publishers/google/models"


def _config(env=None):
    return os.environ if env is None else env


def adc_configured(env=None):
    values = _config(env)
    return bool(
        values.get("VERTEX_PROJECT_ID")
        or values.get("GOOGLE_CLOUD_PROJECT")
        or values.get("GOOGLE_APPLICATION_CREDENTIALS")
    )


def auth_configured(env=None):
    values = _config(env)
    return adc_configured(values) or bool(
        values.get("VERTEX_API_KEY") or values.get("GEMINI_API_KEY")
    )


class VertexClient:
    """POST generateContent using ADC, with a narrow legacy-key fallback."""

    def __init__(self, env=None, *, credentials=None, session=None):
        values = _config(env)
        self.location = (
            values.get("VERTEX_LOCATION")
            or values.get("GOOGLE_CLOUD_LOCATION")
            or "global"
        ).strip().lower()
        self.project_id = (
            values.get("VERTEX_PROJECT_ID")
            or values.get("GOOGLE_CLOUD_PROJECT")
            or ""
        ).strip()
        self.legacy_key = (
            values.get("VERTEX_API_KEY") or values.get("GEMINI_API_KEY") or ""
        ).strip()

        use_adc = adc_configured(values) or credentials is not None
        if use_adc:
            discovered_project = None
            if credentials is None:
                try:
                    from google.auth import default

                    credentials, discovered_project = default(scopes=list(SCOPES))
                except Exception as exc:
                    raise RuntimeError(
                        "Vertex ADC unavailable; configure valid Google application credentials"
                    ) from exc
            self.project_id = self.project_id or (discovered_project or "").strip()
            if not self.project_id:
                raise RuntimeError(
                    "Vertex project ID missing; set VERTEX_PROJECT_ID or GOOGLE_CLOUD_PROJECT"
                )
            if session is None:
                from google.auth.transport.requests import AuthorizedSession

                session = AuthorizedSession(credentials)
            self.credentials = credentials
            self.session = session
            self.mode = "adc"
            return

        if not self.legacy_key:
            raise RuntimeError(
                "Vertex auth is not configured; set ADC project credentials or a legacy API key"
            )
        self.credentials = None
        self.session = None
        self.mode = "key"

    @property
    def use_adc(self):
        return self.mode == "adc"

    def endpoint(self, model):
        model = quote(str(model), safe="")
        if self.location == "global":
            host = "aiplatform.googleapis.com"
        else:
            host = f"{self.location}-aiplatform.googleapis.com"
        return (
            f"https://{host}/v1/projects/{quote(self.project_id, safe='')}"
            f"/locations/{quote(self.location, safe='')}/publishers/google/models/"
            f"{model}:generateContent"
        )

    def post(self, model, payload, timeout=300):
        if self.use_adc:
            return self.session.post(
                self.endpoint(model), json=payload, timeout=timeout
            )
        return requests.post(
            f"{LEGACY_BASE_URL}/{quote(str(model), safe='')}:generateContent",
            params={"key": self.legacy_key},
            json=payload,
            timeout=timeout,
        )


def build_vertex_client(env=None, **kwargs):
    return VertexClient(env, **kwargs)
