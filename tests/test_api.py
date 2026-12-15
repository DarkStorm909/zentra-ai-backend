"""Lightweight API tests — run with: python tests/test_api.py (no pytest needed)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Deterministic key-less behavior at import time.
os.environ.pop("GEMINI_API_KEY", None)

import api  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from google.genai import errors as genai_errors  # noqa: E402

client = TestClient(api.app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_home():
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["status"] == "online"


def test_missing_key_returns_503():
    r = client.post("/chat", json={"message": "hi", "history": []})
    assert r.status_code == 503
    assert "not configured" in r.json()["detail"]


def test_validation_rejects_empty_message():
    r = client.post("/chat", json={"message": ""})
    assert r.status_code == 422


def test_history_capped_at_12():
    r = client.post(
        "/chat",
        json={"message": "hi", "history": [{"role": "user", "content": "x"}] * 13},
    )
    assert r.status_code == 422


def test_apierror_attributes_are_readable():
    exc = genai_errors.APIError(429, {"error": {"message": "Quota exceeded"}})
    assert exc.code == 429
    assert exc.message == "Quota exceeded"


def test_upstream_429_maps_to_429_with_quota_hint():
    mapped = api.upstream_error_http_exception(429, "Quota exceeded for GenerateContent")
    assert mapped.status_code == 429
    assert "rate limit" in mapped.detail
    assert "Quota exceeded" in mapped.detail


def test_upstream_400_maps_to_400_with_reason():
    mapped = api.upstream_error_http_exception(400, "temperature is not supported")
    assert mapped.status_code == 400
    assert "temperature" in mapped.detail


def test_upstream_401_and_403_map_to_503():
    for code in (401, 403):
        mapped = api.upstream_error_http_exception(code, "key not valid")
        assert mapped.status_code == 503
        assert "GEMINI_API_KEY" in mapped.detail


def test_upstream_404_maps_to_503_model_hint():
    mapped = api.upstream_error_http_exception(404, "model not found")
    assert mapped.status_code == 503
    assert "GEMINI_MODEL" in mapped.detail


def test_upstream_500_maps_to_502():
    assert api.upstream_error_http_exception(500, "boom").status_code == 502
    assert api.upstream_error_http_exception(None, "").status_code == 502


def test_upstream_messages_are_single_line_and_capped():
    dirty = "line one\nline two " + "x" * 500
    clean = api._clean_upstream(dirty)
    assert "\n" not in clean
    assert len(clean) <= 200


def test_chat_does_not_send_deprecated_sampling_params():
    import inspect

    # Check for actual parameter passing (comments explaining the removal are fine).
    source = inspect.getsource(api.chat)
    assert "temperature=" not in source
    assert "top_p=" not in source
    assert "top_k=" not in source


class _FakeModels:
    def __init__(self, reply="stubbed reply"):
        self._reply = reply

    def generate_content(self, model, contents, config=None):
        class _R:
            text = self._reply

        return _R()


class _FakeClient:
    reply = "stubbed reply"

    def __init__(self, api_key=None):
        self.models = _FakeModels(type(self).reply)


def _with_fake_client(fake_cls, fn):
    original = api.genai.Client
    os.environ["GEMINI_API_KEY"] = "test-key"
    api.genai.Client = fake_cls
    try:
        return fn()
    finally:
        api.genai.Client = original
        os.environ.pop("GEMINI_API_KEY", None)


def test_chat_success_with_stubbed_model():
    def run():
        r = client.post("/chat", json={"message": "hi", "history": []})
        assert r.status_code == 200
        assert r.json()["reply"] == "stubbed reply"

    _with_fake_client(_FakeClient, run)


def test_chat_empty_reply_maps_to_502():
    class EmptyClient(_FakeClient):
        reply = "   "

    def run():
        r = client.post("/chat", json={"message": "hi", "history": []})
        assert r.status_code == 502
        assert "empty response" in r.json()["detail"]

    _with_fake_client(EmptyClient, run)


def test_chat_end_to_end_429_passes_through():
    class QuotaClient:
        def __init__(self, api_key=None):
            self.models = self

        def generate_content(self, **kwargs):
            raise genai_errors.APIError(
                429, {"error": {"message": "Quota exceeded for GenerateContent"}}
            )

    def run():
        r = client.post("/chat", json={"message": "hi", "history": []})
        assert r.status_code == 429
        assert "rate limit" in r.json()["detail"]
        assert "Quota exceeded" in r.json()["detail"]

    _with_fake_client(QuotaClient, run)


def test_chat_end_to_end_403_passes_through():
    class BadKeyClient:
        def __init__(self, api_key=None):
            self.models = self

        def generate_content(self, **kwargs):
            raise genai_errors.APIError(
                403, {"error": {"message": "API key not valid"}}
            )

    def run():
        r = client.post("/chat", json={"message": "hi", "history": []})
        assert r.status_code == 503
        assert "GEMINI_API_KEY" in r.json()["detail"]

    _with_fake_client(BadKeyClient, run)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"ok   {fn.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {exc.__class__.__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
