"""Contract tests for the separately gated class-conditional API."""
from fastapi.testclient import TestClient

from api import app as api_module

client = TestClient(api_module.app)


def test_class_conditional_status_explains_unpublished_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(api_module, "CLASS_CHECKPOINT", tmp_path / "missing.pth")
    monkeypatch.setattr(api_module, "CLASS_CHECKPOINT_SHA256", "")
    response = client.get("/class-conditional/status")
    assert response.status_code == 200
    payload = response.json()
    assert payload["available"] is False
    assert payload["loaded"] is False
    assert len(payload["classes"]) == 10


def test_class_conditional_generation_rejects_unknown_class_before_loading():
    response = client.post("/generate/class-conditional?class_id=10&count=1")
    assert response.status_code == 400


def test_class_conditional_generation_rejects_invalid_count_before_loading():
    response = client.post("/generate/class-conditional?class_id=2&count=17")
    assert response.status_code == 400


def test_class_conditional_generation_rejects_unsupported_output_size_before_loading():
    response = client.post("/generate/class-conditional?class_id=2&count=1&output_size=64")
    assert response.status_code == 400
    assert "output_size" in response.json()["detail"]
