"""Tests for the constrained text-prompt generation interface."""
from fastapi.testclient import TestClient

from api.app import app
from api.prompt_categories import resolve_prompt

client = TestClient(app)


def test_prompt_resolves_common_clothing_synonyms():
    assert resolve_prompt("a pair of running shoes")[0] == 7
    assert resolve_prompt("blue jeans")[0] == 1
    assert resolve_prompt("a handbag")[0] == 8
    assert resolve_prompt("ankle boots")[0] == 9


def test_prompt_rejects_general_topics():
    try:
        resolve_prompt("a futuristic city with robots")
    except ValueError as exc:
        assert "Fashion-MNIST clothing categories only" in str(exc)
    else:
        raise AssertionError("Unsupported topic should not be silently mapped.")


def test_prompt_rejects_multiple_categories():
    try:
        resolve_prompt("a dress and sneakers")
    except ValueError as exc:
        assert "more than one clothing category" in str(exc)
    else:
        raise AssertionError("Ambiguous prompt should be rejected.")


def test_prompt_endpoint_rejects_unsupported_topic_without_loading_model():
    response = client.post("/generate/prompt", params={"prompt": "a futuristic city", "count": 1})
    assert response.status_code == 400


def test_prompt_accepts_punctuation_and_case_variations():
    assert resolve_prompt("Sneakers!")[0] == 7
    assert resolve_prompt("A blue pair of jeans.")[0] == 1
    assert resolve_prompt("Please generate a T-shirt,")[0] == 0


def test_prompt_rejects_empty_and_overlong_input():
    for prompt in ("   ", "x" * 121):
        try:
            resolve_prompt(prompt)
        except ValueError as exc:
            assert "between 1 and 120 characters" in str(exc)
        else:
            raise AssertionError("Invalid prompt length should be rejected.")
