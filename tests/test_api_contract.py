"""HTTP contract tests for API validation paths that do not require model inference."""
from fastapi.testclient import TestClient

from api.app import app

client = TestClient(app)


def test_health_endpoint_is_available_without_loading_model():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_generation_rejects_counts_outside_supported_range():
    assert client.post("/generate?count=0").status_code == 400
    assert client.post("/generate?count=17").status_code == 400


def test_denoise_rejects_non_image_content_type():
    response = client.post(
        "/denoise",
        files={"file": ("payload.txt", b"not an image", "text/plain")},
    )
    assert response.status_code == 415


def test_denoise_rejects_empty_image_upload():
    response = client.post(
        "/denoise",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert response.status_code == 400


def test_denoise_rejects_uploads_larger_than_five_megabytes():
    response = client.post(
        "/denoise",
        files={"file": ("large.png", b"x" * (5 * 1024 * 1024 + 1), "image/png")},
    )
    assert response.status_code == 413


def test_denoise_rejects_images_over_twenty_megapixels():
    from io import BytesIO
    from PIL import Image

    payload = BytesIO()
    Image.new("L", (5001, 4000), color=0).save(payload, format="PNG")
    response = client.post(
        "/denoise",
        files={"file": ("oversized-dimensions.png", payload.getvalue(), "image/png")},
    )
    assert response.status_code == 413

def test_denoise_rejects_declared_image_type_that_does_not_match_content():
    from io import BytesIO
    from PIL import Image

    payload = BytesIO()
    Image.new("RGB", (8, 8), color="white").save(payload, format="JPEG")
    response = client.post(
        "/denoise",
        files={"file": ("mismatched.png", payload.getvalue(), "image/png")},
    )
    assert response.status_code == 415


def test_denoise_rejects_corrupt_image_payload():
    response = client.post(
        "/denoise",
        files={"file": ("corrupt.png", b"not really a png", "image/png")},
    )
    assert response.status_code == 400



def test_generation_rejects_unsupported_output_size_before_loading_model():
    response = client.post("/generate?count=1&output_size=64")
    assert response.status_code == 400
    assert "output_size" in response.json()["detail"]


def test_denoise_rejects_unsupported_output_size_before_model_loading():
    from io import BytesIO
    from PIL import Image

    payload = BytesIO()
    Image.new("L", (28, 28), color=0).save(payload, format="PNG")
    response = client.post(
        "/denoise?output_size=64",
        files={"file": ("sample.png", payload.getvalue(), "image/png")},
    )
    assert response.status_code == 400
    assert "output_size" in response.json()["detail"]
