"""HTTP tests for arbitrary RGB image upload, analysis, and editing."""
from io import BytesIO
from PIL import Image
from fastapi.testclient import TestClient
from api.app import app

client = TestClient(app)


def make_png(color=(180, 60, 30), size=(47, 31)):
    data = BytesIO()
    Image.new("RGB", size, color=color).save(data, format="PNG")
    return data.getvalue()


def test_image_analyze_extracts_rgb_dimensions_and_palette():
    response = client.post("/image/analyze", files={"file": ("source.png", make_png(), "image/png")})
    assert response.status_code == 200
    body = response.json()
    assert (body["width"], body["height"], body["mode"]) == (47, 31, "RGB")
    assert body["dominant_colors"][0]["hex"] == "#B43C1E"


def test_image_edit_preserves_rgb_and_source_dimensions():
    response = client.post("/image/edit?preset=vivid", files={"file": ("source.png", make_png(), "image/png")})
    assert response.status_code == 200
    result = Image.open(BytesIO(response.content))
    assert result.mode == "RGB"
    assert result.size == (47, 31)


def test_image_edit_rejects_unknown_preset():
    response = client.post("/image/edit?preset=monochrome", files={"file": ("source.png", make_png(), "image/png")})
    assert response.status_code == 400


def test_image_analyze_rejects_non_image_upload():
    response = client.post("/image/analyze", files={"file": ("source.txt", b"not image", "text/plain")})
    assert response.status_code == 415
