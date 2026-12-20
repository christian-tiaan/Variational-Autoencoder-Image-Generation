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


def test_extract_text_returns_pixel_regions(monkeypatch):
    from api import app as api_module
    expected = {
        "width": 47, "height": 31, "engine": "tesseract",
        "text": "SYNVORAITH",
        "regions": [{
            "text": "SYNVORAITH", "confidence": 96.2,
            "x": 4, "y": 5, "width": 32, "height": 8,
        }],
    }
    monkeypatch.setattr(api_module, "extract_text_regions", lambda image: expected)
    response = client.post(
        "/image/extract-text",
        files={"file": ("source.png", make_png(), "image/png")},
    )
    assert response.status_code == 200
    assert response.json() == expected


def test_extract_text_reports_missing_ocr_engine(monkeypatch):
    from api import app as api_module
    def unavailable(image):
        raise RuntimeError("Tesseract OCR is not installed.")
    monkeypatch.setattr(api_module, "extract_text_regions", unavailable)
    response = client.post(
        "/image/extract-text",
        files={"file": ("source.png", make_png(), "image/png")},
    )
    assert response.status_code == 503
    assert "Tesseract OCR is not installed" in response.json()["detail"]


def test_foreground_segmentation_endpoint_returns_transparent_png(monkeypatch):
    from api import app as api_module
    def fake_cutout(image):
        return image.convert("RGBA")
    monkeypatch.setattr(api_module, "extract_foreground", fake_cutout)
    response = client.post(
        "/image/segment",
        files={"file": ("source.png", make_png(), "image/png")},
    )
    assert response.status_code == 200
    result = Image.open(BytesIO(response.content))
    assert result.mode == "RGBA"
    assert result.size == (47, 31)


def test_foreground_segmentation_rejects_tiny_image(monkeypatch):
    from api import app as api_module
    def invalid(image):
        raise ValueError("Image must be at least 12 × 12 pixels for foreground segmentation.")
    monkeypatch.setattr(api_module, "extract_foreground", invalid)
    response = client.post(
        "/image/segment",
        files={"file": ("source.png", make_png(), "image/png")},
    )
    assert response.status_code == 400
