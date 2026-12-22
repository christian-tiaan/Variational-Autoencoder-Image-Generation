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


def test_image_upload_applies_exif_orientation_before_returning_dimensions():
    source = Image.new("RGB", (47, 31), (180, 60, 30))
    exif = Image.Exif()
    exif[274] = 6  # Rotate 90 degrees clockwise for display.
    data = BytesIO()
    source.save(data, format="JPEG", exif=exif)
    response = client.post(
        "/image/analyze",
        files={"file": ("camera.jpg", data.getvalue(), "image/jpeg")},
    )
    assert response.status_code == 200
    body = response.json()
    assert (body["width"], body["height"]) == (31, 47)


def test_ocr_extracts_both_word_boxes_and_grouped_editable_lines(monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace
    from api.image_editing import extract_text_regions

    fake = ModuleType("pytesseract")
    fake.Output = SimpleNamespace(DICT="dict")
    fake.image_to_data = lambda *args, **kwargs: {
        "text": ["SYN", "VORAITH", "AI"],
        "conf": ["90", "92", "88"],
        "left": [10, 40, 10], "top": [12, 12, 40],
        "width": [25, 48, 18], "height": [10, 10, 9],
        "block_num": [1, 1, 1], "par_num": [1, 1, 1],
        "line_num": [1, 1, 2],
    }
    monkeypatch.setitem(sys.modules, "pytesseract", fake)
    result = extract_text_regions(Image.new("RGB", (100, 70), "white"))
    assert len(result["regions"]) == 3
    assert len(result["lines"]) == 2
    assert result["lines"][0] == {
        "text": "SYN VORAITH", "confidence": 91.0,
        "x": 10, "y": 12, "width": 78, "height": 10, "word_count": 2,
    }
    assert result["lines"][1]["text"] == "AI"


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
        "lines": [{
            "text": "SYNVORAITH", "confidence": 96.2,
            "x": 4, "y": 5, "width": 32, "height": 8, "word_count": 1,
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


def test_foreground_segmentation_real_grabcut_keeps_central_subject_transparent_background():
    """Exercise OpenCV itself, not just a mocked HTTP response."""
    from api.image_editing import extract_foreground
    source = Image.new("RGB", (160, 120), (25, 45, 70))
    # A high-contrast central subject with a clear margin from the image edges.
    from PIL import ImageDraw
    draw = ImageDraw.Draw(source)
    draw.rounded_rectangle((48, 22, 112, 98), radius=8, fill=(230, 90, 35))
    result = extract_foreground(source)
    assert result.mode == "RGBA"
    assert result.size == source.size
    alpha = result.getchannel("A")
    assert alpha.getpixel((80, 60)) > 200
    assert alpha.getpixel((4, 4)) < 40


def test_foreground_segmentation_rejects_small_input_directly():
    from api.image_editing import extract_foreground
    import pytest
    with pytest.raises(ValueError, match="at least 12"):
        extract_foreground(Image.new("RGB", (8, 8), "red"))


def test_replace_text_endpoint_inpaints_and_returns_full_resolution_png():
    from PIL import ImageDraw
    source = Image.new("RGB", (160, 80), (235, 230, 220))
    draw = ImageDraw.Draw(source)
    draw.text((30, 25), "OLD", fill=(10, 10, 10))
    data = BytesIO()
    source.save(data, format="PNG")
    response = client.post(
        "/image/replace-text",
        files={"file": ("source.png", data.getvalue(), "image/png")},
        data={"edits": '[{"x": 28, "y": 22, "width": 35, "height": 18, "text": "NEW"}]'},
    )
    assert response.status_code == 200
    result = Image.open(BytesIO(response.content))
    assert result.mode == "RGB"
    assert result.size == source.size
    assert response.headers["x-synvoraith-text-edit"] == "inpainted-overlay"


def test_replace_text_endpoint_rejects_invalid_json():
    response = client.post(
        "/image/replace-text",
        files={"file": ("source.png", make_png(), "image/png")},
        data={"edits": "not-json"},
    )
    assert response.status_code == 400


def test_replace_text_endpoint_rejects_out_of_bounds_region():
    response = client.post(
        "/image/replace-text",
        files={"file": ("source.png", make_png(), "image/png")},
        data={"edits": '[{"x": 40, "y": 20, "width": 30, "height": 20, "text": "OUT"}]'},
    )
    assert response.status_code == 400


def test_api_can_import_from_render_api_root_directory():
    """Render's native Python start command imports app as a top-level module."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    api_root = Path(__file__).resolve().parents[1] / "api"
    environment = os.environ.copy()
    result = subprocess.run(
        [sys.executable, "-c", "import app; assert callable(app.replace_text_regions)"],
        cwd=api_root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr



def test_palette_colour_replacement_changes_only_matching_pixels():
    source = Image.new("RGB", (4, 2), (255, 0, 0))
    source.putpixel((3, 1), (0, 0, 255))
    response = client.post(
        "/image/replace-color",
        files={"file": ("source.png", make_png(size=(4, 2)), "image/png")},
        data={"source_hex": "#B43C1E", "target_hex": "#00FF00", "tolerance": "0"},
    )
    assert response.status_code == 200
    result = Image.open(BytesIO(response.content)).convert("RGB")
    assert result.size == (4, 2)
    assert result.getpixel((0, 0)) == (0, 255, 0)
    assert response.headers["x-synvoraith-changed-pixels"] == "8"


def test_palette_colour_replacement_rejects_invalid_colour_or_tolerance():
    response = client.post(
        "/image/replace-color",
        files={"file": ("source.png", make_png(), "image/png")},
        data={"source_hex": "red", "target_hex": "#00FF00", "tolerance": "24"},
    )
    assert response.status_code == 400
    response = client.post(
        "/image/replace-color",
        files={"file": ("source.png", make_png(), "image/png")},
        data={"source_hex": "#B43C1E", "target_hex": "#00FF00", "tolerance": "101"},
    )
    assert response.status_code == 400



def test_manual_region_removal_returns_full_resolution_png():
    source = Image.new("RGB", (80, 60), (210, 210, 210))
    from PIL import ImageDraw
    ImageDraw.Draw(source).rectangle((25, 18, 44, 39), fill=(20, 20, 20))
    data = BytesIO()
    source.save(data, format="PNG")
    response = client.post(
        "/image/remove-region",
        files={"file": ("source.png", data.getvalue(), "image/png")},
        data={"x": "25", "y": "18", "width": "20", "height": "22", "inpaint_radius": "5"},
    )
    assert response.status_code == 200
    result = Image.open(BytesIO(response.content))
    assert result.mode == "RGB"
    assert result.size == source.size
    assert response.headers["x-synvoraith-region-edit"] == "manual-inpaint"
    assert response.headers["x-synvoraith-changed-pixels"] == "440"


def test_manual_region_removal_rejects_out_of_bounds_selection():
    response = client.post(
        "/image/remove-region",
        files={"file": ("source.png", make_png(), "image/png")},
        data={"x": "40", "y": "20", "width": "30", "height": "20"},
    )
    assert response.status_code == 400
    assert "within the image boundaries" in response.json()["detail"]



def test_extract_layers_exports_transparent_regions_and_manifest():
    import json
    import zipfile
    source = Image.new("RGB", (80, 60), (245, 245, 245))
    from PIL import ImageDraw
    draw = ImageDraw.Draw(source)
    draw.rectangle((8, 8, 34, 48), fill=(220, 30, 30))
    draw.rectangle((46, 10, 72, 50), fill=(20, 40, 220))
    data = BytesIO()
    source.save(data, format="PNG")
    response = client.post(
        "/image/extract-layers",
        files={"file": ("source.png", data.getvalue(), "image/png")},
        data={"clusters": "3"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/zip")
    with zipfile.ZipFile(BytesIO(response.content)) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        layer_files = [name for name in archive.namelist() if name.startswith("layer_") and name[6:8].isdigit() and name.endswith(".png")]
        assert "layer_index.png" in archive.namelist()
        index_image = Image.open(BytesIO(archive.read("layer_index.png")))
        assert index_image.mode == "RGB"
        assert index_image.width == 720 and index_image.height >= 156
        assert len(layer_files) >= 2
        assert manifest["semantic_recognition"] is False
        assert manifest["width"] == 80
        assert manifest["height"] == 60
        assert manifest["method"] == "lab-kmeans-connected-components"
        assert manifest["layers"]
        for layer_info in manifest["layers"]:
            assert layer_info["id"].startswith("layer_")
            assert 0 < layer_info["coverage_ratio"] <= 1
            assert set(layer_info["normalized_bounds"]) == {"x", "y", "width", "height"}
            assert 0 <= layer_info["normalized_bounds"]["x"] <= 1
            assert 0 <= layer_info["normalized_bounds"]["y"] <= 1
            assert layer_info["mean_color"].startswith("#")
            assert "cluster_id" in layer_info
        for name in layer_files:
            layer = Image.open(BytesIO(archive.read(name)))
            assert layer.mode == "RGBA"
            assert layer.width > 0 and layer.height > 0
            assert layer.getchannel("A").getbbox() is not None


def test_extract_layers_rejects_invalid_cluster_count():
    response = client.post(
        "/image/extract-layers",
        files={"file": ("source.png", make_png(), "image/png")},
        data={"clusters": "1"},
    )
    assert response.status_code == 400



def test_user_guided_foreground_cutout_uses_selected_rectangle():
    source = Image.new("RGB", (160, 120), (25, 45, 70))
    from PIL import ImageDraw
    ImageDraw.Draw(source).rounded_rectangle((48, 22, 112, 98), radius=8, fill=(230, 90, 35))
    data = BytesIO()
    source.save(data, format="PNG")
    response = client.post(
        "/image/segment-selected",
        files={"file": ("source.png", data.getvalue(), "image/png")},
        data={"x": "40", "y": "15", "width": "80", "height": "90"},
    )
    assert response.status_code == 200
    cutout = Image.open(BytesIO(response.content))
    assert cutout.mode == "RGBA"
    assert cutout.size == source.size
    assert cutout.getchannel("A").getpixel((80, 60)) > 200
    assert response.headers["x-synvoraith-segmentation"] == "grabcut-user-guided"


def test_user_guided_foreground_cutout_rejects_invalid_rectangle():
    response = client.post(
        "/image/segment-selected",
        files={"file": ("source.png", make_png(), "image/png")},
        data={"x": "60", "y": "30", "width": "20", "height": "20"},
    )
    assert response.status_code == 400
    assert "stay within the image" in response.json()["detail"]


def test_text_replacement_shrinks_long_text_to_detected_box(monkeypatch):
    from PIL import ImageDraw
    from api.image_editing import replace_text_regions

    drawn = []
    original_text = ImageDraw.ImageDraw.text

    def capture_text(self, xy, text, *args, **kwargs):
        font = kwargs.get("font")
        bounds = self.textbbox((0, 0), text, font=font)
        drawn.append((bounds[2] - bounds[0], bounds[3] - bounds[1]))
        return original_text(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", capture_text)
    result = replace_text_regions(
        Image.new("RGB", (120, 60), (245, 245, 245)),
        [{"x": 10, "y": 20, "width": 28, "height": 12, "text": "WIDE"}],
    )
    assert result.size == (120, 60)
    assert drawn
    assert drawn[0][0] <= 28
    assert drawn[0][1] <= 12


def test_text_replacement_fallback_font_never_overflows_box(monkeypatch):
    import os
    from PIL import ImageDraw, ImageFont
    from api.image_editing import replace_text_regions

    default_font = ImageFont.load_default()
    monkeypatch.setattr(os.path, "exists", lambda _path: False)
    monkeypatch.setattr(ImageFont, "load_default", lambda **_kwargs: default_font)
    drawn = []
    original_text = ImageDraw.ImageDraw.text

    def capture_text(self, xy, text, *args, **kwargs):
        bounds = self.textbbox((0, 0), text, font=kwargs.get("font"))
        drawn.append((text, bounds[2] - bounds[0]))
        return original_text(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", capture_text)
    replace_text_regions(
        Image.new("RGB", (100, 50), "white"),
        [{"x": 5, "y": 10, "width": 20, "height": 12, "text": "REPLACEMENT TEXT"}],
    )
    assert drawn
    assert drawn[0][1] <= 20
    assert drawn[0][0] != "REPLACEMENT TEXT"

def test_palette_colour_replacement_can_be_limited_to_selected_rectangle():
    source = Image.new("RGB", (8, 6), (255, 0, 0))
    data = BytesIO()
    source.save(data, format="PNG")
    response = client.post(
        "/image/replace-color",
        files={"file": ("source.png", data.getvalue(), "image/png")},
        data={
            "source_hex": "#FF0000", "target_hex": "#00FF00",
            "tolerance": "0", "x": "2", "y": "1", "width": "3", "height": "4",
        },
    )
    assert response.status_code == 200
    result = Image.open(BytesIO(response.content)).convert("RGB")
    assert result.getpixel((3, 2)) == (0, 255, 0)
    assert result.getpixel((0, 0)) == (255, 0, 0)
    assert response.headers["x-synvoraith-changed-pixels"] == "12"


def test_palette_colour_replacement_rejects_partial_region_coordinates():
    response = client.post(
        "/image/replace-color",
        files={"file": ("source.png", make_png(), "image/png")},
        data={"source_hex": "#B43C1E", "target_hex": "#00FF00", "x": "2"},
    )
    assert response.status_code == 400
    assert "Provide x, y, width, and height together" in response.json()["detail"]


def test_selected_segmentation_accepts_foreground_and_background_guide_points(monkeypatch):
    from api import app as api_module
    captured = {}

    def fake_cutout(image, rect=None, foreground_points=None, background_points=None):
        captured.update(rect=rect, foreground=foreground_points, background=background_points)
        return image.convert("RGBA")

    monkeypatch.setattr(api_module, "extract_foreground", fake_cutout)
    response = client.post(
        "/image/segment-selected",
        files={"file": ("source.png", make_png(), "image/png")},
        data={
            "x": "4", "y": "3", "width": "30", "height": "20",
            "foreground_points": "[[12, 10]]",
            "background_points": "[[1, 1], [44, 29]]",
        },
    )
    assert response.status_code == 200
    assert captured == {
        "rect": (4, 3, 30, 20),
        "foreground": [[12, 10]],
        "background": [[1, 1], [44, 29]],
    }


def test_selected_segmentation_rejects_non_array_guide_points(monkeypatch):
    response = client.post(
        "/image/segment-selected",
        files={"file": ("source.png", make_png(), "image/png")},
        data={
            "x": "4", "y": "3", "width": "30", "height": "20",
            "foreground_points": '{"x": 12}',
        },
    )
    assert response.status_code == 400


def test_compose_transparent_layer_places_rgba_pixels_on_original_canvas():
    from api.image_editing import composite_transparent_layer
    source = Image.new("RGB", (20, 16), (10, 20, 30))
    layer = Image.new("RGBA", (4, 3), (220, 40, 10, 255))
    result = composite_transparent_layer(source, layer, 5, 6)
    assert result.mode == "RGB"
    assert result.size == source.size
    assert result.getpixel((5, 6)) == (220, 40, 10)
    assert result.getpixel((0, 0)) == (10, 20, 30)


def test_compose_layer_endpoint_returns_full_resolution_composite():
    source = make_png(size=(47, 31))
    layer_data = BytesIO()
    Image.new("RGBA", (8, 6), (0, 255, 0, 255)).save(layer_data, format="PNG")
    response = client.post(
        "/image/compose-layer",
        files={
            "file": ("source.png", source, "image/png"),
            "layer_file": ("layer_01.png", layer_data.getvalue(), "image/png"),
        },
        data={"x": "12", "y": "9"},
    )
    assert response.status_code == 200
    result = Image.open(BytesIO(response.content)).convert("RGB")
    assert result.size == (47, 31)
    assert result.getpixel((12, 9)) == (0, 255, 0)
    assert result.getpixel((0, 0)) == (180, 60, 30)
    assert response.headers["x-synvoraith-layer-composition"] == "rgba-alpha-composite"


def test_compose_layer_endpoint_rejects_out_of_bounds_layer():
    layer_data = BytesIO()
    Image.new("RGBA", (8, 6), (0, 255, 0, 255)).save(layer_data, format="PNG")
    response = client.post(
        "/image/compose-layer",
        files={
            "file": ("source.png", make_png(size=(47, 31)), "image/png"),
            "layer_file": ("layer.png", layer_data.getvalue(), "image/png"),
        },
        data={"x": "45", "y": "28"},
    )
    assert response.status_code == 400
    assert "within the original image boundaries" in response.json()["detail"]
