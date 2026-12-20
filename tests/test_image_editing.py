from PIL import Image
import pytest
from api.image_editing import PRESETS, apply_preset, extract_image_metadata, encode_png


def test_all_presets_return_rgb_and_keep_dimensions():
    source = Image.new("RGB", (73, 41), (90, 120, 160))
    for preset in PRESETS:
        result = apply_preset(source, preset)
        assert result.mode == "RGB"
        assert result.size == source.size


def test_unknown_preset_rejected():
    with pytest.raises(ValueError):
        apply_preset(Image.new("RGB", (8, 8)), "monochrome")


def test_metadata_extracts_palette_and_original_dimensions():
    source = Image.new("RGB", (80, 40), (200, 30, 10))
    data = extract_image_metadata(source)
    assert data["width"] == 80 and data["height"] == 40
    assert data["mode"] == "RGB"
    assert data["dominant_colors"][0]["hex"] == "#C81E0A"


def test_png_encoding_preserves_rgb():
    source = Image.new("RGB", (16, 12), (10, 100, 240))
    restored = Image.open(__import__("io").BytesIO(encode_png(source)))
    assert restored.mode == "RGB" and restored.size == (16, 12)
