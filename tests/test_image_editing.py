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

@pytest.mark.parametrize(
    "edit",
    [
        {"x": 1.5, "y": 2, "width": 10, "height": 8, "text": "OK"},
        {"x": True, "y": 2, "width": 10, "height": 8, "text": "OK"},
        {"x": 2, "y": 2, "width": "10", "height": 8, "text": "OK"},
        {"x": 2, "y": 2, "width": 10, "height": 8, "text": ["not", "text"]},
    ],
)
def test_text_replacement_rejects_coerced_payload_types(edit):
    from api.image_editing import replace_text_regions

    with pytest.raises(ValueError):
        replace_text_regions(Image.new("RGB", (40, 30), "white"), [edit])

def test_palette_replacement_can_be_limited_to_selected_region():
    from api.image_editing import replace_image_color

    source = Image.new("RGB", (8, 6), (255, 0, 0))
    edited, changed = replace_image_color(
        source, "#FF0000", "#00FF00", tolerance=0, region=(2, 1, 3, 4)
    )
    assert changed == 12
    assert edited.getpixel((3, 2)) == (0, 255, 0)
    assert edited.getpixel((0, 0)) == (255, 0, 0)


def test_palette_replacement_rejects_invalid_region():
    from api.image_editing import replace_image_color

    with pytest.raises(ValueError, match="within the image"):
        replace_image_color(
            Image.new("RGB", (8, 6), "red"),
            "#FF0000", "#00FF00", region=(6, 4, 3, 3)
        )


def test_foreground_segmentation_accepts_user_foreground_and_background_points():
    from PIL import ImageDraw
    from api.image_editing import extract_foreground

    source = Image.new("RGB", (160, 120), (25, 45, 70))
    ImageDraw.Draw(source).rectangle((42, 20, 118, 100), fill=(230, 90, 35))
    result = extract_foreground(
        source,
        rect=(30, 10, 100, 100),
        foreground_points=[(80, 60)],
        background_points=[(8, 8), (145, 110)],
    )
    assert result.mode == "RGBA"
    assert result.getchannel("A").getpixel((80, 60)) > 200
    assert result.getchannel("A").getpixel((8, 8)) < 40


def test_foreground_segmentation_rejects_out_of_bounds_guide_point():
    from api.image_editing import extract_foreground

    with pytest.raises(ValueError, match="stay within the image"):
        extract_foreground(
            Image.new("RGB", (80, 60), "white"),
            rect=(10, 10, 50, 40),
            foreground_points=[(80, 20)],
        )
