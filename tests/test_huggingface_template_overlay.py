from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SPEC = spec_from_file_location("hf_space_text_overlay", ROOT / "huggingface-space" / "text_overlay.py")
MODULE = module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_template_is_applied_without_optional_copy_or_logo():
    generated = Image.new("RGB", (64, 64), (0, 0, 0))
    template = Image.new("RGB", (64, 64), (255, 0, 0))

    result = MODULE.render_text_overlay(
        generated,
        template=template,
        template_opacity=0.5,
    )

    red, green, blue = result.getpixel((32, 32))
    assert 120 <= red <= 135
    assert green == 0
    assert blue == 0


def test_template_opacity_is_validated():
    generated = Image.new("RGB", (64, 64), (0, 0, 0))
    template = Image.new("RGB", (64, 64), (255, 0, 0))

    try:
        MODULE.render_text_overlay(generated, template=template, template_opacity=1.5)
    except ValueError as error:
        assert "between 0 and 1" in str(error)
    else:
        raise AssertionError("Invalid template opacity should be rejected")
