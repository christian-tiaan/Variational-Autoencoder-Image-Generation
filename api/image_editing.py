"""Source-preserving RGB image edits for arbitrary user uploads.

These deterministic edits retain the uploaded composition and are deliberately
separate from generative-model output. They do not claim to rewrite text or
reconstruct hidden image regions.
"""
from __future__ import annotations
from collections import Counter
from io import BytesIO
from PIL import Image, ImageEnhance, ImageFilter, ImageOps


PRESETS = ("natural", "vivid", "warm", "cool", "bright", "crisp")


def apply_preset(image: Image.Image, preset: str) -> Image.Image:
    if preset not in PRESETS:
        raise ValueError(f"preset must be one of: {', '.join(PRESETS)}")
    result = image.convert("RGB")
    if preset == "natural":
        return result.copy()
    if preset == "vivid":
        result = ImageEnhance.Color(result).enhance(1.28)
        result = ImageEnhance.Contrast(result).enhance(1.08)
    elif preset == "warm":
        r, g, b = result.split()
        result = Image.merge("RGB", (r.point(lambda x: min(255, int(x * 1.06 + 3))),
                                     g.point(lambda x: min(255, int(x * 1.015))),
                                     b.point(lambda x: int(x * 0.94))))
    elif preset == "cool":
        r, g, b = result.split()
        result = Image.merge("RGB", (r.point(lambda x: int(x * 0.94)),
                                     g.point(lambda x: min(255, int(x * 1.01))),
                                     b.point(lambda x: min(255, int(x * 1.07 + 2)))))
    elif preset == "bright":
        result = ImageEnhance.Brightness(result).enhance(1.12)
        result = ImageEnhance.Contrast(result).enhance(1.03)
    elif preset == "crisp":
        result = ImageEnhance.Contrast(result).enhance(1.12)
        result = result.filter(ImageFilter.UnsharpMask(radius=1.2, percent=115, threshold=3))
    return result


def extract_image_metadata(image: Image.Image, palette_size: int = 6) -> dict:
    rgb = image.convert("RGB")
    sample = rgb.copy()
    sample.thumbnail((256, 256))
    quantized = sample.quantize(colors=palette_size, method=Image.Quantize.MEDIANCUT)
    colors = quantized.getcolors(maxcolors=palette_size * 256) or []
    palette = quantized.getpalette() or []
    colors.sort(reverse=True)
    dominant = []
    total = max(1, sum(count for count, _ in colors))
    for count, index in colors[:palette_size]:
        offset = index * 3
        if offset + 2 < len(palette):
            red, green, blue = palette[offset:offset + 3]
            dominant.append({"hex": f"#{red:02X}{green:02X}{blue:02X}",
                             "share": round(count / total, 4)})
    return {"width": rgb.width, "height": rgb.height, "mode": "RGB",
            "dominant_colors": dominant}


def encode_png(image: Image.Image) -> bytes:
    output = BytesIO()
    image.save(output, format="PNG", optimize=True)
    return output.getvalue()
