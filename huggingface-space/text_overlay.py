from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont


def _font(size: int, bold: bool = False):
    candidates = (
        [
            "C:/Windows/Fonts/arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/Library/Fonts/Arial Bold.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/Library/Fonts/Arial.ttf",
        ]
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_width: int, max_lines: int):
    words = text.split()
    lines = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if current and draw.textlength(candidate, font=font) > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        last = lines[-1]
        while last and draw.textlength(last + "…", font=font) > max_width:
            last = last[:-1]
        lines[-1] = last.rstrip() + "…"
    return lines


def render_text_overlay(image, headline="", subheading="", brand_name="", call_to_action="", text_color="White", logo=None, template=None, template_opacity=0.35):
    """Add optional crisp, editable poster copy to a generated PIL image."""
    fields = [
        (headline or "").strip(),
        (subheading or "").strip(),
        (brand_name or "").strip(),
        (call_to_action or "").strip(),
    ]
    headline, subheading, brand_name, call_to_action = fields
    if not any(fields) and logo is None and template is None:
        return image
    if len(headline) > 100 or len(subheading) > 180 or len(brand_name) > 50 or len(call_to_action) > 60:
        raise ValueError("Poster text exceeds the supported character limits.")
    if text_color not in {"White", "Black"}:
        raise ValueError("Text color must be White or Black.")

    if not isinstance(template_opacity, (int, float)) or not 0.0 <= float(template_opacity) <= 1.0:
        raise ValueError("Template opacity must be between 0 and 1.")

    base = image.convert("RGBA")
    width, height = base.size
    if template is not None and template_opacity > 0:
        template_layer = template.convert("RGBA")
        scale = max(width / template_layer.width, height / template_layer.height)
        resized_size = (
            max(width, round(template_layer.width * scale)),
            max(height, round(template_layer.height * scale)),
        )
        template_layer = template_layer.resize(resized_size, Image.Resampling.LANCZOS)
        left = (template_layer.width - width) // 2
        top = (template_layer.height - height) // 2
        template_layer = template_layer.crop((left, top, left + width, top + height))
        template_alpha = template_layer.getchannel("A").point(
            lambda value: round(value * float(template_opacity))
        )
        template_layer.putalpha(template_alpha)
        base = Image.alpha_composite(base, template_layer)
    margin = max(20, int(width * 0.055))
    panel_height = int(height * 0.46)
    panel_top = height - panel_height
    panel_color = (0, 0, 0, 178) if text_color == "White" else (255, 255, 255, 220)
    ink = (255, 255, 255, 255) if text_color == "White" else (20, 20, 20, 255)

    if any(fields):
        overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
        panel = ImageDraw.Draw(overlay)
        panel.rounded_rectangle(
            (margin // 2, panel_top, width - margin // 2, height - margin // 2),
            radius=max(12, int(width * 0.025)),
            fill=panel_color,
        )
        draw = ImageDraw.Draw(overlay)
        content_width = width - (margin * 2)
        y = panel_top + max(18, int(height * 0.035))
        headline_size = max(22, int(min(width, height) * 0.055))
        body_size = max(15, int(min(width, height) * 0.028))
        small_size = max(13, int(min(width, height) * 0.022))

        if headline:
            font = _font(headline_size, bold=True)
            for line in _wrap_text(draw, headline, font, content_width, 2):
                draw.text((margin, y), line, font=font, fill=ink)
                y += int(headline_size * 1.2)
        if subheading:
            y += max(4, int(height * 0.008))
            font = _font(body_size)
            for line in _wrap_text(draw, subheading, font, content_width, 3):
                draw.text((margin, y), line, font=font, fill=ink)
                y += int(body_size * 1.35)
        footer_parts = [part for part in (brand_name, call_to_action) if part]
        if footer_parts:
            y += max(8, int(height * 0.018))
            footer_font = _font(small_size, bold=True)
            footer_text = "   •   ".join(footer_parts)
            for line in _wrap_text(draw, footer_text, footer_font, content_width, 2):
                draw.text((margin, y), line, font=footer_font, fill=ink)
                y += int(small_size * 1.4)

        result = Image.alpha_composite(base, overlay)
    else:
        result = base
    if logo is not None:
        logo_image = logo.convert("RGBA")
        max_logo_size = (max(48, int(width * 0.18)), max(36, int(height * 0.12)))
        logo_image.thumbnail(max_logo_size, Image.Resampling.LANCZOS)
        pad = max(8, int(min(width, height) * 0.012))
        box_width = logo_image.width + pad * 2
        box_height = logo_image.height + pad * 2
        x = width - box_width - margin // 2
        y_logo = margin // 2
        logo_panel = Image.new("RGBA", (box_width, box_height), (0, 0, 0, 0))
        logo_panel_draw = ImageDraw.Draw(logo_panel)
        logo_panel_draw.rounded_rectangle(
            (0, 0, box_width - 1, box_height - 1),
            radius=max(8, int(min(width, height) * 0.012)),
            fill=(255, 255, 255, 232),
        )
        logo_panel.alpha_composite(logo_image, (pad, pad))
        result.alpha_composite(logo_panel, (x, y_logo))
    return result.convert("RGB")
