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


def extract_text_regions(image: Image.Image, min_confidence: float = 35.0) -> dict:
    """Extract OCR text and pixel bounding boxes using the free Tesseract engine."""
    try:
        import pytesseract
        from pytesseract import Output
        data = pytesseract.image_to_data(
            image.convert("RGB"), output_type=Output.DICT, config="--psm 11"
        )
    except ImportError as exc:
        raise RuntimeError("OCR dependency is unavailable; install pytesseract and Tesseract OCR.") from exc
    except Exception as exc:
        raise RuntimeError(
            "Tesseract OCR is not installed or could not process this image. "
            "Install the Tesseract system package and retry."
        ) from exc
    regions = []
    line_groups = {}
    item_count = len(data.get("text", []))
    for index, raw_text in enumerate(data.get("text", [])):
        value = str(raw_text).strip()
        try:
            confidence = float(data["conf"][index])
        except (KeyError, TypeError, ValueError):
            confidence = -1.0
        if not value or confidence < min_confidence:
            continue
        x, y = int(data["left"][index]), int(data["top"][index])
        width, height = int(data["width"][index]), int(data["height"][index])
        if width <= 0 or height <= 0:
            continue
        region = {"text": value, "confidence": round(confidence, 1),
                  "x": x, "y": y, "width": width, "height": height}
        regions.append(region)
        key = tuple(int(data.get(field, [0] * item_count)[index])
                    for field in ("block_num", "par_num", "line_num"))
        group = line_groups.setdefault(key, {"words": [], "left": x, "top": y,
                                             "right": x + width, "bottom": y + height,
                                             "confidence_total": 0.0})
        group["words"].append(value)
        group["left"] = min(group["left"], x)
        group["top"] = min(group["top"], y)
        group["right"] = max(group["right"], x + width)
        group["bottom"] = max(group["bottom"], y + height)
        group["confidence_total"] += confidence
    lines = []
    for group in line_groups.values():
        count = len(group["words"])
        lines.append({
            "text": " ".join(group["words"]),
            "confidence": round(group["confidence_total"] / count, 1),
            "x": group["left"], "y": group["top"],
            "width": group["right"] - group["left"],
            "height": group["bottom"] - group["top"],
            "word_count": count,
        })
    lines.sort(key=lambda item: (item["y"], item["x"]))
    return {"width": image.width, "height": image.height, "engine": "tesseract",
            "regions": regions, "lines": lines,
            "text": " ".join(item["text"] for item in regions)}

def extract_foreground(
    image: Image.Image,
    iterations: int = 5,
    rect: tuple[int, int, int, int] | None = None,
    foreground_points: list[tuple[int, int]] | None = None,
    background_points: list[tuple[int, int]] | None = None,
) -> Image.Image:
    """Estimate a foreground with GrabCut, optionally guided by user brush points.

    Foreground/background points are (x, y) coordinates in original-image pixels.
    This is interactive classical segmentation, not semantic object recognition.
    """
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Foreground segmentation requires opencv-python-headless.") from exc

    rgb = image.convert("RGB")
    width, height = rgb.size
    if width < 12 or height < 12:
        raise ValueError("Image must be at least 12 × 12 pixels for foreground segmentation.")
    # Work at a bounded size to avoid excessive CPU and memory for large uploads.
    scale = min(1.0, 1200.0 / max(width, height))
    work_size = (max(12, round(width * scale)), max(12, round(height * scale)))
    work = rgb.resize(work_size, Image.Resampling.LANCZOS) if work_size != rgb.size else rgb
    pixels = np.asarray(work, dtype=np.uint8)
    h, w = pixels.shape[:2]
    margin_x, margin_y = max(1, round(w * 0.035)), max(1, round(h * 0.035))
    if rect is None:
        grabcut_rect = (margin_x, margin_y, max(1, w - 2 * margin_x), max(1, h - 2 * margin_y))
    else:
        if len(rect) != 4 or any(isinstance(value, bool) or not isinstance(value, int) for value in rect):
            raise ValueError("Selected subject rectangle must contain four whole-number coordinates.")
        source_x, source_y, source_width, source_height = rect
        if source_width < 2 or source_height < 2 or source_x < 0 or source_y < 0 or source_x + source_width > width or source_y + source_height > height:
            raise ValueError("Selected subject rectangle must be at least 2 × 2 pixels and stay within the image.")
        left = max(1, round(source_x * scale))
        top = max(1, round(source_y * scale))
        right = min(w - 1, round((source_x + source_width) * scale))
        bottom = min(h - 1, round((source_y + source_height) * scale))
        if right - left < 2 or bottom - top < 2:
            raise ValueError("Selected subject rectangle is too small at the processing resolution.")
        grabcut_rect = (left, top, right - left, bottom - top)
    foreground_points = foreground_points or []
    background_points = background_points or []
    if len(foreground_points) > 500 or len(background_points) > 500:
        raise ValueError("Use no more than 500 foreground and 500 background guide points.")
    mask = np.zeros((h, w), np.uint8)
    left, top, rect_width, rect_height = grabcut_rect
    mask[top:top + rect_height, left:left + rect_width] = cv2.GC_PR_FGD
    # Pixels outside the user rectangle are definite background.
    for label, points in ((cv2.GC_FGD, foreground_points), (cv2.GC_BGD, background_points)):
        for point in points:
            if (not isinstance(point, (tuple, list)) or len(point) != 2
                    or any(isinstance(value, bool) or not isinstance(value, int) for value in point)):
                raise ValueError("Guide points must be pairs of whole-number x, y coordinates.")
            point_x, point_y = point
            if point_x < 0 or point_y < 0 or point_x >= width or point_y >= height:
                raise ValueError("Guide points must stay within the image.")
            px, py = round(point_x * scale), round(point_y * scale)
            px, py = min(w - 1, px), min(h - 1, py)
            cv2.circle(mask, (px, py), max(2, round(7 * scale)), label, thickness=-1)
    if foreground_points and not np.any(mask == cv2.GC_FGD):
        raise ValueError("At least one foreground guide point is required.")
    if background_points and not np.any(mask == cv2.GC_BGD):
        raise ValueError("At least one background guide point is required.")
    background_model = np.zeros((1, 65), np.float64)
    foreground_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(pixels, mask, None, background_model, foreground_model,
                    max(1, min(int(iterations), 8)), cv2.GC_INIT_WITH_MASK)
    except cv2.error as exc:
        raise RuntimeError("Foreground estimation failed. Try an image with a clearer central subject.") from exc
    alpha = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    # Remove isolated speckles and soften only the mask boundary.
    kernel = np.ones((3, 3), np.uint8)
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_OPEN, kernel)
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0.7)
    if alpha.shape[1] != width or alpha.shape[0] != height:
        alpha = cv2.resize(alpha, (width, height), interpolation=cv2.INTER_CUBIC)
    rgba = np.dstack((np.asarray(rgb, dtype=np.uint8), alpha.clip(0, 255).astype(np.uint8)))
    return Image.fromarray(rgba, mode="RGBA")


def replace_text_regions(image: Image.Image, edits: list[dict]) -> Image.Image:
    """Inpaint selected OCR boxes, then draw replacement text on the restored image.

    This is a practical baseline: OpenCV reconstructs local background texture,
    while replacement typography is newly rendered and will not exactly preserve
    the source font, kerning, or effects.
    """
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Text replacement requires opencv-python-headless.") from exc
    if not isinstance(edits, list) or not edits or len(edits) > 100:
        raise ValueError("Provide between 1 and 100 text-region edits.")
    rgb = image.convert("RGB")
    width, height = rgb.size
    source = np.asarray(rgb, dtype=np.uint8)
    mask = np.zeros((height, width), dtype=np.uint8)
    normalized = []
    for index, edit in enumerate(edits):
        if not isinstance(edit, dict):
            raise ValueError(f"Edit {index + 1} must be an object.")
        required = ("x", "y", "width", "height", "text")
        if any(field not in edit for field in required):
            raise ValueError(f"Edit {index + 1} needs x, y, width, height, and text.")
        coordinates = (edit["x"], edit["y"], edit["width"], edit["height"])
        if any(isinstance(value, bool) or not isinstance(value, int) for value in coordinates):
            raise ValueError(f"Edit {index + 1} coordinates and dimensions must be whole numbers.")
        x, y, box_width, box_height = coordinates
        replacement = edit["text"]
        if not isinstance(replacement, str):
            raise ValueError(f"Replacement text {index + 1} must be a string.")
        if len(replacement) > 500:
            raise ValueError(f"Replacement text {index + 1} must be 500 characters or fewer.")
        if box_width < 1 or box_height < 1 or x < 0 or y < 0 or x + box_width > width or y + box_height > height:
            raise ValueError(f"Edit {index + 1} is outside the image bounds.")
        pad = max(2, round(min(box_width, box_height) * 0.16))
        left, top = max(0, x - pad), max(0, y - pad)
        right, bottom = min(width, x + box_width + pad), min(height, y + box_height + pad)
        cv2.rectangle(mask, (left, top), (right - 1, bottom - 1), 255, thickness=-1)
        normalized.append((x, y, box_width, box_height, replacement))
    # A small dilation removes anti-aliased glyph remnants around OCR boxes.
    mask = cv2.dilate(mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
    restored = cv2.inpaint(cv2.cvtColor(source, cv2.COLOR_RGB2BGR), mask, 3, cv2.INPAINT_TELEA)
    result = Image.fromarray(cv2.cvtColor(restored, cv2.COLOR_BGR2RGB))
    from PIL import ImageDraw, ImageFont
    draw = ImageDraw.Draw(result)
    try:
        font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        if not __import__("os").path.exists(font_path):
            font_path = None
    except Exception:
        font_path = None
    for x, y, box_width, box_height, replacement in normalized:
        if not replacement:
            continue
        font_size = max(6, round(box_height * 0.82))
        def load_replacement_font(size):
            if font_path:
                return ImageFont.truetype(font_path, size)
            try:
                return ImageFont.load_default(size=size)
            except TypeError:
                return ImageFont.load_default()

        font = load_replacement_font(font_size)
        # Shrink replacement typography to fit the detected source box instead of
        # allowing a long replacement to spill into neighbouring design elements.
        while font_size > 6:
            bounds = draw.textbbox((0, 0), replacement, font=font)
            if bounds[2] - bounds[0] <= box_width and bounds[3] - bounds[1] <= box_height:
                break
            font_size -= 1
            font = load_replacement_font(font_size)
        # At the minimum supported size, clip by characters rather than painting
        # outside the OCR region when even the smallest font cannot fit.
        fitted_text = replacement
        while fitted_text and draw.textbbox((0, 0), fitted_text, font=font)[2] > box_width:
            fitted_text = fitted_text[:-1]
        if fitted_text != replacement and len(fitted_text) > 1:
            fitted_text = fitted_text[:-1] + "…"
        # Pick a contrasting neutral ink from the original pixels around the box.
        x0, y0 = max(0, x - 3), max(0, y - 3)
        x1, y1 = min(width, x + box_width + 3), min(height, y + box_height + 3)
        patch = source[y0:y1, x0:x1]
        luminance = float(np.mean(patch @ np.array([0.2126, 0.7152, 0.0722])))
        ink = (20, 20, 20) if luminance > 145 else (245, 245, 245)
        draw.text((x, y), fitted_text, fill=ink, font=font, anchor="lt",
                  stroke_width=0)
    return result



def replace_image_color(
    image: Image.Image,
    source_hex: str,
    target_hex: str,
    tolerance: int = 24,
    region: tuple[int, int, int, int] | None = None,
) -> tuple[Image.Image, int]:
    """Replace pixels near a selected RGB colour, optionally inside a source-image rectangle."""
    import re
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Colour replacement requires numpy.") from exc

    def parse_hex(value: str, field: str) -> tuple[int, int, int]:
        if not isinstance(value, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
            raise ValueError(f"{field} must be a six-digit hex colour such as #FF8800.")
        return tuple(int(value[index:index + 2], 16) for index in (1, 3, 5))

    source = np.asarray(parse_hex(source_hex, "source_hex"), dtype=np.int16)
    target = parse_hex(target_hex, "target_hex")
    if isinstance(tolerance, bool) or not isinstance(tolerance, int) or not 0 <= tolerance <= 100:
        raise ValueError("tolerance must be a whole number between 0 and 100.")

    pixels = np.asarray(image.convert("RGB"), dtype=np.int16)
    distance_squared = np.sum((pixels - source) ** 2, axis=2)
    mask = distance_squared <= tolerance ** 2
    if region is not None:
        if (not isinstance(region, tuple) or len(region) != 4
                or any(isinstance(value, bool) or not isinstance(value, int) for value in region)):
            raise ValueError("region must contain four whole-number coordinates.")
        x, y, width, height = region
        if width < 1 or height < 1 or x < 0 or y < 0 or x + width > image.width or y + height > image.height:
            raise ValueError("Colour replacement region must stay within the image boundaries.")
        region_mask = np.zeros(mask.shape, dtype=bool)
        region_mask[y:y + height, x:x + width] = True
        mask &= region_mask
    result = pixels.copy()
    result[mask] = np.asarray(target, dtype=np.int16)
    return Image.fromarray(result.astype("uint8"), mode="RGB"), int(mask.sum())



def remove_image_region(
    image: Image.Image,
    x: int,
    y: int,
    width: int,
    height: int,
    inpaint_radius: int = 5,
) -> tuple[Image.Image, int]:
    """Inpaint a user-selected rectangular area; selection is manual, not semantic."""
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Region removal requires opencv-python-headless and numpy.") from exc

    values = (x, y, width, height, inpaint_radius)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
        raise ValueError("Region coordinates, dimensions, and radius must be whole numbers.")
    if width < 1 or height < 1:
        raise ValueError("Selected region must have a positive width and height.")
    if x < 0 or y < 0 or x + width > image.width or y + height > image.height:
        raise ValueError("Selected region must stay within the image boundaries.")
    if not 1 <= inpaint_radius <= 25:
        raise ValueError("Inpaint radius must be between 1 and 25 pixels.")

    pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
    mask = np.zeros((image.height, image.width), dtype=np.uint8)
    mask[y:y + height, x:x + width] = 255
    restored = cv2.inpaint(pixels, mask, float(inpaint_radius), cv2.INPAINT_TELEA)
    return Image.fromarray(restored, mode="RGB"), width * height



def composite_transparent_layer(
    image: Image.Image, layer: Image.Image, x: int, y: int
) -> Image.Image:
    """Place a transparent PNG layer at source-canvas pixel coordinates."""
    if any(isinstance(value, bool) or not isinstance(value, int) for value in (x, y)):
        raise ValueError("Layer placement x and y must be whole-number pixel coordinates.")
    if x < 0 or y < 0 or layer.width < 1 or layer.height < 1:
        raise ValueError("Layer placement must use non-negative coordinates and a non-empty layer.")
    if x + layer.width > image.width or y + layer.height > image.height:
        raise ValueError("Placed layer must stay within the original image boundaries.")
    if layer.mode != "RGBA":
        raise ValueError("Uploaded layer must be a transparent RGBA PNG.")
    canvas = image.convert("RGBA")
    canvas.alpha_composite(layer, (x, y))
    return canvas.convert("RGB")


def export_color_layers(image: Image.Image, clusters: int = 8, min_area_ratio: float = 0.004, max_layers: int = 24) -> bytes:
    """Export approximate connected colour regions as separate transparent PNG layers in a ZIP.

    This is unsupervised colour segmentation, not semantic logo/object detection.
    """
    import json
    import zipfile
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Layer extraction requires opencv-python-headless and numpy.") from exc
    if isinstance(clusters, bool) or not isinstance(clusters, int) or not 2 <= clusters <= 16:
        raise ValueError("clusters must be a whole number between 2 and 16.")
    if not 0 < min_area_ratio <= 0.1:
        raise ValueError("min_area_ratio must be greater than 0 and at most 0.1.")

    rgb = image.convert("RGB")
    width, height = rgb.size
    scale = min(1.0, 900.0 / max(width, height))
    work_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    work = rgb.resize(work_size, Image.Resampling.BILINEAR) if work_size != rgb.size else rgb
    pixels = np.asarray(work, dtype=np.uint8)
    lab = cv2.cvtColor(pixels, cv2.COLOR_RGB2LAB)
    samples = lab.reshape((-1, 3)).astype(np.float32)
    cv2.setRNGSeed(17)
    _, labels, centers = cv2.kmeans(samples, clusters, None,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 1.0),
        1, cv2.KMEANS_PP_CENTERS)
    label_map = labels.reshape((work_size[1], work_size[0]))
    if work_size != (width, height):
        label_map = cv2.resize(label_map, (width, height), interpolation=cv2.INTER_NEAREST)

    source = np.asarray(rgb, dtype=np.uint8)
    minimum_area = max(16, int(width * height * min_area_ratio))
    components = []
    for cluster_id in range(clusters):
        binary = (label_map == cluster_id).astype(np.uint8)
        count, component_map, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        for component_id in range(1, count):
            x, y, w, h, area = (int(value) for value in stats[component_id])
            if area < minimum_area:
                continue
            components.append((area, cluster_id, component_map[y:y+h, x:x+w] == component_id, x, y, w, h))
    components.sort(key=lambda item: item[0], reverse=True)
    components = components[:max_layers]
    if not components:
        raise ValueError("No sufficiently large colour regions were found. Try a simpler image.")

    manifest = {"width": width, "height": height, "method": "lab-kmeans-connected-components",
                "semantic_recognition": False, "layers": []}
    archive = BytesIO()
    preview_tiles = []
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for index, (area, cluster_id, component_mask, x, y, w, h) in enumerate(components, 1):
            rgba = np.zeros((h, w, 4), dtype=np.uint8)
            rgba[:, :, :3] = source[y:y+h, x:x+w]
            rgba[:, :, 3] = (component_mask.astype(np.uint8) * 255)
            layer = Image.fromarray(rgba, mode="RGBA")
            output = BytesIO()
            layer.save(output, format="PNG", optimize=True)
            filename = f"layer_{index:02d}.png"
            bundle.writestr(filename, output.getvalue())
            pixels_in_layer = source[y:y+h, x:x+w][component_mask]
            mean = pixels_in_layer.mean(axis=0).round().astype(int).tolist()
            preview_tiles.append((layer.copy(), index, mean, int(area)))
            manifest["layers"].append({
                "id": f"layer_{index:02d}",
                "file": filename,
                "cluster_id": int(cluster_id),
                "x": x, "y": y, "width": w, "height": h,
                "area_pixels": int(area),
                "coverage_ratio": round(float(area) / float(width * height), 6),
                "center": {"x": round(x + w / 2.0, 2), "y": round(y + h / 2.0, 2)},
                "normalized_bounds": {
                    "x": round(x / width, 6), "y": round(y / height, 6),
                    "width": round(w / width, 6), "height": round(h / height, 6),
                },
                "mean_color": "#{:02X}{:02X}{:02X}".format(*mean),
            })
        # A labelled contact sheet lets users inspect and identify extracted regions
        # before opening individual transparent PNGs in an external layer editor.
        from PIL import ImageDraw, ImageFont
        columns = 4
        tile_width, tile_height = 180, 156
        rows = (len(preview_tiles) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * tile_width, rows * tile_height), (31, 37, 48))
        draw = ImageDraw.Draw(sheet)
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
        except OSError:
            font = ImageFont.load_default()
        for layer_image, layer_number, mean_color, area in preview_tiles:
            tile_x = ((layer_number - 1) % columns) * tile_width
            tile_y = ((layer_number - 1) // columns) * tile_height
            checker = Image.new("RGB", (160, 112), (224, 224, 224))
            checker_draw = ImageDraw.Draw(checker)
            for yy in range(0, 112, 16):
                for xx in range(0, 160, 16):
                    if (xx // 16 + yy // 16) % 2:
                        checker_draw.rectangle((xx, yy, xx + 15, yy + 15), fill=(190, 190, 190))
            thumb = layer_image.copy()
            thumb.thumbnail((156, 108), Image.Resampling.LANCZOS)
            checker.alpha_composite(thumb, ((160 - thumb.width) // 2, (112 - thumb.height) // 2)) if checker.mode == "RGBA" else checker.paste(thumb, ((160 - thumb.width) // 2, (112 - thumb.height) // 2), thumb)
            sheet.paste(checker, (tile_x + 10, tile_y + 5))
            draw.text((tile_x + 10, tile_y + 120), f"Layer {layer_number:02d}  #{mean_color[0]:02X}{mean_color[1]:02X}{mean_color[2]:02X}", fill=(245, 245, 245), font=font)
            draw.text((tile_x + 10, tile_y + 138), f"{area:,} pixels", fill=(185, 195, 210), font=font)
        preview_output = BytesIO()
        sheet.save(preview_output, format="PNG", optimize=True)
        bundle.writestr("layer_index.png", preview_output.getvalue())
        bundle.writestr("manifest.json", json.dumps(manifest, indent=2))
    return archive.getvalue()
