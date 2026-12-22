"""Small FastAPI inference service for the unified autoencoder.

The service downloads and verifies the published Fashion-MNIST checkpoint, loads it on CPU, and exposes health and model readiness.
"""
from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CHECKPOINT = Path(os.getenv("MODEL_CHECKPOINT", str(ROOT / "outputs" / "variational_denoising_autoencoder.pth")))
CHECKPOINT_URL = os.getenv(
    "MODEL_CHECKPOINT_URL",
    "https://github.com/christian-tiaan/Variational-Autoencoder-Image-Generation/releases/download/fashion-mnist-model/variational_denoising_autoencoder.pth",
)
CHECKPOINT_SHA256 = "892a15e11e73093060e84223e735874353944598b242ba146b39cee7fd12b441"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000


SUPPORTED_OUTPUT_SIZES = (28, 112, 224, 448)


def validate_output_size(output_size: int) -> int:
    if output_size not in SUPPORTED_OUTPUT_SIZES:
        raise HTTPException(
            status_code=400,
            detail=f"output_size must be one of {', '.join(map(str, SUPPORTED_OUTPUT_SIZES))}.",
        )
    return output_size


def render_image_grid(images, output_size: int) -> Image.Image:
    """Render model-native 28px samples at a selectable export size."""
    validate_output_size(output_size)
    count = len(images)
    columns = min(count, 4)
    rows = (count + columns - 1) // columns
    grid = Image.new("L", (columns * output_size, rows * output_size))
    for index, item in enumerate(images):
        tile = Image.fromarray(item[0], mode="L")
        if output_size != 28:
            tile = tile.resize((output_size, output_size), Image.Resampling.LANCZOS)
        grid.paste(tile, ((index % columns) * output_size, (index // columns) * output_size))
    return grid
MIME_FORMATS = {
    "image/png": "PNG",
    "image/jpeg": "JPEG",
    "image/webp": "WEBP",
    "image/bmp": "BMP",
}
ALLOWED_ORIGINS = [
    item.strip()
    for item in os.getenv(
        "CORS_ORIGINS",
        "https://synvoraith-unified-autoencoder.onrender.com,http://localhost:8000",
    ).split(",")
    if item.strip()
]

app = FastAPI(
    title="Synvoraith Unified Autoencoder API",
    version="0.1.0",
    description="Inference API for image generation and denoising. Model inference is enabled only when a trained checkpoint is configured.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
    expose_headers=["X-Synvoraith-Resolved-Category"],
)

_model: Any = None
_device: Any = None
_checkpoint_error: str | None = None


CLASS_CHECKPOINT = Path(os.getenv("CLASS_CONDITIONAL_MODEL_CHECKPOINT", str(ROOT / "outputs" / "class_conditional" / "class_conditional_vae.pth")))
CLASS_CHECKPOINT_URL = os.getenv(
    "CLASS_CONDITIONAL_MODEL_URL",
    "https://github.com/christian-tiaan/Variational-Autoencoder-Image-Generation/releases/download/fashion-mnist-class-conditional/class_conditional_vae.pth",
)
CLASS_CHECKPOINT_SHA256 = os.getenv("CLASS_CONDITIONAL_MODEL_SHA256", "").strip().lower()
_class_model: Any = None
_class_checkpoint_error: str | None = None


try:
    from .prompt_categories import resolve_prompt
except ImportError:  # Support running the API as a top-level module on Render.
    from prompt_categories import resolve_prompt


@app.post("/generate/prompt")
def generate_from_prompt(prompt: str, count: int = 1, output_size: int = 28):
    """Generate from a supported clothing prompt via category-conditioned VAE."""
    if count < 1 or count > 16:
        raise HTTPException(status_code=400, detail="count must be between 1 and 16.")
    validate_output_size(output_size)
    try:
        class_id, class_name = resolve_prompt(prompt)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    model = load_class_conditional_model()
    import torch
    labels = torch.full((count,), class_id, dtype=torch.long)
    with torch.inference_mode():
        images = model.generate(labels).cpu().numpy()
    images = (images.clip(0.0, 1.0) * 255).astype("uint8")
    grid = render_image_grid(images, output_size)
    output = io.BytesIO()
    grid.save(output, format="PNG")
    output.seek(0)
    return StreamingResponse(
        output,
        media_type="image/png",
        headers={"Cache-Control": "no-store", "X-Synvoraith-Resolved-Category": class_name},
    )


def ensure_class_checkpoint() -> bool:
    """Download the separate class model only when a pinned SHA-256 is configured."""
    global _class_checkpoint_error
    if CLASS_CHECKPOINT.is_file():
        if not CLASS_CHECKPOINT_SHA256:
            _class_checkpoint_error = "CLASS_CONDITIONAL_MODEL_SHA256 is not configured."
            return False
        import hashlib
        digest = hashlib.sha256(CLASS_CHECKPOINT.read_bytes()).hexdigest()
        if digest != CLASS_CHECKPOINT_SHA256:
            CLASS_CHECKPOINT.unlink(missing_ok=True)
            _class_checkpoint_error = "Class-conditional checkpoint SHA-256 mismatch."
            return False
        return True
    if not CLASS_CHECKPOINT_SHA256:
        _class_checkpoint_error = "Class-conditional model has not been published and pinned yet."
        return False
    import hashlib
    import urllib.request
    try:
        CLASS_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
        import tempfile
        with tempfile.NamedTemporaryFile(
            prefix=CLASS_CHECKPOINT.name + ".", suffix=".download",
            dir=CLASS_CHECKPOINT.parent, delete=False
        ) as target:
            temporary = Path(target.name)
            request = urllib.request.Request(CLASS_CHECKPOINT_URL, headers={"User-Agent": "Synvoraith-Unified-Autoencoder/1.0"})
            with urllib.request.urlopen(request, timeout=30) as response:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    target.write(chunk)
        digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
        if digest != CLASS_CHECKPOINT_SHA256:
            raise ValueError("Class-conditional checkpoint SHA-256 mismatch.")
        temporary.replace(CLASS_CHECKPOINT)
        _class_checkpoint_error = None
        return True
    except Exception as exc:
        if "temporary" in locals():
            temporary.unlink(missing_ok=True)
        _class_checkpoint_error = f"{type(exc).__name__}: {exc}"
        return False


def load_class_conditional_model():
    global _class_model, _class_checkpoint_error
    if _class_model is not None:
        return _class_model
    if not ensure_class_checkpoint():
        raise HTTPException(status_code=503, detail="Class-conditioned generation is not ready yet.")
    try:
        import torch
        from class_conditional_architecture import ClassConditionalVAE
        payload = torch.load(CLASS_CHECKPOINT, map_location="cpu", weights_only=True)
        if payload.get("dataset") != "fashion" or int(payload.get("num_classes", 0)) != 10:
            raise ValueError("Checkpoint metadata does not match the ten Fashion-MNIST classes.")
        model = ClassConditionalVAE(latent_dim=int(payload.get("latent_dim", 16)), num_classes=10)
        model.load_state_dict(payload["model_state_dict"])
        model.eval()
        _class_model = model
        _class_checkpoint_error = None
        return model
    except Exception as exc:
        _class_checkpoint_error = f"{type(exc).__name__}: {exc}"
        raise HTTPException(status_code=503, detail="Class-conditional checkpoint could not be loaded.") from exc


@app.get("/class-conditional/status")
def class_conditional_status():
    available = ensure_class_checkpoint()
    return {
        "available": available,
        "loaded": _class_model is not None,
        "classes": [
            "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
            "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
        ],
        "message": "Class-conditional Fashion-MNIST generation is ready." if available else "Class-conditional checkpoint is not configured yet.",
        "error": _class_checkpoint_error,
    }


@app.post("/generate/class-conditional")
def generate_class_conditional(class_id: int, count: int = 1, output_size: int = 28):
    if class_id < 0 or class_id > 9:
        raise HTTPException(status_code=400, detail="class_id must be between 0 and 9.")
    if count < 1 or count > 16:
        raise HTTPException(status_code=400, detail="count must be between 1 and 16.")
    validate_output_size(output_size)
    model = load_class_conditional_model()
    import torch
    labels = torch.full((count,), class_id, dtype=torch.long)
    with torch.inference_mode():
        images = model.generate(labels).cpu().numpy()
    images = (images.clip(0.0, 1.0) * 255).astype("uint8")
    grid = render_image_grid(images, output_size)
    output = io.BytesIO()
    grid.save(output, format="PNG")
    output.seek(0)
    return StreamingResponse(output, media_type="image/png", headers={"Cache-Control": "no-store"})


def ensure_checkpoint() -> bool:
    """Fetch the small, versioned public release checkpoint when not on disk."""
    global _checkpoint_error
    if CHECKPOINT.is_file():
        return True
    import hashlib
    import urllib.request

    try:
        CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
        import tempfile
        with tempfile.NamedTemporaryFile(
            prefix=CHECKPOINT.name + ".", suffix=".download",
            dir=CHECKPOINT.parent, delete=False
        ) as target:
            temporary = Path(target.name)
            request = urllib.request.Request(CHECKPOINT_URL, headers={"User-Agent": "Synvoraith-Unified-Autoencoder/1.0"})
            with urllib.request.urlopen(request, timeout=30) as response:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    target.write(chunk)
        digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
        if digest != CHECKPOINT_SHA256:
            raise ValueError("Downloaded checkpoint SHA-256 did not match the published release asset.")
        temporary.replace(CHECKPOINT)
        _checkpoint_error = None
        return True
    except Exception as exc:
        if "temporary" in locals():
            temporary.unlink(missing_ok=True)
        _checkpoint_error = f"{type(exc).__name__}: {exc}"
        return False


def load_model():
    global _model, _device, _checkpoint_error
    if _model is not None:
        return _model
    if not ensure_checkpoint():
        raise HTTPException(
            status_code=503,
            detail="The published model checkpoint could not be downloaded. Check API outbound access and service logs.",
        )
    try:
        import torch
        from model_architecture import VariationalDenoisingAutoencoder

        _device = torch.device("cpu")
        payload = torch.load(CHECKPOINT, map_location=_device, weights_only=True)
        latent_dim = int(payload.get("latent_dim", 16))
        model = VariationalDenoisingAutoencoder(latent_dim=latent_dim)
        model.load_state_dict(payload["model_state_dict"])
        model.to(_device)
        model.eval()
        _model = model
        _checkpoint_error = None
        return _model
    except HTTPException:
        raise
    except Exception as exc:
        _checkpoint_error = f"{type(exc).__name__}: {exc}"
        raise HTTPException(status_code=503, detail="The configured checkpoint could not be loaded. Check model compatibility and service logs.") from exc


@app.get("/")
def root():
    return {"service": "Synvoraith Unified Autoencoder API", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    return {"status": "ok", "service": "unified-autoencoder-api"}


@app.get("/model/status")
def model_status():
    available = ensure_checkpoint()
    if available and _model is None:
        try:
            load_model()
        except HTTPException:
            pass
    loaded = _model is not None
    return {
        "available": available,
        "loaded": loaded,
        "checkpoint_configured": True,
        "checkpoint_path_exists": CHECKPOINT.is_file(),
        "message": (
            "Fashion-MNIST checkpoint downloaded, checksum verified, and model loaded on CPU."
            if loaded
            else "Checkpoint is present but model loading has not succeeded."
            if available
            else "API is online, but the published checkpoint could not be downloaded."
        ),
        "error": _checkpoint_error,
    }


@app.post("/generate")
def generate(count: int = 1, output_size: int = 28):
    if count < 1 or count > 16:
        raise HTTPException(status_code=400, detail="count must be between 1 and 16.")
    validate_output_size(output_size)
    model = load_model()
    import torch
    import numpy as np

    with torch.inference_mode():
        images = model.generate(count, device=_device).cpu().numpy()
    images = (images.clip(0.0, 1.0) * 255).astype("uint8")
    grid = render_image_grid(images, output_size)
    output = io.BytesIO()
    grid.save(output, format="PNG")
    output.seek(0)
    return StreamingResponse(output, media_type="image/png", headers={"Cache-Control": "no-store"})


@app.post("/denoise")
async def denoise(file: UploadFile = File(...), output_size: int = 28):
    validate_output_size(output_size)
    expected_format = MIME_FORMATS.get(file.content_type or "")
    if expected_format is None:
        raise HTTPException(status_code=415, detail="Upload a PNG, JPEG, WEBP, or BMP image.")
    # Read at most one byte beyond the limit so oversized uploads are rejected
    # without buffering an unbounded request body in application memory.
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 5 MB or smaller.")
    if not raw:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    try:
        with Image.open(io.BytesIO(raw)) as source:
            width, height = source.size
            if width < 1 or height < 1 or width * height > MAX_IMAGE_PIXELS:
                raise HTTPException(status_code=413, detail="Image dimensions must not exceed 20 megapixels.")
            if source.format != expected_format:
                raise HTTPException(status_code=415, detail="The file content does not match its declared image type.")
            source.load()
            image = source.convert("L").resize((28, 28))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.") from exc

    model = load_model()
    import numpy as np
    import torch
    array = np.asarray(image, dtype="float32") / 255.0
    tensor = torch.from_numpy(array).unsqueeze(0).unsqueeze(0).to(_device)
    with torch.inference_mode():
        result = model.denoise(tensor).cpu()
    output = io.BytesIO()
    denoised = (result.numpy()[0, 0].clip(0.0, 1.0) * 255).astype("uint8")
    denoised_image = Image.fromarray(denoised, mode="L")
    if output_size != 28:
        denoised_image = denoised_image.resize((output_size, output_size), Image.Resampling.LANCZOS)
    denoised_image.save(output, format="PNG")
    output.seek(0)
    return StreamingResponse(output, media_type="image/png", headers={"Cache-Control": "no-store"})


# Source-preserving RGB image tools for arbitrary uploaded images.
try:
    from .image_editing import PRESETS, apply_preset, encode_png, extract_image_metadata, extract_text_regions, extract_foreground, replace_text_regions, replace_image_color, remove_image_region, export_color_layers, composite_transparent_layer
except ImportError:
    from image_editing import PRESETS, apply_preset, encode_png, extract_image_metadata, extract_text_regions, extract_foreground, replace_text_regions, replace_image_color, remove_image_region, export_color_layers, composite_transparent_layer


async def _read_rgb_upload(file: UploadFile) -> Image.Image:
    expected_format = MIME_FORMATS.get(file.content_type or "")
    if expected_format is None:
        raise HTTPException(status_code=415, detail="Upload a PNG, JPEG, WEBP, or BMP image.")
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 5 MB or smaller.")
    if not raw:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    try:
        with Image.open(io.BytesIO(raw)) as source:
            if source.format != expected_format:
                raise HTTPException(status_code=415, detail="The file content does not match its declared image type.")
            # Apply camera orientation before validating dimensions and returning pixel coordinates.
            oriented = ImageOps.exif_transpose(source)
            width, height = oriented.size
            if width < 1 or height < 1 or width * height > MAX_IMAGE_PIXELS:
                raise HTTPException(status_code=413, detail="Image dimensions must not exceed 20 megapixels.")
            oriented.load()
            return oriented.convert("RGB")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.") from exc


@app.post("/image/analyze")
async def analyze_uploaded_image(file: UploadFile = File(...)):
    """Inspect any uploaded image and return its dimensions and dominant RGB palette."""
    image = await _read_rgb_upload(file)
    return extract_image_metadata(image)


@app.post("/image/segment")
async def segment_uploaded_image(file: UploadFile = File(...)):
    """Return an approximate transparent foreground cutout using GrabCut."""
    image = await _read_rgb_upload(file)
    try:
        cutout = extract_foreground(image)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    output = io.BytesIO()
    cutout.save(output, format="PNG", optimize=True)
    output.seek(0)
    return StreamingResponse(output, media_type="image/png",
                             headers={"Cache-Control": "no-store",
                                      "X-Synvoraith-Segmentation": "grabcut-approximate"})


@app.post("/image/extract-text")
async def extract_uploaded_image_text(file: UploadFile = File(...)):
    """Return word-level OCR boxes and grouped editable text-line boxes in source pixels."""
    image = await _read_rgb_upload(file)
    try:
        return extract_text_regions(image)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/image/replace-text")
async def replace_uploaded_image_text(
    file: UploadFile = File(...),
    edits: str = Form(...),
):
    """Inpaint OCR boxes and render user-supplied replacement text into a PNG."""
    image = await _read_rgb_upload(file)
    try:
        payload = json.loads(edits)
        edited = replace_text_regions(image, payload)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="edits must be valid JSON.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    output = io.BytesIO(encode_png(edited))
    output.seek(0)
    return StreamingResponse(
        output,
        media_type="image/png",
        headers={"Cache-Control": "no-store", "X-Synvoraith-Text-Edit": "inpainted-overlay"},
    )


@app.post("/image/edit")
async def edit_uploaded_image(file: UploadFile = File(...), preset: str = "natural"):
    """Apply a source-preserving color/style adjustment to an arbitrary uploaded image."""
    if preset not in PRESETS:
        raise HTTPException(status_code=400, detail=f"preset must be one of: {', '.join(PRESETS)}")
    image = await _read_rgb_upload(file)
    edited = apply_preset(image, preset)
    output = io.BytesIO(encode_png(edited))
    output.seek(0)
    return StreamingResponse(output, media_type="image/png",
                             headers={"Cache-Control": "no-store",
                                      "X-Synvoraith-Edit-Preset": preset})


@app.post("/image/replace-color")
async def replace_uploaded_image_color(
    file: UploadFile = File(...),
    source_hex: str = Form(...),
    target_hex: str = Form(...),
    tolerance: int = Form(24),
    x: int | None = Form(None),
    y: int | None = Form(None),
    width: int | None = Form(None),
    height: int | None = Form(None),
):
    """Replace a palette colour globally or within a manually selected rectangle."""
    image = await _read_rgb_upload(file)
    coordinates = (x, y, width, height)
    if any(value is not None for value in coordinates) and any(value is None for value in coordinates):
        raise HTTPException(status_code=400, detail="Provide x, y, width, and height together for region-limited replacement.")
    region = tuple(coordinates) if all(value is not None for value in coordinates) else None
    try:
        edited, changed_pixels = replace_image_color(image, source_hex, target_hex, tolerance, region)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    output = io.BytesIO(encode_png(edited))
    output.seek(0)
    return StreamingResponse(
        output,
        media_type="image/png",
        headers={
            "Cache-Control": "no-store",
            "X-Synvoraith-Color-Edit": "palette-replacement",
            "X-Synvoraith-Changed-Pixels": str(changed_pixels),
        },
    )



@app.post("/image/remove-region")
async def remove_uploaded_image_region(
    file: UploadFile = File(...),
    x: int = Form(...),
    y: int = Form(...),
    width: int = Form(...),
    height: int = Form(...),
    inpaint_radius: int = Form(5),
):
    """Inpaint a manually selected rectangle and return a full-resolution PNG."""
    image = await _read_rgb_upload(file)
    try:
        edited, changed_pixels = remove_image_region(image, x, y, width, height, inpaint_radius)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    output = io.BytesIO(encode_png(edited))
    output.seek(0)
    return StreamingResponse(
        output,
        media_type="image/png",
        headers={
            "Cache-Control": "no-store",
            "X-Synvoraith-Region-Edit": "manual-inpaint",
            "X-Synvoraith-Changed-Pixels": str(changed_pixels),
        },
    )



@app.post("/image/extract-layers")
async def extract_uploaded_image_layers(file: UploadFile = File(...), clusters: int = Form(8)):
    """Export approximate connected colour regions as transparent PNG layers in a ZIP."""
    image = await _read_rgb_upload(file)
    try:
        archive = export_color_layers(image, clusters=clusters)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    output = io.BytesIO(archive)
    output.seek(0)
    return StreamingResponse(
        output,
        media_type="application/zip",
        headers={
            "Cache-Control": "no-store",
            "Content-Disposition": 'attachment; filename="image-layers.zip"',
            "X-Synvoraith-Layer-Method": "lab-kmeans-connected-components",
        },
    )



@app.post("/image/compose-layer")
async def compose_uploaded_image_layer(
    file: UploadFile = File(...),
    layer_file: UploadFile = File(...),
    x: int = Form(...),
    y: int = Form(...),
):
    """Place a user-supplied transparent PNG layer on the original image canvas."""
    image = await _read_rgb_upload(file)
    if layer_file.content_type != "image/png":
        raise HTTPException(status_code=415, detail="Upload the extracted layer as a transparent PNG.")
    raw_layer = await layer_file.read(MAX_UPLOAD_BYTES + 1)
    if not raw_layer or len(raw_layer) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Layer PNG must be non-empty and 5 MB or smaller.")
    try:
        with Image.open(io.BytesIO(raw_layer)) as source_layer:
            if source_layer.format != "PNG":
                raise HTTPException(status_code=415, detail="Layer file content must be a PNG.")
            source_layer.load()
            layer = source_layer.convert("RGBA")
        composed = composite_transparent_layer(image, layer, x, y)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail="The layer upload is not a valid PNG.") from exc
    output = io.BytesIO(encode_png(composed))
    output.seek(0)
    return StreamingResponse(
        output, media_type="image/png",
        headers={"Cache-Control": "no-store", "X-Synvoraith-Layer-Composition": "rgba-alpha-composite"},
    )


@app.post("/image/segment-selected")
async def segment_selected_image_subject(
    file: UploadFile = File(...),
    x: int = Form(...),
    y: int = Form(...),
    width: int = Form(...),
    height: int = Form(...),
    foreground_points: str | None = Form(None),
    background_points: str | None = Form(None),
):
    """Use a rectangle and optional foreground/background brush points for a cutout."""
    image = await _read_rgb_upload(file)
    try:
        foreground = json.loads(foreground_points) if foreground_points else []
        background = json.loads(background_points) if background_points else []
        if not isinstance(foreground, list) or not isinstance(background, list):
            raise ValueError("Guide points must be JSON arrays of [x, y] pairs.")
        cutout = extract_foreground(
            image, rect=(x, y, width, height),
            foreground_points=foreground, background_points=background,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    output = io.BytesIO(encode_png(cutout))
    output.seek(0)
    return StreamingResponse(
        output,
        media_type="image/png",
        headers={
            "Cache-Control": "no-store",
            "X-Synvoraith-Segmentation": "grabcut-user-guided",
        },
    )
