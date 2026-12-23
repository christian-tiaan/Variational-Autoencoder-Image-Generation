# Inference API

This directory contains the FastAPI service used by the hosted Unified Autoencoder Lab.

## Endpoints

- `GET /` service information
- `GET /health` process health
- `GET /model/status` checkpoint availability
- `POST /generate?count=1` generated PNG (count 1–16)
- `POST /denoise` multipart image upload; returns a 28×28 grayscale PNG

The API downloads the published Fashion-MNIST checkpoint from the `fashion-mnist-model` GitHub Release on the first `/model/status`, `/generate`, or `/denoise` request. The asset is SHA-256 verified before it is installed at `outputs/variational_denoising_autoencoder.pth`. Set `MODEL_CHECKPOINT_URL` to override the release asset URL, or `MODEL_CHECKPOINT` to change the local checkpoint path. If the download or compatibility check fails, inference returns HTTP 503 with a diagnostic status rather than fabricating outputs.

## Local run

From the repository root:

```bash
pip install -r api/requirements.txt
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

The model uses CPU inference. The checkpoint is approximately 771 KB. A free 512 MB hosted instance may still have limited memory for PyTorch; monitor memory and verify `/model/status` plus a real inference request after deployment.

## Render

Create a **Docker** web service from the repository root (leave the root directory blank), using the repository `Dockerfile`. Do not override its Docker start command; it installs the Tesseract OCR executable and launches `api.app:app` on Render's `PORT`. Set the health check path to `/health` and set `CORS_ORIGINS` to the exact frontend origin when changing domains. Do not configure the service with root directory `api`: the Dockerfile needs the repository root as its build context.

## RGB upload analysis and OCR

- `POST /image/analyze` returns source dimensions and dominant RGB colours.
- `POST /image/extract-text` uses Tesseract OCR to return word-level `regions` and grouped `lines`, each with pixel bounding boxes (`x`, `y`, `width`, `height`) and confidence scores. Line groups include a combined text value and `word_count`, so the editor can replace a full line instead of forcing word-by-word edits.
- `POST /image/replace-text` accepts multipart `file` plus an `edits` JSON form field (`[{x,y,width,height,text}]`), inpaints the selected OCR boxes with OpenCV, and renders replacement text into a full-resolution PNG.
- `POST /image/replace-color` accepts `file`, `source_hex`, `target_hex`, and optional `tolerance` (0–100) to replace pixels within a selected RGB distance while preserving dimensions and layout. The response reports the number of changed pixels in `X-Synvoraith-Changed-Pixels`.
- `POST /image/remove-region` accepts `file`, `x`, `y`, `width`, `height`, and optional `inpaint_radius` to inpaint a manually selected rectangular region. It preserves source dimensions and returns the changed-pixel count in `X-Synvoraith-Changed-Pixels`.
- `POST /image/extract-layers` accepts `file` and optional `clusters` (2–16), then returns a ZIP containing individual transparent PNG regions and a `manifest.json` with layer IDs, colour-cluster IDs, source-coordinate bounding boxes, normalized bounds (0–1 relative to the source canvas), centre points, pixel areas, coverage ratios, and mean colours. These normalized bounds support positioning layers back onto the original canvas. It uses Lab colour clustering plus connected components, not semantic object/logo recognition.
- `POST /image/edit` applies a source-preserving colour preset.

Install the Python OCR wrapper with the API requirements and install the Tesseract system executable separately (for Debian/Ubuntu: `apt-get install tesseract-ocr`). OCR is optional at runtime: if the executable is missing, the endpoint returns HTTP 503 with an actionable message. Grouped OCR line boxes can be passed to `/image/replace-text` for local-background inpainting and text overlay; the original word-level boxes remain available for finer edits. The replacement font and effects are newly rendered and do not preserve the original typography exactly. The frontend exposes editable text fields and downloads the edited full-resolution PNG. Palette colour replacement supports selected RGB swatches with a configurable shade tolerance; it is not semantic region selection, so matching colours elsewhere in the image may also change. Manual rectangular region removal uses OpenCV inpainting and estimates pixels from the surrounding area; it does not identify objects automatically and may leave visible artifacts on complex backgrounds. Colour-based layer export provides approximate editable regions, not semantic object layers. Logos, semantic object masks, automatic template decomposition, and arbitrary object replacement are not implemented.


## Approximate foreground extraction

- `POST /image/segment` returns a transparent RGBA PNG cutout using OpenCV GrabCut.
- `POST /image/segment-selected` accepts `file`, `x`, `y`, `width`, and `height` to use a user-drawn rectangle as the GrabCut foreground hint, returning a transparent RGBA PNG.
- The current algorithm initializes GrabCut with an inset rectangle. It is most suitable for a single centered subject with clear separation from the image edges.
- This is classical computer-vision foreground estimation, not a semantic segmentation model. The user-guided endpoint can improve the initial subject hint but still does not identify the object by meaning. It may retain background areas or remove parts of a subject; inspect the cutout before reuse.
- The endpoint works on CPU and downsizes its working copy to at most 1200 px on the longest edge before restoring the mask to source dimensions.


## Runtime requirements for image editing

The API requirements include `opencv-python-headless` for GrabCut foreground estimation and text-background inpainting. The provided repository `Dockerfile` installs the Tesseract executable and English language data; use the Docker runtime for OCR on Render. A native Python runtime that lacks the Tesseract system executable will return HTTP 503 from `/image/extract-text`.
