# Inference API

This directory contains the FastAPI service used by the hosted Unified Autoencoder Lab.

## Endpoints

- `GET /` service information
- `GET /health` process health
- `GET /model/status` checkpoint availability
- `POST /generate?count=1` generated PNG (count 1–16)
- `POST /denoise` multipart image upload; returns a 28×28 grayscale PNG

Inference remains unavailable (HTTP 503) until a compatible trained checkpoint is placed at `outputs/variational_denoising_autoencoder.pth` or `MODEL_CHECKPOINT` points to it. The API deliberately does not fabricate outputs.

## Local run

From the repository root:

```bash
pip install -r api/requirements.txt
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

The model uses CPU inference. A free 512 MB hosted instance may not have enough memory for PyTorch; monitor memory before enabling checkpoint-backed inference in production.

## Render

Create a Python web service with root directory `api`, build command `pip install -r requirements.txt`, start command `uvicorn app:app --host 0.0.0.0 --port $PORT`, health check path `/health`. Set `CORS_ORIGINS` to the exact frontend origin when changing domains.
