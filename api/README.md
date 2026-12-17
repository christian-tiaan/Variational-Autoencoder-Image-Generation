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

Create a Python web service with root directory `api`, build command `pip install -r requirements.txt`, start command `uvicorn app:app --host 0.0.0.0 --port $PORT`, health check path `/health`. Set `CORS_ORIGINS` to the exact frontend origin when changing domains.
