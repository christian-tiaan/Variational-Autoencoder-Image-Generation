# Synvoraith Local Text-to-Image Poster Generator

This is a separate local application. It does not replace or modify the Fashion-MNIST VAE experiments.

## Cost and hosting

- Gradio is used as a free, open-source Python library.
- The app runs on your own computer at `http://127.0.0.1:7860`.
- The first run downloads the public SDXL-Turbo model weights from Hugging Face.
- Image generation runs on your own CPU or CUDA GPU. No hosted inference API, Hugging Face Space, subscription, trial, or paid API key is used.
- There is no public website that can generate images while your computer is offline. This is a local development app, not a public hosted service.

## Requirements

- Python 3.10 or newer.
- Enough free disk space for model weights and Python dependencies.
- A CUDA-compatible NVIDIA GPU is recommended. CPU mode is supported by the code but can be very slow and may require substantial RAM. A GPU is not assumed to be available.
- Internet is needed on the first run to install packages and download the model. After the model is cached, generation can run locally without an inference API.

## Windows hardware check

Before installing PyTorch, run the included diagnostic script from the repository root in PowerShell:

```powershell
.\scripts\diagnose_poster_environment.ps1
```

It reports the graphics adapter, NVIDIA driver/VRAM details when available, RAM, disk space, and installed Python versions. It does not change system settings or install anything. Use this output to select the correct CPU or CUDA PyTorch build at https://pytorch.org/get-started/locally/.

## Install

Create and activate a virtual environment, then install PyTorch for your machine using the official PyTorch selector: https://pytorch.org/get-started/locally/

Install the remaining dependencies:

```bash
python -m pip install -r local_poster_generator/requirements.txt
```

If you already installed the project's root requirements, still install the local poster requirements above.

## Run

From the repository root:

```bash
python local_poster_generator/app.py
```

Open `http://127.0.0.1:7860` in your browser. Stop the server with Ctrl+C.

The application automatically selects CUDA when PyTorch detects a compatible GPU; otherwise it uses CPU. On CUDA, it enables Diffusers model CPU offloading to reduce peak VRAM use, at the cost of some speed. CPU generation may be very slow and can require substantial system RAM. If memory is insufficient, select the 512×512 output, generate one variation, and close other applications.

## Model

- Model: [stabilityai/sdxl-turbo](https://huggingface.co/stabilityai/sdxl-turbo)
- The app uses pretrained model weights. It does not train or fine-tune SDXL-Turbo.
- The existing VAE remains a separate 28×28 grayscale research model; it is not capable of producing full-resolution photorealistic posters without a different architecture and training dataset.

## Important model licensing note

This optional local prototype uses [SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo),
whose published license is Stability AI's non-commercial community license. The model card
directs commercial users to a separate Stability AI membership/license. Do not use this
local SDXL-Turbo prototype for Synvoraith's commercial promotional work unless the
appropriate commercial rights have been obtained. The hosted ZeroGPU generator uses
FLUX.2 Klein 4B instead, which is published under Apache 2.0.

## Included controls

Prompt, image category, visual style, color palette (including a dark charcoal and orange palette with no blue tones), custom color, one or two variations, ten aspect-ratio presets, reproducible seed, optional headline, supporting text, brand name, call-to-action and uploaded brand-logo overlay, plus downloadable gallery output. Poster text and an optional uploaded logo are rendered locally after image generation so the wording stays crisp and branding remains consistent.

## Privacy

The app binds to localhost by default. Do not change the launch address to a public interface unless you intentionally configure and secure remote access.
