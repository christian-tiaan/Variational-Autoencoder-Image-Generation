---
title: Synvoraith AI Poster Generator
emoji: 🟠
colorFrom: orange
colorTo: yellow
sdk: gradio
sdk_version: 5.49.1
python_version: "3.10"
app_file: app.py
pinned: false
---

# Synvoraith AI Poster Generator

A Gradio app prepared for Hugging Face Spaces **ZeroGPU**. It uses the pretrained
`stabilityai/sdxl-turbo` model to generate one 512×512 image per request, then
adds optional poster text and a logo locally.

## Space setup

1. Create a new **Gradio** Space on Hugging Face.
2. Select **ZeroGPU** as the Space hardware in its Settings.
3. Upload the files from this folder to the root of that Space:
   - `app.py`
   - `text_overlay.py`
   - `requirements.txt`
   - `README.md`
4. Wait for the Space to build and initialize the model.

The free personal-account ZeroGPU allowance is limited (currently documented as
5 GPU-minutes per day). Queue times and availability vary. This is not unlimited
free compute and may not support continuous public generation. Check the official
[ZeroGPU documentation](https://huggingface.co/docs/hub/spaces-zerogpu) for current
eligibility and quota rules.

## Model and limits

- Model: `stabilityai/sdxl-turbo` (pretrained; this project does not fine-tune it).
- Four inference steps, one image per request, 512×512.
- The original Fashion-MNIST VAE research code remains separate and unchanged.
- No paid inference API is called by this Space.

## Local and hosted versions

The existing Render Poster Studio is a no-backend browser composer. It remains
available even when ZeroGPU quota is exhausted. This Space is the separate
prompt-to-image component.
