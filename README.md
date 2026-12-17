---
title: Synvoraith Text-to-Image
emoji: 🎨
colorFrom: purple
colorTo: pink
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
---

# Synvoraith Text-to-Image

A general-purpose prompt-to-image demo powered by Stability AI SDXL-Turbo on Hugging Face ZeroGPU.

- Prompt-based image generation, not restricted to Fashion-MNIST categories.
- Select 512×512, 768×768, or 1024×1024 square output; **1024×1024 is the default**.
- Select 1–4 inference steps; 4 is the default.
- The generated image panel includes download and fullscreen controls so the original PNG can be saved and viewed larger.
- No paid inference API key is required.
- Free ZeroGPU usage is quota-limited and may queue.

## Image quality and resolution

The app uses SDXL-Turbo rather than the smaller SD-Turbo model. The 1024×1024 setting creates a larger output file, but more pixels do not guarantee more fine detail. The SDXL-Turbo model card recommends 512×512 for its baseline quality; larger sizes may show quality degradation and consume more GPU time. Use 4 inference steps for the best result available from this fast model. The download control saves the generated image at its actual output dimensions rather than the preview's display size.

The original Fashion-MNIST VAE in the main project is trained on 28×28 grayscale clothing images. It cannot produce detailed high-resolution artwork simply by enlarging those outputs. This separate SDXL-Turbo Space is the general topic-to-image path.

## Model and attribution

Powered by Stability AI's [SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo). Read and comply with the [Stability AI Community License](https://huggingface.co/stabilityai/sdxl-turbo/blob/main/LICENSE.md) and acceptable-use requirements. The model card directs commercial users to Stability AI's licensing terms. This demo prominently retains Stability AI attribution.

The model is separate from Synvoraith's existing Fashion-MNIST VAE and denoising models; those existing services are not modified by this Space.

## Deployment

1. Create a new Hugging Face Space using the Gradio SDK and ZeroGPU hardware.
2. Upload the files from this branch to the Space repository (or import this repository and select this branch if supported).
3. Wait for the Space to build and download SDXL-Turbo weights on first startup.
4. Test a prompt such as "a futuristic city at sunset, cinematic concept art".

Free personal accounts can host up to two ZeroGPU Spaces if the account meets Hugging Face's eligibility requirements. Free account GPU quota is limited (currently 5 minutes daily); generation availability therefore depends on queue and quota.

See [ZeroGPU documentation](https://huggingface.co/docs/hub/spaces-zerogpu).
