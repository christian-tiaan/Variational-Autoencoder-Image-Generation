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

A separate general-purpose text-to-image demo powered by Stability AI SD-Turbo on Hugging Face ZeroGPU.

- Prompt-based image generation (not restricted to Fashion-MNIST categories).
- 512 × 512 output.
- 1–4 inference steps.
- No paid inference API key is required.
- Free ZeroGPU usage is quota-limited and may queue.

## Model and attribution

Powered by Stability AI's [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo). This model is distilled for fast text-to-image generation. Read and comply with the [Stability AI Community License](https://huggingface.co/stabilityai/sd-turbo/blob/main/LICENSE.md) and its acceptable-use requirements. The model card directs commercial users to Stability AI's licensing terms. This demo prominently retains the required Stability AI attribution.

The model is separate from Synvoraith's existing Fashion-MNIST VAE and denoising models; those existing services are not modified by this Space.

## Deployment

1. Create a new Hugging Face Space using the Gradio SDK and ZeroGPU hardware.
2. Upload the files from this branch to the Space repository (or import this repository and select this branch if supported).
3. Wait for the Space to build and download SD-Turbo weights on first startup.
4. Test a prompt such as "a futuristic city at sunset, cinematic concept art".

Free personal accounts can host up to two ZeroGPU Spaces if the account meets Hugging Face's eligibility requirements. Free account GPU quota is limited (currently 5 minutes daily); generation availability therefore depends on queue and quota.

See [ZeroGPU documentation](https://huggingface.co/docs/hub/spaces-zerogpu).
