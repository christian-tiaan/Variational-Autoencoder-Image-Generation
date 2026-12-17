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

A general-purpose topic-to-image app powered by Stability AI SDXL-Turbo on Hugging Face ZeroGPU.

## User controls

- Enter a topic or detailed image brief in plain language.
- Choose a style: photorealistic, digital art, 3D render, watercolor, anime, or minimalist.
- Choose colors: automatic varied palettes, vibrant rainbow, warm sunset, cool ocean, nature green, pastel, black-and-white, or a custom color name/hex value.
- Generate 1–3 variations with different random seeds. In automatic color mode, variations cycle through distinct color directions.
- Choose 512×512, 768×768, or 1024×1024 output; 1024×1024 is the default.
- Download each generated image at its original dimensions or open it fullscreen.

## Image quality and model training

This Space uses the pretrained SDXL-Turbo text-to-image model. The app guides each request with the user's topic, selected style, and color palette. It does **not** train or fine-tune the model on each request, nor does it claim to learn from user uploads. Actual fine-tuning would require a curated, licensed image dataset and a separate training workflow with substantially more GPU time than the free daily ZeroGPU allowance.

The 1024×1024 setting creates a larger file, but more pixels do not guarantee more detail. The SDXL-Turbo model card recommends 512×512 for its baseline quality; larger sizes may show quality degradation and use more GPU time. The main Fashion-MNIST VAE is trained on 28×28 grayscale clothing images and is not the model used for general topic-to-image generation.

## Model and attribution

Powered by Stability AI's [SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo). Read and comply with the [Stability AI Community License](https://huggingface.co/stabilityai/sdxl-turbo/blob/main/LICENSE.md) and acceptable-use requirements. The model card directs commercial users to Stability AI's licensing terms. This demo retains Stability AI attribution.

## Deployment

1. Create a new Hugging Face Space using the Gradio SDK and ZeroGPU hardware.
2. Upload the files from this branch to the Space repository (or import this repository and select this branch if supported).
3. Wait for the Space to build and download SDXL-Turbo weights on first startup.
4. Try a prompt such as "a futuristic electric car in a coastal city at sunset", then select different styles and colors.

Free ZeroGPU usage is quota-limited and may queue or become temporarily unavailable. Generating multiple images takes longer than generating one.

See [ZeroGPU documentation](https://huggingface.co/docs/hub/spaces-zerogpu).
