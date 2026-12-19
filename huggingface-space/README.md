---
title: Synvoraith AI Poster Generator
emoji: 🟠
colorFrom: orange
colorTo: yellow
sdk: gradio
hardware: zero-a10g
sdk_version: 5.49.1
python_version: "3.12"
app_file: app.py
pinned: false
---

# Synvoraith AI Poster Generator

A Gradio app prepared for Hugging Face Spaces **ZeroGPU**. It uses the pretrained
`black-forest-labs/FLUX.2-klein-4B` model to generate artwork in four selectable aspect ratios, then
adds optional poster text and a logo locally. The model is released under Apache 2.0, including commercial use subject to the license terms.

## Space setup

1. Sign in to Hugging Face on your Windows computer using the Hugging Face CLI (`hf auth login`). Keep the token in the local credential store; do not send it to ChatGPT or add it to GitHub secrets.
2. From the repository root, run `python scripts/deploy_huggingface_space.py`. It creates or prepares the public Space with the `zero-a10g` hardware identifier and uploads the app files using your cached local login.
3. Wait for the Space to build and initialize the model. The Space platform supplies its own `spaces` package; do not add it to `requirements.txt`.

The free personal-account ZeroGPU allowance is limited (currently documented as
5 GPU-minutes per day). Each generation requests up to 30 seconds of GPU allocation. Queue times and availability vary. This is not unlimited
free compute and may not support continuous public generation. Check the official
[ZeroGPU documentation](https://huggingface.co/docs/hub/spaces-zerogpu) for current
eligibility and quota rules.

The free-hosting eligibility currently requires a personal account in good standing, a verified email address, and an account older than 30 days. If the account is not eligible, ZeroGPU hosting may not be available without a paid plan.

## Model and limits

- Model: `black-forest-labs/FLUX.2-klein-4B` (pretrained; this project does not fine-tune it).
- Four inference steps, guidance scale 1.0, selectable 4:5 portrait, 1:1 square, 16:9 landscape, and 9:16 story formats.
- Optional user-uploaded poster template overlay with adjustable strength, plus optional logo and editable poster text.
- The original Fashion-MNIST VAE research code remains separate and unchanged.
- No paid inference API is called by this Space.

## Local and hosted versions

The existing Render Poster Studio is a no-backend browser composer. It remains
available even when ZeroGPU quota is exhausted. This Space is the separate
prompt-to-image component.


## Optional one-click deployment from GitHub Actions

The repository includes a manual workflow at
`.github/workflows/deploy-huggingface-space.yml`. After creating the Gradio
ZeroGPU Space and selecting ZeroGPU hardware, add one **Actions secret** in the GitHub repository:

- `HF_TOKEN`: a Hugging Face access token with write access to create and update Spaces.

The workflow creates or prepares the public ZeroGPU Space `christian1999123/synvoraith-text-to-image` automatically, then uploads the files in this folder. If you prefer a different Space ID, add a repository Actions variable named `HF_SPACE_ID` with the value `account-name/space-name`. Run **Deploy FLUX.2 Klein 4B Space** from the Actions tab. Never paste the token into source files, issues, or chat messages.
