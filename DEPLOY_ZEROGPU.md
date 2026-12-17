# Deploy Synvoraith Text-to-Image to Hugging Face ZeroGPU

This guide deploys the general-purpose SDXL-Turbo generator as a separate Gradio Space. It does not replace the existing Fashion-MNIST VAE app or its Render services.

## Before you start

- Sign in to your Hugging Face account and confirm it is eligible to create a free ZeroGPU Space. Hugging Face currently documents up to two ZeroGPU Spaces for eligible free personal accounts.
- The Space must use the **Gradio** SDK and **ZeroGPU** hardware. A normal CPU Space will not run this CUDA image-generation pipeline.
- Do not paste an access token into this repository, a public issue, or a chat. Use the Hugging Face CLI's browser/device login.

## Option A — one-command deployment (Windows PowerShell)

This is the easiest route. It installs/updates the CLI, performs browser-based login, creates a private Gradio ZeroGPU Space, uploads the app files, pushes them, and waits for the build.

First install the current CLI:

```powershell
py -m pip install -U huggingface_hub
hf auth login
# Check your current ZeroGPU quota / eligibility
hf spaces zero-gpu quota
```

Download the deployment script from this branch and run it (replace YOUR_HF_USERNAME):

```powershell
New-Item -ItemType Directory -Force .\\scripts | Out-Null
Invoke-WebRequest "https://raw.githubusercontent.com/christian-tiaan/Variational-Autoencoder-Image-Generation/huggingface-zero-gpu-space/scripts/deploy-huggingface-space.ps1" -OutFile ".\\scripts\\deploy-huggingface-space.ps1"
Set-ExecutionPolicy -Scope Process Bypass
.\\scripts\\deploy-huggingface-space.ps1 -HfUsername "YOUR_HF_USERNAME"
```

The script defaults to a **private** Space named `synvoraith-text-to-image`. To intentionally make it public, add `-Public`. It never asks you to paste a token into the script or repository; authentication stays in the Hugging Face CLI.

If the script stops at account eligibility, check the current ZeroGPU eligibility shown by Hugging Face. A free Gradio CPU Space is not a substitute for ZeroGPU and may require a paid subscription. The script uses the current CLI's `zero-a10g` hardware flavor for ZeroGPU. See the official [CLI reference](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/cli) for current options.

Clone the new Space repository:

```powershell
git clone https://huggingface.co/spaces/YOUR_HF_USERNAME/synvoraith-text-to-image
cd synvoraith-text-to-image
```

Copy the three required app files from this GitHub branch into the Space repository root. Replace YOUR_GITHUB_USERNAME only if the repository owner changes:

```powershell
$base = "https://raw.githubusercontent.com/christian-tiaan/Variational-Autoencoder-Image-Generation/huggingface-zero-gpu-space"
Invoke-WebRequest "$base/app.py" -OutFile "app.py"
Invoke-WebRequest "$base/requirements.txt" -OutFile "requirements.txt"
Invoke-WebRequest "$base/README.md" -OutFile "README.md"
```

Commit and push:

```powershell
git add app.py requirements.txt README.md
git commit -m "Deploy Synvoraith text-to-image app"
git push
```

## Option B — browser-only upload

1. Open the Hugging Face website and create a new Space.
2. Choose **Gradio** as the SDK and select **ZeroGPU** hardware.
3. Choose private or public visibility as required.
4. Open the Space's **Files** tab and upload these files from the GitHub branch root: `app.py`, `requirements.txt`, and `README.md`.
5. Commit the upload and wait for the build.

## After the upload

1. Open the Space's **Settings → Hardware** and verify that ZeroGPU is selected. README metadata cannot activate ZeroGPU hardware by itself.
2. Open the **Logs** tab and wait for dependencies to install and SDXL-Turbo weights to download. The first startup can take longer than later restarts.
3. Open the app and test with a simple prompt such as: `A red ceramic coffee mug on a wooden table, soft natural window light`.
4. Start with **Square (1:1)** and **one variation**. Test larger output sizes only after the first image succeeds.
5. If the build fails, inspect the Space build/runtime logs before changing dependency versions.

## Important limitations

- The app uses the pretrained Stability AI SDXL-Turbo model. It does not train a new general-purpose VAE or fine-tune model weights for each prompt.
- ZeroGPU is shared and quota-limited. Requests can queue or fail temporarily when capacity or the user's quota is exhausted.
- Larger dimensions can consume more GPU memory and time. A 1024×1024 output is a larger canvas, not a guarantee of extra fine detail.
- Review the [SDXL-Turbo model card](https://huggingface.co/stabilityai/sdxl-turbo) and [Stability AI Community License](https://huggingface.co/stabilityai/sdxl-turbo/blob/main/LICENSE.md), including commercial-use conditions.

Official references:
- [Create and manage Spaces](https://huggingface.co/docs/hub/spaces-overview)
- [ZeroGPU documentation](https://huggingface.co/docs/hub/spaces-zerogpu)
