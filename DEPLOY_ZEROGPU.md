# Deploy Synvoraith Text-to-Image to Hugging Face ZeroGPU

This guide deploys the general-purpose SDXL-Turbo generator as a separate Gradio Space. It does not replace the existing Fashion-MNIST VAE app or its Render services.

## Before you start

- Sign in to your Hugging Face account. Hugging Face currently allows eligible free personal accounts in good standing (verified email and account older than 30 days) to host up to two ZeroGPU Spaces.
- The Space must use the **Gradio** SDK and **ZeroGPU** hardware. A normal CPU Space will not run this CUDA image-generation pipeline.
- Do not paste an access token into this repository, a public issue, or a chat. Use the Hugging Face CLI's browser/device login.

## Option A — one-command deployment (Windows PowerShell)

This script performs the complete deployment: it checks your login, creates or reuses a private Gradio ZeroGPU Space, clones the Space repository, copies the current app files, commits and pushes them, then waits for the Space build. You do **not** need to clone or upload the files again after it finishes.

Install/update the CLI and sign in:

```powershell
py -m pip install -U huggingface_hub
hf auth login
hf spaces zero-gpu quota
```

Download and run the deployment script (replace YOUR_HF_USERNAME):

```powershell
New-Item -ItemType Directory -Force .\scripts | Out-Null
Invoke-WebRequest "https://raw.githubusercontent.com/christian-tiaan/Variational-Autoencoder-Image-Generation/huggingface-zero-gpu-space/scripts/deploy-huggingface-space.ps1" -OutFile ".\scripts\deploy-huggingface-space.ps1"
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\deploy-huggingface-space.ps1 -HfUsername "YOUR_HF_USERNAME"
```

The script defaults to a **private** Space named `synvoraith-text-to-image`. To intentionally make it public, add `-Public`. To use another Space name, pass `-SpaceName "your-space-name"`. Authentication remains in the Hugging Face CLI; never paste an access token into this repository or chat.

If creation fails, read the CLI error and check your account's current ZeroGPU eligibility and quota. The script uses the `zero-a10g` hardware flavor and applies it again through the Space settings command so an existing CPU-backed Space is not accidentally reused without the required GPU hardware. Hugging Face documents `hf spaces settings SPACE_ID --hardware zero-a10g`; a CPU Space is not a substitute for ZeroGPU.

### Build and Runtime logs

When the script finishes, open the Space URL it prints. If it reports that the Space did not reach RUNNING, the script now prints the Build logs and the last 100 lines of Runtime logs automatically. You can also retrieve them later with `hf spaces logs YOUR_HF_USERNAME/synvoraith-text-to-image --build` and `hf spaces logs YOUR_HF_USERNAME/synvoraith-text-to-image --tail 100`. These commands show the build and runtime logs respectively; inspect the first relevant error before changing dependencies.

## Option B — browser-only upload

1. Open the Hugging Face website and create a new Space.
2. Choose **Gradio** as the SDK and select **ZeroGPU** hardware.
3. Choose private or public visibility as required.
4. Open the Space's **Files** tab and upload `app.py` and `requirements.txt` from the GitHub branch root, plus `space/README.md` as the Space repository file named `README.md`.
5. Commit the upload and wait for the build.

## After the upload

1. Open the Space's **Settings → Hardware** and verify that ZeroGPU is selected. README metadata cannot activate ZeroGPU hardware by itself.
2. Open the **Logs** tab and wait for dependencies to install and SDXL-Turbo weights to download. The first startup can take longer than later restarts.
3. Open the app and test with a simple prompt such as: `A red ceramic coffee mug on a wooden table, soft natural window light`.
4. Start with **Standard square (512×512)** and **one variation**. Test the larger social and poster formats only after the first image succeeds.
5. If the build fails, inspect the Space build/runtime logs before changing dependency versions. After the first image succeeds, test each larger format individually; shared GPU capacity and account quota can vary.

## Important limitations

- The app uses the pretrained Stability AI SDXL-Turbo model. It does not train a new general-purpose VAE or fine-tune model weights for each prompt.
- ZeroGPU is shared and quota-limited. Hugging Face currently lists 5 minutes of daily GPU quota for free accounts; the quota resets 24 hours after your first GPU use. Requests can queue or fail temporarily when capacity or the user's quota is exhausted. Check the live quota with `hf spaces zero-gpu quota` before testing, since platform limits can change.
- Larger dimensions can consume more GPU memory and time. A 1024×1024 output is a larger canvas, not a guarantee of extra fine detail.
- Review the [SDXL-Turbo model card](https://huggingface.co/stabilityai/sdxl-turbo) and [Stability AI Community License](https://huggingface.co/stabilityai/sdxl-turbo/blob/main/LICENSE.md), including commercial-use conditions.

Official references:
- [Create and manage Spaces](https://huggingface.co/docs/hub/spaces-overview)
- [ZeroGPU documentation](https://huggingface.co/docs/hub/spaces-zerogpu)
