# Deploy Synvoraith Text-to-Image to Hugging Face ZeroGPU

This deploys the separate SDXL-Turbo Gradio app from this repository. It does not replace the original Fashion-MNIST VAE or its dependencies.

## Option A — automatic deployment from GitHub (no local PowerShell)

This is the recommended route. GitHub Actions uploads the dedicated `space/` folder to Hugging Face and configures ZeroGPU. You do not need to clone the repository, run commands on Windows, or manually upload the app files.

### One-time setup in Hugging Face

1. Sign in at [Hugging Face](https://huggingface.co).
2. Create the Space first at [New Space](https://huggingface.co/new-space). Name it `synvoraith-text-to-image`, choose **Gradio**, and choose **private** visibility. You can change visibility later in Space Settings. The deployment workflow will request ZeroGPU hardware after syncing the files.
3. After the Space exists, create a fine-grained access token with **write** permission scoped only to this Space. Do not use a read-only token.
4. Keep the token private. Do not commit it or paste it into a chat.

Free personal accounts must meet Hugging Face's current ZeroGPU eligibility requirements. Free accounts in good standing can host up to two Gradio ZeroGPU Spaces; eligibility and quota are controlled by Hugging Face and may change.

### One-time setup in GitHub

Open this repository on GitHub:

[Repository Settings → Secrets and variables → Actions](https://github.com/christian-tiaan/Variational-Autoencoder-Image-Generation/settings/secrets/actions)

Add the following:

- **Repository secret** named `HF_TOKEN`: paste the fine-grained Hugging Face write token here. GitHub stores it encrypted; it is not committed to the repository.
- **Repository variable** named `HF_SPACE_ID`: set it to the exact Space ID shown in Hugging Face, in `username/space-name` format, for example `your-hf-username/synvoraith-text-to-image`. Use your actual Hugging Face username, not your GitHub username unless they are the same.

### Run deployment

1. Open the repository's **Actions** tab.
2. Select **Deploy Synvoraith app to Hugging Face Space**.
3. Choose **Run workflow** and select branch `huggingface-zero-gpu-space`.
4. Start the workflow and wait for both steps to complete: syncing the `space/` directory and requesting `zero-a10g` hardware.
5. Open `https://huggingface.co/spaces/<your-username>/synvoraith-text-to-image` (replace with your configured Space ID).

The workflow syncs only the `space/` folder into your existing Space, preserves files not part of that folder, and requests ZeroGPU hardware. The Space remains private unless you change visibility in **Settings → Visibility**. The Hugging Face account must be eligible to use ZeroGPU. If hardware configuration fails, inspect the workflow logs and Hugging Face account eligibility.

After the first setup, pushes that change files in `space/` on the deployment branch trigger the same workflow automatically.

## Option B — browser-only upload (no local commands)

1. Open [Hugging Face Spaces](https://huggingface.co/spaces) and create a new Space.
2. Choose **Gradio** as the SDK. Select **ZeroGPU** hardware if your account is eligible.
3. Choose private or public visibility.
4. In the Space's **Files** tab, upload these three files from this repository's `space/` directory:
   - `app.py`
   - `requirements.txt`
   - `README.md`
5. Commit the files and wait for the build to finish.

Do not use the repository-root `requirements.txt`: it belongs to the original VAE project. The Space-specific dependencies are in `space/requirements.txt`.

## Option C — Windows PowerShell fallback

If you prefer local deployment, use the helper script. It authenticates through the existing Hugging Face CLI session and never asks you to paste a token into the repository.

```powershell
py -m pip install -U huggingface_hub
hf auth login

New-Item -ItemType Directory -Force .\scripts | Out-Null
Invoke-WebRequest "https://raw.githubusercontent.com/christian-tiaan/Variational-Autoencoder-Image-Generation/huggingface-zero-gpu-space/scripts/deploy-huggingface-space.ps1" -OutFile ".\scripts\deploy-huggingface-space.ps1"
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\deploy-huggingface-space.ps1
```

The script detects the authenticated Hugging Face username, creates or reuses the Space, configures ZeroGPU, uploads the three Space files, and waits for the build.

## Verify the live Space

A successful workflow or a RUNNING label alone does not prove image generation works. Verify the runtime in the Hugging Face Space page and test:

1. The Space runtime is **RUNNING** and uses **ZeroGPU**, not CPU Basic.
2. The build/runtime logs show that the SDXL-Turbo pipeline loads without dependency, CUDA or memory errors.
3. Open the app and generate one image using a short prompt, **Standard square (512×512)**, and **one variation**.
4. Confirm the generated image appears in the Gallery and can be downloaded.
5. Only after the small test succeeds, try the larger social/poster formats one at a time. Check the downloaded image's actual pixel dimensions.

Check your remaining personal quota with `hf spaces zero-gpu quota` when the Hugging Face CLI is available. If generation fails, inspect the Space's **Logs** tab and the GitHub Actions run logs. A larger canvas can exceed shared GPU memory; retry with 512×512 and one variation.

## Important limitations

- This app uses pretrained Stability AI SDXL-Turbo. It does not train a general-purpose VAE or fine-tune the model for each prompt.
- ZeroGPU is shared and quota-limited. Requests can queue or temporarily fail when your quota or shared capacity is exhausted. Check the current Hugging Face ZeroGPU documentation for live account limits.
- Larger dimensions create larger canvases, not guaranteed extra detail.
- Exact text, logos, maps, scientific diagrams and small labels may need manual correction in a design editor.
- Review the [SDXL-Turbo model card](https://huggingface.co/stabilityai/sdxl-turbo) and [Stability AI Community License](https://huggingface.co/stabilityai/sdxl-turbo/blob/main/LICENSE.md), including commercial-use conditions.

Official references:
- [Spaces overview](https://huggingface.co/docs/hub/spaces-overview)
- [ZeroGPU documentation](https://huggingface.co/docs/hub/spaces-zerogpu)
- [Managing Spaces with GitHub Actions](https://huggingface.co/docs/hub/en/spaces-github-actions)
- [Hugging Face Hub GitHub Actions](https://huggingface.co/docs/hub/repositories-github-actions)
