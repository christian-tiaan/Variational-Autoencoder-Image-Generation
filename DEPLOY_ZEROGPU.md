# Deploy Synvoraith Text-to-Image to Hugging Face ZeroGPU

This guide deploys the general-purpose SDXL-Turbo generator as a separate Gradio Space. It does not replace the existing Fashion-MNIST VAE app or its Render services.

## Before you start

- Sign in to your Hugging Face account. Hugging Face currently allows eligible free personal accounts in good standing (verified email and account older than 30 days) to host up to two ZeroGPU Spaces.
- The Space must use the **Gradio** SDK and **ZeroGPU** hardware. A normal CPU Space will not run this CUDA image-generation pipeline.
- Do not paste an access token into this repository, a public issue, or a chat. Use the Hugging Face CLI's browser/device login.

## Option A — one-command deployment (Windows PowerShell)

This script performs the deployment: it checks your login, creates a private Gradio ZeroGPU Space by default (or public with `-Public`), or reuses an existing Space, clones the Space repository, copies the current app files, commits and pushes them, then waits for the Space build. You do **not** need to clone or upload the files again after it finishes. **Important:** the creation visibility flag does not change the visibility of an already-existing Space. If reusing a Space, check **Settings → Visibility** on Hugging Face and change it manually if needed.

Install/update the CLI and sign in:

```powershell
py -m pip install -U huggingface_hub
hf auth login
hf spaces zero-gpu quota
```

Download and run the deployment script. It reads the username from the account already authenticated by `hf auth login`, so you do not need to supply or guess your Hugging Face username:

```powershell
New-Item -ItemType Directory -Force .\scripts | Out-Null
Invoke-WebRequest "https://raw.githubusercontent.com/christian-tiaan/Variational-Autoencoder-Image-Generation/huggingface-zero-gpu-space/scripts/deploy-huggingface-space.ps1" -OutFile ".\scripts\deploy-huggingface-space.ps1"
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\deploy-huggingface-space.ps1 -HfUsername "YOUR_HF_USERNAME"
```

The script detects the authenticated username using `hf auth whoami --raw` and requests a **private** Space named `synvoraith-text-to-image` when creating a new Space. An optional `-HfUsername` parameter is accepted only when it matches the authenticated account. To intentionally make a new Space public, add `-Public`. To use another Space name, pass `-SpaceName "your-space-name"`. If the Space already exists, its current visibility is retained; verify it in **Settings → Visibility**. Authentication remains in the Hugging Face CLI; never paste an access token into this repository or chat.

If creation fails, read the CLI error and check your account's current ZeroGPU eligibility and quota. The script uses the `zero-a10g` hardware flavor and applies it again through the Space settings command so an existing CPU-backed Space is not accidentally reused without the required GPU hardware. Hugging Face documents `hf spaces settings SPACE_ID --hardware zero-a10g`; a CPU Space is not a substitute for ZeroGPU.

### Build and Runtime logs

When the script finishes, open the Space URL it prints. If it reports that the Space did not reach RUNNING, the script now prints the Build logs and the last 100 lines of Runtime logs automatically. You can also retrieve them later with:

```powershell
hf spaces logs YOUR_HF_USERNAME/synvoraith-text-to-image --build
hf spaces logs YOUR_HF_USERNAME/synvoraith-text-to-image --tail 200
```

The first build error is usually more useful than later cascading errors. Runtime logs help confirm that the model finished loading and reveal CUDA, PyTorch, dependency, or memory problems.

## Option B — browser-only upload

1. Open the Hugging Face website and create a new Space.
2. Choose **Gradio** as the SDK and select **ZeroGPU** hardware.
3. Choose private or public visibility as required.
4. Open the Space's **Files** tab and upload the branch-root `app.py`, `space/requirements.txt` renamed to the Space-root file `requirements.txt`, and `space/README.md` renamed to the Space-root file `README.md`. The root `requirements.txt` belongs to the original VAE project and should not be used for this Space.
5. Commit the upload and wait for the build.

## After the upload — verify the live Space

Do not treat a successful build or a RUNNING label by itself as proof that image generation works. Run these checks in PowerShell, replacing YOUR_HF_USERNAME if necessary:

```powershell
$space = "YOUR_HF_USERNAME/synvoraith-text-to-image"
hf spaces wait $space --timeout 20m
hf spaces info $space --expand runtime
hf spaces logs $space --tail 200
hf spaces zero-gpu quota
```

Confirm all of the following:

1. The runtime stage is **RUNNING** and the active hardware is **ZeroGPU** (not `cpu-basic`). If the runtime shows the wrong hardware, open **Settings → Hardware**, select ZeroGPU, and wait for the Space to restart.
2. The runtime log shows the SDXL-Turbo pipeline completing its initial model load. Investigate import errors, CUDA errors, CPU fallback, dtype changes, or out-of-memory messages before testing.
3. The quota command shows remaining GPU time. A request can be queued or rejected when your personal quota is exhausted or shared capacity is busy.
4. Open the app URL in a browser. Generate one image using a short prompt, **Standard square (512×512)**, and **one variation**. Confirm the returned image opens in the Gallery and can be downloaded.
5. Only after the 512×512 test succeeds, try one larger format at a time. Check the downloaded image's actual pixel dimensions; the app requests the selected dimensions from the model, but runtime verification is still required.

For a deeper API smoke test, Hugging Face recommends using `gradio_client.Client.view_api()` to discover the Space's actual endpoint and input schema before calling it. Do not guess an endpoint name or argument order. Keep the Space runtime logs open while making the test request so failures are visible.

## Important limitations

- The app uses the pretrained Stability AI SDXL-Turbo model. It does not train a new general-purpose VAE or fine-tune model weights for each prompt.
- ZeroGPU is shared and quota-limited. Hugging Face currently lists 5 minutes of daily GPU quota for free accounts; the quota resets 24 hours after your first GPU use. Requests can queue or fail temporarily when capacity or the user's quota is exhausted. Check the live quota with `hf spaces zero-gpu quota` before testing, since platform limits can change.
- Larger dimensions can consume more GPU memory and time. A 1024×1024 output is a larger canvas, not a guarantee of extra fine detail.
- Review the [SDXL-Turbo model card](https://huggingface.co/stabilityai/sdxl-turbo) and [Stability AI Community License](https://huggingface.co/stabilityai/sdxl-turbo/blob/main/LICENSE.md), including commercial-use conditions.

Official references:
- [Create and manage Spaces](https://huggingface.co/docs/hub/spaces-overview)
- [ZeroGPU documentation](https://huggingface.co/docs/hub/spaces-zerogpu)
- [Hugging Face CLI — Space runtime, logs, and quota](https://huggingface.co/docs/huggingface_hub/en/guides/cli)
- [Spaces as API endpoints — gradio_client](https://huggingface.co/docs/hub/en/spaces-api-endpoints)
