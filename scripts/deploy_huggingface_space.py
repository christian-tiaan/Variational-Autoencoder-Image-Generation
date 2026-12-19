from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import HfApi, get_token
from huggingface_hub.utils import HfHubHTTPError


ROOT = Path(__file__).resolve().parents[1]
SPACE_FOLDER = ROOT / "huggingface-space"
DEFAULT_SPACE_ID = "christian1999123/synvoraith-text-to-image"


def main() -> None:
    if not get_token():
        raise SystemExit(
            "No cached Hugging Face login was found on this computer. "
            "Sign in locally with 'hf auth login', then run this script again. "
            "Never paste your token into ChatGPT or commit it to GitHub."
        )

    repo_id = os.environ.get("HF_SPACE_ID", DEFAULT_SPACE_ID)
    api = HfApi()

    try:
        api.create_repo(
            repo_id=repo_id,
            repo_type="space",
            space_sdk="gradio",
            space_hardware="zero-a10g",
            private=False,
            exist_ok=True,
        )
        runtime = api.request_space_hardware(
            repo_id=repo_id,
            hardware="zero-a10g",
        )
    except HfHubHTTPError as exc:
        raise SystemExit(
            "Hugging Face could not create or enable the free ZeroGPU Space. "
            "Check that this personal account is eligible for ZeroGPU. "
            "No paid hardware fallback was requested."
        ) from exc

    result = api.upload_folder(
        folder_path=str(SPACE_FOLDER),
        repo_id=repo_id,
        repo_type="space",
        commit_message="Deploy Synvoraith FLUX.2 Klein 4B poster generator",
    )

    print(f"Uploaded deployment files: {result}")
    print(f"Space URL: https://huggingface.co/spaces/{repo_id}")
    print(f"Space stage: {runtime.stage}")
    print(f"Requested hardware: {runtime.requested_hardware}")


if __name__ == "__main__":
    main()
