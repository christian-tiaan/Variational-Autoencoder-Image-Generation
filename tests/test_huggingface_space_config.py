from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
SPACE = ROOT / "huggingface-space"


def test_zero_gpu_platform_manages_spaces_package():
    requirements = (SPACE / "requirements.txt").read_text(encoding="utf-8")
    packages = [
        re.split(r"[<>=!~\[]", line.strip(), maxsplit=1)[0].lower()
        for line in requirements.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert "spaces" not in packages


def test_zero_gpu_space_uses_supported_python_version():
    readme = (SPACE / "README.md").read_text(encoding="utf-8")
    assert "hardware: zero-a10g" in readme
    assert re.search(r'^python_version:\s*["\']?3\.12["\']?\s*$', readme, re.MULTILINE)


def test_generation_is_scheduled_with_short_zero_gpu_duration():
    app = (SPACE / "app.py").read_text(encoding="utf-8")
    assert "@spaces.GPU(duration=30)" in app
    assert "num_inference_steps=4" in app
    assert "1024, 1280" in app
    assert "1280, 720" in app
    assert "720, 1280" in app
    assert "output_format" in app
    assert "Optional poster template overlay" in app
    assert "template_opacity" in app
    assert "Flux2KleinPipeline" in app
    assert 'MODEL_ID = "black-forest-labs/FLUX.2-klein-4B"' in app
    assert "stabilityai/sdxl-turbo" not in app

def test_deployment_workflow_creates_only_free_zero_gpu_space():
    workflow = (ROOT / ".github" / "workflows" / "deploy-huggingface-space.yml").read_text(encoding="utf-8")
    assert 'space_hardware="zero-a10g"' in workflow
    assert 'hardware="zero-a10g"' in workflow
    assert 'secrets.HF_TOKEN' in workflow
    assert 'upload_folder(' in workflow
    assert "t4-medium" not in workflow

def test_local_deployment_keeps_authentication_off_github():
    script = (ROOT / "scripts" / "deploy_huggingface_space.py").read_text(encoding="utf-8")
    assert "get_token()" in script
    assert "HfApi()" in script
    assert 'space_hardware="zero-a10g"' in script
    assert "HF_TOKEN" not in script
    assert "secrets.HF_TOKEN" not in script
