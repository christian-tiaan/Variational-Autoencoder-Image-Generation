from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "local_poster_generator" / "app.py"
REQUIREMENTS = ROOT / "local_poster_generator" / "requirements.txt"
GUIDE = ROOT / "LOCAL_POSTER_GENERATOR.md"


def test_local_generator_has_no_hosted_space_dependency():
    source = APP.read_text(encoding="utf-8")
    assert "import spaces" not in source
    assert "@spaces.GPU" not in source
    assert "AutoPipelineForText2Image" in source
    assert 'DEVICE = "cuda" if torch.cuda.is_available() else "cpu"' in source
    assert "torch.Generator(device=DEVICE)" in source


def test_local_generator_supports_cpu_and_cuda_dtypes():
    source = APP.read_text(encoding="utf-8")
    assert 'DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32' in source
    assert 'pipe.to("cpu")' in source
    assert "pipe.enable_attention_slicing()" in source
    assert "pipe.enable_model_cpu_offload()" in source


def test_local_generator_keeps_poster_formats_and_local_launch():
    source = APP.read_text(encoding="utf-8")
    assert "Social post portrait (4:5)" in source
    assert "Social story / reel (9:16)" in source
    assert "Landscape / LinkedIn (16:9)" in source
    assert "Pinterest pin (2:3)" in source
    assert 'value="Poster / social media"' in source
    assert 'value="Digital art"' in source
    assert 'value="Social post portrait (4:5) · 768×960"' in source
    assert "Poster headline" in source
    assert "Call to action" in source
    assert "Brand logo (optional)" in source
    assert 'demo.queue(max_size=4).launch()' in source


def test_local_requirements_do_not_include_paid_or_space_sdk():
    requirements = REQUIREMENTS.read_text(encoding="utf-8").lower()
    assert "gradio" in requirements
    assert "diffusers" in requirements
    assert "spaces" not in requirements
    assert "api_key" not in requirements


def test_local_setup_guide_explains_zero_cost_and_local_execution():
    guide = GUIDE.read_text(encoding="utf-8").lower()
    assert "no hosted inference api" in guide
    assert "127.0.0.1:7860" in guide
    assert "cpu" in guide
    assert "cuda" in guide


def test_poster_text_overlay_adds_legible_copy_without_changing_canvas_size():
    from PIL import Image, ImageChops

    from local_poster_generator.text_overlay import render_text_overlay

    source = Image.new("RGB", (640, 800), "white")
    result = render_text_overlay(
        source,
        "Build Smarter with AI",
        "Automate repetitive work and focus on growth.",
        "Synvoraith AI",
        "Learn more",
        "White",
    )
    assert result.size == source.size
    assert result.mode == "RGB"
    assert ImageChops.difference(source, result).getbbox() is not None


def test_poster_text_overlay_returns_original_when_no_copy_is_provided():
    from PIL import Image

    from local_poster_generator.text_overlay import render_text_overlay

    source = Image.new("RGB", (320, 320), "white")
    assert render_text_overlay(source) is source



def test_poster_text_overlay_accepts_and_places_a_brand_logo():
    from PIL import Image, ImageChops

    from local_poster_generator.text_overlay import render_text_overlay

    source = Image.new("RGB", (640, 800), "white")
    logo = Image.new("RGBA", (120, 60), (220, 30, 30, 255))
    result = render_text_overlay(source, logo=logo)
    assert result.size == source.size
    assert ImageChops.difference(source, result).getbbox() is not None
    assert result.getpixel((320, 700)) == (255, 255, 255)


def test_windows_diagnostic_script_reports_hardware_without_modifying_system():
    script = ROOT / "scripts" / "diagnose_poster_environment.ps1"
    source = script.read_text(encoding="utf-8")
    assert "Win32_VideoController" in source
    assert "Win32_OperatingSystem" in source
    assert "nvidia-smi" in source
    assert "py -0p" in source
    assert "Win32_LogicalDisk" in source
    assert "No settings were changed and no packages were installed." in source


def test_windows_hardware_diagnostic_is_documented():
    guide = GUIDE.read_text(encoding="utf-8")
    assert r".\\scripts\\diagnose_poster_environment.ps1" in guide
    assert "PyTorch build" in guide


def test_synvoraith_friendly_dark_orange_palette_is_available():
    source = APP.read_text(encoding="utf-8")
    assert '"Dark charcoal & orange"' in source
    assert "avoid blue tones" in source
