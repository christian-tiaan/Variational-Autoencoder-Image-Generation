from __future__ import annotations

import random

import gradio as gr
import spaces
import torch
from diffusers import Flux2KleinPipeline

from text_overlay import render_text_overlay

MODEL_ID = "black-forest-labs/FLUX.2-klein-4B"
MAX_PROMPT_LENGTH = 500
MAX_HEADLINE_LENGTH = 100
MAX_SUPPORT_LENGTH = 180
OUTPUT_FORMATS = {
    "Portrait poster (4:5)": (1024, 1280),
    "Square post (1:1)": (1024, 1024),
    "Landscape (16:9)": (1280, 720),
    "Story / Reel (9:16)": (720, 1280),
}

# ZeroGPU requires CUDA placement at module load time. The actual GPU is
# allocated only while a function decorated with @spaces.GPU is running.
print(f"Loading {MODEL_ID} for Hugging Face ZeroGPU...")
pipe = Flux2KleinPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
)
pipe.to("cuda")


@spaces.GPU(duration=30)
def generate_poster(prompt, headline, supporting_text, brand, call_to_action, text_color, output_format, logo, template, template_opacity, seed):
    prompt = (prompt or "").strip()
    if not prompt:
        raise gr.Error("Enter a prompt describing the poster artwork.")
    if len(prompt) > MAX_PROMPT_LENGTH:
        raise gr.Error(f"Keep the prompt to {MAX_PROMPT_LENGTH} characters or fewer.")
    if len(headline or "") > MAX_HEADLINE_LENGTH:
        raise gr.Error(f"Keep the headline to {MAX_HEADLINE_LENGTH} characters or fewer.")
    if len(supporting_text or "") > MAX_SUPPORT_LENGTH:
        raise gr.Error(f"Keep supporting text to {MAX_SUPPORT_LENGTH} characters or fewer.")
    if text_color not in ("White", "Black"):
        raise gr.Error("Choose White or Black text.")
    if output_format not in OUTPUT_FORMATS:
        raise gr.Error("Choose a supported poster format.")
    width, height = OUTPUT_FORMATS[output_format]
    if isinstance(seed, bool) or not isinstance(seed, (int, float)) or int(seed) != seed:
        raise gr.Error("Seed must be a whole number.")
    actual_seed = random.randint(0, 2**31 - 2) if int(seed) < 0 else int(seed) % (2**31 - 1)

    try:
        result = pipe(
            prompt=(
                f"{prompt}. Professional social media poster artwork, "
                "strong focal subject, balanced composition, intentional negative space, "
                "dark charcoal and burnt orange with warm gold highlights, no blue tones, "
                "no text, no letters, no logos, no watermark."
            ),
            num_inference_steps=4,
            guidance_scale=1.0,
            width=width,
            height=height,
            generator=torch.Generator(device="cuda").manual_seed(actual_seed),
        )
        if not result.images:
            raise gr.Error("The model returned no image. Please try again.")
        poster = render_text_overlay(
            result.images[0],
            headline,
            supporting_text,
            brand,
            call_to_action,
            text_color,
            logo,
            template,
            template_opacity,
        )
        return poster, f"Generated with FLUX.2 Klein 4B · {width}×{height} · seed {actual_seed}"
    except gr.Error:
        raise
    except torch.cuda.OutOfMemoryError as exc:
        raise gr.Error("GPU memory was exhausted. Retry with shorter text or a simpler prompt.") from exc
    except Exception as exc:
        raise gr.Error("Generation failed. Please retry with a shorter prompt.") from exc


with gr.Blocks(
    title="Synvoraith AI · Free ZeroGPU Poster Generator",
    theme=gr.themes.Base(
        primary_hue=gr.themes.colors.orange,
        secondary_hue=gr.themes.colors.amber,
        neutral_hue=gr.themes.colors.stone,
    ),
    css="""
    body, .gradio-container { background: #12100e !important; color: #f7f1eb !important; }
    .gradio-container { max-width: 1120px !important; }
    button.primary { background: #df7025 !important; border-color: #df7025 !important; }
    """,
) as demo:
    gr.Markdown(
        """
        # SYNVORAITH AI · POSTER GENERATOR
        Create original poster artwork with FLUX.2 Klein 4B. Add crisp brand copy and an optional logo.
        **Free ZeroGPU hosting · limited daily GPU quota · portrait, square, landscape, and story formats.**
        """
    )
    with gr.Row():
        with gr.Column(scale=1):
            prompt = gr.Textbox(
                label="Describe the image",
                placeholder="Example: abstract intelligent automation network, glowing orange nodes, cinematic dark technology environment",
                lines=4,
                max_length=MAX_PROMPT_LENGTH,
            )
            headline = gr.Textbox(label="Headline", placeholder="WORK SMARTER WITH AI", max_length=MAX_HEADLINE_LENGTH)
            supporting_text = gr.Textbox(
                label="Supporting message",
                placeholder="Turn repetitive work into intelligent workflows.",
                max_length=MAX_SUPPORT_LENGTH,
            )
            with gr.Row():
                brand = gr.Textbox(label="Brand", value="SYNVORAITH AI", max_length=50)
                call_to_action = gr.Textbox(label="Call to action", placeholder="Explore what’s possible", max_length=60)
            with gr.Row():
                text_color = gr.Radio(["White", "Black"], value="White", label="Poster text colour")
                output_format = gr.Radio(list(OUTPUT_FORMATS), value="Portrait poster (4:5)", label="Poster format")
                seed = gr.Number(value=-1, precision=0, label="Seed (-1 = random)")
            template = gr.Image(type="pil", label="Optional poster template overlay (PNG/JPG)", sources=["upload"], height=140)
            template_opacity = gr.Slider(0, 1, value=0.35, step=0.05, label="Template overlay strength")
            logo = gr.Image(type="pil", label="Optional logo upload", sources=["upload"], height=120)
            generate = gr.Button("Generate poster", variant="primary")
        with gr.Column(scale=1):
            output = gr.Image(label="Generated poster", type="pil")
            status = gr.Textbox(label="Generation details", interactive=False)
            gr.Markdown(
                """
                **Free usage note:** Hugging Face ZeroGPU provides a small daily GPU allowance on free accounts.
                Queue availability and remaining quota can limit generation. No paid API is used by this app.
                """
            )
    generate.click(
        fn=generate_poster,
        inputs=[prompt, headline, supporting_text, brand, call_to_action, text_color, output_format, logo, template, template_opacity, seed],
        outputs=[output, status],
    )

if __name__ == "__main__":
    demo.queue(max_size=8).launch()
