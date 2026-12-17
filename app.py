from __future__ import annotations

import random

import gradio as gr
import spaces
import torch
from diffusers import AutoPipelineForText2Image

MODEL_ID = "stabilityai/sdxl-turbo"
MAX_PROMPT_LENGTH = 500
SUPPORTED_SIZES = {512: (512, 512), 768: (768, 768), 1024: (1024, 1024)}
COLOR_PALETTES = {
    "Auto - varied colors": [
        "rich vivid complementary colors, balanced color harmony",
        "warm golden orange and red color palette",
        "cool teal blue and violet color palette",
    ],
    "Vibrant rainbow": ["vibrant rainbow colors, saturated but harmonious"],
    "Warm sunset": ["warm amber, orange, coral and magenta palette"],
    "Cool ocean": ["deep teal, turquoise, ocean blue and aqua palette"],
    "Nature green": ["fresh emerald, forest green and natural earth tones"],
    "Pastel": ["soft pastel pink, lavender, mint and baby blue palette"],
    "Black and white": ["high contrast black and white monochrome"],
    "Custom color": [],
}
IMAGE_STYLES = {
    "Photorealistic": "photorealistic, highly detailed, realistic lighting, professional photography",
    "Digital art": "high quality digital art, detailed composition, polished artwork",
    "3D render": "high quality 3D render, detailed materials, studio lighting",
    "Watercolor": "watercolor painting, artistic paper texture, delicate brushwork",
    "Anime": "anime illustration, expressive details, polished anime artwork",
    "Minimalist": "minimalist composition, clean shapes, intentional negative space",
}

# ZeroGPU requires the pipeline to be initialized at module scope.
pipe = AutoPipelineForText2Image.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    variant="fp16",
)
pipe.to("cuda")


@spaces.GPU(duration=60)
def generate_images(
    prompt: str,
    image_style: str,
    color_palette: str,
    custom_color: str,
    count: int,
    steps: int,
    resolution: int,
    seed: int,
):
    prompt = (prompt or "").strip()
    if not prompt:
        raise gr.Error("Enter a description of the image you want to create.")
    if len(prompt) > MAX_PROMPT_LENGTH:
        raise gr.Error(f"Keep prompts to {MAX_PROMPT_LENGTH} characters or fewer.")
    if image_style not in IMAGE_STYLES:
        raise gr.Error("Choose a supported image style.")
    if color_palette not in COLOR_PALETTES:
        raise gr.Error("Choose a supported color palette.")
    if color_palette == "Custom color" and not (custom_color or "").strip():
        raise gr.Error("Enter a color name or hex value for the custom palette.")
    if count not in (1, 2, 3):
        raise gr.Error("Choose 1, 2, or 3 variations.")
    if steps not in (1, 2, 3, 4):
        raise gr.Error("Choose between 1 and 4 inference steps.")
    if resolution not in SUPPORTED_SIZES:
        raise gr.Error("Choose 512, 768, or 1024 pixels.")

    base_seed = random.randint(0, 2**31 - 1) if seed < 0 else int(seed)
    width, height = SUPPORTED_SIZES[int(resolution)]
    palette_options = COLOR_PALETTES[color_palette]
    generated = []
    used_seeds = []

    for index in range(int(count)):
        if color_palette == "Custom color":
            color_description = f"dominant color palette of {(custom_color or '').strip()}"
        elif color_palette == "Auto - varied colors":
            color_description = palette_options[index % len(palette_options)]
        else:
            color_description = palette_options[0]

        full_prompt = (
            f"{prompt}. Style: {IMAGE_STYLES[image_style]}. "
            f"Color direction: {color_description}."
        )
        actual_seed = (base_seed + index) % (2**31 - 1)
        generator = torch.Generator(device="cuda").manual_seed(actual_seed)
        result = pipe(
            prompt=full_prompt,
            num_inference_steps=int(steps),
            guidance_scale=0.0,
            width=width,
            height=height,
            generator=generator,
        )
        generated.append((result.images[0], f"Variation {index + 1} · {color_description} · seed {actual_seed}"))
        used_seeds.append(str(actual_seed))

    status = (
        f"SDXL-Turbo · {len(generated)} image(s) · {width}×{height} · "
        f"{steps} step(s) · seeds {', '.join(used_seeds)}"
    )
    return generated, status


with gr.Blocks(title="Synvoraith Text-to-Image", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # Synvoraith Text-to-Image
        Describe what you need, choose an image style and colors, then generate multiple variations.
        Download each result at its original resolution.
        """
    )
    with gr.Row():
        with gr.Column(scale=1):
            prompt = gr.Textbox(
                label="What image do you need?",
                placeholder="Example: a modern electric car driving through a futuristic city at sunset",
                lines=4,
                max_lines=6,
                max_length=MAX_PROMPT_LENGTH,
            )
            image_style = gr.Dropdown(
                choices=list(IMAGE_STYLES),
                value="Photorealistic",
                label="Image style",
            )
            color_palette = gr.Dropdown(
                choices=list(COLOR_PALETTES),
                value="Auto - varied colors",
                label="Color palette",
            )
            custom_color = gr.Textbox(
                label="Custom color (name or hex)",
                placeholder="Example: emerald green and gold, or #0F766E",
            )
            count = gr.Radio(choices=[1, 2, 3], value=3, label="Number of variations")
            resolution = gr.Radio(
                choices=[512, 768, 1024],
                value=1024,
                label="Image resolution (square)",
            )
            steps = gr.Radio(
                choices=[1, 2, 3, 4],
                value=4,
                label="Quality steps (4 recommended)",
            )
            seed = gr.Number(value=-1, precision=0, label="Seed (-1 for different random results)")
            generate = gr.Button("Generate images", variant="primary")
            status = gr.Textbox(label="Generation details", interactive=False)
        with gr.Column(scale=1):
            output = gr.Gallery(
                label="Generated image variations",
                columns=1,
                height=900,
                object_fit="contain",
                show_download_button=True,
                show_fullscreen_button=True,
            )

    generate.click(
        fn=generate_images,
        inputs=[prompt, image_style, color_palette, custom_color, count, steps, resolution, seed],
        outputs=[output, status],
    )
    gr.Markdown(
        """
        **Powered by Stability AI.** Model: [SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo).
        This uses a pretrained text-to-image model with prompt-based style and color guidance; it does
        not fine-tune model weights on every user request. The model card recommends 512×512 for
        baseline quality; 768×768 and 1024×1024 create larger files but may reduce image quality.
        Free ZeroGPU usage is shared and quota-limited, and generating multiple images takes longer.
        """
    )

if __name__ == "__main__":
    demo.queue(max_size=8).launch()
