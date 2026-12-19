from __future__ import annotations

import math
import random

import gradio as gr
import torch
from diffusers import AutoPipelineForText2Image

try:
    from .text_overlay import render_text_overlay
except ImportError:  # Support running this file directly from the repository root.
    from text_overlay import render_text_overlay

MODEL_ID = "stabilityai/sdxl-turbo"
MAX_PROMPT_LENGTH = 500
MAX_CUSTOM_COLOR_LENGTH = 80
ASPECT_RATIOS = {
    "Social post square (1:1) · 1024×1024": (1024, 1024),
    "Social post portrait (4:5) · 768×960": (768, 960),
    "Social story / reel (9:16) · 576×1024": (576, 1024),
    "Poster portrait (3:4) · 768×1024": (768, 1024),
    "Landscape / LinkedIn (16:9) · 1024×576": (1024, 576),
    "Landscape (3:2) · 960×640": (960, 640),
    "Social landscape (1.91:1) · 1024×536": (1024, 536),
    "Pinterest pin (2:3) · 688×1024": (688, 1024),
    "A4-style poster (approx. 1:1.414) · 720×1024": (720, 1024),
    "Standard square (512×512)": (512, 512),
}
IMAGE_TYPES = {
    "General image": "Create a coherent, visually compelling image.",
    "Product photography": "commercial product photography, clean product presentation, controlled studio lighting, accurate materials, uncluttered background",
    "Portrait / people": "well-composed human portrait, natural anatomy, expressive face, realistic hands, flattering lighting",
    "Animals / wildlife": "detailed animal subject, natural anatomy, lifelike fur or feathers, natural environment",
    "Food photography": "appetizing professional food photography, fresh textures, beautiful plating, natural food lighting",
    "Landscape / nature": "immersive landscape photography, atmospheric depth, rich environmental detail",
    "Architecture / interiors": "architectural visualization, accurate perspective, considered materials, balanced natural lighting",
    "Vehicles / transport": "professional automotive photography, accurate vehicle proportions, dynamic composition",
    "Fashion / apparel": "fashion editorial photography, detailed fabric texture, polished styling, professional composition",
    "Logo / brand concept": "clean memorable brand mark concept, simple distinctive silhouette, balanced negative space, vector-like finish",
    "Icon / sticker": "clear centered icon illustration, simple readable silhouette, crisp edges, minimal background",
    "Poster / social media": "professional social media poster artwork, deliberate headline-safe area, strong visual hierarchy, one clear focal point, balanced margins, polished brand-campaign composition; do not generate words, letters, logos or watermarks",
    "Book cover / album art": "premium cover artwork, strong central concept, cinematic composition, leave room for title typography",
    "Wallpaper / background": "high-quality seamless-feeling background artwork, balanced composition, no text, suitable as a digital wallpaper",
    "Fantasy / concept art": "imaginative cinematic concept art, rich worldbuilding, intricate environment detail",
    "Educational illustration": "clear explanatory illustration, organized visual elements, simple readable composition, no tiny text",
    "Technical / scientific concept": "scientific concept visualization, clear structure, accurate-looking components, clean educational composition, avoid tiny labels",
    "Diagram / infographic artwork": "well-organized infographic-style visual, clear grouping, balanced layout, simple visual symbols, leave text areas blank for later editing",
    "YouTube / video thumbnail": "bold high-contrast video thumbnail artwork, expressive focal subject, clear visual hierarchy, readable at small size, no generated lettering",
    "Game asset / character": "original game concept asset, distinctive silhouette, polished character or environment design, production concept art",
    "Pattern / texture": "high-quality repeating pattern or material texture, consistent visual rhythm, seamless-looking surface",
    "Greeting card / invitation": "elegant greeting card artwork, decorative composition, intentional empty space for custom wording",
    "Travel / destination concept": "evocative travel destination image, atmospheric location details, professional tourism photography",
}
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
    "Earth tones": ["muted clay, sand, terracotta, olive and warm brown palette"],
    "Luxury": ["black, champagne gold and ivory luxury palette"],
    "Dark charcoal & orange": ["deep charcoal black, warm burnt orange, amber highlights and soft ivory accents; avoid blue tones"],
    "Monochrome": ["cohesive monochromatic shades with strong tonal contrast"],
    "Black and white": ["high contrast black and white monochrome"],
    "Custom color": [],
}
IMAGE_STYLES = {
    "Photorealistic": "photorealistic, realistic lighting, professional photography",
    "Digital art": "polished digital illustration, detailed composition",
    "3D render": "high quality 3D render, detailed materials, studio lighting",
    "Watercolor": "watercolor painting, artistic paper texture, delicate brushwork",
    "Anime": "anime illustration, expressive details, polished anime artwork",
    "Minimalist": "minimalist composition, clean shapes, intentional negative space",
    "Oil painting": "traditional oil painting, visible brushwork, rich layered pigments",
    "Cinematic": "cinematic film still, dramatic lighting, atmospheric depth",
    "Vector illustration": "crisp vector illustration, clean contours, simplified shapes",
    "Pixel art": "precise pixel art, deliberate pixel clusters, retro game aesthetic",
}

# Run entirely on the user's computer. No hosted inference API is used.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

print(f"Loading {MODEL_ID} on {DEVICE}. The first run downloads the model weights.")
pipeline_options = {"torch_dtype": DTYPE}
if DEVICE == "cuda":
    pipeline_options["variant"] = "fp16"

pipe = AutoPipelineForText2Image.from_pretrained(MODEL_ID, **pipeline_options)
if DEVICE == "cuda":
    # Keep inactive components in system RAM to reduce peak VRAM requirements.
    # This trades some speed for compatibility with more modest GPUs.
    pipe.enable_model_cpu_offload()
else:
    pipe.to("cpu")
    # Reduce peak memory use on CPU; generation will be slower than on a GPU.
    pipe.enable_attention_slicing()


def generate_images(
    prompt: str,
    image_type: str,
    image_style: str,
    color_palette: str,
    custom_color: str,
    count: int,
    aspect_ratio: str,
    seed: int,
    headline: str,
    subheading: str,
    brand_name: str,
    call_to_action: str,
    text_color: str,
    logo,
):
    prompt = (prompt or "").strip()
    if not prompt:
        raise gr.Error("Enter a description of the image you want to create.")
    if len(prompt) > MAX_PROMPT_LENGTH:
        raise gr.Error(f"Keep prompts to {MAX_PROMPT_LENGTH} characters or fewer.")
    if image_type not in IMAGE_TYPES:
        raise gr.Error("Choose a supported image category.")
    if image_style not in IMAGE_STYLES:
        raise gr.Error("Choose a supported image style.")
    if color_palette not in COLOR_PALETTES:
        raise gr.Error("Choose a supported color palette.")
    if color_palette == "Custom color":
        custom_color = (custom_color or "").strip()
        if not custom_color:
            raise gr.Error("Enter a color name or hex value for the custom palette.")
        if len(custom_color) > MAX_CUSTOM_COLOR_LENGTH:
            raise gr.Error(f"Keep custom color descriptions to {MAX_CUSTOM_COLOR_LENGTH} characters or fewer.")
    if isinstance(count, bool) or not isinstance(count, int) or count not in (1, 2):
        raise gr.Error("Choose 1 or 2 variations.")
    if aspect_ratio not in ASPECT_RATIOS:
        raise gr.Error("Choose a supported aspect ratio.")
    if count == 2 and aspect_ratio == "Social post square (1:1) · 1024×1024":
        raise gr.Error(
            "Two 1024×1024 images may require substantial local memory and processing time. "
            "Choose one variation or use a smaller image size."
        )
    if (
        isinstance(seed, bool)
        or not isinstance(seed, (int, float))
        or (isinstance(seed, float) and not math.isfinite(seed))
        or int(seed) != seed
        or seed < -1
        or seed > 2**31 - 2
    ):
        raise gr.Error("Seed must be -1 (random) or a whole number from 0 to 2147483646.")

    base_seed = random.randint(0, 2**31 - 2) if seed == -1 else int(seed)
    width, height = ASPECT_RATIOS[aspect_ratio]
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
            f"{prompt}. Image category: {IMAGE_TYPES[image_type]}. "
            f"Visual style: {IMAGE_STYLES[image_style]}. "
            f"Color direction: {color_description}. "
            "High quality composition, clear subject, coherent details."
        )
        actual_seed = (base_seed + index) % (2**31 - 1)
        generator = torch.Generator(device=DEVICE).manual_seed(actual_seed)
        try:
            result = pipe(
                prompt=full_prompt,
                num_inference_steps=4,
                guidance_scale=0.0,
                width=width,
                height=height,
                generator=generator,
            )
        except torch.cuda.OutOfMemoryError as exc:
            raise gr.Error(
                "The local device ran out of memory for this image size. "
                "Try Standard square (512×512), generate one image, or close other applications."
            ) from exc
        except Exception as exc:
            raise gr.Error(
                "Image generation failed temporarily. Please retry with a simpler prompt "
                "or a smaller image size and one variation."
            ) from exc
        if not result.images:
            raise gr.Error("The model returned no image. Please try again.")
        poster_image = render_text_overlay(
            result.images[0], headline, subheading, brand_name, call_to_action, text_color, logo
        )
        generated.append(
            (poster_image, f"{image_type} · {image_style} · {color_description} · seed {actual_seed}")
        )
        used_seeds.append(str(actual_seed))

    status = (
        f"SDXL-Turbo · {len(generated)} image(s) · {width}×{height} · "
        f"{aspect_ratio} · seeds {', '.join(used_seeds)}"
    )
    return generated, status


with gr.Blocks(title="Synvoraith AI Poster Creator", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # Synvoraith AI Poster Creator
        Create original artwork and finished social posters. Add your own headline, supporting text,
        company name and call-to-action after the image is generated.
        """
    )
    with gr.Row():
        with gr.Column(scale=1):
            prompt = gr.Textbox(
                label="What image do you need?",
                placeholder="Example: premium glass perfume bottle on a warm sandstone pedestal, luxury studio product photography",
                lines=4,
                max_lines=6,
                max_length=MAX_PROMPT_LENGTH,
            )
            image_type = gr.Dropdown(
                choices=list(IMAGE_TYPES),
                value="Poster / social media",
                label="Image category / use case",
            )
            image_style = gr.Dropdown(
                choices=list(IMAGE_STYLES),
                value="Digital art",
                label="Visual style",
            )
            color_palette = gr.Dropdown(
                choices=list(COLOR_PALETTES),
                value="Auto - varied colors",
                label="Color palette",
            )
            custom_color = gr.Textbox(
                label="Custom color (name or hex)",
                placeholder="Example: emerald green and gold, or #0F766E",
                max_length=MAX_CUSTOM_COLOR_LENGTH,
            )
            count = gr.Radio(choices=[1, 2], value=1, label="Number of variations")
            aspect_ratio = gr.Dropdown(
                choices=list(ASPECT_RATIOS),
                value="Social post portrait (4:5) · 768×960",
                label="Output format / resolution",
            )
            seed = gr.Number(value=-1, precision=0, minimum=-1, maximum=2**31 - 2, label="Seed (-1 for random results)")
            with gr.Accordion("Poster text and branding (optional)", open=True):
                headline = gr.Textbox(label="Poster headline", placeholder="Example: Build Smarter with AI", max_length=100)
                subheading = gr.Textbox(label="Supporting text", placeholder="A short message that explains the idea", max_length=180)
                brand_name = gr.Textbox(label="Brand / company", placeholder="Example: Synvoraith AI", max_length=50)
                call_to_action = gr.Textbox(label="Call to action", placeholder="Example: Learn more", max_length=60)
                text_color = gr.Radio(choices=["White", "Black"], value="White", label="Text color")
                logo = gr.Image(type="pil", sources=["upload"], label="Brand logo (optional)", height=140)
            gr.Examples(
                examples=[
                    ["Luxury glass perfume bottle on a sandstone pedestal", "Product photography", "Photorealistic", "Luxury", "", 1, "Social post square (1:1) · 1024×1024", -1],
                    ["Minimal premium product campaign poster for a sustainable skincare brand, blank headline area at top", "Poster / social media", "Photorealistic", "Nature green", "", 1, "Social post portrait (4:5) · 768×960", -1],
                    ["A bold abstract AI technology campaign visual with empty space for a headline", "Poster / social media", "Digital art", "Warm sunset", "", 1, "Social story / reel (9:16) · 576×1024", -1],
                    ["A clean visual explaining the water cycle using simple symbols", "Diagram / infographic artwork", "Vector illustration", "Cool ocean", "", 1, "Landscape / LinkedIn (16:9) · 1024×576", -1],
                    ["A friendly red panda sitting among autumn leaves", "Animals / wildlife", "Digital art", "Warm sunset", "", 1, "Poster portrait (3:4) · 768×1024", -1],
                    ["Minimal botanical art with a clear blank headline area, elegant green leaves and warm paper texture", "Poster / social media", "Digital art", "Nature green", "", 1, "Pinterest pin (2:3) · 688×1024", -1],
                    ["Clean editorial event poster artwork with generous empty space for event details", "Poster / social media", "Minimalist", "Luxury", "", 1, "A4-style poster (approx. 1:1.414) · 720×1024", -1],
                    ["Elegant botanical repeating pattern with fine leaves", "Pattern / texture", "Watercolor", "Nature green", "", 1, "Standard square (512×512)", -1],
                ],
                inputs=[prompt, image_type, image_style, color_palette, custom_color, count, aspect_ratio, seed],
                label="Try an example prompt",
            )
            generate = gr.Button("Generate image", variant="primary")
            status = gr.Textbox(label="Generation details", interactive=False)
        with gr.Column(scale=1):
            output = gr.Gallery(
                label="Generated image",
                columns=1,
                height=900,
                object_fit="contain",
                show_download_button=True,
                show_fullscreen_button=True,
            )

    generate.click(
        fn=generate_images,
        inputs=[prompt, image_type, image_style, color_palette, custom_color, count, aspect_ratio, seed, headline, subheading, brand_name, call_to_action, text_color, logo],
        outputs=[output, status],
        concurrency_limit=1,
    )
    gr.Markdown(
        """
        **Powered by Stability AI.** Model: [SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo).
        This app uses a pretrained model with prompt-based category, style and color guidance; it does
        not fine-tune model weights on each request. It supports product, portrait, animal, food,
        landscape, architecture, vehicle, fashion, logo-concept, icon, poster-art, cover-art,
        wallpaper, fantasy and educational illustration workflows. Image models can still make
        mistakes in fine details, hands and logos. Optional poster text is added afterward with a local typography overlay for crisp, readable wording.
        Social formats include square posts, 4:5 portrait posts, 9:16 stories/reels, 3:4 posters and
        16:9 landscape artwork, 1.91:1 landscape posts, 2:3 Pinterest-style pins and A4-proportion posters. Larger canvases may take longer and do not guarantee more detail.
        """
    )

if __name__ == "__main__":
    demo.queue(max_size=4).launch()
