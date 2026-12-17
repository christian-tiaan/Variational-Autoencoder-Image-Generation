from __future__ import annotations

import random

import gradio as gr
import spaces
import torch
from diffusers import AutoPipelineForText2Image

MODEL_ID = "stabilityai/sdxl-turbo"
MAX_PROMPT_LENGTH = 500
SUPPORTED_SIZES = {512: (512, 512), 768: (768, 768), 1024: (1024, 1024)}

# ZeroGPU requires the pipeline to be initialized at module scope.
pipe = AutoPipelineForText2Image.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    variant="fp16",
)
pipe.to("cuda")


@spaces.GPU(duration=60)
def generate_image(prompt: str, steps: int, resolution: int, seed: int):
    prompt = (prompt or "").strip()
    if not prompt:
        raise gr.Error("Enter a description of the image you want to create.")
    if len(prompt) > MAX_PROMPT_LENGTH:
        raise gr.Error(f"Keep prompts to {MAX_PROMPT_LENGTH} characters or fewer.")
    if steps not in (1, 2, 3, 4):
        raise gr.Error("Choose between 1 and 4 inference steps.")
    if resolution not in SUPPORTED_SIZES:
        raise gr.Error("Choose 512, 768, or 1024 pixels.")

    actual_seed = random.randint(0, 2**31 - 1) if seed < 0 else int(seed)
    generator = torch.Generator(device="cuda").manual_seed(actual_seed)
    width, height = SUPPORTED_SIZES[int(resolution)]
    result = pipe(
        prompt=prompt,
        num_inference_steps=int(steps),
        guidance_scale=0.0,
        width=width,
        height=height,
        generator=generator,
    )
    return result.images[0], f"SDXL-Turbo · {width}×{height} · seed {actual_seed} · {steps} step(s)"


with gr.Blocks(title="Synvoraith Text-to-Image", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # Synvoraith Text-to-Image
        Describe a scene, object, character, or idea. The default output is 1024×1024.
        Use the image download control to save the generated PNG at its original resolution.
        """
    )
    with gr.Row():
        with gr.Column(scale=1):
            prompt = gr.Textbox(
                label="Image prompt",
                placeholder="A futuristic city at sunset, cinematic concept art...",
                lines=4,
                max_lines=6,
                max_length=MAX_PROMPT_LENGTH,
            )
            resolution = gr.Radio(
                choices=[512, 768, 1024],
                value=1024,
                label="Image resolution (square)",
            )
            steps = gr.Radio(
                choices=[1, 2, 3, 4],
                value=4,
                label="Quality steps (4 recommended; takes longer)",
            )
            seed = gr.Number(
                value=-1,
                precision=0,
                label="Seed (-1 for a random result)",
            )
            generate = gr.Button("Generate image", variant="primary")
            status = gr.Textbox(label="Generation details", interactive=False)
        with gr.Column(scale=1):
            output = gr.Image(
                label="Generated image",
                type="pil",
                height=900,
                show_download_button=True,
                show_fullscreen_button=True,
            )

    generate.click(
        fn=generate_image,
        inputs=[prompt, steps, resolution, seed],
        outputs=[output, status],
    )
    gr.Markdown(
        """
        **Powered by Stability AI.** Model: [SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo).
        The output file is 1024×1024 by default. Larger dimensions increase pixel count but do not
        guarantee more fine detail; SDXL-Turbo's model card recommends 512×512 for its baseline
        quality. Free ZeroGPU usage is shared and quota-limited; queues or temporary unavailability
        may occur.
        """
    )

if __name__ == "__main__":
    demo.queue(max_size=8).launch()
