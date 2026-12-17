from __future__ import annotations

import random

import gradio as gr
import spaces
import torch
from diffusers import AutoPipelineForText2Image

MODEL_ID = "stabilityai/sd-turbo"
MAX_PROMPT_LENGTH = 500

# ZeroGPU requires the pipeline to be initialized at module scope and placed
# on the CUDA emulation device before GPU execution is requested.
pipe = AutoPipelineForText2Image.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    variant="fp16",
)
pipe.to("cuda")


@spaces.GPU(duration=60)
def generate_image(prompt: str, steps: int, seed: int):
    prompt = (prompt or "").strip()
    if not prompt:
        raise gr.Error("Enter a description of the image you want to create.")
    if len(prompt) > MAX_PROMPT_LENGTH:
        raise gr.Error(f"Keep prompts to {MAX_PROMPT_LENGTH} characters or fewer.")
    if steps not in (1, 2, 3, 4):
        raise gr.Error("Choose between 1 and 4 inference steps.")

    actual_seed = random.randint(0, 2**31 - 1) if seed < 0 else int(seed)
    generator = torch.Generator(device="cuda").manual_seed(actual_seed)
    result = pipe(
        prompt=prompt,
        num_inference_steps=int(steps),
        guidance_scale=0.0,
        width=512,
        height=512,
        generator=generator,
    )
    return result.images[0], f"Generated with SD-Turbo · seed {actual_seed} · {steps} step(s)"


with gr.Blocks(title="Synvoraith Text-to-Image", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # Synvoraith Text-to-Image
        Describe a scene, object, character, or idea. Generate a 512 × 512 image.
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
            steps = gr.Radio(
                choices=[1, 2, 3, 4],
                value=1,
                label="Inference steps (more steps may take longer)",
            )
            seed = gr.Number(
                value=-1,
                precision=0,
                label="Seed (-1 for a random result)",
            )
            generate = gr.Button("Generate image", variant="primary")
            status = gr.Textbox(label="Generation details", interactive=False)
        with gr.Column(scale=1):
            output = gr.Image(label="Generated image", type="pil", height=512)

    generate.click(
        fn=generate_image,
        inputs=[prompt, steps, seed],
        outputs=[output, status],
    )
    gr.Markdown(
        """
        **Powered by Stability AI.** Model: [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo).
        Free ZeroGPU usage is shared and quota-limited; queues or temporary unavailability may occur.
        Generated images may contain errors, and text inside images may not be legible.
        """
    )

if __name__ == "__main__":
    demo.queue(max_size=8).launch()
