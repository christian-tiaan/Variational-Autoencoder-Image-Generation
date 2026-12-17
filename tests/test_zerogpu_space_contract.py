import ast
from pathlib import Path
import unittest

SOURCE = Path("app.py").read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)


class ZeroGPUAppContractTests(unittest.TestCase):
    def test_uses_sdxl_turbo(self):
        self.assertIn('MODEL_ID = "stabilityai/sdxl-turbo"', SOURCE)

    def test_has_multiple_styles_and_color_palettes(self):
        self.assertIn('"Photorealistic"', SOURCE)
        self.assertIn('"3D render"', SOURCE)
        self.assertIn('"Auto - varied colors"', SOURCE)
        self.assertIn('"Custom color"', SOURCE)

    def test_supports_multiple_variations_and_resolutions(self):
        self.assertIn("count not in (1, 2, 3)", SOURCE)
        self.assertIn("1024: (1024, 1024)", SOURCE)
        self.assertIn("value=1024", SOURCE)

    def test_gallery_has_download_and_fullscreen(self):
        self.assertIn("gr.Gallery(", SOURCE)
        self.assertIn("show_download_button=True", SOURCE)
        self.assertIn("show_fullscreen_button=True", SOURCE)

    def test_generation_is_zero_gpu_decorated(self):
        functions = [node for node in TREE.body if isinstance(node, ast.FunctionDef)]
        target = next(node for node in functions if node.name == "generate_images")
        decorators = [ast.unparse(item) for item in target.decorator_list]
        self.assertTrue(any(item.startswith("spaces.GPU") for item in decorators))

    def test_prompt_steps_and_resolution_are_bounded(self):
        self.assertIn("MAX_PROMPT_LENGTH = 500", SOURCE)
        self.assertIn("steps not in (1, 2, 3, 4)", SOURCE)
        self.assertIn("resolution not in SUPPORTED_SIZES", SOURCE)
        self.assertIn("guidance_scale=0.0", SOURCE)

    def test_discloses_pretrained_model_not_per_request_training(self):
        self.assertIn("does not", SOURCE)
        self.assertIn("fine-tune model weights", SOURCE)
        self.assertIn("Powered by Stability AI", SOURCE)


if __name__ == "__main__":
    unittest.main()
