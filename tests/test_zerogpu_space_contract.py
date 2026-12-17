import ast
from pathlib import Path
import unittest

SOURCE = Path("app.py").read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)


class ZeroGPUAppContractTests(unittest.TestCase):
    def test_uses_sdxl_turbo(self):
        self.assertIn('MODEL_ID = "stabilityai/sdxl-turbo"', SOURCE)

    def test_supports_three_resolutions_and_defaults_to_1024(self):
        self.assertIn("SUPPORTED_SIZES = {512:", SOURCE)
        self.assertIn("768: (768, 768)", SOURCE)
        self.assertIn("1024: (1024, 1024)", SOURCE)
        self.assertIn("value=1024", SOURCE)

    def test_large_preview_and_original_download_are_enabled(self):
        self.assertIn("height=900", SOURCE)
        self.assertIn("show_download_button=True", SOURCE)
        self.assertIn("show_fullscreen_button=True", SOURCE)

    def test_generation_is_zero_gpu_decorated(self):
        functions = [node for node in TREE.body if isinstance(node, ast.FunctionDef)]
        target = next(node for node in functions if node.name == "generate_image")
        decorators = [ast.unparse(item) for item in target.decorator_list]
        self.assertTrue(any(item.startswith("spaces.GPU") for item in decorators))

    def test_prompt_steps_and_resolution_are_bounded(self):
        self.assertIn("MAX_PROMPT_LENGTH = 500", SOURCE)
        self.assertIn("steps not in (1, 2, 3, 4)", SOURCE)
        self.assertIn("resolution not in SUPPORTED_SIZES", SOURCE)
        self.assertIn("guidance_scale=0.0", SOURCE)

    def test_attribution_is_visible(self):
        self.assertIn("Powered by Stability AI", SOURCE)


if __name__ == "__main__":
    unittest.main()
