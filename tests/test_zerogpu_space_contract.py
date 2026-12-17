import ast
from pathlib import Path
import unittest

SOURCE = Path("app.py").read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)


class ZeroGPUAppContractTests(unittest.TestCase):
    def test_uses_sd_turbo(self):
        self.assertIn('MODEL_ID = "stabilityai/sd-turbo"', SOURCE)

    def test_generation_is_zero_gpu_decorated(self):
        functions = [node for node in TREE.body if isinstance(node, ast.FunctionDef)]
        target = next(node for node in functions if node.name == "generate_image")
        decorators = [ast.unparse(item) for item in target.decorator_list]
        self.assertTrue(any(item.startswith("spaces.GPU") for item in decorators))

    def test_prompt_and_steps_are_bounded(self):
        self.assertIn("MAX_PROMPT_LENGTH = 500", SOURCE)
        self.assertIn("steps not in (1, 2, 3, 4)", SOURCE)
        self.assertIn("guidance_scale=0.0", SOURCE)

    def test_attribution_is_visible(self):
        self.assertIn("Powered by Stability AI", SOURCE)


if __name__ == "__main__":
    unittest.main()
