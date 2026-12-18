import ast
from pathlib import Path
import unittest

SOURCE = Path("app.py").read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)


class ZeroGPUAppContractTests(unittest.TestCase):
    def test_uses_sdxl_turbo(self):
        self.assertIn('MODEL_ID = "stabilityai/sdxl-turbo"', SOURCE)

    def test_covers_common_image_use_cases(self):
        for category in (
            "Product photography", "Portrait / people", "Animals / wildlife",
            "Food photography", "Landscape / nature", "Architecture / interiors",
            "Vehicles / transport", "Fashion / apparel", "Logo / brand concept",
            "Icon / sticker", "Poster / social media", "Book cover / album art",
            "Wallpaper / background", "Fantasy / concept art", "Educational illustration",
            "Technical / scientific concept", "Diagram / infographic artwork",
            "YouTube / video thumbnail", "Game asset / character",
            "Pattern / texture", "Greeting card / invitation", "Travel / destination concept",
        ):
            with self.subTest(category=category):
                self.assertIn(category, SOURCE)

    def test_has_multiple_visual_styles_and_color_palettes(self):
        for value in (
            '"Photorealistic"', '"Digital art"', '"3D render"', '"Watercolor"',
            '"Anime"', '"Oil painting"', '"Cinematic"', '"Vector illustration"',
            '"Pixel art"', '"Auto - varied colors"', '"Custom color"',
            '"Earth tones"', '"Luxury"',
        ):
            with self.subTest(value=value):
                self.assertIn(value, SOURCE)

    def test_supports_aspect_ratios_and_bounded_variations(self):
        for value in (
            '"Social post square (1:1) · 1024×1024"',
            '"Social post portrait (4:5) · 768×960"',
            '"Social story / reel (9:16) · 576×1024"',
            '"Poster portrait (3:4) · 768×1024"',
            '"Landscape / LinkedIn (16:9) · 1024×576"',
            '"Landscape (3:2) · 960×640"',
            '"Social landscape (1.91:1) · 1024×536"',
            '"Pinterest pin (2:3) · 688×1024"',
            '"A4-style poster (approx. 1:1.414) · 720×1024"',
            '"Standard square (512×512)"',
            "isinstance(count, bool)", "not isinstance(count, int)",
            "count not in (1, 2)", "value=1",
        ):
            with self.subTest(value=value):
                self.assertIn(value, SOURCE)

    def test_output_dimensions_are_model_compatible_and_reach_pipeline(self):
        assignment = next(
            node for node in TREE.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "ASPECT_RATIOS"
                    for target in node.targets)
        )
        dimensions = ast.literal_eval(assignment.value)
        self.assertGreaterEqual(len(dimensions), 1)
        for label, (width, height) in dimensions.items():
            with self.subTest(format=label):
                self.assertGreaterEqual(width, 512)
                self.assertGreaterEqual(height, 512)
                self.assertLessEqual(width, 1024)
                self.assertLessEqual(height, 1024)
                self.assertEqual(width % 8, 0)
                self.assertEqual(height % 8, 0)

        pipeline_calls = [
            node for node in ast.walk(TREE)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "pipe"
        ]
        self.assertTrue(pipeline_calls)
        self.assertTrue(any(
            {"width", "height"}.issubset({keyword.arg for keyword in call.keywords})
            for call in pipeline_calls
        ))

    def test_zero_gpu_import_precedes_torch_import(self):
        imports = {
            alias.name: node.lineno
            for node in TREE.body
            if isinstance(node, ast.Import)
            for alias in node.names
        }
        self.assertIn("spaces", imports)
        self.assertIn("torch", imports)
        self.assertLess(imports["spaces"], imports["torch"])

    def test_pipeline_is_loaded_at_module_scope_and_moved_to_cuda(self):
        pipe_assignment = next(
            node for node in TREE.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "pipe"
                    for target in node.targets)
        )
        self.assertIsInstance(pipe_assignment.value, ast.Call)
        self.assertEqual(ast.unparse(pipe_assignment.value.func),
                         "AutoPipelineForText2Image.from_pretrained")
        cuda_move = next(
            node for node in TREE.body
            if isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func) == "pipe.to"
        )
        self.assertEqual(ast.literal_eval(cuda_move.value.args[0]), "cuda")
        self.assertLess(pipe_assignment.lineno, cuda_move.lineno)

    def test_default_output_format_matches_a_supported_choice(self):
        self.assertIn('value="Social post square (1:1) · 1024×1024"', SOURCE)
        self.assertIn('"Social post square (1:1) · 1024×1024": (1024, 1024)', SOURCE)

    def test_rejects_two_large_square_images_on_free_gpu(self):
        self.assertIn('count == 2 and aspect_ratio == "Social post square (1:1) · 1024×1024"', SOURCE)
        self.assertIn("Two 1024×1024 images may exceed the free GPU time limit", SOURCE)
        self.assertIn("Social story / reel (9:16) · 576×1024", SOURCE)
        self.assertIn("Poster / social media", SOURCE)
        self.assertIn("do not generate words, letters, logos or watermarks", SOURCE)

    def test_gallery_has_download_and_fullscreen(self):
        self.assertIn("gr.Gallery(", SOURCE)
        self.assertIn("show_download_button=True", SOURCE)
        self.assertIn("show_fullscreen_button=True", SOURCE)

    def test_generation_event_serializes_access_to_shared_pipeline(self):
        click_calls = [
            node for node in ast.walk(TREE)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "click"
        ]
        generation_event = next(
            call for call in click_calls
            if any(keyword.arg == "fn" and isinstance(keyword.value, ast.Name)
                   and keyword.value.id == "generate_images" for keyword in call.keywords)
        )
        concurrency_limit = next(
            keyword.value for keyword in generation_event.keywords
            if keyword.arg == "concurrency_limit"
        )
        self.assertEqual(ast.literal_eval(concurrency_limit), 1)

    def test_generation_is_zero_gpu_decorated_with_bounded_duration(self):
        functions = [node for node in TREE.body if isinstance(node, ast.FunctionDef)]
        target = next(node for node in functions if node.name == "generate_images")
        decorator = next(
            item for item in target.decorator_list
            if isinstance(item, ast.Call) and ast.unparse(item.func) == "spaces.GPU"
        )
        duration = next(keyword.value for keyword in decorator.keywords
                        if keyword.arg == "duration")
        self.assertEqual(ast.literal_eval(duration), 60)

    def test_prompt_and_inputs_are_validated(self):
        self.assertIn("MAX_PROMPT_LENGTH = 500", SOURCE)
        self.assertIn("image_type not in IMAGE_TYPES", SOURCE)
        self.assertIn("image_style not in IMAGE_STYLES", SOURCE)
        self.assertIn("color_palette not in COLOR_PALETTES", SOURCE)
        self.assertIn("aspect_ratio not in ASPECT_RATIOS", SOURCE)
        self.assertIn("MAX_CUSTOM_COLOR_LENGTH = 80", SOURCE)
        self.assertIn("len(custom_color) > MAX_CUSTOM_COLOR_LENGTH", SOURCE)
        self.assertIn("max_length=MAX_CUSTOM_COLOR_LENGTH", SOURCE)
        self.assertIn("guidance_scale=0.0", SOURCE)

    def test_seed_is_bounded_and_rejects_invalid_values(self):
        self.assertIn("math.isfinite(seed)", SOURCE)
        self.assertIn("int(seed) != seed", SOURCE)
        self.assertIn("seed < -1", SOURCE)
        self.assertIn("seed > 2**31 - 2", SOURCE)
        self.assertIn("minimum=-1", SOURCE)
        self.assertIn("maximum=2**31 - 2", SOURCE)

    def test_discloses_pretrained_model_and_attribution(self):
        self.assertIn("pretrained model", SOURCE)
        self.assertIn("does", SOURCE)
        self.assertIn("fine-tune model weights", SOURCE)
        self.assertIn("Powered by Stability AI", SOURCE)

    def test_generation_errors_are_user_friendly(self):
        self.assertIn("torch.cuda.OutOfMemoryError", SOURCE)
        self.assertIn("free GPU ran out of memory", SOURCE)
        self.assertIn("Try Standard square (512×512)", SOURCE)
        self.assertIn("Image generation failed temporarily", SOURCE)
        self.assertIn("if not result.images", SOURCE)

    def test_windows_deployment_script_uses_zero_gpu_and_keeps_auth_local(self):
        script = Path("scripts/deploy-huggingface-space.ps1").read_text(encoding="utf-8")
        for value in (
            "hf auth whoami --raw",
            "$authenticatedUsername = [string]$identity.name",
            "--type space",
            "--space-sdk gradio",
            "--flavor zero-a10g",
            "hf spaces settings $spaceId --hardware zero-a10g",
            "--private",
            "hf spaces wait",
            "hf spaces logs $spaceId --build",
            "hf spaces logs $spaceId --tail 100",
            "Deployment was uploaded, but the Space did not reach RUNNING",
            "git -C $spaceDir push",
            "app.py",
            "requirements.txt",
            "$sourceBase/space/requirements.txt",
            "space/README.md",
        ):
            with self.subTest(value=value):
                self.assertIn(value, script)
        self.assertNotIn("hf_", script)
        self.assertIn("hf auth login", script)
        self.assertIn('Join-Path (Join-Path $workRoot $HfUsername) $SpaceName', script)
        self.assertIn('Split-Path -Parent $spaceDir', script)
        self.assertIn("$HfUsername -notmatch '^[A-Za-z0-9-]+$'", script)
        self.assertIn('$spaceId = "$HfUsername/$SpaceName"', script)
        self.assertLess(script.index("$HfUsername = $authenticatedUsername"),
                        script.index('$spaceId = "$HfUsername/$SpaceName"'))
        self.assertEqual(script.count("hf repos create "), 1)
        self.assertEqual(script.count("$visibility = if ($Public)"), 1)

    def test_deployment_guide_documents_runtime_and_api_smoke_checks(self):
        guide = Path("DEPLOY_ZEROGPU.md").read_text(encoding="utf-8")
        option_a = guide.split("## Option A", 1)[1].split("## Option B", 1)[0]
        self.assertIn("hf spaces zero-gpu quota", option_a)
        self.assertIn("deploy-huggingface-space.ps1", option_a)
        self.assertIn("reads the username from the account", option_a)
        self.assertIn("do **not** need to clone or upload", option_a)
        self.assertIn("private", option_a.lower())
        self.assertIn("Do not paste an access token", guide)
        self.assertIn("Build and Runtime logs", option_a)
        self.assertIn("hf spaces info $space --expand runtime", guide)
        self.assertIn("gradio_client.Client.view_api()", guide)
        self.assertIn("actual pixel dimensions", guide)
        self.assertIn("space/requirements.txt", guide)
        self.assertIn("original VAE project", guide)

    def test_space_sdk_manages_gradio_dependency(self):
        requirements = Path("requirements.txt").read_text(encoding="utf-8").lower()
        packages = [line.strip().split("=", 1)[0].split("<", 1)[0].split(">", 1)[0]
                    for line in requirements.splitlines()
                    if line.strip() and not line.lstrip().startswith("#")]
        self.assertNotIn("gradio", packages)
        self.assertNotIn("spaces", packages)
        self.assertNotIn("huggingface_hub", packages)
        self.assertIn("torch>=2.0", requirements)
        space_requirements = Path("space/requirements.txt").read_text(encoding="utf-8").lower()
        self.assertIn("diffusers", space_requirements)
        self.assertFalse(any(line.strip().lower().startswith("torch")
                             for line in space_requirements.splitlines()))
        readme = Path("space/README.md").read_text(encoding="utf-8")
        self.assertIn("sdk: gradio", readme)
        self.assertIn("sdk_version: 5.49.1", readme)

    def test_readme_points_to_deployment_guide_and_discloses_model_scope(self):
        readme = Path("space/README.md").read_text(encoding="utf-8")
        self.assertIn("title: Synvoraith Text-to-Image", readme)
        self.assertIn("[step-by-step ZeroGPU deployment guide](https://github.com/christian-tiaan/Variational-Autoencoder-Image-Generation/blob/huggingface-zero-gpu-space/DEPLOY_ZEROGPU.md)", readme)
        self.assertIn("does **not** train or fine-tune", readme)
        self.assertIn("does not yet edit or transform uploaded reference images", readme)


if __name__ == "__main__":
    unittest.main()
", script)
        self.assertIn('$spaceId = "$HfUsername/$SpaceName"', script)
        self.assertLess(script.index("$HfUsername = $authenticatedUsername"),
                        script.index('$spaceId = "$HfUsername/$SpaceName"'))
        self.assertEqual(script.count("hf repos create "), 1)
        self.assertEqual(script.count("$visibility = if ($Public)"), 1)
        self.assertNotIn("$HfUsername -notmatch '^[A-Za-z0-9-]+\\n", script)

    def test_deployment_guide_documents_runtime_and_api_smoke_checks(self):
        guide = Path("DEPLOY_ZEROGPU.md").read_text(encoding="utf-8")
        option_a = guide.split("## Option A", 1)[1].split("## Option B", 1)[0]
        self.assertIn("hf spaces zero-gpu quota", option_a)
        self.assertIn("deploy-huggingface-space.ps1", option_a)
        self.assertIn("reads the username from the account", option_a)
        self.assertIn("do **not** need to clone or upload", option_a)
        self.assertIn("private", option_a.lower())
        self.assertIn("Do not paste an access token", guide)
        self.assertIn("Build and Runtime logs", option_a)
        self.assertIn("hf spaces info $space --expand runtime", guide)
        self.assertIn("gradio_client.Client.view_api()", guide)
        self.assertIn("actual pixel dimensions", guide)
        self.assertIn("space/requirements.txt", guide)
        self.assertIn("original VAE project", guide)

    def test_space_sdk_manages_gradio_dependency(self):
        requirements = Path("requirements.txt").read_text(encoding="utf-8").lower()
        packages = [line.strip().split("=", 1)[0].split("<", 1)[0].split(">", 1)[0]
                    for line in requirements.splitlines()
                    if line.strip() and not line.lstrip().startswith("#")]
        self.assertNotIn("gradio", packages)
        self.assertNotIn("spaces", packages)
        self.assertNotIn("huggingface_hub", packages)
        self.assertIn("torch>=2.0", requirements)
        space_requirements = Path("space/requirements.txt").read_text(encoding="utf-8").lower()
        self.assertIn("diffusers", space_requirements)
        self.assertFalse(any(line.strip().lower().startswith("torch")
                             for line in space_requirements.splitlines()))
        readme = Path("space/README.md").read_text(encoding="utf-8")
        self.assertIn("sdk: gradio", readme)
        self.assertIn("sdk_version: 5.49.1", readme)

    def test_readme_points_to_deployment_guide_and_discloses_model_scope(self):
        readme = Path("space/README.md").read_text(encoding="utf-8")
        self.assertIn("title: Synvoraith Text-to-Image", readme)
        self.assertIn("[step-by-step ZeroGPU deployment guide](https://github.com/christian-tiaan/Variational-Autoencoder-Image-Generation/blob/huggingface-zero-gpu-space/DEPLOY_ZEROGPU.md)", readme)
        self.assertIn("does **not** train or fine-tune", readme)
        self.assertIn("does not yet edit or transform uploaded reference images", readme)


if __name__ == "__main__":
    unittest.main()
