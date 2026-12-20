import torch
from rgb_image_vae import RGBImageVAE

def test_rgb_shapes_and_variations():
    model = RGBImageVAE(latent_dim=32).eval()
    image = torch.rand(1, 3, 32, 32)
    reconstruction, mu, logvar = model(image, noise_scale=0)
    assert reconstruction.shape == image.shape
    assert mu.shape == logvar.shape == (1, 32)
    outputs = model.variations(image, count=4, strength=0.4)
    assert outputs.shape == (4, 3, 32, 32)
    assert outputs.min() >= 0 and outputs.max() <= 1
