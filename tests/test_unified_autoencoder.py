"""CPU smoke tests for the unified variational denoising autoencoder."""

import torch

from unified_autoencoder import (
    VariationalDenoisingAutoencoder,
    add_gaussian_noise,
    vae_denoising_loss,
)


def test_forward_returns_image_and_latent_parameters():
    model = VariationalDenoisingAutoencoder(latent_dim=12)
    images = torch.rand(4, 1, 28, 28)

    reconstruction, mu, logvar = model(images, sample=False)

    assert reconstruction.shape == images.shape
    assert mu.shape == (4, 12)
    assert logvar.shape == (4, 12)
    assert torch.all((reconstruction >= 0) & (reconstruction <= 1))


def test_denoise_and_generate_shapes():
    model = VariationalDenoisingAutoencoder(latent_dim=8)
    noisy = torch.rand(3, 1, 28, 28)

    denoised = model.denoise(noisy)
    generated = model.generate(count=5, device=torch.device("cpu"))

    assert denoised.shape == noisy.shape
    assert generated.shape == (5, 1, 28, 28)


def test_noise_is_clamped_to_valid_image_range():
    clean = torch.ones(2, 1, 28, 28)
    noisy = add_gaussian_noise(clean, sigma=0.8)

    assert noisy.shape == clean.shape
    assert torch.all(noisy >= 0)
    assert torch.all(noisy <= 1)


def test_vae_denoising_loss_is_finite_and_differentiable():
    model = VariationalDenoisingAutoencoder(latent_dim=6)
    clean = torch.rand(2, 1, 28, 28)
    noisy = add_gaussian_noise(clean, sigma=0.2)
    reconstruction, mu, logvar = model(noisy)

    total, reconstruction_loss, kl_loss = vae_denoising_loss(
        reconstruction, clean, mu, logvar, beta=1.0
    )

    assert torch.isfinite(total)
    assert torch.isfinite(reconstruction_loss)
    assert torch.isfinite(kl_loss)
    total.backward()
    assert model.to_mu.weight.grad is not None
