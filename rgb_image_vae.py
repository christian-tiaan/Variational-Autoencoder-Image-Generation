"""RGB 32x32 variational autoencoder for colorful image variation experiments.

This is a separate research model; it does not replace the Fashion-MNIST API.
"""
from __future__ import annotations

import torch
from torch import nn


class RGBImageVAE(nn.Module):
    def __init__(self, latent_dim: int = 128):
        super().__init__()
        if latent_dim < 8:
            raise ValueError("latent_dim must be at least 8")
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
        )
        self.mu = nn.Linear(128 * 4 * 4, latent_dim)
        self.logvar = nn.Linear(128 * 4 * 4, latent_dim)
        self.decoder_input = nn.Sequential(nn.Linear(latent_dim, 128 * 4 * 4), nn.ReLU(inplace=True))
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (128, 4, 4)),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid(),
        )

    def encode(self, image: torch.Tensor):
        features = self.encoder(image)
        return self.mu(features), self.logvar(features)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor, noise_scale: float = 1.0):
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) * noise_scale

    def decode(self, z: torch.Tensor):
        return self.decoder(self.decoder_input(z))

    def forward(self, image: torch.Tensor, noise_scale: float = 1.0):
        mu, logvar = self.encode(image)
        z = self.reparameterize(mu, logvar, noise_scale)
        return self.decode(z), mu, logvar

    @torch.no_grad()
    def variations(self, image: torch.Tensor, count: int = 4, strength: float = 0.35):
        """Create distinct RGB variations around an uploaded image's latent code."""
        if image.ndim != 4 or image.shape[1:] != (3, 32, 32):
            raise ValueError("Expected an RGB batch with shape [N, 3, 32, 32].")
        if image.shape[0] != 1 or not 1 <= count <= 8 or not 0.0 <= strength <= 1.0:
            raise ValueError("Use one source image, count 1-8, and strength 0-1.")
        mu, logvar = self.encode(image)
        spread = torch.exp(0.5 * logvar).clamp(max=1.0)
        z = mu.expand(count, -1) + torch.randn(count, self.latent_dim, device=image.device) * spread * strength
        return self.decode(z)

    @torch.no_grad()
    def generate(self, count: int = 16):
        z = torch.randn(count, self.latent_dim, device=next(self.parameters()).device)
        return self.decode(z)
