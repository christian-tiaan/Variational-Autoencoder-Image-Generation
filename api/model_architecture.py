"""Inference-only model definition; deliberately avoids torchvision so the API stays lightweight."""
from __future__ import annotations

import torch
from torch import nn


class VariationalDenoisingAutoencoder(nn.Module):
    """Architecture-compatible convolutional VAE used by the training script."""

    def __init__(self, latent_dim: int = 16):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        self.to_mu = nn.Linear(64 * 7 * 7, latent_dim)
        self.to_logvar = nn.Linear(64 * 7 * 7, latent_dim)
        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim, 64 * 7 * 7),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (64, 7, 7)),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

    def encode(self, images: torch.Tensor):
        features = self.encoder(images)
        return self.to_mu(features), self.to_logvar(features)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, latent: torch.Tensor):
        return self.decoder(self.decoder_fc(latent))

    def forward(self, images: torch.Tensor, sample: bool = True):
        mu, logvar = self.encode(images)
        latent = self.reparameterize(mu, logvar) if sample else mu
        return self.decode(latent), mu, logvar

    @torch.no_grad()
    def generate(self, count: int, device=None):
        device = device or next(self.parameters()).device
        latent = torch.randn(count, self.latent_dim, device=device)
        return self.decode(latent)

    @torch.no_grad()
    def denoise(self, noisy_images: torch.Tensor):
        self.eval()
        reconstruction, _, _ = self(noisy_images, sample=False)
        return reconstruction
