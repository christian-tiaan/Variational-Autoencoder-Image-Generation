"""Lightweight class-conditional VAE architecture for Fashion-MNIST.

This model is deliberately separate from the deployed unified denoising VAE.
It learns a label-conditioned latent distribution and generates one of the
10 Fashion-MNIST categories; it is not a text-to-image model.
"""
from __future__ import annotations

import torch
from torch import nn


FASHION_MNIST_CLASSES = (
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)


class ClassConditionalVAE(nn.Module):
    """A compact 28x28 grayscale VAE conditioned on a Fashion-MNIST class."""

    def __init__(self, latent_dim: int = 16, num_classes: int = 10, class_embedding_dim: int = 8):
        super().__init__()
        if latent_dim < 1 or num_classes < 2 or class_embedding_dim < 1:
            raise ValueError("latent_dim and class_embedding_dim must be positive; num_classes must be at least 2.")
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.class_embedding = nn.Embedding(num_classes, class_embedding_dim)
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        encoded_dim = 64 * 7 * 7 + class_embedding_dim
        self.to_mu = nn.Linear(encoded_dim, latent_dim)
        self.to_logvar = nn.Linear(encoded_dim, latent_dim)
        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim + class_embedding_dim, 64 * 7 * 7),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (64, 7, 7)),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

    def _labels(self, labels: torch.Tensor, batch_size: int, device: torch.device) -> torch.Tensor:
        labels = labels.to(device=device, dtype=torch.long).reshape(-1)
        if labels.numel() != batch_size:
            raise ValueError(f"Expected {batch_size} class labels, received {labels.numel()}.")
        if torch.any(labels < 0) or torch.any(labels >= self.num_classes):
            raise ValueError(f"Class labels must be between 0 and {self.num_classes - 1}.")
        return labels

    def encode(self, images: torch.Tensor, labels: torch.Tensor):
        labels = self._labels(labels, images.shape[0], images.device)
        features = self.encoder(images)
        conditioned = torch.cat((features, self.class_embedding(labels)), dim=1)
        return self.to_mu(conditioned), self.to_logvar(conditioned)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, latent: torch.Tensor, labels: torch.Tensor):
        labels = self._labels(labels, latent.shape[0], latent.device)
        conditioned = torch.cat((latent, self.class_embedding(labels)), dim=1)
        return self.decoder(self.decoder_fc(conditioned))

    def forward(self, images: torch.Tensor, labels: torch.Tensor, sample: bool = True):
        mu, logvar = self.encode(images, labels)
        latent = self.reparameterize(mu, logvar) if sample else mu
        return self.decode(latent, labels), mu, logvar

    @torch.no_grad()
    def generate(self, labels: torch.Tensor):
        labels = self._labels(labels, labels.numel(), next(self.parameters()).device)
        latent = torch.randn(labels.shape[0], self.latent_dim, device=labels.device)
        return self.decode(latent, labels)
