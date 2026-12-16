"""Unified variational denoising autoencoder for MNIST and Fashion-MNIST.

The model learns a Gaussian latent distribution while reconstructing clean targets
from optionally corrupted inputs. Sampling the latent prior enables generation.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torchvision.utils import save_image


class VariationalDenoisingAutoencoder(nn.Module):
    """Shared convolutional VAE that can denoise, reconstruct, and generate."""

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
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2,
                               padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2,
                               padding=1, output_padding=1),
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


def add_gaussian_noise(images: torch.Tensor, sigma: float = 0.4):
    noisy = images + torch.randn_like(images) * sigma
    return noisy.clamp_(0.0, 1.0)


def vae_denoising_loss(reconstruction, clean_targets, mu, logvar, beta=1.0):
    """Per-batch BCE reconstruction term plus beta-weighted KL regularization."""
    reconstruction_loss = F.binary_cross_entropy(
        reconstruction, clean_targets, reduction="sum"
    )
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    total = reconstruction_loss + beta * kl_loss
    return total, reconstruction_loss, kl_loss


def build_datasets(dataset_name: str, data_dir: str, seed: int):
    transform = transforms.ToTensor()
    dataset_class = datasets.MNIST if dataset_name == "mnist" else datasets.FashionMNIST
    full_train = dataset_class(data_dir, train=True, download=True, transform=transform)
    test_set = dataset_class(data_dir, train=False, download=True, transform=transform)
    train_set, val_set = random_split(
        full_train, [55000, 5000],
        generator=torch.Generator().manual_seed(seed),
    )
    return train_set, val_set, test_set


def train(args):
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set, val_set, test_set = build_datasets(args.dataset, args.data_dir, args.seed)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size)
    test_loader = DataLoader(test_set, batch_size=args.batch_size)

    model = VariationalDenoisingAutoencoder(args.latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_total = 0.0
        for clean, _ in train_loader:
            clean = clean.to(device)
            model_input = add_gaussian_noise(clean, args.noise_sigma)
            reconstruction, mu, logvar = model(model_input)
            loss, _, _ = vae_denoising_loss(
                reconstruction, clean, mu, logvar, args.beta
            )
            optimizer.zero_grad(set_to_none=True)
            (loss / clean.size(0)).backward()
            optimizer.step()
            train_total += loss.item()

        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for clean, _ in val_loader:
                clean = clean.to(device)
                noisy = add_gaussian_noise(clean, args.noise_sigma)
                reconstruction, mu, logvar = model(noisy, sample=False)
                loss, _, _ = vae_denoising_loss(
                    reconstruction, clean, mu, logvar, args.beta
                )
                val_total += loss.item()

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train {train_total / len(train_set):.4f} | "
            f"validation {val_total / len(val_set):.4f}"
        )

    model.eval()
    test_total = 0.0
    with torch.no_grad():
        for clean, _ in test_loader:
            clean = clean.to(device)
            noisy = add_gaussian_noise(clean, args.noise_sigma)
            reconstruction, mu, logvar = model(noisy, sample=False)
            loss, _, _ = vae_denoising_loss(
                reconstruction, clean, mu, logvar, args.beta
            )
            test_total += loss.item()
    print(f"Test objective per image: {test_total / len(test_set):.4f}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state_dict": model.state_dict(),
         "latent_dim": args.latent_dim, "dataset": args.dataset},
        output_dir / "variational_denoising_autoencoder.pth",
    )

    clean, _ = next(iter(test_loader))
    clean = clean[:16].to(device)
    noisy = add_gaussian_noise(clean, args.noise_sigma)
    denoised = model.denoise(noisy)
    save_image(torch.cat([clean, noisy, denoised]), output_dir / "denoising_preview.png",
               nrow=16)
    generated = model.generate(64, device=device)
    save_image(generated, output_dir / "generated_samples.png", nrow=8)
    print(f"Saved model and previews to {output_dir.resolve()}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["mnist", "fashion"], default="fashion")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output-dir", default="./outputs")
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--noise-sigma", type=float, default=0.4)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
