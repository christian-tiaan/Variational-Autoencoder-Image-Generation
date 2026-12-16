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
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    train_set, val_set, test_set = build_datasets(args.dataset, args.data_dir, args.seed)
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    model = VariationalDenoisingAutoencoder(args.latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=args.lr_factor,
        patience=args.scheduler_patience,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / "best_variational_denoising_autoencoder.pth"
    best_val = float("inf")
    best_epoch = 0
    bad_epochs = 0
    history = []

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
        validation_noise = torch.Generator(device=device).manual_seed(
            args.validation_noise_seed
        )
        with torch.inference_mode():
            for clean, _ in val_loader:
                clean = clean.to(device)
                noisy = clean + torch.randn(
                    clean.shape, device=device, dtype=clean.dtype,
                    generator=validation_noise,
                ) * args.noise_sigma
                noisy = noisy.clamp(0.0, 1.0)
                reconstruction, mu, logvar = model(noisy, sample=False)
                loss, _, _ = vae_denoising_loss(
                    reconstruction, clean, mu, logvar, args.beta
                )
                val_total += loss.item()

        train_objective = train_total / len(train_set)
        val_objective = val_total / len(val_set)
        scheduler.step(val_objective)
        improved = val_objective < best_val - args.min_delta
        if improved:
            best_val = val_objective
            best_epoch = epoch
            bad_epochs = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "latent_dim": args.latent_dim,
                "dataset": args.dataset,
                "beta": args.beta,
                "noise_sigma": args.noise_sigma,
                "best_epoch": best_epoch,
                "best_validation_objective": best_val,
            }, best_path)
        else:
            bad_epochs += 1

        history.append({
            "epoch": epoch,
            "train_objective": train_objective,
            "validation_objective": val_objective,
            "learning_rate": optimizer.param_groups[0]["lr"],
        })
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train {train_objective:.4f} | validation {val_objective:.4f} | "
            f"lr {optimizer.param_groups[0]['lr']:.2e}"
        )
        if bad_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}.")
            break

    checkpoint = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    test_total = 0.0
    test_noise = torch.Generator(device=device).manual_seed(args.test_noise_seed)
    with torch.inference_mode():
        for clean, _ in test_loader:
            clean = clean.to(device)
            noisy = clean + torch.randn(
                clean.shape, device=device, dtype=clean.dtype,
                generator=test_noise,
            ) * args.noise_sigma
            noisy = noisy.clamp(0.0, 1.0)
            reconstruction, mu, logvar = model(noisy, sample=False)
            loss, _, _ = vae_denoising_loss(
                reconstruction, clean, mu, logvar, args.beta
            )
            test_total += loss.item()
    test_objective = test_total / len(test_set)
    print(f"Best validation objective: {best_val:.4f} (epoch {best_epoch})")
    print(f"Held-out test objective per image: {test_objective:.4f}")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "latent_dim": args.latent_dim,
            "dataset": args.dataset,
            "beta": args.beta,
            "noise_sigma": args.noise_sigma,
            "best_epoch": best_epoch,
            "best_validation_objective": best_val,
            "test_objective": test_objective,
        },
        output_dir / "variational_denoising_autoencoder.pth",
    )
    import csv
    with (output_dir / "training_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    clean, _ = next(iter(test_loader))
    clean = clean[:16].to(device)
    preview_noise = torch.Generator(device=device).manual_seed(args.test_noise_seed)
    noisy = clean + torch.randn(
        clean.shape, device=device, dtype=clean.dtype, generator=preview_noise
    ) * args.noise_sigma
    noisy = noisy.clamp(0.0, 1.0)
    denoised = model.denoise(noisy)
    save_image(torch.cat([clean, noisy, denoised]), output_dir / "denoising_preview.png",
               nrow=16)
    generated = model.generate(64, device=device)
    save_image(generated, output_dir / "generated_samples.png", nrow=8)
    print(f"Saved best checkpoint and previews to {output_dir.resolve()}")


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
    parser.add_argument("--validation-noise-seed", type=int, default=321)
    parser.add_argument("--test-noise-seed", type=int, default=123)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--scheduler-patience", type=int, default=2)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1 or args.scheduler_patience < 0:
        parser.error("epochs and patience must be positive; scheduler patience cannot be negative.")
    if args.min_delta < 0 or not 0 < args.lr_factor < 1:
        parser.error("min-delta must be non-negative and lr-factor must be between 0 and 1.")
    if args.latent_dim < 1 or args.noise_sigma < 0 or args.beta < 0:
        parser.error("latent dimension must be positive; noise sigma and beta cannot be negative.")
    return args


if __name__ == "__main__":
    train(parse_args())
