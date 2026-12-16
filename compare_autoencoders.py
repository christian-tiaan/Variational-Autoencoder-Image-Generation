"""Controlled comparison: deterministic denoising AE vs unified variational AE.

Both models are trained from scratch on the same MNIST split and evaluated on
the same fixed noisy test tensors. This is a reproducible experiment script;
it does not contain precomputed or assumed performance results.
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torchvision.utils import save_image

from unified_autoencoder import VariationalDenoisingAutoencoder


class DeterministicDenoisingAutoencoder(nn.Module):
    """Architecture matching the original source notebook (latent_dim=64)."""

    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, latent_dim),
        )
        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim, 64 * 7 * 7),
            nn.ReLU(),
        )
        self.decoder_conv = nn.Sequential(
            nn.Unflatten(1, (64, 7, 7)),
            nn.ConvTranspose2d(
                64, 32, kernel_size=3, stride=2, padding=1, output_padding=1
            ),
            nn.ReLU(),
            nn.ConvTranspose2d(
                32, 1, kernel_size=3, stride=2, padding=1, output_padding=1
            ),
            nn.Sigmoid(),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        latent = self.encoder(images)
        features = self.decoder_fc(latent)
        return self.decoder_conv(features)


def corrupt(images: torch.Tensor, sigma: float, generator=None):
    noise = torch.randn(
        images.shape, dtype=images.dtype, device=images.device, generator=generator
    ) * sigma
    return (images + noise).clamp(0.0, 1.0)


def per_image_metrics(prediction: torch.Tensor, target: torch.Tensor):
    error = (prediction.clamp(0, 1) - target).flatten(1)
    mse = error.square().mean(1)
    mae = error.abs().mean(1)
    psnr = torch.where(
        mse > 0,
        10 * torch.log10(1.0 / mse),
        torch.full_like(mse, float("inf")),
    )
    return mse, mae, psnr


def train_baseline(model, loader, optimizer, device, sigma):
    model.train()
    total = 0.0
    for clean, _ in loader:
        clean = clean.to(device)
        noisy = corrupt(clean, sigma)
        prediction = model(noisy)
        loss = F.mse_loss(prediction, clean)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total += loss.item() * clean.size(0)
    return total / len(loader.dataset)


def train_variational(model, loader, optimizer, device, sigma, beta):
    model.train()
    total = 0.0
    for clean, _ in loader:
        clean = clean.to(device)
        noisy = corrupt(clean, sigma)
        prediction, mu, logvar = model(noisy)
        reconstruction = F.binary_cross_entropy(prediction, clean, reduction="sum")
        kl = -0.5 * torch.sum(1 + logvar - mu.square() - logvar.exp())
        loss = reconstruction + beta * kl
        optimizer.zero_grad(set_to_none=True)
        (loss / clean.size(0)).backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader.dataset)


@torch.inference_mode()
def predict_deterministic(model, noisy, batch_size):
    model.eval()
    return torch.cat([model(batch) for batch in noisy.split(batch_size)])


@torch.inference_mode()
def predict_variational(model, noisy, batch_size):
    model.eval()
    outputs = []
    for batch in noisy.split(batch_size):
        reconstruction, _, _ = model(batch, sample=False)
        outputs.append(reconstruction)
    return torch.cat(outputs)


def evaluate_predictions(prediction, clean):
    mse, mae, psnr = per_image_metrics(prediction, clean)
    return {
        "mse": float(mse.mean()),
        "mae": float(mae.mean()),
        "psnr_db": float(psnr.mean()),
    }, mse


def main(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    transform = transforms.ToTensor()
    full_train = datasets.MNIST(
        args.data_dir, train=True, download=True, transform=transform
    )
    test_set = datasets.MNIST(
        args.data_dir, train=False, download=True, transform=transform
    )
    train_set, _ = random_split(
        full_train, [55000, 5000],
        generator=torch.Generator().manual_seed(args.split_seed),
    )
    loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)
    clean_test = torch.cat([images for images, _ in test_loader]).to(device)

    # Use one fixed corruption tensor for both models.
    noise_generator = torch.Generator(device=device).manual_seed(args.test_noise_seed)
    noisy_test = corrupt(clean_test, args.noise_sigma, generator=noise_generator)

    # Initialize with distinct deterministic seeds to make the experiment repeatable.
    torch.manual_seed(args.seed + 1)
    baseline = DeterministicDenoisingAutoencoder(args.baseline_latent_dim).to(device)
    baseline_optimizer = torch.optim.Adam(baseline.parameters(), lr=args.learning_rate)

    torch.manual_seed(args.seed + 2)
    variational = VariationalDenoisingAutoencoder(args.vae_latent_dim).to(device)
    variational_optimizer = torch.optim.Adam(
        variational.parameters(), lr=args.learning_rate
    )

    history = []
    for epoch in range(1, args.epochs + 1):
        baseline_loss = train_baseline(
            baseline, loader, baseline_optimizer, device, args.noise_sigma
        )
        vae_loss = train_variational(
            variational, loader, variational_optimizer, device,
            args.noise_sigma, args.beta,
        )
        history.append({
            "epoch": epoch,
            "deterministic_train_mse": baseline_loss,
            "variational_train_objective": vae_loss,
        })
        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"deterministic train MSE {baseline_loss:.6f} | "
            f"VAE train objective {vae_loss:.6f}"
        )

    baseline_prediction = predict_deterministic(
        baseline, noisy_test, args.batch_size
    )
    vae_prediction = predict_variational(
        variational, noisy_test, args.batch_size
    )
    noisy_metrics, noisy_mse = evaluate_predictions(noisy_test, clean_test)
    baseline_metrics, baseline_mse = evaluate_predictions(
        baseline_prediction, clean_test
    )
    vae_metrics, vae_mse = evaluate_predictions(vae_prediction, clean_test)

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    rows = [
        {"model": "noisy_input", **noisy_metrics},
        {"model": "deterministic_denoising_ae", **baseline_metrics},
        {"model": "unified_variational_denoising_ae", **vae_metrics},
    ]
    with (output / "model_comparison_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "mse", "mae", "psnr_db"])
        writer.writeheader()
        writer.writerows(rows)

    with (output / "training_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    count = min(args.preview_count, len(clean_test))
    save_image(
        torch.cat([
            clean_test[:count].cpu(),
            noisy_test[:count].cpu(),
            baseline_prediction[:count].cpu(),
            vae_prediction[:count].cpu(),
        ]),
        output / "model_comparison_preview.png",
        nrow=count,
    )
    torch.save(
        {
            "model_state_dict": baseline.state_dict(),
            "latent_dim": args.baseline_latent_dim,
            "dataset": "mnist",
        },
        output / "deterministic_baseline.pth",
    )
    torch.save(
        {
            "model_state_dict": variational.state_dict(),
            "latent_dim": args.vae_latent_dim,
            "dataset": "mnist",
        },
        output / "variational_model.pth",
    )

    print("\nHeld-out test metrics (same fixed noisy inputs):")
    for row in rows:
        print(
            f"{row['model']}: MSE={row['mse']:.6f}, "
            f"MAE={row['mae']:.6f}, PSNR={row['psnr_db']:.3f} dB"
        )
    print("\nParameter counts:")
    print("Deterministic:", sum(p.numel() for p in baseline.parameters()))
    print("Variational:", sum(p.numel() for p in variational.parameters()))
    print(f"Outputs saved to: {output.resolve()}")
    print(
        "\nNote: the training objectives differ (MSE vs BCE+KL). "
        "Compare held-out image metrics, not raw training objectives."
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output-dir", default="./comparison")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--noise-sigma", type=float, default=0.4)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--baseline-latent-dim", type=int, default=64)
    parser.add_argument("--vae-latent-dim", type=int, default=16)
    parser.add_argument("--preview-count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42,
                        help="Model initialization and training-shuffle seed.")
    parser.add_argument("--split-seed", type=int, default=42,
                        help="Fixed seed for the train/validation split.")
    parser.add_argument("--test-noise-seed", type=int, default=123)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
