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
from experiment_metadata import build_experiment_metadata, write_experiment_metadata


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
def validate_baseline(model, loader, device, sigma, seed):
    model.eval()
    total = 0.0
    generator = torch.Generator(device=device).manual_seed(seed)
    for clean, _ in loader:
        clean = clean.to(device)
        noisy = corrupt(clean, sigma, generator=generator)
        total += F.mse_loss(model(noisy), clean, reduction="sum").item()
    return total / len(loader.dataset)


@torch.inference_mode()
def validate_variational(model, loader, device, sigma, beta, seed):
    model.eval()
    total = 0.0
    generator = torch.Generator(device=device).manual_seed(seed)
    for clean, _ in loader:
        clean = clean.to(device)
        noisy = corrupt(clean, sigma, generator=generator)
        reconstruction, mu, logvar = model(noisy, sample=False)
        bce = F.binary_cross_entropy(reconstruction, clean, reduction="sum")
        kl = -0.5 * torch.sum(1 + logvar - mu.square() - logvar.exp())
        total += (bce + beta * kl).item()
    return total / len(loader.dataset)


def update_early_stopping(state, metric, min_delta):
    """Update a min-mode early-stopping state; return whether improvement occurred."""
    if metric < state["best_metric"] - min_delta:
        state["best_metric"] = metric
        state["best_epoch"] = state["epoch"]
        state["bad_epochs"] = 0
        return True
    state["bad_epochs"] += 1
    return False



@torch.inference_mode()
def evaluate_validation_checkpoint(model, loader, device, sigma, seed, variational, batch_size):
    """Evaluate restored weights on the validation split only."""
    model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    predictions, targets = [], []
    for clean, _ in loader:
        clean = clean.to(device)
        noisy = corrupt(clean, sigma, generator=generator)
        if variational:
            prediction = model(noisy, sample=False)[0]
        else:
            prediction = model(noisy)
        predictions.append(prediction)
        targets.append(clean)
    prediction = torch.cat(predictions)
    target = torch.cat(targets)
    metrics, _ = evaluate_predictions(prediction, target)
    return metrics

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
    test_set = None if args.skip_test_evaluation else datasets.MNIST(
        args.data_dir, train=False, download=True, transform=transform
    )
    train_set, val_set = random_split(
        full_train, [55000, 5000],
        generator=torch.Generator().manual_seed(args.split_seed),
    )
    # Independent but identically seeded loaders give both models the same
    # shuffled training-example order in every epoch.
    baseline_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    vae_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
    if not args.skip_test_evaluation:
        test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)
        clean_test = torch.cat([images for images, _ in test_loader]).to(device)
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

    baseline_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        baseline_optimizer, mode="min", factor=args.lr_factor,
        patience=args.scheduler_patience,
    )
    vae_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        variational_optimizer, mode="min", factor=args.lr_factor,
        patience=args.scheduler_patience,
    )
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    baseline_stop = {"best_metric": float("inf"), "best_epoch": 0,
                     "bad_epochs": 0, "epoch": 0}
    vae_stop = {"best_metric": float("inf"), "best_epoch": 0,
                "bad_epochs": 0, "epoch": 0}
    baseline_best_path = Path(args.output_dir) / "deterministic_baseline_best.pth"
    vae_best_path = Path(args.output_dir) / "variational_model_best.pth"
    history = []
    for epoch in range(1, args.epochs + 1):
        baseline_loss = train_baseline(
            baseline, baseline_loader, baseline_optimizer, device, args.noise_sigma
        )
        vae_loss = train_variational(
            variational, vae_loader, variational_optimizer, device,
            args.noise_sigma, args.beta,
        )
        baseline_val = validate_baseline(
            baseline, val_loader, device, args.noise_sigma, args.validation_noise_seed
        )
        vae_val = validate_variational(
            variational, val_loader, device, args.noise_sigma, args.beta,
            args.validation_noise_seed,
        )
        baseline_scheduler.step(baseline_val)
        vae_scheduler.step(vae_val)

        baseline_stop["epoch"] = epoch
        vae_stop["epoch"] = epoch
        if update_early_stopping(
            baseline_stop, baseline_val, args.min_delta
        ):
            torch.save({
                "model_state_dict": baseline.state_dict(),
                "latent_dim": args.baseline_latent_dim,
                "dataset": "mnist",
                "best_epoch": epoch,
                "best_validation_metric": baseline_val,
            }, baseline_best_path)
        if update_early_stopping(
            vae_stop, vae_val, args.min_delta
        ):
            torch.save({
                "model_state_dict": variational.state_dict(),
                "latent_dim": args.vae_latent_dim,
                "dataset": "mnist",
                "best_epoch": epoch,
                "best_validation_metric": vae_val,
                "beta": args.beta,
            }, vae_best_path)

        history.append({
            "epoch": epoch,
            "deterministic_train_mse": baseline_loss,
            "deterministic_validation_mse": baseline_val,
            "variational_train_objective": vae_loss,
            "variational_validation_objective": vae_val,
            "deterministic_learning_rate": baseline_optimizer.param_groups[0]["lr"],
            "variational_learning_rate": variational_optimizer.param_groups[0]["lr"],
        })
        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"baseline train/val {baseline_loss:.6f}/{baseline_val:.6f} | "
            f"VAE train/val {vae_loss:.6f}/{vae_val:.6f}"
        )
        baseline_done = baseline_stop["bad_epochs"] >= args.patience
        vae_done = vae_stop["bad_epochs"] >= args.patience
        if baseline_done and vae_done:
            print("Early stopping: both models reached their patience limit.")
            break

    # Restore each model's best validation checkpoint before test evaluation.
    baseline_checkpoint = torch.load(
        baseline_best_path, map_location=device, weights_only=True
    )
    vae_checkpoint = torch.load(
        vae_best_path, map_location=device, weights_only=True
    )
    baseline.load_state_dict(baseline_checkpoint["model_state_dict"])
    variational.load_state_dict(vae_checkpoint["model_state_dict"])

    # Validation metrics are the only scores used for hyperparameter selection.
    baseline_validation_metrics = evaluate_validation_checkpoint(
        baseline, val_loader, device, args.noise_sigma,
        args.validation_noise_seed, variational=False, batch_size=args.batch_size,
    )
    vae_validation_metrics = evaluate_validation_checkpoint(
        variational, val_loader, device, args.noise_sigma,
        args.validation_noise_seed, variational=True, batch_size=args.batch_size,
    )

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    if not args.skip_test_evaluation:
        baseline_prediction = predict_deterministic(baseline, noisy_test, args.batch_size)
        vae_prediction = predict_variational(variational, noisy_test, args.batch_size)
        noisy_metrics, _ = evaluate_predictions(noisy_test, clean_test)
        baseline_metrics, _ = evaluate_predictions(baseline_prediction, clean_test)
        vae_metrics, _ = evaluate_predictions(vae_prediction, clean_test)
        rows = [
            {"model": "noisy_input", **noisy_metrics},
            {"model": "deterministic_denoising_ae", **baseline_metrics},
            {"model": "unified_variational_denoising_ae", **vae_metrics},
        ]
        with (output / "model_comparison_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["model", "mse", "mae", "psnr_db"])
            writer.writeheader()
            writer.writerows(rows)

    validation_rows = [
        {"model": "deterministic_denoising_ae", **baseline_validation_metrics},
        {"model": "unified_variational_denoising_ae", **vae_validation_metrics},
    ]
    with (output / "validation_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "mse", "mae", "psnr_db"])
        writer.writeheader()
        writer.writerows(validation_rows)

    with (output / "training_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    if not args.skip_test_evaluation:
        count = min(args.preview_count, len(clean_test))
        save_image(
            torch.cat([clean_test[:count].cpu(), noisy_test[:count].cpu(),
                       baseline_prediction[:count].cpu(), vae_prediction[:count].cpu()]),
            output / "model_comparison_preview.png", nrow=count,
        )
    torch.save(
        {
            "model_state_dict": baseline.state_dict(),
            "latent_dim": args.baseline_latent_dim,
            "dataset": "mnist",
            "best_epoch": baseline_checkpoint["best_epoch"],
            "best_validation_metric": baseline_checkpoint["best_validation_metric"],
        },
        output / "deterministic_baseline.pth",
    )
    torch.save(
        {
            "model_state_dict": variational.state_dict(),
            "latent_dim": args.vae_latent_dim,
            "dataset": "mnist",
            "best_epoch": vae_checkpoint["best_epoch"],
            "best_validation_metric": vae_checkpoint["best_validation_metric"],
            "beta": args.beta,
        },
        output / "variational_model.pth",
    )

    metadata = build_experiment_metadata(
        args,
        device,
        {
            "deterministic": sum(p.numel() for p in baseline.parameters()),
            "variational": sum(p.numel() for p in variational.parameters()),
        },
        {
            "deterministic": baseline_checkpoint["best_epoch"],
            "variational": vae_checkpoint["best_epoch"],
        },
        rows,
    )
    metadata_path = write_experiment_metadata(output, metadata)

    if args.skip_test_evaluation:
        print("\\nTest-set access skipped by --skip-test-evaluation.")
    else:
        print("\\nHeld-out test metrics (same fixed noisy inputs):")
        for row in rows:
            print(f"{row['model']}: MSE={row['mse']:.6f}, MAE={row['mae']:.6f}, PSNR={row['psnr_db']:.3f} dB")
    print(f"Best epochs — deterministic: {baseline_checkpoint['best_epoch']}, variational: {vae_checkpoint['best_epoch']}")
    print("Parameter counts:", sum(p.numel() for p in baseline.parameters()), sum(p.numel() for p in variational.parameters()))
    print(f"Experiment metadata: {metadata_path}")
    print(f"Outputs saved to: {output.resolve()}")
    print("Training objectives differ (MSE vs BCE+KL); compare held-out image metrics, not raw training objectives.")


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
    parser.add_argument("--validation-noise-seed", type=int, default=321)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--scheduler-patience", type=int, default=1)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--skip-test-evaluation", action="store_true", help="Do not load or evaluate the held-out test split.")
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1 or args.scheduler_patience < 0:
        parser.error("epochs and patience must be positive; scheduler patience cannot be negative.")
    if args.min_delta < 0 or not 0 < args.lr_factor < 1:
        parser.error("min-delta must be non-negative and lr-factor must be between 0 and 1.")
    return args


if __name__ == "__main__":
    main(parse_args())
