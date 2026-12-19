"""Train a separate sharpness-aware Fashion-MNIST VAE experiment.

This is an experimental checkpoint, not a replacement for the deployed model.
It adds pixel L1 and image-gradient losses to the existing BCE + KL objective.
The model remains 28x28; this experiment targets crisper garment boundaries,
not higher-resolution image synthesis.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from unified_autoencoder import (
    VariationalDenoisingAutoencoder,
    add_gaussian_noise,
    build_datasets,
)


def gradient_map(images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return horizontal and vertical finite differences."""
    dx = images[..., :, 1:] - images[..., :, :-1]
    dy = images[..., 1:, :] - images[..., :-1, :]
    return dx, dy


def sharpness_aware_loss(
    reconstruction: torch.Tensor,
    targets: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float,
    edge_weight: float,
    l1_weight: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """BCE + pixel L1 + edge consistency + KL regularization."""
    bce = F.binary_cross_entropy(reconstruction, targets, reduction="mean")
    l1 = F.l1_loss(reconstruction, targets)
    pred_dx, pred_dy = gradient_map(reconstruction)
    target_dx, target_dy = gradient_map(targets)
    edge = F.l1_loss(pred_dx, target_dx) + F.l1_loss(pred_dy, target_dy)
    kl = -0.5 * torch.mean(
        torch.sum(1 + logvar - mu.square() - logvar.exp(), dim=1)
    )
    total = bce + l1_weight * l1 + edge_weight * edge + beta * kl
    return total, {"bce": bce, "l1": l1, "edge": edge, "kl": kl}


def evaluate(model, loader, device, args):
    model.eval()
    totals = {"objective": 0.0, "bce": 0.0, "l1": 0.0, "edge": 0.0, "kl": 0.0}
    noise_rng = torch.Generator(device=device).manual_seed(args.validation_noise_seed)
    count = 0
    with torch.inference_mode():
        for clean, _ in loader:
            clean = clean.to(device)
            noise = torch.randn(
                clean.shape, generator=noise_rng, device=device, dtype=clean.dtype
            )
            noisy = (clean + noise * args.noise_sigma).clamp(0, 1)
            prediction, mu, logvar = model(noisy, sample=False)
            objective, parts = sharpness_aware_loss(
                prediction, clean, mu, logvar, args.beta,
                args.edge_weight, args.l1_weight,
            )
            batch = clean.size(0)
            totals["objective"] += objective.item() * batch
            for key, value in parts.items():
                totals[key] += value.item() * batch
            count += batch
    return {key: value / max(count, 1) for key, value in totals.items()}


def train(args):
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    train_set, val_set, _ = build_datasets("fashion", args.data_dir, args.seed)
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
    model = VariationalDenoisingAutoencoder(args.latent_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    best_path = output / "sharpness_aware_vae_best.pth"
    best = float("inf")
    stale = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for clean, _ in train_loader:
            clean = clean.to(device)
            noisy = add_gaussian_noise(clean, args.noise_sigma)
            reconstruction, mu, logvar = model(noisy)
            # KL warm-up gives the decoder time to learn useful image structure.
            beta = args.beta * min(1.0, epoch / max(args.kl_warmup_epochs, 1))
            loss, _ = sharpness_aware_loss(
                reconstruction, clean, mu, logvar, beta,
                args.edge_weight, args.l1_weight,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running += loss.item() * clean.size(0)

        metrics = evaluate(model, val_loader, device, args)
        scheduler.step(metrics["objective"])
        improved = metrics["objective"] < best - args.min_delta
        if improved:
            best = metrics["objective"]
            stale = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "latent_dim": args.latent_dim,
                "dataset": "fashion",
                "experiment": "sharpness-aware",
                "beta": args.beta,
                "edge_weight": args.edge_weight,
                "l1_weight": args.l1_weight,
                "noise_sigma": args.noise_sigma,
                "best_epoch": epoch,
                "best_validation_objective": best,
            }, best_path)
        else:
            stale += 1
        row = {
            "epoch": epoch,
            "train_objective": running / len(train_set),
            "learning_rate": optimizer.param_groups[0]["lr"],
            **{f"validation_{key}": value for key, value in metrics.items()},
        }
        history.append(row)
        print(
            f"epoch={epoch} train={row['train_objective']:.5f} "
            f"val={metrics['objective']:.5f} edge={metrics['edge']:.5f} "
            f"l1={metrics['l1']:.5f}"
        )
        if stale >= args.patience:
            break

    checkpoint = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with (output / "sharpness_aware_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    clean, _ = next(iter(val_loader))
    clean = clean[:16].to(device)
    rng = torch.Generator(device=device).manual_seed(args.validation_noise_seed)
    noisy = (clean + torch.randn(
        clean.shape, generator=rng, device=device, dtype=clean.dtype
    ) * args.noise_sigma).clamp(0, 1)
    with torch.inference_mode():
        reconstruction, _, _ = model(noisy, sample=False)
        generated = model.generate(64, device=device)
    save_image(torch.cat([clean, noisy, reconstruction]), output / "sharpness_validation_preview.png", nrow=16)
    save_image(generated, output / "sharpness_generated_samples.png", nrow=8)
    print(f"Best checkpoint: {best_path}; validation objective: {best:.6f}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output-dir", default="./experiments/sharpness_aware")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--noise-sigma", type=float, default=0.25)
    parser.add_argument("--beta", type=float, default=0.15)
    parser.add_argument("--edge-weight", type=float, default=0.25)
    parser.add_argument("--l1-weight", type=float, default=0.5)
    parser.add_argument("--kl-warmup-epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--min-delta", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-noise-seed", type=int, default=321)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.latent_dim < 1:
        parser.error("epochs, batch size, and latent dimension must be positive")
    if min(args.noise_sigma, args.beta, args.edge_weight, args.l1_weight, args.min_delta) < 0:
        parser.error("loss weights, noise sigma, and min-delta cannot be negative")
    if args.patience < 1 or args.kl_warmup_epochs < 1:
        parser.error("patience and KL warm-up epochs must be positive")
    return args


if __name__ == "__main__":
    train(parse_args())
