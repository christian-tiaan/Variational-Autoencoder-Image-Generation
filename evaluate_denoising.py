"""Evaluate denoising quality of a trained unified VAE.

Reports noisy-input and denoised-output metrics against clean test images.
Metrics are computed on [0, 1] grayscale tensors and averaged per image.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image

from unified_autoencoder import VariationalDenoisingAutoencoder, add_gaussian_noise


def image_metrics(prediction: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    """Return per-image MSE, MAE, and PSNR averaged across a batch."""
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have identical shapes")
    prediction = prediction.clamp(0.0, 1.0)
    target = target.clamp(0.0, 1.0)
    flat_error = (prediction - target).flatten(start_dim=1)
    mse = flat_error.square().mean(dim=1)
    mae = flat_error.abs().mean(dim=1)
    # A perfect reconstruction has infinite PSNR; retain infinity in the CSV.
    psnr = torch.where(
        mse > 0,
        10.0 * torch.log10(1.0 / mse),
        torch.full_like(mse, float("inf")),
    )
    return {
        "mse": float(mse.mean().item()),
        "mae": float(mae.mean().item()),
        "psnr_db": float(psnr.mean().item()),
    }


@torch.inference_mode()
def evaluate(args) -> None:
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    dataset_name = args.dataset or checkpoint.get("dataset", "fashion")
    dataset_class = datasets.MNIST if dataset_name == "mnist" else datasets.FashionMNIST
    test_set = dataset_class(
        args.data_dir, train=False, download=True, transform=transforms.ToTensor()
    )
    loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    model = VariationalDenoisingAutoencoder(
        latent_dim=int(checkpoint.get("latent_dim", 16))
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "denoising_metrics.csv"
    sums = {
        "noisy_mse": 0.0, "noisy_mae": 0.0, "noisy_psnr_db": 0.0,
        "denoised_mse": 0.0, "denoised_mae": 0.0, "denoised_psnr_db": 0.0,
    }
    total = 0
    preview_parts = None

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "index", "label", "noisy_mse", "noisy_mae", "noisy_psnr_db",
            "denoised_mse", "denoised_mae", "denoised_psnr_db",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        offset = 0

        for clean, labels in loader:
            clean = clean.to(device)
            noisy = add_gaussian_noise(clean, args.noise_sigma)
            denoised = model.denoise(noisy)

            # Per-image metrics preserve the sample-level distribution in CSV.
            for i in range(clean.size(0)):
                noisy_metric = image_metrics(noisy[i:i + 1], clean[i:i + 1])
                denoised_metric = image_metrics(denoised[i:i + 1], clean[i:i + 1])
                row = {
                    "index": offset + i,
                    "label": int(labels[i]),
                    **{f"noisy_{k}": v for k, v in noisy_metric.items()},
                    **{f"denoised_{k}": v for k, v in denoised_metric.items()},
                }
                writer.writerow(row)
                for key, value in row.items():
                    if key in fields and key not in ("index", "label"):
                        sums[key] += float(value)
            if preview_parts is None:
                count = min(args.preview_count, clean.size(0))
                preview_parts = [
                    clean[:count].cpu(), noisy[:count].cpu(), denoised[:count].cpu()
                ]
            offset += clean.size(0)
            total += clean.size(0)

    averages = {key: value / total for key, value in sums.items()}
    summary_path = output_dir / "denoising_summary.txt"
    with summary_path.open("w", encoding="utf-8") as handle:
        handle.write(f"Dataset: {dataset_name}\n")
        handle.write(f"Test images: {total}\n")
        handle.write(f"Noise sigma: {args.noise_sigma}\n")
        handle.write(f"Checkpoint: {args.checkpoint}\n\n")
        for key, value in averages.items():
            handle.write(f"{key}: {value:.6f}\n")

    if preview_parts:
        save_image(
            torch.cat(preview_parts, dim=0),
            output_dir / "denoising_evaluation_preview.png",
            nrow=len(preview_parts[0]),
        )

    print(f"Dataset: {dataset_name} | images evaluated: {total}")
    print("Average metrics (higher PSNR, lower MSE/MAE are better):")
    for key, value in averages.items():
        print(f"  {key}: {value:.6f}")
    print(f"Per-image metrics: {csv_path}")
    print(f"Summary: {summary_path}")
    print(f"Preview: {output_dir / 'denoising_evaluation_preview.png'}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="outputs/variational_denoising_autoencoder.pth")
    parser.add_argument("--dataset", choices=["mnist", "fashion"], default=None,
                        help="Defaults to the dataset recorded in the checkpoint.")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output-dir", default="./evaluation")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--noise-sigma", type=float, default=0.4)
    parser.add_argument("--preview-count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="Force CPU evaluation.")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
