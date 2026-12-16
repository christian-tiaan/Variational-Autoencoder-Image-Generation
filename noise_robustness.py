"""Evaluate a trained VAE across corruption strengths and dataset classes.

This is an inference-only robustness evaluation: it loads an existing checkpoint,
uses reproducible Gaussian corruption, and reports per-class and overall metrics.
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from evaluate_denoising import image_metrics
from unified_autoencoder import VariationalDenoisingAutoencoder


def aggregate_records(records):
    """Aggregate per-image metric rows by (noise_sigma, class_label)."""
    grouped = defaultdict(lambda: {"count": 0, "mse": 0.0, "mae": 0.0, "psnr_db": 0.0})
    for row in records:
        key = (float(row["noise_sigma"]), str(row["class_label"]))
        bucket = grouped[key]
        count = int(row["count"])
        if count < 1:
            raise ValueError("Each metric record must contain at least one image.")
        for metric in ("mse", "mae", "psnr_db"):
            value = float(row[metric])
            if not math.isfinite(value):
                raise ValueError(f"Non-finite {metric} value: {value}")
            bucket[metric] += value * count
        bucket["count"] += count

    result = []
    for (sigma, label), values in sorted(grouped.items()):
        count = values["count"]
        result.append({
            "noise_sigma": sigma,
            "class_label": label,
            "image_count": count,
            "mse": values["mse"] / count,
            "mae": values["mae"] / count,
            "psnr_db": values["psnr_db"] / count,
        })
    return result


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    dataset_name = args.dataset or checkpoint.get("dataset", "fashion")
    dataset_class = datasets.MNIST if dataset_name == "mnist" else datasets.FashionMNIST
    test_set = dataset_class(
        args.data_dir, train=False, download=True, transform=transforms.ToTensor()
    )
    loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)
    model = VariationalDenoisingAutoencoder(int(checkpoint["latent_dim"])).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    records = []
    with torch.inference_mode():
        for sigma in args.noise_levels:
            # Reset for each level so the same underlying random draw is scaled.
            generator = torch.Generator(device=device).manual_seed(args.noise_seed)
            sums = defaultdict(lambda: {"count": 0, "mse": 0.0, "mae": 0.0, "psnr_db": 0.0})
            for clean, labels in loader:
                clean = clean.to(device)
                noisy = (clean + torch.randn(
                    clean.shape, device=device, dtype=clean.dtype, generator=generator
                ) * sigma).clamp(0.0, 1.0)
                denoised = model.denoise(noisy)
                for class_id in torch.unique(labels).tolist():
                    mask_cpu = labels == class_id
                    mask = mask_cpu.to(device)
                    metrics = image_metrics(denoised[mask], clean[mask])
                    bucket = sums[str(int(class_id))]
                    count = int(mask_cpu.sum().item())
                    bucket["count"] += count
                    for metric in ("mse", "mae", "psnr_db"):
                        bucket[metric] += metrics[metric] * count
                noisy_metrics = image_metrics(noisy, clean)
                bucket = sums["noisy_input"]
                count = clean.size(0)
                bucket["count"] += count
                for metric in ("mse", "mae", "psnr_db"):
                    bucket[metric] += noisy_metrics[metric] * count

            for label, values in sums.items():
                count = values["count"]
                records.append({
                    "noise_sigma": sigma,
                    "class_label": label,
                    "count": count,
                    **{metric: values[metric] / count for metric in ("mse", "mae", "psnr_db")},
                })

    summary = aggregate_records(records)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "noise_robustness_metrics.csv"
    fields = ["noise_sigma", "class_label", "image_count", "mse", "mae", "psnr_db"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)

    labels = sorted({row["class_label"] for row in summary if row["class_label"] != "noisy_input"})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for axis, metric, title in zip(
        axes, ("mse", "mae", "psnr_db"), ("Mean squared error", "Mean absolute error", "PSNR (dB)")
    ):
        for label in labels:
            points = [row for row in summary if row["class_label"] == label]
            axis.plot([p["noise_sigma"] for p in points], [p[metric] for p in points],
                      marker="o", label=f"Class {label}")
        noisy = [row for row in summary if row["class_label"] == "noisy_input"]
        axis.plot([p["noise_sigma"] for p in noisy], [p[metric] for p in noisy],
                  linestyle="--", marker="x", color="black", label="Noisy input")
        axis.set_title(title)
        axis.set_xlabel("Gaussian noise σ")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Error")
    axes[2].set_ylabel("Decibels")
    axes[2].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    chart_path = output / "noise_robustness_curves.png"
    fig.savefig(chart_path, dpi=160)
    plt.close(fig)

    report = [
        f"Dataset: {dataset_name}",
        f"Checkpoint: {args.checkpoint}",
        f"Noise levels: {', '.join(str(x) for x in args.noise_levels)}",
        f"Test images: {len(test_set)}",
        f"Noise seed: {args.noise_seed}",
        "Metrics are averages of per-image MSE, MAE, and PSNR.",
        "The noisy-input reference is evaluated at each corruption level.",
        "This evaluation does not retrain the checkpoint.",
    ]
    (output / "noise_robustness_summary.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"Metrics: {csv_path}")
    print(f"Curves: {chart_path}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="outputs/variational_denoising_autoencoder.pth")
    parser.add_argument("--dataset", choices=["mnist", "fashion"])
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output-dir", default="./evaluation/noise_robustness")
    parser.add_argument("--noise-levels", nargs="+", type=float, default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    parser.add_argument("--noise-seed", type=int, default=123)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if not args.noise_levels or any(value < 0 for value in args.noise_levels):
        parser.error("Provide one or more non-negative noise levels.")
    if len(set(args.noise_levels)) != len(args.noise_levels):
        parser.error("Noise levels must be unique.")
    if args.batch_size < 1:
        parser.error("batch-size must be positive.")
    return args


if __name__ == "__main__":
    main(parse_args())
