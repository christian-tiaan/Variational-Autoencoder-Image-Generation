"""Image-quality and latent interpolation evaluation for a trained unified VAE.

Inference only. Reports windowed SSIM for denoising, prior-sample diversity
statistics, and class-centroid latent interpolation previews.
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
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image

from unified_autoencoder import VariationalDenoisingAutoencoder


def windowed_ssim(prediction: torch.Tensor, target: torch.Tensor, window_size: int = 7):
    """Compute mean local SSIM for grayscale [N,1,H,W] images in [0,1]."""
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("prediction and target must have matching [N,C,H,W] shapes")
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer")
    x, y = prediction.clamp(0, 1), target.clamp(0, 1)
    padding = window_size // 2
    mu_x = F.avg_pool2d(x, window_size, stride=1, padding=padding, count_include_pad=False)
    mu_y = F.avg_pool2d(y, window_size, stride=1, padding=padding, count_include_pad=False)
    sigma_x = F.avg_pool2d(x * x, window_size, 1, padding, count_include_pad=False) - mu_x.square()
    sigma_y = F.avg_pool2d(y * y, window_size, 1, padding, count_include_pad=False) - mu_y.square()
    sigma_xy = F.avg_pool2d(x * y, window_size, 1, padding, count_include_pad=False) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2)
    return (numerator / denominator.clamp_min(1e-12)).flatten(1).mean(dim=1)


def interpolation_path(model, start, end, steps):
    if steps < 2:
        raise ValueError("steps must be at least two")
    weights = torch.linspace(0, 1, steps, device=start.device).unsqueeze(1)
    latents = start.unsqueeze(0) * (1 - weights) + end.unsqueeze(0) * weights
    return model.decode(latents)


def generation_statistics(samples: torch.Tensor):
    if samples.ndim != 4 or samples.shape[0] < 2:
        raise ValueError("samples must contain at least two [C,H,W] images")
    flat = samples.flatten(1)
    pairwise = torch.pdist(flat, p=2)
    return {
        "pixel_mean": float(samples.mean().item()),
        "pixel_std": float(samples.std(unbiased=False).item()),
        "mean_pairwise_l2": float(pairwise.mean().item()),
        "mean_per_pixel_variance": float(samples.var(dim=0, unbiased=False).mean().item()),
    }


@torch.inference_mode()
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    dataset_name = args.dataset or checkpoint.get("dataset", "fashion")
    dataset_class = datasets.MNIST if dataset_name == "mnist" else datasets.FashionMNIST
    test_set = dataset_class(args.data_dir, train=False, download=True,
                             transform=transforms.ToTensor())
    loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)
    model = VariationalDenoisingAutoencoder(int(checkpoint["latent_dim"])).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    class_scores = defaultdict(list)
    all_mu, all_labels = [], []
    preview_clean, preview_recon = [], []
    generator = torch.Generator(device=device).manual_seed(args.noise_seed)
    with torch.inference_mode():
        for clean, labels in loader:
            clean = clean.to(device)
            noise = torch.randn(clean.shape, device=device, dtype=clean.dtype,
                                generator=generator)
            noisy = (clean + args.noise_sigma * noise).clamp(0, 1)
            reconstruction, mu, _ = model(noisy, sample=False)
            scores = windowed_ssim(reconstruction, clean)
            for label in torch.unique(labels).tolist():
                mask = labels.to(device) == label
                class_scores[int(label)].extend(scores[mask].cpu().tolist())
            all_mu.append(mu)
            all_labels.append(labels.to(device))
            if sum(batch.shape[0] for batch in preview_clean) < args.preview_count:
                remaining = args.preview_count - sum(batch.shape[0] for batch in preview_clean)
                preview_clean.append(clean[:remaining].cpu())
                preview_recon.append(reconstruction[:remaining].cpu())

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, values in sorted(class_scores.items()):
        rows.append({"class_label": label, "image_count": len(values),
                     "mean_ssim": sum(values) / len(values),
                     "std_ssim": torch.tensor(values).std(unbiased=True).item() if len(values) > 1 else 0.0})
    csv_path = output / "ssim_by_class.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["class_label", "image_count", "mean_ssim", "std_ssim"])
        writer.writeheader()
        writer.writerows(rows)

    samples = model.generate(args.generated_count, device=device)
    stats = generation_statistics(samples)
    save_image(samples, output / "prior_generated_samples.png", nrow=args.grid_columns)

    means = torch.cat(all_mu, dim=0)
    labels = torch.cat(all_labels, dim=0)
    centroids = []
    for label in sorted(class_scores):
        centroids.append(means[labels == label].mean(dim=0))
    centroids = torch.stack(centroids)
    paths = []
    for index in range(len(centroids) - 1):
        paths.append(interpolation_path(model, centroids[index], centroids[index + 1],
                                        args.interpolation_steps))
    if paths:
        interpolation_images = torch.cat(paths, dim=0)
        save_image(interpolation_images, output / "class_centroid_interpolations.png",
                   nrow=args.interpolation_steps)

    clean_preview = torch.cat(preview_clean)
    recon_preview = torch.cat(preview_recon)
    save_image(torch.cat([clean_preview, recon_preview]),
               output / "clean_reconstruction_ssim_preview.png", nrow=len(clean_preview))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar([str(row["class_label"]) for row in rows],
           [row["mean_ssim"] for row in rows], yerr=[row["std_ssim"] for row in rows],
           capsize=3)
    ax.set_xlabel("Dataset class")
    ax.set_ylabel("Windowed SSIM")
    ax.set_title("Denoising structural similarity by class")
    ax.set_ylim(-1, 1)
    fig.tight_layout()
    fig.savefig(output / "ssim_by_class.png", dpi=160)
    plt.close(fig)

    summary = [
        f"Dataset: {dataset_name}",
        f"Checkpoint: {args.checkpoint}",
        f"Test images: {len(test_set)}",
        f"Noise sigma: {args.noise_sigma}",
        f"Mean SSIM: {sum(v for values in class_scores.values() for v in values) / len(test_set):.6f}",
        "SSIM uses local average-pooling windows; it is a complementary image-structure metric, not a generative distribution score.",
        "Prior sample diversity statistics are descriptive and do not establish perceptual quality or fidelity.",
        f"Generated samples: {args.generated_count}",
        *[f"{key}: {value:.6f}" for key, value in stats.items()],
        "Class-centroid interpolation decodes linear paths between mean posterior embeddings for each class.",
    ]
    (output / "image_quality_summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))
    print(f"Outputs: {output.resolve()}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="outputs/variational_denoising_autoencoder.pth")
    parser.add_argument("--dataset", choices=["mnist", "fashion"])
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output-dir", default="./evaluation/image_quality")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--noise-sigma", type=float, default=0.4)
    parser.add_argument("--noise-seed", type=int, default=123)
    parser.add_argument("--generated-count", type=int, default=64)
    parser.add_argument("--grid-columns", type=int, default=8)
    parser.add_argument("--interpolation-steps", type=int, default=10)
    parser.add_argument("--preview-count", type=int, default=16)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.noise_sigma < 0 or args.batch_size < 1 or args.generated_count < 2:
        parser.error("noise sigma must be non-negative; batch size positive; generated count at least two")
    if args.grid_columns < 1 or args.interpolation_steps < 2 or args.preview_count < 1:
        parser.error("grid columns and preview count must be positive; interpolation steps at least two")
    return args


if __name__ == "__main__":
    main(parse_args())
