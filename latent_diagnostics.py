"""Latent-space and reconstruction diagnostics for a trained unified VAE.

Loads a saved checkpoint and analyzes the held-out test set. It does not train
or modify the model. Outputs include latent statistics, PCA coordinates,
per-pixel reconstruction error, and visual diagnostic plots.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image

from unified_autoencoder import VariationalDenoisingAutoencoder


def latent_statistics(mu: np.ndarray, logvar: np.ndarray):
    """Return per-dimension posterior statistics and approximate KL contributions."""
    if mu.ndim != 2 or logvar.shape != mu.shape or mu.shape[0] < 2:
        raise ValueError("mu and logvar must be matching [samples, latent_dim] arrays with >=2 samples.")
    if not np.isfinite(mu).all() or not np.isfinite(logvar).all():
        raise ValueError("Latent arrays contain non-finite values.")
    variance = np.exp(np.clip(logvar, -60, 60))
    kl_per_sample_dim = 0.5 * (mu ** 2 + variance - 1.0 - logvar)
    return {
        "mean": mu.mean(axis=0),
        "std": mu.std(axis=0, ddof=1),
        "mean_posterior_variance": variance.mean(axis=0),
        "mean_kl": kl_per_sample_dim.mean(axis=0),
        "active_units": (mu.var(axis=0) > 1e-2),
    }


def pca_projection(values: np.ndarray, components: int = 2):
    """Project centered latent means using a small NumPy eigendecomposition."""
    if values.ndim != 2 or values.shape[0] < 2:
        raise ValueError("values must be a 2D array with at least two rows.")
    if components < 1 or components > 2:
        raise ValueError("components must be one or two.")
    if not np.isfinite(values).all():
        raise ValueError("values contain non-finite values.")
    centered = values - values.mean(axis=0, keepdims=True)
    covariance = np.atleast_2d(np.cov(centered, rowvar=False))
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1][:min(components, values.shape[1])]
    selected_values = np.maximum(eigenvalues[order], 0.0)
    selected_vectors = eigenvectors[:, order]
    projected = centered @ selected_vectors
    total = np.maximum(eigenvalues, 0.0).sum()
    selected_explained = (
        selected_values / total if total > 0 else np.zeros_like(selected_values)
    )
    # Pad a one-dimensional latent space to keep the exported PC1/PC2 schema stable.
    coordinates = np.zeros((values.shape[0], 2), dtype=projected.dtype)
    explained = np.zeros(2, dtype=selected_explained.dtype)
    coordinates[:, :projected.shape[1]] = projected
    explained[:len(selected_explained)] = selected_explained
    return coordinates, explained


def pixel_error_map(reconstruction: np.ndarray, target: np.ndarray):
    """Mean absolute and squared reconstruction error for every image pixel."""
    if reconstruction.shape != target.shape or reconstruction.ndim != 4:
        raise ValueError("reconstruction and target must have matching [N,C,H,W] shapes.")
    absolute = np.abs(reconstruction - target).mean(axis=(0, 1))
    squared = ((reconstruction - target) ** 2).mean(axis=(0, 1))
    return absolute, squared


def save_latent_csv(path: Path, stats):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "latent_dimension", "posterior_mean", "posterior_std",
            "mean_posterior_variance", "mean_kl_contribution", "active_unit",
        ])
        for index in range(len(stats["mean"])):
            writer.writerow([
                index, stats["mean"][index], stats["std"][index],
                stats["mean_posterior_variance"][index], stats["mean_kl"][index],
                bool(stats["active_units"][index]),
            ])


def main(args):
    torch.manual_seed(args.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    latent_dim = int(checkpoint["latent_dim"])
    dataset_name = args.dataset or checkpoint.get("dataset", "fashion")
    dataset_class = datasets.MNIST if dataset_name == "mnist" else datasets.FashionMNIST
    dataset = dataset_class(
        args.data_dir, train=False, download=True, transform=transforms.ToTensor()
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    model = VariationalDenoisingAutoencoder(latent_dim).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_mu, all_logvar, all_labels = [], [], []
    all_clean, all_recon = [], []
    absolute_error_sum = None
    squared_error_sum = None
    image_count = 0
    generator = torch.Generator(device=device).manual_seed(args.noise_seed)
    processed = 0
    with torch.inference_mode():
        for clean, labels in loader:
            clean = clean.to(device)
            noisy = clean + torch.randn(
                clean.shape, device=device, dtype=clean.dtype, generator=generator
            ) * args.noise_sigma
            noisy = noisy.clamp(0.0, 1.0)
            reconstruction, mu, logvar = model(noisy, sample=False)
            all_mu.append(mu.cpu().numpy())
            all_logvar.append(logvar.cpu().numpy())
            all_labels.append(labels.numpy())
            batch_absolute = (reconstruction - clean).abs().sum(dim=(0, 1)).cpu().numpy()
            batch_squared = (reconstruction - clean).square().sum(dim=(0, 1)).cpu().numpy()
            absolute_error_sum = batch_absolute if absolute_error_sum is None else absolute_error_sum + batch_absolute
            squared_error_sum = batch_squared if squared_error_sum is None else squared_error_sum + batch_squared
            image_count += clean.size(0)
            if processed < args.preview_count:
                remaining = args.preview_count - processed
                all_clean.append(clean[:remaining].cpu())
                all_recon.append(reconstruction[:remaining].cpu())
                processed += min(remaining, clean.size(0))

    mu = np.concatenate(all_mu)
    logvar = np.concatenate(all_logvar)
    labels = np.concatenate(all_labels)
    clean_preview = torch.cat(all_clean).numpy()
    recon_preview = torch.cat(all_recon).numpy()
    stats = latent_statistics(mu, logvar)
    coordinates, explained = pca_projection(mu)
    absolute_map = absolute_error_sum / image_count
    squared_map = squared_error_sum / image_count

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    save_latent_csv(output / "latent_dimension_statistics.csv", stats)

    np.savetxt(
        output / "latent_pca_coordinates.csv",
        np.column_stack([labels, coordinates]),
        delimiter=",",
        header="label,pc1,pc2",
        comments="",
    )
    np.savetxt(output / "mean_absolute_pixel_error.csv", absolute_map, delimiter=",")
    np.savetxt(output / "mean_squared_pixel_error.csv", squared_map, delimiter=",")

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(coordinates[:, 0], coordinates[:, 1], c=labels,
                         s=8, alpha=0.65, cmap="tab10")
    ax.set_title("VAE latent means: PCA projection")
    ax.set_xlabel(f"PC1 ({explained[0] * 100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({explained[1] * 100:.1f}% variance)")
    fig.colorbar(scatter, ax=ax, label="Class label")
    fig.tight_layout()
    fig.savefig(output / "latent_pca.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, matrix, title in [
        (axes[0], absolute_map, "Mean absolute pixel error"),
        (axes[1], squared_map, "Mean squared pixel error"),
    ]:
        image = axis.imshow(matrix, cmap="magma")
        axis.set_title(title)
        axis.set_axis_off()
        fig.colorbar(image, ax=axis, fraction=0.046)
    fig.tight_layout()
    fig.savefig(output / "reconstruction_error_maps.png", dpi=160)
    plt.close(fig)

    preview = np.concatenate([clean_preview, recon_preview], axis=0)
    save_image(torch.from_numpy(preview), output / "clean_vs_reconstruction.png",
               nrow=len(clean_preview))

    summary = [
        f"Dataset: {dataset_name}",
        f"Checkpoint: {checkpoint_path}",
        f"Test images analyzed: {len(mu)}",
        f"Latent dimensions: {latent_dim}",
        f"Active latent units (variance > 0.01): {int(stats['active_units'].sum())}",
        f"Mean KL contribution per image: {float(stats['mean_kl'].sum()):.6f}",
        f"PCA explained variance: {', '.join(f'{x:.4f}' for x in explained)}",
        f"Mean absolute reconstruction error per pixel: {float(absolute_map.mean()):.6f}",
        f"Mean squared reconstruction error per pixel: {float(squared_map.mean()):.6f}",
        "Note: PCA is a visualization of posterior means, not a generative quality score.",
        "Active-unit threshold is a diagnostic convention, not a universal criterion.",
    ]
    (output / "latent_diagnostics_summary.txt").write_text(
        "\n".join(summary) + "\n", encoding="utf-8"
    )
    print("\n".join(summary))
    print(f"Diagnostic files saved to: {output.resolve()}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", choices=["mnist", "fashion"])
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output-dir", default="./evaluation/latent_diagnostics")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--preview-count", type=int, default=16)
    parser.add_argument("--noise-sigma", type=float, default=0.4)
    parser.add_argument("--noise-seed", type=int, default=123)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.preview_count < 1 or args.noise_sigma < 0:
        parser.error("batch-size and preview-count must be positive; noise-sigma cannot be negative.")
    return args


if __name__ == "__main__":
    main(parse_args())
