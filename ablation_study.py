"""Factorial ablation study for latent dimension, noise level, and KL weight.

Each configuration is evaluated over multiple seeds using compare_autoencoders.py.
The script aggregates measured test MSE, MAE, and PSNR with mean and sample std.
No model is trained when this file is imported.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import math
import subprocess
import sys
from pathlib import Path
from statistics import mean, stdev

METRICS = ("mse", "mae", "psnr_db")
MODEL_NAMES = (
    "noisy_input",
    "deterministic_denoising_ae",
    "unified_variational_denoising_ae",
)


def read_metrics(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing experiment metrics file: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    values = {}
    for row in rows:
        model = row.get("model")
        if model in MODEL_NAMES:
            values[model] = {metric: float(row[metric]) for metric in METRICS}
    missing = set(MODEL_NAMES) - set(values)
    if missing:
        raise ValueError(f"{path} is missing model rows: {sorted(missing)}")
    for model_values in values.values():
        for metric, value in model_values.items():
            if not math.isfinite(value):
                raise ValueError(f"Non-finite {metric} value in {path}")
    return values


def aggregate_ablation(records):
    """Aggregate repeated rows keyed by (latent_dim, noise_sigma, beta, model)."""
    grouped = {}
    for record in records:
        key = (
            int(record["latent_dim"]),
            float(record["noise_sigma"]),
            float(record["beta"]),
            record["model"],
        )
        grouped.setdefault(key, {metric: [] for metric in METRICS})
        for metric in METRICS:
            value = float(record[metric])
            if not math.isfinite(value):
                raise ValueError(f"Non-finite metric in record: {record}")
            grouped[key][metric].append(value)

    summary = []
    for key, metric_values in sorted(grouped.items()):
        latent_dim, noise_sigma, beta, model = key
        row = {
            "latent_dim": latent_dim,
            "noise_sigma": noise_sigma,
            "beta": beta,
            "model": model,
            "run_count": len(metric_values["mse"]),
        }
        for metric, values in metric_values.items():
            row[f"{metric}_mean"] = mean(values)
            row[f"{metric}_std"] = stdev(values) if len(values) > 1 else 0.0
        summary.append(row)
    return summary


def write_outputs(summary, seeds, output_dir):
    csv_path = output_dir / "ablation_summary.csv"
    fields = [
        "latent_dim", "noise_sigma", "beta", "model", "run_count",
        "mse_mean", "mse_std", "mae_mean", "mae_std",
        "psnr_db_mean", "psnr_db_std",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)

    markdown = [
        "# Unified VAE Ablation Study", "",
        f"- Seeds: {', '.join(str(seed) for seed in seeds)}",
        "- Results are mean ± sample standard deviation across seeds.",
        "- Each configuration is compared with a deterministic baseline trained at the same noise level.",
        "",
        "| Latent dim | Noise σ | β | Model | MSE ↓ | MAE ↓ | PSNR dB ↑ | Runs |",
        "|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    labels = {
        "noisy_input": "Noisy input",
        "deterministic_denoising_ae": "Deterministic AE",
        "unified_variational_denoising_ae": "Unified VAE",
    }
    for row in summary:
        markdown.append(
            f"| {row['latent_dim']} | {row['noise_sigma']:.3f} | {row['beta']:.3f} | "
            f"{labels.get(row['model'], row['model'])} | "
            f"{row['mse_mean']:.6f} ± {row['mse_std']:.6f} | "
            f"{row['mae_mean']:.6f} ± {row['mae_std']:.6f} | "
            f"{row['psnr_db_mean']:.3f} ± {row['psnr_db_std']:.3f} | "
            f"{row['run_count']} |"
        )
    markdown += [
        "", "## Reading the results", "",
        "- Compare VAE rows while changing one factor and holding the other two fixed.",
        "- Compare the deterministic baseline at the same noise level; its latent dimension is controlled separately by the baseline setting.",
        "- Lower MSE and MAE are better; higher PSNR is better.",
        "- The deterministic model uses MSE training loss, while the VAE uses BCE plus beta-weighted KL. Compare held-out image metrics, not training objectives.",
        "- This is a factorial screening experiment. It does not establish statistical significance or guarantee a globally optimal configuration.",
        "- The fixed test-noise seed makes test inputs identical across configurations; repeat with additional test-noise seeds for robustness.",
        "",
    ]
    md_path = output_dir / "ablation_summary.md"
    md_path.write_text("\n".join(markdown), encoding="utf-8")
    return csv_path, md_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-dims", nargs="+", type=int, default=[8, 16])
    parser.add_argument("--noise-levels", nargs="+", type=float, default=[0.2, 0.4])
    parser.add_argument("--betas", nargs="+", type=float, default=[0.1, 1.0])
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--baseline-latent-dim", type=int, default=64)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--test-noise-seed", type=int, default=123)
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output-dir", default="./comparison/ablation")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide one or more unique seeds.")
    if any(value <= 0 for value in args.latent_dims):
        parser.error("Latent dimensions must be positive.")
    if any(value < 0 for value in args.noise_levels):
        parser.error("Noise levels cannot be negative.")
    if any(value < 0 for value in args.betas):
        parser.error("Beta values cannot be negative.")
    if args.epochs < 1:
        parser.error("Epochs must be at least one.")

    root = Path(__file__).resolve().parent
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []

    configurations = list(itertools.product(
        sorted(set(args.latent_dims)),
        sorted(set(args.noise_levels)),
        sorted(set(args.betas)),
    ))
    total = len(configurations) * len(args.seeds)
    completed = 0

    for latent_dim, noise_sigma, beta in configurations:
        for seed in args.seeds:
            completed += 1
            run_dir = output_dir / (
                f"latent_{latent_dim}_noise_{noise_sigma:g}_beta_{beta:g}_seed_{seed}"
            )
            command = [
                sys.executable, str(root / "compare_autoencoders.py"),
                "--seed", str(seed),
                "--split-seed", str(args.split_seed),
                "--test-noise-seed", str(args.test_noise_seed),
                "--epochs", str(args.epochs),
                "--batch-size", str(args.batch_size),
                "--learning-rate", str(args.learning_rate),
                "--noise-sigma", str(noise_sigma),
                "--beta", str(beta),
                "--vae-latent-dim", str(latent_dim),
                "--baseline-latent-dim", str(args.baseline_latent_dim),
                "--data-dir", str(Path(args.data_dir).resolve()),
                "--output-dir", str(run_dir),
            ]
            if args.cpu:
                command.append("--cpu")
            print(
                f"\n[{completed}/{total}] latent={latent_dim}, "
                f"noise={noise_sigma}, beta={beta}, seed={seed}"
            )
            subprocess.run(command, cwd=root, check=True)
            measured = read_metrics(run_dir / "model_comparison_metrics.csv")
            for model, metrics in measured.items():
                records.append({
                    "latent_dim": latent_dim,
                    "noise_sigma": noise_sigma,
                    "beta": beta,
                    "seed": seed,
                    "model": model,
                    **metrics,
                })

    summary = aggregate_ablation(records)
    csv_path, md_path = write_outputs(summary, args.seeds, output_dir)
    print("\nAblation study completed.")
    print(f"Configurations: {len(configurations)}")
    print(f"Runs: {total}")
    print(f"Summary CSV: {csv_path}")
    print(f"Summary Markdown: {md_path}")


if __name__ == "__main__":
    main()
