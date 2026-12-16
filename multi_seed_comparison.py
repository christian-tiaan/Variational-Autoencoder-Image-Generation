"""Run repeated paired autoencoder comparisons and summarize mean/std metrics.

Each seed trains both architectures with the same fixed data split and test
corruption. Model initialization and training shuffle vary by seed. The script
calls compare_autoencoders.py as a child process and aggregates measured CSVs.
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
import subprocess
import sys
from pathlib import Path

METRICS = ("mse", "mae", "psnr_db")
MODELS = (
    "noisy_input",
    "deterministic_denoising_ae",
    "unified_variational_denoising_ae",
)


def read_run(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing run metrics: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    result = {}
    for row in rows:
        model = row.get("model")
        if model in MODELS:
            result[model] = {metric: float(row[metric]) for metric in METRICS}
    missing = set(MODELS) - set(result)
    if missing:
        raise ValueError(f"{path} is missing model rows: {sorted(missing)}")
    return result


def summarize(values):
    if not values:
        raise ValueError("Cannot summarize an empty metric list")
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def aggregate_runs(run_results):
    """Return mean and sample standard deviation for each model/metric."""
    summary = {}
    for model in MODELS:
        summary[model] = {}
        for metric in METRICS:
            values = [run[model][metric] for run in run_results]
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Non-finite {metric} values for {model}")
            mean, std = summarize(values)
            summary[model][metric] = {"mean": mean, "std": std}
    return summary


def write_summary(summary, seeds, output_dir):
    csv_path = output_dir / "multi_seed_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fields = ["model", "metric", "mean", "sample_std", "run_count"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for model in MODELS:
            for metric in METRICS:
                stats = summary[model][metric]
                writer.writerow({
                    "model": model,
                    "metric": metric,
                    "mean": f"{stats['mean']:.10f}",
                    "sample_std": f"{stats['std']:.10f}",
                    "run_count": len(seeds),
                })

    md_path = output_dir / "multi_seed_summary.md"
    lines = [
        "# Multi-seed Autoencoder Comparison",
        "",
        f"- Seeds: {', '.join(str(seed) for seed in seeds)}",
        f"- Completed runs: {len(seeds)}",
        "- Values are mean ± sample standard deviation across runs.",
        "",
        "| Model | MSE ↓ | MAE ↓ | PSNR (dB) ↑ |",
        "|---|---:|---:|---:|",
    ]
    labels = {
        "noisy_input": "Noisy input",
        "deterministic_denoising_ae": "Deterministic denoising AE",
        "unified_variational_denoising_ae": "Unified variational denoising AE",
    }
    for model in MODELS:
        cells = []
        for metric in METRICS:
            stats = summary[model][metric]
            digits = 3 if metric == "psnr_db" else 6
            cells.append(
                f"{stats['mean']:.{digits}f} ± {stats['std']:.{digits}f}"
            )
        lines.append(f"| {labels[model]} | " + " | ".join(cells) + " |")

    baseline = summary["deterministic_denoising_ae"]
    variational = summary["unified_variational_denoising_ae"]
    lines += ["", "## Mean difference: unified minus deterministic", ""]
    for metric in METRICS:
        delta = variational[metric]["mean"] - baseline[metric]["mean"]
        lines.append(f"- {metric}: {delta:+.6f}")
    lines += [
        "",
        "## Interpretation cautions",
        "",
        "- Both models in each run share the same training split and fixed test corruption.",
        "- Model initialization and training data order vary across seeds.",
        "- The test corruption seed is fixed so run-to-run variation primarily reflects training randomness.",
        "- The deterministic model uses MSE training loss; the variational model uses BCE plus KL. "
        "Compare held-out image metrics, not training objectives.",
        "- Mean and standard deviation across seeds are descriptive; they are not a formal significance test.",
        "- Results depend on the chosen seeds, hyperparameters, dataset, and noise level.",
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return csv_path, md_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--noise-sigma", type=float, default=0.4)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output-dir", default="./comparison/multi_seed")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    if len(args.seeds) < 2:
        parser.error("Provide at least two seeds for a multi-seed experiment.")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique.")

    root = Path(__file__).resolve().parent
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    all_results = []

    for seed in args.seeds:
        run_dir = output_dir / f"seed_{seed}"
        command = [
            sys.executable, str(root / "compare_autoencoders.py"),
            "--seed", str(seed),
            "--split-seed", str(args.split_seed),
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--noise-sigma", str(args.noise_sigma),
            "--beta", str(args.beta),
            "--data-dir", str(Path(args.data_dir).resolve()),
            "--output-dir", str(run_dir),
        ]
        if args.cpu:
            command.append("--cpu")
        print(f"\n=== Starting paired comparison for seed {seed} ===")
        subprocess.run(command, cwd=root, check=True)
        metrics_path = run_dir / "model_comparison_metrics.csv"
        all_results.append(read_run(metrics_path))

    summary = aggregate_runs(all_results)
    csv_path, md_path = write_summary(summary, args.seeds, output_dir)
    print("\nMulti-seed experiment completed.")
    print(f"Summary CSV: {csv_path}")
    print(f"Summary Markdown: {md_path}")


if __name__ == "__main__":
    main()
