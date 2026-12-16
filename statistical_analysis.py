"""Paired bootstrap uncertainty analysis for completed multi-seed comparisons.

Reads one model_comparison_metrics.csv per seed. Resamples seed-level paired
differences (not individual test images) and never invents missing results.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from pathlib import Path

METRICS = ("mse", "mae", "psnr_db")
BASELINE = "deterministic_denoising_ae"
VAE = "unified_variational_denoising_ae"


def percentile(values, probability):
    ordered = sorted(values)
    if not ordered:
        raise ValueError("Cannot calculate a percentile from no values")
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def bootstrap_mean_ci(differences, resamples=10000, confidence=0.95, seed=2026):
    """Percentile bootstrap CI over paired seed-level differences."""
    if len(differences) < 2:
        raise ValueError("At least two paired seeds are required")
    if resamples < 100:
        raise ValueError("Use at least 100 bootstrap resamples")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if not all(math.isfinite(value) for value in differences):
        raise ValueError("Differences must be finite")
    rng = random.Random(seed)
    n = len(differences)
    means = [
        statistics.mean(rng.choices(differences, k=n))
        for _ in range(resamples)
    ]
    tail = (1 - confidence) / 2
    return percentile(means, tail), percentile(means, 1 - tail)


def paired_effect_size(differences):
    """Paired Cohen's dz; undefined for zero between-seed SD."""
    if len(differences) < 2:
        return None
    spread = statistics.stdev(differences)
    if spread == 0:
        return None
    return statistics.mean(differences) / spread


def read_seed_metrics(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing per-seed metrics file: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    found = {}
    for row in rows:
        model = row.get("model")
        if model in (BASELINE, VAE):
            if model in found:
                raise ValueError(f"Duplicate {model} row in {path}")
            found[model] = {}
            for metric in METRICS:
                try:
                    value = float(row[metric])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid {metric} in {path}") from exc
                if not math.isfinite(value):
                    raise ValueError(f"Non-finite {metric} in {path}")
                found[model][metric] = value
    if set(found) != {BASELINE, VAE}:
        raise ValueError(f"{path} must contain exactly one row for each compared model")
    return found


def collect_paired_runs(root, seeds):
    runs = []
    for seed in seeds:
        path = root / f"seed_{seed}" / "model_comparison_metrics.csv"
        metrics = read_seed_metrics(path)
        runs.append({
            "seed": seed,
            "metrics": {
                metric: {
                    "baseline": metrics[BASELINE][metric],
                    "vae": metrics[VAE][metric],
                    "difference_vae_minus_baseline": (
                        metrics[VAE][metric] - metrics[BASELINE][metric]
                    ),
                }
                for metric in METRICS
            },
        })
    return runs


def analyze_runs(runs, resamples=10000, confidence=0.95, bootstrap_seed=2026):
    if len(runs) < 2:
        raise ValueError("At least two completed paired seed runs are required")
    results = {}
    for metric_index, metric in enumerate(METRICS):
        differences = [
            run["metrics"][metric]["difference_vae_minus_baseline"]
            for run in runs
        ]
        low, high = bootstrap_mean_ci(
            differences, resamples=resamples, confidence=confidence,
            seed=bootstrap_seed + metric_index,
        )
        mean = statistics.mean(differences)
        results[metric] = {
            "n_paired_seeds": len(differences),
            "baseline_mean": statistics.mean(
                run["metrics"][metric]["baseline"] for run in runs
            ),
            "vae_mean": statistics.mean(
                run["metrics"][metric]["vae"] for run in runs
            ),
            "mean_difference_vae_minus_baseline": mean,
            "median_difference_vae_minus_baseline": statistics.median(differences),
            "difference_sample_std": statistics.stdev(differences),
            "bootstrap_confidence": confidence,
            "bootstrap_ci_low": low,
            "bootstrap_ci_high": high,
            "paired_cohens_dz": paired_effect_size(differences),
            "vae_mean_direction_favorable": mean < 0 if metric in ("mse", "mae") else mean > 0,
            "seed_differences": differences,
        }
    return {
        "schema_version": 1,
        "method": "paired percentile bootstrap over seed-level VAE-minus-baseline differences",
        "bootstrap_resamples": resamples,
        "bootstrap_random_seed": bootstrap_seed,
        "n_paired_seeds": len(runs),
        "seeds": [run["seed"] for run in runs],
        "metrics": results,
        "limitations": [
            "Seed-level resampling preserves the within-seed pairing of the two models.",
            "The number of independent resampling units is the number of seeds, not the number of test images.",
            "With only a few seeds, bootstrap intervals are coarse and exploratory; more independent seeds are needed for stable uncertainty estimates.",
            "The interval is a percentile bootstrap interval, not a guarantee of statistical significance or practical importance.",
            "Paired Cohen's dz is descriptive and is undefined when the paired differences have zero sample standard deviation.",
            "MSE and MAE favor lower values; PSNR favors higher values.",
            "The deterministic model and VAE optimize different training objectives; only their common held-out image metrics are contrasted.",
        ],
    }


def render_markdown(report):
    lines = [
        "# Paired Statistical Analysis",
        "",
        f"- Paired seeds: {', '.join(map(str, report['seeds']))}",
        f"- Bootstrap resamples: {report['bootstrap_resamples']:,}",
        f"- Interval: {report['metrics']['mse']['bootstrap_confidence']:.0%} percentile CI",
        "- Difference convention: VAE minus deterministic baseline.",
        "",
        "| Metric | Baseline mean | VAE mean | Mean paired difference | Bootstrap CI | Paired Cohen's dz |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for metric in METRICS:
        item = report["metrics"][metric]
        effect = "unavailable" if item["paired_cohens_dz"] is None else f"{item['paired_cohens_dz']:.4g}"
        lines.append(
            f"| {metric} | {item['baseline_mean']:.7g} | {item['vae_mean']:.7g} | "
            f"{item['mean_difference_vae_minus_baseline']:+.7g} | "
            f"[{item['bootstrap_ci_low']:+.7g}, {item['bootstrap_ci_high']:+.7g}] | {effect} |"
        )
    lines += ["", "## Interpretation", ""]
    for metric in METRICS:
        item = report["metrics"][metric]
        if item["bootstrap_ci_low"] <= 0 <= item["bootstrap_ci_high"]:
            interpretation = "The interval includes zero; direction remains uncertain."
        elif item["vae_mean_direction_favorable"]:
            interpretation = "The interval excludes zero in the favorable direction for the VAE."
        else:
            interpretation = "The interval excludes zero in the unfavorable direction for the VAE."
        lines.append(f"- **{metric}:** {interpretation}")
    lines += ["", "## Limitations", ""]
    lines += [f"- {note}" for note in report["limitations"]]
    return "\n".join(lines) + "\n"


def write_outputs(report, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "paired_statistical_analysis.json"
    md_path = output_dir / "paired_statistical_analysis.md"
    csv_path = output_dir / "paired_statistical_analysis.csv"
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    fields = [
        "metric", "n_paired_seeds", "baseline_mean", "vae_mean",
        "mean_difference_vae_minus_baseline", "median_difference_vae_minus_baseline",
        "difference_sample_std", "bootstrap_confidence", "bootstrap_ci_low",
        "bootstrap_ci_high", "paired_cohens_dz", "vae_mean_direction_favorable",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for metric in METRICS:
            item = report["metrics"][metric]
            writer.writerow({key: item[key] for key in fields if key != "metric"} | {"metric": metric})
    return json_path, md_path, csv_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-dir", default="comparison/multi_seed")
    parser.add_argument("--output-dir", default="comparison/statistical_analysis")
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="Seed IDs; when omitted, discover seed_<id> folders.")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--bootstrap-seed", type=int, default=2026)
    args = parser.parse_args()
    root = Path(args.root_dir)
    seeds = args.seeds
    if seeds is None:
        seeds = sorted(
            int(path.name[5:]) for path in root.glob("seed_*")
            if path.is_dir() and path.name[5:].isdigit()
        )
    if len(set(seeds)) != len(seeds):
        parser.error("Seed IDs must be unique")
    runs = collect_paired_runs(root, seeds)
    report = analyze_runs(runs, args.resamples, args.confidence, args.bootstrap_seed)
    for path in write_outputs(report, Path(args.output_dir)):
        print(path)


if __name__ == "__main__":
    main()
