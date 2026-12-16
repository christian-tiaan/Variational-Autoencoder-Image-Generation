"""Analyze completed comparison and ablation outputs without training models.

Ranks measured configurations by held-out image metrics, reports trade-offs,
and explicitly avoids significance claims or conclusions from incomplete data.
Uses only the Python standard library.
"""
from __future__ import annotations
import argparse
import csv
import html
import json
import math
from pathlib import Path

METRICS = {
    "mse": ("lower", "MSE"),
    "mae": ("lower", "MAE"),
    "psnr_db": ("higher", "PSNR (dB)"),
}
VAE = "unified_variational_denoising_ae"
BASELINE = "deterministic_denoising_ae"


def read_rows(path: Path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def finite_number(value, field, path):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid numeric value for {field} in {path}: {value!r}")
    if not math.isfinite(number):
        raise ValueError(f"Non-finite value for {field} in {path}")
    return number


def analyze_multi_seed(rows):
    """Compare models using measured mean metrics; SD remains descriptive."""
    grouped = {}
    for row in rows:
        model, metric = row.get("model"), row.get("metric")
        if model not in (VAE, BASELINE) or metric not in METRICS:
            continue
        key = (model, metric)
        if key in grouped:
            raise ValueError(f"Duplicate multi-seed row for {model}/{metric}")
        grouped[key] = {
            "mean": finite_number(row.get("mean"), "mean", "multi_seed_summary.csv"),
            "std": finite_number(row.get("sample_std"), "sample_std", "multi_seed_summary.csv"),
            "run_count": int(row.get("run_count", 0)),
        }
    results = []
    for metric, (direction, label) in METRICS.items():
        left, right = grouped.get((VAE, metric)), grouped.get((BASELINE, metric))
        if not left or not right:
            continue
        complete = left["run_count"] >= 2 and right["run_count"] >= 2 and left["run_count"] == right["run_count"]
        delta = left["mean"] - right["mean"]
        vae_better = delta < 0 if direction == "lower" else delta > 0
        results.append({
            "metric": metric, "label": label, "direction": direction,
            "vae_mean": left["mean"], "vae_std": left["std"],
            "baseline_mean": right["mean"], "baseline_std": right["std"],
            "delta_vae_minus_baseline": delta,
            "lower_mean_is_better_for_vae": vae_better,
            "run_count": min(left["run_count"], right["run_count"]),
            "complete_multi_seed": complete,
        })
    return results


def analyze_ablation(rows):
    """Compare VAE and deterministic baseline within identical factor settings."""
    grouped = {}
    for row in rows:
        model = row.get("model")
        if model not in (VAE, BASELINE):
            continue
        key = (
            int(row["latent_dim"]), finite_number(row["noise_sigma"], "noise_sigma", "ablation_summary.csv"),
            finite_number(row["beta"], "beta", "ablation_summary.csv"),
        )
        if key not in grouped:
            grouped[key] = {}
        if model in grouped[key]:
            raise ValueError(f"Duplicate ablation row for configuration {key}/{model}")
        values = {}
        for metric in METRICS:
            values[metric] = {
                "mean": finite_number(row[f"{metric}_mean"], f"{metric}_mean", "ablation_summary.csv"),
                "std": finite_number(row[f"{metric}_std"], f"{metric}_std", "ablation_summary.csv"),
            }
        values["run_count"] = int(row.get("run_count", 0))
        grouped[key][model] = values

    comparisons = []
    for (latent, noise, beta), models in sorted(grouped.items()):
        if VAE not in models or BASELINE not in models:
            continue
        v, b = models[VAE], models[BASELINE]
        complete = v["run_count"] >= 2 and b["run_count"] >= 2 and v["run_count"] == b["run_count"]
        item = {
            "latent_dim": latent, "noise_sigma": noise, "beta": beta,
            "run_count": min(v["run_count"], b["run_count"]),
            "complete_multi_seed": complete, "metrics": {},
        }
        for metric, (direction, label) in METRICS.items():
            delta = v[metric]["mean"] - b[metric]["mean"]
            item["metrics"][metric] = {
                "vae_mean": v[metric]["mean"], "vae_std": v[metric]["std"],
                "baseline_mean": b[metric]["mean"], "baseline_std": b[metric]["std"],
                "delta_vae_minus_baseline": delta,
                "vae_better_mean": delta < 0 if direction == "lower" else delta > 0,
                "direction": direction, "label": label,
            }
        item["vae_metric_means"] = {metric: v[metric]["mean"] for metric in METRICS}
        comparisons.append(item)
    return comparisons


def pareto_front(configurations):
    """Return VAE configurations not dominated on MSE, MAE, and PSNR means."""
    front = []
    for candidate in configurations:
        values = candidate["vae_metric_means"]
        dominated = False
        for other in configurations:
            if other is candidate:
                continue
            scores = other["vae_metric_means"]
            no_worse = scores["mse"] <= values["mse"] and scores["mae"] <= values["mae"] and scores["psnr_db"] >= values["psnr_db"]
            strictly_better = scores["mse"] < values["mse"] or scores["mae"] < values["mae"] or scores["psnr_db"] > values["psnr_db"]
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            front.append(candidate)
    return front


def build_analysis(root: Path):
    multi_path = root / "comparison" / "multi_seed" / "multi_seed_summary.csv"
    ablation_path = root / "comparison" / "ablation" / "ablation_summary.csv"
    multi_rows, ablation_rows = read_rows(multi_path), read_rows(ablation_path)
    multi = analyze_multi_seed(multi_rows)
    ablation = analyze_ablation(ablation_rows)
    return {
        "schema_version": 1,
        "inputs": {
            "multi_seed_summary": str(multi_path),
            "ablation_summary": str(ablation_path),
        },
        "multi_seed_comparison": multi,
        "ablation_comparisons": ablation,
        "pareto_configurations": [
            {key: value for key, value in item.items() if key != "vae_metric_means"}
            for item in pareto_front([item for item in ablation if item["complete_multi_seed"]])
        ],
        "limitations": [
            "Mean and standard deviation are descriptive; this analysis is not a statistical significance test.",
            "Configurations are comparable only when dataset, split, test corruption protocol, and evaluation settings match.",
            "The deterministic and variational models use different training objectives (MSE versus BCE plus KL).",
            "A Pareto-front configuration is not a universal winner; it represents a trade-off across the listed metrics.",
            "Incomplete or missing inputs are reported as unavailable; no results are inferred.",
        ],
    }


def render_markdown(report):
    lines = ["# Automated Experiment Analysis", ""]
    multi = report["multi_seed_comparison"]
    lines += ["## Multi-seed model comparison", ""]
    if not multi:
        lines += ["No complete multi-seed comparison metrics are available.", ""]
    else:
        lines += ["| Metric | VAE mean ± SD | Deterministic mean ± SD | VAE − baseline | Runs | Mean direction |",
                  "|---|---:|---:|---:|---:|---|"]
        for row in multi:
            direction = "VAE lower" if row["lower_mean_is_better_for_vae"] else "VAE higher"
            lines.append(f"| {row['label']} | {row['vae_mean']:.6g} ± {row['vae_std']:.3g} | "
                         f"{row['baseline_mean']:.6g} ± {row['baseline_std']:.3g} | "
                         f"{row['delta_vae_minus_baseline']:+.6g} | {row['run_count']} | {direction} |")
        if any(not row["complete_multi_seed"] for row in multi):
            lines += ["", "Some metric rows have fewer than two matched runs; treat them as preliminary."]
        else:
            lines += ["", "All reported metric rows contain at least two matched runs; variability is descriptive only."]
    lines += ["", "## Ablation configuration comparisons", ""]
    if not report["ablation_comparisons"]:
        lines += ["No matched VAE/baseline ablation configurations are available.", ""]
    else:
        lines += ["| Latent | Noise σ | β | Runs | MSE VAE−baseline | MAE VAE−baseline | PSNR VAE−baseline |",
                  "|---:|---:|---:|---:|---:|---:|---:|"]
        for item in report["ablation_comparisons"]:
            m = item["metrics"]
            lines.append(f"| {item['latent_dim']} | {item['noise_sigma']:g} | {item['beta']:g} | "
                         f"{item['run_count']} | {m['mse']['delta_vae_minus_baseline']:+.6g} | "
                         f"{m['mae']['delta_vae_minus_baseline']:+.6g} | "
                         f"{m['psnr_db']['delta_vae_minus_baseline']:+.6g} |")
    lines += ["", "## VAE Pareto-front configurations", ""]
    if not report["pareto_configurations"]:
        lines.append("Unavailable until at least one matched ablation configuration is present.")
    else:
        for item in report["pareto_configurations"]:
            lines.append(f"- Latent={item['latent_dim']}, noise σ={item['noise_sigma']:g}, "
                         f"β={item['beta']:g}, runs={item['run_count']}.")
    lines += ["", "## Interpretation limits", ""]
    lines += [f"- {note}" for note in report["limitations"]]
    return "\n".join(lines) + "\n"


def write_outputs(report, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "experiment_analysis.json"
    md_path = output_dir / "experiment_analysis.md"
    html_path = output_dir / "experiment_analysis.html"
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    markdown = render_markdown(report)
    md_path.write_text(markdown, encoding="utf-8")
    html_body = "<h1>Automated Experiment Analysis</h1><pre>" + html.escape(markdown) + "</pre>"
    html_path.write_text("<!doctype html><html lang='en'><meta charset='utf-8'><title>Experiment Analysis</title><body>" + html_body + "</body></html>", encoding="utf-8")
    return json_path, md_path, html_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-dir", default=".")
    parser.add_argument("--output-dir", default="comparison/analysis")
    args = parser.parse_args()
    report = build_analysis(Path(args.root_dir).resolve())
    paths = write_outputs(report, Path(args.output_dir))
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
