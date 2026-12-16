"""Generate Markdown and HTML reports from measured comparison CSV outputs."""
from __future__ import annotations
import argparse
import csv
import html
import math
from pathlib import Path

REQUIRED = {"model", "mse", "mae", "psnr_db"}
LABELS = {
    "noisy_input": "Noisy input (no model)",
    "deterministic_denoising_ae": "Deterministic denoising AE",
    "unified_variational_denoising_ae": "Unified variational denoising AE",
}

def read_metrics(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run compare_autoencoders.py before generating a report."
        )
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not REQUIRED.issubset(reader.fieldnames):
            raise ValueError(f"{path} must contain columns: {sorted(REQUIRED)}")
        rows = []
        for raw in reader:
            row = {
                "model": raw["model"],
                "mse": float(raw["mse"]),
                "mae": float(raw["mae"]),
                "psnr_db": float(raw["psnr_db"]),
            }
            if not math.isfinite(row["mse"]) or not math.isfinite(row["mae"]):
                raise ValueError(f"Non-finite MSE/MAE value: {raw}")
            rows.append(row)
    if not rows:
        raise ValueError(f"No result rows in {path}")
    return rows

def read_history(path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        result = []
        for raw in reader:
            try:
                result.append({
                    "epoch": int(raw["epoch"]),
                    "deterministic_train_mse": float(raw["deterministic_train_mse"]),
                    "variational_train_objective": float(raw["variational_train_objective"]),
                })
            except (KeyError, TypeError, ValueError):
                return []
    return result

def make_charts(rows, history, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [LABELS.get(row["model"], row["model"]) for row in rows]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for axis, metric, title in zip(
        axes,
        ("mse", "mae", "psnr_db"),
        ("Test MSE (lower is better)", "Test MAE (lower is better)",
         "Test PSNR dB (higher is better)"),
    ):
        axis.bar(range(len(rows)), [row[metric] for row in rows])
        axis.set_title(title)
        axis.set_xticks(range(len(rows)))
        axis.set_xticklabels(labels, rotation=25, ha="right")
        axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    metric_chart = output_dir / "model_comparison_metrics.png"
    fig.savefig(metric_chart, dpi=160, bbox_inches="tight")
    plt.close(fig)

    history_chart = None
    if history:
        fig, axis = plt.subplots(figsize=(7, 4))
        axis.plot([r["epoch"] for r in history],
                  [r["deterministic_train_mse"] for r in history],
                  marker="o", label="Deterministic train MSE")
        axis.set_xlabel("Epoch")
        axis.set_ylabel("MSE")
        axis.set_title("Deterministic model training history")
        axis.grid(alpha=0.25)
        axis.legend()
        fig.tight_layout()
        history_chart = output_dir / "training_history.png"
        fig.savefig(history_chart, dpi=160, bbox_inches="tight")
        plt.close(fig)
    return metric_chart, history_chart

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="comparison")
    parser.add_argument("--output-dir", default="comparison/report")
    args = parser.parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_metrics(input_dir / "model_comparison_metrics.csv")
    history = read_history(input_dir / "training_history.csv")
    metric_chart, history_chart = make_charts(rows, history, output_dir)
    by_model = {row["model"]: row for row in rows}

    lines = [
        "# Autoencoder Model Comparison Report", "",
        "## Measured test metrics", "",
        "| Model | MSE ↓ | MAE ↓ | PSNR (dB) ↑ |",
        "|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {LABELS.get(row['model'], row['model'])} | "
            f"{row['mse']:.6f} | {row['mae']:.6f} | {row['psnr_db']:.3f} |"
        )
    lines += ["", "## Interpretation", ""]
    baseline = by_model.get("deterministic_denoising_ae")
    variational = by_model.get("unified_variational_denoising_ae")
    if baseline and variational:
        for metric, label in (("mse", "MSE"), ("mae", "MAE")):
            reference = baseline[metric]
            candidate = variational[metric]
            if reference == 0:
                lines.append(f"- {label} percentage change is undefined because baseline is zero.")
            else:
                reduction = (reference - candidate) / reference * 100
                direction = "lower" if reduction >= 0 else "higher"
                lines.append(
                    f"- Unified VAE has {abs(reduction):.2f}% {direction} {label} than baseline."
                )
        lines.append(
            f"- PSNR difference (unified minus baseline): "
            f"{variational['psnr_db'] - baseline['psnr_db']:.3f} dB."
        )
    else:
        lines.append("- Both model result rows are required for a direct comparison.")

    lines += [
        "", "## Charts", "",
        f"![Test metric comparison]({metric_chart.name})",
    ]
    if history_chart:
        lines += ["", f"![Training history]({history_chart.name})"]
    lines += [
        "", "## Method and limitations", "",
        "- Values are read from the experiment CSV; no results are simulated.",
        "- The comparison uses a shared MNIST split and fixed seeded test corruption.",
        "- The deterministic model optimizes MSE; the variational model optimizes BCE plus KL. "
        "Their training objectives are not directly comparable.",
        "- Conclusions apply only to this run, dataset, noise level, and configuration.",
        "- One run does not establish statistical significance across random seeds.",
        "", "## Reproducibility", "",
        "Record the command-line arguments used for compare_autoencoders.py. "
        "Repeat with multiple seeds before drawing strong conclusions.", "",
    ]
    markdown_path = output_dir / "model_comparison_report.md"
    markdown_path.write_text("\n".join(lines), encoding="utf-8")

    table = "".join(
        "<tr><td>" + html.escape(LABELS.get(r["model"], r["model"])) +
        f"</td><td>{r['mse']:.6f}</td><td>{r['mae']:.6f}</td>"
        f"<td>{r['psnr_db']:.3f}</td></tr>"
        for r in rows
    )
    history_html = (
        f'<h2>Training history</h2><img src="{history_chart.name}" alt="Training history">'
        if history_chart else ""
    )
    html_doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Autoencoder Comparison Report</title>
<style>
body{{font-family:Arial,sans-serif;max-width:1050px;margin:40px auto;padding:0 20px;line-height:1.55;color:#20242b}}
table{{border-collapse:collapse;width:100%;margin:20px 0}}th,td{{border:1px solid #d8dde5;padding:10px;text-align:left}}
th{{background:#f2f4f7}}img{{max-width:100%;height:auto}}.note{{background:#f5f6f8;padding:14px;border-radius:8px}}
</style></head><body>
<h1>Autoencoder Model Comparison Report</h1><h2>Measured test metrics</h2>
<table><thead><tr><th>Model</th><th>MSE ↓</th><th>MAE ↓</th><th>PSNR dB ↑</th></tr></thead>
<tbody>{table}</tbody></table><h2>Metric comparison</h2>
<img src="{metric_chart.name}" alt="Test metric comparison">{history_html}
<p class="note">Metrics are measured from the supplied CSV. Training objectives differ; compare held-out image metrics. A single run does not establish statistical significance.</p>
<p><a href="model_comparison_report.md">Markdown report</a></p></body></html>"""
    html_path = output_dir / "model_comparison_report.html"
    html_path.write_text(html_doc, encoding="utf-8")
    print(f"Markdown report: {markdown_path}")
    print(f"HTML report: {html_path}")
    print(f"Metric chart: {metric_chart}")
    if history_chart:
        print(f"Training chart: {history_chart}")

if __name__ == "__main__":
    main()
