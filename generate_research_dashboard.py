"""Build a unified, data-driven HTML/Markdown research dashboard."""
from __future__ import annotations
import argparse
import csv
import html
import os
from pathlib import Path

DATASETS = [
    ("Controlled model comparison", "comparison/model_comparison_metrics.csv", "Run compare_autoencoders.py"),
    ("Validation metrics", "comparison/validation_metrics.csv", "Run compare_autoencoders.py; validation-only scores"),
    ("Hyperparameter search summary", "comparison/hyperparameter_search/validation_search_summary.csv", "Run hyperparameter_search.py; ranking uses validation metrics only"),
    ("Final candidate test metrics", "comparison/final_candidate_evaluation/final_test_metrics_summary.csv", "Run final_candidate_evaluation.py after validation-based selection"),
    ("Final paired test uncertainty", "comparison/final_candidate_evaluation/statistical_analysis/paired_test_differences.csv", "Run final_candidate_statistics.py after final multi-seed evaluation"),
    ("Training history", "comparison/training_history.csv", "Run compare_autoencoders.py"),
    ("Multi-seed comparison", "comparison/multi_seed/multi_seed_summary.csv", "Run multi_seed_comparison.py"),
    ("Paired statistical analysis", "comparison/statistical_analysis/paired_statistical_analysis.csv", "Run statistical_analysis.py after completing multi-seed runs"),
    ("Ablation study", "comparison/ablation/ablation_summary.csv", "Run ablation_study.py"),
    ("Ablation paired statistics", "comparison/ablation/statistical_analysis/ablation_paired_comparisons.csv", "Run ablation_statistical_analysis.py after completing ablation runs"),
    ("Ablation factor contrasts", "comparison/ablation/statistical_analysis/ablation_factor_contrasts.csv", "Run ablation_statistical_analysis.py after completing ablation runs"),
    ("Denoising evaluation", "evaluation/denoising_metrics.csv", "Run evaluate_denoising.py with a trained checkpoint"),
    ("Noise robustness", "evaluation/noise_robustness/noise_robustness_metrics.csv", "Run noise_robustness.py with a trained checkpoint"),
    ("Image quality / SSIM", "evaluation/image_quality/ssim_by_class.csv", "Run image_quality_evaluation.py with a trained checkpoint"),
    ("Latent dimension diagnostics", "evaluation/latent_diagnostics/latent_dimension_statistics.csv", "Run latent_diagnostics.py with a trained checkpoint"),
]
GALLERIES = [
    ("Training previews", "outputs"),
    ("Controlled comparison", "comparison"),
    ("Noise robustness", "evaluation/noise_robustness"),
    ("Image quality and generation", "evaluation/image_quality"),
    ("Latent diagnostics", "evaluation/latent_diagnostics"),
]

def safe_repo_file(root: Path, relative: str) -> Path:
    candidate = (root / relative).resolve()
    base = root.resolve()
    if candidate != base and base not in candidate.parents:
        raise ValueError(f"Path escapes repository root: {relative}")
    return candidate

def read_csv(path: Path, limit: int = 200):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        headers = next(reader, [])
        if not headers:
            raise ValueError(f"CSV has no header: {path}")
        rows = []
        for row in reader:
            rows.append(row[:len(headers)] + [""] * max(0, len(headers) - len(row)))
            if len(rows) >= limit:
                break
    return headers, rows

def collect_sections(root: Path):
    sections = []
    for title, relative, instruction in DATASETS:
        path = safe_repo_file(root, relative)
        if not path.is_file():
            sections.append(dict(title=title, path=relative, available=False, instruction=instruction, headers=[], rows=[]))
            continue
        try:
            headers, rows = read_csv(path)
            sections.append(dict(title=title, path=relative, available=bool(rows), instruction=instruction,
                                 headers=headers, rows=rows,
                                 error=None if rows else "CSV exists but contains no data rows."))
        except (OSError, UnicodeError, csv.Error, ValueError) as exc:
            sections.append(dict(title=title, path=relative, available=False, instruction=instruction,
                                 headers=[], rows=[], error=str(exc)))
    return sections

def collect_images(root: Path):
    found = []
    suffixes = {".png", ".jpg", ".jpeg", ".webp"}
    for title, relative in GALLERIES:
        folder = safe_repo_file(root, relative)
        if folder.is_dir():
            for path in sorted(folder.iterdir()):
                if path.is_file() and path.suffix.lower() in suffixes:
                    found.append((title, path.relative_to(root).as_posix()))
    return found

def render_table(headers, rows):
    head = "".join(f"<th>{html.escape(str(value))}</th>" for value in headers)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in row) + "</tr>" for row in rows)
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'

def collect_metadata(root: Path, limit: int = 100):
    """Find per-run provenance JSON; skip malformed records."""
    import json
    folder = safe_repo_file(root, "comparison")
    records = []
    if not folder.is_dir():
        return records
    for path in sorted(folder.rglob("experiment_metadata.json"))[:limit]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            records.append((path.relative_to(root).as_posix(), data))
        except (OSError, UnicodeError, ValueError):
            continue
    return records


def build_dashboard(root: Path, output: Path):
    root, output = root.resolve(), output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sections, images = collect_sections(root), collect_images(root)
    metadata_records = collect_metadata(root)
    available = sum(item["available"] for item in sections)
    html_parts, md = [], [
        "# Unified Autoencoder Research Dashboard", "",
        f"Available result tables: {available} / {len(sections)}.", "",
        "This dashboard reads existing experiment artifacts only. It does not train models, recompute metrics, or create placeholder results.", "",
    ]
    for item in sections:
        title = html.escape(item["title"])
        if not item["available"]:
            reason = html.escape(item.get("error") or f"Not available — {item['instruction']}.")
            html_parts.append(f"<section><h2>{title}</h2><p class='missing'>{reason}</p><code>{html.escape(item['path'])}</code></section>")
            md += [f"## {item['title']}", "", f"Not available — {item.get('error') or item['instruction']}.", ""]
            continue
        html_parts.append(f"<section><h2>{title}</h2><p class='muted'><code>{html.escape(item['path'])}</code></p>{render_table(item['headers'], item['rows'])}</section>")
        md += [f"## {item['title']}", "", f"Source: `{item['path']}`", "",
               "| " + " | ".join(item["headers"]) + " |",
               "| " + " | ".join("---" for _ in item["headers"]) + " |"]
        md += ["| " + " | ".join(str(v).replace("|", "\\|") for v in row) + " |" for row in item["rows"]]
        md.append("")
    model_card_md = safe_repo_file(root, "model_card/MODEL_CARD.md")
    model_card_html = safe_repo_file(root, "model_card/MODEL_CARD.html")
    model_card_links = []
    if model_card_md.is_file():
        target = Path(os.path.relpath(model_card_md, output)).as_posix()
        model_card_links.append("<p><a href='" + html.escape(target, quote=True) + "'>Open model card (Markdown)</a></p>")
    if model_card_html.is_file():
        target = Path(os.path.relpath(model_card_html, output)).as_posix()
        model_card_links.append("<p><a href='" + html.escape(target, quote=True) + "'>Open model card (HTML)</a></p>")
    analysis_html = []
    statistical_md = safe_repo_file(root, "comparison/statistical_analysis/paired_statistical_analysis.md")
    final_stats_md = safe_repo_file(root, "comparison/final_candidate_evaluation/statistical_analysis/paired_test_differences.md")
    final_stats_json = safe_repo_file(root, "comparison/final_candidate_evaluation/statistical_analysis/paired_test_differences.json")
    if final_stats_md.is_file():
        target = Path(os.path.relpath(final_stats_md, output)).as_posix()
        analysis_html.append("<p><a href='" + html.escape(target, quote=True) + "'>Open final paired test analysis</a></p>")
    if final_stats_json.is_file():
        target = Path(os.path.relpath(final_stats_json, output)).as_posix()
        analysis_html.append("<p><a href='" + html.escape(target, quote=True) + "'>Open final paired test analysis JSON</a></p>")
    statistical_json = safe_repo_file(root, "comparison/statistical_analysis/paired_statistical_analysis.json")
    if statistical_md.is_file():
        target = Path(os.path.relpath(statistical_md, output)).as_posix()
        analysis_html.append("<p><a href='" + html.escape(target, quote=True) + "'>Open paired statistical analysis report</a></p>")
    if statistical_json.is_file():
        target = Path(os.path.relpath(statistical_json, output)).as_posix()
        analysis_html.append("<p><a href='" + html.escape(target, quote=True) + "'>Open paired statistical analysis JSON</a></p>")
    analysis_md = safe_repo_file(root, "comparison/analysis/experiment_analysis.md")
    analysis_page = safe_repo_file(root, "comparison/analysis/experiment_analysis.html")
    if analysis_page.is_file():
        target = Path(os.path.relpath(analysis_page, output)).as_posix()
        analysis_html.append("<p><a href='" + html.escape(target, quote=True) + "'>Open automated experiment analysis report</a></p>")
    if analysis_md.is_file():
        target = Path(os.path.relpath(analysis_md, output)).as_posix()
        analysis_html.append("<p><a href='" + html.escape(target, quote=True) + "'>Open Markdown analysis</a></p>")
    if not analysis_html:
        analysis_html.append("<p class='muted'>No automated analysis report yet. Run analyze_experiment_results.py after collecting results.</p>")
    metadata_html = []
    md += ["## Experiment provenance", ""]
    if not metadata_records:
        metadata_html.append("<p class='muted'>No experiment metadata found yet. Run a comparison to create provenance records.</p>")
        md.append("No experiment metadata found yet.")
    for relative, record in metadata_records:
        parameters = record.get("parameters", {})
        seed = parameters.get("seed", "unknown")
        noise = parameters.get("noise_sigma", "unknown")
        latent = parameters.get("vae_latent_dim", "unknown")
        beta = parameters.get("beta", "unknown")
        fingerprint = record.get("experiment_fingerprint", "unavailable")
        runtime = record.get("runtime", {})
        revision = runtime.get("source_revision") or "not recorded"
        dataset_hashes = record.get("dataset", {}).get("raw_file_hashes", [])
        metadata_html.append(
            "<article><h3>" + html.escape(relative) + "</h3><p>Seed: " +
            html.escape(str(seed)) + " · Noise σ: " + html.escape(str(noise)) +
            " · VAE latent dim: " + html.escape(str(latent)) + " · β: " +
            html.escape(str(beta)) + "</p><p>Fingerprint: <code>" +
            html.escape(str(fingerprint)[:16]) + "</code> · Revision: " +
            html.escape(str(revision)) + " · Dataset files hashed: " +
            html.escape(str(len(dataset_hashes))) + "</p></article>"
        )
        md.append(f"- `{relative}` — seed={seed}, noise_sigma={noise}, vae_latent_dim={latent}, beta={beta}, fingerprint={fingerprint}, source_revision={revision}, hashed_dataset_files={len(dataset_hashes)}")
    md += ["", "## Available image artifacts", ""]
    gallery = []
    for label, relative in images:
        target = Path(os.path.relpath(root / relative, output)).as_posix()
        safe_target = html.escape(target, quote=True)
        gallery.append(f'<figure><a href="{safe_target}"><img loading="lazy" src="{safe_target}" alt="{html.escape(Path(relative).name, quote=True)}"></a><figcaption>{html.escape(label)} · {html.escape(Path(relative).name)}</figcaption></figure>')
        md.append(f"- [{relative}]({target}) — {label}")
    if not images:
        gallery.append("<p class='muted'>No generated image artifacts found yet.</p>")
        md.append("No generated image artifacts found yet.")
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Unified Autoencoder Research Dashboard</title>
<style>
body{{font-family:system-ui,Arial,sans-serif;max-width:1200px;margin:32px auto;padding:0 20px;line-height:1.55;color:#20242b;background:#f7f8fa}}
header,section{{background:#fff;border:1px solid #e1e5eb;border-radius:12px;padding:20px;margin:18px 0}}
h1{{margin-top:0}}h2{{margin-top:0;font-size:1.2rem}}.muted{{color:#667085;font-size:.9rem}}
.missing{{padding:12px;background:#fff7e6;border-radius:8px;color:#754c00}}
.table-wrap{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:.9rem}}
th,td{{border:1px solid #e1e5eb;padding:8px;text-align:left;white-space:nowrap}}th{{background:#f2f4f7}}
.gallery{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:16px}}
figure{{margin:0;background:#fff;border:1px solid #e1e5eb;border-radius:10px;padding:10px}}
figure img{{width:100%;height:180px;object-fit:contain;background:#f2f4f7}}
figcaption{{font-size:.82rem;color:#475467;margin-top:8px;overflow-wrap:anywhere}}
</style></head><body>
<header><h1>Unified Autoencoder Research Dashboard</h1><p>{available} of {len(sections)} result tables currently available.</p>
<p class="muted">Only existing CSV outputs are displayed. Missing files are not replaced with fabricated values. Run the corresponding experiment after training to populate the dashboard.</p></header>
{''.join(html_parts)}
<section><h2>Automated experiment analysis</h2>{''.join(analysis_html)}{''.join(model_card_links)}</section>
<section><h2>Experiment provenance</h2>{''.join(metadata_html)}</section>
<section><h2>Available image artifacts</h2><div class="gallery">{''.join(gallery)}</div></section>
</body></html>"""
    html_path, md_path = output / "index.html", output / "research_dashboard.md"
    html_path.write_text(document, encoding="utf-8")
    md_path.write_text("\n".join(md).rstrip() + "\n", encoding="utf-8")
    return html_path, md_path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-dir", default=".")
    parser.add_argument("--output-dir", default="research_dashboard")
    args = parser.parse_args()
    html_path, md_path = build_dashboard(Path(args.root_dir), Path(args.output_dir))
    print(f"HTML dashboard: {html_path}")
    print(f"Markdown summary: {md_path}")

if __name__ == "__main__":
    main()
