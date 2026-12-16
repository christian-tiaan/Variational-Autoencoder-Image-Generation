"""Evidence-based model card generator; absent measurements remain unavailable."""
from __future__ import annotations
import argparse, csv, html, json
from pathlib import Path

DEFAULT_DATASET = {"name":"MNIST","description":"28x28 grayscale handwritten digit images.","split":"55,000 training / 5,000 validation / 10,000 test images under the controlled protocol."}

def read_json(path):
    try:
        value=json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value,dict) else None
    except (OSError,UnicodeError,ValueError): return None

def read_csv(path):
    try:
        with path.open(newline="",encoding="utf-8-sig") as f: return list(csv.DictReader(f))
    except (OSError,UnicodeError,csv.Error): return []

def fmt(value):
    if value is None or value=="": return "Not available"
    try:
        number=float(value)
        return f"{number:.6g}" if number==number and abs(number)!=float("inf") else "Invalid/non-finite"
    except (TypeError,ValueError): return str(value)

def build_model_card(root:Path, output_dir:Path):
    root=root.resolve(); output_dir=output_dir.resolve(); output_dir.mkdir(parents=True,exist_ok=True)
    metadata_paths=sorted((root/"comparison").rglob("experiment_metadata.json")) if (root/"comparison").is_dir() else []
    records=[]
    for path in metadata_paths[:100]:
        record=read_json(path)
        if record: records.append((path.relative_to(root).as_posix(),record))
    final_dir=root/"comparison"/"final_candidate_evaluation"
    final_report=read_json(final_dir/"final_evaluation_report.json")
    final_rows=read_csv(final_dir/"final_test_metrics_summary.csv")
    search=read_json(root/"comparison"/"hyperparameter_search"/"validation_search_report.json")
    selected=(final_report or {}).get("selected_configuration") or (search or {}).get("best_validation_configuration") or {}
    latest=records[-1][1] if records else {}
    dataset=latest.get("dataset") or DEFAULT_DATASET
    vae=(latest.get("models") or {}).get("unified_variational_denoising_ae",{})
    runtime=latest.get("runtime") or {}
    by_model={r.get("model"):r for r in final_rows}
    vae_metrics=by_model.get("unified_variational_denoising_ae")
    baseline=by_model.get("deterministic_denoising_ae")
    lines=[
      "# Model Card: Unified Variational Denoising Autoencoder","",
      "## Model details","",
      "- Model family: convolutional variational autoencoder adapted for image denoising and reconstruction.",
      "- Shared convolutional encoder/decoder with latent mean and log-variance heads.",
      "- Training uses stochastic latent sampling; denoising inference uses posterior-mean reconstruction.",
      "- Reference baseline: deterministic convolutional denoising autoencoder.",
      "- Core implementation: unified_autoencoder.py; controlled evaluation: compare_autoencoders.py.","",
      "## Intended use","",
      "Research and education on grayscale handwritten-digit denoising, reconstruction, latent representations, and exploratory prior sampling.","",
      "## Out-of-scope use","",
      "Not validated for medical, biometric, forensic, surveillance, safety-critical, or production image restoration. Reconstructed images must not be treated as authentic records or evidence.","",
      "## Training data","",
      f"- Dataset: {dataset.get('name','MNIST')}.",
      f"- Description: {dataset.get('description','28x28 grayscale handwritten digit images.')}.",
      f"- Split: {dataset.get('split','55,000 train / 5,000 validation / 10,000 test images.')}.",
      "- The controlled comparison uses MNIST. Other datasets require separate evaluation.","",
      "## Architecture and training","",
      f"- VAE latent dimension: {vae.get('latent_dim',selected.get('vae_latent_dim','Not recorded'))}.",
      f"- Objective: {vae.get('training_objective','BCE reconstruction plus beta-weighted KL divergence')}.",
      f"- Beta: {vae.get('beta',selected.get('beta','Not recorded'))}.",
      f"- Parameter count: {vae.get('parameter_count','Not recorded')}.",
      f"- Best validation epoch: {vae.get('best_validation_epoch','Not recorded')}.",
      "- The deterministic baseline uses MSE while the VAE uses BCE plus KL; raw training objectives are not directly comparable.","",
      "## Evaluation","",
      "Metrics are mean per-image MSE, MAE, and PSNR on clean test targets under the configured additive Gaussian-noise protocol. Final results are aggregated across training seeds.",""
    ]
    if final_report and vae_metrics:
        lines += ["Final held-out test results (post validation-based selection):",
          f"- Final seeds: {', '.join(map(str,final_report.get('final_test_seeds',[])))}.",
          f"- Selection split: {final_report.get('selection_split','Not recorded')}.",
          "| Model | MSE mean ± SD | MAE mean ± SD | PSNR mean ± SD |",
          "|---|---:|---:|---:|"]
        for name,row in (("Deterministic baseline",baseline),("Variational denoising AE",vae_metrics)):
            if row: lines.append(f"| {name} | {fmt(row.get('mse_mean'))} ± {fmt(row.get('mse_std'))} | {fmt(row.get('mae_mean'))} ± {fmt(row.get('mae_std'))} | {fmt(row.get('psnr_db_mean'))} ± {fmt(row.get('psnr_db_std'))} |")
    else:
        lines += ["Evaluation results unavailable.",
          "No final held-out test summary was found. No performance values are reported. Run the validation search and separate final-candidate evaluation before making quantitative claims."]
    lines += ["","## Limitations and risks","",
      "- Results are specific to MNIST and the configured Gaussian-noise corruption protocol.",
      "- The model is not label-conditioned; class-centroid interpolation is exploratory, not class-conditional generation.",
      "- Pixel metrics do not fully measure perceptual quality, semantic correctness, or generative distribution fidelity.",
      "- Small seed counts produce uncertain estimates; bootstrap intervals over seeds do not resample individual test images.",
      "- No real-world natural-image or other-domain denoising claims are supported by MNIST experiments.",
      "- Domain shift, non-Gaussian corruption, and downstream impact require separate evaluation.","",
      "## Ethical considerations","",
      "Use datasets only when permitted. Reconstructions may omit or alter details; preserve originals and disclose model processing when sharing outputs.","",
      "## Reproducibility and provenance","",
      f"- Experiment metadata records found: {len(records)}.",
      f"- Latest experiment fingerprint: {latest.get('experiment_fingerprint','Not available')}.",
      f"- Source revision: {runtime.get('source_revision') or 'Not recorded'}.",
      f"- Runtime device: {runtime.get('device') or 'Not recorded'}.",
      f"- Package versions: {json.dumps(runtime.get('package_versions') or {},sort_keys=True) if runtime else 'Not recorded'}.",
      "- Per-run experiment_metadata.json files contain settings, seeds, hashes, and checkpoint provenance.","",
      "## Model status","",
      "- Implementation and reporting tools are committed; this generator does not train models or run tests.",
      "- Missing results remain explicitly unavailable.","",
      "## Maintenance","",
      "Regenerate this card after final evaluation and review dataset details, intended use, limitations, and metrics before publication.",""]
    markdown="\n".join(lines)
    (output_dir/"MODEL_CARD.md").write_text(markdown,encoding="utf-8")
    page="<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Model Card</title><style>body{font:16px/1.6 system-ui,sans-serif;max-width:980px;margin:36px auto;padding:0 22px;color:#20242b}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f6f7f9;padding:24px;border-radius:12px}</style></head><body><pre>"+html.escape(markdown)+"</pre></body></html>"
    (output_dir/"MODEL_CARD.html").write_text(page,encoding="utf-8")
    status={"schema_version":1,"final_test_metrics_status":"available" if final_report and vae_metrics else "unavailable","experiment_metadata_records":len(records),"quantitative_results_included":bool(final_report and vae_metrics)}
    (output_dir/"model_card_status.json").write_text(json.dumps(status,indent=2)+"\n",encoding="utf-8")
    return output_dir/"MODEL_CARD.md",output_dir/"MODEL_CARD.html"

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--root-dir",default="."); p.add_argument("--output-dir",default="model_card")
    a=p.parse_args(); md,web=build_model_card(Path(a.root_dir),Path(a.output_dir)); print(f"Markdown: {md}"); print(f"HTML: {web}")

if __name__=="__main__": main()
