"""Prepare a versioned release only after provenance and checkpoint audits pass."""
from __future__ import annotations
import argparse, csv, hashlib, json, platform, sys, zipfile
from datetime import datetime, timezone
from pathlib import Path

REQUIRED = {
    "model_card/MODEL_CARD.md": "Model card",
    "comparison/final_candidate_evaluation/final_evaluation_report.json": "Final evaluation report",
    "comparison/final_candidate_evaluation/final_test_metrics_by_seed.csv": "Per-seed held-out test metrics",
    "comparison/final_candidate_evaluation/final_test_metrics_summary.csv": "Held-out test summary",
    "comparison/final_candidate_evaluation/statistical_analysis/paired_test_differences.json": "Paired uncertainty analysis",
}

def sha256(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def _load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def audit_evidence(root: Path):
    """Cross-check final report, per-seed metadata, checkpoint hashes and model shapes."""
    base=root/"comparison"/"final_candidate_evaluation"
    errors=[]; records=[]
    report_path=base/"final_evaluation_report.json"
    if not report_path.is_file():
        return ["Final evaluation report is missing"], records
    try: report=_load_json(report_path)
    except (ValueError,OSError) as exc: return [f"Final evaluation report is invalid JSON: {exc}"], records
    if report.get("selection_split")!="validation":
        errors.append("Final report does not confirm validation-only configuration selection")
    config=report.get("selected_configuration")
    if not isinstance(config,dict):
        errors.append("Final report selected_configuration is missing or invalid"); config={}
    seeds=report.get("final_test_seeds")
    if not isinstance(seeds,list) or len(seeds)<2 or len(set(seeds))!=len(seeds):
        errors.append("Final report must list at least two unique final_test_seeds"); seeds=[]
    try:
        import torch
        from unified_autoencoder import VariationalDenoisingAutoencoder
    except Exception as exc:
        errors.append(f"Checkpoint architecture audit unavailable (PyTorch/model import failed): {exc}")
        return errors, records
    seen=set()
    for seed in seeds:
        folder=base/f"seed_{seed}"
        ckpt=folder/"variational_model.pth"
        meta_path=folder/"experiment_metadata.json"
        if not ckpt.is_file(): errors.append(f"Missing VAE checkpoint for seed {seed}"); continue
        if not meta_path.is_file(): errors.append(f"Missing experiment metadata for seed {seed}"); continue
        try:
            meta=_load_json(meta_path)
            parameters=meta.get("parameters",{})
            model_meta=meta.get("models",{}).get("unified_variational_denoising_ae",{})
            checkpoint_record=meta.get("artifacts",{}).get("checkpoints",{}).get("variational_model.pth")
            actual_hash=sha256(ckpt)
            if not isinstance(checkpoint_record,dict):
                errors.append(f"Seed {seed}: metadata has no variational_model.pth checksum")
            else:
                if checkpoint_record.get("sha256")!=actual_hash:
                    errors.append(f"Seed {seed}: checkpoint SHA-256 does not match experiment metadata")
                if checkpoint_record.get("size_bytes")!=ckpt.stat().st_size:
                    errors.append(f"Seed {seed}: checkpoint size does not match experiment metadata")
            expected={"seed":seed,"split_seed":report.get("split_seed"),
                      "test_noise_seed":report.get("test_noise_seed"),
                      "vae_latent_dim":config.get("vae_latent_dim"),
                      "noise_sigma":config.get("noise_sigma"),"beta":config.get("beta")}
            for key,value in expected.items():
                if value is not None and parameters.get(key)!=value:
                    errors.append(f"Seed {seed}: metadata parameter {key}={parameters.get(key)!r}, expected {value!r}")
            if model_meta.get("latent_dim")!=config.get("vae_latent_dim"):
                errors.append(f"Seed {seed}: metadata model latent dimension differs from selected configuration")
            if meta.get("dataset",{}).get("name")!="MNIST":
                errors.append(f"Seed {seed}: expected MNIST dataset provenance")
            payload=torch.load(ckpt,map_location="cpu",weights_only=True)
            if not isinstance(payload,dict) or not isinstance(payload.get("model_state_dict"),dict):
                errors.append(f"Seed {seed}: checkpoint does not contain model_state_dict"); continue
            latent=int(config["vae_latent_dim"])
            if payload.get("latent_dim")!=latent or payload.get("dataset")!="mnist":
                errors.append(f"Seed {seed}: checkpoint header is incompatible with selected model configuration")
            if payload.get("beta")!=config.get("beta") or payload.get("noise_sigma")!=config.get("noise_sigma"):
                errors.append(f"Seed {seed}: checkpoint training configuration differs from final report")
            model=VariationalDenoisingAutoencoder(latent)
            expected_state=model.state_dict(); actual_state=payload["model_state_dict"]
            if set(expected_state)!=set(actual_state):
                errors.append(f"Seed {seed}: checkpoint parameter names do not match current VAE architecture")
            else:
                mismatches=[k for k in expected_state if tuple(expected_state[k].shape)!=tuple(actual_state[k].shape)]
                if mismatches: errors.append(f"Seed {seed}: checkpoint tensor shapes incompatible: {mismatches[:5]}")
            records.append({"seed":seed,"checkpoint":str(ckpt.relative_to(root)),
                            "checkpoint_sha256":actual_hash,"checkpoint_size_bytes":ckpt.stat().st_size,
                            "metadata":str(meta_path.relative_to(root)),
                            "experiment_fingerprint":meta.get("experiment_fingerprint"),
                            "source_revision":meta.get("runtime",{}).get("source_revision"),
                            "deterministic_algorithms_requested":meta.get("runtime",{}).get("deterministic_algorithms_requested")})
            seen.add(seed)
        except Exception as exc:
            errors.append(f"Seed {seed}: checkpoint/provenance audit failed: {type(exc).__name__}: {exc}")
    try:
        with (base/"final_test_metrics_by_seed.csv").open(newline="",encoding="utf-8-sig") as handle:
            rows=list(csv.DictReader(handle))
        csv_seeds={int(row["seed"]) for row in rows}
        if set(seeds)!=csv_seeds: errors.append("Per-seed metrics CSV seed set does not match final evaluation report")
        for row in rows:
            for metric in ("mse","mae","psnr_db"):
                value=float(row[metric])
                if not (value==value and abs(value)!=float("inf")): errors.append(f"Non-finite {metric} in per-seed test metrics")
    except Exception as exc:
        errors.append(f"Per-seed test metrics audit failed: {exc}")
    if seen and len(seen)!=len(seeds): errors.append("Not all final seeds have auditable VAE checkpoints and metadata")
    return errors,records

def prepare(root:Path, version:str, output:Path, allow_incomplete:bool=False):
    root=root.resolve(); output=output.resolve()
    if not version or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-_" for ch in version):
        raise ValueError("Version must contain only letters, numbers, dot, dash, or underscore")
    checks=[]
    for rel,label in REQUIRED.items():
        p=root/rel
        checks.append({"item":label,"path":rel,"status":"present" if p.is_file() else "missing"})
    audit_errors, audited= audit_evidence(root)
    checks.append({"item":"Checkpoint, architecture and provenance audit",
                   "path":"comparison/final_candidate_evaluation/seed_*/",
                   "status":"passed" if not audit_errors else "failed"})
    ready=all(c["status"]=="present" or c["status"]=="passed" for c in checks)
    output.mkdir(parents=True,exist_ok=True)
    checklist={"schema_version":2,"release_version":version,"generated_at_utc":datetime.now(timezone.utc).isoformat(),
               "ready":ready,"checks":checks,"audit_errors":audit_errors,
               "audited_checkpoints":audited,
               "notes":["File presence and structural checks do not establish scientific validity.",
                        "Reproducibility is bounded by recorded seeds, software versions, hardware and nondeterministic kernels.",
                        "Review source revision, dataset provenance, licensing, model card and archive contents before publication.",
                        "No training or evaluation is performed by this packaging utility."]}
    (output/"RELEASE_READINESS.json").write_text(json.dumps(checklist,indent=2)+"\n",encoding="utf-8")
    lines=[f"# Release readiness: {version}","",f"Status: {'READY (automated checks only)' if ready else 'NOT READY'}","",
           "| Requirement | Status | Path |","|---|---|---|"]
    for c in checks: lines.append(f"| {c['item']} | {c['status']} | {c['path']} |")
    if audit_errors:
        lines += ["","## Audit findings",""]+[f"- {e}" for e in audit_errors]
    lines += ["","## Manual review required","",
              "- Review model card claims, intended use, limitations, and measured results.",
              "- Confirm dataset and artifact redistribution permissions and repository license.",
              "- Review dependency versions, source revision, and checkpoint-to-report correspondence.",
              "- Confirm no credentials, private data, or temporary files are included.",
              "- Inspect archive contents before publishing.",""]
    (output/"RELEASE_CHECKLIST.md").write_text("\n".join(lines),encoding="utf-8")
    if not ready:
        if allow_incomplete: return {"ready":False,"checklist":str(output/"RELEASE_CHECKLIST.md"),"archive":None}
        raise RuntimeError("Release audit failed; no ZIP created. Review RELEASE_CHECKLIST.md")
    base=root/"comparison"/"final_candidate_evaluation"
    include=[root/p for p in REQUIRED if (root/p).is_file()]
    include += sorted(base.glob("seed_*/variational_model.pth"))
    include += sorted(base.glob("seed_*/experiment_metadata.json"))
    for rel in ("model_card/MODEL_CARD.html","model_card/model_card_status.json","generate_model_card.py"):
        if (root/rel).is_file(): include.append(root/rel)
    unique=sorted(set(include))
    manifest={"schema_version":2,"release_version":version,"created_at_utc":datetime.now(timezone.utc).isoformat(),
              "python_version":sys.version.split()[0],"platform":platform.platform(),
              "checkpoint_audit":audited,
              "files":[{"path":str(p.relative_to(root)),"size_bytes":p.stat().st_size,"sha256":sha256(p)} for p in unique]}
    manifest_path=output/"RELEASE_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    archive=output/f"unified-autoencoder-{version}.zip"
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for p in unique: z.write(p,Path("unified-autoencoder")/p.relative_to(root))
        z.write(manifest_path,Path("unified-autoencoder")/"RELEASE_MANIFEST.json")
        z.write(output/"RELEASE_CHECKLIST.md",Path("unified-autoencoder")/"RELEASE_CHECKLIST.md")
    return {"ready":True,"archive":str(archive),"manifest":str(manifest_path),"checklist":str(output/"RELEASE_CHECKLIST.md")}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version",required=True,help="Release version, e.g. 0.1.0")
    p.add_argument("--root-dir",default=".")
    p.add_argument("--output-dir",default="release")
    p.add_argument("--allow-incomplete",action="store_true",help="Write checklist only; never create an incomplete ZIP")
    a=p.parse_args()
    try: print(json.dumps(prepare(Path(a.root_dir),a.version,Path(a.output_dir),a.allow_incomplete),indent=2))
    except (ValueError,RuntimeError) as exc: p.exit(1,f"{exc}\n")

if __name__=="__main__": main()
