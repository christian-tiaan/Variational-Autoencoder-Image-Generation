"""Prepare a versioned, auditable release bundle from existing repository artifacts.

This utility never trains models or invents missing files. It writes a readiness
checklist and only creates a ZIP when all required release evidence is present.
"""
from __future__ import annotations
import argparse, hashlib, json, platform, sys, zipfile
from datetime import datetime, timezone
from pathlib import Path

REQUIRED = {
    "model_card/MODEL_CARD.md": "Reviewed model card",
    "comparison/final_candidate_evaluation/final_evaluation_report.json": "Final evaluation report",
    "comparison/final_candidate_evaluation/final_test_metrics_summary.csv": "Final held-out test metrics",
    "comparison/final_candidate_evaluation/statistical_analysis/paired_test_differences.json": "Paired uncertainty analysis",
}
CHECKPOINT_CANDIDATES = [
    "comparison/final_candidate_evaluation/seed_*/variational_model.pth",
]
METADATA_GLOB = "comparison/final_candidate_evaluation/**/experiment_metadata.json"

def sha256(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def prepare(root:Path, version:str, output:Path, allow_incomplete:bool=False):
    root=root.resolve(); output=output.resolve()
    if not version or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-_" for ch in version):
        raise ValueError("Version must contain only letters, numbers, dot, dash, or underscore")
    checks=[]
    for rel,label in REQUIRED.items():
        p=root/rel
        checks.append({"item":label,"path":rel,"status":"present" if p.is_file() else "missing"})
    checkpoints=sorted((root/"comparison"/"final_candidate_evaluation").glob("seed_*/variational_model.pth")) if (root/"comparison"/"final_candidate_evaluation").is_dir() else []
    checks.append({"item":"Final VAE checkpoint","path":str(checkpoints[0].relative_to(root)) if checkpoints else None,
                   "status":"present" if checkpoints else "missing"})
    metadata=sorted((root/"comparison"/"final_candidate_evaluation").glob("seed_*/experiment_metadata.json")) if (root/"comparison"/"final_candidate_evaluation").is_dir() else []
    checks.append({"item":"Final experiment provenance metadata","path":str(metadata[0].relative_to(root)) if metadata else None,
                   "status":"present" if metadata else "missing"})
    ready=all(c["status"]=="present" for c in checks)
    output.mkdir(parents=True,exist_ok=True)
    checklist={"schema_version":1,"release_version":version,"generated_at_utc":datetime.now(timezone.utc).isoformat(),
               "ready":ready,"checks":checks,
               "notes":["A present file is not proof that its contents are scientifically valid or reviewed.",
                        "Confirm dataset permissions, model-card review, source revision, checkpoint provenance, and license before publication.",
                        "No model training or evaluation is performed by this packaging utility."]}
    (output/"RELEASE_READINESS.json").write_text(json.dumps(checklist,indent=2)+"\n",encoding="utf-8")
    lines=[f"# Release readiness: {version}","",f"Status: {'READY (file checks only)' if ready else 'NOT READY'}","",
           "| Requirement | Status | Path |","|---|---|---|"]
    for c in checks: lines.append(f"| {c['item']} | {c['status']} | {c['path'] or '—'} |")
    lines += ["","## Manual review required","",
              "- Review model card claims, intended use, limitations, and measured results.",
              "- Verify checkpoint matches the final evaluation report and metadata hashes.",
              "- Confirm source revision and dependency versions.",
              "- Confirm dataset and artifact redistribution permissions and repository license.",
              "- Confirm no credentials, private data, or temporary files are included.",
              "- Review the release archive contents before publishing.",""]
    (output/"RELEASE_CHECKLIST.md").write_text("\n".join(lines),encoding="utf-8")
    if not ready:
        if allow_incomplete:
            return {"ready":False,"checklist":str(output/"RELEASE_CHECKLIST.md"),"archive":None}
        raise RuntimeError("Release bundle not created: required evidence is missing. See RELEASE_CHECKLIST.md")
    include=[root/p for p in REQUIRED if (root/p).is_file()]+checkpoints+metadata
    # Include model card HTML/status when available and the model-card generator.
    for rel in ("model_card/MODEL_CARD.html","model_card/model_card_status.json","generate_model_card.py"):
        if (root/rel).is_file(): include.append(root/rel)
    unique=sorted(set(include))
    manifest={"schema_version":1,"release_version":version,"created_at_utc":datetime.now(timezone.utc).isoformat(),
              "python_version":sys.version.split()[0],"platform":platform.platform(),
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
    try:
        result=prepare(Path(a.root_dir),a.version,Path(a.output_dir),a.allow_incomplete)
        print(json.dumps(result,indent=2))
    except (ValueError,RuntimeError) as exc:
        p.exit(1,f"{exc}\n")

if __name__=="__main__": main()
