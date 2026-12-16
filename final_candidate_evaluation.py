"""Confirm a validation-selected configuration on the held-out test split.

Run only after hyperparameter_search.py has completed. This script reads the
selected configuration, retrains it with fresh seeds, and evaluates each final
checkpoint on the test split. It does not change the selected hyperparameters.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import mean, stdev

MODELS=("noisy_input","deterministic_denoising_ae","unified_variational_denoising_ae")
METRICS=("mse","mae","psnr_db")


def read_test_metrics(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing final held-out test metrics: {path}")
    with path.open(newline="",encoding="utf-8-sig") as handle:
        rows=list(csv.DictReader(handle))
    indexed={row.get("model"):row for row in rows}
    result=[]
    for model in MODELS:
        if model not in indexed:
            raise ValueError(f"{path} is missing model row {model}")
        item={"model":model}
        for metric in METRICS:
            value=float(indexed[model][metric])
            if not math.isfinite(value):
                raise ValueError(f"Non-finite test {metric} for {model} in {path}")
            item[metric]=value
        result.append(item)
    return result


def aggregate_test_runs(records):
    grouped={}
    for row in records:
        grouped.setdefault(row["model"],{metric:[] for metric in METRICS})
        for metric in METRICS:
            value=float(row[metric])
            if not math.isfinite(value):
                raise ValueError("Test metrics must be finite")
            grouped[row["model"]][metric].append(value)
    output=[]
    for model,values in sorted(grouped.items()):
        row={"model":model,"seed_count":len(values["mse"])}
        for metric,items in values.items():
            row[f"{metric}_mean"]=mean(items)
            row[f"{metric}_std"]=stdev(items) if len(items)>1 else 0.0
        output.append(row)
    return output


def run_final_evaluation(args):
    root=Path(__file__).resolve().parent
    search_root=Path(args.search_dir).resolve()
    report_path=search_root/"validation_search_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"Run hyperparameter_search.py first; missing {report_path}")
    report=json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("selection_split")!="validation":
        raise ValueError("Search report does not declare validation-only selection")
    best=report.get("best_validation_configuration")
    if not isinstance(best,dict):
        raise ValueError("Search report has no selected validation configuration")
    for key in ("vae_latent_dim","noise_sigma","beta"):
        if key not in best:
            raise ValueError(f"Selected configuration is missing {key}")
    output=Path(args.output_dir).resolve()
    output.mkdir(parents=True,exist_ok=True)
    all_rows=[]
    for index,seed in enumerate(args.seeds,1):
        run_dir=output/f"seed_{seed}"
        command=[
            sys.executable,str(root/"compare_autoencoders.py"),
            "--seed",str(seed),"--split-seed",str(args.split_seed),
            "--validation-noise-seed",str(args.validation_noise_seed),
            "--test-noise-seed",str(args.test_noise_seed),
            "--epochs",str(args.epochs),"--batch-size",str(args.batch_size),
            "--learning-rate",str(args.learning_rate),
            "--noise-sigma",str(best["noise_sigma"]),
            "--beta",str(best["beta"]),
            "--vae-latent-dim",str(best["vae_latent_dim"]),
            "--baseline-latent-dim",str(args.baseline_latent_dim),
            "--data-dir",str(Path(args.data_dir).resolve()),
            "--output-dir",str(run_dir),
        ]
        if args.cpu: command.append("--cpu")
        print(f"[{index}/{len(args.seeds)}] final held-out evaluation, seed={seed}, config={best}")
        subprocess.run(command,cwd=root,check=True)
        for row in read_test_metrics(run_dir/"model_comparison_metrics.csv"):
            all_rows.append({"seed":seed,**row})
    with (output/"final_test_metrics_by_seed.csv").open("w",newline="",encoding="utf-8") as handle:
        fields=["seed","model",*METRICS]
        writer=csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)
    summary=aggregate_test_runs(all_rows)
    with (output/"final_test_metrics_summary.csv").open("w",newline="",encoding="utf-8") as handle:
        fields=["model","seed_count",*[f"{m}_{s}" for m in METRICS for s in ("mean","std")]]
        writer=csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)
    result={
        "schema_version":1,
        "selection_source":str(report_path),
        "selection_split":"validation",
        "selected_configuration":best,
        "final_test_seeds":args.seeds,
        "split_seed":args.split_seed,
        "test_noise_seed":args.test_noise_seed,
        "test_metrics_summary":summary,
        "interpretation":"These are final held-out test estimates for the configuration selected on validation data. Variation is across independent training seeds; the same test set and corruption seed are used for each run.",
    }
    (output/"final_evaluation_report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    lines=["# Final Candidate Evaluation","","Configuration selected using validation data:",
           f"- VAE latent dimension: {best['vae_latent_dim']}",
           f"- Noise sigma: {best['noise_sigma']}",f"- Beta: {best['beta']}","",
           "## Held-out test metrics (mean ± sample SD across final training seeds)","",
           "| Model | MSE ↓ | MAE ↓ | PSNR dB ↑ | Seeds |","|---|---:|---:|---:|---:|"]
    for row in summary:
        lines.append(f"| {row['model']} | {row['mse_mean']:.7g} ± {row['mse_std']:.3g} | {row['mae_mean']:.7g} ± {row['mae_std']:.3g} | {row['psnr_db_mean']:.7g} ± {row['psnr_db_std']:.3g} | {row['seed_count']} |")
    lines += ["","The test set was not used to select the configuration. It is evaluated only in this post-selection stage. Seed-level variation does not capture every source of uncertainty; interpret results within the stated dataset, corruption protocol, and model setup."]
    (output/"final_evaluation_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(f"Final evaluation outputs: {output}")


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--search-dir",default="./comparison/hyperparameter_search")
    p.add_argument("--output-dir",default="./comparison/final_candidate_evaluation")
    p.add_argument("--seeds",nargs="+",type=int,default=[101,202,303])
    p.add_argument("--split-seed",type=int,default=42)
    p.add_argument("--validation-noise-seed",type=int,default=321)
    p.add_argument("--test-noise-seed",type=int,default=123)
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--learning-rate",type=float,default=1e-3)
    p.add_argument("--baseline-latent-dim",type=int,default=64)
    p.add_argument("--data-dir",default="./data")
    p.add_argument("--cpu",action="store_true")
    a=p.parse_args()
    if not a.seeds or len(set(a.seeds))!=len(a.seeds): p.error("Provide unique final evaluation seeds.")
    if a.epochs<1 or a.batch_size<1: p.error("Epochs and batch size must be positive.")
    return a


if __name__=="__main__":run_final_evaluation(parse_args())
