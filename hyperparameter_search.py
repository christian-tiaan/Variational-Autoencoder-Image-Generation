"""Deterministic random hyperparameter search using validation metrics only.

Each candidate is trained through compare_autoencoders.py. Test-set metrics are
never read for ranking. Search results are exploratory; rerun finalists with
more seeds before choosing a final model.
"""
from __future__ import annotations
import argparse
import csv
import itertools
import json
import math
import random
import subprocess
import sys
from pathlib import Path
from statistics import mean, stdev

VAE="unified_variational_denoising_ae"
METRICS=("mse","mae","psnr_db")


def sample_configurations(latent_dims, noise_levels, betas, trials, seed):
    grid=list(itertools.product(sorted(set(latent_dims)),
                                sorted(set(noise_levels)),
                                sorted(set(betas))))
    if not grid:
        raise ValueError("The candidate grid must not be empty")
    if trials < 1 or trials > len(grid):
        raise ValueError(f"trials must be between 1 and {len(grid)} unique configurations")
    rng=random.Random(seed)
    chosen=rng.sample(grid,trials)
    return [{"vae_latent_dim":int(a),"noise_sigma":float(b),"beta":float(c)}
            for a,b,c in chosen]


def read_validation_metrics(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing validation-only metrics: {path}")
    with path.open(newline="",encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    matches=[row for row in rows if row.get("model")==VAE]
    if len(matches)!=1:
        raise ValueError(f"{path} must contain exactly one VAE validation row")
    result={}
    for metric in METRICS:
        try: value=float(matches[0][metric])
        except (KeyError,TypeError,ValueError) as exc:
            raise ValueError(f"Invalid validation {metric} in {path}") from exc
        if not math.isfinite(value): raise ValueError(f"Non-finite validation {metric} in {path}")
        result[metric]=value
    return result


def summarize_trials(records):
    grouped={}
    for row in records:
        key=(row["trial"],row["vae_latent_dim"],row["noise_sigma"],row["beta"])
        grouped.setdefault(key,{metric:[] for metric in METRICS})
        for metric in METRICS:
            value=float(row[metric])
            if not math.isfinite(value): raise ValueError("All trial metrics must be finite")
            grouped[key][metric].append(value)
    summary=[]
    for (trial,latent,noise,beta),values in grouped.items():
        row={"trial":trial,"vae_latent_dim":latent,"noise_sigma":noise,"beta":beta,
             "seed_count":len(values["mse"])}
        for metric,items in values.items():
            row[f"validation_{metric}_mean"]=mean(items)
            row[f"validation_{metric}_std"]=stdev(items) if len(items)>1 else 0.0
        summary.append(row)
    return sorted(summary,key=lambda r:(r["validation_mse_mean"],
                                        r["validation_mae_mean"],
                                        -r["validation_psnr_db_mean"]))


def run_search(args):
    root=Path(__file__).resolve().parent
    output=Path(args.output_dir).resolve()
    output.mkdir(parents=True,exist_ok=True)
    configs=sample_configurations(args.latent_dims,args.noise_levels,args.betas,
                                  args.trials,args.search_seed)
    raw=[]
    total=len(configs)*len(args.seeds)
    completed=0
    for trial,config in enumerate(configs,1):
        for seed in args.seeds:
            completed+=1
            run_dir=output/f"trial_{trial:03d}"/f"seed_{seed}"
            command=[
                sys.executable,str(root/"compare_autoencoders.py"),
                "--seed",str(seed),"--split-seed",str(args.split_seed),
                "--test-noise-seed",str(args.test_noise_seed),
                "--validation-noise-seed",str(args.validation_noise_seed),
                "--epochs",str(args.epochs),"--batch-size",str(args.batch_size),
                "--learning-rate",str(args.learning_rate),
                "--noise-sigma",str(config["noise_sigma"]),
                "--beta",str(config["beta"]),
                "--vae-latent-dim",str(config["vae_latent_dim"]),
                "--baseline-latent-dim",str(args.baseline_latent_dim),
                "--data-dir",str(Path(args.data_dir).resolve()),
                "--output-dir",str(run_dir),"--skip-test-evaluation",
            ]
            if args.cpu: command.append("--cpu")
            print(f"[{completed}/{total}] trial={trial} seed={seed} config={config}")
            subprocess.run(command,cwd=root,check=True)
            metrics=read_validation_metrics(run_dir/"validation_metrics.csv")
            raw.append({"trial":trial,"seed":seed,**config,**metrics})
    summary=summarize_trials(raw)
    fields=["trial","seed","vae_latent_dim","noise_sigma","beta",*METRICS]
    with (output/"validation_search_runs.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(raw)
    summary_fields=list(summary[0])
    with (output/"validation_search_summary.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=summary_fields);writer.writeheader();writer.writerows(summary)
    best=summary[0]
    report={
        "schema_version":1,"selection_split":"validation",
        "selection_metric":"validation_mse_mean (minimize), with MAE and PSNR tie-breakers",
        "search_method":"deterministic random sampling without replacement from a user-specified finite grid",
        "search_seed":args.search_seed,"split_seed":args.split_seed,
        "validation_noise_seed":args.validation_noise_seed,
        "test_noise_seed":args.test_noise_seed,
        "epochs":args.epochs,"seeds":args.seeds,"trials":len(configs),
        "best_validation_configuration":best,
        "ranked_trials":summary,
        "warnings":[
            "The held-out test split is not loaded or evaluated during tuning.",
            "Validation scores are selection estimates, not final unbiased performance estimates.",
            "After selecting a configuration, run final_candidate_evaluation.py to evaluate the selected configuration on the held-out test split.",
            "Small seed counts make rankings uncertain; rerun leading candidates with more seeds.",
            "This random search is not Bayesian optimization and makes no global-optimum guarantee.",
        ],
    }
    (output/"validation_search_report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    lines=["# Validation-Only Hyperparameter Search","","Best validation-ranked configuration:",
           f"- VAE latent dimension: {best['vae_latent_dim']}",
           f"- Noise sigma: {best['noise_sigma']:g}",f"- Beta: {best['beta']:g}",
           f"- Mean validation MSE: {best['validation_mse_mean']:.7g}",
           f"- Mean validation MAE: {best['validation_mae_mean']:.7g}",
           f"- Mean validation PSNR: {best['validation_psnr_db_mean']:.7g} dB","",
           "## Ranked candidates","","| Rank | Latent | Noise | Beta | Validation MSE | Validation MAE | Validation PSNR | Seeds |",
           "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for rank,row in enumerate(summary,1):
        lines.append(f"| {rank} | {row['vae_latent_dim']} | {row['noise_sigma']:g} | {row['beta']:g} | {row['validation_mse_mean']:.7g} | {row['validation_mae_mean']:.7g} | {row['validation_psnr_db_mean']:.7g} | {row['seed_count']} |")
    lines += ["","## Important limitations",""]+[f"- {warning}" for warning in report["warnings"]]
    (output/"validation_search_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(f"Search complete: {len(configs)} candidates, {len(raw)} paired seed runs.")
    print(f"Best validation candidate: {best}")


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--latent-dims",nargs="+",type=int,default=[8,16,32])
    p.add_argument("--noise-levels",nargs="+",type=float,default=[0.2,0.4])
    p.add_argument("--betas",nargs="+",type=float,default=[0.1,0.5,1.0])
    p.add_argument("--trials",type=int,default=6)
    p.add_argument("--seeds",nargs="+",type=int,default=[11,22])
    p.add_argument("--search-seed",type=int,default=2026)
    p.add_argument("--split-seed",type=int,default=42)
    p.add_argument("--validation-noise-seed",type=int,default=321)
    p.add_argument("--test-noise-seed",type=int,default=123)
    p.add_argument("--epochs",type=int,default=5)
    p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--learning-rate",type=float,default=1e-3)
    p.add_argument("--baseline-latent-dim",type=int,default=64)
    p.add_argument("--data-dir",default="./data")
    p.add_argument("--output-dir",default="./comparison/hyperparameter_search")
    p.add_argument("--cpu",action="store_true")
    a=p.parse_args()
    if not a.seeds or len(set(a.seeds))!=len(a.seeds): p.error("Provide unique seed values.")
    if any(x<=0 for x in a.latent_dims): p.error("Latent dimensions must be positive.")
    if any(x<0 for x in a.noise_levels) or any(x<0 for x in a.betas): p.error("Noise and beta values cannot be negative.")
    grid_size=len(set(a.latent_dims))*len(set(a.noise_levels))*len(set(a.betas))
    if not 1<=a.trials<=grid_size: p.error(f"trials must be between 1 and {grid_size}.")
    if a.epochs<1 or a.batch_size<1: p.error("epochs and batch size must be positive.")
    return a


if __name__=="__main__":run_search(parse_args())
