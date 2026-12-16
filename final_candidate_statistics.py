"""Paired seed-level uncertainty analysis for the final held-out evaluation."""
from __future__ import annotations
import argparse
import csv
import json
import math
import random
from pathlib import Path
from statistics import mean, stdev

METRICS=("mse","mae","psnr_db")
BASELINE="deterministic_denoising_ae"
VAE="unified_variational_denoising_ae"


def load_paired_differences(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing final test metrics: {path}")
    with path.open(newline="",encoding="utf-8-sig") as handle:
        rows=list(csv.DictReader(handle))
    indexed={}
    for row in rows:
        try:
            seed=int(row["seed"])
            model=row["model"]
            values={m:float(row[m]) for m in METRICS}
        except (KeyError,TypeError,ValueError) as exc:
            raise ValueError(f"Invalid final test row: {row}") from exc
        if model not in (BASELINE,VAE):
            continue
        if any(not math.isfinite(v) for v in values.values()):
            raise ValueError(f"Non-finite metric in seed {seed}, model {model}")
        if (seed,model) in indexed:
            raise ValueError(f"Duplicate row for seed {seed}, model {model}")
        indexed[(seed,model)]=values
    seeds=sorted({seed for seed,_ in indexed})
    paired=[]
    for seed in seeds:
        if (seed,BASELINE) in indexed and (seed,VAE) in indexed:
            paired.append({"seed":seed,**{
                metric:indexed[(seed,VAE)][metric]-indexed[(seed,BASELINE)][metric]
                for metric in METRICS}})
    if len(paired)<2:
        raise ValueError("At least two seeds with both baseline and VAE metrics are required")
    return paired


def bootstrap_mean_ci(values, confidence=.95, resamples=10000, seed=2026):
    if len(values)<2: raise ValueError("At least two paired values are required")
    if not 0 < confidence < 1 or resamples < 100:
        raise ValueError("confidence must be in (0,1) and resamples must be >= 100")
    if any(not math.isfinite(float(x)) for x in values):
        raise ValueError("Bootstrap values must be finite")
    rng=random.Random(seed)
    n=len(values)
    samples=sorted(mean([values[rng.randrange(n)] for _ in range(n)]) for _ in range(resamples))
    lower=(1-confidence)/2
    upper=1-lower
    lo=samples[min(resamples-1,max(0,int(math.floor(lower*resamples))))]
    hi=samples[min(resamples-1,max(0,int(math.ceil(upper*resamples))-1))]
    return mean(values),lo,hi


def analyze(paired, confidence=.95, resamples=10000, seed=2026):
    results=[]
    for offset,metric in enumerate(METRICS):
        values=[row[metric] for row in paired]
        avg,lo,hi=bootstrap_mean_ci(values,confidence,resamples,seed+offset)
        sd=stdev(values)
        dz=avg/sd if sd>0 else (0.0 if avg==0 else None)
        results.append({"metric":metric,"paired_seed_count":len(values),
                        "vae_minus_baseline_mean":avg,"difference_sd":sd,
                        "ci_lower":lo,"ci_upper":hi,"paired_cohens_dz":dz})
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",default="comparison/final_candidate_evaluation/final_test_metrics_by_seed.csv")
    parser.add_argument("--output-dir",default="comparison/final_candidate_evaluation/statistical_analysis")
    parser.add_argument("--confidence",type=float,default=.95)
    parser.add_argument("--resamples",type=int,default=10000)
    parser.add_argument("--seed",type=int,default=2026)
    args=parser.parse_args()
    paired=load_paired_differences(Path(args.input))
    results=analyze(paired,args.confidence,args.resamples,args.seed)
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    with (out/"paired_test_differences.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=["metric","paired_seed_count","vae_minus_baseline_mean","difference_sd","ci_lower","ci_upper","paired_cohens_dz"])
        w.writeheader();w.writerows(results)
    payload={"schema_version":1,"comparison":"VAE minus deterministic baseline",
             "paired_seed_count":len(paired),"confidence_level":args.confidence,
             "bootstrap_resamples":args.resamples,"bootstrap_seed":args.seed,
             "seed_level_differences":paired,"results":results,
             "interpretation":"Negative differences favour the VAE for MSE/MAE; positive differences favour it for PSNR. Bootstrap resampling is over paired training seeds, not individual test images. With few seeds, intervals are highly uncertain."}
    (out/"paired_test_differences.json").write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    lines=["# Final Held-out Test: Paired Seed Analysis","",
           f"Paired training seeds: {len(paired)}","",
           "Differences are VAE minus deterministic baseline. Negative MSE/MAE and positive PSNR favour the VAE.","",
           "| Metric | Mean difference | Sample SD | Bootstrap CI | Cohen's dz |",
           "|---|---:|---:|---:|---:|"]
    for r in results:
        effect = f"{r['paired_cohens_dz']:.5g}" if r["paired_cohens_dz"] is not None else "undefined (zero SD)"
        lines.append(f"| {r['metric']} | {r['vae_minus_baseline_mean']:.7g} | {r['difference_sd']:.7g} | [{r['ci_lower']:.7g}, {r['ci_upper']:.7g}] | {effect} |")
    lines += ["","## Interpretation limits","",
              "- The bootstrap resamples paired training seeds, not test images.",
              "- A small number of seeds yields unstable uncertainty estimates.",
              "- These intervals do not capture dataset shift or all sources of uncertainty.",
              "- This analysis does not alter the validation-selected hyperparameters."]
    (out/"paired_test_differences.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(f"Paired final-test analysis written to {out}")


if __name__=="__main__": main()
