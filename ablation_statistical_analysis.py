"""Paired bootstrap analysis of completed ablation configurations."""
from __future__ import annotations
import argparse
import csv
import json
import math
import random
import re
import statistics
from pathlib import Path

METRICS=("mse","mae","psnr_db")
BASELINE="deterministic_denoising_ae"
VAE="unified_variational_denoising_ae"
PATTERN=re.compile(r"^latent_(?P<latent>\d+)_noise_(?P<noise>[0-9.eE+-]+)_beta_(?P<beta>[0-9.eE+-]+)_seed_(?P<seed>\d+)$")


def percentile(values,p):
    values=sorted(values)
    if not values: raise ValueError("No bootstrap values")
    pos=(len(values)-1)*p; lo=math.floor(pos); hi=math.ceil(pos)
    return values[lo] if lo==hi else values[lo]*(hi-pos)+values[hi]*(pos-lo)


def bootstrap_ci(values,resamples=10000,confidence=.95,seed=2026):
    if len(values)<2: raise ValueError("At least two paired seeds are required")
    if resamples<100: raise ValueError("At least 100 resamples are required")
    if not 0<confidence<1: raise ValueError("confidence must be between zero and one")
    if not all(math.isfinite(x) for x in values): raise ValueError("Values must be finite")
    rng=random.Random(seed); n=len(values)
    means=[statistics.mean(rng.choices(values,k=n)) for _ in range(resamples)]
    tail=(1-confidence)/2
    return percentile(means,tail),percentile(means,1-tail)


def read_pair(path):
    with path.open(newline="",encoding="utf-8-sig") as f: rows=list(csv.DictReader(f))
    found={}
    for row in rows:
        model=row.get("model")
        if model in (BASELINE,VAE):
            if model in found: raise ValueError(f"Duplicate {model} row in {path}")
            found[model]={}
            for metric in METRICS:
                try: value=float(row[metric])
                except (KeyError,TypeError,ValueError) as exc: raise ValueError(f"Invalid {metric} in {path}") from exc
                if not math.isfinite(value): raise ValueError(f"Non-finite {metric} in {path}")
                found[model][metric]=value
    if set(found)!={BASELINE,VAE}: raise ValueError(f"Missing model pair in {path}")
    return found


def discover(root):
    configs={}
    for folder in root.iterdir() if root.is_dir() else []:
        match=PATTERN.match(folder.name)
        if not match or not folder.is_dir(): continue
        key=(int(match["latent"]),float(match["noise"]),float(match["beta"]))
        seed=int(match["seed"])
        if seed in configs.setdefault(key,{}): raise ValueError(f"Duplicate seed {seed} for {key}")
        metrics_path=folder/"model_comparison_metrics.csv"
        configs[key][seed]=read_pair(metrics_path)
    return configs


def summarize(configs,resamples=10000,confidence=.95,bootstrap_seed=2026):
    output=[]
    for config,seeds in sorted(configs.items()):
        common=sorted(seeds)
        if len(common)<2: continue
        for mi,metric in enumerate(METRICS):
            diffs=[seeds[s][VAE][metric]-seeds[s][BASELINE][metric] for s in common]
            low,high=bootstrap_ci(diffs,resamples,confidence,bootstrap_seed+mi)
            sd=statistics.stdev(diffs)
            output.append({
                "latent_dim":config[0],"noise_sigma":config[1],"beta":config[2],
                "metric":metric,"n_paired_seeds":len(common),"seeds":common,
                "baseline_mean":statistics.mean(seeds[s][BASELINE][metric] for s in common),
                "vae_mean":statistics.mean(seeds[s][VAE][metric] for s in common),
                "mean_difference_vae_minus_baseline":statistics.mean(diffs),
                "difference_sample_std":sd,
                "bootstrap_confidence":confidence,"bootstrap_ci_low":low,"bootstrap_ci_high":high,
                "paired_cohens_dz":statistics.mean(diffs)/sd if sd else None,
                "seed_differences":diffs,
            })
    return output


def factor_contrasts(configs,resamples=10000,confidence=.95,bootstrap_seed=9000):
    """Paired VAE metric contrasts between factor levels, matched on other factors and seed."""
    records=[]
    for factor,index in (("latent_dim",0),("noise_sigma",1),("beta",2)):
        groups={}
        for config,seeds in configs.items():
            held=tuple(value for i,value in enumerate(config) if i!=index)
            groups.setdefault(held,{}).setdefault(config[index],{}).update(seeds)
        for held,levels in groups.items():
            ordered=sorted(levels)
            for low_level,high_level in zip(ordered,ordered[1:]):
                common=sorted(set(levels[low_level]) & set(levels[high_level]))
                if len(common)<2: continue
                for mi,metric in enumerate(METRICS):
                    diffs=[levels[high_level][s][VAE][metric]-levels[low_level][s][VAE][metric] for s in common]
                    low,high=bootstrap_ci(diffs,resamples,confidence,bootstrap_seed+mi)
                    sd=statistics.stdev(diffs)
                    records.append({
                        "factor":factor,"lower_level":low_level,"higher_level":high_level,
                        "held_fixed_factors":dict(zip([n for i,n in enumerate(("latent_dim","noise_sigma","beta")) if i!=index],held)),
                        "metric":metric,"n_paired_seeds":len(common),"seeds":common,
                        "mean_high_minus_low":statistics.mean(diffs),
                        "bootstrap_ci_low":low,"bootstrap_ci_high":high,
                        "paired_cohens_dz":statistics.mean(diffs)/sd if sd else None,
                    })
    return records


def write_outputs(config_results,contrasts,out):
    out.mkdir(parents=True,exist_ok=True)
    payload={"schema_version":1,"method":"paired percentile bootstrap over seed-level differences",
             "configuration_comparisons":config_results,"factor_level_contrasts":contrasts,
             "limitations":["Intervals resample paired seeds, not test images.","Results with fewer than two matched seeds are omitted.","Small seed counts produce coarse exploratory intervals.","Factor contrasts compare adjacent sorted levels while holding other factors and seed fixed.","Confidence intervals and paired Cohen's dz do not establish practical importance or universal superiority."]}
    (out/"ablation_statistical_analysis.json").write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    with (out/"ablation_paired_comparisons.csv").open("w",newline="",encoding="utf-8") as f:
        fields=["latent_dim","noise_sigma","beta","metric","n_paired_seeds","baseline_mean","vae_mean","mean_difference_vae_minus_baseline","difference_sample_std","bootstrap_confidence","bootstrap_ci_low","bootstrap_ci_high","paired_cohens_dz"]
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for row in config_results:w.writerow({k:row.get(k) for k in fields})
    with (out/"ablation_factor_contrasts.csv").open("w",newline="",encoding="utf-8") as f:
        fields=["factor","lower_level","higher_level","held_fixed_factors","metric","n_paired_seeds","mean_high_minus_low","bootstrap_ci_low","bootstrap_ci_high","paired_cohens_dz"]
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for row in contrasts:
            item=dict(row);item["held_fixed_factors"]=json.dumps(item["held_fixed_factors"],sort_keys=True)
            w.writerow({k:item.get(k) for k in fields})
    lines=["# Ablation Statistical Analysis","","## VAE versus deterministic baseline","","Difference = VAE minus deterministic baseline."]
    for r in config_results:
        lines.append(f"- latent={r['latent_dim']}, noise={r['noise_sigma']:g}, beta={r['beta']:g}, {r['metric']}: n={r['n_paired_seeds']}, mean difference={r['mean_difference_vae_minus_baseline']:+.6g}, CI [{r['bootstrap_ci_low']:+.6g}, {r['bootstrap_ci_high']:+.6g}].")
    lines += ["","## Paired VAE factor contrasts","","Contrast = higher sorted factor level minus lower level; remaining factors and seed are matched."]
    for r in contrasts:
        lines.append(f"- {r['factor']} {r['lower_level']:g} → {r['higher_level']:g}, {r['metric']}: n={r['n_paired_seeds']}, difference={r['mean_high_minus_low']:+.6g}, CI [{r['bootstrap_ci_low']:+.6g}, {r['bootstrap_ci_high']:+.6g}].")
    lines += ["","## Limitations"]+[f"- {x}" for x in payload["limitations"]]
    (out/"ablation_statistical_analysis.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root-dir",default="comparison/ablation")
    p.add_argument("--output-dir",default="comparison/ablation/statistical_analysis")
    p.add_argument("--resamples",type=int,default=10000)
    p.add_argument("--confidence",type=float,default=.95)
    p.add_argument("--bootstrap-seed",type=int,default=2026)
    a=p.parse_args()
    configs=discover(Path(a.root_dir))
    if not configs: p.error("No completed ablation run folders were found.")
    results=summarize(configs,a.resamples,a.confidence,a.bootstrap_seed)
    contrasts=factor_contrasts(configs,a.resamples,a.confidence,a.bootstrap_seed+10000)
    write_outputs(results,contrasts,Path(a.output_dir))
    print(f"Analyzed {len(results)} configuration/metric pairs and {len(contrasts)} factor contrasts.")


if __name__=="__main__":main()
