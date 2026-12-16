import csv
import json
from pathlib import Path

import pytest

from analyze_experiment_results import (
    analyze_ablation, analyze_multi_seed, build_analysis, pareto_front,
    write_outputs,
)

def test_multi_seed_compares_means_and_marks_run_completeness():
    rows = []
    for model, mean_mse, mean_mae, mean_psnr in [
        ("deterministic_denoising_ae", .10, .20, 10),
        ("unified_variational_denoising_ae", .08, .18, 11),
    ]:
        for metric, value in [("mse", mean_mse), ("mae", mean_mae), ("psnr_db", mean_psnr)]:
            rows.append({"model": model, "metric": metric, "mean": str(value),
                         "sample_std": "0.01", "run_count": "3"})
    result = analyze_multi_seed(rows)
    assert len(result) == 3
    assert all(item["complete_multi_seed"] for item in result)
    assert result[0]["lower_mean_is_better_for_vae"]

def test_multi_seed_rejects_nonfinite_and_duplicate_rows():
    row = {"model": "unified_variational_denoising_ae", "metric": "mse",
           "mean": "nan", "sample_std": "0", "run_count": "3"}
    with pytest.raises(ValueError):
        analyze_multi_seed([row])
    with pytest.raises(ValueError):
        analyze_multi_seed([dict(row, mean="0.1"), dict(row, mean="0.2")])

def test_ablation_matches_same_configuration_and_builds_pareto():
    rows = []
    for model, mse, mae, psnr in [
        ("deterministic_denoising_ae", .1, .2, 10),
        ("unified_variational_denoising_ae", .08, .19, 11),
    ]:
        rows.append({"latent_dim": "16", "noise_sigma": "0.4", "beta": "1.0",
                     "model": model, "run_count": "2",
                     "mse_mean": str(mse), "mse_std": ".01",
                     "mae_mean": str(mae), "mae_std": ".01",
                     "psnr_db_mean": str(psnr), "psnr_db_std": ".1"})
    result = analyze_ablation(rows)
    assert len(result) == 1 and result[0]["complete_multi_seed"]
    assert result[0]["metrics"]["psnr_db"]["vae_better_mean"]
    assert len(pareto_front(result)) == 1

def test_incomplete_ablation_pair_is_not_compared():
    rows = [{"latent_dim":"8","noise_sigma":"0.2","beta":"0.1",
             "model":"unified_variational_denoising_ae","run_count":"1",
             "mse_mean":".1","mse_std":"0","mae_mean":".2","mae_std":"0",
             "psnr_db_mean":"10","psnr_db_std":"0"}]
    assert analyze_ablation(rows) == []

def test_missing_inputs_produce_empty_report_without_inventing_results(tmp_path):
    report = build_analysis(tmp_path)
    assert report["multi_seed_comparison"] == []
    assert report["ablation_comparisons"] == []
    paths = write_outputs(report, tmp_path / "out")
    assert all(path.is_file() for path in paths)
    saved = json.loads(paths[0].read_text(encoding="utf-8"))
    assert saved["pareto_configurations"] == []
    assert "No matched" in paths[1].read_text(encoding="utf-8")

def test_html_escapes_markdown_derived_text(tmp_path):
    report = build_analysis(tmp_path)
    report["limitations"] = ["<script>alert(1)</script>"]
    html_path = write_outputs(report, tmp_path / "out")[2]
    content = html_path.read_text(encoding="utf-8")
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in content
    assert "<script>alert(1)</script>" not in content


def test_incomplete_ablation_is_excluded_from_pareto_report(tmp_path):
    from analyze_experiment_results import build_analysis
    import csv
    ablation = tmp_path / "comparison" / "ablation"
    ablation.mkdir(parents=True)
    fields = ["latent_dim","noise_sigma","beta","model","run_count",
              "mse_mean","mse_std","mae_mean","mae_std","psnr_db_mean","psnr_db_std"]
    with (ablation / "ablation_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(dict(latent_dim=8, noise_sigma=.2, beta=.1,
            model="unified_variational_denoising_ae", run_count=1,
            mse_mean=.1, mse_std=0, mae_mean=.2, mae_std=0, psnr_db_mean=10, psnr_db_std=0))
        writer.writerow(dict(latent_dim=8, noise_sigma=.2, beta=.1,
            model="deterministic_denoising_ae", run_count=1,
            mse_mean=.11, mse_std=0, mae_mean=.21, mae_std=0, psnr_db_mean=9, psnr_db_std=0))
    report = build_analysis(tmp_path)
    assert report["ablation_comparisons"][0]["complete_multi_seed"] is False
    assert report["pareto_configurations"] == []
