import json
from argparse import Namespace

import pytest

from experiment_metadata import build_experiment_metadata, write_experiment_metadata


def sample_args():
    return Namespace(
        seed=11, split_seed=42, validation_noise_seed=321, test_noise_seed=123,
        baseline_latent_dim=64, vae_latent_dim=16, beta=0.5,
        data_dir="./data", output_dir="./comparison/run", epochs=3,
    )


def test_metadata_records_settings_models_and_measured_metrics(tmp_path):
    args = sample_args()
    metrics = [{"model": "noisy_input", "mse": 0.2, "mae": 0.3, "psnr_db": 7.0}]
    record = build_experiment_metadata(
        args, "cpu", {"deterministic": 1000, "variational": 1200},
        {"deterministic": 2, "variational": 3}, metrics,
    )
    assert record["parameters"]["seed"] == 11
    assert record["reproducibility"]["train_validation_split_seed"] == 42
    assert record["models"]["unified_variational_denoising_ae"]["beta"] == 0.5
    assert record["measured_test_metrics"] == metrics
    path = write_experiment_metadata(tmp_path, record)
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["dataset"]["test_images"] == 10000
    assert loaded["runtime"]["device"] == "cpu"


def test_metadata_rejects_nonfinite_values(tmp_path):
    record = {"bad_metric": float("nan")}
    with pytest.raises(ValueError):
        write_experiment_metadata(tmp_path, record)
