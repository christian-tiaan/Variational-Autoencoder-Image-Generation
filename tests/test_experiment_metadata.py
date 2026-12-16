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


def test_configuration_fingerprint_is_stable_and_ignores_output_location():
    from experiment_metadata import configuration_fingerprint
    first = {"seed": 11, "noise_sigma": 0.4, "output_dir": "./run-a", "data_dir": "./data"}
    second = {"seed": 11, "noise_sigma": 0.4, "output_dir": "./run-b", "data_dir": "./cache"}
    assert configuration_fingerprint(first) == configuration_fingerprint(second)
    assert configuration_fingerprint(first) != configuration_fingerprint({**second, "seed": 12})


def test_sha256_file_and_dataset_hash_records(tmp_path):
    from experiment_metadata import hash_files, sha256_file
    import hashlib
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"reproducible-artifact")
    assert sha256_file(sample) == hashlib.sha256(b"reproducible-artifact").hexdigest()
    records = hash_files([sample], root=tmp_path)
    assert records == [{
        "path": "sample.bin", "size_bytes": len(b"reproducible-artifact"),
        "sha256": hashlib.sha256(b"reproducible-artifact").hexdigest(),
    }]


def test_metadata_includes_fingerprint_runtime_and_optional_hashes(tmp_path, monkeypatch):
    from experiment_metadata import build_experiment_metadata
    args = sample_args()
    args.data_dir = str(tmp_path / "dataset")
    args.output_dir = str(tmp_path / "artifacts")
    raw = tmp_path / "dataset" / "MNIST" / "raw"
    raw.mkdir(parents=True)
    (raw / "train-images-idx3-ubyte").write_bytes(b"mnist-placeholder-for-test")
    output = tmp_path / "artifacts"
    output.mkdir()
    (output / "deterministic_baseline.pth").write_bytes(b"checkpoint-placeholder")
    monkeypatch.setenv("GITHUB_SHA", "abc123")
    record = build_experiment_metadata(
        args, "cpu", {"deterministic": 1000, "variational": 1200},
        {"deterministic": 2, "variational": 3}, [],
    )
    assert record["schema_version"] == 2
    assert len(record["experiment_fingerprint"]) == 64
    assert record["dataset"]["hash_status"] == "available"
    assert record["dataset"]["raw_file_hashes"][0]["sha256"]
    assert "deterministic_baseline.pth" in record["artifacts"]["checkpoints"]
    assert record["runtime"]["source_revision"] == "abc123"
    assert "torch" in record["runtime"]["package_versions"]
