"""Utilities for recording reproducible experiment provenance."""
from __future__ import annotations
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path


def sha256_file(path, chunk_size=1024 * 1024):
    """Return a streaming SHA-256 digest for an existing file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_files(paths, root=None):
    """Hash existing files and return stable, sorted path/size/digest records."""
    root_path = Path(root).resolve() if root is not None else None
    records = []
    for item in sorted((Path(p) for p in paths), key=lambda p: str(p)):
        if not item.is_file():
            continue
        resolved = item.resolve()
        name = resolved.relative_to(root_path).as_posix() if root_path and root_path in resolved.parents else item.name
        records.append({"path": name, "size_bytes": item.stat().st_size, "sha256": sha256_file(item)})
    return records


def configuration_fingerprint(parameters):
    """Fingerprint stable experiment settings, excluding output/data paths."""
    stable = {
        key: value for key, value in parameters.items()
        if key not in {"output_dir", "data_dir", "preview_count", "cpu"}
    }
    canonical = json.dumps(stable, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def package_versions(names=("torch", "torchvision", "numpy", "matplotlib")):
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def build_experiment_metadata(args, device, parameter_counts, best_epochs, metrics):
    """Build a JSON-serializable record of settings and measured run outputs."""
    parameters = {}
    for key, value in vars(args).items():
        parameters[key] = str(value) if isinstance(value, Path) else value

    data_root = Path(args.data_dir)
    mnist_raw = data_root / "MNIST" / "raw"
    dataset_files = hash_files(mnist_raw.glob("*"), root=data_root) if mnist_raw.is_dir() else []
    checkpoints = {}
    for name in ("deterministic_baseline.pth", "variational_model.pth"):
        path = Path(args.output_dir) / name
        if path.is_file():
            checkpoints[name] = {
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }

    return {
        "schema_version": 2,
        "experiment_type": "paired_autoencoder_comparison",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_fingerprint": configuration_fingerprint(parameters),
        "dataset": {
            "name": "MNIST",
            "training_images": 55000,
            "validation_images": 5000,
            "test_images": 10000,
            "image_shape": [1, 28, 28],
            "raw_file_hashes": dataset_files,
            "hash_status": "available" if dataset_files else "not_available_at_metadata_creation",
        },
        "parameters": parameters,
        "reproducibility": {
            "model_initialization_and_shuffle_seed": args.seed,
            "train_validation_split_seed": args.split_seed,
            "validation_noise_seed": args.validation_noise_seed,
            "test_noise_seed": args.test_noise_seed,
            "test_corruption_shared_between_models": True,
        },
        "runtime": {
            "device": str(device),
            "python_version": os.sys.version.split()[0],
            "package_versions": package_versions(),
            "source_revision": os.environ.get("GITHUB_SHA"),
            "deterministic_algorithms_requested": False,
        },
        "artifacts": {
            "checkpoints": checkpoints,
        },
        "models": {
            "deterministic_denoising_ae": {
                "latent_dim": args.baseline_latent_dim,
                "training_objective": "MSE",
                "parameter_count": int(parameter_counts["deterministic"]),
                "best_validation_epoch": int(best_epochs["deterministic"]),
            },
            "unified_variational_denoising_ae": {
                "latent_dim": args.vae_latent_dim,
                "training_objective": "BCE + beta * KL",
                "beta": args.beta,
                "parameter_count": int(parameter_counts["variational"]),
                "best_validation_epoch": int(best_epochs["variational"]),
            },
        },
        "test_evaluation_status": "skipped" if getattr(args, "skip_test_evaluation", False) else "completed",
        "measured_test_metrics": metrics,
        "interpretation_note": (
            "Training objectives differ. Compare held-out image metrics, not raw "
            "training objectives. Results describe this run only."
        ),
    }


def write_experiment_metadata(output_dir, metadata):
    """Persist provenance beside the metrics and checkpoints."""
    path = Path(output_dir) / "experiment_metadata.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return path
