"""Utilities for recording reproducible experiment provenance."""
from __future__ import annotations
from datetime import datetime, timezone
import json
from pathlib import Path


def build_experiment_metadata(args, device, parameter_counts, best_epochs, metrics):
    """Build a JSON-serializable record of settings and measured run outputs."""
    parameters = {}
    for key, value in vars(args).items():
        parameters[key] = str(value) if isinstance(value, Path) else value
    return {
        "schema_version": 1,
        "experiment_type": "paired_autoencoder_comparison",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "MNIST",
            "training_images": 55000,
            "validation_images": 5000,
            "test_images": 10000,
            "image_shape": [1, 28, 28],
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
