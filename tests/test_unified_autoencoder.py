"""CPU smoke tests for the unified variational denoising autoencoder."""

import torch

from unified_autoencoder import (
    VariationalDenoisingAutoencoder,
    add_gaussian_noise,
    vae_denoising_loss,
)


def test_forward_returns_image_and_latent_parameters():
    model = VariationalDenoisingAutoencoder(latent_dim=12)
    images = torch.rand(4, 1, 28, 28)

    reconstruction, mu, logvar = model(images, sample=False)

    assert reconstruction.shape == images.shape
    assert mu.shape == (4, 12)
    assert logvar.shape == (4, 12)
    assert torch.all((reconstruction >= 0) & (reconstruction <= 1))


def test_denoise_and_generate_shapes():
    model = VariationalDenoisingAutoencoder(latent_dim=8)
    noisy = torch.rand(3, 1, 28, 28)

    denoised = model.denoise(noisy)
    generated = model.generate(count=5, device=torch.device("cpu"))

    assert denoised.shape == noisy.shape
    assert generated.shape == (5, 1, 28, 28)


def test_noise_is_clamped_to_valid_image_range():
    clean = torch.ones(2, 1, 28, 28)
    noisy = add_gaussian_noise(clean, sigma=0.8)

    assert noisy.shape == clean.shape
    assert torch.all(noisy >= 0)
    assert torch.all(noisy <= 1)


def test_vae_denoising_loss_is_finite_and_differentiable():
    model = VariationalDenoisingAutoencoder(latent_dim=6)
    clean = torch.rand(2, 1, 28, 28)
    noisy = add_gaussian_noise(clean, sigma=0.2)
    reconstruction, mu, logvar = model(noisy)

    total, reconstruction_loss, kl_loss = vae_denoising_loss(
        reconstruction, clean, mu, logvar, beta=1.0
    )

    assert torch.isfinite(total)
    assert torch.isfinite(reconstruction_loss)
    assert torch.isfinite(kl_loss)
    total.backward()
    assert model.to_mu.weight.grad is not None



def test_evaluation_metrics_are_zero_error_for_identical_images():
    from evaluate_denoising import image_metrics

    images = torch.rand(3, 1, 28, 28)
    metrics = image_metrics(images, images)

    assert metrics["mse"] == 0.0
    assert metrics["mae"] == 0.0
    assert metrics["psnr_db"] == float("inf")


def test_evaluation_metrics_detect_reconstruction_error():
    from evaluate_denoising import image_metrics

    target = torch.zeros(2, 1, 28, 28)
    prediction = torch.ones_like(target) * 0.5
    metrics = image_metrics(prediction, target)

    assert abs(metrics["mse"] - 0.25) < 1e-6
    assert abs(metrics["mae"] - 0.5) < 1e-6
    assert metrics["psnr_db"] > 0



def test_deterministic_comparison_baseline_output_shape():
    from compare_autoencoders import DeterministicDenoisingAutoencoder

    model = DeterministicDenoisingAutoencoder(latent_dim=64)
    images = torch.rand(2, 1, 28, 28)
    prediction = model(images)

    assert prediction.shape == images.shape
    assert torch.all((prediction >= 0) & (prediction <= 1))


def test_comparison_noise_is_reproducible_with_fixed_generator():
    from compare_autoencoders import corrupt

    images = torch.rand(2, 1, 28, 28)
    first = corrupt(
        images, 0.4, generator=torch.Generator().manual_seed(123)
    )
    second = corrupt(
        images, 0.4, generator=torch.Generator().manual_seed(123)
    )

    assert torch.equal(first, second)



def test_report_generator_reads_measured_metrics(tmp_path):
    from generate_comparison_report import read_metrics

    metrics_file = tmp_path / "metrics.csv"
    metrics_file.write_text(
        "model,mse,mae,psnr_db\n"
        "deterministic_denoising_ae,0.10,0.20,10.0\n"
        "unified_variational_denoising_ae,0.08,0.18,11.0\n",
        encoding="utf-8",
    )
    rows = read_metrics(metrics_file)
    assert len(rows) == 2
    assert rows[0]["mse"] == 0.10
    assert rows[1]["psnr_db"] == 11.0


def test_report_generator_rejects_missing_results(tmp_path):
    import pytest
    from generate_comparison_report import read_metrics

    with pytest.raises(FileNotFoundError):
        read_metrics(tmp_path / "not_created.csv")


def test_report_generator_rejects_incomplete_csv(tmp_path):
    import pytest
    from generate_comparison_report import read_metrics

    metrics_file = tmp_path / "bad.csv"
    metrics_file.write_text("model,mse\nnoisy_input,0.3\n", encoding="utf-8")

    with pytest.raises(ValueError):
        read_metrics(metrics_file)



def test_multi_seed_aggregation_computes_mean_and_sample_std():
    from multi_seed_comparison import aggregate_runs

    run_a = {
        "noisy_input": {"mse": 0.30, "mae": 0.20, "psnr_db": 5.0},
        "deterministic_denoising_ae": {"mse": 0.10, "mae": 0.08, "psnr_db": 10.0},
        "unified_variational_denoising_ae": {"mse": 0.12, "mae": 0.09, "psnr_db": 9.0},
    }
    run_b = {
        "noisy_input": {"mse": 0.20, "mae": 0.16, "psnr_db": 7.0},
        "deterministic_denoising_ae": {"mse": 0.08, "mae": 0.06, "psnr_db": 11.0},
        "unified_variational_denoising_ae": {"mse": 0.10, "mae": 0.07, "psnr_db": 10.0},
    }

    summary = aggregate_runs([run_a, run_b])

    assert abs(summary["noisy_input"]["mse"]["mean"] - 0.25) < 1e-9
    assert abs(summary["deterministic_denoising_ae"]["mse"]["std"] - 0.0141421356) < 1e-8
    assert summary["unified_variational_denoising_ae"]["psnr_db"]["mean"] == 9.5


def test_multi_seed_aggregation_rejects_non_finite_values():
    import pytest
    from multi_seed_comparison import aggregate_runs

    run = {
        "noisy_input": {"mse": float("nan"), "mae": 0.2, "psnr_db": 5.0},
        "deterministic_denoising_ae": {"mse": 0.1, "mae": 0.1, "psnr_db": 10.0},
        "unified_variational_denoising_ae": {"mse": 0.1, "mae": 0.1, "psnr_db": 10.0},
    }
    with pytest.raises(ValueError):
        aggregate_runs([run])



def test_ablation_aggregation_groups_configurations_and_computes_std():
    from ablation_study import aggregate_ablation

    records = [
        {"latent_dim": 8, "noise_sigma": 0.2, "beta": 0.1,
         "model": "unified_variational_denoising_ae",
         "mse": 0.10, "mae": 0.08, "psnr_db": 10.0},
        {"latent_dim": 8, "noise_sigma": 0.2, "beta": 0.1,
         "model": "unified_variational_denoising_ae",
         "mse": 0.08, "mae": 0.06, "psnr_db": 11.0},
    ]

    summary = aggregate_ablation(records)

    assert len(summary) == 1
    assert summary[0]["run_count"] == 2
    assert abs(summary[0]["mse_mean"] - 0.09) < 1e-9
    assert abs(summary[0]["mse_std"] - 0.0141421356) < 1e-8


def test_ablation_aggregation_rejects_non_finite_metrics():
    import pytest
    from ablation_study import aggregate_ablation

    records = [
        {"latent_dim": 8, "noise_sigma": 0.2, "beta": 0.1,
         "model": "unified_variational_denoising_ae",
         "mse": float("nan"), "mae": 0.06, "psnr_db": 11.0},
    ]

    with pytest.raises(ValueError):
        aggregate_ablation(records)


def test_comparison_early_stopping_tracks_best_epoch_and_patience():
    from compare_autoencoders import update_early_stopping

    state = {
        "best_metric": float("inf"),
        "best_epoch": 0,
        "bad_epochs": 0,
        "epoch": 1,
    }
    assert update_early_stopping(state, 0.5, min_delta=0.01)
    assert state["best_epoch"] == 1
    assert state["bad_epochs"] == 0

    state["epoch"] = 2
    assert not update_early_stopping(state, 0.495, min_delta=0.01)
    assert state["bad_epochs"] == 1

    state["epoch"] = 3
    assert update_early_stopping(state, 0.47, min_delta=0.01)
    assert state["best_epoch"] == 3
    assert state["bad_epochs"] == 0

    state["epoch"] = 4
    assert not update_early_stopping(state, 0.48, min_delta=0.01)
    assert state["bad_epochs"] == 1


def test_latent_statistics_and_active_unit_detection():
    import numpy as np
    from latent_diagnostics import latent_statistics

    mu = np.array([[0.0, 0.0], [1.0, 0.01], [2.0, -0.01]])
    logvar = np.zeros_like(mu)
    stats = latent_statistics(mu, logvar)

    assert stats["mean"].shape == (2,)
    assert stats["active_units"].tolist() == [True, False]
    assert np.allclose(stats["mean_kl"], np.mean(mu ** 2, axis=0) / 2)


def test_latent_statistics_reject_non_finite_values():
    import numpy as np
    import pytest
    from latent_diagnostics import latent_statistics

    with pytest.raises(ValueError):
        latent_statistics(np.array([[0.0], [float("nan")]]),
                          np.zeros((2, 1)))


def test_latent_pca_returns_two_coordinates():
    import numpy as np
    from latent_diagnostics import pca_projection

    values = np.array([
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [2.0, 2.0, -1.0],
        [3.0, 3.0, -2.0],
    ])
    coordinates, explained = pca_projection(values, components=2)

    assert coordinates.shape == (4, 2)
    assert explained.shape == (2,)
    assert np.all(explained >= 0)
    assert np.all(explained <= 1)


def test_pixel_error_map_detects_known_error():
    import numpy as np
    from latent_diagnostics import pixel_error_map

    target = np.zeros((2, 1, 2, 2), dtype=np.float32)
    prediction = target.copy()
    prediction[:, :, 0, 0] = 1.0
    absolute, squared = pixel_error_map(prediction, target)

    assert absolute[0, 0] == 1.0
    assert squared[0, 0] == 1.0
    assert absolute[1, 1] == 0.0
    assert squared[1, 1] == 0.0


def test_latent_pca_handles_single_dimension():
    import numpy as np
    from latent_diagnostics import pca_projection

    coordinates, explained = pca_projection(
        np.array([[0.0], [1.0], [2.0]]), components=2
    )
    assert coordinates.shape == (3, 2)
    assert explained.shape == (2,)
    assert np.all(coordinates[:, 1] == 0)
    assert explained[0] == 1.0
    assert explained[1] == 0.0


def test_noise_robustness_aggregation_weights_by_image_count():
    from noise_robustness import aggregate_records

    rows = [
        {"noise_sigma": 0.2, "class_label": "0", "count": 2,
         "mse": 0.1, "mae": 0.2, "psnr_db": 10.0},
        {"noise_sigma": 0.2, "class_label": "0", "count": 1,
         "mse": 0.4, "mae": 0.5, "psnr_db": 7.0},
    ]
    result = aggregate_records(rows)
    assert len(result) == 1
    assert result[0]["image_count"] == 3
    assert abs(result[0]["mse"] - 0.2) < 1e-9
    assert abs(result[0]["mae"] - 0.3) < 1e-9
    assert abs(result[0]["psnr_db"] - 9.0) < 1e-9


def test_noise_robustness_rejects_invalid_counts_and_non_finite_values():
    import pytest
    from noise_robustness import aggregate_records

    with pytest.raises(ValueError):
        aggregate_records([{
            "noise_sigma": 0.2, "class_label": "1", "count": 0,
            "mse": 0.1, "mae": 0.1, "psnr_db": 10.0,
        }])
    with pytest.raises(ValueError):
        aggregate_records([{
            "noise_sigma": 0.2, "class_label": "1", "count": 1,
            "mse": float("nan"), "mae": 0.1, "psnr_db": 10.0,
        }])


def test_windowed_ssim_is_one_for_identical_images():
    from image_quality_evaluation import windowed_ssim

    images = torch.rand(3, 1, 28, 28)
    scores = windowed_ssim(images, images)
    assert torch.allclose(scores, torch.ones_like(scores), atol=1e-6)


def test_windowed_ssim_decreases_for_distorted_images():
    from image_quality_evaluation import windowed_ssim

    target = torch.zeros(2, 1, 28, 28)
    distorted = torch.ones_like(target) * 0.5
    scores = windowed_ssim(distorted, target)
    assert torch.all(scores < 1.0)


def test_generation_statistics_and_interpolation_shapes():
    from image_quality_evaluation import generation_statistics, interpolation_path
    from unified_autoencoder import VariationalDenoisingAutoencoder

    model = VariationalDenoisingAutoencoder(latent_dim=4)
    samples = torch.rand(5, 1, 28, 28)
    stats = generation_statistics(samples)
    assert stats["mean_pairwise_l2"] >= 0
    path = interpolation_path(model, torch.zeros(4), torch.ones(4), steps=5)
    assert path.shape == (5, 1, 28, 28)
