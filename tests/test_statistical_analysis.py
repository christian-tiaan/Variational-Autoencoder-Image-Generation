"""Unit tests for paired seed-level statistical analysis."""
import unittest

from statistical_analysis import (
    analyze_runs,
    bootstrap_mean_ci,
    paired_effect_size,
    percentile,
)


def make_run(seed, baseline, vae):
    return {
        "seed": seed,
        "metrics": {
            "mse": {"baseline": baseline, "vae": vae,
                    "difference_vae_minus_baseline": vae - baseline},
            "mae": {"baseline": baseline, "vae": vae,
                    "difference_vae_minus_baseline": vae - baseline},
            "psnr_db": {"baseline": baseline, "vae": vae,
                        "difference_vae_minus_baseline": vae - baseline},
        },
    }


class StatisticalAnalysisTests(unittest.TestCase):
    def test_percentile_interpolates(self):
        self.assertAlmostEqual(percentile([0, 10], 0.25), 2.5)

    def test_bootstrap_is_reproducible(self):
        first = bootstrap_mean_ci([-2.0, -1.0, 1.0], resamples=500, seed=7)
        second = bootstrap_mean_ci([-2.0, -1.0, 1.0], resamples=500, seed=7)
        self.assertEqual(first, second)

    def test_bootstrap_requires_two_pairs(self):
        with self.assertRaises(ValueError):
            bootstrap_mean_ci([1.0])

    def test_effect_size_zero_variance_is_unavailable(self):
        self.assertIsNone(paired_effect_size([-1.0, -1.0, -1.0]))

    def test_effect_size_direction(self):
        self.assertLess(paired_effect_size([-2.0, -1.0, -3.0]), 0)

    def test_metric_direction_and_paired_count(self):
        runs = [make_run(11, 5, 4), make_run(22, 6, 5), make_run(33, 7, 6)]
        report = analyze_runs(runs, resamples=500)
        self.assertEqual(report["n_paired_seeds"], 3)
        self.assertTrue(report["metrics"]["mse"]["vae_mean_direction_favorable"])
        self.assertFalse(report["metrics"]["psnr_db"]["vae_mean_direction_favorable"])

    def test_analysis_rejects_nonfinite_differences(self):
        runs = [make_run(11, 1, float("nan")), make_run(22, 1, 2)]
        with self.assertRaises(ValueError):
            analyze_runs(runs, resamples=500)


if __name__ == "__main__":
    unittest.main()
