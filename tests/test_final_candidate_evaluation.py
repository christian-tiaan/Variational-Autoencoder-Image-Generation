import unittest
from final_candidate_evaluation import aggregate_test_runs, read_test_metrics

class FinalCandidateEvaluationTests(unittest.TestCase):
    def test_aggregates_seed_level_metrics(self):
        rows=[
            {"seed":101,"model":"unified_variational_denoising_ae","mse":.2,"mae":.3,"psnr_db":7.},
            {"seed":202,"model":"unified_variational_denoising_ae","mse":.1,"mae":.2,"psnr_db":8.},
        ]
        result=aggregate_test_runs(rows)[0]
        self.assertEqual(result["seed_count"],2)
        self.assertAlmostEqual(result["mse_mean"],.15)

    def test_rejects_nonfinite_test_metric(self):
        rows=[{"model":"model","mse":float("nan"),"mae":.2,"psnr_db":8.}]
        with self.assertRaises(ValueError): aggregate_test_runs(rows)

    def test_requires_all_expected_models(self):
        from pathlib import Path
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"metrics.csv"
            path.write_text("model,mse,mae,psnr_db\nunified_variational_denoising_ae,0.1,0.2,8\n")
            with self.assertRaises(ValueError): read_test_metrics(path)

if __name__=="__main__":unittest.main()
