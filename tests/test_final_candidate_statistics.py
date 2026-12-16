import tempfile
import unittest
from pathlib import Path
from final_candidate_statistics import load_paired_differences, bootstrap_mean_ci, analyze

class FinalCandidateStatisticsTests(unittest.TestCase):
    def test_loads_only_matched_baseline_and_vae_seeds(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"metrics.csv"
            p.write_text(
                "seed,model,mse,mae,psnr_db\n"
                "1,deterministic_denoising_ae,0.2,0.3,7\n"
                "1,unified_variational_denoising_ae,0.1,0.2,8\n"
                "2,deterministic_denoising_ae,0.3,0.4,6\n"
                "2,unified_variational_denoising_ae,0.2,0.3,7\n"
                "3,unified_variational_denoising_ae,0.4,0.5,5\n")
            rows=load_paired_differences(p)
            self.assertEqual([r["seed"] for r in rows],[1,2])
            self.assertAlmostEqual(rows[0]["mse"],-0.1)

    def test_requires_two_pairs(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"metrics.csv"
            p.write_text("seed,model,mse,mae,psnr_db\n1,deterministic_denoising_ae,.2,.3,7\n1,unified_variational_denoising_ae,.1,.2,8\n")
            with self.assertRaises(ValueError): load_paired_differences(p)

    def test_bootstrap_is_reproducible(self):
        a=bootstrap_mean_ci([-1.0,0.0,1.0],resamples=500,seed=7)
        b=bootstrap_mean_ci([-1.0,0.0,1.0],resamples=500,seed=7)
        self.assertEqual(a,b)

    def test_analysis_reports_metric_directions(self):
        rows=[{"seed":1,"mse":-.1,"mae":-.2,"psnr_db":1.0},
              {"seed":2,"mse":-.2,"mae":-.1,"psnr_db":2.0}]
        result=analyze(rows,resamples=500)
        self.assertLess(result[0]["vae_minus_baseline_mean"],0)
        self.assertGreater(result[2]["vae_minus_baseline_mean"],0)

if __name__=="__main__": unittest.main()
