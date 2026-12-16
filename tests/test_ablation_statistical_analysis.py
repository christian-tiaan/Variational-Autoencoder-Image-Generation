import unittest
from ablation_statistical_analysis import bootstrap_ci, summarize, factor_contrasts

BASE="deterministic_denoising_ae"
VAE="unified_variational_denoising_ae"

def pair(base,vae):
    return {BASE:{"mse":base,"mae":base,"psnr_db":base},
            VAE:{"mse":vae,"mae":vae,"psnr_db":vae}}

class AblationStatisticalTests(unittest.TestCase):
    def test_bootstrap_reproducible(self):
        self.assertEqual(bootstrap_ci([-1,0,1],500,seed=4),bootstrap_ci([-1,0,1],500,seed=4))
    def test_requires_two_seed_pairs(self):
        with self.assertRaises(ValueError): bootstrap_ci([1.0])
    def test_configuration_pairs_and_metric_rows(self):
        configs={(8,.2,.1):{11:pair(5,4),22:pair(6,5)}}
        rows=summarize(configs,resamples=500)
        self.assertEqual(len(rows),3)
        self.assertEqual(rows[0]["n_paired_seeds"],2)
        self.assertAlmostEqual(rows[0]["mean_difference_vae_minus_baseline"],-1)
    def test_factor_contrast_matches_seed(self):
        configs={(8,.2,.1):{11:pair(5,4),22:pair(6,5)},
                 (16,.2,.1):{11:pair(5,3),22:pair(6,4)}}
        rows=factor_contrasts(configs,resamples=500)
        latent=[r for r in rows if r["factor"]=="latent_dim" and r["metric"]=="mse"]
        self.assertEqual(len(latent),1)
        self.assertAlmostEqual(latent[0]["mean_high_minus_low"],-1)
    def test_unmatched_seed_is_not_paired(self):
        configs={(8,.2,.1):{11:pair(5,4),22:pair(6,5)},
                 (16,.2,.1):{11:pair(5,3),33:pair(6,4)}}
        rows=factor_contrasts(configs,resamples=500)
        self.assertFalse(any(r["factor"]=="latent_dim" for r in rows))

if __name__=="__main__":unittest.main()
