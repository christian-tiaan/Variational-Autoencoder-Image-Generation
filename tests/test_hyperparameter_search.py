import unittest
from hyperparameter_search import sample_configurations, summarize_trials

class HyperparameterSearchTests(unittest.TestCase):
    def test_sampling_is_reproducible_and_unique(self):
        args=([8,16],[0.2,0.4],[0.1,1.0],4,123)
        first=sample_configurations(*args)
        second=sample_configurations(*args)
        self.assertEqual(first,second)
        self.assertEqual(len({tuple(sorted(x.items())) for x in first}),4)

    def test_rejects_too_many_trials(self):
        with self.assertRaises(ValueError):
            sample_configurations([8],[0.2],[0.1],2,1)

    def test_ranks_by_validation_metrics(self):
        records=[
            {"trial":1,"seed":11,"vae_latent_dim":8,"noise_sigma":.2,"beta":.1,
             "mse":.2,"mae":.3,"psnr_db":7.0},
            {"trial":2,"seed":11,"vae_latent_dim":16,"noise_sigma":.2,"beta":.1,
             "mse":.1,"mae":.2,"psnr_db":8.0},
        ]
        rows=summarize_trials(records)
        self.assertEqual(rows[0]["trial"],2)

    def test_rejects_nonfinite_metric(self):
        records=[{"trial":1,"seed":11,"vae_latent_dim":8,"noise_sigma":.2,"beta":.1,
                  "mse":float("nan"),"mae":.2,"psnr_db":8.0}]
        with self.assertRaises(ValueError): summarize_trials(records)

if __name__=="__main__":unittest.main()
