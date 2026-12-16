import tempfile, unittest
from pathlib import Path
from generate_model_card import build_model_card

class ModelCardTests(unittest.TestCase):
    def test_missing_metrics_are_not_fabricated(self):
        with tempfile.TemporaryDirectory() as d:
            md,page=build_model_card(Path(d),Path(d)/"card")
            self.assertIn("Evaluation results unavailable",md.read_text())
            self.assertTrue(page.is_file())
    def test_includes_measured_final_metrics(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); folder=root/"comparison/final_candidate_evaluation"; folder.mkdir(parents=True)
            (folder/"final_evaluation_report.json").write_text('{"selection_split":"validation","final_test_seeds":[101,202]}')
            (folder/"final_test_metrics_summary.csv").write_text(
                "model,seed_count,mse_mean,mse_std,mae_mean,mae_std,psnr_db_mean,psnr_db_std\n"
                "unified_variational_denoising_ae,2,0.1,0.01,0.2,0.02,8,0.5\n"
                "deterministic_denoising_ae,2,0.12,0.01,0.22,0.02,7.5,0.4\n")
            md,_=build_model_card(root,root/"card")
            self.assertIn("0.1 ± 0.01",md.read_text())
            self.assertIn("101, 202",md.read_text())

if __name__=="__main__": unittest.main()
