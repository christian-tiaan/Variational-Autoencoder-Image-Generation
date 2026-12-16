import tempfile, unittest, json
from pathlib import Path
from prepare_release import prepare

class ReleasePreparationTests(unittest.TestCase):
    def test_incomplete_release_never_creates_archive(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); out=root/"release"
            result=prepare(root,"0.1.0",out,allow_incomplete=True)
            self.assertFalse(result["ready"])
            self.assertIsNone(result["archive"])
            self.assertTrue((out/"RELEASE_CHECKLIST.md").is_file())
    def test_invalid_version_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError): prepare(Path(d),"../bad",Path(d)/"out",True)
    def test_complete_release_has_hash_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for rel in ["model_card/MODEL_CARD.md",
                "comparison/final_candidate_evaluation/final_evaluation_report.json",
                "comparison/final_candidate_evaluation/final_test_metrics_summary.csv",
                "comparison/final_candidate_evaluation/statistical_analysis/paired_test_differences.json",
                "comparison/final_candidate_evaluation/seed_1/variational_model.pth",
                "comparison/final_candidate_evaluation/seed_1/experiment_metadata.json"]:
                p=root/rel; p.parent.mkdir(parents=True,exist_ok=True); p.write_text("fixture")
            out=root/"release"; result=prepare(root,"0.1.0",out)
            self.assertTrue(result["ready"])
            self.assertTrue(Path(result["archive"]).is_file())
            manifest=json.loads(Path(result["manifest"]).read_text())
            self.assertTrue(all(len(x["sha256"])==64 for x in manifest["files"]))

if __name__=="__main__": unittest.main()
