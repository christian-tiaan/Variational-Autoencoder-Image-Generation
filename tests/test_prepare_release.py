import csv, hashlib, json, tempfile, unittest
from pathlib import Path

import torch
from unified_autoencoder import VariationalDenoisingAutoencoder
from prepare_release import prepare, sha256, audit_evidence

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
            with self.assertRaises(ValueError):
                prepare(Path(d),"../bad",Path(d)/"out",True)

    def _build_valid_evidence(self, root):
        config={"vae_latent_dim":4,"noise_sigma":0.2,"beta":0.5}
        (root/"model_card").mkdir()
        (root/"model_card/MODEL_CARD.md").write_text("Reviewed fixture model card")
        base=root/"comparison/final_candidate_evaluation"
        base.mkdir(parents=True)
        report={"selection_split":"validation","selected_configuration":config,
                "final_test_seeds":[101,202],"split_seed":42,"test_noise_seed":123}
        (base/"final_evaluation_report.json").write_text(json.dumps(report))
        (base/"final_test_metrics_summary.csv").write_text(
            "model,seed_count,mse_mean,mse_std,mae_mean,mae_std,psnr_db_mean,psnr_db_std\n")
        with (base/"final_test_metrics_by_seed.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=["seed","model","mse","mae","psnr_db"])
            writer.writeheader()
            for seed in (101,202):
                for model in ("noisy_input","deterministic_denoising_ae","unified_variational_denoising_ae"):
                    writer.writerow({"seed":seed,"model":model,"mse":0.1,"mae":0.2,"psnr_db":10.0})
        stats=base/"statistical_analysis"; stats.mkdir()
        (stats/"paired_test_differences.json").write_text("{}")
        model=VariationalDenoisingAutoencoder(4)
        for seed in (101,202):
            folder=base/f"seed_{seed}"; folder.mkdir()
            checkpoint={"model_state_dict":model.state_dict(),"latent_dim":4,
                        "dataset":"mnist","beta":0.5,"noise_sigma":0.2}
            ckpt=folder/"variational_model.pth"
            torch.save(checkpoint,ckpt)
            metadata={"parameters":{"seed":seed,"split_seed":42,"test_noise_seed":123,
                                     "vae_latent_dim":4,"noise_sigma":0.2,"beta":0.5},
                      "dataset":{"name":"MNIST"},
                      "models":{"unified_variational_denoising_ae":{"latent_dim":4}},
                      "artifacts":{"checkpoints":{"variational_model.pth":{
                          "sha256":sha256(ckpt),"size_bytes":ckpt.stat().st_size}}},
                      "runtime":{"source_revision":"fixture-revision",
                                 "deterministic_algorithms_requested":False},
                      "experiment_fingerprint":"fixture"}
            (folder/"experiment_metadata.json").write_text(json.dumps(metadata))

    def test_complete_release_passes_hash_and_architecture_audit(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); self._build_valid_evidence(root)
            errors,records=audit_evidence(root)
            self.assertEqual(errors,[])
            self.assertEqual(len(records),2)
            result=prepare(root,"0.1.0",root/"release")
            self.assertTrue(result["ready"])
            self.assertTrue(Path(result["archive"]).is_file())
            manifest=json.loads(Path(result["manifest"]).read_text())
            self.assertTrue(all(len(item["sha256"])==64 for item in manifest["files"]))

    def test_checkpoint_tampering_is_detected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); self._build_valid_evidence(root)
            ckpt=root/"comparison/final_candidate_evaluation/seed_101/variational_model.pth"
            ckpt.write_bytes(ckpt.read_bytes()+b"tampered")
            errors,_=audit_evidence(root)
            self.assertTrue(any("SHA-256" in error for error in errors))

    def test_selected_configuration_mismatch_is_detected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); self._build_valid_evidence(root)
            meta=root/"comparison/final_candidate_evaluation/seed_101/experiment_metadata.json"
            value=json.loads(meta.read_text()); value["parameters"]["beta"]=9.0
            meta.write_text(json.dumps(value))
            errors,_=audit_evidence(root)
            self.assertTrue(any("parameter beta" in error for error in errors))

if __name__=="__main__":
    unittest.main()
