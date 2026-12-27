import json
import tempfile
import unittest
from pathlib import Path

from chimera_lab.cli import build_parser
from chimera_lab.cycle import checkpoint_identity, checkpoint_losses, checkpoint_path, decision, run_cycle


class CycleTests(unittest.TestCase):
    def test_offline_by_default(self):
        args = build_parser().parse_args(["run-cycle", "--train-file", "tr", "--eval-file", "ev",
                                          "--output", "out"])
        self.assertFalse(args.allow_download)

    def test_resume_contract_preserves_frozen_identity_and_rejects_malformed_metadata(self):
        identity = checkpoint_identity([b"train", b"eval"], 4)
        args = build_parser().parse_args(["run-cycle", "--train-file", "tr", "--eval-file", "ev",
                                          "--output", "new", "--resume-from", "old"])
        self.assertEqual(args.resume_from, "old")
        metadata = {"identity": json.dumps(identity), "losses": "[1.2,0.9]"}
        self.assertEqual(checkpoint_losses(metadata, identity), [1.2, 0.9])
        for bad in ("[NaN]", "[false]", "[1,2,3,4,5]", "[]"):
            with self.assertRaises(ValueError):
                checkpoint_losses({**metadata, "losses": bad}, identity)
        with self.assertRaisesRegex(ValueError, "mismatched"):
            checkpoint_losses(metadata, checkpoint_identity([b"different", b"eval"], 4))

    def test_resume_does_not_overwrite_source_or_accept_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "new output"):
                checkpoint_path(root, root)
            with self.assertRaisesRegex(ValueError, "Missing"):
                checkpoint_path(root, root / "new")
            (root / "training.safetensors").write_bytes(b"checkpoint")
            self.assertEqual(checkpoint_path(root, root / "new"), root / "training.safetensors")

    def test_refuses_overlap_before_loading_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("tr", "ev"):
                (root / name).write_text(json.dumps({"id": "both", "prompt": "same",
                                                    "response": "yes", "expected": "yes"}))
            with self.assertRaisesRegex(ValueError, "overlap"):
                run_cycle(root / "tr", root / "ev", root / "run")
            data = json.loads((root / "run" / "cycle.json").read_text())
            self.assertEqual((data["status"], data["stage"]), ("failed", "validate"))
            self.assertFalse((root / "run" / "adapter").exists())

    def test_refuses_formatted_holdout_leak_before_model_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = [{"id":f"train-{i}", "prompt":prompt, "response":"fixture"}
                     for i,prompt in enumerate(["Calcola 2 + 3","a","b","c"])]
            evaluation = [{"id":f"eval-{i}", "prompt":prompt, "expected":"fixture"}
                          for i,prompt in enumerate(["calcola\t2  +\n3","d","e","f"])]
            for name,rows in [("tr",train),("ev",evaluation)]:
                (root/name).write_text("".join(json.dumps(row)+"\n" for row in rows),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"prompts overlap"):
                run_cycle(root/"tr",root/"ev",root/"run")
            data=json.loads((root/"run"/"cycle.json").read_text())
            self.assertEqual((data["status"],data["stage"]),("failed","validate"))
            self.assertFalse((root/"run"/"adapter").exists())
            self.assertEqual((root/"run"/"train.jsonl").read_bytes(),(root/"tr").read_bytes())
            self.assertEqual((root/"run"/"eval.jsonl").read_bytes(),(root/"ev").read_bytes())

    def test_bad_budget_cannot_create_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                run_cycle("missing", "missing", root / "run", steps=65)
            self.assertFalse((root / "run").exists())

    def test_preexisting_output_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "run"
            output.mkdir()
            (output / "cycle.json").write_text("before")
            dataset = root / "data"
            dataset.write_text("{}")
            with self.assertRaises(FileExistsError):
                run_cycle(dataset, dataset, output)
            self.assertEqual((output / "cycle.json").read_text(), "before")

    def test_only_manual_review_on_improvement_without_regression(self):
        comparison = {"baseline_metrics": {"errors": 0}, "candidate_metrics": {"errors": 0},
                      "delta_exact_match": 0, "lost_ids": []}
        self.assertEqual(decision(comparison), "keep_baseline")
        comparison["delta_exact_match"] = .25
        self.assertEqual(decision(comparison), "candidate_for_manual_review")
        comparison["lost_ids"] = ["critical"]
        self.assertEqual(decision(comparison), "keep_baseline")
        comparison["candidate_metrics"]["errors"] = 1
        self.assertEqual(decision(comparison), "review_incomplete_evaluation")
