import json
import tempfile
import unittest
from pathlib import Path

from chimera_lab.cli import build_parser
from chimera_lab.cycle import decision, run_cycle


class CycleTests(unittest.TestCase):
    def test_offline_by_default(self):
        args = build_parser().parse_args(["run-cycle", "--train-file", "tr", "--eval-file", "ev",
                                          "--output", "out"])
        self.assertFalse(args.allow_download)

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
