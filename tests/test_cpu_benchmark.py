from pathlib import Path
import sys
import unittest

from chimera_lab.cycle import run_cycle

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_genesis_cpu import evaluate_pairs, fingerprint


class CpuBenchmarkTests(unittest.TestCase):
    def pairs(self, trial_time=9, trial_memory=100, output="same"):
        run = {"wall_seconds": 10, "peak_rss_kib": 100, "response_sha256": ["same"]}
        trial = {"wall_seconds": trial_time, "peak_rss_kib": trial_memory, "response_sha256": [output]}
        return [{"control": run.copy(), "trial": trial.copy()} for _ in range(3)]

    def test_repeatable_gain_is_review_only(self):
        self.assertEqual(evaluate_pairs(self.pairs())["verdict"], "review_manually")

    def test_regressions_and_noisy_speed_keep_control(self):
        noisy = self.pairs()
        noisy[1]["trial"]["wall_seconds"] = 11
        for pairs in (self.pairs(trial_time=9.9), self.pairs(trial_memory=110),
                      self.pairs(output="different"), noisy):
            self.assertEqual(evaluate_pairs(pairs)["verdict"], "keep_control")

    def test_requires_three_pairs(self):
        with self.assertRaises(ValueError):
            evaluate_pairs(self.pairs()[:2])

    def test_ignores_only_timing(self):
        left = [{"correct": True, "text": "x", "seconds": 0.1}]
        self.assertEqual(fingerprint(left), fingerprint([{**left[0], "seconds": 0.2}]))
        self.assertNotEqual(fingerprint(left), fingerprint([{**left[0], "text": "y"}]))

    def test_invalid_thread_counts_fail_before_io(self):
        for threads in (0, 5, True, 2.5):
            with self.assertRaisesRegex(ValueError, "CPU threads"):
                run_cycle("missing-train", "missing-eval", "missing-output", cpu_threads=threads)
