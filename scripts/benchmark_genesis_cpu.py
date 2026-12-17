"""Measure one controlled change to Genesis (CPU thread count), without promoting it."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time

from verify_real_resume import do_run, read_json, same_tensors


def fingerprint(rows):
    semantic_rows = [{k: v for k, v in row.items() if k != "seconds"} for row in rows]
    return hashlib.sha256(json.dumps(semantic_rows, sort_keys=True).encode()).hexdigest()


def measure(arguments, env):
    started = time.monotonic()
    proc = subprocess.run(
        [sys.executable, __file__, "--measure-child", *arguments],
        env=env, stdout=subprocess.PIPE, text=True, timeout=420, check=True,
    )
    return {"wall_seconds": round(time.monotonic() - started, 3),
            "peak_rss_kib": int(proc.stdout.strip())}


def verify_resume(root, threads, env):
    from safetensors import safe_open

    for mode, expected in (("uninterrupted", 0), ("interrupted", 79), ("resumed", 0)):
        result = subprocess.run(
            [sys.executable, __file__, "--resume-child", mode, "--root", str(root),
             "--threads", str(threads)], env=env,
            stdout=subprocess.DEVNULL, timeout=420, check=False,
        )
        if result.returncode != expected:
            raise RuntimeError(f"Resume gate: {mode} exited with {result.returncode}")
    with safe_open(root / "interrupted" / "training.safetensors", framework="pt", device="cpu") as cp:
        if len(json.loads(cp.metadata()["losses"])) != 1:
            raise RuntimeError("Resume gate: interrupted checkpoint was not saved at step 1")
    original, resumed = root / "uninterrupted", root / "resumed"
    a, b = [read_json(p / "cycle.json") for p in (original, resumed)]
    if not (a["status"] == b["status"] == "complete" and a["completed_steps"] == b["completed_steps"] == 2
            and b["resumed_from_step"] == 1 and a["losses"] == b["losses"]
            and a["weight_change_l1"] == b["weight_change_l1"] > 0
            and a["promotion"] == b["promotion"] == "never_automatic"
            and a["decision"] == b["decision"]):
        raise RuntimeError("Resume gate: report mismatch")
    for filename in ("baseline.json", "candidate.json"):
        if fingerprint(read_json(original / filename)["samples"]) != fingerprint(
            read_json(resumed / filename)["samples"]
        ):
            raise RuntimeError("Resume gate: responses changed")
    return {
        "resumed_from_step": 1,
        "adapter_tensors_identical": same_tensors(original / "adapter/adapter_model.safetensors",
                                                  resumed / "adapter/adapter_model.safetensors"),
        "checkpoint_tensors_identical": same_tensors(original / "training.safetensors",
                                                     resumed / "training.safetensors"),
    }


def evaluate_pairs(pairs):
    """Require equivalent responses, repeatable speed gains and a bounded memory cost."""
    if len(pairs) < 3:
        raise ValueError("At least 3 measured pairs are required")
    identical = len({tuple(run["response_sha256"]) for pair in pairs for run in pair.values()}) == 1
    gains = [1 - pair["trial"]["wall_seconds"] / pair["control"]["wall_seconds"] for pair in pairs]
    growth = [pair["trial"]["peak_rss_kib"] / pair["control"]["peak_rss_kib"] - 1 for pair in pairs]
    median_gain = statistics.median(gains)
    return {
        "responses_identical": identical,
        "median_speed_gain_percent": round(median_gain * 100, 2),
        "max_paired_memory_growth_percent": round(max(growth) * 100, 2),
        "verdict": ("review_manually" if identical and all(x > 0 for x in gains)
                    and median_gain >= 0.05 and max(growth) <= 0.05 else "keep_control"),
    }


def sample(root, mode, threads, env):
    output = root / mode
    measured = measure([
        "run-cycle", "--train-file", str(root / "train.jsonl"),
        "--eval-file", str(root / "eval.jsonl"), "--output", str(output),
        "--steps", "2", "--max-seconds", "360", "--cpu-threads", str(threads),
    ], env)
    report = read_json(output / "cycle.json")
    if (report["status"] != "complete" or report["completed_steps"] != 2 or report["cpu_threads"] != threads
            or report["weight_change_l1"] <= 0 or report["promotion"] != "never_automatic"):
        raise RuntimeError("Benchmark did not complete a real training cycle")
    try:
        return {**measured, "cycle_seconds": report["elapsed_seconds"], "decision": report["decision"],
                "response_sha256": [fingerprint(read_json(output / (k + ".json"))["samples"])
                                    for k in ("baseline", "candidate")],
                "input_sha256": [report["train_sha256"], report["eval_sha256"]],
                "model_revision": report["revision"], "torch_version": report["torch_version"],
                "seed": report["seed"]}
    finally:
        # Keep temporary storage bounded even for the maximum number of repeats.
        import shutil
        shutil.rmtree(output)


def main():
    if sys.argv[1:2] == ["--measure-child"]:
        import contextlib
        import resource

        from chimera_lab.cli import main as cli_main
        with contextlib.redirect_stdout(sys.stderr):
            status = cli_main(sys.argv[2:])
        if status:
            raise SystemExit(status)
        print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, choices=range(3, 10), default=3)
    parser.add_argument("--resume-child", choices=("uninterrupted", "interrupted", "resumed"),
                        help=argparse.SUPPRESS)
    parser.add_argument("--root", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--threads", type=int, choices=(2, 4), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.resume_child:
        do_run(args.resume_child, args.root, args.threads)
        return
    if not sys.platform.startswith("linux"):
        parser.error("Linux is required to measure per-process peak RSS")
    available = len(os.sched_getaffinity(0))
    if available < 4:
        parser.error("At least 4 allowed logical CPUs are required; do not test under a narrower affinity")
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               HF_HUB_DISABLE_IMPLICIT_TOKEN="1", TOKENIZERS_PARALLELISM="false")
    repo = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="genesis-cpu-") as directory:
        root = Path(directory)
        for src, dst in (("chimera1_cpu_proof_train.jsonl", "train.jsonl"),
                         ("genesis_cycle_eval.jsonl", "eval.jsonl")):
            lines = (repo / "data" / src).read_text(encoding="utf-8").splitlines()[:4]
            (root / dst).write_text("\n".join(lines) + "\n", encoding="utf-8")
        runs = {"control": 4, "trial": 2}
        for label, threads in runs.items():
            sample(root, "warmup-" + label, threads, env)
        pairs = []
        for i in range(args.pairs):
            order = tuple(runs) if i % 2 == 0 else tuple(reversed(runs))
            pairs.append({label: sample(root, f"pair-{i}-{label}", runs[label], env) for label in order})
        identity_fields = ("input_sha256", "model_revision", "torch_version", "seed")
        if any(len({json.dumps(run[key]) for p in pairs for run in p.values()}) != 1
               for key in identity_fields):
            raise RuntimeError("Benchmark inputs or runtime differ")
        resume = {}
        for label, threads in runs.items():
            checkpoint_root = root / label
            checkpoint_root.mkdir()
            for filename in ("train.jsonl", "eval.jsonl"):
                (checkpoint_root / filename).write_bytes((root / filename).read_bytes())
            resume[label] = verify_resume(checkpoint_root, threads, env)
        print(json.dumps({"schema": "genesis.cpu-benchmark.v1", "platform": platform.platform(),
                          "allowed_logical_cpus": available, "threads": runs, "steps": 2,
                          "warmups_per_configuration": 1, "pairs": pairs, "resume": resume,
                          "assessment": evaluate_pairs(pairs), "promotion": "never_automatic"},
                         indent=2))


if __name__ == "__main__":
    main()
