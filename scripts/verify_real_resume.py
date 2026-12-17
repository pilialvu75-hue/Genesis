"""Qualification with the exact Genesis Qwen3 weights already in the local cache.

Run on a disposable working directory. Never upload the generated run directories.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

from chimera_lab import cycle


def do_run(kind: str, root: Path, threads: int | None = None) -> None:
    output = root / kind
    assert os.environ.get("HF_HUB_OFFLINE") == "1"
    assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"
    train, evaluate = root / "train.jsonl", root / "eval.jsonl"
    if kind == "interrupted":
        replace = os.replace

        def stop_after_checkpoint(source, destination):
            replace(source, destination)
            if Path(destination) == output / "training.safetensors":
                # Skip exception handling, like an OS kill immediately after the atomic rename.
                os._exit(79)

        with patch.object(cycle.os, "replace", stop_after_checkpoint):
            cycle.run_cycle(train, evaluate, output, steps=2, max_seconds=360, cpu_threads=threads)
    else:
        cycle.run_cycle(train, evaluate, output, steps=2, max_seconds=360,
                        resume_from=root / "interrupted" if kind == "resumed" else None, cpu_threads=threads)


def same_tensors(left: Path, right: Path) -> int:
    import torch
    from safetensors import safe_open

    with (safe_open(left, framework="pt", device="cpu") as a,
          safe_open(right, framework="pt", device="cpu") as b):
        keys = set(a.keys())
        if not keys or keys != set(b.keys()):
            raise AssertionError((left.name, "tensor keys"))
        for key in sorted(keys):
            if not torch.equal(a.get_tensor(key), b.get_tensor(key)):
                raise AssertionError((left.name, key))
        return len(keys)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", choices=("uninterrupted", "interrupted", "resumed"))
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    if args.child:
        do_run(args.child, args.root)
        return
    from safetensors import safe_open

    assert os.environ.get("HF_HUB_OFFLINE") == "1"
    assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"
    repo = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="genesis-resume-") as directory:
        root = Path(directory)
        for src, dst in (("chimera1_cpu_proof_train.jsonl", "train.jsonl"),
                         ("genesis_cycle_eval.jsonl", "eval.jsonl")):
            lines = (repo / "data" / src).read_text(encoding="utf-8").splitlines()
            assert len(lines) >= 4
            (root / dst).write_text("\n".join(lines[:4]) + "\n", encoding="utf-8")
        for mode, expected in (("uninterrupted", 0), ("interrupted", 79), ("resumed", 0)):
            result = subprocess.run(
                [sys.executable, __file__, "--child", mode, "--root", str(root)],
                timeout=420, check=False,
            )
            assert result.returncode == expected, (mode, result.returncode)
            if mode == "interrupted":
                with safe_open(root / mode / "training.safetensors", framework="pt", device="cpu") as cp:
                    assert len(json.loads(cp.metadata()["losses"])) == 1
        left, right = root / "uninterrupted", root / "resumed"
        lrep, rrep = read_json(left / "cycle.json"), read_json(right / "cycle.json")
        assert rrep["resumed_from_step"] == 1
        assert lrep["status"] == rrep["status"] == "complete"
        assert lrep["completed_steps"] == rrep["completed_steps"] == 2
        assert lrep["weight_change_l1"] == rrep["weight_change_l1"] > 0
        assert lrep["losses"] == rrep["losses"]
        assert lrep["decision"] == rrep["decision"]
        assert lrep["promotion"] == rrep["promotion"] == "never_automatic"
        state_count = same_tensors(left / "training.safetensors", right / "training.safetensors")
        adapter_count = same_tensors(left / "adapter" / "adapter_model.safetensors",
                                     right / "adapter" / "adapter_model.safetensors")
        for name in ("baseline", "candidate"):
            def normalized(path):
                return [{k: v for k, v in row.items() if k != "seconds"}
                        for row in read_json(path / (name + ".json"))["samples"]]
            assert normalized(left) == normalized(right)
        print(json.dumps({"result": "pass", "trained_steps": 2, "resume_from_step": 1,
                          "adapter_tensors_identical": adapter_count,
                          "checkpoint_tensors_identical": state_count,
                          "baseline_and_candidate_responses_identical": True,
                          "decision": lrep["decision"]}))


if __name__ == "__main__":
    main()
