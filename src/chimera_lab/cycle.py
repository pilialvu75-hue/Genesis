"""Genesis: run one bounded, local training/evaluation cycle without promotion."""
from __future__ import annotations

import hashlib
from importlib.metadata import version
import json
import math
import os
import random
import time
from pathlib import Path

from .data import assert_no_overlap, read_jsonl, sha256_file
from .metrics import compare_reports, matches_expected, matches_final_number
from .training import collator, encode_training_samples

BASE_ID = "Qwen/Qwen3-0.6B"
BASE_REV = "c1899de289a04d12100db370d81485cdf75e47ca"


def atomic_report(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def decision(comparison):
    a, b = comparison["baseline_metrics"], comparison["candidate_metrics"]
    if a["errors"] or b["errors"] or comparison["delta_exact_match"] is None:
        return "review_incomplete_evaluation"
    if comparison["delta_exact_match"] <= 0 or comparison["lost_ids"]:
        return "keep_baseline"
    return "candidate_for_manual_review"


def checkpoint_identity(input_bytes, steps):
    return {"schema": "genesis.cpu-lora-adamw.v1", "base_model": BASE_ID, "revision": BASE_REV,
            "train_sha256": hashlib.sha256(input_bytes[0]).hexdigest(),
            "eval_sha256": hashlib.sha256(input_bytes[1]).hexdigest(), "steps": steps, "seed": 147}


def checkpoint_losses(metadata, identity):
    try:
        recorded = json.loads(metadata["identity"])
        losses = json.loads(metadata["losses"])
        if recorded != identity or not isinstance(losses, list) or not 1 <= len(losses) <= identity["steps"]:
            raise ValueError()
        if any(type(loss) not in (int, float) or not math.isfinite(loss) or loss < 0 for loss in losses):
            raise ValueError()
        return losses
    except (TypeError, KeyError, ValueError, OverflowError) as exc:
        raise ValueError("Invalid checkpoint or mismatched datasets, model or step target") from exc


def checkpoint_path(source, output):
    if Path(source).resolve() == Path(output).resolve():
        raise ValueError("Resume into a new output directory")
    path = Path(source) / "training.safetensors"
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= 64 * 1024 * 1024:
        raise ValueError("Missing or invalid bounded local checkpoint")
    return path


def run_cycle(train_file, eval_file, output, steps=4, max_seconds=300, allow_download=False,
              resume_from=None, cpu_threads=None):
    """Validate/snapshot data, train CPU LoRA, reload, evaluate and retain the baseline.

    Only revision-pinned, safe-tensor Qwen weights are allowed in this pilot.
    No publication, scheduling, cloud compute or automatic adoption.
    """
    if not 1 <= steps <= 64 or not 1 <= max_seconds <= 1800:
        raise ValueError("Require 1–64 steps and 1–1800 seconds")
    if cpu_threads is None:
        cpu_threads = min(4, os.cpu_count() or 1)
    if type(cpu_threads) is not int or not 1 <= cpu_threads <= min(4, os.cpu_count() or 1):
        raise ValueError("CPU threads must be between 1 and the available CPU limit (max 4)")
    input_bytes = []
    limit = 1024 * 1024
    for path in (train_file, eval_file):
        with Path(path).open("rb") as stream:
            content = stream.read(limit + 1)
        if len(content) > limit:
            raise ValueError("The CPU pilot accepts at most 1 MiB per dataset")
        input_bytes.append(content)
    identity = checkpoint_identity(input_bytes, steps)
    checkpoint = checkpoint_path(resume_from, output) if resume_from is not None else None
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    report_path = root / "cycle.json"
    started = time.monotonic()
    stage = "validate"
    report = {
        "schema": "genesis.local-cycle.v1", "status": "in_progress", "stage": stage,
        "base_model": BASE_ID, "revision": BASE_REV, "requested_steps": steps,
        "seed": 147, "allow_download": allow_download, "compute": "local_cpu",
        "max_seconds": max_seconds, "cpu_threads": cpu_threads, "promotion": "never_automatic",
    }
    atomic_report(report_path, report)

    def remaining():
        if time.monotonic() - started > max_seconds:
            raise TimeoutError("Genesis cycle time limit reached between operations")

    def mark(next_stage):
        nonlocal stage
        stage = next_stage
        report.update(stage=stage, elapsed_seconds=round(time.monotonic() - started, 3))
        atomic_report(report_path, report)

    try:
        frozen_train, frozen_eval = root / "train.jsonl", root / "eval.jsonl"
        for path, content in zip((frozen_train, frozen_eval), input_bytes):
            path.write_bytes(content)
        train = read_jsonl(frozen_train, "train")
        eval_rows = read_jsonl(frozen_eval, "eval")
        assert_no_overlap(train, eval_rows)
        if not 4 <= len(train) <= 512 or not 4 <= len(eval_rows) <= 64:
            raise ValueError("Require 4–512 training examples and 4–64 evaluation examples")
        report.update(train_sha256=sha256_file(frozen_train), eval_sha256=sha256_file(frozen_eval),
                      train_examples=len(train), eval_examples=len(eval_rows))
        mark("load_base")
        import torch
        from safetensors import safe_open
        from safetensors.torch import save_file
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.set_num_threads(cpu_threads)
        torch.manual_seed(147)
        opts = dict(revision=BASE_REV, local_files_only=not allow_download, trust_remote_code=False)
        tokenizer = AutoTokenizer.from_pretrained(BASE_ID, **opts)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        report["torch_version"] = torch.__version__
        model = AutoModelForCausalLM.from_pretrained(
            BASE_ID, use_safetensors=True, torch_dtype=torch.float32, **opts
        ).eval()

        def evaluate(candidate, name):
            candidate.eval()
            outputs = []
            for item in eval_rows:
                remaining()
                inputs = tokenizer.apply_chat_template(
                    [{"role": "user", "content": item["prompt"]}], add_generation_prompt=True,
                    enable_thinking=False, tokenize=True, return_dict=True, return_tensors="pt",
                )
                if inputs["input_ids"].shape[1] > 256:
                    raise ValueError("Evaluation prompt is too long for the CPU pilot")
                t = time.monotonic()
                with torch.inference_mode():
                    tokens = candidate.generate(**inputs, max_new_tokens=24, do_sample=False,
                                                pad_token_id=tokenizer.pad_token_id)
                new = tokens[0, inputs["input_ids"].shape[1]:]
                answer = tokenizer.decode(new, skip_special_tokens=True).strip()
                score = matches_final_number if item.get("scoring") == "final_number" else matches_expected
                row = dict(id=item["id"], response=answer, expected=item["expected"],
                           seconds=round(time.monotonic()-t, 4), new_tokens=len(new),
                           correct=score(answer, item["expected"]))
                if not answer:
                    row["error"] = "empty answer"
                outputs.append(row)
            result = dict(eval_sha256=report["eval_sha256"], samples=outputs, model=name,
                          generation=dict(thinking=False, max_new_tokens=24, do_sample=False))
            atomic_report(root / (name + ".json"), result)
            return result

        mark("baseline")
        baseline = evaluate(model, "baseline")
        mark("train")
        encoded = encode_training_samples(train, tokenizer, max_length=160)
        model = get_peft_model(model, LoraConfig(
            r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0,
            bias="none", task_type="CAUSAL_LM",
        ))
        trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        params = [p for _, p in trainable]
        if not params:
            raise RuntimeError("No trainable parameters")
        original = [p.detach().clone() for p in params]
        optimizer = torch.optim.AdamW(params, lr=0.0003)
        sequence = list(range(len(encoded)))
        random.Random(147).shuffle(sequence)
        losses = []
        checkpoint_runtime = json.dumps({name: version(name) for name in ("torch", "transformers", "peft", "safetensors")})
        parameter_names = json.dumps([name for name, _ in trainable])
        optimizer_fields = ("step", "exp_avg", "exp_avg_sq")
        if checkpoint is not None:
            with safe_open(checkpoint, framework="pt", device="cpu") as saved:
                metadata = saved.metadata() or {}
                losses = checkpoint_losses(metadata, identity)
                if (metadata.get("runtime") != checkpoint_runtime
                        or metadata.get("names") != parameter_names
                        or metadata.get("threads") != str(torch.get_num_threads())):
                    raise ValueError("Use the same model runtime, adapter layout and thread count as the original run")
                expected = {"rng"}
                for index in range(len(params)):
                    expected.update(f"{index}.{name}" for name in ("parameter", *optimizer_fields))
                if set(saved.keys()) != expected:
                    raise ValueError("Checkpoint does not match the adapter and optimizer")
                with torch.no_grad():
                    for index, parameter in enumerate(params):
                        for name in ("parameter", *optimizer_fields):
                            value = saved.get_tensor(f"{index}.{name}")
                            shape = () if name == "step" else tuple(parameter.shape)
                            if (tuple(value.shape) != shape or value.dtype != torch.float32
                                    or not torch.isfinite(value).all()
                                    or (name == "step" and value.item() != len(losses))
                                    or (name == "exp_avg_sq" and (value < 0).any())):
                                raise ValueError("Invalid adapter or optimizer tensor")
                            if name == "parameter":
                                parameter.copy_(value)
                            else:
                                optimizer.state[parameter][name] = value.clone()
                rng = saved.get_tensor("rng")
                if rng.dtype != torch.uint8 or rng.shape != torch.get_rng_state().shape:
                    raise ValueError("Invalid CPU random state")
                torch.set_rng_state(rng)
            report["resumed_from_step"] = len(losses)

        def save_training_checkpoint():
            # One atomic file makes weights, AdamW state and step metadata inseparable.
            state = {"rng": torch.get_rng_state()}
            for index, parameter in enumerate(params):
                state[f"{index}.parameter"] = parameter.detach().contiguous()
                for name in optimizer_fields:
                    state[f"{index}.{name}"] = optimizer.state[parameter][name].detach().contiguous()
            destination = root / "training.safetensors"
            temporary = root / "training.safetensors.tmp"
            save_file(state, temporary, metadata={"identity": json.dumps(identity), "losses": json.dumps(losses),
                                                "runtime": checkpoint_runtime, "names": parameter_names,
                                                "threads": str(torch.get_num_threads())})
            with temporary.open("rb+") as stream:
                os.fsync(stream.fileno())
            os.replace(temporary, destination)

        model.train()
        for step in range(len(losses), steps):
            remaining()
            optimizer.zero_grad(set_to_none=True)
            batch = collator([encoded[sequence[step % len(sequence)]]], tokenizer.pad_token_id)
            loss = model(**batch, use_cache=False).loss
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            optimizer.step()
            losses.append(round(float(loss.detach()), 7))
            save_training_checkpoint()
            report["completed_steps"] = len(losses)
            atomic_report(report_path, report)
        # A resumed run can have finished training but not the evaluation.
        report["completed_steps"] = len(losses)
        if checkpoint is not None and not (root / "training.safetensors").exists():
            save_training_checkpoint()
        changed = sum((p.detach() - before).abs().sum().item() for p, before in zip(params, original))
        if not math.isfinite(changed) or changed <= 0:
            raise RuntimeError("Adapter did not acquire finite changed weights")
        del optimizer, params, original, trainable
        adapter = root / "adapter"
        model.save_pretrained(adapter, safe_serialization=True)
        weights = adapter / "adapter_model.safetensors"
        report.update(adapter_sha256=sha256_file(weights), weight_change_l1=changed, losses=losses)
        mark("evaluate_saved_adapter")
        base = model.unload()
        del model
        # PEFT leaves its adapter configuration on the plain model after unload.
        # Remove that stale metadata before attaching the checkpoint from disk.
        if hasattr(base, "peft_config"):
            del base.peft_config
        saved = PeftModel.from_pretrained(base, adapter, is_trainable=False).eval()
        candidate = evaluate(saved, "candidate")
        if report["adapter_sha256"] != sha256_file(weights):
            raise RuntimeError("Adapter changed during evaluation")
        comparison = compare_reports(baseline, candidate)
        comparison["lost_ids"] = [a["id"] for a,b in zip(baseline["samples"], candidate["samples"])
                                  if a["correct"] and not b["correct"]]
        comparison["gained_ids"] = [a["id"] for a,b in zip(baseline["samples"], candidate["samples"])
                                    if not a["correct"] and b["correct"]]
        report.update(status="complete", stage="complete", elapsed_seconds=round(time.monotonic()-started,3),
                      comparison=comparison, decision=decision(comparison))
        atomic_report(report_path, report)
        return report
    except Exception as exc:
        # Keep data/checkpoint if they already exist; do not overwrite or promote.
        report.update(status="failed", stage=stage, error=f"{type(exc).__name__}: {exc}",
                      elapsed_seconds=round(time.monotonic()-started,3))
        atomic_report(report_path, report)
        raise
