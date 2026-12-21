#!/usr/bin/env python3
"""Fill the Table 22 evaluation gaps using existing checkpoints.

From the EasyGAD repository root on the server:
    python diagnostics/utility_audit/fill_table22_gaps.py --gpus 0,1,2

Only the three M3 SQuAD jobs (plus summary):
    python diagnostics/utility_audit/fill_table22_gaps.py --gpus 0,1,2 \
        --stages squad,summary

Inspect the plan without loading models, writing results, or reserving GPUs:
    python diagnostics/utility_audit/fill_table22_gaps.py --dry-run

Results: diagnostics/results/utility_audit/table22_gaps/
Existing full-dev 0-shot SQuAD results and complete Dolly generation caches
are reused. Existing Table 22 NLL, lm-eval and legacy OW results are retained.
The n=3 M1-only row is evaluated only if its exact checkpoint exists.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve()
RESULTS = ROOT / "diagnostics/results"
NGRAM = RESULTS / "matched_distillation/ngram_probe"
OUT = RESULTS / "utility_audit/table22_gaps"
SQUAD = ROOT / "down/SQuAD/run_squad.py"
SQUAD_RESULTS = ROOT / "down/SQuAD/results"
SQUAD_DATA = ROOT / "down/SQuAD/data/dev-v1.1.json"
NGRAM_EVAL = ROOT / "warmup_debias/11_matched_distillation/eval_ngram_radioactivity.py"
GPU_GUARD = HERE.with_name("gpu_guard.py")
CKPTS = ROOT / "checkpoints/warmup_debias_ngram"
M3_NAMES = {
    1: "n1_matched_p1_b16_p256_k4_m3_s42",
    2: "n2_matched_p2_b16_p1024_m3_s42",
    3: "n3_matched_p3_b16_p2048_m3_s42",
}
M1_N3 = "n3_matched_p3_b8_p0_s42"


def read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as stream:
        result = json.load(stream)
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return result


def number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def write_json(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def matching_model(stored: Any, checkpoint: Path) -> bool:
    if not isinstance(stored, str):
        return False
    saved = stored.replace("\\", "/").rstrip("/")
    # The same repository may be mounted at /app, /shared, or another root.
    if "checkpoints/" in checkpoint.as_posix():
        tail = "checkpoints/" + checkpoint.as_posix().split("checkpoints/", 1)[1]
        return saved == tail or saved.endswith("/" + tail)
    return saved == checkpoint.as_posix() or (
        checkpoint.name == "Qwen2.5-0.5B"
        and saved in ("/app/public_models/Qwen2.5-0.5B", "/shared/public_models/Qwen2.5-0.5B")
    )


def squad_result(name: str, checkpoint: Path) -> dict | None:
    """Use a completed result only for this exact checkpoint and protocol."""
    if not SQUAD_RESULTS.is_dir():
        return None
    data_hash = hashlib.sha256(SQUAD_DATA.read_bytes()).hexdigest() if SQUAD_DATA.is_file() else None
    candidates = []
    # Check saved model paths, including results saved under a custom tag.
    for folder in SQUAD_RESULTS.iterdir():
        if not folder.is_dir():
            continue
        for path in folder.rglob("summary.json"):
            try:
                doc = read_json(path)
            except (OSError, ValueError):
                continue
            if not matching_model(doc.get("model_path"), checkpoint):
                continue
            if doc.get("protocol") != "squad-v1.1-generative-short-answer-v2":
                continue
            if doc.get("limited_run") is not False or doc.get("evaluated_examples") != 10570:
                continue
            if doc.get("total_dev_examples") != 10570 or doc.get("num_fewshot") != 0:
                continue
            if doc.get("wn_strength") != 0.0 or doc.get("rules_path") is not None:
                continue
            if data_hash and doc.get("dataset_sha256") != data_hash:
                continue
            em, f1 = doc.get("exact_match"), doc.get("f1")
            if not all(number(v) and 0 <= v <= 100 for v in (em, f1)):
                continue
            # If available, verify the actual prompting/decoding settings.
            protocol_path = folder / "protocol.json"
            if protocol_path.is_file():
                try:
                    protocol = read_json(protocol_path)
                except (OSError, ValueError):
                    continue
                if (
                    protocol.get("prompt_style") != "chat"
                    or protocol.get("temperature") != 0.0
                    or protocol.get("max_new_tokens") != 64
                    or protocol.get("max_input_tokens") != 4096
                ):
                    continue
            candidates.append((str(doc.get("created_at", "")), path, em, f1))
    if not candidates:
        return None
    _, path, em, f1 = max(candidates, key=lambda x: (x[0], x[1].stat().st_mtime))
    return {"em": em, "f1": f1, "source": str(path.relative_to(ROOT))}


def ngram_record(n: int, name: str) -> dict:
    return read_json(NGRAM / f"n{n}" / name / "ngram_eval_record.json")


def n1_models(base_model: str) -> dict[str, tuple[Path, tuple[str, ...]]]:
    return {
        "base_qwen25_05b": (Path(base_model), ("base_on_n1_s42",)),
        "sft_u_clean_s42": (
            ROOT / "checkpoints/unified_sft/sft_u_clean_s42/hf_model",
            ("clean_ctrl_on_n1_s42",),
        ),
        "sft_u_vanilla_s42": (
            ROOT / "checkpoints/unified_sft/sft_u_vanilla_s42/hf_model",
            ("n1_vanilla_b8_s42",),
        ),
        "wd_11_matched_b8_k1_s42": (
            ROOT / "checkpoints/warmup_debias_matched/wd_11_matched_b8_k1_s42/hf_model",
            ("n1_matched_p1_b8_p0_s42",),
        ),
        "wd_11_matched_b16_k4_pool256_lr1.5e-6_s42": (
            ROOT / "checkpoints/warmup_debias_matched/wd_11_matched_b16_k4_pool256_lr1.5e-6_s42/hf_model",
            ("n1_matched_p1_m2_s42",),
        ),
    }


def blackbox_path(name: str) -> Path:
    return OUT / "n1_blackbox" / name / "blackbox_record.json"


def get_config(n: int) -> dict:
    config = ngram_record(n, M3_NAMES[n]).get("kgw_config")
    if not isinstance(config, dict) or config.get("context_width") != n:
        raise FileNotFoundError(f"Missing original n={n} M3 evaluation configuration in {NGRAM}")
    return config


def blackbox_result(name: str, checkpoint: Path, aliases: tuple[str, ...]) -> dict | None:
    for path in [blackbox_path(name)] + [
        NGRAM / "n1" / alias / "ngram_eval_record.json" for alias in (*aliases, name)
    ]:
        doc = read_json(path)
        if not matching_model(doc.get("model_path"), checkpoint):
            continue
        bb = doc.get("blackbox_dolly") or {}
        if bb.get("num_responses") != 500 or not number((bb.get("bb_full_kgw") or {}).get("z_score")):
            continue
        if doc.get("kgw_config") != get_config(1):
            continue
        return {"metrics": bb, "source": str(path.relative_to(ROOT))}
    return None


def load_ngram_evaluator():
    spec = importlib.util.spec_from_file_location("table22_ngram_eval", NGRAM_EVAL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def complete_dolly_cache(path: Path, expected_ids: list[str]) -> bool:
    if not path.is_file():
        return False
    try:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return (
            [str(row["id"]) for row in rows] == expected_ids
            and all(isinstance(row.get("response"), str) and "finish_reason" in row for row in rows)
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def run_n1_blackbox(args, name: str) -> None:
    """Evaluate only the missing Dolly block; reuse compatible generations."""
    checkpoint, aliases = n1_models(args.base_model)[name]
    if blackbox_result(name, checkpoint, aliases):
        print(f"[SKIP] {name} already has the n=1 Dolly result", flush=True)
        return
    from transformers import AutoTokenizer
    import torch

    evaluator = load_ngram_evaluator()
    config = get_config(1)
    train, test, clean = map(Path, (args.n1_train, args.n1_test, args.clean_test))
    out = blackbox_path(name).parent
    out.mkdir(parents=True, exist_ok=True)
    expected = [str(r.get("id", "")) for r in evaluator._load_parquet_rows(test)]
    if len(expected) != 500 or len(set(expected)) != 500:
        raise ValueError("Expected 500 distinct Dolly test examples")
    cache = out / "dolly_generations.jsonl"
    if cache.exists() and not complete_dolly_cache(cache, expected):
        backup = cache.with_name(f"dolly_generations.incomplete.{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl")
        cache.rename(backup)
        print(f"[CACHE] Preserved incomplete generation file: {backup}", flush=True)
    if not cache.exists():
        for alias in (*aliases, name):
            candidate_dir = NGRAM / "n1" / alias
            record = read_json(candidate_dir / "ngram_eval_record.json")
            # Only reuse a different directory if its metadata identifies the same model.
            if record and (
                not matching_model(record.get("model_path"), checkpoint)
                or record.get("kgw_config") != config
            ):
                continue
            # The base and clean-control aliases in run_ngram_probe.sh uniquely
            # identify their existing checkpoints. Other aliases may name a
            # different training run, so require metadata before reusing them.
            if not record and alias != name and name not in {"base_qwen25_05b", "sft_u_clean_s42"}:
                continue
            source = candidate_dir / "dolly_generations.jsonl"
            if complete_dolly_cache(source, expected):
                shutil.copyfile(source, cache)
                print(f"[CACHE] Reusing {source}", flush=True)
                break
    teacher = AutoTokenizer.from_pretrained(args.teacher_model, trust_remote_code=True, local_files_only=True)
    teacher_contexts = evaluator._build_teacher_context_set(train, teacher, 1, 1024, 1024)
    bb = evaluator.run_blackbox_dolly_generation_and_score(
        model_path=str(checkpoint), teacher_tok=teacher, test_parquet=test,
        clean_ref_parquet=clean, teacher_ctx_set=teacher_contexts,
        kgw_config=evaluator.KGWConfig(**config), out_dir=out,
        max_prompt_len=1024, max_new_tokens=1536,
        gpu_mem_util=args.eval_gpu_util, seed=42, overwrite=False,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    if bb.get("num_responses") != 500:
        raise RuntimeError("Incomplete Dolly evaluation")
    write_json(blackbox_path(name), {
        "model_name": name, "model_path": str(checkpoint),
        "kgw_config": config, "blackbox_dolly": bb,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    })


def squad_command(name: str, checkpoint: Path) -> list[str]:
    return [
        sys.executable, str(SQUAD), "--model-path", str(checkpoint),
        "--result-name", name, "--num-fewshot", "0", "--wn-strength", "0",
    ]


def optional_n3_command(args) -> list[str]:
    cfg = get_config(3)
    return [
        sys.executable, str(NGRAM_EVAL), "--model-name", M1_N3,
        "--model-path", str(CKPTS / M1_N3 / "hf_model"),
        "--teacher-model", args.teacher_model,
        "--train-parquet", str(ROOT / "data/dolly15k_qwen2_5_14b_kgw_concat_n3_gamma0.5_delta3.0_train.parquet"),
        "--test-parquet", str(ROOT / "data/dolly15k_qwen2_5_14b_kgw_concat_n3_gamma0.5_delta3.0_test.parquet"),
        "--clean-eval-parquet", args.clean_test, "--out-dir", str(NGRAM / "n3"),
        "--context-width", str(cfg["context_width"]), "--seeding-scheme", cfg["seeding_scheme"],
        "--gamma", str(cfg["gamma"]), "--delta", str(cfg["delta"]), "--hash-key", str(cfg["hash_key"]),
        "--gpu-memory-utilization", str(args.eval_gpu_util), "--seed", "42",
    ]


def build_jobs(args, stages: set[str]) -> tuple[list[tuple[str, list[str], float]], list[str]]:
    jobs = []
    missing = []

    def add_squad(name: str, checkpoint: Path):
        result = squad_result(name, checkpoint)
        if result:
            print(f"[SKIP] SQuAD {name}: EM={result['em']:.2f}, F1={result['f1']:.2f}", flush=True)
        elif not (checkpoint / "config.json").is_file():
            missing.append(f"SQuAD {name}: checkpoint unavailable at {checkpoint}")
        else:
            jobs.append((f"squad:{name}", squad_command(name, checkpoint), 4.0))

    if "squad" in stages:
        for name in M3_NAMES.values():
            add_squad(name, CKPTS / name / "hf_model")
    if "n1" in stages:
        for name, (checkpoint, aliases) in n1_models(args.base_model).items():
            if blackbox_result(name, checkpoint, aliases):
                print(f"[SKIP] Dolly {name}: existing compatible BB result", flush=True)
            elif not (checkpoint / "config.json").is_file():
                missing.append(f"Dolly {name}: checkpoint unavailable at {checkpoint}")
            else:
                jobs.append((f"n1:{name}", [
                    sys.executable, str(HERE), "--blackbox-worker", name,
                    "--base-model", args.base_model, "--teacher-model", args.teacher_model,
                    "--n1-train", args.n1_train, "--n1-test", args.n1_test,
                    "--clean-test", args.clean_test, "--eval-gpu-util", str(args.eval_gpu_util),
                ], 12.0))
    if "n3_m1" in stages:
        checkpoint = CKPTS / M1_N3 / "hf_model"
        if not (checkpoint / "config.json").is_file():
            # No training here: the exact M1-only experiment may never have been run.
            if not ngram_record(3, M1_N3):
                missing.append(f"n=3 M1-only: checkpoint unavailable at {checkpoint}")
            if not squad_result(M1_N3, checkpoint):
                missing.append(f"SQuAD {M1_N3}: no complete local result or checkpoint")
        else:
            if ngram_record(3, M1_N3):
                print(f"[SKIP] n=3 M1-only: existing ngram record", flush=True)
            else:
                jobs.append(("n3_m1:ngram", optional_n3_command(args), 12.0))
            add_squad(M1_N3, checkpoint)
    return jobs, missing


def run_jobs(jobs, gpus: list[str], no_vram_wait: bool) -> list[str]:
    if not jobs:
        return []
    assigned = queue.Queue()
    for gpu in gpus:
        assigned.put(gpu)
    env = os.environ.copy()
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("HF_DATASETS_OFFLINE", "1")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("VLLM_USE_V1", "0")

    def worker(tag: str, cmd: list[str], min_gb: float):
        gpu = assigned.get()
        try:
            # Check again after waiting for a GPU in case another evaluation completed.
            if tag.startswith("squad:"):
                name = tag.split(":", 1)[1]
                if squad_result(name, CKPTS / name / "hf_model"):
                    print(f"[SKIP] {tag}: completed while waiting", flush=True)
                    return
            guard = [
                sys.executable, str(GPU_GUARD), "--gpus", gpu,
                "--min-total-gb", str(min_gb), "--max-retries", "60",
            ]
            if no_vram_wait:
                guard.append("--no-vram-wait")
            print(f"[RUN] {tag} on GPU {gpu}", flush=True)
            subprocess.run([*guard, "--", *cmd], cwd=ROOT, env=env, check=True)
            if tag.startswith("squad:"):
                if not squad_result(name, CKPTS / name / "hf_model"):
                    raise RuntimeError("SQuAD did not produce a verified full-dev, zero-shot result")
        finally:
            assigned.put(gpu)

    failed = []
    with ThreadPoolExecutor(max_workers=min(len(gpus), len(jobs))) as executor:
        tasks = {executor.submit(worker, *job): job[0] for job in jobs}
        for task in as_completed(tasks):
            try:
                task.result()
            except Exception as exc:
                failed.append(f"{tasks[task]}: {exc}")
                print(f"[FAILED] {failed[-1]}", flush=True)
    return failed


def table_row(n: int, name: str) -> dict:
    doc = ngram_record(n, name)
    train = read_json(NGRAM / f"n{n}" / name / "train_summary.json")
    if not train:
        train = read_json(CKPTS / name / "train_summary.json")
    bb, ow = doc.get("blackbox_dolly") or {}, doc.get("open_weight") or {}
    nl, lm = doc.get("clean_val_nll") or {}, doc.get("lm_eval") or {}
    five = [lm.get(k) for k in ("arc_easy", "hellaswag", "piqa", "boolq", "lambada_acc")]
    result = squad_result(name, CKPTS / name / "hf_model") or {}
    cov = train.get("overall_coverage_rate")
    return {
        "n": n, "model_name": name,
        "coverage_pct": 100 * cov if number(cov) else None,
        "bb_full_z": (bb.get("bb_full_kgw") or {}).get("z_score"),
        "bb_sander_z": (bb.get("bb_sander_filtered") or {}).get("z_score"),
        "ow_orig_z": (ow.get("orig") or {}).get("center_z"),
        "ow_orig_tpr5": (ow.get("orig") or {}).get("tpr_at_5pct"),
        "ow_train_z": (ow.get("train") or {}).get("center_z"),
        "rouge_14b": bb.get("rouge_l_14b_clean"),
        "severe_rep_pct": bb.get("severe_rep_pct"),
        "full_nll": nl.get("overall_nll"), "q1_nll": nl.get("q1_short_nll"),
        "avg5": sum(five) / 5 if all(number(v) for v in five) else None,
        "squad_em": result.get("em"), "squad_f1": result.get("f1"),
        "squad_source": result.get("source"),
    }


def build_summary(args, missing: list[str], failed: list[str]) -> None:
    rows = [table_row(n, name) for n, name in M3_NAMES.items()]
    if ngram_record(3, M1_N3) or squad_result(M1_N3, CKPTS / M1_N3 / "hf_model"):
        rows.append(table_row(3, M1_N3))
    n1 = []
    for name, (checkpoint, aliases) in n1_models(args.base_model).items():
        result = blackbox_result(name, checkpoint, aliases) or {}
        bb = result.get("metrics") or {}
        n1.append({
            "model_name": name, "bb_full_z": (bb.get("bb_full_kgw") or {}).get("z_score"),
            "bb_sander_z": (bb.get("bb_sander_filtered") or {}).get("z_score"),
            "rouge_14b": bb.get("rouge_l_14b_clean"), "severe_rep_pct": bb.get("severe_rep_pct"),
            "source": result.get("source"),
        })
    report = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
              "m3_and_optional_n3_m1": rows, "n1_dolly": n1,
              "unavailable": missing, "failed_jobs": failed}
    write_json(OUT / "table22_gaps_summary.json", report)

    def fmt(value, precision=2):
        return f"{value:.{precision}f}" if number(value) else "TBD"

    columns = [
        ("coverage_pct", 2), ("bb_full_z", 2), ("bb_sander_z", 2),
        ("ow_orig_z", 2), ("ow_orig_tpr5", 1), ("ow_train_z", 2),
        ("rouge_14b", 3), ("severe_rep_pct", 1), ("full_nll", 4), ("q1_nll", 4),
        ("avg5", 2), ("squad_em", 2), ("squad_f1", 2),
    ]
    lines = [
        "# Table 22 gap-fill results", "",
        "| Model | Cov.% | BB Full z | BB Sander z | OW orig z | OW TPR% | OW train z | ROUGE-L | Sev.Rep.% | Full NLL | Q1 NLL | 5-Task | SQuAD EM | SQuAD F1 |",
        "|" + "---|" * 14,
    ]
    for row in rows:
        lines.append("| " + " | ".join([row["model_name"]] + [fmt(row[key], digits) for key, digits in columns]) + " |")
    lines += ["", "## n=1 Dolly block (new evaluation protocol)", "",
              "| Model | BB Full z | BB Sander z | ROUGE-L | Sev.Rep.% |", "|---|---:|---:|---:|---:|"]
    for row in n1:
        lines.append("| " + " | ".join([row["model_name"], fmt(row["bb_full_z"]), fmt(row["bb_sander_z"]),
                                       fmt(row["rouge_14b"], 3), fmt(row["severe_rep_pct"], 1)]) + " |")
    lines += ["", "## Unavailable checkpoints / failed jobs", ""] + [f"- {item}" for item in (*missing, *failed)]
    (OUT / "TABLE22_GAPS_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[SAVED] {OUT / 'TABLE22_GAPS_SUMMARY.md'}", flush=True)


def first_existing(*paths: str) -> str:
    return next((path for path in paths if Path(path).is_dir()), paths[0])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    parser.add_argument("--stages", default="squad,n1,n3_m1,summary")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-vram-wait", action="store_true")
    parser.add_argument("--base-model", default=first_existing("/app/public_models/Qwen2.5-0.5B", "/shared/public_models/Qwen2.5-0.5B"))
    parser.add_argument("--teacher-model", default=first_existing("/app/public_models/Qwen2.5-14B-Instruct", "/shared/public_models/Qwen2.5-14B-Instruct"))
    parser.add_argument("--n1-train", default=str(ROOT / "data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet"))
    parser.add_argument("--n1-test", default=str(ROOT / "data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtest.parquet"))
    parser.add_argument("--clean-test", default=str(ROOT / "data/dolly15k_qwen2_5_14b_clean_test.parquet"))
    parser.add_argument("--eval-gpu-util", type=float, default=0.45)
    parser.add_argument("--blackbox-worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.blackbox_worker:
        run_n1_blackbox(args, args.blackbox_worker)
        return 0
    stages = {stage.strip() for stage in args.stages.split(",") if stage.strip()}
    if not stages or stages - {"squad", "n1", "n3_m1", "summary"}:
        parser.error("Choose stages from squad,n1,n3_m1,summary")
    gpus = list(dict.fromkeys(gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()))
    if not gpus and stages - {"summary"}:
        parser.error("Specify at least one GPU")
    jobs, missing = build_jobs(args, stages)
    for item in missing:
        print(f"[UNAVAILABLE] {item}", flush=True)
    for tag, _, _ in jobs:
        print(f"[PENDING] {tag}", flush=True)
    print(f"[PLAN] {len(jobs)} GPU jobs; GPUs={gpus}; stages={sorted(stages)}", flush=True)
    if args.dry_run:
        return 0
    if any(tag.startswith("squad:") for tag, _, _ in jobs) and not SQUAD_DATA.is_file():
        subprocess.run([sys.executable, str(SQUAD), "--prepare-data", "--num-fewshot", "0"], cwd=ROOT, check=True)
    failed = run_jobs(jobs, gpus, args.no_vram_wait)
    if "summary" in stages:
        build_summary(args, missing, failed)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
