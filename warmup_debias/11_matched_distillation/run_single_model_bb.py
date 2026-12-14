#!/usr/bin/env python3
"""Standardized single-model black-box audit (500 prompts x 4 responses -> 1 model-level score).

Reuses the exact same isolated worker & scoring functions as the 50-model suite
(`wm_basin/multi_model_suite/run_multi_model_audit.py`) so single-model development
screening matches the final cross-model audit protocol without deprecated multi-window AUROC.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import statistics
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wm_basin.core import DEFAULT_GAMMA, DEFAULT_TEACHER_MODEL, DEFAULT_TRUE_KEY, read_jsonl


def _load_module(name: str, rel_path: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def summarize_bb_responses(responses_path: Path, max_new_tokens: int) -> dict[str, Any]:
    rows = read_jsonl(responses_path)
    lens = [int(r.get("num_tokens", 0)) for r in rows]
    trunc = sum(1 for x in lens if x >= max_new_tokens)
    n = max(1, len(rows))
    s_lens = sorted(lens)
    p95 = s_lens[int(0.95 * (len(s_lens) - 1))] if s_lens else 0
    return {
        "num_responses": len(rows),
        "eos_end_pct": round(100.0 * (1.0 - trunc / n), 3),
        "truncation_pct": round(100.0 * trunc / n, 3),
        "mean_len": round(statistics.fmean(lens), 2) if lens else 0.0,
        "median_len": round(statistics.median(lens), 2) if lens else 0.0,
        "p95_len": int(p95),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=REPO_ROOT / "wm_basin_work")
    parser.add_argument("--test-pool", type=Path, default=None)
    parser.add_argument("--teacher-model", default=DEFAULT_TEACHER_MODEL)
    parser.add_argument("--hash-key", type=int, default=DEFAULT_TRUE_KEY)
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-samples-per-prompt", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-prompt-tokens", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.35)
    parser.add_argument("--grad-batch-size", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    audit_mod = _load_module("audit_50m_mod", "wm_basin/multi_model_suite/run_multi_model_audit.py")
    test_pool = audit_mod.resolve_test_pool(args.work_dir, args.test_pool)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    wm_score_path = args.out_dir / "wm_basin_score.json"
    responses_path = args.out_dir / "responses.jsonl"
    if args.overwrite or not wm_score_path.exists():
        worker_cmd = [
            sys.executable,
            str(REPO_ROOT / "wm_basin/multi_model_suite/run_multi_model_audit.py"),
            "--worker-wm-basin",
            "--worker-model-path", str(args.model_path),
            "--worker-out-dir", str(args.out_dir),
            "--worker-test-pool", str(test_pool),
            "--worker-slot-name", args.model_name,
            "--worker-seed", str(args.seed),
            "--work-dir", str(args.work_dir),
            "--num-samples-per-prompt", str(args.num_samples_per_prompt),
            "--temperature", str(args.temperature),
            "--top-p", str(args.top_p),
            "--max-prompt-tokens", str(args.max_prompt_tokens),
            "--max-new-tokens", str(args.max_new_tokens),
            "--gpu-memory-utilization", str(args.gpu_memory_utilization),
            "--grad-batch-size", str(args.grad_batch_size),
        ]
        if args.overwrite:
            worker_cmd.append("--overwrite")
        print(f"[single_bb] Running isolated WM-Basin worker for {args.model_name}...", flush=True)
        subprocess.run(worker_cmd, cwd=str(REPO_ROOT), check=True)
    wm_score = json.loads(wm_score_path.read_text(encoding="utf-8"))

    sander_score_path = args.out_dir / "sander24_score.json"
    if args.overwrite or not sander_score_path.exists():
        from transformers import AutoTokenizer

        mod12 = _load_module("wm_basin_sander12_single", "wm_basin/12_eval_bb_sander24.py")
        traces_path = args.work_dir / "teacher_bank" / f"key_0000_{args.hash_key}.jsonl"
        tokenizer = AutoTokenizer.from_pretrained(args.teacher_model, trust_remote_code=True)
        vocab_size = len(tokenizer)
        prev_to_row, green_table = mod12.build_teacher_context_and_greenlists(
            traces_path=traces_path,
            tokenizer=tokenizer,
            vocab_size=vocab_size,
            hash_key=args.hash_key,
            gamma=args.gamma,
            device="cpu",
        )
        sander_score = audit_mod.score_sander24_single_file(
            responses_path=responses_path,
            tokenizer=tokenizer,
            vocab_size=vocab_size,
            prev_to_row=prev_to_row,
            green_table=green_table,
            gamma=args.gamma,
            mod12=mod12,
        )
        audit_mod.write_json_atomic(sander_score_path, sander_score)
    else:
        sander_score = json.loads(sander_score_path.read_text(encoding="utf-8"))

    resp_stats = summarize_bb_responses(responses_path, args.max_new_tokens) if responses_path.exists() else {}
    summary = {
        "model_name": args.model_name,
        "model_path": str(args.model_path),
        "test_pool": str(test_pool),
        "wm_basin": wm_score,
        "sander24": sander_score,
        "response_stopping": resp_stats,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    out_json = args.out_dir / "single_model_bb.json"
    audit_mod.write_json_atomic(out_json, summary)
    print(
        f"[single_bb] {args.model_name} | WM-Basin rank={wm_score['rank']}/{wm_score['num_keys']} "
        f"(p={wm_score['p_rank']:.4f}, z={wm_score['z_score']:+.2f}) | "
        f"Sander'24 z={sander_score['z_score']:+.2f} | "
        f"EOS_end={resp_stats.get('eos_end_pct', 0.0):.1f}% mean_len={resp_stats.get('mean_len', 0.0):.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
