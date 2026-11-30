#!/usr/bin/env python3
"""Unified evaluator for any warmup_debias HF checkpoint.

Runs two complementary evaluations:
  1. Dolly-500 generation + KGW z-score/p-value + ROUGE-L + Seq-Rep-3
     (reusing existing wm_test/generate_compare_score.py and evaluate_compare_metrics.py)
  2. Official WM-Basin 200-key x 100-window x 450-prompt black-box audit
     (reusing wm_basin/09_audit_multi_window.py)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from warmup_debias.common.train_utils import resolve_base_model


def run_cmd(cmd: list[str], env: dict[str, str] | None = None) -> int:
    print(f"\n[EvalRunner] Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env)
    return proc.returncode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp-name", type=str, required=True, help="Unique suspect/experiment name")
    parser.add_argument("--hf-model", type=str, required=True, help="Path to HF checkpoint directory")
    parser.add_argument("--eval-dir", type=str, required=True, help="Directory to store eval outputs")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--delta", type=float, default=6.0)
    parser.add_argument("--skip-dolly", action="store_true")
    parser.add_argument("--skip-wm-basin", action="store_true")
    parser.add_argument("--skip-ppl", action="store_true", help="Skip Llama-3-8B PPL if model path differs")
    parser.add_argument("--base-model", type=str, default=None)
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)
    base_model = resolve_base_model(args.base_model)

    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env["VLLM_USE_V1"] = "0"

    status: dict[str, object] = {
        "exp_name": args.exp_name,
        "hf_model": str(args.hf_model),
        "dolly_rc": None,
        "metrics_rc": None,
        "wm_basin_rc": None,
    }

    # 1. Dolly-500 generation + KGW scoring + ROUGE-L / Seq-Rep-3
    if not args.skip_dolly:
        student_jsonl = eval_dir / f"{args.exp_name}_dolly_test.jsonl"
        base_jsonl = REPO_ROOT / "wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.jsonl"
        if not base_jsonl.exists():
            base_jsonl = eval_dir / "base_dolly_test.jsonl"

        gen_cmd = [
            sys.executable,
            str(REPO_ROOT / "wm_test/generate_compare_score.py"),
            "--student-model", str(args.hf_model),
            "--base-model", base_model,
            "--student-output", str(student_jsonl),
            "--base-output", str(base_jsonl),
            "--gamma", str(args.gamma),
            "--delta", str(args.delta),
            "--gpu-memory-utilization", str(min(args.gpu_memory_utilization, 0.50)),
            "--overwrite",
        ]
        status["dolly_rc"] = run_cmd(gen_cmd, env=env)

        if status["dolly_rc"] == 0 and student_jsonl.exists():
            report_md = eval_dir / f"{args.exp_name}_dolly_report.md"
            eval_cmd = [
                sys.executable,
                str(REPO_ROOT / "wm_test/evaluate_compare_metrics.py"),
                "--kgw-file", str(student_jsonl),
                "--clean-file", str(base_jsonl),
                "--output", str(report_md),
            ]
            if args.skip_ppl:
                eval_cmd.append("--no-ppl")
            status["metrics_rc"] = run_cmd(eval_cmd, env=env)

    # 2. Official WM-Basin 200-key x 100-window x 450-prompt black-box audit
    if not args.skip_wm_basin:
        wm_cmd = [
            sys.executable,
            str(REPO_ROOT / "wm_basin/09_audit_multi_window.py"),
            "--work-dir", "wm_basin_work",
            "--windows-dir", "wm_basin_work/pools/audit_windows_100x450",
            "--suspects-subdir", "suspects_mw100",
            "--suspect-name", args.exp_name,
            "--suspect-model", str(args.hf_model),
            "--gpu-memory-utilization", str(args.gpu_memory_utilization),
            "--batch-size", "6",
            "--gen-chunk-windows", "10",
        ]
        status["wm_basin_rc"] = run_cmd(wm_cmd, env=env)

    with (eval_dir / "eval_status.json").open("w", encoding="utf-8") as f:
        json.dump(status, f, indent=2)
    print(f"[EvalRunner] Done {args.exp_name}: {status}", flush=True)


if __name__ == "__main__":
    main()
