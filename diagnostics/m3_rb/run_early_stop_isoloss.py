#!/usr/bin/env python3
"""Table 6 Causal Control: Watermark-SFT (Early-Stop, Iso-Loss).

Trains standard Watermark-SFT (01_vanilla_sft_ctrl, B=8, lr=1e-6, seed=42) at a
small grid of early-stop step budgets, measures exact held-out clean-response NLL
via diag_stratified_nll.py, selects the checkpoint closest to the target Iso-Loss
NLL (default 1.2629, matching finalized Ours M1+M2+M3), and runs the unified
eval_suite.py (WM-Basin, Sander'24, Open-Weight, Displacement, 2D/1D Basin Scan,
Dolly-500 quality + Pure KGW AUROC, and 4-Task lm-eval).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


def _run(cmd: list[str], env: dict[str, str]) -> None:
    print(f"[early_stop] RUN: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)


def _resolve_base_model(override: str | None) -> str:
    candidates = [override] if override else []
    candidates += [
        "/app/public_models/Qwen2.5-0.5B",
        "/shared/public_models/Qwen2.5-0.5B",
    ]
    for c in candidates:
        if c and Path(c).is_dir():
            return c
    return candidates[0]


def _free_weights(hf_dir: Path) -> None:
    for pat in ("*.safetensors", "pytorch_model*.bin"):
        for f in hf_dir.glob(pat):
            try:
                f.unlink()
            except OSError:
                pass


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate-steps", type=int, nargs="+", default=[300, 600, 900, 1200])
    p.add_argument("--target-nll", type=float, default=1.2629, help="Target clean-val NLL (RB_cross = 1.2629)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--micro-batch-size", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--model-path", type=str, default=None)
    p.add_argument(
        "--train-file",
        type=Path,
        default=REPO_ROOT / "data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet",
    )
    p.add_argument(
        "--ckpt-root",
        type=Path,
        default=REPO_ROOT / "checkpoints/m3_rb/early_stop_isoloss",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "diagnostics/results/m3_rb/early_stop_isoloss",
    )
    p.add_argument("--gpu-memory-utilization", type=float, default=0.50)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env["VLLM_USE_V1"] = "0"
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("HF_DATASETS_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")

    base_model = _resolve_base_model(args.model_path)
    args.ckpt_root.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. Train early-stop candidates
    cand_specs: list[tuple[int, str, Path]] = []
    for steps in sorted(set(args.candidate_steps)):
        name = f"vanilla_es_{steps}_s{args.seed}"
        run_dir = args.ckpt_root / name
        hf_dir = run_dir / "hf_model"
        cand_specs.append((steps, name, hf_dir))
        if (hf_dir / "config.json").is_file() and not args.overwrite:
            print(f"[early_stop] SKIP train {name} (exists)", flush=True)
            continue
        _run(
            [
                sys.executable,
                str(REPO_ROOT / "warmup_debias/01_vanilla_sft_ctrl/train.py"),
                "--model-path", base_model,
                "--train-file", str(args.train_file),
                "--output-dir", str(run_dir),
                "--epochs", "1",
                "--batch-size", str(args.batch_size),
                "--micro-batch-size", str(args.micro_batch_size),
                "--lr", str(args.lr),
                "--weight-decay", "0.01",
                "--grad-clip", "0.2",
                "--warmup-ratio", "0.03",
                "--lr-schedule", "constant",
                "--loss-agg", "global_token_mean",
                "--label-smoothing", "0.0",
                "--max-steps", str(steps),
                "--seed", str(args.seed),
            ],
            env,
        )

    # 2. Measure exact held-out clean-response NLL on all candidates
    nll_dir = args.out_dir / "nll_sweep"
    nll_json = nll_dir / "stratified_nll_results.json"
    if args.overwrite or not nll_json.is_file():
        model_kv = [f"{name}={hf_dir}" for _, name, hf_dir in cand_specs]
        _run(
            [
                sys.executable,
                str(REPO_ROOT / "warmup_debias/11_matched_distillation/diag_stratified_nll.py"),
                "--models", *model_kv,
                "--out-dir", str(nll_dir),
                "--strict",
            ],
            env,
        )

    nll_doc = json.loads(nll_json.read_text(encoding="utf-8"))
    rows = nll_doc.get("nll_results") or []
    by_name: dict[str, float] = {}
    for r in rows:
        m = r.get("model_name") or r.get("model") or r.get("name")
        ov = r.get("overall") if isinstance(r.get("overall"), dict) else {}
        v = ov.get("tok_full_nll") if "tok_full_nll" in ov else r.get("overall_nll")
        if m is not None and isinstance(v, (int, float)):
            by_name[str(m)] = float(v)
    if not by_name:
        raise RuntimeError(f"Could not parse overall.tok_full_nll from {nll_json}")

    print("[early_stop] Candidate Clean-Val NLL sweep:", flush=True)
    for steps, name, _ in cand_specs:
        v = by_name.get(name)
        print(f"  steps={steps:4d} ({name}): overall_nll={v:.4f} (diff={abs(v - args.target_nll):.4f})", flush=True)

    best_steps, best_name, best_hf = min(
        cand_specs,
        key=lambda item: abs(by_name[item[1]] - args.target_nll),
    )
    print(
        f"[early_stop] SELECTED Iso-Loss checkpoint: {best_name} "
        f"(steps={best_steps}, overall_nll={by_name[best_name]:.4f} vs target={args.target_nll:.4f})",
        flush=True,
    )

    # 3. Run full unified eval_suite.py on the selected Iso-Loss checkpoint
    eval_out = args.out_dir / "eval_suite"
    eval_cmd = [
        sys.executable,
        str(REPO_ROOT / "diagnostics/common/eval_suite.py"),
        "--model-name", best_name,
        "--model-path", str(best_hf),
        "--group", "table6_early_stop_isoloss",
        "--seed", str(args.seed),
        "--out-dir", str(eval_out),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--run-all-detectors",
        "--run-displacement",
        "--run-basin-scan",
        "--run-dolly-quality",
        "--run-lmeval",
        "--skip-ppl",
    ]
    if args.overwrite:
        eval_cmd.append("--overwrite")
    _run(eval_cmd, env)

    # 4. Free unchosen candidate weights to keep disk tidy
    for _, name, hf_dir in cand_specs:
        if name != best_name:
            _free_weights(hf_dir)

    eval_rec_path = eval_out / best_name / "eval_record.json"
    eval_rec: dict[str, Any] = json.loads(eval_rec_path.read_text(encoding="utf-8")) if eval_rec_path.is_file() else {}
    summary = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_nll": args.target_nll,
        "candidate_nlls": {name: by_name[name] for _, name, _ in cand_specs},
        "selected": {
            "steps": best_steps,
            "model_name": best_name,
            "model_path": str(best_hf),
            "overall_nll": by_name[best_name],
        },
        "eval_record_path": str(eval_rec_path),
        "eval_record": eval_rec,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_summary = args.out_dir / "EARLY_STOP_SUMMARY.json"
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[early_stop] DONE in {summary['elapsed_sec']}s -> {out_summary}", flush=True)


if __name__ == "__main__":
    main()
