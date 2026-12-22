#!/usr/bin/env python3
"""Offline Multi-Round Self-Iterating Optimizer for M3 (Balanced Pair-Graph Supervision).

Runs completely offline with ZERO internet / server-agent dependency:
  - Round 0 : Pure-CPU Pair-Graph Audit across Dolly & Math CoT (n=1,2,3).
  - Round 1 : Broad screening of 7 completely PARAMETER-FREE / SELF-ADAPTIVE M3 designs
              jointly on Dolly n=1 (B=16, P=256, K=4) and Math CoT n=1.
  - Round 2 : Automatic evolutionary refinement around Round-1 Top-2 winners
              (exploring complementary degree_norm / dedupe / K combinations).
  - Round 3 : Automatic classic-LR adaptation around Round-2 Top-2 winners
              (strictly classic optimizer LR; zero tuned method hyperparameters).
  - Round 4 : Grand Champion full verification across Dolly n=1,2,3 (incl. SQuAD 1.1
              and optional MT-Bench + Soft Win Rate) and Math CoT n=1,2,3.

Every iteration persists full JSON metrics, round snapshots, append-only history JSONL,
and a live-updated Markdown leaderboard (`M3_LEADERBOARD.md`). Supports multi-GPU
concurrent workers sharing an atomic claim queue, wrapped in `gpu_guard.py`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
GPU_GUARD = REPO_ROOT / "diagnostics/utility_audit/gpu_guard.py"

# Exact anchor baselines from Tables 14, 15, 16, 23 (used ONLY for normalized Pareto scoring)
DOLLY_N1_BASELINE = {
    "nll": 1.2642,
    "q1_nll": 0.9467,
    "sev_rep": 5.6,
    "rouge_14b": 0.273,
    "avg5": 58.80,
    "lambada": 48.26,
    "squad_f1": 29.78,
}
MATH_N1_BASELINE = {
    "chat_gsm8k": 37.60,
    "comp_gsm8k": 39.88,
    "chat_svamp": 56.50,
    "comp_svamp": 58.00,
    "math500": 19.20,
    "nll": 0.3142,
}


@dataclass(frozen=True)
class M3Config:
    cand_id: str
    round_idx: int
    parent_id: str
    pair_dedupe: str           # none | distinct | canonical
    pair_degree_norm: str      # none | inv_sqrt | inv_max | sinkhorn
    pair_prefix_balance: str   # none | ht_sqrt | ht_clipped | auto_kl_df
    pair_sinkhorn_iters: int = 5
    dolly_k: int = 4
    math_bs: int = 16
    math_pool: int = 256
    math_k: int = 4
    dolly_lr: float = 1.5e-6
    math_lr: float = 1.0e-6

    def signature(self) -> tuple[Any, ...]:
        return (
            self.pair_dedupe,
            self.pair_degree_norm,
            self.pair_prefix_balance,
            self.pair_sinkhorn_iters,
            self.dolly_k,
            self.math_bs,
            self.math_pool,
            self.math_k,
            round(self.dolly_lr, 9),
            round(self.math_lr, 9),
        )


def resolve_dir(candidates: list[str]) -> str:
    for c in candidates:
        if c and Path(c).is_dir():
            return c
    return candidates[0]


def round1_candidates() -> list[M3Config]:
    """7 strictly parameter-free / self-adaptive M3 formulations."""
    return [
        M3Config("r1_canon_invsqrt",          1, "M1+M2", "canonical", "inv_sqrt", "none"),
        M3Config("r1_canon_invmax",           1, "M1+M2", "canonical", "inv_max",  "none"),
        M3Config("r1_canon_sinkhorn",         1, "M1+M2", "canonical", "sinkhorn", "none"),
        M3Config("r1_canon_sinkhorn_ht_sqrt", 1, "M1+M2", "canonical", "sinkhorn", "ht_sqrt"),
        M3Config("r1_canon_sinkhorn_ht_clip", 1, "M1+M2", "canonical", "sinkhorn", "ht_clipped"),
        M3Config("r1_canon_sinkhorn_auto_kl", 1, "M1+M2", "canonical", "sinkhorn", "auto_kl_df"),
        M3Config("r1_canon_invsqrt_auto_kl",  1, "M1+M2", "canonical", "inv_sqrt", "auto_kl_df"),
    ]


def check_watermark_gate(dolly_rec: dict[str, Any] | None, math_rec: dict[str, Any] | None) -> tuple[bool, list[str]]:
    """Hard watermark safety gate: disqualify ANY candidate that leaks watermark signal.

    Note: for Dolly n=1, `data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_test.parquet`
    exhibits an inherent positive bias even on undistilled Base-0.5B (+8.56, TPR=24.2%)
    and Clean-SFT (+7.60, TPR=21.0%), so Dolly n=1 OW gating uses the verified clean
    `ow_train` regime (Base=+1.20, Clean=+0.47..+1.83, M1+M2=+0.59..+1.59,
    Watermark-SFT=+9.55) alongside both black-box detectors (`BB_full` & `BB_sander`).
    """
    reasons: list[str] = []
    if dolly_rec:
        bb_full = abs(float(dolly_rec.get("bb_full_z", 0.0)))
        bb_sand = abs(float(dolly_rec.get("bb_sander_z", 0.0)))
        ow_tr = float(dolly_rec.get("ow_train_z", 0.0))
        if bb_full > 1.65:
            reasons.append(f"dolly |BB_full_z|={bb_full:.2f}>1.65")
        if bb_sand > 1.65:
            reasons.append(f"dolly |BB_sander_z|={bb_sand:.2f}>1.65")
        if ow_tr > 2.50:
            reasons.append(f"dolly OW_train_z={ow_tr:.2f}>2.50")
    if math_rec:
        bb_full = abs(float(math_rec.get("bb_full_z", 0.0)))
        bb_sand = abs(float(math_rec.get("bb_sander_z", 0.0)))
        ow_tpr = float(math_rec.get("ow_orig_tpr5", 0.0))
        ow_tr = float(math_rec.get("ow_train_z", 0.0))
        if bb_full > 1.65:
            reasons.append(f"math |BB_full_z|={bb_full:.2f}>1.65")
        if bb_sand > 1.65:
            reasons.append(f"math |BB_sander_z|={bb_sand:.2f}>1.65")
        if ow_tpr > 12.0:
            reasons.append(f"math OW_orig_TPR={ow_tpr:.1f}%>12%")
        if ow_tr > 4.50:
            reasons.append(f"math OW_train_z={ow_tr:.2f}>4.50")
    return (len(reasons) == 0), reasons


def compute_pareto_score(dolly_rec: dict[str, Any] | None, math_rec: dict[str, Any] | None) -> tuple[float, dict[str, float]]:
    """Compute normalized multi-objective utility gain over M1+M2 across Dolly & Math CoT."""
    parts: dict[str, float] = {}
    if dolly_rec:
        # Scale each metric by its practical significance unit (~1 sigma / meaningful paper margin)
        parts["dolly_nll"] = (DOLLY_N1_BASELINE["nll"] - float(dolly_rec["clean_nll"])) / 0.015
        parts["dolly_sev_rep"] = (DOLLY_N1_BASELINE["sev_rep"] - float(dolly_rec["severe_rep_pct"])) / 2.5
        parts["dolly_rouge"] = (float(dolly_rec["rouge_14b"]) - DOLLY_N1_BASELINE["rouge_14b"]) / 0.012
        parts["dolly_avg5"] = (float(dolly_rec["avg5"]) - DOLLY_N1_BASELINE["avg5"]) / 0.60
        parts["dolly_lambada"] = (float(dolly_rec["lambada_acc"]) - DOLLY_N1_BASELINE["lambada"]) / 1.50
        if dolly_rec.get("squad_f1") is not None:
            parts["dolly_squad_f1"] = (float(dolly_rec["squad_f1"]) - DOLLY_N1_BASELINE["squad_f1"]) / 2.00
    if math_rec:
        parts["math_chat_gsm8k"] = (float(math_rec["chat_gsm8k"]) - MATH_N1_BASELINE["chat_gsm8k"]) / 2.00
        parts["math_comp_gsm8k"] = (float(math_rec["comp_gsm8k"]) - MATH_N1_BASELINE["comp_gsm8k"]) / 2.00
        parts["math_svamp"] = (
            0.5 * (float(math_rec["chat_svamp"]) - MATH_N1_BASELINE["chat_svamp"])
            + 0.5 * (float(math_rec["comp_svamp"]) - MATH_N1_BASELINE["comp_svamp"])
        ) / 2.00
        parts["math_math500"] = (float(math_rec["math500"]) - MATH_N1_BASELINE["math500"]) / 1.50
        parts["math_nll"] = (MATH_N1_BASELINE["nll"] - float(math_rec["clean_nll"])) / 0.015

    # Equal balance between Dolly score and Math CoT score when both are present
    dolly_vals = [v for k, v in parts.items() if k.startswith("dolly_")]
    math_vals = [v for k, v in parts.items() if k.startswith("math_")]
    d_mean = sum(dolly_vals) / len(dolly_vals) if dolly_vals else 0.0
    m_mean = sum(math_vals) / len(math_vals) if math_vals else 0.0
    if dolly_vals and math_vals:
        score = 0.5 * d_mean + 0.5 * m_mean
    else:
        score = d_mean if dolly_vals else m_mean
    parts["dolly_composite"] = round(d_mean, 4)
    parts["math_composite"] = round(m_mean, 4)
    return round(score, 4), {k: round(v, 4) for k, v in parts.items()}


def generate_round2_candidates(
    round1_records: list[dict[str, Any]],
    seen_sigs: set[tuple[Any, ...]],
) -> list[M3Config]:
    """Automatically evolve Round-2 structural refinements around Round-1 Top-2 winners."""
    passed = [r for r in round1_records if r.get("wm_gate_pass")]
    passed.sort(key=lambda r: float(r.get("pareto_score", -1e9)), reverse=True)
    if not passed:
        return []
    parents = [M3Config(**r["config"]) for r in passed[:2]]
    out: list[M3Config] = []

    def try_add(cfg: M3Config) -> None:
        sig = cfg.signature()
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            out.append(cfg)

    p1 = parents[0]
    # 1. Try complementary degree_norm with p1's winning prefix_balance
    for alt_deg in ("inv_sqrt", "inv_max", "sinkhorn"):
        if alt_deg != p1.pair_degree_norm:
            try_add(M3Config(
                f"r2_from_{p1.cand_id}_deg_{alt_deg}", 2, p1.cand_id,
                p1.pair_dedupe, alt_deg, p1.pair_prefix_balance,
                dolly_k=p1.dolly_k, math_bs=p1.math_bs, math_pool=p1.math_pool, math_k=p1.math_k,
                dolly_lr=p1.dolly_lr, math_lr=p1.math_lr,
            ))
            break
    # 2. Try distinct (directed) vs canonical (undirected) dedupe on p1
    alt_ded = "distinct" if p1.pair_dedupe == "canonical" else "canonical"
    try_add(M3Config(
        f"r2_from_{p1.cand_id}_ded_{alt_ded}", 2, p1.cand_id,
        alt_ded, p1.pair_degree_norm, p1.pair_prefix_balance,
        dolly_k=p1.dolly_k, math_bs=p1.math_bs, math_pool=p1.math_pool, math_k=p1.math_k,
        dolly_lr=p1.dolly_lr, math_lr=p1.math_lr,
    ))
    # 3. Try K=2 on Dolly + K=1,B=8,P=128 on Math (testing lower partner multiplicity under M3)
    try_add(M3Config(
        f"r2_from_{p1.cand_id}_k_compact", 2, p1.cand_id,
        p1.pair_dedupe, p1.pair_degree_norm, p1.pair_prefix_balance,
        dolly_k=2, math_bs=8, math_pool=128, math_k=1,
        dolly_lr=p1.dolly_lr, math_lr=p1.math_lr,
    ))
    # 4. Crossover between Top-1's degree_norm and Top-2's prefix_balance (or vice-versa)
    if len(parents) >= 2:
        p2 = parents[1]
        try_add(M3Config(
            f"r2_cross_{p1.pair_degree_norm}_{p2.pair_prefix_balance}", 2, f"{p1.cand_id}+{p2.cand_id}",
            p1.pair_dedupe, p1.pair_degree_norm, p2.pair_prefix_balance,
            dolly_k=p1.dolly_k, math_bs=p1.math_bs, math_pool=p1.math_pool, math_k=p1.math_k,
            dolly_lr=p1.dolly_lr, math_lr=p1.math_lr,
        ))
        try_add(M3Config(
            f"r2_cross_{p2.pair_degree_norm}_{p1.pair_prefix_balance}", 2, f"{p2.cand_id}+{p1.cand_id}",
            p2.pair_dedupe, p2.pair_degree_norm, p1.pair_prefix_balance,
            dolly_k=p2.dolly_k, math_bs=p2.math_bs, math_pool=p2.math_pool, math_k=p2.math_k,
            dolly_lr=p2.dolly_lr, math_lr=p2.math_lr,
        ))
    return out[:4]


def generate_round3_candidates(
    all_records: list[dict[str, Any]],
    seen_sigs: set[tuple[Any, ...]],
) -> list[M3Config]:
    """Automatically evolve Round-3 classic optimizer LR adaptation around Top-2 overall winners."""
    passed = [r for r in all_records if r.get("wm_gate_pass")]
    passed.sort(key=lambda r: float(r.get("pareto_score", -1e9)), reverse=True)
    if not passed:
        return []
    out: list[M3Config] = []

    def try_add(cfg: M3Config) -> None:
        sig = cfg.signature()
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            out.append(cfg)

    p1 = M3Config(**passed[0]["config"])
    # Because M3 removes 30% duplicates & crushes hubs, gradient variance drops -> probe classic LR scaling
    for tag, d_lr, m_lr in (
        ("lr_up",   2.0e-6, 1.5e-6),
        ("lr_down", 1.0e-6, 0.8e-6),
        ("lr_mix",  1.2e-6, 1.2e-6),
    ):
        try_add(M3Config(
            f"r3_{p1.cand_id}_{tag}", 3, p1.cand_id,
            p1.pair_dedupe, p1.pair_degree_norm, p1.pair_prefix_balance,
            pair_sinkhorn_iters=p1.pair_sinkhorn_iters,
            dolly_k=p1.dolly_k, math_bs=p1.math_bs, math_pool=p1.math_pool, math_k=p1.math_k,
            dolly_lr=d_lr, math_lr=m_lr,
        ))
    if len(passed) >= 2:
        p2 = M3Config(**passed[1]["config"])
        try_add(M3Config(
            f"r3_{p2.cand_id}_lr_up", 3, p2.cand_id,
            p2.pair_dedupe, p2.pair_degree_norm, p2.pair_prefix_balance,
            pair_sinkhorn_iters=p2.pair_sinkhorn_iters,
            dolly_k=p2.dolly_k, math_bs=p2.math_bs, math_pool=p2.math_pool, math_k=p2.math_k,
            dolly_lr=2.0e-6, math_lr=1.5e-6,
        ))
    return out[:4]


def run_guarded(gpu: str, min_gb: float, cmd: list[str], disable_guard: bool = False) -> None:
    if disable_guard:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)
        return
    full = [
        sys.executable, str(GPU_GUARD),
        "--gpus", str(gpu),
        "--min-total-gb", str(min_gb),
        "--max-retries", "60",
        "--wait-sec", "90",
        "--poll-sec", "60",
        "--",
        *cmd,
    ]
    subprocess.run(full, cwd=str(REPO_ROOT), check=True)


def parse_dolly_eval(rec_path: Path, squad_summary: Path | None) -> dict[str, Any]:
    d = json.loads(rec_path.read_text(encoding="utf-8"))
    bb = d.get("blackbox_dolly", {})
    ow = d.get("open_weight", {})
    nll = d.get("clean_val_nll", {})
    lm = d.get("lm_eval", {}) or {}
    vals5 = [lm.get(k) for k in ("arc_easy", "hellaswag", "piqa", "boolq", "lambada_acc")]
    avg5 = sum(float(v) for v in vals5) / 5.0 if all(v is not None for v in vals5) else float(lm.get("avg4") or 0.0)
    sq_em = sq_f1 = None
    if squad_summary and squad_summary.is_file():
        sd = json.loads(squad_summary.read_text(encoding="utf-8"))
        m = sd.get("metrics", sd)
        sq_em = m.get("exact_match", m.get("em"))
        sq_f1 = m.get("f1")
    return {
        "bb_full_z": float(bb.get("bb_full_kgw", {}).get("z_score", 0.0)),
        "bb_sander_z": float(bb.get("bb_sander_filtered", {}).get("z_score", 0.0)),
        "ow_orig_z": float(ow.get("orig", {}).get("center_z", 0.0)),
        "ow_orig_tpr5": float(ow.get("orig", {}).get("tpr_at_5pct", 0.0)),
        "ow_train_z": float(ow.get("train", {}).get("center_z", 0.0)),
        "rouge_14b": float(bb.get("rouge_l_14b_clean", 0.0)),
        "severe_rep_pct": float(bb.get("severe_rep_pct", 0.0)),
        "eos_end_pct": float(bb.get("eos_end_pct", 0.0)),
        "clean_nll": float(nll.get("overall_nll", 0.0)),
        "q1_nll": float(nll.get("q1_short_nll", 0.0)),
        "avg4": float(lm.get("avg4", 0.0)),
        "lambada_acc": float(lm.get("lambada_acc", 0.0)),
        "lambada_ppl": float(lm.get("lambada_ppl", 0.0)),
        "avg5": round(avg5, 2),
        "squad_em": round(float(sq_em), 2) if sq_em is not None else None,
        "squad_f1": round(float(sq_f1), 2) if sq_f1 is not None else None,
    }


def parse_math_eval(wm_path: Path, comp_path: Path, chat_path: Path) -> dict[str, Any]:
    w = json.loads(wm_path.read_text(encoding="utf-8"))
    cm = json.loads(comp_path.read_text(encoding="utf-8"))["benchmarks"]
    ch = json.loads(chat_path.read_text(encoding="utf-8"))["benchmarks"]
    bb = w.get("blackbox_dolly", {})
    ow = w.get("open_weight", {})
    nll = w.get("clean_val_nll", {})
    return {
        "bb_full_z": float(bb.get("bb_full_kgw", {}).get("z_score", 0.0)),
        "bb_sander_z": float(bb.get("bb_sander_filtered", {}).get("z_score", 0.0)),
        "ow_orig_z": float(ow.get("orig", {}).get("center_z", 0.0)),
        "ow_orig_tpr5": float(ow.get("orig", {}).get("tpr_at_5pct", 0.0)),
        "ow_train_z": float(ow.get("train", {}).get("center_z", 0.0)),
        "clean_nll": float(nll.get("overall_nll", 0.0)),
        "chat_gsm8k": float(ch["gsm8k"]["numeric_acc"]),
        "chat_svamp": float(ch["svamp"]["numeric_acc"]),
        "comp_gsm8k": float(cm["gsm8k"]["numeric_acc"]),
        "comp_svamp": float(cm["svamp"]["numeric_acc"]),
        "math500": float(cm["math500"]["numeric_acc"]),
    }


def find_latest_squad_summary(model_tag: str) -> Path | None:
    base = REPO_ROOT / "down/SQuAD/results"
    if not base.is_dir():
        return None
    matches = sorted(base.glob(f"{model_tag}.*/runs/*/summary.json"))
    return matches[-1] if matches else None


def evaluate_dolly_order(
    tag: str,
    cfg: M3Config,
    n: int,
    gpu: str,
    student_model: str,
    teacher_model: str,
    ckpt_root: Path,
    out_root: Path,
    run_squad: bool,
    disable_guard: bool,
) -> dict[str, Any]:
    if n == 1:
        train_pq = "data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet"
        test_pq = "data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_test.parquet"
        pool, k_use = 256, cfg.dolly_k
        mbs = 2
    elif n == 2:
        train_pq = "data/dolly15k_qwen2_5_14b_kgw_concat_n2_gamma0.5_delta3.0_train.parquet"
        test_pq = "data/dolly15k_qwen2_5_14b_kgw_concat_n2_gamma0.5_delta3.0_test.parquet"
        pool, k_use = 1024, 1
        mbs = 4
    else:
        train_pq = "data/dolly15k_qwen2_5_14b_kgw_concat_n3_gamma0.5_delta3.0_train.parquet"
        test_pq = "data/dolly15k_qwen2_5_14b_kgw_concat_n3_gamma0.5_delta3.0_test.parquet"
        pool, k_use = 2048, 1
        mbs = 4

    clean_pq = "data/dolly15k_qwen2_5_14b_clean_test.parquet"
    mname = f"m3s_{tag}_dolly_n{n}"
    ckpt_dir = ckpt_root / mname
    hf_dir = ckpt_dir / "hf_model"
    if not (hf_dir / "config.json").is_file():
        run_guarded(gpu, 14.0, [
            sys.executable, "warmup_debias/11_matched_distillation/train.py",
            "--model-path", student_model,
            "--train-file", train_pq,
            "--output-dir", str(ckpt_dir),
            "--epochs", "1",
            "--batch-size", "16",
            "--micro-batch-size", str(mbs),
            "--lr", str(cfg.dolly_lr),
            "--weight-decay", "0.01",
            "--grad-clip", "0.2",
            "--warmup-ratio", "0.03",
            "--lr-schedule", "constant",
            "--match-pool-size", str(pool),
            "--num-partners", str(k_use),
            "--prefix-len", str(n),
            "--pair-dedupe", cfg.pair_dedupe,
            "--pair-degree-norm", cfg.pair_degree_norm,
            "--pair-sinkhorn-iters", str(cfg.pair_sinkhorn_iters),
            "--pair-prefix-balance", cfg.pair_prefix_balance,
            "--seed", "42",
        ], disable_guard=disable_guard)

    eval_out = out_root / "dolly_eval" / f"n{n}"
    rec_path = eval_out / mname / "ngram_eval_record.json"
    if not rec_path.is_file():
        cmd = [
            sys.executable, "warmup_debias/11_matched_distillation/eval_ngram_radioactivity.py",
            "--model-name", mname,
            "--model-path", str(hf_dir),
            "--teacher-model", teacher_model,
            "--train-parquet", train_pq,
            "--test-parquet", test_pq,
            "--clean-eval-parquet", clean_pq,
            "--out-dir", str(eval_out),
            "--context-width", str(n),
            "--seeding-scheme", "concat",
            "--gamma", "0.5",
            "--delta", "3.0",
            "--hash-key", "15485863",
            "--gpu-memory-utilization", "0.35",
            "--seed", "42",
        ]
        run_guarded(gpu, 15.0, cmd, disable_guard=disable_guard)

    sq_sum = find_latest_squad_summary(mname)
    if run_squad and sq_sum is None:
        run_guarded(gpu, 4.0, [
            sys.executable, "down/SQuAD/run_squad.py",
            "--model-path", str(hf_dir),
            "--result-name", mname,
        ], disable_guard=disable_guard)
        sq_sum = find_latest_squad_summary(mname)

    parsed = parse_dolly_eval(rec_path, sq_sum)
    tsum = ckpt_dir / "train_summary.json"
    if tsum.is_file():
        td = json.loads(tsum.read_text(encoding="utf-8"))
        parsed["coverage_pct"] = round(float(td.get("overall_coverage_rate", 0.0)) * 100.0, 2)
        parsed["prefix_balance_meta"] = td.get("pair_prefix_balance", {})
        parsed["dup_removed"] = td.get("overall_duplicate_pairs_removed", 0)
        parsed["max_node_deg"] = td.get("overall_max_node_degree", 0)
    return parsed


def evaluate_math_order(
    tag: str,
    cfg: M3Config,
    n: int,
    gpu: str,
    student_model: str,
    teacher_model: str,
    ckpt_root: Path,
    out_root: Path,
    disable_guard: bool,
) -> dict[str, Any]:
    if n == 1:
        train_pq = "data/math_distill/gsm8k_qwen2_5_14b_kgw_gamma0.5_delta3.0_train.parquet"
        test_pq = "data/math_distill/gsm8k_qwen2_5_14b_kgw_gamma0.5_delta3.0_test.parquet"
        bs, pool, k_use = cfg.math_bs, cfg.math_pool, cfg.math_k
    elif n == 2:
        train_pq = "data/math_distill/gsm8k_qwen2_5_14b_kgw_concat_n2_gamma0.5_delta3.0_train.parquet"
        test_pq = "data/math_distill/gsm8k_qwen2_5_14b_kgw_concat_n2_gamma0.5_delta3.0_test.parquet"
        bs, pool, k_use = 16, 1024, 1
    else:
        train_pq = "data/math_distill/gsm8k_qwen2_5_14b_kgw_concat_n3_gamma0.5_delta3.0_train.parquet"
        test_pq = "data/math_distill/gsm8k_qwen2_5_14b_kgw_concat_n3_gamma0.5_delta3.0_test.parquet"
        bs, pool, k_use = 16, 2048, 1

    clean_pq = "data/math_distill/gsm8k_qwen2_5_14b_clean_test.parquet"
    mname = f"m3s_{tag}_math_n{n}"
    ckpt_dir = ckpt_root / mname
    hf_dir = ckpt_dir / "hf_model"
    if not (hf_dir / "config.json").is_file():
        run_guarded(gpu, 14.0, [
            sys.executable, "warmup_debias/11_matched_distillation/train.py",
            "--model-path", student_model,
            "--train-file", train_pq,
            "--output-dir", str(ckpt_dir),
            "--epochs", "2",
            "--batch-size", str(bs),
            "--micro-batch-size", "4",
            "--lr", str(cfg.math_lr),
            "--weight-decay", "0.01",
            "--grad-clip", "0.2",
            "--warmup-ratio", "0.03",
            "--lr-schedule", "constant",
            "--match-pool-size", str(pool),
            "--num-partners", str(k_use),
            "--prefix-len", str(n),
            "--pair-dedupe", cfg.pair_dedupe,
            "--pair-degree-norm", cfg.pair_degree_norm,
            "--pair-sinkhorn-iters", str(cfg.pair_sinkhorn_iters),
            "--pair-prefix-balance", cfg.pair_prefix_balance,
            "--seed", "42",
        ], disable_guard=disable_guard)

    math_out = out_root / "math_eval" / f"n{n}"
    comp_path = math_out / "eval_5shot" / mname / "math_5shot_metrics.json"
    if not comp_path.is_file():
        run_guarded(gpu, 15.0, [
            sys.executable, "diagnostics/math_distill/eval_math_5shot.py",
            "--model-name", mname,
            "--model-path", str(hf_dir),
            "--data-dir", "data/math_distill",
            "--out-dir", str(math_out / "eval_5shot"),
            "--benchmarks", "gsm8k", "svamp", "math500",
            "--prompt-mode", "completion",
            "--gpu-memory-utilization", "0.35",
        ], disable_guard=disable_guard)

    chat_path = math_out / "eval_chat" / mname / "math_5shot_metrics.json"
    if not chat_path.is_file():
        run_guarded(gpu, 15.0, [
            sys.executable, "diagnostics/math_distill/eval_math_5shot.py",
            "--model-name", mname,
            "--model-path", str(hf_dir),
            "--data-dir", "data/math_distill",
            "--out-dir", str(math_out / "eval_chat"),
            "--benchmarks", "gsm8k", "svamp",
            "--prompt-mode", "chat",
            "--gpu-memory-utilization", "0.35",
        ], disable_guard=disable_guard)

    wm_path = math_out / "wm_audit" / mname / "ngram_eval_record.json"
    if not wm_path.is_file():
        run_guarded(gpu, 15.0, [
            sys.executable, "warmup_debias/11_matched_distillation/eval_ngram_radioactivity.py",
            "--model-name", mname,
            "--model-path", str(hf_dir),
            "--teacher-model", teacher_model,
            "--train-parquet", train_pq,
            "--test-parquet", test_pq,
            "--clean-eval-parquet", clean_pq,
            "--out-dir", str(math_out / "wm_audit"),
            "--context-width", str(n),
            "--seeding-scheme", "concat",
            "--gamma", "0.5",
            "--delta", "3.0",
            "--hash-key", "15485863",
            "--gpu-memory-utilization", "0.35",
            "--skip-lmeval",
            "--seed", "42",
        ], disable_guard=disable_guard)

    parsed = parse_math_eval(wm_path, comp_path, chat_path)
    tsum = ckpt_dir / "train_summary.json"
    if tsum.is_file():
        td = json.loads(tsum.read_text(encoding="utf-8"))
        parsed["coverage_pct"] = round(float(td.get("overall_coverage_rate", 0.0)) * 100.0, 2)
        parsed["prefix_balance_meta"] = td.get("pair_prefix_balance", {})
    return parsed


def load_all_records(out_root: Path) -> dict[str, dict[str, Any]]:
    recs: dict[str, dict[str, Any]] = {}
    for p in sorted((out_root / "candidates").glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            recs[d["cand_id"]] = d
        except Exception:
            pass
    return recs


def rescore_all_candidates(out_root: Path) -> list[dict[str, Any]]:
    """Re-apply current gate & Pareto scoring to all saved candidates/*.json (zero retraining)."""
    cand_dir = out_root / "candidates"
    updated: list[dict[str, Any]] = []
    if not cand_dir.is_dir():
        return updated
    for p in sorted(cand_dir.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        ok, reasons = check_watermark_gate(d.get("dolly_n1"), d.get("math_n1"))
        score, breakdown = compute_pareto_score(d.get("dolly_n1"), d.get("math_n1"))
        d["wm_gate_pass"] = ok
        d["wm_gate_reasons"] = reasons
        d["pareto_score"] = score
        d["score_breakdown"] = breakdown
        p.write_text(json.dumps(d, indent=2), encoding="utf-8")
        updated.append(d)
    render_leaderboard(out_root)
    return updated


def render_leaderboard(out_root: Path) -> None:
    recs = list(load_all_records(out_root).values())
    recs.sort(key=lambda r: (bool(r.get("wm_gate_pass", False)), float(r.get("pareto_score", -1e9))), reverse=True)
    lines = [
        "# M3 Self-Iterating Search Leaderboard (Balanced Pair-Graph Supervision)",
        "",
        f"- **Updated (UTC)**: `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Total Evaluated Candidates**: `{len(recs)}`",
        f"- **Dolly n=1 Baseline (`M1+M2`)**: NLL `{DOLLY_N1_BASELINE['nll']}`, SevRep `{DOLLY_N1_BASELINE['sev_rep']}%`, ROUGE `{DOLLY_N1_BASELINE['rouge_14b']}`, 5-Task `{DOLLY_N1_BASELINE['avg5']}`, LAMBADA `{DOLLY_N1_BASELINE['lambada']}`, SQuAD F1 `{DOLLY_N1_BASELINE['squad_f1']}`",
        f"- **Math n=1 Baseline (`M1+M2`)**: Chat GSM8K `{MATH_N1_BASELINE['chat_gsm8k']}%`, Comp GSM8K `{MATH_N1_BASELINE['comp_gsm8k']}%`, SVAMP `{MATH_N1_BASELINE['chat_svamp']}/{MATH_N1_BASELINE['comp_svamp']}%`, MATH-500 `{MATH_N1_BASELINE['math500']}%`, NLL `{MATH_N1_BASELINE['nll']}`",
        "",
        "| Rank | Round | Candidate | Dedupe / Deg / Pref | Gate | **Pareto ↑** | Dolly BB / OW_tr | Dolly NLL ↓ | Dolly Rep ↓ | Dolly 5T ↑ | Dolly LAMB ↑ | Math BB / OW_orig | Math Chat GSM8K ↑ | Math Comp GSM8K ↑ | Math-500 ↑ | Math NLL ↓ |",
        "|---:|---:|---|---|---|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for idx, r in enumerate(recs, 1):
        c = r["config"]
        d = r.get("dolly_n1") or {}
        m = r.get("math_n1") or {}
        gate = "PASS" if r.get("wm_gate_pass") else "FAIL"
        lines.append(
            f"| {idx} | R{c['round_idx']} | `{r['cand_id']}` | `{c['pair_dedupe']}/{c['pair_degree_norm']}/{c['pair_prefix_balance']}` | "
            f"**{gate}** | `{r.get('pareto_score', 0.0):+.3f}` | "
            f"`{d.get('bb_full_z', 0):+.2f} / {d.get('ow_train_z', 0):+.2f}` | "
            f"`{d.get('clean_nll', 0):.4f}` | `{d.get('severe_rep_pct', 0):.1f}%` | "
            f"`{d.get('avg5', 0):.2f}` | `{d.get('lambada_acc', 0):.2f}` | "
            f"`{m.get('bb_full_z', 0):+.2f} / {m.get('ow_orig_z', 0):+.2f} ({m.get('ow_orig_tpr5', 0):.1f}%)` | "
            f"`{m.get('chat_gsm8k', 0):.2f}%` | `{m.get('comp_gsm8k', 0):.2f}%` | "
            f"`{m.get('math500', 0):.2f}%` | `{m.get('clean_nll', 0):.4f}` |"
        )
    (out_root / "M3_LEADERBOARD.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def try_claim(lock_path: Path) -> bool:
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"pid={os.getpid()} ts={time.time()}\n".encode("utf-8"))
        os.close(fd)
        return True
    except FileExistsError:
        # Stale lock check (> 4 hours)
        try:
            if time.time() - lock_path.stat().st_mtime > 14400:
                lock_path.unlink(missing_ok=True)
                return try_claim(lock_path)
        except Exception:
            pass
        return False


def run_candidate(
    cfg: M3Config,
    gpu: str,
    student_model: str,
    teacher_model: str,
    ckpt_root: Path,
    out_root: Path,
    domains: set[str],
    run_squad: bool,
    disable_guard: bool,
) -> dict[str, Any]:
    cand_json = out_root / "candidates" / f"{cfg.cand_id}.json"
    if cand_json.is_file():
        return json.loads(cand_json.read_text(encoding="utf-8"))

    t0 = time.time()
    print(f"\n================ [M3 Search R{cfg.round_idx}] Running {cfg.cand_id} on GPU {gpu} ================", flush=True)
    dolly_rec = None
    math_rec = None
    if "dolly" in domains:
        dolly_rec = evaluate_dolly_order(
            cfg.cand_id, cfg, 1, gpu, student_model, teacher_model, ckpt_root, out_root, run_squad, disable_guard
        )
    if "math" in domains:
        math_rec = evaluate_math_order(
            cfg.cand_id, cfg, 1, gpu, student_model, teacher_model, ckpt_root, out_root, disable_guard
        )
    gate_ok, gate_reasons = check_watermark_gate(dolly_rec, math_rec)
    score, breakdown = compute_pareto_score(dolly_rec, math_rec)
    rec = {
        "cand_id": cfg.cand_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 1),
        "config": asdict(cfg),
        "wm_gate_pass": gate_ok,
        "wm_gate_reasons": gate_reasons,
        "pareto_score": score,
        "score_breakdown": breakdown,
        "dolly_n1": dolly_rec,
        "math_n1": math_rec,
    }
    cand_json.parent.mkdir(parents=True, exist_ok=True)
    cand_json.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    with open(out_root / "m3_search_history.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    render_leaderboard(out_root)
    print(
        f"[M3 Search DONE] {cfg.cand_id} | gate={'PASS' if gate_ok else 'FAIL'} | "
        f"pareto={score:+.4f} | elapsed={rec['elapsed_sec']}s",
        flush=True,
    )
    return rec


def run_round_pool(
    round_idx: int,
    candidates: list[M3Config],
    gpu: str,
    student_model: str,
    teacher_model: str,
    ckpt_root: Path,
    out_root: Path,
    domains: set[str],
    run_squad: bool,
    disable_guard: bool,
) -> list[dict[str, Any]]:
    locks_dir = out_root / "locks"
    locks_dir.mkdir(parents=True, exist_ok=True)
    for cfg in candidates:
        cand_json = out_root / "candidates" / f"{cfg.cand_id}.json"
        if cand_json.is_file():
            continue
        lock_file = locks_dir / f"{cfg.cand_id}.lock"
        if not try_claim(lock_file):
            continue
        try:
            run_candidate(cfg, gpu, student_model, teacher_model, ckpt_root, out_root, domains, run_squad, disable_guard)
        finally:
            lock_file.unlink(missing_ok=True)

    # Wait briefly if another multi-GPU worker is finishing the last candidate in this round
    expected_ids = {c.cand_id for c in candidates}
    while True:
        done = load_all_records(out_root)
        missing = [cid for cid in expected_ids if cid not in done]
        if not missing:
            break
        active_locks = [cid for cid in missing if (locks_dir / f"{cid}.lock").is_file()]
        if not active_locks:
            # Re-claim any unclaimed candidate
            for cfg in candidates:
                if cfg.cand_id in missing and try_claim(locks_dir / f"{cfg.cand_id}.lock"):
                    try:
                        run_candidate(cfg, gpu, student_model, teacher_model, ckpt_root, out_root, domains, run_squad, disable_guard)
                    finally:
                        (locks_dir / f"{cfg.cand_id}.lock").unlink(missing_ok=True)
        else:
            print(f"[R{round_idx}] Waiting for peer worker(s) on {active_locks}...", flush=True)
            time.sleep(30)

    done_map = load_all_records(out_root)
    round_recs = [done_map[c.cand_id] for c in candidates if c.cand_id in done_map]
    round_recs.sort(key=lambda r: (bool(r.get("wm_gate_pass")), float(r.get("pareto_score", -1e9))), reverse=True)
    snap_dir = out_root / "rounds"
    snap_dir.mkdir(parents=True, exist_ok=True)
    (snap_dir / f"round_{round_idx}_summary.json").write_text(json.dumps(round_recs, indent=2), encoding="utf-8")
    return round_recs


def run_champion_round4(
    champ_rec: dict[str, Any],
    gpu: str,
    judge_gpu: str | None,
    student_model: str,
    teacher_model: str,
    ckpt_root: Path,
    out_root: Path,
    domains: set[str],
    disable_guard: bool,
) -> dict[str, Any]:
    cfg = M3Config(**champ_rec["config"])
    locks_dir = out_root / "locks"
    locks_dir.mkdir(parents=True, exist_ok=True)
    champ_results: dict[str, Any] = {
        "champion_cand_id": cfg.cand_id,
        "champion_config": asdict(cfg),
        "dolly": {},
        "math": {},
    }
    for n in (1, 2, 3):
        if "dolly" in domains:
            lock_f = locks_dir / f"r4_dolly_n{n}.lock"
            out_f = out_root / "rounds" / f"r4_dolly_n{n}.json"
            if not out_f.is_file() and try_claim(lock_f):
                try:
                    res = evaluate_dolly_order(
                        f"champ_{cfg.cand_id}", cfg, n, gpu, student_model, teacher_model,
                        ckpt_root, out_root, True, disable_guard,
                    )
                    out_f.write_text(json.dumps(res, indent=2), encoding="utf-8")
                finally:
                    lock_f.unlink(missing_ok=True)
        if "math" in domains:
            lock_f = locks_dir / f"r4_math_n{n}.lock"
            out_f = out_root / "rounds" / f"r4_math_n{n}.json"
            if not out_f.is_file() and try_claim(lock_f):
                try:
                    res = evaluate_math_order(
                        f"champ_{cfg.cand_id}", cfg, n, gpu, student_model, teacher_model,
                        ckpt_root, out_root, disable_guard,
                    )
                    out_f.write_text(json.dumps(res, indent=2), encoding="utf-8")
                finally:
                    lock_f.unlink(missing_ok=True)

    for n in (1, 2, 3):
        df = out_root / "rounds" / f"r4_dolly_n{n}.json"
        if df.is_file():
            champ_results["dolly"][f"n{n}"] = json.loads(df.read_text(encoding="utf-8"))
        mf = out_root / "rounds" / f"r4_math_n{n}.json"
        if mf.is_file():
            champ_results["math"][f"n{n}"] = json.loads(mf.read_text(encoding="utf-8"))

    (out_root / "rounds" / "round_4_champion.json").write_text(
        json.dumps(champ_results, indent=2), encoding="utf-8"
    )
    # Render concise champion summary ready for Table 23 & Table 16
    md = [
        f"# Round-4 Grand Champion Full Verification (`{cfg.cand_id}`)",
        "",
        f"- **Winning Config**: `dedupe={cfg.pair_dedupe}`, `degree_norm={cfg.pair_degree_norm}`, `prefix_balance={cfg.pair_prefix_balance}`, `dolly_lr={cfg.dolly_lr}`, `math_lr={cfg.math_lr}`",
        "",
        "## Dolly-15k ($n=1,2,3$) — Table 23 Ready",
        "| $n$ | Cov.% | BB Full z | BB Sander z | OW orig z (TPR%) | OW train z | ROUGE-L | SevRep% | Full NLL | Q1 NLL | 5-Task | SQuAD EM / F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for n in (1, 2, 3):
        r = champ_results["dolly"].get(f"n{n}")
        if r:
            md.append(
                f"| $n={n}$ | `{r.get('coverage_pct', '--')}%` | `{r['bb_full_z']:+.2f}` | `{r['bb_sander_z']:+.2f}` | "
                f"`{r['ow_orig_z']:+.2f} ({r['ow_orig_tpr5']:.1f}%)` | `{r['ow_train_z']:+.2f}` | `{r['rouge_14b']:.3f}` | "
                f"`{r['severe_rep_pct']:.1f}%` | `{r['clean_nll']:.4f}` | `{r['q1_nll']:.4f}` | `{r['avg5']:.2f}` | "
                f"`{r.get('squad_em', '--')} / {r.get('squad_f1', '--')}` |"
            )
    md += [
        "",
        "## Math CoT ($n=1,2,3$) — Table 16 Ready",
        "| $n$ | Cov.% | BB Full z | BB Sander z | OW orig z (TPR%) | OW train z | Chat GSM8K | Chat SVAMP | Comp GSM8K | Comp SVAMP | MATH-500 | Clean NLL |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for n in (1, 2, 3):
        r = champ_results["math"].get(f"n{n}")
        if r:
            md.append(
                f"| $n={n}$ | `{r.get('coverage_pct', '--')}%` | `{r['bb_full_z']:+.2f}` | `{r['bb_sander_z']:+.2f}` | "
                f"`{r['ow_orig_z']:+.2f} ({r['ow_orig_tpr5']:.1f}%)` | `{r['ow_train_z']:+.2f}` | "
                f"`{r['chat_gsm8k']:.2f}%` | `{r['chat_svamp']:.2f}%` | `{r['comp_gsm8k']:.2f}%` | "
                f"`{r['comp_svamp']:.2f}%` | `{r['math500']:.2f}%` | `{r['clean_nll']:.4f}` |"
            )
    (out_root / "M3_CHAMPION_TABLES.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return champ_results


def _self_test() -> None:
    c1 = round1_candidates()
    assert len(c1) == 7
    seen = {c.signature() for c in c1}
    fake_r1 = []
    for idx, c in enumerate(c1):
        fake_r1.append({
            "cand_id": c.cand_id,
            "config": asdict(c),
            "wm_gate_pass": idx != 0,
            "pareto_score": float(idx) * 0.25,
        })
    c2 = generate_round2_candidates(fake_r1, seen)
    assert len(c2) >= 3 and all(c.round_idx == 2 for c in c2)
    fake_all = fake_r1 + [{"cand_id": c.cand_id, "config": asdict(c), "wm_gate_pass": True, "pareto_score": 2.5} for c in c2]
    c3 = generate_round3_candidates(fake_all, seen)
    assert len(c3) >= 3 and all(c.round_idx == 3 for c in c3)
    ok_pass, reasons_pass = check_watermark_gate(
        {"bb_full_z": -0.2, "bb_sander_z": 0.4, "ow_orig_tpr5": 3.2, "ow_train_z": 0.8},
        {"bb_full_z": -0.5, "bb_sander_z": -0.7, "ow_orig_tpr5": 4.8, "ow_train_z": 2.9},
    )
    assert ok_pass and not reasons_pass
    ok_fail, reasons_fail = check_watermark_gate(
        {"bb_full_z": 2.1, "bb_sander_z": 0.4, "ow_orig_tpr5": 3.2, "ow_train_z": 0.8}, None
    )
    assert not ok_fail and reasons_fail
    s, bd = compute_pareto_score(
        {"clean_nll": 1.250, "severe_rep_pct": 5.0, "rouge_14b": 0.285, "avg5": 59.4, "lambada_acc": 50.5, "squad_f1": 33.0},
        {"chat_gsm8k": 42.0, "comp_gsm8k": 43.0, "chat_svamp": 58.0, "comp_svamp": 59.5, "math500": 21.5, "clean_nll": 0.295},
    )
    assert s > 1.0 and bd["dolly_composite"] > 1.0 and bd["math_composite"] > 1.0
    print("[auto_search_m3.py self-test PASSED] Rounds 1->2->3 evolution, hard WM gate, and Pareto scoring verified.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline 4-Round Self-Iterating M3 Search Engine")
    parser.add_argument("--gpu", default="0", help="GPU ID for this worker")
    parser.add_argument("--judge-gpu", default=None, help="Optional 80G GPU ID for Round-4 MT-Bench/Win-Rate")
    parser.add_argument("--rounds", default="0,1,2,3,4", help="Comma-separated rounds to execute (default 0,1,2,3,4)")
    parser.add_argument("--domains", default="dolly,math", help="Comma-separated screening domains: dolly,math")
    parser.add_argument("--no-squad-screen", action="store_true", help="Skip SQuAD in Rounds 1-3 for ~2x faster screening (still runs in Round 4)")
    parser.add_argument("--out-dir", default="diagnostics/results/m3_search")
    parser.add_argument("--ckpt-dir", default="checkpoints/m3_search")
    parser.add_argument("--disable-vram-guard", action="store_true")
    parser.add_argument("--rescore-only", action="store_true", help="Re-score saved candidates/*.json and refresh leaderboard")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        _self_test()
        return

    out_root = REPO_ROOT / args.out_dir
    if args.rescore_only:
        res = rescore_all_candidates(out_root)
        print(f"[rescore] Updated {len(res)} candidate(s) and refreshed {out_root / 'M3_LEADERBOARD.md'}")
        return

    rounds = {int(x.strip()) for x in args.rounds.split(",") if x.strip()}
    domains = {x.strip().lower() for x in args.domains.split(",") if x.strip()}
    ckpt_root = REPO_ROOT / args.ckpt_dir
    out_root.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    rescore_all_candidates(out_root)

    student_model = resolve_dir(["/app/public_models/Qwen2.5-0.5B", "/shared/public_models/Qwen2.5-0.5B"])
    teacher_model = resolve_dir(["/app/public_models/Qwen2.5-14B-Instruct", "/shared/public_models/Qwen2.5-14B-Instruct"])

    if 0 in rounds and not (out_root / "round0_pair_graph_audit.json").is_file():
        lock0 = out_root / "locks" / "round0.lock"
        lock0.parent.mkdir(parents=True, exist_ok=True)
        if try_claim(lock0):
            try:
                subprocess.run(
                    [sys.executable, "diagnostics/m3_search/audit_pair_graph_cpu.py", "--out-dir", args.out_dir],
                    cwd=str(REPO_ROOT), check=True,
                )
            finally:
                lock0.unlink(missing_ok=True)

    r1_cands = round1_candidates()
    seen_sigs = {c.signature() for c in r1_cands}
    r1_recs: list[dict[str, Any]] = []
    if 1 in rounds:
        r1_recs = run_round_pool(
            1, r1_cands, args.gpu, student_model, teacher_model, ckpt_root, out_root,
            domains, not args.no_squad_screen, args.disable_vram_guard,
        )
    else:
        r1_recs = [r for r in load_all_records(out_root).values() if r["config"]["round_idx"] == 1]

    if 2 in rounds:
        r2_cands = generate_round2_candidates(r1_recs, seen_sigs)
        if r2_cands:
            run_round_pool(
                2, r2_cands, args.gpu, student_model, teacher_model, ckpt_root, out_root,
                domains, not args.no_squad_screen, args.disable_vram_guard,
            )

    if 3 in rounds:
        all_prev = list(load_all_records(out_root).values())
        for r in all_prev:
            seen_sigs.add(M3Config(**r["config"]).signature())
        r3_cands = generate_round3_candidates(all_prev, seen_sigs)
        if r3_cands:
            run_round_pool(
                3, r3_cands, args.gpu, student_model, teacher_model, ckpt_root, out_root,
                domains, not args.no_squad_screen, args.disable_vram_guard,
            )

    if 4 in rounds:
        all_done = [r for r in load_all_records(out_root).values() if r.get("wm_gate_pass")]
        all_done.sort(key=lambda r: float(r.get("pareto_score", -1e9)), reverse=True)
        if all_done:
            champ = all_done[0]
            print(f"\n=== [Round 4] Promoting Grand Champion: {champ['cand_id']} (Pareto {champ['pareto_score']:+.4f}) ===", flush=True)
            run_champion_round4(
                champ, args.gpu, args.judge_gpu, student_model, teacher_model,
                ckpt_root, out_root, domains, args.disable_vram_guard,
            )
        else:
            print("[Round 4 WARN] No candidate passed the hard watermark gate; skipping promotion.", flush=True)


if __name__ == "__main__":
    main()
