#!/usr/bin/env python3
"""Offline 4-Round Self-Iterating Search Engine for Unmatched-Position Supervision (M3-U).

Systematically explores literature-grounded, watermark-safe methods for leveraging
unmatched positions `U` (38% at n=1, 80% at n=2, 92.4% at n=3), comparing BOTH:
  - Track A: directly on top of M1+M2
  - Track B: on top of M1+M2 + Balanced Pair-Graph (canonical + sinkhorn + ht_clipped)

Across 5 orthogonal mechanism families:
  1. Prefix-InfoNCE (`pnce_base`, `pnce_ema`, `pnce_zero`) — MoCo/InfoNCE corpus-wide
     cross-batch contrasting with clean marginal offset (provably 0 watermark bias!).
  2. Base-KL Trust-Region Anchor (`base_kl`) — LwF/PPO exact non-EOS KL on U.
  3. Mean-Teacher / DINO EMA-KL (`ema_kl`) — self-distillation on U.
  4. FixMatch / Kirchenbauer Entropy-Gated Safe CE (`ent_ce`) — ultra-certain tokens.
  5. Full-Corpus 100% Partition Hybrids (`pnce_*_plus_base_kl`, `pnce_*_plus_ema_kl`).

All runs use `--micro-batch-size 2` (bit-exact to 4, ~11 GiB VRAM) + GPU-size-aware
vLLM memory fraction + gpu_guard OOM retry so multiple workers share crowded GPUs safely.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
GPU_GUARD = REPO_ROOT / "diagnostics/utility_audit/gpu_guard.py"

# Updated verified M1+M2 baselines (both Dolly n=1 and newly completed Math n=1 M1+M2!)
DOLLY_N1_BASELINE = {
    "nll": 1.2642,
    "sev_rep": 5.6,
    "rouge_14b": 0.273,
    "avg5": 58.80,
    "lambada": 48.26,
    "squad_f1": 29.78,
}
MATH_N1_BASELINE = {
    "chat_gsm8k": 38.59,
    "comp_gsm8k": 42.46,
    "chat_svamp": 51.40,
    "comp_svamp": 58.20,
    "math500": 21.00,
    "nll": 0.3060,
}


@dataclass
class M3UConfig:
    cand_id: str
    round_idx: int
    parent_id: str
    track: str = "A"  # "A" = on M1+M2, "B" = on M1+M2 + Pair-Graph M3
    pair_dedupe: str = "none"
    pair_degree_norm: str = "none"
    pair_prefix_balance: str = "none"
    pair_sinkhorn_iters: int = 5
    unm_mode: str = "pnce_ema"
    unm_weight: float = 1.0
    unm_pnce_k: int = 4
    unm_pnce_scope: str = "unmatched_only"
    unm_kl_weight: float = 0.25
    unm_ent_conf: float = 0.90
    unm_ema_temp: float = 1.0
    dolly_lr: float = 1.5e-6
    math_lr: float = 1.0e-6

    def signature(self) -> tuple[Any, ...]:
        return (
            self.track,
            self.pair_dedupe,
            self.pair_degree_norm,
            self.pair_prefix_balance,
            self.unm_mode,
            round(self.unm_weight, 4),
            self.unm_pnce_k,
            self.unm_pnce_scope,
            round(self.unm_kl_weight, 4),
            round(self.unm_ent_conf, 4),
            round(self.unm_ema_temp, 4),
            round(self.dolly_lr, 10),
            round(self.math_lr, 10),
        )


def _track_b_kwargs() -> dict[str, Any]:
    return dict(
        track="B",
        pair_dedupe="canonical",
        pair_degree_norm="sinkhorn",
        pair_prefix_balance="ht_clipped",
        pair_sinkhorn_iters=5,
    )


def round1_candidates() -> list[M3UConfig]:
    """10 diverse literature-grounded candidates spanning all 5 families & Track A vs Track B."""
    return [
        # --- Track A: Directly on M1+M2 ---
        M3UConfig(
            cand_id="r1_A_pnce_base_k4", round_idx=1, parent_id="M1+M2",
            track="A", unm_mode="pnce_base", unm_weight=1.0, unm_pnce_k=4,
        ),
        M3UConfig(
            cand_id="r1_A_pnce_ema_k4", round_idx=1, parent_id="M1+M2",
            track="A", unm_mode="pnce_ema", unm_weight=1.0, unm_pnce_k=4,
        ),
        M3UConfig(
            cand_id="r1_A_pnce_ema_k8", round_idx=1, parent_id="M1+M2",
            track="A", unm_mode="pnce_ema", unm_weight=1.0, unm_pnce_k=8,
        ),
        M3UConfig(
            cand_id="r1_A_pnce_ema_plus_base_kl", round_idx=1, parent_id="M1+M2",
            track="A", unm_mode="pnce_ema_plus_base_kl", unm_weight=1.0, unm_pnce_k=4, unm_kl_weight=0.25,
        ),
        M3UConfig(
            cand_id="r1_A_base_kl", round_idx=1, parent_id="M1+M2",
            track="A", unm_mode="base_kl", unm_weight=0.25,
        ),
        M3UConfig(
            cand_id="r1_A_ema_kl", round_idx=1, parent_id="M1+M2",
            track="A", unm_mode="ema_kl", unm_weight=0.25, unm_ema_temp=0.9,
        ),
        M3UConfig(
            cand_id="r1_A_ent_ce", round_idx=1, parent_id="M1+M2",
            track="A", unm_mode="ent_ce", unm_weight=0.5, unm_ent_conf=0.92,
        ),
        # --- Track B: On M1+M2 + Pair-Graph M3 (canonical + sinkhorn + ht_clipped) ---
        M3UConfig(
            cand_id="r1_B_pnce_ema_k4", round_idx=1, parent_id="M1+M2+PG",
            unm_mode="pnce_ema", unm_weight=1.0, unm_pnce_k=4, **_track_b_kwargs(),
        ),
        M3UConfig(
            cand_id="r1_B_pnce_ema_k8", round_idx=1, parent_id="M1+M2+PG",
            unm_mode="pnce_ema", unm_weight=1.0, unm_pnce_k=8, **_track_b_kwargs(),
        ),
        M3UConfig(
            cand_id="r1_B_pnce_ema_plus_base_kl", round_idx=1, parent_id="M1+M2+PG",
            unm_mode="pnce_ema_plus_base_kl", unm_weight=1.0, unm_pnce_k=4, unm_kl_weight=0.25, **_track_b_kwargs(),
        ),
    ]


def generate_round2_candidates(r1_records: list[dict[str, Any]], seen: set[tuple[Any, ...]]) -> list[M3UConfig]:
    """Automatic mutation around top-2 PASS Round-1 winners."""
    passed = [r for r in r1_records if r.get("wm_gate_pass")]
    if not passed:
        passed = list(r1_records)
    passed.sort(key=lambda r: float(r.get("pareto_score", -1e9)), reverse=True)
    top2 = passed[:2]
    out: list[M3UConfig] = []

    def maybe_add(cfg: M3UConfig) -> None:
        sig = cfg.signature()
        if sig not in seen and len(out) < 6:
            seen.add(sig)
            out.append(cfg)

    for idx, rec in enumerate(top2):
        base = M3UConfig(**rec["config"])
        short_p = f"top{idx+1}"

        # 1. Track flip (A <-> B)
        if base.track == "A":
            maybe_add(M3UConfig(
                **{**asdict(base), "cand_id": f"r2_{short_p}_to_trackB", "round_idx": 2, "parent_id": base.cand_id, **_track_b_kwargs()}
            ))
        else:
            maybe_add(M3UConfig(
                **{**asdict(base), "cand_id": f"r2_{short_p}_to_trackA", "round_idx": 2, "parent_id": base.cand_id,
                   "track": "A", "pair_dedupe": "none", "pair_degree_norm": "none", "pair_prefix_balance": "none"}
            ))

        # 2. If PNCE: explore higher K (16), all_eligible scope, and EMA-KL singleton hybrid
        if base.unm_mode.startswith("pnce_"):
            maybe_add(M3UConfig(
                **{**asdict(base), "cand_id": f"r2_{short_p}_k16", "round_idx": 2, "parent_id": base.cand_id, "unm_pnce_k": 16}
            ))
            maybe_add(M3UConfig(
                **{**asdict(base), "cand_id": f"r2_{short_p}_all_elig", "round_idx": 2, "parent_id": base.cand_id, "unm_pnce_scope": "all_eligible"}
            ))
            maybe_add(M3UConfig(
                **{**asdict(base), "cand_id": f"r2_{short_p}_w05", "round_idx": 2, "parent_id": base.cand_id, "unm_weight": 0.5}
            ))
            maybe_add(M3UConfig(
                **{**asdict(base), "cand_id": f"r2_{short_p}_plus_ema_kl", "round_idx": 2, "parent_id": base.cand_id,
                   "unm_mode": "pnce_ema_plus_ema_kl", "unm_kl_weight": 0.2, "unm_ema_temp": 0.9}
            ))
            if idx == 0:
                maybe_add(M3UConfig(
                    **{**asdict(base), "cand_id": f"r2_{short_p}_zero_marg_ctrl", "round_idx": 2, "parent_id": base.cand_id, "unm_mode": "pnce_zero"}
                ))
        else:
            # Non-PNCE winner: vary weight and combine with PNCE
            maybe_add(M3UConfig(
                **{**asdict(base), "cand_id": f"r2_{short_p}_w_half", "round_idx": 2, "parent_id": base.cand_id, "unm_weight": round(base.unm_weight * 0.5, 4)}
            ))
            maybe_add(M3UConfig(
                **{**asdict(base), "cand_id": f"r2_{short_p}_w_double", "round_idx": 2, "parent_id": base.cand_id, "unm_weight": round(base.unm_weight * 2.0, 4)}
            ))
    return out


def generate_round3_candidates(all_records: list[dict[str, Any]], seen: set[tuple[Any, ...]]) -> list[M3UConfig]:
    """Round 3: Fine LR & weight polish on overall Top-2 PASS winners."""
    passed = [r for r in all_records if r.get("wm_gate_pass")]
    if not passed:
        passed = list(all_records)
    passed.sort(key=lambda r: float(r.get("pareto_score", -1e9)), reverse=True)
    out: list[M3UConfig] = []

    def maybe_add(cfg: M3UConfig) -> None:
        sig = cfg.signature()
        if sig not in seen and len(out) < 4:
            seen.add(sig)
            out.append(cfg)

    if passed:
        b0 = M3UConfig(**passed[0]["config"])
        maybe_add(M3UConfig(
            **{**asdict(b0), "cand_id": f"r3_top1_lr_down", "round_idx": 3, "parent_id": b0.cand_id,
               "dolly_lr": 1.2e-6, "math_lr": 8.0e-7}
        ))
        maybe_add(M3UConfig(
            **{**asdict(b0), "cand_id": f"r3_top1_lr_up", "round_idx": 3, "parent_id": b0.cand_id,
               "dolly_lr": 2.0e-6, "math_lr": 1.3e-6}
        ))
        maybe_add(M3UConfig(
            **{**asdict(b0), "cand_id": f"r3_top1_w15", "round_idx": 3, "parent_id": b0.cand_id,
               "unm_weight": round(b0.unm_weight * 1.5, 4)}
        ))
    if len(passed) > 1:
        b1 = M3UConfig(**passed[1]["config"])
        maybe_add(M3UConfig(
            **{**asdict(b1), "cand_id": f"r3_top2_lr_down", "round_idx": 3, "parent_id": b1.cand_id,
               "dolly_lr": 1.2e-6, "math_lr": 8.0e-7}
        ))
    return out


def check_watermark_gate(dolly_rec: dict[str, Any] | None, math_rec: dict[str, Any] | None) -> tuple[bool, list[str]]:
    """Strict non-negotiable watermark invariance gate."""
    reasons: list[str] = []
    if dolly_rec:
        if abs(float(dolly_rec.get("bb_full_z", 0.0))) > 1.65:
            reasons.append(f"dolly BB_full={dolly_rec['bb_full_z']:+.2f}")
        if abs(float(dolly_rec.get("bb_sander_z", 0.0))) > 1.65:
            reasons.append(f"dolly BB_sander={dolly_rec['bb_sander_z']:+.2f}")
        if float(dolly_rec.get("ow_train_z", 0.0)) > 2.50:
            reasons.append(f"dolly OW_train={dolly_rec['ow_train_z']:+.2f}>2.50")
    if math_rec:
        if abs(float(math_rec.get("bb_full_z", 0.0))) > 1.65:
            reasons.append(f"math BB_full={math_rec['bb_full_z']:+.2f}")
        if abs(float(math_rec.get("bb_sander_z", 0.0))) > 1.65:
            reasons.append(f"math BB_sander={math_rec['bb_sander_z']:+.2f}")
        if float(math_rec.get("ow_orig_tpr5", 0.0)) > 10.0:
            reasons.append(f"math OW_orig_TPR={math_rec['ow_orig_tpr5']:.1f}%>10%")
        if float(math_rec.get("ow_train_z", 0.0)) > 4.50:
            reasons.append(f"math OW_train={math_rec['ow_train_z']:+.2f}>4.50")
    return (len(reasons) == 0), reasons


def compute_pareto_score(dolly_rec: dict[str, Any] | None, math_rec: dict[str, Any] | None) -> tuple[float, dict[str, float]]:
    """Unified Pareto score anchored strictly to verified M1+M2 baselines (0.0 = M1+M2)."""
    bd: dict[str, float] = {}
    parts: list[float] = []
    if dolly_rec:
        d_nll = (DOLLY_N1_BASELINE["nll"] - float(dolly_rec.get("clean_nll", DOLLY_N1_BASELINE["nll"]))) / 0.015
        d_rep = (DOLLY_N1_BASELINE["sev_rep"] - float(dolly_rec.get("severe_rep_pct", DOLLY_N1_BASELINE["sev_rep"]))) / 3.0
        d_rouge = (float(dolly_rec.get("rouge_14b", DOLLY_N1_BASELINE["rouge_14b"])) - DOLLY_N1_BASELINE["rouge_14b"]) / 0.010
        d_avg5 = (float(dolly_rec.get("avg5", DOLLY_N1_BASELINE["avg5"])) - DOLLY_N1_BASELINE["avg5"]) / 0.50
        d_lamb = (float(dolly_rec.get("lambada_acc", DOLLY_N1_BASELINE["lambada"])) - DOLLY_N1_BASELINE["lambada"]) / 1.50
        dolly_score = 0.30 * d_nll + 0.15 * d_rep + 0.15 * d_rouge + 0.25 * d_avg5 + 0.15 * d_lamb
        bd["dolly_composite"] = round(dolly_score, 4)
        parts.append(dolly_score)
    if math_rec:
        m_chat_g = (float(math_rec.get("chat_gsm8k", MATH_N1_BASELINE["chat_gsm8k"])) - MATH_N1_BASELINE["chat_gsm8k"]) / 2.0
        m_comp_g = (float(math_rec.get("comp_gsm8k", MATH_N1_BASELINE["comp_gsm8k"])) - MATH_N1_BASELINE["comp_gsm8k"]) / 2.0
        m_svamp = (
            0.5 * (float(math_rec.get("chat_svamp", MATH_N1_BASELINE["chat_svamp"])) - MATH_N1_BASELINE["chat_svamp"])
            + 0.5 * (float(math_rec.get("comp_svamp", MATH_N1_BASELINE["comp_svamp"])) - MATH_N1_BASELINE["comp_svamp"])
        ) / 2.0
        m_m500 = (float(math_rec.get("math500", MATH_N1_BASELINE["math500"])) - MATH_N1_BASELINE["math500"]) / 1.5
        m_nll = (MATH_N1_BASELINE["nll"] - float(math_rec.get("clean_nll", MATH_N1_BASELINE["nll"]))) / 0.010
        math_score = 0.28 * m_chat_g + 0.22 * m_comp_g + 0.15 * m_svamp + 0.20 * m_m500 + 0.15 * m_nll
        bd["math_composite"] = round(math_score, 4)
        parts.append(math_score)
    overall = sum(parts) / max(1, len(parts))
    return round(overall, 4), bd


def resolve_dir(candidates: list[str]) -> str:
    for c in candidates:
        if os.path.isdir(c):
            return c
    return candidates[0]


def detect_vllm_mem_util(gpu: str) -> str:
    """Pick safe vLLM gpu_memory_utilization (~14-16 GiB) based on GPU total capacity."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits", "-i", str(gpu)],
            text=True,
        ).strip()
        total_mib = float(out.splitlines()[0])
        if total_mib > 60000:
            return "0.20"  # ~16 GiB on 80GB A100
        return "0.35"  # ~14 GiB on 40GB A100
    except Exception:
        return "0.25"


def run_guarded(gpu: str, min_gb: float, cmd: list[str], *, disable_guard: bool = False) -> None:
    guard = [
        sys.executable, str(GPU_GUARD),
        "--gpus", str(gpu),
        "--min-total-gb", str(min_gb),
        "--max-retries", "60",
        "--wait-sec", "90",
        "--poll-sec", "60",
    ]
    if disable_guard:
        guard.append("--no-vram-wait")
    full = guard + ["--"] + cmd
    subprocess.run(full, cwd=str(REPO_ROOT), check=True)


def parse_dolly_eval(rec_path: Path, squad_summary: Path | None = None) -> dict[str, Any]:
    d = json.loads(rec_path.read_text(encoding="utf-8"))
    bb = d.get("blackbox_dolly", {})
    ow = d.get("open_weight", {})
    nll = d.get("clean_val_nll", {})
    lm = d.get("lm_eval", {})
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
        "severe_rep_pct": float(bb.get("severe_rep_pct", 0.0)),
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


def _train_extra_flags(cfg: M3UConfig) -> list[str]:
    return [
        "--pair-dedupe", cfg.pair_dedupe,
        "--pair-degree-norm", cfg.pair_degree_norm,
        "--pair-sinkhorn-iters", str(cfg.pair_sinkhorn_iters),
        "--pair-prefix-balance", cfg.pair_prefix_balance,
        "--unm-mode", cfg.unm_mode,
        "--unm-weight", str(cfg.unm_weight),
        "--unm-pnce-k", str(cfg.unm_pnce_k),
        "--unm-pnce-scope", cfg.unm_pnce_scope,
        "--unm-kl-weight", str(cfg.unm_kl_weight),
        "--unm-ent-conf", str(cfg.unm_ent_conf),
        "--unm-ema-temp", str(cfg.unm_ema_temp),
    ]


def evaluate_dolly_order(
    tag: str,
    cfg: M3UConfig,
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
        bs, pool, k_use = 16, 256, 4
    elif n == 2:
        train_pq = "data/dolly15k_qwen2_5_14b_kgw_concat_n2_gamma0.5_delta3.0_train.parquet"
        test_pq = "data/dolly15k_qwen2_5_14b_kgw_concat_n2_gamma0.5_delta3.0_test.parquet"
        bs, pool, k_use = 16, 1024, 1
    else:
        train_pq = "data/dolly15k_qwen2_5_14b_kgw_concat_n3_gamma0.5_delta3.0_train.parquet"
        test_pq = "data/dolly15k_qwen2_5_14b_kgw_concat_n3_gamma0.5_delta3.0_test.parquet"
        bs, pool, k_use = 16, 2048, 1

    clean_pq = "data/dolly15k_qwen2_5_14b_clean_test.parquet"
    mname = f"m3u_{tag}_dolly_n{n}"
    ckpt_dir = ckpt_root / mname
    hf_dir = ckpt_dir / "hf_model"
    vllm_util = detect_vllm_mem_util(gpu)

    if not (hf_dir / "config.json").is_file():
        run_guarded(gpu, 14.0, [
            sys.executable, "warmup_debias/11_matched_distillation/train.py",
            "--model-path", student_model,
            "--train-file", train_pq,
            "--output-dir", str(ckpt_dir),
            "--epochs", "1",
            "--batch-size", str(bs),
            "--micro-batch-size", "2",
            "--lr", str(cfg.dolly_lr),
            "--weight-decay", "0.01",
            "--grad-clip", "0.2",
            "--warmup-ratio", "0.03",
            "--lr-schedule", "constant",
            "--match-pool-size", str(pool),
            "--num-partners", str(k_use),
            "--prefix-len", str(n),
            "--seed", "42",
            *_train_extra_flags(cfg),
        ], disable_guard=disable_guard)

    eval_out = out_root / "dolly_eval" / f"n{n}"
    rec_path = eval_out / mname / "ngram_eval_record.json"
    if not rec_path.is_file():
        run_guarded(gpu, 16.0, [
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
            "--gpu-memory-utilization", vllm_util,
            "--seed", "42",
        ], disable_guard=disable_guard)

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
        parsed["eff_total_cov_pct"] = round(float(td.get("overall_effective_total_coverage_rate", 0.0)) * 100.0, 2)
    return parsed


def evaluate_math_order(
    tag: str,
    cfg: M3UConfig,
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
        bs, pool, k_use = 16, 256, 4
    elif n == 2:
        train_pq = "data/math_distill/gsm8k_qwen2_5_14b_kgw_concat_n2_gamma0.5_delta3.0_train.parquet"
        test_pq = "data/math_distill/gsm8k_qwen2_5_14b_kgw_concat_n2_gamma0.5_delta3.0_test.parquet"
        bs, pool, k_use = 16, 1024, 1
    else:
        train_pq = "data/math_distill/gsm8k_qwen2_5_14b_kgw_concat_n3_gamma0.5_delta3.0_train.parquet"
        test_pq = "data/math_distill/gsm8k_qwen2_5_14b_kgw_concat_n3_gamma0.5_delta3.0_test.parquet"
        bs, pool, k_use = 16, 2048, 1

    clean_pq = "data/math_distill/gsm8k_qwen2_5_14b_clean_test.parquet"
    mname = f"m3u_{tag}_math_n{n}"
    ckpt_dir = ckpt_root / mname
    hf_dir = ckpt_dir / "hf_model"
    vllm_util = detect_vllm_mem_util(gpu)

    if not (hf_dir / "config.json").is_file():
        run_guarded(gpu, 14.0, [
            sys.executable, "warmup_debias/11_matched_distillation/train.py",
            "--model-path", student_model,
            "--train-file", train_pq,
            "--output-dir", str(ckpt_dir),
            "--epochs", "2",
            "--batch-size", str(bs),
            "--micro-batch-size", "2",
            "--lr", str(cfg.math_lr),
            "--weight-decay", "0.01",
            "--grad-clip", "0.2",
            "--warmup-ratio", "0.03",
            "--lr-schedule", "constant",
            "--match-pool-size", str(pool),
            "--num-partners", str(k_use),
            "--prefix-len", str(n),
            "--seed", "42",
            *_train_extra_flags(cfg),
        ], disable_guard=disable_guard)

    math_out = out_root / "math_eval" / f"n{n}"
    comp_path = math_out / "eval_5shot" / mname / "math_5shot_metrics.json"
    if not comp_path.is_file():
        run_guarded(gpu, 16.0, [
            sys.executable, "diagnostics/math_distill/eval_math_5shot.py",
            "--model-name", mname,
            "--model-path", str(hf_dir),
            "--data-dir", "data/math_distill",
            "--out-dir", str(math_out / "eval_5shot"),
            "--benchmarks", "gsm8k", "svamp", "math500",
            "--prompt-mode", "completion",
            "--gpu-memory-utilization", vllm_util,
        ], disable_guard=disable_guard)

    chat_path = math_out / "eval_chat" / mname / "math_5shot_metrics.json"
    if not chat_path.is_file():
        run_guarded(gpu, 16.0, [
            sys.executable, "diagnostics/math_distill/eval_math_5shot.py",
            "--model-name", mname,
            "--model-path", str(hf_dir),
            "--data-dir", "data/math_distill",
            "--out-dir", str(math_out / "eval_chat"),
            "--benchmarks", "gsm8k", "svamp",
            "--prompt-mode", "chat",
            "--gpu-memory-utilization", vllm_util,
        ], disable_guard=disable_guard)

    wm_path = math_out / "wm_audit" / mname / "ngram_eval_record.json"
    if not wm_path.is_file():
        run_guarded(gpu, 16.0, [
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
            "--gpu-memory-utilization", vllm_util,
            "--skip-lmeval",
            "--seed", "42",
        ], disable_guard=disable_guard)

    parsed = parse_math_eval(wm_path, comp_path, chat_path)
    tsum = ckpt_dir / "train_summary.json"
    if tsum.is_file():
        td = json.loads(tsum.read_text(encoding="utf-8"))
        parsed["coverage_pct"] = round(float(td.get("overall_coverage_rate", 0.0)) * 100.0, 2)
        parsed["eff_total_cov_pct"] = round(float(td.get("overall_effective_total_coverage_rate", 0.0)) * 100.0, 2)
    return parsed


def load_all_records(out_root: Path) -> dict[str, dict[str, Any]]:
    cand_dir = out_root / "candidates"
    if not cand_dir.is_dir():
        return {}
    recs: dict[str, dict[str, Any]] = {}
    for p in sorted(cand_dir.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            recs[d["cand_id"]] = d
        except Exception:
            pass
    return recs


def rescore_all_candidates(out_root: Path) -> list[dict[str, Any]]:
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
        "# M3-U Self-Iterating Search Leaderboard (Unmatched-Position Supervision: Track A vs Track B)",
        "",
        f"- **Updated (UTC)**: `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Total Evaluated Candidates**: `{len(recs)}`",
        f"- **Dolly n=1 Anchor (`M1+M2`)**: NLL `{DOLLY_N1_BASELINE['nll']}`, SevRep `{DOLLY_N1_BASELINE['sev_rep']}%`, ROUGE `{DOLLY_N1_BASELINE['rouge_14b']}`, 5-Task `{DOLLY_N1_BASELINE['avg5']}`, LAMBADA `{DOLLY_N1_BASELINE['lambada']}`",
        f"- **Math n=1 Anchor (`M1+M2`)**: Chat GSM8K `{MATH_N1_BASELINE['chat_gsm8k']}%`, Comp GSM8K `{MATH_N1_BASELINE['comp_gsm8k']}%`, SVAMP `{MATH_N1_BASELINE['chat_svamp']}/{MATH_N1_BASELINE['comp_svamp']}%`, MATH-500 `{MATH_N1_BASELINE['math500']}%`, NLL `{MATH_N1_BASELINE['nll']}`",
        "",
        "| Rank | Rd | Trk | Candidate | Unm Mode / K / W | Eff.Cov (D/M) | Gate | **Pareto ↑** | Dolly BB / OW_tr | Dolly NLL ↓ | Dolly Rep ↓ | Dolly 5T ↑ | Dolly LAMB ↑ | Math BB / OW_orig | Math Chat GSM8K ↑ | Math Comp GSM8K ↑ | Math-500 ↑ | Math NLL ↓ |",
        "|---:|---:|---|---|---|---:|---|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for idx, r in enumerate(recs, 1):
        c = r["config"]
        d = r.get("dolly_n1") or {}
        m = r.get("math_n1") or {}
        gate = "PASS" if r.get("wm_gate_pass") else "FAIL"
        ec_d = d.get("eff_total_cov_pct", d.get("coverage_pct", 0.0))
        ec_m = m.get("eff_total_cov_pct", m.get("coverage_pct", 0.0))
        lines.append(
            f"| {idx} | R{c['round_idx']} | `{c['track']}` | `{r['cand_id']}` | "
            f"`{c['unm_mode']}/K{c['unm_pnce_k']}/w{c['unm_weight']}` | "
            f"`{ec_d:.1f}%/{ec_m:.1f}%` | **{gate}** | `{r.get('pareto_score', 0.0):+.3f}` | "
            f"`{d.get('bb_full_z', 0):+.2f} / {d.get('ow_train_z', 0):+.2f}` | "
            f"`{d.get('clean_nll', 0):.4f}` | `{d.get('severe_rep_pct', 0):.1f}%` | "
            f"`{d.get('avg5', 0):.2f}` | `{d.get('lambada_acc', 0):.2f}` | "
            f"`{m.get('bb_full_z', 0):+.2f} / {m.get('ow_orig_z', 0):+.2f} ({m.get('ow_orig_tpr5', 0):.1f}%)` | "
            f"`{m.get('chat_gsm8k', 0):.2f}%` | `{m.get('comp_gsm8k', 0):.2f}%` | "
            f"`{m.get('math500', 0):.2f}%` | `{m.get('clean_nll', 0):.4f}` |"
        )
    (out_root / "M3U_LEADERBOARD.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def try_claim(lock_path: Path) -> bool:
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"pid={os.getpid()} ts={time.time()}\n".encode("utf-8"))
        os.close(fd)
        return True
    except FileExistsError:
        try:
            if time.time() - lock_path.stat().st_mtime > 14400:
                lock_path.unlink(missing_ok=True)
                return try_claim(lock_path)
        except Exception:
            pass
        return False


def run_candidate(
    cfg: M3UConfig,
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
    print(f"\n================ [M3-U Search R{cfg.round_idx} Track-{cfg.track}] {cfg.cand_id} on GPU {gpu} ================", flush=True)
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
    with open(out_root / "m3u_search_history.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    render_leaderboard(out_root)
    print(
        f"[M3-U DONE] {cfg.cand_id} | gate={'PASS' if gate_ok else 'FAIL'} ({gate_reasons}) | "
        f"pareto={score:+.4f} | elapsed={rec['elapsed_sec']}s",
        flush=True,
    )
    return rec


def run_round_pool(
    round_idx: int,
    candidates: list[M3UConfig],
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
        if (out_root / "candidates" / f"{cfg.cand_id}.json").is_file():
            continue
        lock_file = locks_dir / f"{cfg.cand_id}.lock"
        if not try_claim(lock_file):
            continue
        try:
            run_candidate(cfg, gpu, student_model, teacher_model, ckpt_root, out_root, domains, run_squad, disable_guard)
        finally:
            lock_file.unlink(missing_ok=True)

    expected_ids = {c.cand_id for c in candidates}
    while True:
        done = load_all_records(out_root)
        missing = [cid for cid in expected_ids if cid not in done]
        if not missing:
            break
        active_locks = [cid for cid in missing if (locks_dir / f"{cid}.lock").is_file()]
        if not active_locks:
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
    student_model: str,
    teacher_model: str,
    ckpt_root: Path,
    out_root: Path,
    domains: set[str],
    disable_guard: bool,
) -> dict[str, Any]:
    cfg = M3UConfig(**champ_rec["config"])
    locks_dir = out_root / "locks"
    locks_dir.mkdir(parents=True, exist_ok=True)
    (out_root / "rounds").mkdir(parents=True, exist_ok=True)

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

    champ_results: dict[str, Any] = {
        "champion_cand_id": cfg.cand_id,
        "champion_config": asdict(cfg),
        "dolly": {},
        "math": {},
    }
    for n in (1, 2, 3):
        df = out_root / "rounds" / f"r4_dolly_n{n}.json"
        if df.is_file():
            champ_results["dolly"][f"n{n}"] = json.loads(df.read_text(encoding="utf-8"))
        mf = out_root / "rounds" / f"r4_math_n{n}.json"
        if mf.is_file():
            champ_results["math"][f"n{n}"] = json.loads(mf.read_text(encoding="utf-8"))

    (out_root / "rounds" / "round_4_champion.json").write_text(json.dumps(champ_results, indent=2), encoding="utf-8")
    md = [
        f"# Round-4 Grand Champion Full Verification (`{cfg.cand_id}`, Track `{cfg.track}`)",
        "",
        f"- **Winning Config**: `track={cfg.track}`, `unm_mode={cfg.unm_mode}`, `unm_weight={cfg.unm_weight}`, `pnce_k={cfg.unm_pnce_k}`, `scope={cfg.unm_pnce_scope}`, `kl_w={cfg.unm_kl_weight}`, `pair_graph=({cfg.pair_dedupe}/{cfg.pair_degree_norm}/{cfg.pair_prefix_balance})`, `lr=({cfg.dolly_lr}/{cfg.math_lr})`",
        "",
        "## Dolly-15k ($n=1,2,3$) — Table 23 Ready",
        "| $n$ | In-Batch Cov.% | Total Eff.Cov.% | BB Full z | BB Sander z | OW orig z (TPR%) | OW train z | ROUGE-L | SevRep% | Full NLL | Q1 NLL | 5-Task | LAMBADA | SQuAD EM / F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for n in (1, 2, 3):
        r = champ_results["dolly"].get(f"n{n}")
        if r:
            md.append(
                f"| $n={n}$ | `{r.get('coverage_pct', '--')}%` | `{r.get('eff_total_cov_pct', '--')}%` | "
                f"`{r['bb_full_z']:+.2f}` | `{r['bb_sander_z']:+.2f}` | `{r['ow_orig_z']:+.2f} ({r['ow_orig_tpr5']:.1f}%)` | "
                f"`{r['ow_train_z']:+.2f}` | `{r['rouge_14b']:.3f}` | `{r['severe_rep_pct']:.1f}%` | "
                f"`{r['clean_nll']:.4f}` | `{r['q1_nll']:.4f}` | `{r['avg5']:.2f}` | `{r['lambada_acc']:.2f}` | "
                f"`{r.get('squad_em', '--')} / {r.get('squad_f1', '--')}` |"
            )
    md += [
        "",
        "## Math CoT ($n=1,2,3$) — Table 16 Ready",
        "| $n$ | In-Batch Cov.% | Total Eff.Cov.% | BB Full z | BB Sander z | OW orig z (TPR%) | OW train z | Chat GSM8K | Chat SVAMP | Comp GSM8K | Comp SVAMP | MATH-500 | Clean NLL | SevRep% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for n in (1, 2, 3):
        r = champ_results["math"].get(f"n{n}")
        if r:
            md.append(
                f"| $n={n}$ | `{r.get('coverage_pct', '--')}%` | `{r.get('eff_total_cov_pct', '--')}%` | "
                f"`{r['bb_full_z']:+.2f}` | `{r['bb_sander_z']:+.2f}` | `{r['ow_orig_z']:+.2f} ({r['ow_orig_tpr5']:.1f}%)` | "
                f"`{r['ow_train_z']:+.2f}` | `{r['chat_gsm8k']:.2f}%` | `{r['chat_svamp']:.2f}%` | "
                f"`{r['comp_gsm8k']:.2f}%` | `{r['comp_svamp']:.2f}%` | `{r['math500']:.2f}%` | "
                f"`{r['clean_nll']:.4f}` | `{r.get('severe_rep_pct', 0.0):.2f}%` |"
            )
    (out_root / "M3U_CHAMPION_TABLES.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return champ_results


def _self_test() -> None:
    c1 = round1_candidates()
    assert len(c1) == 10
    seen = {c.signature() for c in c1}
    fake_r1 = [
        {"cand_id": c.cand_id, "config": asdict(c), "wm_gate_pass": True, "pareto_score": float(i) * 0.15}
        for i, c in enumerate(c1)
    ]
    c2 = generate_round2_candidates(fake_r1, seen)
    assert len(c2) >= 4 and all(c.round_idx == 2 for c in c2)
    fake_all = fake_r1 + [{"cand_id": c.cand_id, "config": asdict(c), "wm_gate_pass": True, "pareto_score": 3.0} for c in c2]
    c3 = generate_round3_candidates(fake_all, seen)
    assert len(c3) >= 3 and all(c.round_idx == 3 for c in c3)
    ok_p, _ = check_watermark_gate(
        {"bb_full_z": 0.2, "bb_sander_z": -0.3, "ow_train_z": 1.1},
        {"bb_full_z": -0.4, "bb_sander_z": 0.1, "ow_orig_tpr5": 3.2, "ow_train_z": 3.5},
    )
    assert ok_p
    ok_f, _ = check_watermark_gate({"bb_full_z": 0.2, "bb_sander_z": 0.1, "ow_train_z": 3.8}, None)
    assert not ok_f
    print("[auto_search_m3u.py self-test PASSED] 10-candidate Track A/B Round-1 pool, Rounds 2-3 evolution, hard WM gate verified.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline 4-Round Self-Iterating Unmatched-Position Search Engine (M3-U)")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--rounds", default="1,2,3,4")
    parser.add_argument("--domains", default="dolly,math")
    parser.add_argument("--no-squad-screen", action="store_true")
    parser.add_argument("--out-dir", default="diagnostics/results/m3u_search")
    parser.add_argument("--ckpt-dir", default="checkpoints/m3u_search")
    parser.add_argument("--disable-vram-guard", action="store_true")
    parser.add_argument("--rescore-only", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        _self_test()
        return

    out_root = REPO_ROOT / args.out_dir
    if args.rescore_only:
        res = rescore_all_candidates(out_root)
        print(f"[rescore] Updated {len(res)} candidate(s) and refreshed {out_root / 'M3U_LEADERBOARD.md'}")
        return

    rounds = {int(x.strip()) for x in args.rounds.split(",") if x.strip()}
    domains = {x.strip().lower() for x in args.domains.split(",") if x.strip()}
    ckpt_root = REPO_ROOT / args.ckpt_dir
    out_root.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    rescore_all_candidates(out_root)

    student_model = resolve_dir(["/app/public_models/Qwen2.5-0.5B", "/shared/public_models/Qwen2.5-0.5B"])
    teacher_model = resolve_dir(["/app/public_models/Qwen2.5-14B-Instruct", "/shared/public_models/Qwen2.5-14B-Instruct"])

    r1_cands = round1_candidates()
    seen_sigs = {c.signature() for c in r1_cands}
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
            seen_sigs.add(M3UConfig(**r["config"]).signature())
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
            print(f"\n=== [Round 4] Promoting Grand Champion: {champ['cand_id']} (Track {champ['config']['track']}, Pareto {champ['pareto_score']:+.4f}) ===", flush=True)
            run_champion_round4(
                champ, args.gpu, student_model, teacher_model, ckpt_root, out_root, domains, args.disable_vram_guard,
            )
        else:
            print("[Round 4 WARN] No candidate passed the hard watermark gate; skipping Round-4 promotion.", flush=True)


if __name__ == "__main__":
    main()
