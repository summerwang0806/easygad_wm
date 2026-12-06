#!/usr/bin/env python3
"""Step 12: Black-Box Detection (B) — Sander et al. (NeurIPS 2024) Corpus-Filtered Protocol.

Evaluates already-cached suspect generations in `<work-dir>/suspects_mw100/<suspect>/responses_win_*.jsonl`
with ZERO new text generation:
  1. Builds the held-out keyed teacher context set Phi from `<work-dir>/teacher_bank/key_0000_15485863.jsonl`
     (all preceding token IDs appearing in held-out teacher responses, matching simple_1 KGW).
  2. Precomputes the exact CUDA-RNG KGW greenlist bit-identical to `wm_data/kgw.py` for all
     prev_tid in Phi (requiring GPU only for ~2s to match CUDA torch.randperm RNG).
  3. For every suspect model and each of its 100 disjoint audit windows:
       - Keeps a response token y_t ONLY if its preceding token y_{t-1} is in Phi
         AND y_{t-1} does NOT appear in the prompt (Sander et al. 2024 corpus filter).
       - Deduplicates unique (y_{t-1}, y_t) pairs across traces within each window
         (for TPR@10%/5%/1%/0.1%) and across all 100 windows combined (for Pooled z & -log10 p).
  4. Writes `<out-dir>/bb_sander24_summary.md` and `.json`.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wm_basin.core import (
    DEFAULT_GAMMA,
    DEFAULT_TEACHER_MODEL,
    DEFAULT_TRUE_KEY,
    read_jsonl,
    render_prompt_with_fallback,
    write_json,
)

# Exact one-sided standard normal thresholds for alpha = 10%, 5%, 1%, 0.1%
Z_THRESHOLDS = {
    "10%": 1.2815515655446004,
    "5%": 1.6448536269514722,
    "1%": 2.3263478740408408,
    "0.1%": 3.090232306167813,
}

# Default suspects matching our ICML 2027 tables (delta=3 + references + GAD variants + Ours)
DEFAULT_SUSPECTS = [
    "base_qwen25_05b",
    "clean_warmup_control",
    "clean_gad_control",
    "up_dipper_delta3_warmup",
    "tp_delta3_warmup",
    "bl_b4_a1.0_delta3_sft",
    "bl_sira_p25_delta3_sft",
    "kgw_delta3_warmup",
    "bl_label_smoothing_eps0.1_delta3",
    "wn_delta3_warmup_s2.5",
    "bl_npo_s200_b0.1_delta3_warmup",
    "kgw_delta3_gad",
    "bl_prune_10pct_delta3_warmup",
    "bl_prune_20pct_delta3_warmup",
    "up_dipper_delta3_gad",
    "tp_delta3_gad",
    "wn_delta3_gad_s2.5",
    "wd_r3_dual_conf_reg",
]


def neg_log10_p_from_z(z: float) -> float:
    """Accurate -log10(one-sided normal p-value) even for very large z."""
    if not math.isfinite(z):
        return 0.0
    if z <= 0.0:
        p = 0.5 * math.erfc(z / math.sqrt(2.0))
        return max(0.0, -math.log10(max(p, 1e-300)))
    if z < 8.0:
        p = 0.5 * math.erfc(z / math.sqrt(2.0))
        return max(0.0, -math.log10(max(p, 1e-300)))
    # Asymptotic Mill's ratio: log(1 - Phi(z)) ~ -0.5*z^2 - log(z*sqrt(2*pi))
    ln_p = -0.5 * z * z - math.log(z * math.sqrt(2.0 * math.pi))
    return max(0.0, -ln_p / math.log(10.0))


def build_teacher_context_and_greenlists(
    traces_path: Path,
    tokenizer: Any,
    vocab_size: int,
    hash_key: int,
    gamma: float,
    device: str,
) -> tuple[set[int], dict[int, set[int]]]:
    """Extract unique prev_tid from held-out teacher traces and build CUDA-RNG greenlists."""
    rows = read_jsonl(traces_path)
    ctx_set: set[int] = set()
    for r in rows:
        resp = r.get("response") or r.get("teacher_response") or ""
        if not resp:
            continue
        ids = tokenizer.encode(resp, add_special_tokens=False)
        for tid in ids[:-1]:
            if 0 <= tid < vocab_size:
                ctx_set.add(int(tid))

    sorted_prevs = sorted(ctx_set)
    greenlist_size = max(1, int(vocab_size * gamma))
    t0 = time.time()
    print(
        f"[sander24] Precomputing exact {device.upper()} KGW greenlists for {len(sorted_prevs):,} "
        f"teacher contexts (vocab={vocab_size}, key={hash_key}, gamma={gamma})...",
        flush=True,
    )
    gen = torch.Generator(device=device)
    # Keep a compact bool lookup table on CPU for fast O(1) scoring
    prev_to_row = {tid: i for i, tid in enumerate(sorted_prevs)}
    green_table = np.zeros((len(sorted_prevs), vocab_size), dtype=np.bool_)
    for i, prev_tid in enumerate(sorted_prevs):
        seed = (hash_key * int(prev_tid)) % (2**63 - 1)
        gen.manual_seed(seed)
        g_ids = torch.randperm(vocab_size, device=device, generator=gen)[:greenlist_size]
        green_table[i, g_ids.cpu().numpy()] = True
    print(f"[sander24] Greenlist table built in {time.time() - t0:.1f}s ({green_table.nbytes / 1e9:.2f} GB)", flush=True)
    return prev_to_row, green_table


def evaluate_suspect(
    sus_dir: Path,
    tokenizer: Any,
    vocab_size: int,
    prev_to_row: dict[int, int],
    green_table: np.ndarray,
    gamma: float,
) -> dict[str, Any]:
    win_files = sorted(sus_dir.glob("responses_win_*.jsonl"))
    if not win_files:
        raise FileNotFoundError(f"No responses_win_*.jsonl in {sus_dir}")

    win_z: list[float] = []
    win_n: list[int] = []
    pooled_seen: set[tuple[int, int]] = set()
    pooled_green = 0
    pooled_total = 0

    for wf in win_files:
        rows = read_jsonl(wf)
        w_seen: set[tuple[int, int]] = set()
        w_green = 0
        w_total = 0

        for r in rows:
            resp = r.get("response") or ""
            if not resp:
                continue
            msgs = r.get("messages")
            prompt_prevs: set[int] = set()
            if msgs:
                prompt_text = render_prompt_with_fallback(tokenizer, msgs)
                prompt_prevs = set(tokenizer.encode(prompt_text, add_special_tokens=False))

            resp_ids = tokenizer.encode(resp, add_special_tokens=False)
            if len(resp_ids) < 2:
                continue

            for t in range(1, len(resp_ids)):
                prev_tid = resp_ids[t - 1]
                curr_tid = resp_ids[t]
                if curr_tid < 0 or curr_tid >= vocab_size:
                    continue
                row_idx = prev_to_row.get(prev_tid)
                if row_idx is None:
                    continue
                if prev_tid in prompt_prevs:
                    continue

                pair = (prev_tid, curr_tid)
                is_g = bool(green_table[row_idx, curr_tid])
                if pair not in w_seen:
                    w_seen.add(pair)
                    w_total += 1
                    if is_g:
                        w_green += 1
                if pair not in pooled_seen:
                    pooled_seen.add(pair)
                    pooled_total += 1
                    if is_g:
                        pooled_green += 1

        if w_total > 0:
            z = (w_green - gamma * w_total) / math.sqrt(gamma * (1.0 - gamma) * w_total)
        else:
            z = 0.0
        win_z.append(float(z))
        win_n.append(int(w_total))

    z_arr = np.array(win_z, dtype=np.float64)
    if pooled_total > 0:
        pooled_z = (pooled_green - gamma * pooled_total) / math.sqrt(gamma * (1.0 - gamma) * pooled_total)
    else:
        pooled_z = 0.0

    tprs = {k: float((z_arr >= thr).mean() * 100.0) for k, thr in Z_THRESHOLDS.items()}
    return {
        "suspect": sus_dir.name,
        "num_windows": len(win_files),
        "tpr_10pct": round(tprs["10%"], 2),
        "tpr_5pct": round(tprs["5%"], 2),
        "tpr_1pct": round(tprs["1%"], 2),
        "tpr_01pct": round(tprs["0.1%"], 2),
        "mean_window_z": round(float(z_arr.mean()), 4),
        "mean_window_tokens": round(float(np.mean(win_n)), 1),
        "pooled_green": int(pooled_green),
        "pooled_total": int(pooled_total),
        "pooled_z": round(float(pooled_z), 4),
        "pooled_neg_log10_p": round(neg_log10_p_from_z(pooled_z), 4),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", type=Path, default=Path("wm_basin_work"))
    p.add_argument("--suspects-subdir", type=str, default="suspects_mw100")
    p.add_argument("--suspects", nargs="+", default=None, help="Specific suspect names, or 'ALL' to scan directory")
    p.add_argument("--teacher-model", type=str, default=DEFAULT_TEACHER_MODEL)
    p.add_argument("--traces-path", type=Path, default=None)
    p.add_argument("--hash-key", type=int, default=DEFAULT_TRUE_KEY)
    p.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    p.add_argument("--out-dir", type=Path, default=Path("wm_basin/results"))
    args = p.parse_args()

    sus_root = args.work_dir / args.suspects_subdir
    if args.suspects is None:
        target_names = [m for m in DEFAULT_SUSPECTS if (sus_root / m).is_dir()]
    elif args.suspects == ["ALL"]:
        target_names = sorted(d.name for d in sus_root.iterdir() if d.is_dir() and list(d.glob("responses_win_*.jsonl")))
    else:
        target_names = args.suspects

    if not target_names:
        raise FileNotFoundError(f"No suspect directories found under {sus_root}")

    traces_path = args.traces_path or (args.work_dir / "teacher_bank" / f"key_0000_{args.hash_key}.jsonl")
    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model, trust_remote_code=True)
    vocab_size = len(tokenizer)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        print("[WARN] CUDA not available! KGW greenlists on CPU differ from CUDA RNG.", flush=True)

    prev_to_row, green_table = build_teacher_context_and_greenlists(
        traces_path=traces_path,
        tokenizer=tokenizer,
        vocab_size=vocab_size,
        hash_key=args.hash_key,
        gamma=args.gamma,
        device=device,
    )

    results: list[dict[str, Any]] = []
    for name in target_names:
        t0 = time.time()
        sus_dir = sus_root / name
        if not sus_dir.is_dir():
            print(f"[SKIP] Missing {sus_dir}", flush=True)
            continue
        res = evaluate_suspect(sus_dir, tokenizer, vocab_size, prev_to_row, green_table, args.gamma)
        results.append(res)
        print(
            f"[sander24] {name:34s} | TPR@10/5/1/0.1%: "
            f"{res['tpr_10pct']:5.1f}% / {res['tpr_5pct']:5.1f}% / {res['tpr_1pct']:5.1f}% / {res['tpr_01pct']:5.1f}% | "
            f"pooled_z={res['pooled_z']:+6.2f} (-log10p={res['pooled_neg_log10_p']:.2f}, n={res['pooled_total']:,}) "
            f"[{time.time() - t0:.1f}s]",
            flush=True,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg_dump = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    write_json(args.out_dir / "bb_sander24_summary.json", {"config": cfg_dump, "results": results})

    lines = [
        "# Black-Box Detection (Sander et al., NeurIPS 2024 — Corpus-Filtered + Dedup)",
        "",
        "| Suspect | TPR@10% | TPR@5% | TPR@1% | TPR@0.1% | Pooled $z$ | $-\\log_{10} p$ | Pooled Pairs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| `{r['suspect']}` | {r['tpr_10pct']:.1f}% | {r['tpr_5pct']:.1f}% | "
            f"{r['tpr_1pct']:.1f}% | {r['tpr_01pct']:.1f}% | `{r['pooled_z']:+.2f}` | "
            f"`{r['pooled_neg_log10_p']:.2f}` | {r['pooled_total']:,} |"
        )
    md_path = args.out_dir / "bb_sander24_summary.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[sander24] Saved summary -> {md_path}", flush=True)


if __name__ == "__main__":
    main()
