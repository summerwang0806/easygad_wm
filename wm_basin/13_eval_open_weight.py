#!/usr/bin/env python3
"""Step 13: Full Open-Weight (Parameter-Level White-Box) Detection (Sander et al., NeurIPS 2024;
Chang et al., 2026, Tab. 7 & Tab. 19).

Evaluates every suspect checkpoint with single-pass Teacher-Forcing (NO autoregressive generation):
  - Greedy top-1 next-token predictions on keyed teacher traces, scored under exact CUDA-RNG
    KGW greenlists (k*=15485863, gamma=0.5) with unique (prev_token, pred_token) deduplication.
  - Reports BOTH trace regimes:
      1. `orig.` (Held-out teacher traces): `<work-dir>/teacher_bank/key_0000_15485863.jsonl`
         (512 traces -> 64 disjoint windows of 8 traces).
      2. `train` (Distillation training traces / upper bound):
         `data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet`
         (1,600 traces -> 100 disjoint windows of 16 traces).
  - Outputs per-window TPR@5%/1%/0.1% and pooled Center z / -log10 p to:
      `wm_basin/results/open_weight_summary.md` & `.json`.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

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

Z_THRESHOLDS = {
    "5%": 1.6448536269514722,
    "1%": 2.3263478740408408,
    "0.1%": 3.090232306167813,
}

DEFAULT_TARGET_MODELS = [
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


def load_basin_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "wm_basin_plot11", ROOT / "wm_basin" / "11_plot_watermark_basins.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def neg_log10_p_from_z(z: float) -> float:
    if not math.isfinite(z):
        return 0.0
    if z < 8.0:
        p = 0.5 * math.erfc(z / math.sqrt(2.0))
        return max(0.0, -math.log10(max(p, 1e-300)))
    ln_p = -0.5 * z * z - math.log(z * math.sqrt(2.0 * math.pi))
    return max(0.0, -ln_p / math.log(10.0))


def load_traces_from_jsonl(path: Path, max_traces: int) -> list[tuple[Any, str]]:
    rows = read_jsonl(path)[:max_traces]
    out: list[tuple[Any, str]] = []
    for r in rows:
        msgs = r.get("messages") or r.get("content")
        resp = r.get("response") or r.get("teacher_response") or ""
        if msgs and resp:
            out.append((msgs, resp))
    return out


def load_traces_from_parquet(path: Path, max_traces: int) -> list[tuple[Any, str]]:
    tbl = pq.read_table(str(path), columns=["content", "teacher_response"])
    contents = tbl["content"].to_pylist()[:max_traces]
    resps = tbl["teacher_response"].to_pylist()[:max_traces]
    return [(m, r) for m, r in zip(contents, resps) if m and r]


class TraceBank:
    """Pre-tokenized teacher-forcing trace bank + exact CUDA-RNG KGW greenlist table."""

    def __init__(
        self,
        name: str,
        traces: list[tuple[Any, str]],
        tokenizer: Any,
        vocab_size: int,
        hash_key: int,
        gamma: float,
        max_prompt_tokens: int,
        max_response_tokens: int,
        traces_per_window: int,
        device: str,
    ) -> None:
        self.name = name
        self.vocab_size = vocab_size
        self.gamma = gamma
        self.traces_per_window = traces_per_window
        self.device = device

        examples: list[tuple[list[int], int, int]] = []  # (input_ids, resp_start, resp_len)
        unique_prev: set[int] = set()
        for msgs, resp in traces:
            prompt_text = render_prompt_with_fallback(tokenizer, msgs)
            p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)[:max_prompt_tokens]
            r_ids = tokenizer.encode(resp, add_special_tokens=False)[:max_response_tokens]
            if len(r_ids) < 2:
                continue
            full_ids = p_ids + r_ids
            resp_start = len(p_ids)
            for tid in r_ids[:-1]:
                if 0 <= tid < vocab_size:
                    unique_prev.add(int(tid))
            examples.append((full_ids, resp_start, len(r_ids)))

        self.examples = examples
        self.num_windows = len(examples) // traces_per_window
        sorted_prev = sorted(unique_prev)
        self.prev_to_row = {tid: i for i, tid in enumerate(sorted_prev)}

        t0 = time.time()
        greenlist_size = max(1, int(vocab_size * gamma))
        gen = torch.Generator(device=device)
        green_table = torch.zeros((len(sorted_prev), vocab_size), dtype=torch.bool, device=device)
        for row_idx, prev_tid in enumerate(sorted_prev):
            seed = (hash_key * int(prev_tid)) % (2**63 - 1)
            gen.manual_seed(seed)
            g_ids = torch.randperm(vocab_size, device=device, generator=gen)[:greenlist_size]
            green_table[row_idx, g_ids] = True
        self.green_table = green_table
        print(
            f"[open_weight:{name}] Ready: {len(examples)} traces ({self.num_windows} windows x {traces_per_window}), "
            f"{len(sorted_prev):,} unique prev tokens, green_table built in {time.time() - t0:.1f}s",
            flush=True,
        )

    @torch.no_grad()
    def evaluate_model(
        self,
        model: Any,
        pad_id: int,
        batch_size: int,
        wn_patch: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        n_used = self.num_windows * self.traces_per_window
        examples = self.examples[:n_used]

        # Collect (prev_tid, pred_tid, is_green) per trace
        trace_pairs: list[list[tuple[int, int, bool]]] = []
        for start in range(0, len(examples), batch_size):
            chunk = examples[start : start + batch_size]
            max_len = max(len(x[0]) for x in chunk)
            bsz = len(chunk)
            input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=self.device)
            attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=self.device)
            for i, (ids, _, _) in enumerate(chunk):
                input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.device)
                attn_mask[i, : len(ids)] = 1

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=input_ids, attention_mask=attn_mask).logits

            for i, (ids, r_start, r_len) in enumerate(chunk):
                # Predict r_ids[1:] from positions [r_start .. r_start + r_len - 2]
                pos_lo = r_start
                pos_hi = r_start + r_len - 1
                prev_tids = ids[pos_lo:pos_hi]
                sub_logits = logits[i, pos_lo:pos_hi, : self.vocab_size]

                if wn_patch is not None:
                    # Apply exact ACL WN RuleTable bias subtraction (matches 11_plot_watermark_basins.py)
                    sub_logits = sub_logits.float() - wn_patch["global_bias"]
                    prefix_scores = wn_patch["prefix_scores"]
                    max_prefix = wn_patch["max_prefix"]
                    strength = wn_patch["strength"]
                    if max_prefix > 0:
                        for t_idx in range(len(prev_tids)):
                            ctx = tuple(ids[max(0, pos_lo + t_idx + 1 - max_prefix) : pos_lo + t_idx + 1])
                            for length in range(1, len(ctx) + 1):
                                match = prefix_scores.get(ctx[-length:])
                                if match is not None:
                                    weight, scores = match
                                    if weight:
                                        for tok_id, val in scores.items():
                                            if 0 <= tok_id < self.vocab_size and val:
                                                sub_logits[t_idx, tok_id] -= strength * float(weight) * float(val)

                preds = sub_logits.argmax(dim=-1)
                row_idxs = torch.tensor(
                    [self.prev_to_row[pt] for pt in prev_tids], dtype=torch.long, device=self.device
                )
                greens = self.green_table[row_idxs, preds].cpu().tolist()
                pred_list = preds.cpu().tolist()
                trace_pairs.append(list(zip(prev_tids, pred_list, greens)))

        win_z: list[float] = []
        pooled_seen: set[tuple[int, int]] = set()
        pooled_green = 0
        pooled_total = 0

        for w in range(self.num_windows):
            w_seen: set[tuple[int, int]] = set()
            w_green = 0
            w_total = 0
            for t_pairs in trace_pairs[w * self.traces_per_window : (w + 1) * self.traces_per_window]:
                for pt, ct, is_g in t_pairs:
                    pair = (pt, ct)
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
            z = (
                (w_green - self.gamma * w_total) / math.sqrt(self.gamma * (1.0 - self.gamma) * w_total)
                if w_total > 0
                else 0.0
            )
            win_z.append(float(z))

        z_arr = np.array(win_z, dtype=np.float64)
        pooled_z = (
            (pooled_green - self.gamma * pooled_total)
            / math.sqrt(self.gamma * (1.0 - self.gamma) * pooled_total)
            if pooled_total > 0
            else 0.0
        )
        tprs = {k: float((z_arr >= thr).mean() * 100.0) for k, thr in Z_THRESHOLDS.items()}
        return {
            "num_windows": self.num_windows,
            "tpr_5pct": round(tprs["5%"], 2),
            "tpr_1pct": round(tprs["1%"], 2),
            "tpr_01pct": round(tprs["0.1%"], 2),
            "center_z": round(float(pooled_z), 4),
            "neg_log10_p": round(neg_log10_p_from_z(pooled_z), 4),
            "unique_green": int(pooled_green),
            "unique_total": int(pooled_total),
        }


def load_wn_patch(entry: dict[str, Any], vocab_size: int, device: str) -> dict[str, Any] | None:
    if "wn_rules" not in entry:
        return None
    from baseline_acl.inverse_watermark import RuleTable

    rp = Path(entry["wn_rules"])
    if not rp.is_absolute():
        rp = ROOT / rp
    rules = RuleTable.load(rp)
    strength = float(entry.get("wn_strength", 2.5))
    global_bias = torch.zeros((vocab_size,), dtype=torch.float32)
    for tok_id, val in rules.global_scores.items():
        if 0 <= tok_id < vocab_size and val:
            global_bias[tok_id] = strength * float(val)
    return {
        "global_bias": global_bias.to(device=device),
        "prefix_scores": rules.prefix_scores,
        "max_prefix": int(rules.max_prefix),
        "strength": strength,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", type=Path, default=Path("wm_basin_work"))
    p.add_argument("--models", nargs="+", default=None, help="Model names from 11_plot_watermark_basins.DEFAULT_MODELS")
    p.add_argument("--teacher-model", type=str, default=DEFAULT_TEACHER_MODEL)
    p.add_argument("--orig-traces", type=Path, default=None, help="Held-out teacher traces JSONL")
    p.add_argument(
        "--train-parquet",
        type=Path,
        default=ROOT / "data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet",
        help="Distillation training traces parquet (upper bound)",
    )
    p.add_argument("--orig-max-traces", type=int, default=512)
    p.add_argument("--orig-per-window", type=int, default=8)
    p.add_argument("--train-max-traces", type=int, default=1600)
    p.add_argument("--train-per-window", type=int, default=16)
    p.add_argument("--max-prompt-tokens", type=int, default=512)
    p.add_argument("--max-response-tokens", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--hash-key", type=int, default=DEFAULT_TRUE_KEY)
    p.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    p.add_argument("--out-dir", type=Path, default=Path("wm_basin/results"))
    p.add_argument(
        "--merge-existing",
        action="store_true",
        help="Merge newly evaluated --models into existing open_weight_summary.json/.md instead of overwriting",
    )
    args = p.parse_args()

    mod11 = load_basin_module()
    registry: dict[str, dict[str, Any]] = mod11.DEFAULT_MODELS
    target_names = args.models if args.models else [m for m in DEFAULT_TARGET_MODELS if m in registry]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model, trust_remote_code=True)
    vocab_size = len(tokenizer)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    orig_path = args.orig_traces or (args.work_dir / "teacher_bank" / f"key_0000_{args.hash_key}.jsonl")
    orig_bank = TraceBank(
        name="orig",
        traces=load_traces_from_jsonl(orig_path, args.orig_max_traces),
        tokenizer=tokenizer,
        vocab_size=vocab_size,
        hash_key=args.hash_key,
        gamma=args.gamma,
        max_prompt_tokens=args.max_prompt_tokens,
        max_response_tokens=args.max_response_tokens,
        traces_per_window=args.orig_per_window,
        device=device,
    )
    train_bank = TraceBank(
        name="train",
        traces=load_traces_from_parquet(args.train_parquet, args.train_max_traces),
        tokenizer=tokenizer,
        vocab_size=vocab_size,
        hash_key=args.hash_key,
        gamma=args.gamma,
        max_prompt_tokens=args.max_prompt_tokens,
        max_response_tokens=args.max_response_tokens,
        traces_per_window=args.train_per_window,
        device=device,
    )

    results: list[dict[str, Any]] = []
    for name in target_names:
        entry = registry[name]
        ckpt_path = mod11.resolve_checkpoint_path(entry["path"])
        if not Path(ckpt_path).exists():
            print(f"[SKIP] Missing checkpoint for {name}: {ckpt_path}", flush=True)
            continue

        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(
            ckpt_path, torch_dtype=torch.bfloat16, trust_remote_code=True
        ).to(device).eval()
        wn_patch = load_wn_patch(entry, vocab_size, device)

        orig_res = orig_bank.evaluate_model(model, pad_id, args.batch_size, wn_patch=wn_patch)
        train_res = train_bank.evaluate_model(model, pad_id, args.batch_size, wn_patch=wn_patch)
        del model
        gc.collect()
        torch.cuda.empty_cache()

        row = {"model": name, "label": entry.get("label", name), "orig": orig_res, "train": train_res}
        results.append(row)
        print(
            f"[open_weight] {name:34s} | "
            f"orig TPR@5/1/0.1={orig_res['tpr_5pct']:5.1f}/{orig_res['tpr_1pct']:5.1f}/{orig_res['tpr_01pct']:5.1f}% "
            f"(z={orig_res['center_z']:+5.2f}, nlp={orig_res['neg_log10_p']:5.2f}) | "
            f"train TPR@5/1/0.1={train_res['tpr_5pct']:5.1f}/{train_res['tpr_1pct']:5.1f}/{train_res['tpr_01pct']:5.1f}% "
            f"(z={train_res['center_z']:+5.2f}, nlp={train_res['neg_log10_p']:5.2f}) [{time.time() - t0:.1f}s]",
            flush=True,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "open_weight_summary.json"
    if args.merge_existing and json_path.exists():
        import json as _json

        prev_doc = _json.loads(json_path.read_text(encoding="utf-8"))
        prev_map = {r["model"]: r for r in prev_doc.get("results", [])}
        for r in results:
            prev_map[r["model"]] = r
        order = [m for m in DEFAULT_TARGET_MODELS if m in prev_map]
        extras = [m for m in prev_map if m not in order]
        results = [prev_map[m] for m in order + extras]

    cfg_dump = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    write_json(json_path, {"config": cfg_dump, "results": results})

    lines = [
        "# Open-Weight Parameter-Level White-Box Detection (Sander et al., NeurIPS 2024; Chang et al., 2026)",
        "",
        "| Model | Orig TPR@5% | Orig TPR@1% | Orig TPR@0.1% | Orig $z$ | Orig $-\\log_{10} p$ | Train TPR@5% | Train TPR@1% | Train TPR@0.1% | Train $z$ | Train $-\\log_{10} p$ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        o, tr = r["orig"], r["train"]
        lines.append(
            f"| `{r['model']}` | {o['tpr_5pct']:.1f}% | {o['tpr_1pct']:.1f}% | {o['tpr_01pct']:.1f}% | "
            f"`{o['center_z']:+.2f}` | `{o['neg_log10_p']:.2f}` | "
            f"{tr['tpr_5pct']:.1f}% | {tr['tpr_1pct']:.1f}% | {tr['tpr_01pct']:.1f}% | "
            f"`{tr['center_z']:+.2f}` | `{tr['neg_log10_p']:.2f}` |"
        )
    md_path = args.out_dir / "open_weight_summary.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[open_weight] Saved summary -> {md_path}", flush=True)


if __name__ == "__main__":
    main()
