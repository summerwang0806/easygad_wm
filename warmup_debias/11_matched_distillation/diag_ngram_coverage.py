#!/usr/bin/env python3
"""Pure-CPU offline replay measuring Matched Distillation coverage for n=1, 2, 3 contexts.

Given a Dolly-15k training parquet and tokenizer, computes for each `prefix_len` in {1, 2, 3}:
  1. Corpus-wide theoretical ceiling: fraction of content positions whose n-gram prefix appears
     in >= 2 distinct training responses with >= 2 distinct next-token targets.
  2. Actual effective coverage under multiple `(batch_size, match_pool_size)` schedules using
     the exact `PrefixBatchSampler` and `build_matched_pair_plan` from `loss.py`.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_loss_module() -> Any:
    loss_path = Path(__file__).resolve().parent / "loss.py"
    spec = importlib.util.spec_from_file_location("matched_distill_loss_cov", loss_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def compute_corpus_ceiling(examples: list[Any], eos_id: int, prefix_len: int) -> dict[str, Any]:
    """Compute theoretical upper bound of effective coverage across the entire dataset."""
    # For each n-gram prefix: map response_idx -> set of target tokens (or list of targets)
    prefix_resp_targets: dict[Any, dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
    total_positions = 0
    pos_keys: list[tuple[Any, int, int]] = []  # (key, row, target)

    for row_idx, ex in enumerate(examples):
        toks = ex.cond_input_ids
        start = len(toks) - ex.response_len
        start = max(prefix_len, start)
        for t in range(start, len(toks)):
            tgt = toks[t]
            if tgt == eos_id:
                continue
            win = toks[t - prefix_len : t]
            if eos_id in win:
                continue
            key: Any = win[0] if prefix_len == 1 else tuple(win)
            prefix_resp_targets[key][row_idx].add(tgt)
            pos_keys.append((key, row_idx, tgt))
            total_positions += 1

    # A position (key, row, tgt) is matchable if key appears in >= 2 responses;
    # it is effectively coverable (informative) if some OTHER response has a target != tgt.
    matchable = 0
    effective = 0
    # Precompute for each key: total distinct responses, and union of targets across responses
    key_summary: dict[Any, tuple[int, dict[int, set[int]]]] = {
        k: (len(rmap), rmap) for k, rmap in prefix_resp_targets.items()
    }
    # Fast check: for each key, if there are >= 2 distinct targets across other responses, informative.
    key_all_targets: dict[Any, set[int]] = {}
    for k, rmap in prefix_resp_targets.items():
        if len(rmap) >= 2:
            u: set[int] = set()
            for s in rmap.values():
                u.update(s)
            key_all_targets[k] = u

    for key, row_idx, tgt in pos_keys:
        n_resps, rmap = key_summary[key]
        if n_resps < 2:
            continue
        matchable += 1
        all_t = key_all_targets[key]
        if len(all_t) > 1:
            # Verify at least one OTHER response contains a target != tgt
            if any(any(ot != tgt for ot in tset) for r2, tset in rmap.items() if r2 != row_idx):
                effective += 1

    return {
        "total_positions": total_positions,
        "distinct_prefixes": len(prefix_resp_targets),
        "corpus_matchable_pct": round(100.0 * matchable / max(1, total_positions), 2),
        "corpus_effective_ceiling_pct": round(100.0 * effective / max(1, total_positions), 2),
    }


def replay_schedule(
    examples: list[Any],
    eos_id: int,
    pad_id: int,
    prefix_len: int,
    batch_size: int,
    pool_size: int,
    num_partners: int,
    seed: int,
    loss_mod: Any,
) -> dict[str, Any]:
    """Exact CPU replay using PrefixBatchSampler / RandomSampler + build_matched_pair_plan."""
    from warmup_debias.common.data import make_collate_fn

    dl_gen = torch.Generator().manual_seed(seed)
    pair_rng = random.Random(seed + 10_007)
    if pool_size > 0:
        batch_sampler = loss_mod.PrefixBatchSampler(
            examples, batch_size, pool_size, dl_gen, eos_id, include_first_token=True, prefix_len=prefix_len
        )
    else:
        sampler = torch.utils.data.RandomSampler(examples, generator=dl_gen)
        batch_sampler = torch.utils.data.BatchSampler(sampler, batch_size, drop_last=True)

    collate = make_collate_fn(pad_id)
    tot_pos = 0
    tot_cov = 0
    tot_sampled = 0
    tot_pairs = 0
    tot_inf = 0
    for idxs in batch_sampler:
        batch = collate([examples[i] for i in idxs])
        plan = loss_mod.build_matched_pair_plan(
            batch["cond_labels"],
            eos_id,
            input_ids=batch["cond_input_ids"],
            attention_mask=batch["cond_attention_mask"],
            rng=pair_rng,
            num_partners=num_partners,
            include_first_token=True,
            prefix_len=prefix_len,
        )
        st = plan.stats_dict()
        tot_pos += st["positions"]
        tot_cov += st["covered_positions"]
        tot_sampled += st["sampled"]
        tot_pairs += st["total_pairs"]
        tot_inf += st["informative"]

    return {
        "prefix_len": prefix_len,
        "batch_size": batch_size,
        "pool_size": pool_size,
        "num_partners": num_partners,
        "total_positions": tot_pos,
        "matchable_in_batch_pct": round(100.0 * tot_sampled / max(1, tot_pos), 2),
        "effective_coverage_pct": round(100.0 * tot_cov / max(1, tot_pos), 2),
        "informative_pairs": tot_inf,
        "total_pairs": tot_pairs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-file",
        type=Path,
        default=REPO_ROOT / "data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet",
    )
    parser.add_argument("--tokenizer", type=str, default="/app/public_models/Qwen2.5-0.5B")
    parser.add_argument("--prefix-lens", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "diagnostics/results/matched_distillation/ngram_probe",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    from warmup_debias.common.data import WarmupSFTDataset

    loss_mod = _load_loss_module()
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    eos_id = int(tokenizer.eos_token_id)
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else eos_id
    ds = WarmupSFTDataset(args.train_file, tokenizer, max_samples=args.max_samples)
    examples = ds.examples
    print(f"[diag_ngram_cov] Loaded {len(examples):,} responses in {time.time()-t0:.1f}s", flush=True)

    schedules = [
        (8, 0, 1),
        (8, 128, 1),
        (16, 256, 1),
        (16, 1024, 1),
        (32, 2048, 1),
    ]
    # Guard against max_samples < pool_size
    schedules = [(b, p, k) for (b, p, k) in schedules if max(b, p) <= len(examples)]

    ceilings: dict[int, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for n in args.prefix_lens:
        print(f"[diag_ngram_cov] Computing corpus ceiling for n={n}...", flush=True)
        ceilings[n] = compute_corpus_ceiling(examples, eos_id, n)
        for b, p, k in schedules:
            t_s = time.time()
            res = replay_schedule(examples, eos_id, pad_id, n, b, p, k, args.seed, loss_mod)
            res["corpus_effective_ceiling_pct"] = ceilings[n]["corpus_effective_ceiling_pct"]
            res["distinct_prefixes"] = ceilings[n]["distinct_prefixes"]
            rows.append(res)
            print(
                f"  n={n} | B={b:2d}, Pool={p:4d} | matchable={res['matchable_in_batch_pct']:5.2f}% "
                f"| effective={res['effective_coverage_pct']:5.2f}% "
                f"(ceiling={ceilings[n]['corpus_effective_ceiling_pct']:5.2f}%) [{time.time()-t_s:.1f}s]",
                flush=True,
            )

    lines: list[str] = []
    lines.append("# Higher-Order $n$-gram Matched Distillation 离线覆盖率诊断（CPU 回放）")
    lines.append("")
    lines.append(f"- Generated (UTC): `{datetime.now(timezone.utc).isoformat()}`")
    lines.append(f"- Train File: `{args.train_file}` (`{len(examples):,}` responses, `seed={args.seed}`)")
    lines.append("")
    lines.append("## 1. 全数据集理论覆盖上限（跨全部回答）")
    lines.append("")
    lines.append("| $n$ (prefix_len) | 总内容位置数 | 唯一 $n$-gram 前驱数 | 全库可匹配率 | 全库有效覆盖上限 |")
    lines.append("|---:|---:|---:|---:|---:|")
    for n in args.prefix_lens:
        c = ceilings[n]
        lines.append(
            f"| {n} | {c['total_positions']:,} | {c['distinct_prefixes']:,} "
            f"| {c['corpus_matchable_pct']:.2f}% | **{c['corpus_effective_ceiling_pct']:.2f}%** |"
        )
    lines.append("")
    lines.append("## 2. 不同 `(B, Pool)` 组批策略的实际有效覆盖率")
    lines.append("")
    lines.append("| $n$ | Batch $B$ | Pool | 批内可匹配率 | **实际有效覆盖率** | 占全库上限比 | 有效配对数 |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        pct_of_ceil = 100.0 * r["effective_coverage_pct"] / max(1e-6, r["corpus_effective_ceiling_pct"])
        lines.append(
            f"| {r['prefix_len']} | {r['batch_size']} | {r['pool_size']} "
            f"| {r['matchable_in_batch_pct']:.2f}% | **{r['effective_coverage_pct']:.2f}%** "
            f"| {pct_of_ceil:.1f}% | {r['informative_pairs']:,} |"
        )
    lines.append("")

    out_md = args.out_dir / "NGRAM_COVERAGE_REPORT.md"
    out_json = args.out_dir / "ngram_coverage_report.json"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out_json.write_text(
        json.dumps({"ceilings": ceilings, "schedules": rows}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[diag_ngram_cov] Wrote {out_md}", flush=True)


if __name__ == "__main__":
    main()
