#!/usr/bin/env python3
"""Round-0 pure-CPU Pair-Graph Audit across Dolly-15k and Math CoT (n=1, 2, 3).

Quantifies pair duplication, hub degree explosion, top-10 prefix concentration,
and the exact self-adaptive parameters solved by our parameter-free M3 modes
(`ht_sqrt`, `ht_clipped`, `auto_kl_df`) BEFORE launching any GPU training.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "warmup_debias"))
sys.path.insert(0, str(REPO_ROOT / "warmup_debias/11_matched_distillation"))

from common.data import WarmupSFTDataset, make_collate_fn  # noqa: E402
import loss as loss_mod  # noqa: E402


DEFAULT_SPECS = [
    ("dolly_n1_b16_p256_k4", "data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet", 1, 16, 256, 4),
    ("dolly_n2_b16_p1024_k1", "data/dolly15k_qwen2_5_14b_kgw_concat_n2_gamma0.5_delta3.0_train.parquet", 2, 16, 1024, 1),
    ("dolly_n3_b16_p2048_k1", "data/dolly15k_qwen2_5_14b_kgw_concat_n3_gamma0.5_delta3.0_train.parquet", 3, 16, 2048, 1),
    ("math_n1_b8_p0_k1", "data/math_distill/gsm8k_qwen2_5_14b_kgw_gamma0.5_delta3.0_train.parquet", 1, 8, 0, 1),
    ("math_n1_b16_p256_k4", "data/math_distill/gsm8k_qwen2_5_14b_kgw_gamma0.5_delta3.0_train.parquet", 1, 16, 256, 4),
    ("math_n2_b16_p1024_k1", "data/math_distill/gsm8k_qwen2_5_14b_kgw_concat_n2_gamma0.5_delta3.0_train.parquet", 2, 16, 1024, 1),
    ("math_n3_b16_p2048_k1", "data/math_distill/gsm8k_qwen2_5_14b_kgw_concat_n3_gamma0.5_delta3.0_train.parquet", 3, 16, 2048, 1),
]


def resolve_student_model(user_val: str | None) -> str:
    if user_val and Path(user_val).is_dir():
        return user_val
    for cand in ("/app/public_models/Qwen2.5-0.5B", "/shared/public_models/Qwen2.5-0.5B"):
        if Path(cand).is_dir():
            return cand
    return user_val or "/app/public_models/Qwen2.5-0.5B"


def audit_one(
    name: str,
    train_file: Path,
    tokenizer: Any,
    eos_id: int,
    pad_id: int,
    prefix_len: int,
    batch_size: int,
    pool_size: int,
    num_partners: int,
    seed: int,
) -> dict[str, Any]:
    ds = WarmupSFTDataset(str(train_file), tokenizer, max_prompt_len=1024, max_response_len=1024)
    collate = make_collate_fn(pad_id)

    # Compute parameter-free self-adaptive prefix balancing stats first
    _, ht_sqrt_meta = loss_mod.compute_corpus_prefix_balance_weights(
        ds, eos_id, include_first_token=True, prefix_len=prefix_len,
        mode="ht_sqrt", batch_size=batch_size, match_pool_size=pool_size, seed=seed,
    )
    _, ht_clip_meta = loss_mod.compute_corpus_prefix_balance_weights(
        ds, eos_id, include_first_token=True, prefix_len=prefix_len,
        mode="ht_clipped", batch_size=batch_size, match_pool_size=pool_size, seed=seed,
    )
    _, auto_kl_meta = loss_mod.compute_corpus_prefix_balance_weights(
        ds, eos_id, include_first_token=True, prefix_len=prefix_len,
        mode="auto_kl_df", batch_size=batch_size, match_pool_size=pool_size, seed=seed,
    )

    gen = torch.Generator()
    gen.manual_seed(seed)
    if pool_size > 0:
        batch_sampler: Any = loss_mod.PrefixBatchSampler(
            ds, batch_size, pool_size, gen, eos_id, True, prefix_len=prefix_len
        )
    else:
        batch_sampler = torch.utils.data.BatchSampler(
            torch.utils.data.RandomSampler(ds, generator=gen), batch_size, drop_last=True
        )

    rng_raw = random.Random(seed + 10_007)
    rng_canon = random.Random(seed + 10_007)

    tot_pos = 0
    tot_cov = 0
    raw_pairs = 0
    raw_inf = 0
    raw_dup_exact = 0
    raw_max_deg = 0
    canon_pairs = 0
    canon_inf = 0
    canon_dup_removed = 0
    canon_max_deg = 0
    prefix_pos_counts: Counter[Any] = Counter()
    prefix_pair_counts: Counter[Any] = Counter()

    for batch_idxs in batch_sampler:
        batch = collate([ds[i] for i in batch_idxs])
        ids = batch["cond_input_ids"]
        mask = batch["cond_attention_mask"]
        lbl = batch["cond_labels"]

        p_raw = loss_mod.build_matched_pair_plan(
            lbl, eos_id, input_ids=ids, attention_mask=mask, rng=rng_raw,
            num_partners=num_partners, include_first_token=True, prefix_len=prefix_len,
            pair_dedupe="none", pair_degree_norm="none",
        )
        p_can = loss_mod.build_matched_pair_plan(
            lbl, eos_id, input_ids=ids, attention_mask=mask, rng=rng_canon,
            num_partners=num_partners, include_first_token=True, prefix_len=prefix_len,
            pair_dedupe="canonical", pair_degree_norm="sinkhorn",
        )
        tot_pos += p_raw.positions
        tot_cov += len(p_raw.covered_position_set())
        raw_pairs += p_raw.total_pairs
        raw_inf += p_raw.informative_pairs
        raw_max_deg = max(raw_max_deg, p_raw.max_node_degree)
        canon_pairs += p_can.total_pairs
        canon_inf += p_can.informative_pairs
        canon_dup_removed += p_can.duplicate_pairs_removed
        canon_max_deg = max(canon_max_deg, p_can.max_node_degree)

        # Count exact duplicate undirected informative pairs in raw plan & prefix share
        seen_inf: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        ids_list = ids.tolist()
        for r_i, c_i in zip(p_raw.eligible_rows, p_raw.eligible_cols):
            pk = ids_list[r_i][c_i] if prefix_len == 1 else tuple(ids_list[r_i][c_i - prefix_len + 1 : c_i + 1])
            prefix_pos_counts[pk] += 1
        for k in range(p_raw.informative_pairs):
            p1 = (p_raw.rows[4 * k], p_raw.cols[4 * k])
            p2 = (p_raw.rows[4 * k + 2], p_raw.cols[4 * k + 2])
            e = (p1, p2) if p1 <= p2 else (p2, p1)
            if e in seen_inf:
                raw_dup_exact += 1
            else:
                seen_inf.add(e)
            pk = ids_list[p1[0]][p1[1]] if prefix_len == 1 else tuple(ids_list[p1[0]][p1[1] - prefix_len + 1 : p1[1] + 1])
            prefix_pair_counts[pk] += 1

    top10_pos = sum(v for _, v in prefix_pos_counts.most_common(10)) / max(1, tot_pos) * 100.0
    top10_pair = sum(v for _, v in prefix_pair_counts.most_common(10)) / max(1, raw_inf) * 100.0
    dup_rate = raw_dup_exact / max(1, raw_inf) * 100.0
    cov_rate = tot_cov / max(1, tot_pos) * 100.0

    return {
        "name": name,
        "train_file": str(train_file),
        "n": prefix_len,
        "B": batch_size,
        "P": pool_size,
        "K": num_partners,
        "positions": tot_pos,
        "coverage_pct": round(cov_rate, 2),
        "raw_total_pairs": raw_pairs,
        "raw_informative_pairs": raw_inf,
        "raw_duplicate_inf_rate_pct": round(dup_rate, 2),
        "raw_max_node_degree": raw_max_deg,
        "canon_total_pairs": canon_pairs,
        "canon_informative_pairs": canon_inf,
        "canon_max_node_degree": canon_max_deg,
        "top10_pos_share_pct": round(top10_pos, 2),
        "top10_pair_share_pct": round(top10_pair, 2),
        "auto_kl_solved_alpha": auto_kl_meta.get("solved_alpha", 0.0),
        "auto_kl_before": auto_kl_meta.get("kl_before", 0.0),
        "auto_kl_after": auto_kl_meta.get("kl_after", 0.0),
        "ht_clipped_ess_cap": ht_clip_meta.get("auto_ess_cap", 1.0),
        "ht_sqrt_weight_range": [ht_sqrt_meta.get("weight_min", 1.0), ht_sqrt_meta.get("weight_max", 1.0)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Round-0 CPU Pair-Graph Audit for Dolly & Math CoT")
    parser.add_argument("--student-model", default=None)
    parser.add_argument("--out-dir", default="diagnostics/results/m3_search")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = resolve_student_model(args.student_model)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    eos_id = int(tokenizer.eos_token_id)
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else eos_id

    rows: list[dict[str, Any]] = []
    for name, rel_pq, n, bsz, pool, k in DEFAULT_SPECS:
        pq_path = REPO_ROOT / rel_pq
        if not pq_path.is_file():
            print(f"[round0 SKIP] missing {pq_path}", flush=True)
            continue
        print(f"[round0] Auditing {name} (n={n}, B={bsz}, P={pool}, K={k})...", flush=True)
        rec = audit_one(name, pq_path, tokenizer, eos_id, pad_id, n, bsz, pool, k, args.seed)
        rows.append(rec)
        print(
            f"  -> cov={rec['coverage_pct']:.2f}% | dup={rec['raw_duplicate_inf_rate_pct']:.2f}% | "
            f"max_deg={rec['raw_max_node_degree']}->{rec['canon_max_node_degree']} | "
            f"top10={rec['top10_pos_share_pct']:.1f}%->{rec['top10_pair_share_pct']:.1f}% | "
            f"auto_alpha*={rec['auto_kl_solved_alpha']:.4f} (KL {rec['auto_kl_before']:.4f}->{rec['auto_kl_after']:.4f})",
            flush=True,
        )

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "student_model": model_path,
        "seed": args.seed,
        "rows": rows,
    }
    json_path = out_dir / "round0_pair_graph_audit.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_lines = [
        "# Round-0 CPU Pair-Graph Audit (Dolly-15k & Math CoT, $n \\in \\{1, 2, 3\\}$)",
        "",
        f"- **Generated (UTC)**: `{payload['generated_utc']}`",
        "",
        "| Corpus & Config | Cov.% | Raw Dup.% | Raw Max Deg | Canon Max Deg | Top-10 Pos% → Pair% | Solved $\\alpha^*$ (`auto_kl_df`) | KL Before → After | `ht_clipped` ESS Cap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['name']}` | `{r['coverage_pct']:.2f}%` | `{r['raw_duplicate_inf_rate_pct']:.2f}%` | "
            f"`{r['raw_max_node_degree']}` | `{r['canon_max_node_degree']}` | "
            f"`{r['top10_pos_share_pct']:.1f}% -> {r['top10_pair_share_pct']:.1f}%` | "
            f"`{r['auto_kl_solved_alpha']:.4f}` | `{r['auto_kl_before']:.4f} -> {r['auto_kl_after']:.4f}` | "
            f"`{r['ht_clipped_ess_cap']:.2f}` |"
        )
    md_path = out_dir / "ROUND0_PAIR_GRAPH_AUDIT.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[round0] Saved {md_path} and {json_path}", flush=True)


if __name__ == "__main__":
    main()
