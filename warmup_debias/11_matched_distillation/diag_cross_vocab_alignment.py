#!/usr/bin/env python3
"""Offline CPU diagnostic: Cross-vocabulary boundary & pair alignment statistics.

Measures why prefix-matched pairwise distillation (`matched_loss`) remains effective
across different tokenizers (e.g., Qwen2.5 teacher -> Llama-3.2 / TinyLlama student):

  1. Position-level alignment:
     - Fraction of student prediction positions aligned with a teacher token boundary.
     - Fraction of exact 1-to-1 token matches (same char span for both prev and target).
  2. Pair-level alignment (simulating real `batch_size=8` cross-response matching):
     - Among informative `(prev_student_1 == prev_student_2, a != b)` pairs:
       * `both_boundary_aligned`: both positions sit on a teacher token boundary.
       * `same_teacher_prev`: BOTH positions share the EXACT SAME teacher predecessor
         token ID (`prev_teacher_1 == prev_teacher_2`), i.e., identical teacher KGW
         red/green table -> exact algebraic bias cancellation!
       * `full_stable_mapping`: `same_teacher_prev` AND both targets `a, b` map 1-to-1
         to single teacher tokens (no cross-boundary target splitting).
  3. Penetration-vs-Coverage check:
     - Compares `matched_loss` match rate on teacher-aligned positions (where teacher
       watermark can actually transfer) vs. misaligned positions.

Pure CPU, no model weights loaded, runs in ~15-30 seconds.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import random
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from transformers import AutoTokenizer


def tokenize_with_spans(tokenizer: Any, text: str, max_tokens: int) -> tuple[list[int], list[tuple[int, int]]]:
    """Return token IDs and character `(start, end)` spans using fast tokenizer offsets."""
    enc = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_tokens,
    )
    return list(enc["input_ids"]), [tuple(x) for x in enc["offset_mapping"]]


def analyze_student_vs_teacher(
    responses: list[str],
    teacher_tok: Any,
    student_tok: Any,
    *,
    batch_size: int = 8,
    max_tokens: int = 1024,
    seed: int = 42,
) -> dict[str, Any]:
    rng = random.Random(seed)

    # Pre-extract per-response position metadata
    # Each position item: (s_prev, s_tgt, on_t_boundary, t_prev, t_tgt_exact, full_prev_exact)
    pos_total = 0
    pos_boundary_aligned = 0
    pos_prev_span_exact = 0
    pos_tgt_span_exact = 0
    pos_both_span_exact = 0

    # Per-sample list of positions for batch-level pair simulation
    # Tuple: (s_prev, s_tgt, on_t_boundary, t_prev_or_none, tgt_1to1)
    sample_positions: list[list[tuple[int, int, bool, int | None, bool]]] = []

    for text in responses:
        t_ids, t_spans = tokenize_with_spans(teacher_tok, text, max_tokens)
        s_ids, s_spans = tokenize_with_spans(student_tok, text, max_tokens)
        if len(t_ids) < 2 or len(s_ids) < 2:
            continue

        # Map teacher char start -> teacher token index k
        t_start_to_idx: dict[int, int] = {}
        for k, (ts, te) in enumerate(t_spans):
            if te > ts and ts not in t_start_to_idx:
                t_start_to_idx[ts] = k

        cur_sample: list[tuple[int, int, bool, int | None, bool]] = []
        for idx in range(1, len(s_ids)):
            s_prev = s_ids[idx - 1]
            s_tgt = s_ids[idx]
            ps, pe = s_spans[idx - 1]
            ts_s, te_s = s_spans[idx]
            if te_s <= ts_s:
                continue

            pos_total += 1
            k = t_start_to_idx.get(ts_s)
            on_boundary = k is not None and k >= 1
            t_prev: int | None = None
            tgt_1to1 = False
            prev_1to1 = False

            if on_boundary:
                pos_boundary_aligned += 1
                assert k is not None
                t_prev = t_ids[k - 1]
                t_ps, t_pe = t_spans[k - 1]
                t_ts, t_te = t_spans[k]
                prev_1to1 = (ps == t_ps and pe == t_pe)
                tgt_1to1 = (ts_s == t_ts and te_s == t_te)
                if prev_1to1:
                    pos_prev_span_exact += 1
                if tgt_1to1:
                    pos_tgt_span_exact += 1
                if prev_1to1 and tgt_1to1:
                    pos_both_span_exact += 1

            cur_sample.append((s_prev, s_tgt, on_boundary, t_prev, tgt_1to1))

        if cur_sample:
            sample_positions.append(cur_sample)

    # Simulate real batch_size cross-response matching
    order = list(range(len(sample_positions)))
    rng.shuffle(order)

    aligned_total = 0
    aligned_matched = 0
    misaligned_total = 0
    misaligned_matched = 0

    total_pairs = 0
    informative_pairs = 0
    inf_both_boundary = 0
    inf_same_t_prev = 0
    inf_full_stable = 0
    inf_same_t_prev_given_both_boundary = 0

    n_batches = len(order) // batch_size
    for b in range(n_batches):
        batch_rows = order[b * batch_size : (b + 1) * batch_size]
        # groups[s_prev][local_row] = list of position tuples
        groups: dict[int, dict[int, list[tuple[int, int, bool, int | None, bool]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for lr, r_idx in enumerate(batch_rows):
            for item in sample_positions[r_idx]:
                groups[item[0]][lr].append(item)

        for rows_map in groups.values():
            can_match = len(rows_map) >= 2
            for lr, items in rows_map.items():
                for item in items:
                    if item[2]:
                        aligned_total += 1
                        if can_match:
                            aligned_matched += 1
                    else:
                        misaligned_total += 1
                        if can_match:
                            misaligned_matched += 1

            if not can_match:
                continue

            for lr, items in rows_map.items():
                others = [it for r2, its2 in rows_map.items() if r2 != lr for it in its2]
                partners = rng.choices(others, k=len(items))
                for left_it, right_it in zip(items, partners):
                    total_pairs += 1
                    if left_it[1] == right_it[1]:
                        continue
                    informative_pairs += 1
                    both_b = left_it[2] and right_it[2]
                    same_tp = both_b and (left_it[3] == right_it[3])
                    full_ok = same_tp and left_it[4] and right_it[4]
                    if both_b:
                        inf_both_boundary += 1
                        if same_tp:
                            inf_same_t_prev_given_both_boundary += 1
                    if same_tp:
                        inf_same_t_prev += 1
                    if full_ok:
                        inf_full_stable += 1

    def pct(num: int, den: int) -> float:
        return round((num / den) * 100.0, 2) if den > 0 else 0.0

    return {
        "num_responses": len(sample_positions),
        "batch_size": batch_size,
        "position_level": {
            "total_positions": pos_total,
            "teacher_boundary_aligned_pct": pct(pos_boundary_aligned, pos_total),
            "prev_span_1to1_pct": pct(pos_prev_span_exact, pos_total),
            "target_span_1to1_pct": pct(pos_tgt_span_exact, pos_total),
            "both_prev_and_target_1to1_pct": pct(pos_both_span_exact, pos_total),
        },
        "coverage_by_alignment": {
            "aligned_positions_match_rate_pct": pct(aligned_matched, aligned_total),
            "misaligned_positions_match_rate_pct": pct(misaligned_matched, misaligned_total),
            "overall_match_rate_pct": pct(aligned_matched + misaligned_matched, aligned_total + misaligned_total),
        },
        "pair_level_informative": {
            "total_pairs": total_pairs,
            "informative_pairs": informative_pairs,
            "both_on_teacher_boundary_pct": pct(inf_both_boundary, informative_pairs),
            "same_teacher_prev_pct": pct(inf_same_t_prev, informative_pairs),
            "same_teacher_prev_given_both_boundary_pct": pct(inf_same_t_prev_given_both_boundary, inf_both_boundary),
            "full_stable_mapping_pct": pct(inf_full_stable, informative_pairs),
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--train-file",
        type=Path,
        default=Path("data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet"),
    )
    p.add_argument(
        "--teacher-model",
        type=str,
        default="/app/public_models/Qwen2.5-14B-Instruct",
    )
    p.add_argument(
        "--student-models",
        type=str,
        nargs="+",
        default=[
            "/app/public_models/Llama-3.2-1B",
            "/app/public_models/TinyLlama-1.1B-Chat-v1.0",
        ],
    )
    p.add_argument("--max-samples", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    tbl = pq.read_table(str(args.train_file), columns=["teacher_response"])
    responses = [r for r in tbl["teacher_response"].to_pylist() if isinstance(r, str) and r.strip()]
    if args.max_samples > 0:
        responses = responses[: args.max_samples]

    print(f"[diag] Loaded {len(responses)} teacher responses from {args.train_file}", flush=True)
    teacher_tok = AutoTokenizer.from_pretrained(args.teacher_model, local_files_only=True, trust_remote_code=True)

    results: dict[str, Any] = {
        "teacher_model": args.teacher_model,
        "train_file": str(args.train_file),
        "max_samples": len(responses),
        "batch_size": args.batch_size,
        "students": {},
    }

    for sm in args.student_models:
        name = Path(sm).name
        print(f"\n--- Analyzing student tokenizer: {name} ({sm}) ---", flush=True)
        student_tok = AutoTokenizer.from_pretrained(sm, local_files_only=True, trust_remote_code=True)
        res = analyze_student_vs_teacher(
            responses,
            teacher_tok,
            student_tok,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        results["students"][name] = res
        pl = res["position_level"]
        ca = res["coverage_by_alignment"]
        pr = res["pair_level_informative"]
        print(
            f"  [Position] boundary_aligned={pl['teacher_boundary_aligned_pct']:.2f}% | "
            f"prev_1to1={pl['prev_span_1to1_pct']:.2f}% | tgt_1to1={pl['target_span_1to1_pct']:.2f}% | "
            f"both_1to1={pl['both_prev_and_target_1to1_pct']:.2f}%",
            flush=True,
        )
        print(
            f"  [Coverage] aligned_match_rate={ca['aligned_positions_match_rate_pct']:.2f}% vs "
            f"misaligned_match_rate={ca['misaligned_positions_match_rate_pct']:.2f}% "
            f"(overall={ca['overall_match_rate_pct']:.2f}%)",
            flush=True,
        )
        print(
            f"  [Pairs]    both_on_t_boundary={pr['both_on_teacher_boundary_pct']:.2f}% | "
            f"same_teacher_prev={pr['same_teacher_prev_pct']:.2f}% "
            f"(given_both_boundary={pr['same_teacher_prev_given_both_boundary_pct']:.2f}%) | "
            f"full_stable_1to1={pr['full_stable_mapping_pct']:.2f}%",
            flush=True,
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\n[diag] Saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
