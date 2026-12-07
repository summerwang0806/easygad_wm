#!/usr/bin/env python3
"""Experiment H1: (prev n-gram, token) retention analysis, KGW greenlist breakdown, and stratification.

For each paraphrased dataset aligned row-by-row with the original KGW-watermarked teacher dataset:
  1. Computes (prev n-gram, token) pair retention rate for n = 1, 2, 3 (both raw token-occurrence
     and per-sample unique-pair deduplicated).
  2. Using the true KGW key k*=15485863 greenlist (EVALUATION ONLY — never used for stratification
     or any data modification!), decomposes n=1 pairs in the paraphrased text into:
       - RETAINED pairs: (y_{t-1}, y_t) that appeared in the same row's original watermarked text
       - MODIFIED pairs: (y_{t-1}, y_t) newly introduced by paraphrasing
     and computes greenlist hit rate, z-score, and -log10(p) for both subsets (raw & corpus-dedup).
  3. Optionally stratifies samples strictly by n=1 retention rate (key-free!) into Low / Mid / High
     tertiles of equal sample size, writing 7-column EasyGAD training parquets + an equal-sized
     random Clean-UP subsample control if `--clean-control-parquet` is provided.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from diagnostics.common.metrics import neg_log10_p_from_z, write_json_atomic
from wm_basin.core import DEFAULT_GAMMA, DEFAULT_TEACHER_MODEL, DEFAULT_TRUE_KEY


def extract_ngram_pairs(ids: Sequence[int], n: int) -> list[tuple[tuple[int, ...], int]]:
    """Return all (prev n-gram tuple, current token) pairs for sequence `ids`."""
    if len(ids) <= n:
        return []
    return [(tuple(ids[i - n : i]), int(ids[i])) for i in range(n, len(ids))]


def compute_retention_for_sample(orig_ids: Sequence[int], para_ids: Sequence[int], n: int) -> dict[str, float | int]:
    """Compute raw and unique-pair retention rates for a single (orig, para) pair."""
    para_pairs = extract_ngram_pairs(para_ids, n)
    if not para_pairs:
        return {"raw_retained": 0, "raw_total": 0, "raw_rate": 0.0, "uniq_retained": 0, "uniq_total": 0, "uniq_rate": 0.0}
    orig_set = set(extract_ngram_pairs(orig_ids, n))
    raw_ret = sum(1 for p in para_pairs if p in orig_set)
    para_uniq = set(para_pairs)
    uniq_ret = sum(1 for p in para_uniq if p in orig_set)
    return {
        "raw_retained": raw_ret,
        "raw_total": len(para_pairs),
        "raw_rate": raw_ret / len(para_pairs),
        "uniq_retained": uniq_ret,
        "uniq_total": len(para_uniq),
        "uniq_rate": uniq_ret / len(para_uniq),
    }


def z_and_nlp(green: int, total: int, gamma: float) -> dict[str, Any]:
    if total <= 0:
        return {"green": 0, "total": 0, "green_rate": None, "z_score": None, "neg_log10_p": None}
    z = (green - gamma * total) / math.sqrt(gamma * (1.0 - gamma) * total)
    return {
        "green": int(green),
        "total": int(total),
        "green_rate": float(green / total),
        "z_score": float(z),
        "neg_log10_p": neg_log10_p_from_z(z),
    }


def score_pairs_with_kgw_greenlist(
    pair_counts_retained: Counter[tuple[int, int]],
    pair_counts_modified: Counter[tuple[int, int]],
    vocab_size: int,
    hash_key: int,
    gamma: float,
    device_str: str,
) -> dict[str, Any]:
    """Evaluate exact CUDA-RNG KGW greenlist hit rates on retained vs modified n=1 pairs (EVAL ONLY)."""
    import torch

    device = torch.device(device_str)
    all_pairs = set(pair_counts_retained.keys()) | set(pair_counts_modified.keys())
    by_prev: dict[int, list[int]] = {}
    for prev_tid, curr_tid in all_pairs:
        if 0 <= prev_tid < vocab_size and 0 <= curr_tid < vocab_size:
            by_prev.setdefault(prev_tid, []).append(curr_tid)

    greenlist_size = max(1, int(vocab_size * gamma))
    gen = torch.Generator(device=device)
    is_green_map: dict[tuple[int, int], bool] = {}

    t0 = time.time()
    for prev_tid, curr_list in by_prev.items():
        seed = (int(hash_key) * int(prev_tid)) % (2**63 - 1)
        gen.manual_seed(seed)
        green_ids = torch.randperm(vocab_size, device=device, generator=gen)[:greenlist_size]
        mask = torch.zeros(vocab_size, dtype=torch.bool, device=device)
        mask[green_ids] = True
        flags = mask[torch.tensor(curr_list, dtype=torch.long, device=device)].tolist()
        for curr_tid, flag in zip(curr_list, flags):
            is_green_map[(prev_tid, curr_tid)] = bool(flag)

    def _agg(counter: Counter[tuple[int, int]]) -> dict[str, Any]:
        raw_g = sum(cnt for pair, cnt in counter.items() if is_green_map.get(pair, False))
        raw_n = sum(counter.values())
        dedup_g = sum(1 for pair in counter if is_green_map.get(pair, False))
        dedup_n = len(counter)
        return {
            "raw": z_and_nlp(raw_g, raw_n, gamma),
            "dedup": z_and_nlp(dedup_g, dedup_n, gamma),
        }

    combined = pair_counts_retained + pair_counts_modified
    return {
        "device_used": str(device),
        "unique_prev_tokens_scored": len(by_prev),
        "scoring_elapsed_sec": round(time.time() - t0, 2),
        "retained_pairs": _agg(pair_counts_retained),
        "modified_pairs": _agg(pair_counts_modified),
        "all_pairs": _agg(combined),
    }


def analyze_dataset(
    tag: str,
    orig_by_id: dict[str, str],
    para_parquet: Path,
    tokenizer: Any,
    vocab_size: int,
    hash_key: int,
    gamma: float,
    device_str: str,
    max_samples: int | None = None,
    stratify_out_dir: Path | None = None,
    seed: int = 42,
    skip_kgw_score: bool = False,
) -> dict[str, Any]:
    tbl = pq.read_table(str(para_parquet))
    ids_col = tbl["id"].to_pylist()
    resp_col = tbl["teacher_response"].to_pylist()
    n_rows = len(ids_col) if max_samples is None else min(len(ids_col), max_samples)

    per_n_raw_ret = {1: 0, 2: 0, 3: 0}
    per_n_raw_tot = {1: 0, 2: 0, 3: 0}
    per_n_sample_rates: dict[int, list[float]] = {1: [], 2: [], 3: []}
    pair_counts_ret: Counter[tuple[int, int]] = Counter()
    pair_counts_mod: Counter[tuple[int, int]] = Counter()

    row_records: list[dict[str, Any]] = []
    matched_rows = 0
    for row_idx in range(n_rows):
        rid = str(ids_col[row_idx])
        para_resp = resp_col[row_idx]
        orig_resp = orig_by_id.get(rid)
        if not orig_resp or not isinstance(para_resp, str) or not para_resp.strip():
            continue
        matched_rows += 1
        orig_ids = tokenizer.encode(orig_resp, add_special_tokens=False)
        para_ids = tokenizer.encode(para_resp, add_special_tokens=False)

        stats_n: dict[int, dict[str, float | int]] = {}
        for n in (1, 2, 3):
            st = compute_retention_for_sample(orig_ids, para_ids, n)
            stats_n[n] = st
            per_n_raw_ret[n] += int(st["raw_retained"])
            per_n_raw_tot[n] += int(st["raw_total"])
            if st["raw_total"] > 0:
                per_n_sample_rates[n].append(float(st["raw_rate"]))

        # Collect n=1 retained vs modified pairs for KGW greenlist breakdown
        orig_n1_set = {(int(orig_ids[i - 1]), int(orig_ids[i])) for i in range(1, len(orig_ids))}
        for i in range(1, len(para_ids)):
            pair = (int(para_ids[i - 1]), int(para_ids[i]))
            if pair in orig_n1_set:
                pair_counts_ret[pair] += 1
            else:
                pair_counts_mod[pair] += 1

        row_records.append(
            {
                "row_idx": row_idx,
                "id": rid,
                "para_tokens": len(para_ids),
                "orig_tokens": len(orig_ids),
                "ret_n1": float(stats_n[1]["raw_rate"]),
                "ret_n2": float(stats_n[2]["raw_rate"]),
                "ret_n3": float(stats_n[3]["raw_rate"]),
                "n1_total": int(stats_n[1]["raw_total"]),
            }
        )

    retention_summary: dict[str, Any] = {}
    for n in (1, 2, 3):
        arr = np.asarray(per_n_sample_rates[n], dtype=np.float64)
        retention_summary[f"n{n}"] = {
            "corpus_raw_retained": per_n_raw_ret[n],
            "corpus_raw_total": per_n_raw_tot[n],
            "corpus_retention_rate": (per_n_raw_ret[n] / per_n_raw_tot[n]) if per_n_raw_tot[n] > 0 else 0.0,
            "sample_mean": float(arr.mean()) if arr.size else 0.0,
            "sample_std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
            "sample_median": float(np.median(arr)) if arr.size else 0.0,
            "sample_p10": float(np.percentile(arr, 10)) if arr.size else 0.0,
            "sample_p25": float(np.percentile(arr, 25)) if arr.size else 0.0,
            "sample_p75": float(np.percentile(arr, 75)) if arr.size else 0.0,
            "sample_p90": float(np.percentile(arr, 90)) if arr.size else 0.0,
        }

    kgw_breakdown = None
    if not skip_kgw_score:
        kgw_breakdown = score_pairs_with_kgw_greenlist(
            pair_counts_ret, pair_counts_mod, vocab_size, hash_key, gamma, device_str
        )

    # Optional key-free tertile stratification strictly by n=1 retention rate
    strata_meta: dict[str, Any] = {}
    if stratify_out_dir is not None and row_records:
        stratify_out_dir.mkdir(parents=True, exist_ok=True)
        rng = random.Random(seed)
        # Deterministic random tie-breaker so identical retention values split evenly
        indexed = [(r["ret_n1"], rng.random(), r) for r in row_records]
        indexed.sort(key=lambda x: (x[0], x[1]))
        ordered = [x[2] for x in indexed]
        per_stratum = len(ordered) // 3
        splits = {
            "low": ordered[:per_stratum],
            "mid": ordered[per_stratum : 2 * per_stratum],
            "high": ordered[2 * per_stratum : 3 * per_stratum],
        }
        for s_name, s_rows in splits.items():
            row_indices = [r["row_idx"] for r in s_rows]
            sub_tbl = tbl.take(pa.array(row_indices, type=pa.int64()))
            out_pq = stratify_out_dir / f"{tag}_{s_name}_train.parquet"
            pq.write_table(sub_tbl, str(out_pq))
            rets = np.asarray([r["ret_n1"] for r in s_rows], dtype=np.float64)
            lens = np.asarray([r["para_tokens"] for r in s_rows], dtype=np.float64)
            strata_meta[s_name] = {
                "parquet": str(out_pq),
                "num_rows": len(s_rows),
                "ret_n1_min": float(rets.min()),
                "ret_n1_max": float(rets.max()),
                "ret_n1_mean": float(rets.mean()),
                "ret_n1_std": float(rets.std(ddof=1)) if len(rets) > 1 else 0.0,
                "mean_para_tokens": float(lens.mean()),
            }

    return {
        "tag": tag,
        "paraphrased_parquet": str(para_parquet),
        "matched_rows": matched_rows,
        "retention": retention_summary,
        "kgw_greenlist_breakdown": kgw_breakdown,
        "strata": strata_meta,
    }


def render_markdown(doc: dict[str, Any]) -> str:
    lines = [
        "# Experiment H1: Local (prev n-gram, token) Retention & KGW Greenlist Decomposition",
        "",
        f"- **Generated (UTC)**: `{doc['generated_at_utc']}`",
        f"- **Original KGW Teacher Parquet**: `{doc['orig_parquet']}`",
        f"- **KGW Evaluation Key (Eval Only)**: `k*={doc['hash_key']}`, `gamma={doc['gamma']}`",
        "- **Note**: Stratification uses ONLY the key-free `n=1` retention rate; `k*` is never used to filter or alter training data.",
        "",
        "## 1. (prev n-gram, token) Retention Rate by Dataset (`n = 1, 2, 3`)",
        "",
        "| Dataset | Rows | `n=1` Corpus Ret. | `n=1` Sample `mean±std` | `n=2` Corpus Ret. | `n=3` Corpus Ret. |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for ds in doc["datasets"]:
        r1, r2, r3 = ds["retention"]["n1"], ds["retention"]["n2"], ds["retention"]["n3"]
        lines.append(
            f"| `{ds['tag']}` | {ds['matched_rows']:,} | `{r1['corpus_retention_rate']*100:.2f}%` | "
            f"`{r1['sample_mean']*100:.2f}±{r1['sample_std']*100:.2f}%` | "
            f"`{r2['corpus_retention_rate']*100:.2f}%` | `{r3['corpus_retention_rate']*100:.2f}%` |"
        )
    lines.append("")

    lines.extend(
        [
            "## 2. KGW Greenlist Hit Rate Decomposition (`n=1`: Retained Pairs vs Modified Pairs)",
            "",
            "| Dataset | Retained Green % (raw) | Retained $z$ (dedup) | Modified Green % (raw) | Modified $z$ (dedup) | All Green % (raw) | All $z$ (dedup) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for ds in doc["datasets"]:
        kb = ds.get("kgw_greenlist_breakdown")
        if not kb:
            continue

        def _g(sub: dict[str, Any]) -> str:
            v = sub["raw"]["green_rate"]
            return f"`{v*100:.2f}%`" if v is not None else "—"

        def _z(sub: dict[str, Any]) -> str:
            z = sub["dedup"]["z_score"]
            nlp = sub["dedup"]["neg_log10_p"]
            return f"`{z:+.2f}` (`-log10p={nlp:.2f}`)" if z is not None else "—"

        lines.append(
            f"| `{ds['tag']}` | {_g(kb['retained_pairs'])} | {_z(kb['retained_pairs'])} | "
            f"{_g(kb['modified_pairs'])} | {_z(kb['modified_pairs'])} | "
            f"{_g(kb['all_pairs'])} | {_z(kb['all_pairs'])} |"
        )
    lines.append("")

    has_strata = any(ds.get("strata") for ds in doc["datasets"])
    if has_strata:
        lines.extend(
            [
                "## 3. Key-Free Tertile Stratification (`n=1` Retention Rate)",
                "",
                "| Dataset | Stratum | Rows | `n=1` Retention Range | `n=1` Mean ± Std | Mean Tokens | Parquet |",
                "|---|---|---:|---:|---:|---:|---|",
            ]
        )
        for ds in doc["datasets"]:
            for s_name in ("low", "mid", "high"):
                st = ds.get("strata", {}).get(s_name)
                if not st:
                    continue
                lines.append(
                    f"| `{ds['tag']}` | `{s_name}` | {st['num_rows']:,} | "
                    f"`{st['ret_n1_min']*100:.1f}%–{st['ret_n1_max']*100:.1f}%` | "
                    f"`{st['ret_n1_mean']*100:.2f}±{st['ret_n1_std']*100:.2f}%` | "
                    f"`{st['mean_para_tokens']:.1f}` | `{st['parquet']}` |"
                )
        lines.append("")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--orig-parquet",
        type=Path,
        default=REPO_ROOT / "data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet",
    )
    p.add_argument(
        "--targets",
        nargs="+",
        required=True,
        help="Pairs of tag=parquet_path (e.g. up_dipper=data/...parquet tp=data/...parquet)",
    )
    p.add_argument("--stratify-tag", type=str, default=None, help="Which target tag to stratify into low/mid/high")
    p.add_argument("--strata-out-dir", type=Path, default=REPO_ROOT / "diagnostics/data/h1_strata")
    p.add_argument(
        "--clean-control-parquet",
        type=Path,
        default=None,
        help="Optional Clean-UP parquet to draw a matched-size N/3 random subsample control",
    )
    p.add_argument("--tokenizer", type=str, default=DEFAULT_TEACHER_MODEL)
    p.add_argument("--hash-key", type=int, default=DEFAULT_TRUE_KEY)
    p.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    p.add_argument("--device", type=str, default=None, help="cuda or cpu (defaults to cuda if available)")
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-kgw-score", action="store_true")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "diagnostics/results/exp_h1")
    args = p.parse_args(argv)

    import torch
    from transformers import AutoTokenizer

    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device_str == "cpu" and not args.skip_kgw_score:
        print("[WARN] Running KGW greenlist on CPU; CUDA RNG is required for exact bit-identity.", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    vocab_size = len(tokenizer)

    orig_tbl = pq.read_table(str(args.orig_parquet), columns=["id", "teacher_response"])
    orig_by_id = {
        str(rid): resp
        for rid, resp in zip(orig_tbl["id"].to_pylist(), orig_tbl["teacher_response"].to_pylist())
        if isinstance(resp, str) and resp.strip()
    }

    datasets_out: list[dict[str, Any]] = []
    stratum_size = None
    for spec in args.targets:
        if "=" not in spec:
            raise ValueError(f"Expected tag=path in --targets, got: {spec}")
        tag, path_str = spec.split("=", 1)
        s_dir = args.strata_out_dir if tag == args.stratify_tag else None
        res = analyze_dataset(
            tag=tag,
            orig_by_id=orig_by_id,
            para_parquet=Path(path_str),
            tokenizer=tokenizer,
            vocab_size=vocab_size,
            hash_key=args.hash_key,
            gamma=args.gamma,
            device_str=device_str,
            max_samples=args.max_samples,
            stratify_out_dir=s_dir,
            seed=args.seed,
            skip_kgw_score=args.skip_kgw_score,
        )
        datasets_out.append(res)
        if s_dir is not None and "low" in res["strata"]:
            stratum_size = res["strata"]["low"]["num_rows"]
        print(
            f"[h1_retention] {tag}: rows={res['matched_rows']} | "
            f"n1={res['retention']['n1']['corpus_retention_rate']*100:.2f}% | "
            f"n2={res['retention']['n2']['corpus_retention_rate']*100:.2f}% | "
            f"n3={res['retention']['n3']['corpus_retention_rate']*100:.2f}%",
            flush=True,
        )

    clean_sub_meta = None
    if args.clean_control_parquet and args.clean_control_parquet.exists() and stratum_size:
        c_tbl = pq.read_table(str(args.clean_control_parquet))
        idxs = list(range(c_tbl.num_rows))
        random.Random(args.seed).shuffle(idxs)
        chosen = sorted(idxs[:stratum_size])
        sub_pq = args.strata_out_dir / f"clean_control_sub{stratum_size}_train.parquet"
        args.strata_out_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(c_tbl.take(pa.array(chosen, type=pa.int64())), str(sub_pq))
        clean_sub_meta = {"parquet": str(sub_pq), "num_rows": len(chosen), "seed": args.seed}
        print(f"[h1_retention] Wrote matched-size clean subsample ({len(chosen)} rows) -> {sub_pq}", flush=True)

    doc = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "orig_parquet": str(args.orig_parquet),
        "tokenizer": args.tokenizer,
        "vocab_size": vocab_size,
        "hash_key": int(args.hash_key),
        "gamma": float(args.gamma),
        "seed": int(args.seed),
        "datasets": datasets_out,
        "clean_subsample": clean_sub_meta,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.out_dir / "retention_report.json", doc)
    (args.out_dir / "retention_report.md").write_text(render_markdown(doc) + "\n", encoding="utf-8")
    print(f"[h1_retention] Saved -> {args.out_dir / 'retention_report.md'}", flush=True)


if __name__ == "__main__":
    main()
