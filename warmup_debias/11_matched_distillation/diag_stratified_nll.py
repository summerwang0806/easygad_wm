#!/usr/bin/env python3
"""Zero-training stratified clean-response NLL, EOS calibration, and Dolly generation diagnostics.

Evaluates existing student checkpoints via teacher-forcing on held-out clean 14B teacher responses
(strictly disjoint from the training set) and stratifies non-EOS conditional content NLL by:
  1. Reference response length quartiles (Q1 Short .. Q4 Long) + Q4 second half
  2. Predecessor token training document frequency df(prev): unseen (0), low (1-100),
     mid (101-5000), high (>5000) — matching M1_M2_REVIEW_20261214.md
  3. Separate EOS / stopping calibration: true-EOS P(EOS) & NLL vs premature non-EOS P(EOS)

Optionally summarizes Dolly-500 generation stopping/length/truncation/repetition statistics
(overall and stratified by reference response length quartiles) from existing `*_dolly_test.jsonl`
files. Supports `--dolly-only` for pure-CPU inspection of existing Dolly outputs.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from warmup_debias.common.data import render_prompt_ids


def _load_loss_module() -> Any:
    loss_path = Path(__file__).resolve().parent / "loss.py"
    spec = importlib.util.spec_from_file_location("matched_distill_loss_diag", loss_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * q
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (s[hi] - s[lo]) * (idx - lo))


def _freq_bin(df: int) -> str:
    if df <= 0:
        return "unseen_0"
    if df <= 100:
        return "low_1_100"
    if df <= 5000:
        return "mid_101_5000"
    return "high_gt5000"


FREQ_BIN_ORDER = ("unseen_0", "low_1_100", "mid_101_5000", "high_gt5000")
QUARTILE_ORDER = ("Q1_short", "Q2_med_short", "Q3_med_long", "Q4_long")


def build_train_prefix_df(
    train_parquet: Path,
    tokenizer: Any,
    eos_id: int,
    max_prompt_len: int,
    max_response_len: int,
    cache_path: Path | None = None,
) -> dict[int, int]:
    """Compute training-set document frequency df(prev) matching PrefixBatchSampler."""
    if cache_path is not None and cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if raw.get("train_parquet") == str(train_parquet) and raw.get("eos_id") == eos_id:
            return {int(k): int(v) for k, v in raw["df"].items()}

    table = pq.read_table(str(train_parquet), columns=["content", "teacher_response"])
    contents = table["content"].to_pylist()
    responses = table["teacher_response"].to_pylist()
    counts: Counter[int] = Counter()
    for msgs, resp in zip(contents, responses):
        if not resp or not isinstance(resp, str):
            continue
        prompt_ids = render_prompt_ids(tokenizer, msgs, max_prompt_len)
        resp_ids = tokenizer.encode(resp, add_special_tokens=False)
        if max_response_len > 0 and len(resp_ids) > max_response_len - 1:
            resp_ids = resp_ids[: max_response_len - 1]
        resp_ids = resp_ids + [eos_id]
        if len(resp_ids) < 2:
            continue
        tokens = prompt_ids + resp_ids
        start = max(1, len(prompt_ids))
        prefixes = {
            tokens[t - 1]
            for t in range(start, len(tokens))
            if tokens[t] != eos_id and tokens[t - 1] != eos_id
        }
        counts.update(prefixes)

    df_map = dict(counts)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {
                    "train_parquet": str(train_parquet),
                    "eos_id": eos_id,
                    "num_distinct_prefixes": len(df_map),
                    "df": {str(k): int(v) for k, v in df_map.items()},
                }
            ),
            encoding="utf-8",
        )
    return df_map


def prepare_clean_eval_items(
    eval_parquet: Path,
    tokenizer: Any,
    eos_id: int,
    max_prompt_len: int,
    max_response_len: int,
    max_samples: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, tuple[int, int]]]:
    """Tokenize held-out clean teacher responses and assign exact reference-length quartiles."""
    cols = pq.ParquetFile(str(eval_parquet)).schema.names
    wanted = [c for c in ("id", "content", "teacher_response") if c in cols]
    table = pq.read_table(str(eval_parquet), columns=wanted)
    ids_col = table["id"].to_pylist() if "id" in wanted else [f"row-{i}" for i in range(table.num_rows)]
    contents = table["content"].to_pylist()
    responses = table["teacher_response"].to_pylist()
    if max_samples is not None and max_samples > 0:
        ids_col = ids_col[:max_samples]
        contents = contents[:max_samples]
        responses = responses[:max_samples]

    items: list[dict[str, Any]] = []
    for ex_id, msgs, resp in zip(ids_col, contents, responses):
        if not resp or not isinstance(resp, str):
            continue
        prompt_ids = render_prompt_ids(tokenizer, msgs, max_prompt_len)
        resp_ids = tokenizer.encode(resp, add_special_tokens=False)
        if max_response_len > 0 and len(resp_ids) > max_response_len - 1:
            resp_ids = resp_ids[: max_response_len - 1]
        content_len = len(resp_ids)
        if content_len < 1:
            continue
        full_resp = resp_ids + [eos_id]
        cond_ids = prompt_ids + full_resp
        items.append(
            {
                "id": str(ex_id),
                "input_ids": cond_ids,
                "prompt_len": len(prompt_ids),
                "content_len": content_len,
                "response_len": len(full_resp),
            }
        )

    # Assign exact rank-based quartiles so each group has ~25% of responses.
    order = sorted(range(len(items)), key=lambda idx: (items[idx]["content_len"], idx))
    n = len(order)
    q_ranges: dict[str, tuple[int, int]] = {}
    for q_idx, q_name in enumerate(QUARTILE_ORDER):
        lo = (q_idx * n) // 4
        hi = ((q_idx + 1) * n) // 4
        lens_q = []
        for pos in range(lo, hi):
            item_idx = order[pos]
            items[item_idx]["quartile"] = q_name
            lens_q.append(items[item_idx]["content_len"])
        q_ranges[q_name] = (min(lens_q) if lens_q else 0, max(lens_q) if lens_q else 0)
    return items, q_ranges


def evaluate_model_stratified_nll(
    model_name: str,
    model_path: str,
    items: list[dict[str, Any]],
    prefix_df: dict[int, int],
    eos_id: int,
    pad_id: int,
    batch_size: int,
    device: str,
    loss_mod: Any,
) -> dict[str, Any]:
    """Run teacher-forcing forward pass for one checkpoint and return stratified NLL & EOS metrics."""
    from transformers import AutoModelForCausalLM

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    # Accumulators
    overall_cond_sum = 0.0
    overall_full_sum = 0.0
    overall_content_toks = 0
    overall_stop_sum = 0.0
    overall_stop_toks = 0

    q_tok_cond_sum: dict[str, float] = {q: 0.0 for q in QUARTILE_ORDER}
    q_tok_full_sum: dict[str, float] = {q: 0.0 for q in QUARTILE_ORDER}
    q_tok_cnt: dict[str, int] = {q: 0 for q in QUARTILE_ORDER}
    q_ex_cond_means: dict[str, list[float]] = {q: [] for q in QUARTILE_ORDER}
    q_ex_full_means: dict[str, list[float]] = {q: [] for q in QUARTILE_ORDER}

    q4_half2_cond_sum = 0.0
    q4_half2_full_sum = 0.0
    q4_half2_tok_cnt = 0
    q4_half2_ex_means: list[float] = []

    freq_cond_sum: dict[str, float] = {b: 0.0 for b in FREQ_BIN_ORDER}
    freq_full_sum: dict[str, float] = {b: 0.0 for b in FREQ_BIN_ORDER}
    freq_tok_cnt: dict[str, int] = {b: 0 for b in FREQ_BIN_ORDER}

    # EOS calibration accumulators
    eos_true_probs: list[float] = []
    eos_true_nlls: list[float] = []
    eos_true_probs_q: dict[str, list[float]] = {q: [] for q in QUARTILE_ORDER}
    eos_true_nlls_q: dict[str, list[float]] = {q: [] for q in QUARTILE_ORDER}

    pre_eos_prob_sum = 0.0
    pre_eos_gt01 = 0
    pre_eos_gt05 = 0
    pre_eos_nll_sum = 0.0
    pre_eos_cnt = 0
    pre_eos_prob_sum_q: dict[str, float] = {q: 0.0 for q in QUARTILE_ORDER}
    pre_eos_cnt_q: dict[str, int] = {q: 0 for q in QUARTILE_ORDER}

    per_example_cond_nll: dict[str, float] = {}
    per_example_q4_half2_nll: dict[str, float] = {}

    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()

    with torch.no_grad():
        for start_idx in range(0, len(items), batch_size):
            batch_items = items[start_idx : start_idx + batch_size]
            max_len = max(len(it["input_ids"]) for it in batch_items)
            bsz = len(batch_items)
            inp = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
            for r, it in enumerate(batch_items):
                L = len(it["input_ids"])
                inp[r, :L] = torch.tensor(it["input_ids"], dtype=torch.long, device=device)
                mask[r, :L] = 1

            with amp_ctx:
                logits = model(input_ids=inp, attention_mask=mask).logits

            for r, it in enumerate(batch_items):
                p_len = it["prompt_len"]
                c_len = it["content_len"]
                r_len = it["response_len"]  # c_len + 1 (last is EOS)
                q_name = it["quartile"]
                ids = it["input_ids"]

                # Position t predicts token ids[t + 1], for t in [p_len - 1, p_len + r_len - 2]
                pos_start = p_len - 1
                pos_end = p_len + r_len - 1  # exclusive
                seq_logits = logits[r, pos_start:pos_end, :].float()  # [r_len, V]
                targets = torch.tensor(ids[p_len : p_len + r_len], dtype=torch.long, device=device)

                lse_non_eos = loss_mod._logsumexp_non_eos(seq_logits, eos_id)
                eta = seq_logits[:, eos_id] - lse_non_eos
                p_eos = torch.sigmoid(eta)
                is_eos = (targets == eos_id).float()
                stop_nll = F.binary_cross_entropy_with_logits(eta, is_eos, reduction="none")

                overall_stop_sum += float(stop_nll.sum().item())
                overall_stop_toks += r_len

                # Content positions: 0 .. c_len - 1
                c_logits = seq_logits[:c_len, :]
                c_targets = targets[:c_len]
                c_lse = lse_non_eos[:c_len]
                c_target_scores = c_logits.gather(1, c_targets.unsqueeze(1)).squeeze(1)
                c_cond_nll = (c_lse - c_target_scores).cpu().tolist()
                c_stop_nll = stop_nll[:c_len].cpu().tolist()
                c_full_nll = [a + b for a, b in zip(c_cond_nll, c_stop_nll)]
                c_p_eos = p_eos[:c_len].cpu().tolist()

                ex_cond_sum = sum(c_cond_nll)
                ex_full_sum = sum(c_full_nll)
                overall_cond_sum += ex_cond_sum
                overall_full_sum += ex_full_sum
                overall_content_toks += c_len

                q_tok_cond_sum[q_name] += ex_cond_sum
                q_tok_full_sum[q_name] += ex_full_sum
                q_tok_cnt[q_name] += c_len
                ex_cond_mean = ex_cond_sum / c_len
                q_ex_cond_means[q_name].append(ex_cond_mean)
                q_ex_full_means[q_name].append(ex_full_sum / c_len)
                per_example_cond_nll[it["id"]] = ex_cond_mean

                if q_name == "Q4_long":
                    mid = c_len // 2
                    h2_cond = c_cond_nll[mid:]
                    h2_full = c_full_nll[mid:]
                    if h2_cond:
                        h2_sum = sum(h2_cond)
                        q4_half2_cond_sum += h2_sum
                        q4_half2_full_sum += sum(h2_full)
                        q4_half2_tok_cnt += len(h2_cond)
                        h2_mean = h2_sum / len(h2_cond)
                        q4_half2_ex_means.append(h2_mean)
                        per_example_q4_half2_nll[it["id"]] = h2_mean

                # Frequency bins by predecessor token ids[p_len - 1 + j]
                for j in range(c_len):
                    prev_tok = ids[p_len - 1 + j]
                    bname = _freq_bin(prefix_df.get(prev_tok, 0))
                    freq_cond_sum[bname] += c_cond_nll[j]
                    freq_full_sum[bname] += c_full_nll[j]
                    freq_tok_cnt[bname] += 1

                # Premature EOS stats on non-EOS positions
                p_sum = sum(c_p_eos)
                pre_eos_prob_sum += p_sum
                pre_eos_nll_sum += sum(c_stop_nll)
                pre_eos_cnt += c_len
                pre_eos_gt01 += sum(1 for p in c_p_eos if p > 0.1)
                pre_eos_gt05 += sum(1 for p in c_p_eos if p > 0.5)
                pre_eos_prob_sum_q[q_name] += p_sum
                pre_eos_cnt_q[q_name] += c_len

                # True EOS position (index c_len)
                true_p = float(p_eos[c_len].item())
                true_nll = float(stop_nll[c_len].item())
                eos_true_probs.append(true_p)
                eos_true_nlls.append(true_nll)
                eos_true_probs_q[q_name].append(true_p)
                eos_true_nlls_q[q_name].append(true_nll)

            del logits

    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    all_ex_cond = [v for q in QUARTILE_ORDER for v in q_ex_cond_means[q]]
    all_ex_full = [v for q in QUARTILE_ORDER for v in q_ex_full_means[q]]

    by_length: dict[str, Any] = {}
    for q in QUARTILE_ORDER:
        by_length[q] = {
            "num_examples": len(q_ex_cond_means[q]),
            "num_tokens": q_tok_cnt[q],
            "tok_cond_nll": q_tok_cond_sum[q] / max(1, q_tok_cnt[q]),
            "tok_full_nll": q_tok_full_sum[q] / max(1, q_tok_cnt[q]),
            "ex_cond_nll": statistics.fmean(q_ex_cond_means[q]) if q_ex_cond_means[q] else 0.0,
            "ex_full_nll": statistics.fmean(q_ex_full_means[q]) if q_ex_full_means[q] else 0.0,
        }
    by_length["Q4_second_half"] = {
        "num_examples": len(q4_half2_ex_means),
        "num_tokens": q4_half2_tok_cnt,
        "tok_cond_nll": q4_half2_cond_sum / max(1, q4_half2_tok_cnt),
        "tok_full_nll": q4_half2_full_sum / max(1, q4_half2_tok_cnt),
        "ex_cond_nll": statistics.fmean(q4_half2_ex_means) if q4_half2_ex_means else 0.0,
    }

    by_freq: dict[str, Any] = {}
    for b in FREQ_BIN_ORDER:
        by_freq[b] = {
            "num_tokens": freq_tok_cnt[b],
            "tok_cond_nll": freq_cond_sum[b] / max(1, freq_tok_cnt[b]),
            "tok_full_nll": freq_full_sum[b] / max(1, freq_tok_cnt[b]),
        }

    eos_cal = {
        "overall_stop_loss": overall_stop_sum / max(1, overall_stop_toks),
        "true_eos_mean_prob": statistics.fmean(eos_true_probs) if eos_true_probs else 0.0,
        "true_eos_median_prob": statistics.median(eos_true_probs) if eos_true_probs else 0.0,
        "true_eos_mean_nll": statistics.fmean(eos_true_nlls) if eos_true_nlls else 0.0,
        "premature_eos_mean_prob": pre_eos_prob_sum / max(1, pre_eos_cnt),
        "premature_eos_gt01_pct": 100.0 * pre_eos_gt01 / max(1, pre_eos_cnt),
        "premature_eos_gt05_pct": 100.0 * pre_eos_gt05 / max(1, pre_eos_cnt),
        "premature_eos_mean_nll": pre_eos_nll_sum / max(1, pre_eos_cnt),
        "by_quartile": {
            q: {
                "true_eos_mean_prob": statistics.fmean(eos_true_probs_q[q]) if eos_true_probs_q[q] else 0.0,
                "true_eos_mean_nll": statistics.fmean(eos_true_nlls_q[q]) if eos_true_nlls_q[q] else 0.0,
                "premature_eos_mean_prob": pre_eos_prob_sum_q[q] / max(1, pre_eos_cnt_q[q]),
            }
            for q in QUARTILE_ORDER
        },
    }

    return {
        "model_name": model_name,
        "model_path": model_path,
        "overall": {
            "num_examples": len(all_ex_cond),
            "num_content_tokens": overall_content_toks,
            "tok_cond_nll": overall_cond_sum / max(1, overall_content_toks),
            "tok_full_nll": overall_full_sum / max(1, overall_content_toks),
            "ex_cond_nll": statistics.fmean(all_ex_cond) if all_ex_cond else 0.0,
            "ex_full_nll": statistics.fmean(all_ex_full) if all_ex_full else 0.0,
        },
        "by_length": by_length,
        "by_freq": by_freq,
        "eos_calibration": eos_cal,
        "per_example_cond_nll": per_example_cond_nll,
        "per_example_q4_half2_nll": per_example_q4_half2_nll,
    }


def _seq_rep_3(text: str) -> float:
    words = text.split()
    if len(words) < 3:
        return 0.0
    trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
    return 1.0 - (len(set(trigrams)) / len(trigrams))


def _is_severe_rep(text: str) -> bool:
    words = text.split()
    if len(words) < 2:
        return False
    bigrams = [tuple(words[i : i + 2]) for i in range(len(words) - 1)]
    rep_rate = 1.0 - (len(set(bigrams)) / len(bigrams))
    return rep_rate > 0.5


def analyze_dolly_jsonl(
    model_name: str,
    jsonl_path: Path,
    ref_quartiles: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Summarize EOS ending rate, truncation rate, length quantiles, and repetition from Dolly JSONL."""
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    lens: list[float] = []
    truncated = 0
    empty = 0
    rep3_vals: list[float] = []
    severe_cnt = 0
    by_q: dict[str, list[dict[str, Any]]] = {q: [] for q in QUARTILE_ORDER}

    for r in rows:
        ans = r.get("answer", r.get("response", "")) or ""
        ntok = int(r.get("num_tokens", len(ans.split())))
        gen_cfg = r.get("generation") or {}
        max_new = int(gen_cfg.get("max_new_tokens", 1536))
        is_trunc = int(ntok >= max_new)
        is_emp = int(len(ans.strip()) == 0)
        rep3 = _seq_rep_3(ans)
        # Prefer exact token-pair repetition if dedup_num_tokens is recorded, matching repo definition:
        if "dedup_num_tokens" in r and ntok > 1:
            pair_rep = 1.0 - (float(r["dedup_num_tokens"]) / max(1.0, float(ntok - 1)))
            sev = pair_rep > 0.5
        else:
            sev = _is_severe_rep(ans)

        lens.append(float(ntok))
        truncated += is_trunc
        empty += is_emp
        rep3_vals.append(rep3)
        severe_cnt += int(sev)

        ex_id = str(r.get("id", ""))
        if ref_quartiles and ex_id in ref_quartiles:
            by_q[ref_quartiles[ex_id]].append(
                {"ntok": ntok, "trunc": is_trunc, "rep3": rep3, "sev": int(sev)}
            )

    n = max(1, len(rows))
    q_summary = {}
    for q in QUARTILE_ORDER:
        sub = by_q[q]
        if sub:
            q_summary[q] = {
                "n": len(sub),
                "mean_len": statistics.fmean(x["ntok"] for x in sub),
                "trunc_pct": 100.0 * sum(x["trunc"] for x in sub) / len(sub),
                "eos_end_pct": 100.0 * (1.0 - sum(x["trunc"] for x in sub) / len(sub)),
                "seq_rep_3_pct": 100.0 * statistics.fmean(x["rep3"] for x in sub),
                "severe_rep_pct": 100.0 * sum(x["sev"] for x in sub) / len(sub),
            }

    return {
        "model_name": model_name,
        "jsonl_path": str(jsonl_path),
        "num_samples": len(rows),
        "eos_end_pct": 100.0 * (1.0 - truncated / n),
        "truncation_pct": 100.0 * truncated / n,
        "empty_pct": 100.0 * empty / n,
        "mean_len": statistics.fmean(lens) if lens else 0.0,
        "median_len": _percentile(lens, 0.50),
        "p90_len": _percentile(lens, 0.90),
        "p95_len": _percentile(lens, 0.95),
        "seq_rep_3_pct": 100.0 * (statistics.fmean(rep3_vals) if rep3_vals else 0.0),
        "severe_rep_pct": 100.0 * severe_cnt / n,
        "by_ref_quartile": q_summary,
    }


def compute_paired_deltas(
    results: list[dict[str, Any]],
    ref_name: str,
    items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute paired per-example non-EOS NLL delta (model - ref) by length quartile."""
    ref = next((r for r in results if r["model_name"] == ref_name), None)
    if ref is None:
        return {}
    id_to_q = {it["id"]: it["quartile"] for it in items}
    out: dict[str, Any] = {}
    for res in results:
        name = res["model_name"]
        if name == ref_name:
            continue
        q_deltas: dict[str, list[float]] = {q: [] for q in QUARTILE_ORDER}
        for ex_id, val in res["per_example_cond_nll"].items():
            if ex_id in ref["per_example_cond_nll"]:
                q_deltas[id_to_q[ex_id]].append(val - ref["per_example_cond_nll"][ex_id])
        h2_deltas = [
            val - ref["per_example_q4_half2_nll"][ex_id]
            for ex_id, val in res["per_example_q4_half2_nll"].items()
            if ex_id in ref["per_example_q4_half2_nll"]
        ]
        summary_m: dict[str, Any] = {}
        for q in QUARTILE_ORDER:
            ds = q_deltas[q]
            if ds:
                summary_m[q] = {
                    "mean_delta": statistics.fmean(ds),
                    "better_pct": 100.0 * sum(1 for d in ds if d < 0.0) / len(ds),
                }
        if h2_deltas:
            summary_m["Q4_second_half"] = {
                "mean_delta": statistics.fmean(h2_deltas),
                "better_pct": 100.0 * sum(1 for d in h2_deltas if d < 0.0) / len(h2_deltas),
            }
        out[name] = summary_m
    return out


def render_markdown_report(
    payload: dict[str, Any],
) -> str:
    lines: list[str] = []
    lines.append("# 现有模型分层 NLL、EOS 校准与生成停止诊断报告")
    lines.append("")
    lines.append(f"- Generated (UTC): `{payload['generated_utc']}`")
    lines.append(f"- Held-out clean eval set: `{payload['eval_parquet']}` ({payload['num_eval_examples']} responses)")
    if payload.get("quartile_token_ranges"):
        qr = payload["quartile_token_ranges"]
        q_str = ", ".join(f"{q}: {qr[q][0]}–{qr[q][1]} toks" for q in QUARTILE_ORDER if q in qr)
        lines.append(f"- Reference length quartiles: {q_str}")
    lines.append("")

    nll_rows = payload.get("nll_results") or []
    if nll_rows:
        lines.append("## 1. 按参考回答长度分组的非 EOS 条件内容 NLL ↓（Token 加权）")
        lines.append("")
        lines.append("| 模型 | 总体 Cond NLL | 总体 Full NLL | Q1 短 | Q2 中短 | Q3 中长 | Q4 长 | Q4 后半段 | 逐题均值 Cond NLL |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in nll_rows:
            ov = r["overall"]
            bl = r["by_length"]
            lines.append(
                f"| `{r['model_name']}` | {ov['tok_cond_nll']:.4f} | {ov['tok_full_nll']:.4f} "
                f"| {bl['Q1_short']['tok_cond_nll']:.4f} | {bl['Q2_med_short']['tok_cond_nll']:.4f} "
                f"| {bl['Q3_med_long']['tok_cond_nll']:.4f} | {bl['Q4_long']['tok_cond_nll']:.4f} "
                f"| {bl['Q4_second_half']['tok_cond_nll']:.4f} | {ov['ex_cond_nll']:.4f} |"
            )
        lines.append("")

        paired_m1 = payload.get("paired_vs_M1") or {}
        if paired_m1:
            lines.append("### 逐题配对差值（相对 `M1`，负值表示 NLL 更低 / 更好）")
            lines.append("")
            lines.append("| 模型 − M1 | Q1 短 (胜率) | Q2 中短 (胜率) | Q3 中长 (胜率) | Q4 长 (胜率) | Q4 后半段 (胜率) |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for mname, qmap in paired_m1.items():
                cells = []
                for key in (*QUARTILE_ORDER, "Q4_second_half"):
                    if key in qmap:
                        cells.append(f"{qmap[key]['mean_delta']:+.4f} ({qmap[key]['better_pct']:.1f}%)")
                    else:
                        cells.append("—")
                lines.append(f"| `{mname}` | " + " | ".join(cells) + " |")
            lines.append("")

        lines.append("## 2. 按前驱词训练集文档频率 df(prev) 分组的非 EOS 条件内容 NLL ↓")
        lines.append("")
        lines.append("| 模型 | 未见 df=0 | 低频 df 1–100 | 中频 df 101–5000 | 高频 df >5000 |")
        lines.append("|---|---:|---:|---:|---:|")
        for r in nll_rows:
            bf = r["by_freq"]
            lines.append(
                f"| `{r['model_name']}` "
                f"| {bf['unseen_0']['tok_cond_nll']:.4f} ({bf['unseen_0']['num_tokens']}) "
                f"| {bf['low_1_100']['tok_cond_nll']:.4f} ({bf['low_1_100']['num_tokens']}) "
                f"| {bf['mid_101_5000']['tok_cond_nll']:.4f} ({bf['mid_101_5000']['num_tokens']}) "
                f"| {bf['high_gt5000']['tok_cond_nll']:.4f} ({bf['high_gt5000']['num_tokens']}) |"
            )
        lines.append("")

        lines.append("## 3. EOS 与停止行为校准（独立于内容词预测）")
        lines.append("")
        lines.append("| 模型 | Stop Loss ↓ | 真实终点均值 P(EOS) ↑ | 真实终点中位 P(EOS) ↑ | 真实终点 NLL ↓ | 非终点提前 P(EOS) ↓ | 非终点 P>0.1 % ↓ | Q1 / Q4 真实终点 P(EOS) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in nll_rows:
            ec = r["eos_calibration"]
            q1p = ec["by_quartile"]["Q1_short"]["true_eos_mean_prob"]
            q4p = ec["by_quartile"]["Q4_long"]["true_eos_mean_prob"]
            lines.append(
                f"| `{r['model_name']}` | {ec['overall_stop_loss']:.5f} | {ec['true_eos_mean_prob']:.4f} "
                f"| {ec['true_eos_median_prob']:.4f} | {ec['true_eos_mean_nll']:.4f} "
                f"| {ec['premature_eos_mean_prob']:.5f} | {ec['premature_eos_gt01_pct']:.3f}% "
                f"| {q1p:.4f} / {q4p:.4f} |"
            )
        lines.append("")

    dolly_rows = payload.get("dolly_generation_stats") or []
    if dolly_rows:
        lines.append("## 4. Dolly-500 生成停止、截断与长度分布诊断")
        lines.append("")
        lines.append("| 模型 | 样本数 | EOS 正常结束率 ↑ | 达到上限截断率 ↓ | 空回答 % | 平均长度 | 中位长度 | P90 / P95 长度 | Seq-Rep-3 ↓ | 严重重复 % ↓ |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for d in dolly_rows:
            lines.append(
                f"| `{d['model_name']}` | {d['num_samples']} | {d['eos_end_pct']:.2f}% | {d['truncation_pct']:.2f}% "
                f"| {d['empty_pct']:.2f}% | {d['mean_len']:.1f} | {d['median_len']:.1f} "
                f"| {d['p90_len']:.0f} / {d['p95_len']:.0f} | {d['seq_rep_3_pct']:.2f}% | {d['severe_rep_pct']:.2f}% |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def _default_model_specs() -> list[tuple[str, str]]:
    from warmup_debias.common.train_utils import resolve_base_model

    return [
        ("Base", resolve_base_model(None)),
        ("Clean_SFT", "checkpoints/unified_sft/sft_u_clean_s42/hf_model"),
        ("Vanilla_SFT", "checkpoints/unified_sft/sft_u_vanilla_s42/hf_model"),
        ("M1", "checkpoints/warmup_debias_matched/wd_11_matched_b8_k1_s42/hf_model"),
        ("M1_M2_B8_P128", "checkpoints/warmup_debias_matched/wd_11_matched_b8_k1_pool128_s42/hf_model"),
        ("M1_M2_B16_P256_K4", "checkpoints/warmup_debias_matched/wd_11_matched_b16_k4_pool256_lr1.5e-6_s42/hf_model"),
    ]


def _default_dolly_specs() -> list[tuple[str, str]]:
    return [
        ("Clean_SFT", "diagnostics/results/unified_sft/sft_u_clean_s42/dolly_quality/sft_u_clean_s42_dolly_test.jsonl"),
        ("Vanilla_SFT", "diagnostics/results/unified_sft/sft_u_vanilla_s42/dolly_quality/sft_u_vanilla_s42_dolly_test.jsonl"),
        ("M1", "diagnostics/results/matched_distillation/wd_11_matched_b8_k1_s42/dolly_quality/wd_11_matched_b8_k1_s42_dolly_test.jsonl"),
        ("M1_M2_B8_P128", "diagnostics/results/matched_distillation/wd_11_matched_b8_k1_pool128_s42/dolly_quality/wd_11_matched_b8_k1_pool128_s42_dolly_test.jsonl"),
        ("M1_M2_B16_P256_K4", "diagnostics/results/matched_distillation/wd_11_matched_b16_k4_pool256_lr1.5e-6_s42/dolly_quality/wd_11_matched_b16_k4_pool256_lr1.5e-6_s42_dolly_test.jsonl"),
    ]


def _parse_kv(entries: list[str]) -> list[tuple[str, str]]:
    out = []
    for raw in entries:
        if "=" not in raw:
            raise ValueError(f"Expected NAME=PATH entry, got: {raw!r}")
        k, v = raw.split("=", 1)
        out.append((k.strip(), v.strip()))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval-parquet",
        type=Path,
        default=REPO_ROOT / "data/dolly15k_qwen2_5_14b_clean_test.parquet",
        help="Held-out clean teacher response parquet.",
    )
    parser.add_argument(
        "--train-parquet",
        type=Path,
        default=REPO_ROOT / "data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet",
        help="Training parquet used solely to compute predecessor df(prev) frequency bins.",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Explicit NAME=PATH entries. If omitted, uses the canonical 6 checkpoints.",
    )
    parser.add_argument(
        "--dolly-jsonl",
        nargs="*",
        default=None,
        help="Optional NAME=PATH Dolly-500 generation JSONL files. If omitted, auto-discovers existing ones.",
    )
    parser.add_argument(
        "--dolly-only",
        action="store_true",
        help="Skip GPU/CPU model forward NLL passes and only summarize existing Dolly-500 JSONL files.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-prompt-len", type=int, default=1024)
    parser.add_argument("--max-response-len", type=int, default=1024)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--strict", action="store_true", help="Fail if any listed checkpoint path is missing.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "diagnostics/results/matched_distillation/focused_ablation",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    dolly_specs = _parse_kv(args.dolly_jsonl) if args.dolly_jsonl else _default_dolly_specs()
    dolly_stats: list[dict[str, Any]] = []
    nll_results: list[dict[str, Any]] = []
    q_ranges: dict[str, tuple[int, int]] = {}
    paired_vs_m1: dict[str, Any] = {}
    num_eval_examples = 0
    ref_quartiles: dict[str, str] | None = None

    if not args.dolly_only:
        from transformers import AutoTokenizer

        loss_mod = _load_loss_module()
        model_specs = _parse_kv(args.models) if args.models else _default_model_specs()
        existing_specs: list[tuple[str, str]] = []
        for mname, mpath in model_specs:
            p = Path(mpath)
            if not p.is_absolute():
                p = REPO_ROOT / p
            if not (p / "config.json").exists():
                msg = f"[WARN] Missing checkpoint for {mname}: {p}"
                if args.strict:
                    raise FileNotFoundError(msg)
                print(msg, flush=True)
                continue
            existing_specs.append((mname, str(p)))

        if not existing_specs:
            raise RuntimeError("No valid checkpoints found for stratified NLL diagnostic.")

        tok_path = existing_specs[0][1]
        tokenizer = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)
        if tokenizer.eos_token_id is None:
            raise ValueError(f"Tokenizer at {tok_path} has no eos_token_id")
        eos_id = int(tokenizer.eos_token_id)
        pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else eos_id

        print(f"[diag_nll] Loading held-out clean responses from {args.eval_parquet}...", flush=True)
        items, q_ranges = prepare_clean_eval_items(
            args.eval_parquet,
            tokenizer,
            eos_id,
            args.max_prompt_len,
            args.max_response_len,
            args.max_samples,
        )
        num_eval_examples = len(items)
        ref_quartiles = {it["id"]: it["quartile"] for it in items}

        print(f"[diag_nll] Computing training prefix df(prev) from {args.train_parquet}...", flush=True)
        df_cache = args.out_dir / "train_prefix_df_cache.json"
        prefix_df = build_train_prefix_df(
            args.train_parquet,
            tokenizer,
            eos_id,
            args.max_prompt_len,
            args.max_response_len,
            cache_path=df_cache,
        )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        for mname, mpath in existing_specs:
            print(f"[diag_nll] Evaluating {mname} ({mpath}) on {device}...", flush=True)
            res = evaluate_model_stratified_nll(
                model_name=mname,
                model_path=mpath,
                items=items,
                prefix_df=prefix_df,
                eos_id=eos_id,
                pad_id=pad_id,
                batch_size=args.batch_size,
                device=device,
                loss_mod=loss_mod,
            )
            nll_results.append(res)

        paired_vs_m1 = compute_paired_deltas(nll_results, "M1", items)
    else:
        # Approximate reference quartiles by character length if tokenizer is skipped in --dolly-only mode
        if args.eval_parquet.exists():
            cols = pq.ParquetFile(str(args.eval_parquet)).schema.names
            wanted = [c for c in ("id", "teacher_response") if c in cols]
            tbl = pq.read_table(str(args.eval_parquet), columns=wanted)
            ids_c = tbl["id"].to_pylist() if "id" in wanted else [f"row-{i}" for i in range(tbl.num_rows)]
            resps = tbl["teacher_response"].to_pylist()
            num_eval_examples = len(resps)
            order = sorted(range(len(resps)), key=lambda i: (len(resps[i] or ""), i))
            ref_quartiles = {}
            for q_idx, q_name in enumerate(QUARTILE_ORDER):
                lo = (q_idx * len(order)) // 4
                hi = ((q_idx + 1) * len(order)) // 4
                for pos in range(lo, hi):
                    ref_quartiles[str(ids_c[order[pos]])] = q_name

    for dname, dpath in dolly_specs:
        p = Path(dpath)
        if not p.is_absolute():
            p = REPO_ROOT / p
        if not p.exists():
            continue
        dolly_stats.append(analyze_dolly_jsonl(dname, p, ref_quartiles=ref_quartiles))

    # Strip bulky per-example maps from summary JSON (save full copy separately if needed)
    compact_nll = [
        {k: v for k, v in r.items() if not k.startswith("per_example_")}
        for r in nll_results
    ]
    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "eval_parquet": str(args.eval_parquet),
        "train_parquet": str(args.train_parquet),
        "num_eval_examples": num_eval_examples,
        "quartile_token_ranges": q_ranges,
        "nll_results": compact_nll,
        "paired_vs_M1": paired_vs_m1,
        "dolly_generation_stats": dolly_stats,
    }

    out_json = args.out_dir / "stratified_nll_results.json"
    out_md = args.out_dir / "STRATIFIED_NLL_REPORT.md"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out_md.write_text(render_markdown_report(payload), encoding="utf-8")
    print(f"[diag_nll] Wrote {out_json}", flush=True)
    print(f"[diag_nll] Wrote {out_md}", flush=True)


if __name__ == "__main__":
    main()
