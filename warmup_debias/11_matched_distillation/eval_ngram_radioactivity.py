#!/usr/bin/env python3
"""Multi-dimensional radioactivity & utility evaluator for higher-order n-gram KGW (n >= 1).

Evaluates a single student checkpoint under an exact CUDA-RNG n-gram KGW scheme
(context_width=n, seeding_scheme in {'concat', 'minhash'}, gamma, hash_key):
  1. White-box Open-Weight detection (single-pass teacher-forcing, greedy top-1):
       - `ow_orig` : held-out n-gram teacher test traces (e.g. 500 traces, 8/window)
       - `ow_train`: distillation n-gram training traces (512 traces, 16/window)
     Uses O(1)-VRAM single-buffer CUDA greenlist verification (exact match with wm_data/kgw.py)
     with unique (context_window_n, pred_token) deduplication.
  2. Black-box free generation on Dolly-500 (via vLLM):
       - Corpus-level deduplicated n-gram KGW z-score & -log10(p)
       - Sander '24 corpus-filtered n-gram KGW z-score & -log10(p) (restricted to
         n-gram contexts observed in the teacher training corpus)
       - Generation quality & stopping: ROUGE-L vs clean 14B teacher & human reference,
         Seq-Rep-3, severe-repetition %, EOS end %, truncation %, mean length.
  3. Clean held-out validation NLL (overall & Q1 short quartile).
  4. Optional lm-evaluation-harness general capability (arc_easy, hellaswag, piqa,
     boolq, lambada_openai; 0-shot, batch_size=16, seed=42).

Run `python warmup_debias/11_matched_distillation/eval_ngram_radioactivity.py --self-test`
for CPU equivalence verification against `wm_data/kgw.py`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
WM_DATA_DIR = REPO_ROOT / "wm_data"
if str(WM_DATA_DIR) not in sys.path:
    sys.path.insert(0, str(WM_DATA_DIR))

from kgw import KGWConfig, kgw_context_seed, kgw_score

Z_THRESHOLDS = {
    "5%": 1.6448536269514722,
    "1%": 2.3263478740408408,
    "0.1%": 3.090232306167813,
}


def neg_log10_p_from_z(z: float) -> float:
    if not math.isfinite(z):
        return 0.0
    if z < 8.0:
        p = 0.5 * math.erfc(z / math.sqrt(2.0))
        return max(0.0, -math.log10(max(p, 1e-300)))
    ln_p = -0.5 * z * z - math.log(z * math.sqrt(2.0 * math.pi))
    return max(0.0, -ln_p / math.log(10.0))


def z_from_counts(green: int, total: int, gamma: float) -> float:
    if total <= 0:
        return 0.0
    return (float(green) - gamma * float(total)) / math.sqrt(float(total) * gamma * (1.0 - gamma))


def score_dedup_context_token_pairs(
    pairs: set[tuple[tuple[int, ...] | int, int]],
    *,
    vocab_size: int,
    config: KGWConfig,
    device: str | torch.device,
) -> dict[str, Any]:
    """Exact low-VRAM O(V) scoring of unique (context_window, token) pairs."""
    if not pairs:
        return {
            "unique_green": 0,
            "unique_total": 0,
            "green_fraction": 0.0,
            "z_score": 0.0,
            "neg_log10_p": 0.0,
        }
    dev = torch.device(device)
    by_ctx: dict[tuple[int, ...] | int, list[int]] = defaultdict(list)
    for ctx, tok in pairs:
        if 0 <= tok < vocab_size:
            by_ctx[ctx].append(int(tok))

    greenlist_size = max(1, int(vocab_size * config.gamma))
    mask = torch.zeros(vocab_size, dtype=torch.bool, device=dev)
    gen = torch.Generator(device=dev)

    unique_green = 0
    unique_total = 0
    for ctx, toks in by_ctx.items():
        seed = kgw_context_seed(ctx, config.hash_key, config.seeding_scheme)
        gen.manual_seed(seed)
        green_ids = torch.randperm(vocab_size, device=dev, generator=gen)[:greenlist_size]
        mask.zero_()
        mask[green_ids] = True
        tok_t = torch.tensor(toks, dtype=torch.long, device=dev)
        unique_green += int(mask[tok_t].sum().item())
        unique_total += len(toks)

    z = z_from_counts(unique_green, unique_total, config.gamma)
    return {
        "unique_green": unique_green,
        "unique_total": unique_total,
        "green_fraction": unique_green / max(1, unique_total),
        "z_score": z,
        "neg_log10_p": neg_log10_p_from_z(z),
    }


def extract_ngram_context_pairs(
    prompt_ids: list[int],
    resp_ids: list[int],
    context_width: int,
    *,
    pred_ids: list[int] | None = None,
) -> list[tuple[tuple[int, ...] | int, int]]:
    """Extract (context_window, target_or_pred_token) aligned with KGWLogitsProcessor.

    If `pred_ids` is None, scores `resp_ids` (black-box free generation).
    If `pred_ids` is provided (len == len(resp_ids)), uses `resp_ids` as the teacher-forced
    history and `pred_ids[i]` as the student's top-1 greedy prediction for position `i`.
    """
    targets = resp_ids if pred_ids is None else pred_ids
    assert len(targets) == len(resp_ids)
    out: list[tuple[tuple[int, ...] | int, int]] = []
    if not resp_ids:
        return out
    if context_width == 1:
        prev = int(prompt_ids[-1]) if prompt_ids else int(resp_ids[0])
        for hist_tok, tgt_tok in zip(resp_ids, targets):
            out.append((prev, int(tgt_tok)))
            prev = int(hist_tok)
        return out

    stream = [int(t) for t in prompt_ids] + [int(t) for t in resp_ids]
    p_len = len(prompt_ids)
    for idx, tgt_tok in enumerate(targets):
        pos = p_len + idx
        if pos < context_width:
            continue
        win = tuple(stream[pos - context_width : pos])
        out.append((win, int(tgt_tok)))
    return out


def _render_prompt_ids(tokenizer: Any, messages: list[dict[str, str]], max_prompt_len: int) -> list[int]:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        parts = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages]
        text = "\n".join(parts) + "\nassistant: "
    ids = tokenizer.encode(text, add_special_tokens=False)
    return ids[:max_prompt_len]


def _load_parquet_rows(path: Path, max_rows: int | None = None) -> list[dict[str, Any]]:
    pf = pq.ParquetFile(str(path))
    cols = [c for c in ("id", "content", "teacher_response", "response") if c in pf.schema.names]
    tbl = pq.read_table(str(path), columns=cols)
    rows = tbl.to_pylist()
    if max_rows is not None and max_rows > 0:
        rows = rows[:max_rows]
    return rows


def _build_teacher_context_set(
    train_parquet: Path,
    teacher_tok: Any,
    context_width: int,
    max_prompt_len: int,
    max_resp_len: int,
) -> set[tuple[int, ...] | int]:
    rows = _load_parquet_rows(train_parquet)
    ctxs: set[tuple[int, ...] | int] = set()
    for r in rows:
        resp = r.get("teacher_response") or ""
        msgs = r.get("content")
        if not resp or not msgs:
            continue
        p_ids = _render_prompt_ids(teacher_tok, msgs, max_prompt_len)
        r_ids = teacher_tok.encode(resp, add_special_tokens=False)[:max_resp_len]
        for ctx, _ in extract_ngram_context_pairs(p_ids, r_ids, context_width):
            ctxs.add(ctx)
    return ctxs


def _rouge_l_f1(pred: str, ref: str) -> float:
    a = pred.lower().split()
    b = ref.lower().split()
    if not a or not b:
        return 0.0
    # Space-optimized LCS length
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for tok_a in a:
        curr = [0] * (len(b) + 1)
        for j, tok_b in enumerate(b, 1):
            if tok_a == tok_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    prec = lcs / len(a)
    rec = lcs / len(b)
    return 2.0 * prec * rec / (prec + rec)


def _seq_rep_3(text: str) -> float:
    words = text.split()
    if len(words) < 3:
        return 0.0
    trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
    return 1.0 - (len(set(trigrams)) / len(trigrams))


def _is_severe_rep(token_ids: list[int]) -> bool:
    if len(token_ids) < 2:
        return False
    bigrams = list(zip(token_ids[:-1], token_ids[1:]))
    rep_ratio = 1.0 - (len(set(bigrams)) / len(bigrams))
    return rep_ratio > 0.5


def run_blackbox_dolly_generation_and_score(
    *,
    model_path: str,
    teacher_tok: Any,
    test_parquet: Path,
    clean_ref_parquet: Path | None,
    teacher_ctx_set: set[tuple[int, ...] | int],
    kgw_config: KGWConfig,
    out_dir: Path,
    max_prompt_len: int,
    max_new_tokens: int,
    gpu_mem_util: float,
    seed: int,
    overwrite: bool,
    device: str,
    wn_rules: Path | None = None,
    wn_strength: float = 2.5,
) -> dict[str, Any]:
    """Generate Dolly-500 responses with vLLM and compute n-gram KGW z, Sander'24 z, and quality."""
    gen_path = out_dir / "dolly_generations.jsonl"
    test_rows = _load_parquet_rows(test_parquet)

    clean_ref_map: dict[str, str] = {}
    human_ref_map: dict[str, str] = {}
    if clean_ref_parquet is not None and clean_ref_parquet.exists():
        for r in _load_parquet_rows(clean_ref_parquet):
            rid = str(r.get("id", ""))
            if r.get("teacher_response"):
                clean_ref_map[rid] = str(r["teacher_response"])
            if r.get("response"):
                human_ref_map[rid] = str(r["response"])
    for r in test_rows:
        rid = str(r.get("id", ""))
        if rid not in human_ref_map and r.get("response"):
            human_ref_map[rid] = str(r["response"])

    saved_rows: list[dict[str, Any]] | None = None
    if not overwrite and gen_path.exists():
        try:
            loaded = [json.loads(line) for line in gen_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if len(loaded) == len(test_rows) and all(isinstance(x, dict) and "response" in x for x in loaded):
                saved_rows = loaded
        except (OSError, json.JSONDecodeError):
            saved_rows = None

    if saved_rows is None:
        os.environ["VLLM_USE_V1"] = "0"
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        stu_tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        wn_procs: list[Any] | None = None
        if wn_rules is not None:
            from baseline_acl.inverse_watermark import RuleTable, VLLMInverseWatermarkProcessor

            rule_table = RuleTable.load(wn_rules)
            rule_table.validate_tokenizer(stu_tok)
            wn_procs = [VLLMInverseWatermarkProcessor(rule_table, strength=wn_strength, cache_tensors=True)]

        prompts: list[str] = []
        for r in test_rows:
            p_ids = _render_prompt_ids(stu_tok, r["content"], max_prompt_len)
            prompts.append(stu_tok.decode(p_ids, skip_special_tokens=False))

        if os.getenv("M3_GPU_HANDOFF") == "1":
            from diagnostics.m3_auto.gpu import gpu_ready
            gpu_ready()
        llm = LLM(
            model=model_path,
            tokenizer=model_path,
            dtype="bfloat16",
            trust_remote_code=True,
            gpu_memory_utilization=gpu_mem_util,
            max_model_len=max_prompt_len + max_new_tokens,
            enforce_eager=True,
            disable_log_stats=True,
        )
        sp_kwargs: dict[str, Any] = {
            "n": 1,
            "temperature": 0.7,
            "top_p": 0.9,
            "max_tokens": max_new_tokens,
            "seed": seed,
            "skip_special_tokens": True,
        }
        if wn_procs:
            sp_kwargs["logits_processors"] = wn_procs
        sp = SamplingParams(**sp_kwargs)
        outputs = llm.generate(prompts, sp)
        saved_rows = []
        for r, out in zip(test_rows, outputs):
            comp = out.outputs[0]
            saved_rows.append(
                {
                    "id": str(r.get("id", "")),
                    "response": comp.text,
                    "finish_reason": str(comp.finish_reason),
                    "num_gen_tokens": len(comp.token_ids),
                }
            )
        gen_path.parent.mkdir(parents=True, exist_ok=True)
        gen_tmp = gen_path.with_suffix(".jsonl.tmp")
        with gen_tmp.open("w", encoding="utf-8") as f:
            for item in saved_rows:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        gen_tmp.replace(gen_path)

        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Score generations in teacher tokenizer space
    vocab_size = len(teacher_tok)
    all_pairs: set[tuple[tuple[int, ...] | int, int]] = set()
    filtered_pairs: set[tuple[tuple[int, ...] | int, int]] = set()
    rouge_14b_list: list[float] = []
    rouge_human_list: list[float] = []
    rep3_list: list[float] = []
    severe_cnt = 0
    eos_end_cnt = 0
    lens: list[int] = []

    for r_src, r_gen in zip(test_rows, saved_rows):
        rid = str(r_src.get("id", ""))
        text = str(r_gen.get("response", ""))
        p_ids = _render_prompt_ids(teacher_tok, r_src["content"], max_prompt_len)
        r_ids = teacher_tok.encode(text, add_special_tokens=False)
        lens.append(int(r_gen.get("num_gen_tokens", len(r_ids))))
        if r_gen.get("finish_reason") == "stop":
            eos_end_cnt += 1
        if _is_severe_rep(r_ids):
            severe_cnt += 1
        rep3_list.append(_seq_rep_3(text))
        if rid in clean_ref_map:
            rouge_14b_list.append(_rouge_l_f1(text, clean_ref_map[rid]))
        if rid in human_ref_map:
            rouge_human_list.append(_rouge_l_f1(text, human_ref_map[rid]))

        for ctx, tok in extract_ngram_context_pairs(p_ids, r_ids, kgw_config.context_width):
            all_pairs.add((ctx, tok))
            if ctx in teacher_ctx_set:
                filtered_pairs.add((ctx, tok))

    full_kgw = score_dedup_context_token_pairs(all_pairs, vocab_size=vocab_size, config=kgw_config, device=device)
    sander_kgw = score_dedup_context_token_pairs(filtered_pairs, vocab_size=vocab_size, config=kgw_config, device=device)
    n_resp = max(1, len(saved_rows))
    return {
        "num_responses": len(saved_rows),
        "bb_full_kgw": full_kgw,
        "bb_sander_filtered": sander_kgw,
        "rouge_l_14b_clean": round(statistics.fmean(rouge_14b_list), 4) if rouge_14b_list else None,
        "rouge_l_human": round(statistics.fmean(rouge_human_list), 4) if rouge_human_list else None,
        "seq_rep_3_pct": round(100.0 * statistics.fmean(rep3_list), 2) if rep3_list else 0.0,
        "severe_rep_pct": round(100.0 * severe_cnt / n_resp, 2),
        "eos_end_pct": round(100.0 * eos_end_cnt / n_resp, 2),
        "truncation_pct": round(100.0 * (1.0 - eos_end_cnt / n_resp), 2),
        "mean_len": round(statistics.fmean(lens), 1) if lens else 0.0,
    }


def run_open_weight_and_clean_nll(
    *,
    model_path: str,
    teacher_tok: Any,
    orig_parquet: Path,
    train_parquet: Path,
    clean_eval_parquet: Path | None,
    kgw_config: KGWConfig,
    max_prompt_len: int,
    max_resp_len: int,
    eval_batch_size: int,
    device: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Single-model load for Open-Weight n-gram detection (orig + train) and clean validation NLL."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    stu_tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    same_vocab = len(stu_tok) == len(teacher_tok) and stu_tok.get_vocab() == teacher_tok.get_vocab()
    if not same_vocab:
        raise NotImplementedError("eval_ngram_radioactivity currently assumes same-tokenizer student for OW scoring")

    eos_id = int(stu_tok.eos_token_id)
    pad_id = int(stu_tok.pad_token_id) if stu_tok.pad_token_id is not None else eos_id
    vocab_size = len(teacher_tok)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    if os.getenv("M3_GPU_HANDOFF") == "1":
        from diagnostics.m3_auto.gpu import gpu_ready
        gpu_ready()
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype, trust_remote_code=True).to(device)
    model.eval()

    def eval_ow_regime(parquet_path: Path, max_traces: int, traces_per_window: int) -> dict[str, Any]:
        rows = _load_parquet_rows(parquet_path, max_rows=max_traces)
        examples: list[tuple[list[int], list[int]]] = []
        for r in rows:
            resp = r.get("teacher_response") or ""
            msgs = r.get("content")
            if not resp or not msgs:
                continue
            p_ids = _render_prompt_ids(teacher_tok, msgs, max_prompt_len)
            r_ids = teacher_tok.encode(resp, add_special_tokens=False)[:max_resp_len]
            if len(r_ids) < 2:
                continue
            examples.append((p_ids, r_ids))

        per_trace_pairs: list[set[tuple[tuple[int, ...] | int, int]]] = []
        pooled_pairs: set[tuple[tuple[int, ...] | int, int]] = set()
        for start in range(0, len(examples), eval_batch_size):
            batch = examples[start : start + eval_batch_size]
            seqs = [p + r for p, r in batch]
            max_l = max(len(s) for s in seqs)
            ids_t = torch.full((len(seqs), max_l), pad_id, dtype=torch.long)
            mask_t = torch.zeros((len(seqs), max_l), dtype=torch.long)
            for i, s in enumerate(seqs):
                ids_t[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                mask_t[i, : len(s)] = 1
            ids_t = ids_t.to(device)
            mask_t = mask_t.to(device)
            amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
            with torch.no_grad(), amp_ctx:
                logits = model(input_ids=ids_t, attention_mask=mask_t).logits
                preds = logits.argmax(dim=-1).cpu().tolist()
            del logits

            for i, (p_ids, r_ids) in enumerate(batch):
                p_len = len(p_ids)
                # Position p_len-1 predicts r_ids[0], ..., p_len+len(r_ids)-2 predicts r_ids[-1]
                pred_r = preds[i][p_len - 1 : p_len - 1 + len(r_ids)]
                pairs_i = set(extract_ngram_context_pairs(p_ids, r_ids, kgw_config.context_width, pred_ids=pred_r))
                per_trace_pairs.append(pairs_i)
                pooled_pairs.update(pairs_i)

        pooled = score_dedup_context_token_pairs(pooled_pairs, vocab_size=vocab_size, config=kgw_config, device=device)

        # Windowed TPR (disjoint windows of `traces_per_window` traces)
        num_win = len(per_trace_pairs) // traces_per_window
        win_z: list[float] = []
        for w_idx in range(num_win):
            w_pairs: set[tuple[tuple[int, ...] | int, int]] = set()
            for s in per_trace_pairs[w_idx * traces_per_window : (w_idx + 1) * traces_per_window]:
                w_pairs.update(s)
            w_res = score_dedup_context_token_pairs(w_pairs, vocab_size=vocab_size, config=kgw_config, device=device)
            win_z.append(float(w_res["z_score"]))

        tpr = {
            k: round(100.0 * sum(1 for z in win_z if z >= th) / max(1, len(win_z)), 2)
            for k, th in Z_THRESHOLDS.items()
        }
        return {
            "num_traces": len(examples),
            "num_windows": num_win,
            "traces_per_window": traces_per_window,
            "center_z": round(float(pooled["z_score"]), 4),
            "neg_log10_p": round(float(pooled["neg_log10_p"]), 4),
            "unique_green": pooled["unique_green"],
            "unique_total": pooled["unique_total"],
            "tpr_at_5pct": tpr["5%"],
            "tpr_at_1pct": tpr["1%"],
            "tpr_at_01pct": tpr["0.1%"],
        }

    ow_orig = eval_ow_regime(orig_parquet, max_traces=500, traces_per_window=8)
    ow_train = eval_ow_regime(train_parquet, max_traces=512, traces_per_window=16)

    clean_nll: dict[str, Any] = {}
    if clean_eval_parquet is not None and clean_eval_parquet.exists():
        rows = _load_parquet_rows(clean_eval_parquet)
        items: list[tuple[list[int], list[int]]] = []
        for r in rows:
            resp = r.get("teacher_response") or ""
            msgs = r.get("content")
            if not resp or not msgs:
                continue
            p_ids = _render_prompt_ids(stu_tok, msgs, max_prompt_len)
            r_ids = stu_tok.encode(resp, add_special_tokens=False)[: max_resp_len - 1]
            if not r_ids:
                continue
            items.append((p_ids, r_ids))

        # Identify Q1 short quartile (shortest 25% responses)
        lens_sorted = sorted(len(r) for _, r in items)
        q1_cut = lens_sorted[max(0, len(lens_sorted) // 4 - 1)] if lens_sorted else 0

        tot_nll_sum = 0.0
        tot_toks = 0
        q1_nll_sum = 0.0
        q1_toks = 0
        for start in range(0, len(items), eval_batch_size):
            batch = items[start : start + eval_batch_size]
            seqs = [p + r for p, r in batch]
            max_l = max(len(s) for s in seqs)
            ids_t = torch.full((len(seqs), max_l), pad_id, dtype=torch.long)
            mask_t = torch.zeros((len(seqs), max_l), dtype=torch.long)
            for i, s in enumerate(seqs):
                ids_t[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                mask_t[i, : len(s)] = 1
            ids_t = ids_t.to(device)
            mask_t = mask_t.to(device)
            amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
            with torch.no_grad(), amp_ctx:
                logits = model(input_ids=ids_t, attention_mask=mask_t).logits
            for i, (p_ids, r_ids) in enumerate(batch):
                p_len = len(p_ids)
                r_len = len(r_ids)
                pos_logits = logits[i, p_len - 1 : p_len - 1 + r_len, :].float()
                tgt = torch.tensor(r_ids, dtype=torch.long, device=device)
                nll_sum = float(F.cross_entropy(pos_logits, tgt, reduction="sum").item())
                tot_nll_sum += nll_sum
                tot_toks += r_len
                if r_len <= q1_cut:
                    q1_nll_sum += nll_sum
                    q1_toks += r_len
            del logits

        clean_nll = {
            "num_examples": len(items),
            "overall_nll": round(tot_nll_sum / max(1, tot_toks), 4),
            "q1_short_nll": round(q1_nll_sum / max(1, q1_toks), 4),
            "q1_cutoff_tokens": int(q1_cut),
        }

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ow_orig, ow_train, clean_nll


def run_lmeval_tasks(model_path: str, out_dir: Path, batch_size: int = 16, seed: int = 42) -> dict[str, Any]:
    """Run pinned 0-shot lm_eval (arc_easy, hellaswag, piqa, boolq, lambada_openai)."""
    lm_dir = out_dir / "lm_eval"
    lm_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(lm_dir.rglob("results_*.json"))
    if not existing:
        # Compat shim matching diagnostics/common/eval_suite.py for transformers 4.x dtype/torch_dtype
        runner_code = (
            "import sys\n"
            "from transformers import PreTrainedModel\n"
            "_orig_fp = PreTrainedModel.from_pretrained.__func__\n"
            "@classmethod\n"
            "def _compat_from_pretrained(cls, *a, **kw):\n"
            "    if 'dtype' in kw and 'torch_dtype' not in kw:\n"
            "        kw['torch_dtype'] = kw.pop('dtype')\n"
            "    return _orig_fp(cls, *a, **kw)\n"
            "PreTrainedModel.from_pretrained = _compat_from_pretrained\n"
            "from lm_eval.__main__ import cli_evaluate\n"
            "sys.exit(cli_evaluate())\n"
        )
        seed_arg = f"{seed},{seed},{seed},{seed}"
        cmd = [
            sys.executable,
            "-c",
            runner_code,
            "--model", "hf",
            "--model_args", f"pretrained={model_path},dtype=bfloat16,trust_remote_code=True",
            "--tasks", "arc_easy,hellaswag,piqa,boolq,lambada_openai",
            "--num_fewshot", "0",
            "--batch_size", str(batch_size),
            "--seed", seed_arg,
            "--output_path", str(lm_dir),
        ]
        subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
        existing = sorted(lm_dir.rglob("results_*.json"))
    if not existing:
        return {}
    raw = json.loads(existing[-1].read_text(encoding="utf-8")).get("results", {})

    def _pick(task: str, keys: tuple[str, ...]) -> float | None:
        d = raw.get(task) or {}
        for k in keys:
            if k in d and d[k] is not None:
                return float(d[k])
        return None

    arc = _pick("arc_easy", ("acc_norm,none", "acc,none"))
    hs = _pick("hellaswag", ("acc_norm,none", "acc,none"))
    piqa = _pick("piqa", ("acc_norm,none", "acc,none"))
    boolq = _pick("boolq", ("acc,none",))
    lam_acc = _pick("lambada_openai", ("acc,none",))
    lam_ppl = _pick("lambada_openai", ("perplexity,none",))
    four = [v * 100.0 for v in (arc, hs, piqa, boolq) if v is not None]
    return {
        "arc_easy": round(arc * 100.0, 2) if arc is not None else None,
        "hellaswag": round(hs * 100.0, 2) if hs is not None else None,
        "piqa": round(piqa * 100.0, 2) if piqa is not None else None,
        "boolq": round(boolq * 100.0, 2) if boolq is not None else None,
        "avg4": round(sum(four) / len(four), 2) if len(four) == 4 else None,
        "lambada_acc": round(lam_acc * 100.0, 2) if lam_acc is not None else None,
        "lambada_ppl": round(lam_ppl, 2) if lam_ppl is not None else None,
    }


def _self_test() -> None:
    """Verify exact equivalence between our O(V) n-gram scorer and wm_data/kgw.py for n=1, 2, 3."""
    vocab = 512
    prompt = [11, 22, 33, 44, 55]
    resp = [101, 202, 101, 202, 303, 404, 101, 202, 505, 60]
    for scheme in ("concat", "minhash"):
        for n in (1, 2, 3):
            cfg = KGWConfig(gamma=0.5, delta=3.0, hash_key=15_485_863, context_width=n, seeding_scheme=scheme)
            ref = kgw_score(prompt, resp, vocab, cfg, device="cpu", include_deduplicated=True)
            pairs = set(extract_ngram_context_pairs(prompt, resp, n))
            got = score_dedup_context_token_pairs(pairs, vocab_size=vocab, config=cfg, device="cpu")
            assert got["unique_total"] == ref["dedup_num_tokens"], f"total mismatch n={n} {scheme}"
            assert got["unique_green"] == ref["dedup_green_tokens"], f"green mismatch n={n} {scheme}"
            assert abs(got["z_score"] - float(ref["dedup_z_score"])) < 1e-12
    print("[eval_ngram_radioactivity self-test PASSED] Exact match with wm_data/kgw.py for n=1,2,3 (concat & minhash).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--model-name", type=str)
    parser.add_argument("--model-path", type=str)
    parser.add_argument("--teacher-model", type=str, default="/app/public_models/Qwen2.5-14B-Instruct")
    parser.add_argument("--train-parquet", type=Path)
    parser.add_argument("--test-parquet", type=Path)
    parser.add_argument("--clean-eval-parquet", type=Path, default=REPO_ROOT / "data/dolly15k_qwen2_5_14b_clean_test.parquet")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--context-width", type=int, default=2)
    parser.add_argument("--seeding-scheme", choices=("concat", "minhash"), default="concat")
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--delta", type=float, default=3.0)
    parser.add_argument("--hash-key", type=int, default=15_485_863)
    parser.add_argument("--max-prompt-len", type=int, default=1024)
    parser.add_argument("--max-response-len", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.45)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--lmeval-batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wn-rules", type=Path, default=None, help="Optional ACL WN rule JSON applied during black-box vLLM generation.")
    parser.add_argument("--wn-strength", type=float, default=2.5, help="WN inverse watermark strength (default: 2.5).")
    parser.add_argument("--skip-lmeval", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        _self_test()
        return

    for req in ("model_name", "model_path", "train_parquet", "test_parquet", "out_dir"):
        if getattr(args, req) is None:
            parser.error(f"--{req.replace('_', '-')} is required unless --self-test is passed.")

    t0 = time.time()
    model_out = args.out_dir / args.model_name
    model_out.mkdir(parents=True, exist_ok=True)
    record_path = model_out / "ngram_eval_record.json"
    if record_path.exists() and not args.overwrite:
        print(f"[eval_ngram] Skip existing record -> {record_path}", flush=True)
        return

    from transformers import AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    teacher_tok = AutoTokenizer.from_pretrained(args.teacher_model, trust_remote_code=True)
    kgw_cfg = KGWConfig(
        gamma=args.gamma,
        delta=args.delta,
        hash_key=args.hash_key,
        context_width=args.context_width,
        seeding_scheme=args.seeding_scheme,
    )

    print(f"[eval_ngram] Building teacher {args.context_width}-gram context set from {args.train_parquet}...", flush=True)
    teacher_ctx_set = _build_teacher_context_set(
        args.train_parquet, teacher_tok, args.context_width, args.max_prompt_len, args.max_response_len
    )
    print(f"[eval_ngram] Teacher corpus unique {args.context_width}-gram contexts: {len(teacher_ctx_set):,}", flush=True)

    print(f"[eval_ngram] [1/3] Black-box Dolly-500 generation & n-gram KGW scoring for {args.model_name}...", flush=True)
    bb_res = run_blackbox_dolly_generation_and_score(
        model_path=args.model_path,
        teacher_tok=teacher_tok,
        test_parquet=args.test_parquet,
        clean_ref_parquet=args.clean_eval_parquet,
        teacher_ctx_set=teacher_ctx_set,
        kgw_config=kgw_cfg,
        out_dir=model_out,
        max_prompt_len=args.max_prompt_len,
        max_new_tokens=args.max_new_tokens,
        gpu_mem_util=args.gpu_memory_utilization,
        seed=args.seed,
        overwrite=args.overwrite,
        device=device,
        wn_rules=args.wn_rules,
        wn_strength=args.wn_strength,
    )

    print(f"[eval_ngram] [2/3] White-box Open-Weight (orig + train) & Clean NLL for {args.model_name}...", flush=True)
    ow_orig, ow_train, clean_nll = run_open_weight_and_clean_nll(
        model_path=args.model_path,
        teacher_tok=teacher_tok,
        orig_parquet=args.test_parquet,
        train_parquet=args.train_parquet,
        clean_eval_parquet=args.clean_eval_parquet,
        kgw_config=kgw_cfg,
        max_prompt_len=args.max_prompt_len,
        max_resp_len=args.max_response_len,
        eval_batch_size=args.eval_batch_size,
        device=device,
    )

    lm_res: dict[str, Any] = {}
    if not args.skip_lmeval:
        print(f"[eval_ngram] [3/3] Running lm_eval for {args.model_name}...", flush=True)
        lm_res = run_lmeval_tasks(args.model_path, model_out, batch_size=args.lmeval_batch_size, seed=args.seed)

    record = {
        "model_name": args.model_name,
        "model_path": args.model_path,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "wn_rules": str(args.wn_rules) if args.wn_rules is not None else None,
        "wn_strength": args.wn_strength if args.wn_rules is not None else None,
        "kgw_config": {
            "context_width": args.context_width,
            "seeding_scheme": args.seeding_scheme,
            "gamma": args.gamma,
            "delta": args.delta,
            "hash_key": args.hash_key,
        },
        "teacher_unique_contexts": len(teacher_ctx_set),
        "open_weight": {"orig": ow_orig, "train": ow_train},
        "blackbox_dolly": bb_res,
        "clean_val_nll": clean_nll,
        "lm_eval": lm_res,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    tmp = record_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(record_path)
    print(
        f"[eval_ngram] DONE {args.model_name} (n={args.context_width}, {args.seeding_scheme}) | "
        f"OW_orig z={ow_orig['center_z']:+.2f} (TPR@5%={ow_orig['tpr_at_5pct']:.1f}%) | "
        f"OW_train z={ow_train['center_z']:+.2f} | "
        f"BB_full z={bb_res['bb_full_kgw']['z_score']:+.2f} | "
        f"BB_sander z={bb_res['bb_sander_filtered']['z_score']:+.2f} | "
        f"ROUGE-L={bb_res['rouge_l_14b_clean']} | NLL={clean_nll.get('overall_nll')} | "
        f"Avg4={lm_res.get('avg4')}",
        flush=True,
    )


if __name__ == "__main__":
    main()
