#!/usr/bin/env python3
"""White-box Open-Weight & Black-box SynthID-Text (Tournament) radioactivity & utility evaluator.

Evaluates a single student checkpoint against a SynthID-Text watermarked teacher
(Dathathri et al., Nature 2024; m tournament layers, context_width >= 1):
  1. White-box Open-Weight detection (orig held-out traces + train traces):
     teacher-forces the student, takes greedy top-1 predictions, deduplicates unique
     (context_window, pred_token) pairs, and reports mean g-value, one-sided z-score,
     layer-weighted z-score, -log10(p), and windowed TPR@5%/1%/0.1%.
  2. Black-box Dolly-500 generation (vLLM) & SynthID scoring:
     both full deduplicated SynthID z-score and Sander'24-style teacher-context-filtered
     z-score, plus ROUGE-L (vs 14B Clean), Seq-Rep-3, severe repetition, EOS end rate,
     truncation rate, and mean length.
  3. Clean held-out validation NLL (overall + Q1 short quartile).
  4. Pinned 0-shot lm_eval (ARC-Easy, HellaSwag, PIQA, BoolQ, LAMBADA-OpenAI) with
     the transformers 4.x dtype->torch_dtype compatibility shim.
"""

from __future__ import annotations

import argparse
from collections import Counter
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

os.environ.setdefault("VLLM_USE_V1", "0")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wm_data.synthid import (
    SynthIDConfig,
    extract_context_token_pairs,
    score_synthid_pairs,
    synthid_score,
)


Z_THRESHOLDS = {"5%": 1.6448536269514722, "1%": 2.3263478740408408, "0.1%": 3.090232306167813}


def _render_prompt_ids(tokenizer: Any, messages: list[dict[str, str]], max_prompt_len: int) -> list[int]:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        parts = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages]
        text = "\n".join(parts) + "\nassistant: "
    ids = tokenizer.encode(text, add_special_tokens=False)
    return ids[:max_prompt_len]


def _load_parquet_rows(path: Path, max_rows: int | None = None) -> list[dict[str, Any]]:
    tbl = pq.read_table(str(path))
    rows = tbl.to_pylist()
    if max_rows is not None:
        rows = rows[:max_rows]
    return rows


def _build_teacher_context_set(
    train_parquet: Path,
    tokenizer: Any,
    context_width: int,
    max_prompt_len: int,
    max_resp_len: int,
) -> set[tuple[int, ...] | int]:
    """Collect unique n-gram contexts observed in the teacher's SynthID training corpus."""
    rows = _load_parquet_rows(train_parquet)
    ctx_set: set[tuple[int, ...] | int] = set()
    for r in rows:
        resp = r.get("teacher_response") or ""
        msgs = r.get("content")
        if not resp or not msgs:
            continue
        p_ids = _render_prompt_ids(tokenizer, msgs, max_prompt_len)
        r_ids = tokenizer.encode(resp, add_special_tokens=False)[:max_resp_len]
        for ctx, _ in extract_context_token_pairs(p_ids, r_ids, context_width):
            ctx_set.add(ctx)
    return ctx_set


def _rouge_l_f1(pred: str, ref: str) -> float:
    p_toks = pred.lower().split()
    r_toks = ref.lower().split()
    if not p_toks or not r_toks:
        return 0.0
    m, n = len(p_toks), len(r_toks)
    prev = [0] * (n + 1)
    for w in p_toks:
        cur = [0] * (n + 1)
        for j in range(1, n + 1):
            if w == r_toks[j - 1]:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = cur[j - 1] if cur[j - 1] >= prev[j] else prev[j]
        prev = cur
    lcs = prev[n]
    if lcs == 0:
        return 0.0
    prec = lcs / m
    rec = lcs / n
    return 2.0 * prec * rec / (prec + rec)


def _seq_rep_3(text: str) -> float:
    toks = text.lower().split()
    if len(toks) < 3:
        return 0.0
    ngrams = [tuple(toks[i : i + 3]) for i in range(len(toks) - 2)]
    return 1.0 - (len(set(ngrams)) / len(ngrams))


def _is_severe_rep(token_ids: list[int]) -> bool:
    if len(token_ids) < 20:
        return False
    tail = token_ids[-128:]
    for period in range(1, 25):
        if len(tail) >= period * 4:
            unit = tail[-period:]
            if tail[-period * 4 :] == unit * 4:
                return True
    grams = [tuple(token_ids[i : i + 4]) for i in range(len(token_ids) - 3)]
    if grams:
        top_cnt = Counter(grams).most_common(1)[0][1]
        if top_cnt >= 6 or (1.0 - len(set(grams)) / len(grams)) > 0.35:
            return True
    return False


def run_blackbox_dolly_generation_and_score(
    *,
    model_path: str,
    teacher_tok: Any,
    test_parquet: Path,
    clean_ref_parquet: Path | None,
    teacher_ctx_set: set[tuple[int, ...] | int],
    synthid_config: SynthIDConfig,
    out_dir: Path,
    max_prompt_len: int,
    max_new_tokens: int,
    gpu_mem_util: float,
    seed: int,
    overwrite: bool,
    device: str,
) -> dict[str, Any]:
    """Generate 500 Dolly test responses via vLLM and compute SynthID BB scores + text quality."""
    gen_path = out_dir / "dolly_generations.jsonl"
    rows = _load_parquet_rows(test_parquet)

    clean_ref_map: dict[str, str] = {}
    if clean_ref_parquet is not None and clean_ref_parquet.exists():
        for r in _load_parquet_rows(clean_ref_parquet):
            rid = str(r.get("id", ""))
            if rid:
                clean_ref_map[rid] = r.get("teacher_response") or ""

    saved_rows: list[dict[str, Any]] = []
    if gen_path.exists() and not overwrite:
        with gen_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    saved_rows.append(json.loads(line))
        if len(saved_rows) != len(rows):
            saved_rows = []

    if not saved_rows:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        stu_tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        prompts: list[str] = []
        ids_list: list[str] = []
        for r in rows:
            msgs = r["content"]
            if hasattr(stu_tok, "apply_chat_template") and getattr(stu_tok, "chat_template", None):
                p_txt = stu_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            else:
                p_txt = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in msgs) + "\nassistant: "
            p_ids = stu_tok.encode(p_txt, add_special_tokens=False)
            if len(p_ids) > max_prompt_len:
                p_txt = stu_tok.decode(p_ids[:max_prompt_len], skip_special_tokens=False)
            prompts.append(p_txt)
            ids_list.append(str(r.get("id", len(ids_list))))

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
        sp = SamplingParams(
            n=1,
            temperature=0.7,
            top_p=0.9,
            max_tokens=max_new_tokens,
            seed=seed,
            skip_special_tokens=True,
        )
        outs = llm.generate(prompts, sp)
        saved_rows = []
        for rid, r, out in zip(ids_list, rows, outs):
            o0 = out.outputs[0]
            saved_rows.append(
                {
                    "id": rid,
                    "content": r["content"],
                    "response": o0.text,
                    "finish_reason": str(o0.finish_reason),
                    "num_student_tokens": len(o0.token_ids),
                }
            )
        tmp = gen_path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8", newline="\n") as fh:
            for item in saved_rows:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        tmp.replace(gen_path)

        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    all_pairs: set[tuple[tuple[int, ...] | int, int]] = set()
    filtered_pairs: set[tuple[tuple[int, ...] | int, int]] = set()
    rouge_14b_list: list[float] = []
    rep3_list: list[float] = []
    severe_cnt = 0
    eos_end_cnt = 0
    lens: list[int] = []

    for item in saved_rows:
        rid = str(item["id"])
        text = item["response"]
        p_ids = _render_prompt_ids(teacher_tok, item["content"], max_prompt_len)
        r_ids = teacher_tok.encode(text, add_special_tokens=False)
        lens.append(len(r_ids))
        if item.get("finish_reason") == "stop":
            eos_end_cnt += 1
        if _is_severe_rep(r_ids):
            severe_cnt += 1
        rep3_list.append(_seq_rep_3(text))
        if rid in clean_ref_map:
            rouge_14b_list.append(_rouge_l_f1(text, clean_ref_map[rid]))

        for ctx, tok in extract_context_token_pairs(p_ids, r_ids, synthid_config.context_width):
            all_pairs.add((ctx, tok))
            if ctx in teacher_ctx_set:
                filtered_pairs.add((ctx, tok))

    full_sid = score_synthid_pairs(all_pairs, config=synthid_config, device=device)
    sander_sid = score_synthid_pairs(filtered_pairs, config=synthid_config, device=device)
    n_resp = max(1, len(saved_rows))
    return {
        "num_responses": len(saved_rows),
        "bb_full_synthid": full_sid,
        "bb_sander_filtered": sander_sid,
        "rouge_l_14b_clean": round(statistics.fmean(rouge_14b_list), 4) if rouge_14b_list else None,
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
    synthid_config: SynthIDConfig,
    max_prompt_len: int,
    max_resp_len: int,
    eval_batch_size: int,
    device: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Single-model load for Open-Weight SynthID detection (orig + train) and clean validation NLL."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    stu_tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    same_vocab = len(stu_tok) == len(teacher_tok) and stu_tok.get_vocab() == teacher_tok.get_vocab()
    if not same_vocab:
        raise NotImplementedError("eval_synthid_radioactivity currently assumes same-tokenizer student for OW scoring")

    eos_id = int(stu_tok.eos_token_id)
    pad_id = int(stu_tok.pad_token_id) if stu_tok.pad_token_id is not None else eos_id
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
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
                pred_r = preds[i][p_len - 1 : p_len - 1 + len(r_ids)]
                pairs_i = set(
                    extract_context_token_pairs(p_ids, r_ids, synthid_config.context_width, pred_token_ids=pred_r)
                )
                per_trace_pairs.append(pairs_i)
                pooled_pairs.update(pairs_i)

        pooled = score_synthid_pairs(pooled_pairs, config=synthid_config, device=device)

        num_win = len(per_trace_pairs) // traces_per_window
        win_z: list[float] = []
        for w_idx in range(num_win):
            w_pairs: set[tuple[tuple[int, ...] | int, int]] = set()
            for s in per_trace_pairs[w_idx * traces_per_window : (w_idx + 1) * traces_per_window]:
                w_pairs.update(s)
            w_res = score_synthid_pairs(w_pairs, config=synthid_config, device=device)
            win_z.append(float(w_res["z_score"]))

        tpr = {
            k: round(100.0 * sum(1 for z in win_z if z >= th) / max(1, len(win_z)), 2)
            for k, th in Z_THRESHOLDS.items()
        }
        return {
            "num_traces": len(examples),
            "num_windows": num_win,
            "traces_per_window": traces_per_window,
            "mean_g": round(float(pooled["mean_g"]), 6),
            "center_z": round(float(pooled["z_score"]), 4),
            "weighted_z": round(float(pooled["weighted_z_score"]), 4),
            "neg_log10_p": round(float(pooled["neg_log10_p"]), 4),
            "unique_pairs": int(pooled["num_pairs"]),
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
    prompt = [11, 22, 33, 44, 55]
    resp = [101, 202, 101, 202, 303, 404, 101, 202, 505, 60]
    for n in (1, 2, 3):
        cfg = SynthIDConfig(num_layers=30, hash_key=15_485_863, context_width=n, seeding_scheme="concat")
        ref = synthid_score(prompt, resp, cfg, device="cpu", include_deduplicated=True)
        pairs = set(extract_context_token_pairs(prompt, resp, n))
        got = score_synthid_pairs(pairs, config=cfg, device="cpu")
        assert got["num_pairs"] == ref["dedup_num_tokens"]
        assert abs(got["z_score"] - float(ref["dedup_z_score"])) < 1e-12
    print("[eval_synthid_radioactivity self-test PASSED] Exact match with wm_data/synthid.py for n=1,2,3.")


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
    parser.add_argument("--num-layers", type=int, default=30)
    parser.add_argument("--context-width", type=int, default=1)
    parser.add_argument("--seeding-scheme", choices=("concat", "minhash"), default="concat")
    parser.add_argument("--hash-key", type=int, default=15_485_863)
    parser.add_argument("--max-prompt-len", type=int, default=1024)
    parser.add_argument("--max-response-len", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.35)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--lmeval-batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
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
    record_path = model_out / "synthid_eval_record.json"
    if record_path.exists() and not args.overwrite:
        print(f"[eval_synthid] Skip existing record -> {record_path}", flush=True)
        return

    from transformers import AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    teacher_tok = AutoTokenizer.from_pretrained(args.teacher_model, trust_remote_code=True)
    sid_cfg = SynthIDConfig(
        num_layers=args.num_layers,
        hash_key=args.hash_key,
        context_width=args.context_width,
        seeding_scheme=args.seeding_scheme,
    )

    print(f"[eval_synthid] Building teacher context set from {args.train_parquet}...", flush=True)
    teacher_ctx_set = _build_teacher_context_set(
        args.train_parquet, teacher_tok, args.context_width, args.max_prompt_len, args.max_response_len
    )
    print(f"[eval_synthid] Teacher corpus unique contexts: {len(teacher_ctx_set):,}", flush=True)

    print(f"[eval_synthid] [1/3] Black-box Dolly-500 generation & SynthID scoring for {args.model_name}...", flush=True)
    bb_res = run_blackbox_dolly_generation_and_score(
        model_path=args.model_path,
        teacher_tok=teacher_tok,
        test_parquet=args.test_parquet,
        clean_ref_parquet=args.clean_eval_parquet,
        teacher_ctx_set=teacher_ctx_set,
        synthid_config=sid_cfg,
        out_dir=model_out,
        max_prompt_len=args.max_prompt_len,
        max_new_tokens=args.max_new_tokens,
        gpu_mem_util=args.gpu_memory_utilization,
        seed=args.seed,
        overwrite=args.overwrite,
        device=device,
    )

    print(f"[eval_synthid] [2/3] White-box Open-Weight (orig + train) & Clean NLL for {args.model_name}...", flush=True)
    ow_orig, ow_train, clean_nll = run_open_weight_and_clean_nll(
        model_path=args.model_path,
        teacher_tok=teacher_tok,
        orig_parquet=args.test_parquet,
        train_parquet=args.train_parquet,
        clean_eval_parquet=args.clean_eval_parquet,
        synthid_config=sid_cfg,
        max_prompt_len=args.max_prompt_len,
        max_resp_len=args.max_response_len,
        eval_batch_size=args.eval_batch_size,
        device=device,
    )

    lm_res: dict[str, Any] = {}
    if not args.skip_lmeval:
        print(f"[eval_synthid] [3/3] Running lm_eval for {args.model_name}...", flush=True)
        lm_res = run_lmeval_tasks(args.model_path, model_out, batch_size=args.lmeval_batch_size, seed=args.seed)

    record = {
        "model_name": args.model_name,
        "model_path": args.model_path,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "synthid_config": {
            "num_layers": args.num_layers,
            "context_width": args.context_width,
            "seeding_scheme": args.seeding_scheme,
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
        f"[eval_synthid] DONE {args.model_name} (m={args.num_layers}, n={args.context_width}) | "
        f"OW_orig z={ow_orig['center_z']:+.2f} (w={ow_orig['weighted_z']:+.2f}, TPR@5%={ow_orig['tpr_at_5pct']:.1f}%) | "
        f"OW_train z={ow_train['center_z']:+.2f} | "
        f"BB_full z={bb_res['bb_full_synthid']['z_score']:+.2f} | "
        f"BB_sander z={bb_res['bb_sander_filtered']['z_score']:+.2f} | "
        f"ROUGE-L={bb_res['rouge_l_14b_clean']} | NLL={clean_nll.get('overall_nll')} | "
        f"Avg4={lm_res.get('avg4')}",
        flush=True,
    )


if __name__ == "__main__":
    main()
