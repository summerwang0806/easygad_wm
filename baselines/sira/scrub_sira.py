#!/usr/bin/env python3
"""Pre-distillation Baseline: SIRA Self-Information Rewrite Attack (Cheng et al., ICML 2025).

SIRA operates in a completely black-box, proxy-free manner:
  1. Compute token-level self-information (surprisal) of `teacher_response` using a
     clean reference language model:
         I(y_t) = -log P_ref(y_t | y_<t).
  2. Identify the top-p% highest self-information tokens (where statistical green-list
     watermark bias concentrates), map them to contiguous spans, and mark them with
     `[[...]]` markers.
  3. Use a clean local instruct LLM to selectively rewrite the marked high-surprisal
     words/phrases into natural alternatives while preserving meaning, facts, and code.

Only `teacher_response` is replaced; the output Parquet preserves all columns,
schema, metadata, and row order, with `.progress.jsonl` resume and multi-GPU sharding.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from warmup_debias.common.train_utils import DEFAULT_TRAIN_DATA, resolve_base_model, set_seed

DEFAULT_REWRITE_MODEL_CANDIDATES = [
    "/app/public_models/Qwen2.5-3B-Instruct",
    "/shared/public_models/Qwen2.5-3B-Instruct",
    "/app/public_models/Qwen2.5-7B-Instruct",
    "/shared/public_models/Qwen2.5-7B-Instruct",
    "/app/public_models/Qwen2.5-1.5B-Instruct",
    "/shared/public_models/Qwen2.5-1.5B-Instruct",
]

SIRA_SYSTEM_PROMPT = (
    "You are an editor. In the text below, certain high-surprisal words or short phrases "
    "are highlighted inside [[double brackets]]. Rewrite the text by replacing those "
    "highlighted words/phrases with natural, context-appropriate synonyms or smoother "
    "phrasing while keeping the rest of the text and all factual meaning intact. "
    "Do NOT keep any [[ or ]] brackets in your output. Output ONLY the rewritten text."
)

BRACKET_CLEAN_RE = re.compile(r"\[\[|\]\]")


def resolve_rewrite_model(explicit: str | None) -> str:
    if explicit:
        return explicit
    for cand in DEFAULT_REWRITE_MODEL_CANDIDATES:
        if Path(cand).exists():
            return cand
    return DEFAULT_REWRITE_MODEL_CANDIDATES[0]


@torch.no_grad()
def mark_high_surprisal_spans(
    text: str,
    ref_model: Any,
    ref_tokenizer: Any,
    percentile: float,
    max_tokens: int,
    device: str,
) -> str:
    """Compute token self-information and wrap top-p% surprisal spans with [[...]]."""
    enc = ref_tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_tokens,
    )
    ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    if len(ids) < 4:
        return text

    bos_id = ref_tokenizer.bos_token_id
    if bos_id is None:
        bos_id = ref_tokenizer.eos_token_id if ref_tokenizer.eos_token_id is not None else 0

    input_ids = torch.tensor([[int(bos_id)] + ids], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = ref_model(input_ids=input_ids).logits[0, :-1, :].float()
    log_probs = F.log_softmax(logits, dim=-1)
    target = torch.tensor(ids, dtype=torch.long, device=device)
    surprisals = (-log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)).cpu().tolist()

    # Select eligible non-whitespace/non-punctuation tokens
    eligible: list[tuple[int, float]] = []
    for idx, ((s, e), surp) in enumerate(zip(offsets, surprisals)):
        piece = text[s:e]
        if e > s and any(ch.isalnum() for ch in piece):
            eligible.append((idx, surp))

    if not eligible:
        return text

    k = max(1, int(round(len(eligible) * percentile)))
    eligible_sorted = sorted(eligible, key=lambda x: x[1], reverse=True)
    selected_idx = {idx for idx, _ in eligible_sorted[:k]}

    # Merge adjacent/overlapping selected character spans
    spans: list[list[int]] = []
    for idx in sorted(selected_idx):
        s, e = offsets[idx]
        if e <= s:
            continue
        if spans and s <= spans[-1][1] + 1:
            spans[-1][1] = max(spans[-1][1], e)
        else:
            spans.append([s, e])

    # Reconstruct marked text
    out_parts: list[str] = []
    cursor = 0
    for s, e in spans:
        if s > cursor:
            out_parts.append(text[cursor:s])
        out_parts.append(f"[[{text[s:e]}]]")
        cursor = e
    if cursor < len(text):
        out_parts.append(text[cursor:])
    return "".join(out_parts)


def build_rewrite_prompt(tokenizer: Any, marked_text: str) -> str:
    messages = [
        {"role": "system", "content": SIRA_SYSTEM_PROMPT},
        {"role": "user", "content": marked_text},
    ]
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"{SIRA_SYSTEM_PROMPT}\n\n{marked_text}\n\nRewritten:\n"


@torch.no_grad()
def batch_rewrite(
    rewrite_model: Any,
    rewrite_tokenizer: Any,
    marked_texts: list[str],
    orig_texts: list[str],
    max_input_tokens: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    device: str,
) -> list[str]:
    prompts = [build_rewrite_prompt(rewrite_tokenizer, mt) for mt in marked_texts]
    rewrite_tokenizer.padding_side = "left"
    if rewrite_tokenizer.pad_token_id is None:
        rewrite_tokenizer.pad_token = rewrite_tokenizer.eos_token

    inputs = rewrite_tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_input_tokens,
    ).to(device)
    prompt_len = inputs["input_ids"].shape[1]

    max_orig_toks = max(len(rewrite_tokenizer.encode(t, add_special_tokens=False)) for t in orig_texts)
    budget = min(max_new_tokens, max(64, int(max_orig_toks * 1.25) + 32))

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": budget,
        "pad_token_id": rewrite_tokenizer.pad_token_id,
    }
    if temperature > 0.0:
        gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": top_p})
    else:
        gen_kwargs["do_sample"] = False

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_ids = rewrite_model.generate(**inputs, **gen_kwargs)

    results: list[str] = []
    for i, orig in enumerate(orig_texts):
        gen_toks = out_ids[i, prompt_len:]
        decoded = rewrite_tokenizer.decode(gen_toks, skip_special_tokens=True).strip()
        decoded = BRACKET_CLEAN_RE.sub("", decoded).strip()
        results.append(decoded if decoded else orig)
    return results


def load_progress(progress_path: Path) -> dict[int, str]:
    done: dict[int, str] = {}
    if not progress_path.exists():
        return done
    with progress_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            done[int(rec["row_idx"])] = rec["scrubbed_response"]
    return done


def write_scrubbed_parquet(
    src_table: pa.Table,
    scrubbed_map: dict[int, str],
    output_path: Path,
) -> None:
    orig_resps = src_table["teacher_response"].to_pylist()
    new_resps = [scrubbed_map.get(i, orig_resps[i]) for i in range(len(orig_resps))]
    col_idx = src_table.schema.get_field_index("teacher_response")
    new_table = src_table.set_column(
        col_idx,
        src_table.schema.field(col_idx),
        pa.array(new_resps, type=src_table.schema.field(col_idx).type),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(new_table, str(output_path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=str, default=str(DEFAULT_TRAIN_DATA), help="Input watermarked parquet.")
    parser.add_argument("--output", type=str, required=True, help="Output SIRA-scrubbed parquet.")
    parser.add_argument("--ref-model", type=str, default=None, help="Clean reference LM for self-information scoring.")
    parser.add_argument("--rewrite-model", type=str, default=None, help="Clean instruct LLM for selective rewriting.")
    parser.add_argument(
        "--surprisal-percentile",
        type=float,
        default=0.25,
        help="Fraction of highest self-information tokens to mark for rewriting (default: 0.25).",
    )
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for rewrite generation.")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-input-tokens", type=int, default=1536)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap for smoke testing.")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not 0.0 < args.surprisal_percentile <= 1.0:
        raise ValueError(f"--surprisal-percentile must be in (0, 1], got {args.surprisal_percentile}")

    set_seed(args.seed + args.shard_id)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ref_path = resolve_base_model(args.ref_model)
    rewrite_path = resolve_rewrite_model(args.rewrite_model)
    out_path = Path(args.output)
    progress_path = (
        out_path.with_suffix(out_path.suffix + f".shard{args.shard_id}.progress.jsonl")
        if args.num_shards > 1
        else out_path.with_suffix(out_path.suffix + ".progress.jsonl")
    )
    progress_path.parent.mkdir(parents=True, exist_ok=True)

    table = pq.read_table(args.input)
    responses = table["teacher_response"].to_pylist()
    total_rows = len(responses) if args.max_samples is None else min(len(responses), args.max_samples)
    target_indices = [i for i in range(total_rows) if i % args.num_shards == args.shard_id]

    done = load_progress(progress_path)
    todo = [i for i in target_indices if i not in done]
    print(
        f"[baseline:sira] input={args.input} | shard={args.shard_id}/{args.num_shards} | "
        f"total={len(target_indices)}, done={len(done)}, todo={len(todo)}\n"
        f"  ref_model={ref_path}\n  rewrite_model={rewrite_path}\n"
        f"  surprisal_percentile={args.surprisal_percentile}, batch_size={args.batch_size}",
        flush=True,
    )

    if todo:
        ref_tokenizer = AutoTokenizer.from_pretrained(ref_path, trust_remote_code=True, use_fast=True)
        ref_model = AutoModelForCausalLM.from_pretrained(
            ref_path, torch_dtype=torch.bfloat16, trust_remote_code=True
        ).to(device).eval()

        if rewrite_path == ref_path:
            rewrite_tokenizer, rewrite_model = ref_tokenizer, ref_model
        else:
            rewrite_tokenizer = AutoTokenizer.from_pretrained(rewrite_path, trust_remote_code=True)
            rewrite_model = AutoModelForCausalLM.from_pretrained(
                rewrite_path, torch_dtype=torch.bfloat16, trust_remote_code=True
            ).to(device).eval()

        t0 = time.time()
        processed = 0
        with progress_path.open("a", encoding="utf-8") as pf:
            for start in range(0, len(todo), args.batch_size):
                batch_idxs = todo[start : start + args.batch_size]
                orig_batch = [responses[i] or "" for i in batch_idxs]
                marked_batch = [
                    mark_high_surprisal_spans(
                        t, ref_model, ref_tokenizer, args.surprisal_percentile, args.max_input_tokens, device
                    )
                    if t.strip()
                    else t
                    for t in orig_batch
                ]
                rewritten_batch = batch_rewrite(
                    rewrite_model=rewrite_model,
                    rewrite_tokenizer=rewrite_tokenizer,
                    marked_texts=marked_batch,
                    orig_texts=orig_batch,
                    max_input_tokens=args.max_input_tokens,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    device=device,
                )

                for idx, scrubbed in zip(batch_idxs, rewritten_batch):
                    done[idx] = scrubbed
                    pf.write(json.dumps({"row_idx": idx, "scrubbed_response": scrubbed}, ensure_ascii=False) + "\n")
                pf.flush()

                processed += len(batch_idxs)
                if processed % (args.batch_size * 10) == 0 or processed == len(batch_idxs) or processed == len(todo):
                    elapsed = time.time() - t0
                    rate = processed / max(elapsed, 1e-6)
                    eta_m = (len(todo) - processed) / max(rate, 1e-6) / 60.0
                    print(
                        f"  [shard {args.shard_id}] {processed}/{len(todo)} ({rate:.2f} rows/s, eta={eta_m:.1f}m)",
                        flush=True,
                    )

    if args.num_shards == 1:
        write_scrubbed_parquet(table.slice(0, total_rows), done, out_path)
        print(f"[baseline:sira] Saved scrubbed parquet -> {out_path} ({total_rows} rows)", flush=True)
    else:
        all_done: dict[int, str] = {}
        all_ready = True
        for s in range(args.num_shards):
            sp = out_path.with_suffix(out_path.suffix + f".shard{s}.progress.jsonl")
            if not sp.exists():
                all_ready = False
                break
            all_done.update(load_progress(sp))
        if all_ready and len(all_done) >= total_rows:
            write_scrubbed_parquet(table.slice(0, total_rows), all_done, out_path)
            print(f"[baseline:sira] All {args.num_shards} shards merged -> {out_path}", flush=True)
        else:
            print(
                f"[baseline:sira] Shard {args.shard_id} complete ({len(done)} rows). "
                f"Run remaining shards to produce merged {out_path}.",
                flush=True,
            )


if __name__ == "__main__":
    main()
