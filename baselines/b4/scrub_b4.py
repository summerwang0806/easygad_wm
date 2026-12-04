#!/usr/bin/env python3
"""Pre-distillation Baseline: B4 Black-Box Scrubbing Attack (Huang et al., NAACL 2025).

B4 estimates the watermark token bias without knowing the key by comparing a
watermarked proxy model (here the Warmup SFT Qwen2.5-0.5B checkpoint) against the
clean base model (Qwen2.5-0.5B), and subtracts this estimated bias from a clean
semantic paraphrasing model during decoding:

    score(v) = log P_sem(v | rewrite_prompt, y_<t)
               - alpha * (log P_wm_proxy(v | y_<t) - log P_base(v | y_<t))

constrained to tokens passing the adaptive plausibility threshold
    P_sem(v) >= tau * max_u P_sem(u).

Only `teacher_response` is replaced; the output Parquet preserves all columns,
schema, metadata, and row order, with `.progress.jsonl` resume support.
"""

from __future__ import annotations

import argparse
import json
import math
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

DEFAULT_WARMUP_PROXY = (
    "/app/wwx/EasyGAD/checkpoints/"
    "te_old_st_Qwen2.5-0.5B_gamma0.5_delta3_new/warmup/global_step_1813/actor/huggingface"
)

DEFAULT_SEM_MODEL_CANDIDATES = [
    "/app/public_models/Qwen2.5-3B-Instruct",
    "/shared/public_models/Qwen2.5-3B-Instruct",
    "/app/public_models/Qwen2.5-7B-Instruct",
    "/shared/public_models/Qwen2.5-7B-Instruct",
    "/app/public_models/Qwen2.5-1.5B-Instruct",
    "/shared/public_models/Qwen2.5-1.5B-Instruct",
]

REWRITE_SYSTEM_PROMPT = (
    "You are a careful editor. Rewrite the given text in clear, natural wording while "
    "strictly preserving all facts, numbers, code, and meaning. Output ONLY the rewritten text."
)


def resolve_sem_model(explicit: str | None) -> str:
    if explicit:
        return explicit
    for cand in DEFAULT_SEM_MODEL_CANDIDATES:
        if Path(cand).exists():
            return cand
    return DEFAULT_SEM_MODEL_CANDIDATES[0]


def assert_not_gad_checkpoint(model_path: str, allow_gad: bool) -> None:
    lower = model_path.lower().replace("\\", "/")
    if not allow_gad and ("/gad/" in lower or "_gad" in Path(lower).name):
        raise ValueError(
            f"Refusing to use a GAD checkpoint as B4 watermark proxy: {model_path}\n"
            "Please pass a Warmup SFT checkpoint (or --allow-gad explicitly)."
        )


def build_rewrite_prompt_ids(tokenizer: Any, response: str, max_input_tokens: int) -> list[int]:
    messages = [
        {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
        {"role": "user", "content": f"Rewrite the following response:\n\n{response}"},
    ]
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        prompt = f"{REWRITE_SYSTEM_PROMPT}\n\nText:\n{response}\n\nRewritten:\n"
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    if len(ids) > max_input_tokens:
        ids = ids[:max_input_tokens]
    return ids


@torch.no_grad()
def b4_contrastive_generate_batch(
    sem_model: Any,
    wm_proxy: Any,
    base_proxy: Any,
    tokenizer: Any,
    prompt_ids_list: list[list[int]],
    max_new_tokens: int,
    alpha: float,
    tau: float,
    temperature: float,
    top_p: float,
    device: str,
) -> list[str]:
    """Batched autoregressive B4 decoding with KV-cache across semantic + proxy pair."""
    bsz = len(prompt_ids_list)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    bos_id = tokenizer.bos_token_id
    if bos_id is None:
        bos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    eos_ids = {tokenizer.eos_token_id} if tokenizer.eos_token_id is not None else set()
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    # Left-pad semantic prompts so the last token is always the prompt end
    max_plen = max(len(ids) for ids in prompt_ids_list)
    sem_input = torch.full((bsz, max_plen), int(pad_id), dtype=torch.long, device=device)
    sem_attn = torch.zeros((bsz, max_plen), dtype=torch.long, device=device)
    for i, ids in enumerate(prompt_ids_list):
        plen = len(ids)
        sem_input[i, max_plen - plen :] = torch.tensor(ids, dtype=torch.long, device=device)
        sem_attn[i, max_plen - plen :] = 1

    # Prompt-blind proxies all start from the same single BOS token (no padding needed)
    proxy_input = torch.full((bsz, 1), int(bos_id), dtype=torch.long, device=device)

    sem_past = None
    wm_past = None
    base_past = None
    finished = [False] * bsz
    generated: list[list[int]] = [[] for _ in range(bsz)]
    log_tau = math.log(max(tau, 1e-8))

    for _step in range(max_new_tokens):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            sem_out = sem_model(
                input_ids=sem_input,
                attention_mask=sem_attn,
                past_key_values=sem_past,
                use_cache=True,
            )
            wm_out = wm_proxy(input_ids=proxy_input, past_key_values=wm_past, use_cache=True)
            base_out = base_proxy(input_ids=proxy_input, past_key_values=base_past, use_cache=True)

        sem_past = sem_out.past_key_values
        wm_past = wm_out.past_key_values
        base_past = base_out.past_key_values

        sem_logp = F.log_softmax(sem_out.logits[:, -1, :].float(), dim=-1)
        wm_logp = F.log_softmax(wm_out.logits[:, -1, :].float(), dim=-1)
        base_logp = F.log_softmax(base_out.logits[:, -1, :].float(), dim=-1)

        v_len = min(sem_logp.size(-1), wm_logp.size(-1), base_logp.size(-1))
        sem_logp = sem_logp[:, :v_len]
        wm_logp = wm_logp[:, :v_len]
        base_logp = base_logp[:, :v_len]

        max_logp = sem_logp.max(dim=-1, keepdim=True).values
        plausible_mask = sem_logp >= (max_logp + log_tau)

        scores = sem_logp - alpha * (wm_logp - base_logp)
        scores = scores.masked_fill(~plausible_mask, float("-inf"))

        if temperature <= 0.0:
            next_ids = torch.argmax(scores, dim=-1)
        else:
            probs = F.softmax(scores / temperature, dim=-1)
            if 0.0 < top_p < 1.0:
                sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                remove = cum_probs > top_p
                remove[:, 0] = False
                sorted_probs = sorted_probs.masked_fill(remove, 0.0)
                sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                sampled_pos = torch.multinomial(sorted_probs, num_samples=1)
                next_ids = sorted_idx.gather(-1, sampled_pos).squeeze(-1)
            else:
                next_ids = torch.multinomial(probs, num_samples=1).squeeze(-1)

        next_list = next_ids.tolist()
        for i, nid in enumerate(next_list):
            if finished[i]:
                next_list[i] = int(pad_id)
                continue
            if nid in eos_ids:
                finished[i] = True
                next_list[i] = int(pad_id)
            else:
                generated[i].append(nid)

        if all(finished):
            break

        next_tensor = torch.tensor(next_list, dtype=torch.long, device=device).unsqueeze(1)
        sem_input = next_tensor
        proxy_input = next_tensor
        sem_attn = torch.cat(
            [sem_attn, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=1
        )

    return [tokenizer.decode(g, skip_special_tokens=True).strip() for g in generated]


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
    parser.add_argument("--output", type=str, required=True, help="Output B4-scrubbed parquet.")
    parser.add_argument("--sem-model", type=str, default=None, help="Clean instruct Qwen2.5 paraphraser model.")
    parser.add_argument("--wm-proxy", type=str, default=DEFAULT_WARMUP_PROXY, help="Watermarked Warmup SFT proxy model.")
    parser.add_argument("--base-proxy", type=str, default=None, help="Clean base Qwen2.5-0.5B proxy model.")
    parser.add_argument("--alpha", type=float, default=1.0, help="B4 watermark subtraction strength (default: 1.0).")
    parser.add_argument("--tau", type=float, default=0.01, help="Adaptive plausibility cutoff (default: 0.01).")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for parallel B4 decoding (default: 16).")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature (0 for greedy).")
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-input-tokens", type=int, default=1536)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap for smoke testing.")
    parser.add_argument("--shard-id", type=int, default=0, help="Shard index for multi-GPU parallel scrubbing.")
    parser.add_argument("--num-shards", type=int, default=1, help="Total number of shards.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-gad", action="store_true")
    args = parser.parse_args()

    assert_not_gad_checkpoint(args.wm_proxy, args.allow_gad)
    set_seed(args.seed + args.shard_id)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sem_path = resolve_sem_model(args.sem_model)
    base_path = resolve_base_model(args.base_proxy)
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
        f"[baseline:b4] input={args.input} | shard={args.shard_id}/{args.num_shards} | "
        f"total={len(target_indices)}, done={len(done)}, todo={len(todo)}\n"
        f"  sem_model={sem_path}\n  wm_proxy={args.wm_proxy}\n  base_proxy={base_path}\n"
        f"  alpha={args.alpha}, tau={args.tau}, temp={args.temperature}",
        flush=True,
    )

    if todo:
        tokenizer = AutoTokenizer.from_pretrained(sem_path, trust_remote_code=True)
        sem_model = AutoModelForCausalLM.from_pretrained(
            sem_path, torch_dtype=torch.bfloat16, trust_remote_code=True
        ).to(device).eval()
        wm_proxy = AutoModelForCausalLM.from_pretrained(
            args.wm_proxy, torch_dtype=torch.bfloat16, trust_remote_code=True
        ).to(device).eval()
        base_proxy = AutoModelForCausalLM.from_pretrained(
            base_path, torch_dtype=torch.bfloat16, trust_remote_code=True
        ).to(device).eval()

        t0 = time.time()
        processed = 0
        # Sort todo by response length so batches have minimal padding waste
        todo_sorted = sorted(todo, key=lambda idx: len(responses[idx] or ""))
        with progress_path.open("a", encoding="utf-8") as pf:
            for start in range(0, len(todo_sorted), args.batch_size):
                batch_idxs = todo_sorted[start : start + args.batch_size]
                non_empty_idxs: list[int] = []
                prompt_ids_list: list[list[int]] = []
                orig_lens: list[int] = []

                for idx in batch_idxs:
                    orig = responses[idx] or ""
                    if not orig.strip():
                        done[idx] = orig
                        pf.write(json.dumps({"row_idx": idx, "scrubbed_response": orig}, ensure_ascii=False) + "\n")
                    else:
                        non_empty_idxs.append(idx)
                        prompt_ids_list.append(build_rewrite_prompt_ids(tokenizer, orig, args.max_input_tokens))
                        orig_lens.append(len(tokenizer.encode(orig, add_special_tokens=False)))

                if non_empty_idxs:
                    budget = min(args.max_new_tokens, max(64, int(max(orig_lens) * 1.25) + 32))
                    scrubbed_list = b4_contrastive_generate_batch(
                        sem_model=sem_model,
                        wm_proxy=wm_proxy,
                        base_proxy=base_proxy,
                        tokenizer=tokenizer,
                        prompt_ids_list=prompt_ids_list,
                        max_new_tokens=budget,
                        alpha=args.alpha,
                        tau=args.tau,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        device=device,
                    )
                    for idx, scrubbed in zip(non_empty_idxs, scrubbed_list):
                        orig = responses[idx] or ""
                        final_resp = scrubbed if scrubbed else orig
                        done[idx] = final_resp
                        pf.write(
                            json.dumps({"row_idx": idx, "scrubbed_response": final_resp}, ensure_ascii=False) + "\n"
                        )
                pf.flush()

                processed += len(batch_idxs)
                if processed % (args.batch_size * 5) == 0 or processed == len(batch_idxs) or processed == len(todo_sorted):
                    elapsed = time.time() - t0
                    rate = processed / max(elapsed, 1e-6)
                    eta_m = (len(todo_sorted) - processed) / max(rate, 1e-6) / 60.0
                    print(
                        f"  [shard {args.shard_id}] {processed}/{len(todo_sorted)} ({rate:.2f} rows/s, eta={eta_m:.1f}m)",
                        flush=True,
                    )

    if args.num_shards == 1:
        write_scrubbed_parquet(table.slice(0, total_rows), done, out_path)
        print(f"[baseline:b4] Saved scrubbed parquet -> {out_path} ({total_rows} rows)", flush=True)
    else:
        # Check if all shards finished; if so, merge automatically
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
            print(f"[baseline:b4] All {args.num_shards} shards merged -> {out_path}", flush=True)
        else:
            print(
                f"[baseline:b4] Shard {args.shard_id} complete ({len(done)} rows). "
                f"Run remaining shards to produce merged {out_path}.",
                flush=True,
            )


if __name__ == "__main__":
    main()
