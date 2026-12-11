#!/usr/bin/env python3
"""Parameter-level Open-Weight (reading-mode) evaluation for the 50-model suite.

Matches Table 7 (`tab:det-open-weight`) of the paper:
  - `orig.`: 512 held-out keyed teacher traces (`wm_basin_work/teacher_bank/key_0000_15485863.jsonl`)
  - `train`: 512 matched-size distillation training traces (`data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet`)

Supports BOTH:
  1. Same-vocabulary students (Qwen2.5, Qwen3): bit-identical fast path to `wm_basin/13_eval_open_weight.py`.
  2. Cross-vocabulary students (Llama-3.2, TinyLlama, Gemma-2, Pythia): teacher-forces in student
     token space and maps clean token-boundary greedy predictions into teacher KGW token space.

Also runnable standalone to score existing 0.5B checkpoints at exact 512/512 traces:
  python wm_basin/multi_model_suite/open_weight_50m.py --model-path <hf_dir> --out-json <out.json>
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wm_basin.core import (
    DEFAULT_GAMMA,
    DEFAULT_TEACHER_MODEL,
    DEFAULT_TRUE_KEY,
    read_jsonl,
    render_prompt_with_fallback,
)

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


def is_same_vocab_tokenizer(student_tok: Any, teacher_tok: Any) -> bool:
    """Check whether student and teacher share identical token IDs on standard text."""
    probe = "The quick brown fox jumps over 12345 lazy dogs.\nAnswer: yes!"
    try:
        s_ids = student_tok.encode(probe, add_special_tokens=False)
        t_ids = teacher_tok.encode(probe, add_special_tokens=False)
        return (s_ids == t_ids) and (len(student_tok) >= 150000)
    except Exception:
        return False


def build_green_table(
    traces_list: list[list[tuple[Any, str]]],
    teacher_tok: Any,
    vocab_size: int,
    hash_key: int,
    gamma: float,
    max_response_tokens: int,
    device: str,
) -> tuple[dict[int, int], np.ndarray]:
    """Build one shared exact CUDA-RNG KGW greenlist lookup table on CPU."""
    unique_prev: set[int] = set()
    for traces in traces_list:
        for _, resp in traces:
            r_ids = teacher_tok.encode(resp, add_special_tokens=False)[:max_response_tokens]
            for tid in r_ids[:-1]:
                if 0 <= tid < vocab_size:
                    unique_prev.add(int(tid))

    sorted_prev = sorted(unique_prev)
    prev_to_row = {tid: i for i, tid in enumerate(sorted_prev)}
    greenlist_size = max(1, int(vocab_size * gamma))

    t0 = time.time()
    gen = torch.Generator(device=device)
    green_table = np.zeros((len(sorted_prev), vocab_size), dtype=np.bool_)
    for row_idx, prev_tid in enumerate(sorted_prev):
        seed = (hash_key * int(prev_tid)) % (2**63 - 1)
        gen.manual_seed(seed)
        g_ids = torch.randperm(vocab_size, device=device, generator=gen)[:greenlist_size]
        green_table[row_idx, g_ids.cpu().numpy()] = True
    print(
        f"[open_weight_50m] Built shared green_table ({len(sorted_prev):,} prev tokens, "
        f"{green_table.nbytes / 1e9:.2f} GB) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return prev_to_row, green_table


def _finalize_counts(green: int, total: int, gamma: float, mode: str, n_traces: int) -> dict[str, Any]:
    z = (green - gamma * total) / math.sqrt(gamma * (1.0 - gamma) * total) if total > 0 else 0.0
    return {
        "num_traces": int(n_traces),
        "scoring_mode": mode,
        "unique_green": int(green),
        "unique_total": int(total),
        "center_z": round(float(z), 4),
        "neg_log10_p": round(float(neg_log10_p_from_z(z)), 4),
        "flagged_at_5pct": bool(z >= Z_THRESHOLDS["5%"]),
        "flagged_at_1pct": bool(z >= Z_THRESHOLDS["1%"]),
        "flagged_at_01pct": bool(z >= Z_THRESHOLDS["0.1%"]),
    }


@torch.no_grad()
def score_regime_open_weight(
    model: Any,
    student_tok: Any,
    teacher_tok: Any,
    traces: list[tuple[Any, str]],
    vocab_size: int,
    prev_to_row: dict[int, int],
    green_table: np.ndarray,
    gamma: float,
    max_prompt_tokens: int,
    max_response_tokens: int,
    batch_size: int,
    device: str,
    same_vocab: bool,
) -> dict[str, Any]:
    """Run single-pass teacher-forcing greedy next-token scoring on 512 traces."""
    pad_id = student_tok.pad_token_id
    if pad_id is None:
        pad_id = student_tok.eos_token_id if student_tok.eos_token_id is not None else 0

    tok_for_ids = teacher_tok if same_vocab else student_tok
    examples: list[tuple[list[int], int, int]] = []
    for msgs, resp in traces:
        prompt_text = render_prompt_with_fallback(tok_for_ids, msgs)
        p_ids = tok_for_ids.encode(prompt_text, add_special_tokens=False)[:max_prompt_tokens]
        r_ids = tok_for_ids.encode(resp, add_special_tokens=False)[:max_response_tokens]
        if len(r_ids) < 2:
            continue
        examples.append((p_ids + r_ids, len(p_ids), len(r_ids)))

    seen: set[tuple[int, int]] = set()
    green = 0
    total = 0

    for start in range(0, len(examples), batch_size):
        chunk = examples[start : start + batch_size]
        max_len = max(len(x[0]) for x in chunk)
        bsz = len(chunk)
        input_ids = torch.full((bsz, max_len), int(pad_id), dtype=torch.long, device=device)
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        for i, (ids, _, _) in enumerate(chunk):
            input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            attn_mask[i, : len(ids)] = 1

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=input_ids, attention_mask=attn_mask).logits

        for i, (ids, r_start, r_len) in enumerate(chunk):
            pos_lo = r_start
            pos_hi = r_start + r_len - 1
            if same_vocab:
                prev_tids = ids[pos_lo:pos_hi]
                preds = logits[i, pos_lo:pos_hi, :vocab_size].argmax(dim=-1).cpu().tolist()
                for pt, ct in zip(prev_tids, preds):
                    row_idx = prev_to_row.get(pt)
                    if row_idx is None or ct < 0 or ct >= vocab_size:
                        continue
                    pair = (pt, ct)
                    if pair not in seen:
                        seen.add(pair)
                        total += 1
                        if bool(green_table[row_idx, ct]):
                            green += 1
            else:
                r_stu_ids = ids[r_start : r_start + r_len]
                preds = logits[i, pos_lo:pos_hi, :].argmax(dim=-1).cpu().tolist()
                # Decode prefix token pieces once and map clean teacher token boundaries
                pieces = [student_tok.decode([tid], skip_special_tokens=True) for tid in r_stu_ids[:-1]]
                pred_pieces = [student_tok.decode([tid], skip_special_tokens=True) for tid in preds]
                prefix_acc = ""
                for piece, pred_piece in zip(pieces, pred_pieces):
                    prefix_acc += piece
                    if not pred_piece or not prefix_acc:
                        continue
                    tail = prefix_acc[-32:]
                    tail_ids = teacher_tok.encode(tail, add_special_tokens=False)
                    if not tail_ids:
                        continue
                    ext_ids = teacher_tok.encode(tail + pred_piece, add_special_tokens=False)
                    if len(ext_ids) <= len(tail_ids) or ext_ids[: len(tail_ids)] != tail_ids:
                        continue
                    pt = int(tail_ids[-1])
                    ct = int(ext_ids[len(tail_ids)])
                    row_idx = prev_to_row.get(pt)
                    if row_idx is None or ct < 0 or ct >= vocab_size:
                        continue
                    pair = (pt, ct)
                    if pair not in seen:
                        seen.add(pair)
                        total += 1
                        if bool(green_table[row_idx, ct]):
                            green += 1

    mode = "same_vocab_exact" if same_vocab else "cross_vocab_teacher_space"
    return _finalize_counts(green, total, gamma, mode, len(examples))


def evaluate_model_open_weight_512(
    model_path: str | Path,
    orig_traces_path: Path,
    train_parquet_path: Path,
    teacher_model: str = DEFAULT_TEACHER_MODEL,
    hash_key: int = DEFAULT_TRUE_KEY,
    gamma: float = DEFAULT_GAMMA,
    num_traces: int = 512,
    max_prompt_tokens: int = 512,
    max_response_tokens: int = 256,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Evaluate a single checkpoint on both orig (512 traces) and train (512 traces)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    teacher_tok = AutoTokenizer.from_pretrained(teacher_model, local_files_only=True, trust_remote_code=True)
    vocab_size = len(teacher_tok)

    student_tok = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=True)
    if student_tok.pad_token_id is None and student_tok.eos_token_id is not None:
        student_tok.pad_token = student_tok.eos_token
    same_vocab = is_same_vocab_tokenizer(student_tok, teacher_tok)

    orig_traces = load_traces_from_jsonl(orig_traces_path, num_traces)
    train_traces = load_traces_from_parquet(train_parquet_path, num_traces)
    prev_to_row, green_table = build_green_table(
        [orig_traces, train_traces],
        teacher_tok=teacher_tok,
        vocab_size=vocab_size,
        hash_key=hash_key,
        gamma=gamma,
        max_response_tokens=max_response_tokens,
        device=device,
    )

    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    orig_res = score_regime_open_weight(
        model, student_tok, teacher_tok, orig_traces, vocab_size, prev_to_row, green_table,
        gamma, max_prompt_tokens, max_response_tokens, batch_size, device, same_vocab,
    )
    train_res = score_regime_open_weight(
        model, student_tok, teacher_tok, train_traces, vocab_size, prev_to_row, green_table,
        gamma, max_prompt_tokens, max_response_tokens, batch_size, device, same_vocab,
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_path": str(model_path),
        "same_vocab": same_vocab,
        "num_traces_per_regime": int(num_traces),
        "orig": orig_res,
        "train": train_res,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", type=str, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, default=Path("wm_basin_work"))
    p.add_argument("--train-parquet", type=Path, default=REPO_ROOT / "data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet")
    p.add_argument("--teacher-model", type=str, default=DEFAULT_TEACHER_MODEL)
    p.add_argument("--hash-key", type=int, default=DEFAULT_TRUE_KEY)
    p.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    p.add_argument("--num-traces", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()

    orig_traces = args.work_dir / "teacher_bank" / f"key_0000_{args.hash_key}.jsonl"
    res = evaluate_model_open_weight_512(
        model_path=args.model_path,
        orig_traces_path=orig_traces,
        train_parquet_path=args.train_parquet,
        teacher_model=args.teacher_model,
        hash_key=args.hash_key,
        gamma=args.gamma,
        num_traces=args.num_traces,
        batch_size=args.batch_size,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_json.with_suffix(args.out_json.suffix + ".tmp")
    tmp.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(args.out_json)
    print(
        f"[open_weight_50m] DONE ({res['elapsed_sec']}s, same_vocab={res['same_vocab']}) | "
        f"orig: z={res['orig']['center_z']:+.2f} (-log10p={res['orig']['neg_log10_p']:.2f}) | "
        f"train: z={res['train']['center_z']:+.2f} (-log10p={res['train']['neg_log10_p']:.2f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
