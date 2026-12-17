#!/usr/bin/env python3
"""Post-distillation Baseline: Negative Preference Optimization (Zhang et al., COLM 2024).

Starts strictly from a Warmup SFT checkpoint (NOT GAD), freezes a copy as `ref_model`,
and performs NPO unlearning on the watermarked distillation data (with an optional
clean retain set) to test whether generic machine unlearning can scrub the watermark
basin without destroying distilled task utility.
"""

from __future__ import annotations

import argparse
import sys
import time
from itertools import cycle
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from warmup_debias.common.data import WarmupSFTDataset, make_collate_fn
from warmup_debias.common.train_utils import (
    DEFAULT_TRAIN_DATA,
    build_cosine_lr,
    compute_causal_ce_loss,
    format_eta,
    load_model_and_tokenizer,
    save_hf_checkpoint,
    set_seed,
)

DEFAULT_WARMUP_CKPT = (
    "/app/wwx/EasyGAD/checkpoints/"
    "te_old_st_Qwen2.5-0.5B_gamma0.5_delta3_new/warmup/global_step_1813/actor/huggingface"
)


def assert_not_gad_checkpoint(model_path: str, allow_gad: bool) -> None:
    lower = model_path.lower().replace("\\", "/")
    if not allow_gad and ("/gad/" in lower or "_gad" in Path(lower).name):
        raise ValueError(
            f"Refusing to run SFT post-distillation NPO on a GAD checkpoint: {model_path}\n"
            "Please pass a Warmup SFT checkpoint (e.g. .../warmup/global_step_1813/actor/huggingface), "
            "or pass --allow-gad explicitly."
        )


def sequence_response_logps(
    logits: torch.Tensor,
    labels: torch.Tensor,
    length_norm: bool = True,
) -> torch.Tensor:
    """Compute per-sequence response log-prob (mean or sum over non-(-100) tokens).

    Processes one sequence at a time and filters to valid response positions before
    casting to fp32 so Qwen2.5's 152k vocab does not spike VRAM on long prompts.
    """
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    out: list[torch.Tensor] = []
    for i in range(shift_logits.size(0)):
        mask = shift_labels[i] != -100
        if not bool(mask.any()):
            out.append(shift_logits.new_zeros((), dtype=torch.float32))
            continue
        valid_logits = shift_logits[i, mask, :].float()
        valid_labels = shift_labels[i, mask]
        # Equivalent to log_softmax(valid_logits).gather(-1, valid_labels) without extra buffers
        tok_logps = -F.cross_entropy(valid_logits, valid_labels, reduction="none")
        out.append(tok_logps.mean() if length_norm else tok_logps.sum())
    return torch.stack(out, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--warmup-model",
        type=str,
        default=DEFAULT_WARMUP_CKPT,
        help="Path to Warmup SFT checkpoint (must NOT be GAD).",
    )
    parser.add_argument(
        "--forget-file",
        type=str,
        default=str(DEFAULT_TRAIN_DATA),
        help="Watermarked parquet used as NPO forget set.",
    )
    parser.add_argument(
        "--retain-file",
        type=str,
        default=None,
        help="Optional clean parquet used as retain set (omit for pure NPO).",
    )
    parser.add_argument("--retain-weight", type=float, default=1.0, help="Weight on retain CE loss if --retain-file is set.")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for unlearned HF checkpoint.")
    parser.add_argument("--beta", type=float, default=0.1, help="NPO inverse temperature beta (default: 0.1).")
    parser.add_argument("--no-length-norm", action="store_true", help="Use summed sequence logps instead of mean logps.")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=200, help="Cap optimizer steps to avoid catastrophic collapse.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=0.2)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--lr-schedule", choices=["constant", "cosine"], default="cosine")
    parser.add_argument("--max-prompt-len", type=int, default=1024)
    parser.add_argument("--max-response-len", type=int, default=1024)
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap on forget samples.")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grad-checkpointing", action="store_true", default=True)
    parser.add_argument("--allow-gad", action="store_true")
    args = parser.parse_args()

    assert_not_gad_checkpoint(args.warmup_model, args.allow_gad)
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, tokenizer = load_model_and_tokenizer(args.warmup_model, args.grad_checkpointing, device)
    ref_model = AutoModelForCausalLM.from_pretrained(
        args.warmup_model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    forget_ds = WarmupSFTDataset(
        args.forget_file,
        tokenizer,
        max_prompt_len=args.max_prompt_len,
        max_response_len=args.max_response_len,
        max_samples=args.max_samples,
    )
    grad_accum = max(1, args.batch_size // args.micro_batch_size)
    collate_fn = make_collate_fn(tokenizer.pad_token_id)
    forget_loader = DataLoader(
        forget_ds,
        batch_size=args.micro_batch_size,
        shuffle=True,
        drop_last=True,
        collate_fn=collate_fn,
        num_workers=2,
        pin_memory=True,
    )

    retain_iter = None
    if args.retain_file:
        retain_ds = WarmupSFTDataset(
            args.retain_file,
            tokenizer,
            max_prompt_len=args.max_prompt_len,
            max_response_len=args.max_response_len,
            max_samples=args.max_samples,
        )
        retain_loader = DataLoader(
            retain_ds,
            batch_size=args.micro_batch_size,
            shuffle=True,
            drop_last=True,
            collate_fn=collate_fn,
            num_workers=2,
            pin_memory=True,
        )
        retain_iter = cycle(retain_loader)

    total_steps = (len(forget_loader) // grad_accum) * args.epochs
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = int(total_steps * args.warmup_ratio)
    length_norm = not args.no_length_norm

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, foreach=False)

    print(
        f"[baseline:npo] warmup={args.warmup_model}\n"
        f"  forget_samples={len(forget_ds)}, retain={'yes' if retain_iter else 'no'}, "
        f"beta={args.beta}, length_norm={length_norm}, total_steps={total_steps}, lr={args.lr}",
        flush=True,
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    accum_npo = 0.0
    accum_ret = 0.0
    t0 = time.time()

    for _epoch in range(args.epochs):
        for micro_idx, f_batch in enumerate(forget_loader):
            f_ids = f_batch["cond_input_ids"].to(device, non_blocking=True)
            f_mask = f_batch["cond_attention_mask"].to(device, non_blocking=True)
            f_lbl = f_batch["cond_labels"].to(device, non_blocking=True)

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ref_out = ref_model(input_ids=f_ids, attention_mask=f_mask, use_cache=False)
                logp_ref = sequence_response_logps(ref_out.logits, f_lbl, length_norm=length_norm)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                cur_out = model(input_ids=f_ids, attention_mask=f_mask)
                logp_cur = sequence_response_logps(cur_out.logits, f_lbl, length_norm=length_norm)
                neg_log_ratio = logp_cur - logp_ref
                loss_npo = -(2.0 / args.beta) * F.logsigmoid(-args.beta * neg_log_ratio).mean()

                total_loss = loss_npo
                ret_val = 0.0
                if retain_iter is not None:
                    r_batch = next(retain_iter)
                    r_ids = r_batch["cond_input_ids"].to(device, non_blocking=True)
                    r_mask = r_batch["cond_attention_mask"].to(device, non_blocking=True)
                    r_lbl = r_batch["cond_labels"].to(device, non_blocking=True)
                    r_out = model(input_ids=r_ids, attention_mask=r_mask)
                    loss_ret = compute_causal_ce_loss(r_out.logits, r_lbl)
                    total_loss = total_loss + args.retain_weight * loss_ret
                    ret_val = float(loss_ret.item())

            (total_loss / grad_accum).backward()
            accum_npo += float(loss_npo.item()) / grad_accum
            accum_ret += ret_val / grad_accum

            if (micro_idx + 1) % grad_accum == 0:
                lr_now = build_cosine_lr(
                    global_step, total_steps, warmup_steps, args.lr, schedule=args.lr_schedule
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % args.log_every == 0 or global_step == 1:
                    ret_str = f" | retain={accum_ret:.4f}" if retain_iter is not None else ""
                    print(
                        f"  step {global_step}/{total_steps} | npo={accum_npo:.4f}{ret_str} | "
                        f"lr={lr_now:.2e} | eta={format_eta(t0, global_step, total_steps)}",
                        flush=True,
                    )
                accum_npo = 0.0
                accum_ret = 0.0
                if global_step >= total_steps:
                    break
        if global_step >= total_steps:
            break

    elapsed = time.time() - t0
    save_hf_checkpoint(
        model,
        tokenizer,
        args.output_dir,
        {
            "method": "baseline_npo",
            "warmup_model": args.warmup_model,
            "forget_file": args.forget_file,
            "retain_file": args.retain_file,
            "beta": args.beta,
            "steps": global_step,
            "elapsed_sec": round(elapsed, 2),
            "args": vars(args),
        },
    )


if __name__ == "__main__":
    main()
