#!/usr/bin/env python3
"""In-distillation Baseline: Label Smoothing SFT (Muller et al., NeurIPS 2019).

Strictly mirrors `warmup_debias/01_vanilla_sft_ctrl/train.py` (same data pipeline,
fp32 master weights, bf16 autocast, lr=1e-6, batch_size=8, grad_clip=0.2, 1 epoch),
changing ONLY the causal cross-entropy loss to use `label_smoothing`.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from warmup_debias.common.data import WarmupSFTDataset, make_collate_fn
from warmup_debias.common.train_utils import (
    add_common_train_args,
    build_cosine_lr,
    format_eta,
    load_model_and_tokenizer,
    resolve_base_model,
    save_hf_checkpoint,
    set_seed,
)


def compute_label_smoothing_ce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    label_smoothing: float,
) -> torch.Tensor:
    """Shifted next-token cross-entropy with label smoothing over response tokens.

    Filters to valid (non-(-100)) positions BEFORE casting to fp32 to cut peak VRAM
    on Qwen2.5's 152k vocabulary by ~60% with numerically identical results.
    """
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != -100
    valid_logits = shift_logits[valid_mask].float()
    valid_labels = shift_labels[valid_mask]
    return F.cross_entropy(
        valid_logits,
        valid_labels,
        reduction="mean",
        label_smoothing=label_smoothing,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_train_args(parser)
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.1,
        help="Label smoothing factor epsilon in [0.0, 1.0) (default: 0.1)",
    )
    args = parser.parse_args()

    if not 0.0 <= args.label_smoothing < 1.0:
        raise ValueError(f"--label-smoothing must be in [0, 1), got {args.label_smoothing}")

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = resolve_base_model(args.model_path)

    model, tokenizer = load_model_and_tokenizer(model_path, args.grad_checkpointing, device)
    ds = WarmupSFTDataset(
        args.train_file,
        tokenizer,
        max_prompt_len=args.max_prompt_len,
        max_response_len=args.max_response_len,
        max_samples=args.max_samples,
    )
    grad_accum = max(1, args.batch_size // args.micro_batch_size)
    loader = DataLoader(
        ds,
        batch_size=args.micro_batch_size,
        shuffle=True,
        drop_last=True,
        collate_fn=make_collate_fn(tokenizer.pad_token_id),
        num_workers=2,
        pin_memory=True,
    )

    total_steps = (len(loader) // grad_accum) * args.epochs
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = int(total_steps * args.warmup_ratio)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, foreach=False)

    print(
        f"[baseline:label_smoothing] eps={args.label_smoothing}, samples={len(ds)}, "
        f"micro_bsz={args.micro_batch_size}, grad_accum={grad_accum}, "
        f"total_steps={total_steps}, lr={args.lr}, schedule={args.lr_schedule}",
        flush=True,
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    accum_loss = 0.0
    t0 = time.time()

    for _epoch in range(args.epochs):
        for micro_idx, batch in enumerate(loader):
            c_ids = batch["cond_input_ids"].to(device, non_blocking=True)
            c_mask = batch["cond_attention_mask"].to(device, non_blocking=True)
            c_lbl = batch["cond_labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=c_ids, attention_mask=c_mask)
                loss = compute_label_smoothing_ce_loss(out.logits, c_lbl, args.label_smoothing) / grad_accum
            loss.backward()
            accum_loss += float(loss.item())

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
                    print(
                        f"  step {global_step}/{total_steps} | loss={accum_loss:.4f} | "
                        f"lr={lr_now:.2e} | eta={format_eta(t0, global_step, total_steps)}",
                        flush=True,
                    )
                accum_loss = 0.0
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
            "method": "baseline_label_smoothing",
            "label_smoothing": args.label_smoothing,
            "model_path": model_path,
            "train_file": args.train_file,
            "steps": global_step,
            "elapsed_sec": round(elapsed, 2),
            "args": vars(args),
        },
    )


if __name__ == "__main__":
    main()
