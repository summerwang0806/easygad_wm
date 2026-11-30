#!/usr/bin/env python3
"""02_prompt_blind_poe (Step 1): Train the Prompt-Blind Unconditional Bias Model.

Trains a lightweight unconditional LM p_wm(y_t | y_<t) on the untouched teacher
responses ONLY (without seeing the prompt x). Because it never sees x, it cannot
learn the prompt-conditioned task and instead absorbs prompt-agnostic response
statistics — including ANY watermark (0-gram, 1-gram, n-gram, or full-prefix).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from warmup_debias.common.data import WarmupSFTDataset, make_collate_fn
from warmup_debias.common.train_utils import (
    add_common_train_args,
    build_cosine_lr,
    compute_causal_ce_loss,
    format_eta,
    load_model_and_tokenizer,
    resolve_base_model,
    save_hf_checkpoint,
    set_seed,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_train_args(parser)
    parser.set_defaults(lr=5e-6)  # slightly stronger LR so bias model absorbs watermark cleanly
    args = parser.parse_args()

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

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print(
        f"[02_poe_step1_uncond_bias] samples={len(ds)}, total_steps={total_steps}, lr={args.lr}",
        flush=True,
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    accum_loss = 0.0
    t0 = time.time()

    for epoch in range(args.epochs):
        for micro_idx, batch in enumerate(loader):
            u_ids = batch["uncond_input_ids"].to(device, non_blocking=True)
            u_mask = batch["uncond_attention_mask"].to(device, non_blocking=True)
            u_lbl = batch["uncond_labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=u_ids, attention_mask=u_mask)
                loss = compute_causal_ce_loss(out.logits, u_lbl) / grad_accum
            loss.backward()
            accum_loss += float(loss.item())

            if (micro_idx + 1) % grad_accum == 0:
                lr_now = build_cosine_lr(global_step, total_steps, warmup_steps, args.lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % args.log_every == 0 or global_step == 1:
                    print(
                        f"  [uncond] step {global_step}/{total_steps} | loss={accum_loss:.4f} | "
                        f"lr={lr_now:.2e} | eta={format_eta(t0, global_step, total_steps)}",
                        flush=True,
                    )
                accum_loss = 0.0
                if global_step >= total_steps:
                    break
        if global_step >= total_steps:
            break

    save_hf_checkpoint(
        model,
        tokenizer,
        args.output_dir,
        {
            "method": "02_poe_step1_uncond_bias",
            "model_path": model_path,
            "train_file": args.train_file,
            "steps": global_step,
            "elapsed_sec": round(time.time() - t0, 2),
            "args": vars(args),
        },
    )


if __name__ == "__main__":
    main()
