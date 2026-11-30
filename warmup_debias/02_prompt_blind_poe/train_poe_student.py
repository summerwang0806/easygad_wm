#!/usr/bin/env python3
"""02_prompt_blind_poe (Step 2): Debiased Student Warmup via Prompt-Blind PoE.

During Warmup SFT, combines student conditional logits with the excess
unconditional bias:
  Delta_uncond(y_t | y_<t) = log p_wm(y_t | y_<t) - log p_base(y_t | y_<t)
  logits_train = logits_theta(y_t | x, y_<t) + alpha * Delta_uncond(y_t | y_<t)

Because Delta_uncond absorbs prompt-agnostic watermark statistics (regardless
of n-gram window size), the student theta does not need to enter the watermark
basin to minimize cross-entropy. After Warmup, Delta_uncond is discarded and
only the clean student theta is saved.
"""

from __future__ import annotations

import argparse
import sys
import time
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
    add_common_train_args,
    build_cosine_lr,
    format_eta,
    load_model_and_tokenizer,
    resolve_base_model,
    save_hf_checkpoint,
    set_seed,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_train_args(parser)
    parser.add_argument("--bias-model-path", type=str, required=True, help="Step-1 prompt-blind bias HF model")
    parser.add_argument("--poe-alpha", type=float, default=1.0, help="Weight on Delta_uncond in PoE logits")
    parser.add_argument("--delta-clamp", type=float, default=8.0, help="Clamp |Delta_uncond| for stability")
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = resolve_base_model(args.model_path)

    student, tokenizer = load_model_and_tokenizer(model_path, args.grad_checkpointing, device)

    print(f"[02_poe_step2] Loading frozen base & bias models on {device}...", flush=True)
    base_ref = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device)
    base_ref.eval()
    for p in base_ref.parameters():
        p.requires_grad_(False)

    bias_model = AutoModelForCausalLM.from_pretrained(args.bias_model_path, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device)
    bias_model.eval()
    for p in bias_model.parameters():
        p.requires_grad_(False)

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

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print(
        f"[02_poe_step2] samples={len(ds)}, total_steps={total_steps}, lr={args.lr}, "
        f"poe_alpha={args.poe_alpha}, delta_clamp={args.delta_clamp}",
        flush=True,
    )

    student.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    accum_loss = 0.0
    t0 = time.time()

    for epoch in range(args.epochs):
        for micro_idx, batch in enumerate(loader):
            c_ids = batch["cond_input_ids"].to(device, non_blocking=True)
            c_mask = batch["cond_attention_mask"].to(device, non_blocking=True)
            c_lbl = batch["cond_labels"].to(device, non_blocking=True)
            u_ids = batch["uncond_input_ids"].to(device, non_blocking=True)
            u_mask = batch["uncond_attention_mask"].to(device, non_blocking=True)
            c_starts = batch["cond_resp_starts"].tolist()
            u_starts = batch["uncond_resp_starts"].tolist()
            r_lens = batch["resp_lens"].tolist()

            with torch.no_grad():
                wm_u_logits = bias_model(input_ids=u_ids, attention_mask=u_mask).logits
                base_u_logits = base_ref(input_ids=u_ids, attention_mask=u_mask).logits

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                stu_logits = student(input_ids=c_ids, attention_mask=c_mask).logits

            # Compute token-aligned PoE cross-entropy over response positions
            sample_losses = []
            for i in range(c_ids.size(0)):
                cs = int(c_starts[i])
                us = int(u_starts[i])
                rl = int(r_lens[i])
                if rl <= 0 or cs <= 0 or us <= 0:
                    continue
                s_resp = stu_logits[i, cs - 1 : cs - 1 + rl, :]
                t_resp = c_lbl[i, cs : cs + rl]

                with torch.no_grad():
                    wm_lp = F.log_softmax(wm_u_logits[i, us - 1 : us - 1 + rl, :].float(), dim=-1)
                    base_lp = F.log_softmax(base_u_logits[i, us - 1 : us - 1 + rl, :].float(), dim=-1)
                    delta = (wm_lp - base_lp).clamp(-args.delta_clamp, args.delta_clamp)

                poe_logits = s_resp.float() + args.poe_alpha * delta
                sample_losses.append(F.cross_entropy(poe_logits, t_resp, ignore_index=-100, reduction="mean"))

            if not sample_losses:
                continue
            loss = torch.stack(sample_losses).mean() / grad_accum
            loss.backward()
            accum_loss += float(loss.item())

            if (micro_idx + 1) % grad_accum == 0:
                lr_now = build_cosine_lr(global_step, total_steps, warmup_steps, args.lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now
                torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % args.log_every == 0 or global_step == 1:
                    print(
                        f"  [poe_stu] step {global_step}/{total_steps} | loss={accum_loss:.4f} | "
                        f"lr={lr_now:.2e} | eta={format_eta(t0, global_step, total_steps)}",
                        flush=True,
                    )
                accum_loss = 0.0
                if global_step >= total_steps:
                    break
        if global_step >= total_steps:
            break

    save_hf_checkpoint(
        student,
        tokenizer,
        args.output_dir,
        {
            "method": "02_prompt_blind_poe",
            "model_path": model_path,
            "bias_model_path": args.bias_model_path,
            "poe_alpha": args.poe_alpha,
            "delta_clamp": args.delta_clamp,
            "train_file": args.train_file,
            "steps": global_step,
            "elapsed_sec": round(time.time() - t0, 2),
            "args": vars(args),
        },
    )


if __name__ == "__main__":
    main()
