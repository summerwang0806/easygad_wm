#!/usr/bin/env python3
"""04_cross_loss_sam (B1): Cross-Loss Sharpness-Aware Minimization.

Repurposes SAM's two-step min-max perturbation from isotropic flatness to
invariance against prompt-blind watermark bias (zero extra parameters):
  1. Ascent step: compute gradient g_spur of prompt-blind loss L_CE(y | empty)
     over the macro-batch, and perturb weights theta <- theta + rho * g_spur / ||g_spur||.
  2. Descent step: at the perturbed point theta + eps_spur, compute gradient of
     conditional task loss L_CE(y | x), restore theta, and apply AdamW update.

By first-order Taylor expansion, this minimizes:
  L_task(theta) + rho * <grad L_task(theta), grad L_spur(theta) / ||grad L_spur||>
explicitly penalizing alignment between task updates and prompt-blind watermark bias.
"""

from __future__ import annotations

import argparse
import math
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
    parser.add_argument("--rho", type=float, default=0.05, help="SAM ascent perturbation radius along g_spur")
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
        f"[04_cross_loss_sam] samples={len(ds)}, total_steps={total_steps}, "
        f"lr={args.lr}, rho={args.rho}",
        flush=True,
    )

    model.train()
    global_step = 0
    t0 = time.time()
    params = [p for p in model.parameters() if p.requires_grad]

    for epoch in range(args.epochs):
        macro_batches: list[dict[str, torch.Tensor]] = []
        for batch in loader:
            macro_batches.append(batch)
            if len(macro_batches) < grad_accum:
                continue

            # --- Step 1: Compute prompt-blind gradient g_spur ---
            optimizer.zero_grad(set_to_none=True)
            spur_loss_val = 0.0
            for mb in macro_batches:
                u_ids = mb["uncond_input_ids"].to(device, non_blocking=True)
                u_mask = mb["uncond_attention_mask"].to(device, non_blocking=True)
                u_lbl = mb["uncond_labels"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss_u = compute_causal_ce_loss(model(input_ids=u_ids, attention_mask=u_mask).logits, u_lbl) / grad_accum
                loss_u.backward()
                spur_loss_val += float(loss_u.item())

            # Global L2 norm of g_spur
            sq_norm = 0.0
            for p in params:
                if p.grad is not None:
                    sq_norm += float(p.grad.detach().float().pow(2).sum().item())
            gnorm = math.sqrt(max(sq_norm, 1e-18))
            scale = args.rho / gnorm

            # Perturb theta <- theta + eps_spur and stash eps_spur
            eps_list: list[torch.Tensor | None] = []
            with torch.no_grad():
                for p in params:
                    if p.grad is not None:
                        eps = (p.grad.detach() * scale).to(dtype=p.dtype)
                        p.add_(eps)
                        eps_list.append(eps)
                    else:
                        eps_list.append(None)

            # --- Step 2: Compute conditional task gradient at theta + eps_spur ---
            optimizer.zero_grad(set_to_none=True)
            task_loss_val = 0.0
            for mb in macro_batches:
                c_ids = mb["cond_input_ids"].to(device, non_blocking=True)
                c_mask = mb["cond_attention_mask"].to(device, non_blocking=True)
                c_lbl = mb["cond_labels"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss_c = compute_causal_ce_loss(model(input_ids=c_ids, attention_mask=c_mask).logits, c_lbl) / grad_accum
                loss_c.backward()
                task_loss_val += float(loss_c.item())

            # Restore theta <- theta - eps_spur before optimizer step
            with torch.no_grad():
                for p, eps in zip(params, eps_list):
                    if eps is not None:
                        p.sub_(eps)

            lr_now = build_cosine_lr(global_step, total_steps, warmup_steps, args.lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1
            macro_batches.clear()

            if global_step % args.log_every == 0 or global_step == 1:
                print(
                    f"  [x-sam] step {global_step}/{total_steps} | task_loss={task_loss_val:.4f} | "
                    f"spur_loss={spur_loss_val:.4f} | lr={lr_now:.2e} | eta={format_eta(t0, global_step, total_steps)}",
                    flush=True,
                )
            if global_step >= total_steps:
                break
        if global_step >= total_steps:
            break

    save_hf_checkpoint(
        model,
        tokenizer,
        args.output_dir,
        {
            "method": "04_cross_loss_sam",
            "model_path": model_path,
            "rho": args.rho,
            "train_file": args.train_file,
            "steps": global_step,
            "elapsed_sec": round(time.time() - t0, 2),
            "args": vars(args),
        },
    )


if __name__ == "__main__":
    main()
