#!/usr/bin/env python3
"""06_output_head_sam (B3): Layer-Selective Output-Head / Late-Layer SAM.

Applies SAM worst-case weight perturbation ONLY to the late layers (last K
transformer blocks + lm_head) with a larger radius rho, acting as a parameter-space
low-pass filter that flattens high-frequency pseudo-random green-list boundaries
in the output space while keeping early/middle semantic & reasoning layers crisp.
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


def is_sam_target_param(name: str, num_layers: int, last_k: int) -> bool:
    if "lm_head" in name or "model.norm" in name:
        return True
    if "model.layers." in name:
        try:
            idx = int(name.split("model.layers.")[1].split(".")[0])
            return idx >= (num_layers - last_k)
        except Exception:
            return False
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_train_args(parser)
    parser.add_argument("--rho", type=float, default=0.10, help="SAM radius on late layers + lm_head")
    parser.add_argument("--last-k-layers", type=int, default=3, help="Number of final transformer blocks under SAM")
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = resolve_base_model(args.model_path)

    model, tokenizer = load_model_and_tokenizer(model_path, args.grad_checkpointing, device)
    num_layers = int(getattr(model.config, "num_hidden_layers", 24))

    sam_params = []
    other_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if is_sam_target_param(name, num_layers, args.last_k_layers):
            sam_params.append(p)
        else:
            other_params.append(p)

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

    all_params = sam_params + other_params
    optimizer = torch.optim.AdamW(all_params, lr=args.lr, weight_decay=args.weight_decay)

    print(
        f"[06_output_head_sam] samples={len(ds)}, total_steps={total_steps}, lr={args.lr}, "
        f"rho={args.rho}, last_k={args.last_k_layers}, sam_tensors={len(sam_params)}/{len(all_params)}",
        flush=True,
    )

    model.train()
    global_step = 0
    t0 = time.time()

    for epoch in range(args.epochs):
        macro_batches: list[dict[str, torch.Tensor]] = []
        for batch in loader:
            macro_batches.append(batch)
            if len(macro_batches) < grad_accum:
                continue

            # Step 1: Forward-backward to get gradient on late layers + lm_head
            optimizer.zero_grad(set_to_none=True)
            loss1_val = 0.0
            for mb in macro_batches:
                c_ids = mb["cond_input_ids"].to(device, non_blocking=True)
                c_mask = mb["cond_attention_mask"].to(device, non_blocking=True)
                c_lbl = mb["cond_labels"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = compute_causal_ce_loss(model(input_ids=c_ids, attention_mask=c_mask).logits, c_lbl) / grad_accum
                loss.backward()
                loss1_val += float(loss.item())

            sq_norm = 0.0
            for p in sam_params:
                if p.grad is not None:
                    sq_norm += float(p.grad.detach().float().pow(2).sum().item())
            gnorm = math.sqrt(max(sq_norm, 1e-18))
            scale = args.rho / gnorm

            eps_list: list[torch.Tensor | None] = []
            with torch.no_grad():
                for p in sam_params:
                    if p.grad is not None:
                        eps = (p.grad.detach() * scale).to(dtype=p.dtype)
                        p.add_(eps)
                        eps_list.append(eps)
                    else:
                        eps_list.append(None)

            # Step 2: Re-evaluate gradient at perturbed late layers + lm_head
            optimizer.zero_grad(set_to_none=True)
            loss2_val = 0.0
            for mb in macro_batches:
                c_ids = mb["cond_input_ids"].to(device, non_blocking=True)
                c_mask = mb["cond_attention_mask"].to(device, non_blocking=True)
                c_lbl = mb["cond_labels"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = compute_causal_ce_loss(model(input_ids=c_ids, attention_mask=c_mask).logits, c_lbl) / grad_accum
                loss.backward()
                loss2_val += float(loss.item())

            with torch.no_grad():
                for p, eps in zip(sam_params, eps_list):
                    if eps is not None:
                        p.sub_(eps)

            lr_now = build_cosine_lr(global_step, total_steps, warmup_steps, args.lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            torch.nn.utils.clip_grad_norm_(all_params, args.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1
            macro_batches.clear()

            if global_step % args.log_every == 0 or global_step == 1:
                print(
                    f"  [head-sam] step {global_step}/{total_steps} | loss={loss1_val:.4f} | "
                    f"perturbed={loss2_val:.4f} | gap={loss2_val - loss1_val:+.4f} | "
                    f"lr={lr_now:.2e} | eta={format_eta(t0, global_step, total_steps)}",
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
            "method": "06_output_head_sam",
            "model_path": model_path,
            "rho": args.rho,
            "last_k_layers": args.last_k_layers,
            "train_file": args.train_file,
            "steps": global_step,
            "elapsed_sec": round(time.time() - t0, 2),
            "args": vars(args),
        },
    )


if __name__ == "__main__":
    main()
