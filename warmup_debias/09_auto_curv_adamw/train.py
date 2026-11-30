#!/usr/bin/env python3
"""09_auto_curv_adamw (Route 1): Hyperparameter-Free Prompt-Blind Curvature-Decoupled AdamW.

Eliminates manual method-specific hyperparameters (no damp_beta, no manual LR
re-scaling) while preserving standard SFT defaults (e.g., lr=1e-6, beta1=0.9,
beta2=0.999) and watermark-family generality (KGW, multi-gram, semantic SIR):

  Module 1 — Prompt-Blind Spurious Proxy:
      Computes prompt-blind gradient g_spur = grad L_CE(y | empty) and tracks
      diagonal Fisher curvature EMA F_spur.

  Module 2 — First-Order Orthogonal Gradient Surgery (--ortho-proj, 0 hyperparams):
      Per-tensor closed-form one-sided projection removes positive alignment
      with the prompt-blind spurious direction before AdamW moments:
          g_clean = g_task - max(0, <g_task, g_spur>) / (||g_spur||^2 + eps) * g_spur

  Module 3 — Second-Order Budget-Preserving Wiener Curvature Reweighting (0 hyperparams):
      Computes parameter-free SNR gate per coordinate:
        - wiener: w_i = v_hat_i / (v_hat_i + F_spur_hat_i + eps)
        - sqrt:   w_i = sqrt(v_hat_i) / (sqrt(v_hat_i) + sqrt(F_spur_hat_i) + eps)
      Normalizes globally by mean(w) so mean(w_tilde) == 1.0, preserving the
      exact global effective step budget of vanilla AdamW while reallocating
      update budget away from watermark-sensitive high-curvature coordinates.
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
    parser.add_argument(
        "--curv-mode",
        choices=["wiener", "sqrt"],
        default="wiener",
        help="Parameter-free SNR curvature gate: wiener (v/(v+F)) or sqrt (sqrt(v)/(sqrt(v)+sqrt(F)))",
    )
    parser.add_argument(
        "--ortho-proj",
        action="store_true",
        help="Enable closed-form per-tensor first-order orthogonal projection against g_spur",
    )
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--adam-eps", type=float, default=1e-8)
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

    params = [p for p in model.parameters() if p.requires_grad]
    exp_avg = [torch.zeros_like(p, dtype=torch.float32) for p in params]
    exp_avg_sq = [torch.zeros_like(p, dtype=torch.float32) for p in params]
    fisher_spur = [torch.zeros_like(p, dtype=torch.float32) for p in params]
    spur_grads_buf: list[torch.Tensor | None] = [None] * len(params)

    tag = f"auto_{'proj_' if args.ortho_proj else ''}{args.curv_mode}_curv"
    print(
        f"[09_auto_curv_adamw:{tag}] samples={len(ds)}, total_steps={total_steps}, "
        f"lr={args.lr}, curv_mode={args.curv_mode}, ortho_proj={args.ortho_proj}",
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

            # 1. Prompt-blind gradient g_spur -> update diagonal Fisher EMA
            model.zero_grad(set_to_none=True)
            spur_loss_val = 0.0
            for mb in macro_batches:
                u_ids = mb["uncond_input_ids"].to(device, non_blocking=True)
                u_mask = mb["uncond_attention_mask"].to(device, non_blocking=True)
                u_lbl = mb["uncond_labels"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss_u = compute_causal_ce_loss(model(input_ids=u_ids, attention_mask=u_mask).logits, u_lbl) / grad_accum
                loss_u.backward()
                spur_loss_val += float(loss_u.item())

            # Align gradient norm scale with g_task so v_hat and fs_hat are directly comparable
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)

            with torch.no_grad():
                for idx, (p, fs) in enumerate(zip(params, fisher_spur)):
                    if p.grad is not None:
                        g_s = p.grad.detach().float()
                        fs.mul_(args.beta2).addcmul_(g_s, g_s, value=1.0 - args.beta2)
                        if args.ortho_proj:
                            # Store compact bf16 copy for first-order orthogonal projection (~1GB for 0.5B)
                            spur_grads_buf[idx] = g_s.to(dtype=torch.bfloat16)
                    elif args.ortho_proj:
                        spur_grads_buf[idx] = None

            # 2. Conditional task gradient g_task
            model.zero_grad(set_to_none=True)
            task_loss_val = 0.0
            for mb in macro_batches:
                c_ids = mb["cond_input_ids"].to(device, non_blocking=True)
                c_mask = mb["cond_attention_mask"].to(device, non_blocking=True)
                c_lbl = mb["cond_labels"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss_c = compute_causal_ce_loss(model(input_ids=c_ids, attention_mask=c_mask).logits, c_lbl) / grad_accum
                loss_c.backward()
                task_loss_val += float(loss_c.item())

            # Optional Module 2: Per-tensor closed-form first-order orthogonal projection
            proj_count = 0
            total_grad_tensors = 0
            if args.ortho_proj:
                with torch.no_grad():
                    for idx, p in enumerate(params):
                        g_s_bf16 = spur_grads_buf[idx]
                        if p.grad is None or g_s_bf16 is None:
                            continue
                        total_grad_tensors += 1
                        g_t = p.grad.detach().float()
                        g_s = g_s_bf16.float()
                        dot = torch.sum(g_t * g_s)
                        if dot > 0.0:
                            denom_s = torch.sum(g_s * g_s) + 1e-12
                            g_t.add_(g_s, alpha=-float((dot / denom_s).item()))
                            p.grad.copy_(g_t.to(dtype=p.grad.dtype))
                            proj_count += 1
                        spur_grads_buf[idx] = None

            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)

            global_step += 1
            lr_now = build_cosine_lr(global_step - 1, total_steps, warmup_steps, args.lr, args.lr_schedule)
            bc1 = 1.0 - args.beta1 ** global_step
            bc2 = 1.0 - args.beta2 ** global_step

            # 3. Module 3: Budget-Preserving Parameter-Free Curvature Reweighting
            # Pass 3a: Update AdamW moments & compute global mean SNR gate
            w_sum = 0.0
            w_numel = 0
            with torch.no_grad():
                for p, m, v, fs in zip(params, exp_avg, exp_avg_sq, fisher_spur):
                    if p.grad is None:
                        continue
                    g = p.grad.detach().float()
                    m.mul_(args.beta1).add_(g, alpha=1.0 - args.beta1)
                    v.mul_(args.beta2).addcmul_(g, g, value=1.0 - args.beta2)

                    v_hat = v / bc2
                    fs_hat = fs / bc2
                    if args.curv_mode == "wiener":
                        w = v_hat / (v_hat + fs_hat + 1e-12)
                    else:
                        v_sqrt = v_hat.sqrt()
                        w = v_sqrt / (v_sqrt + fs_hat.sqrt() + 1e-12)
                    w_sum += float(w.sum().item())
                    w_numel += w.numel()

                global_mean_w = (w_sum / max(1, w_numel)) + 1e-12

                # Pass 3b: Apply budget-preserved curvature-reweighted AdamW update
                for p, m, v, fs in zip(params, exp_avg, exp_avg_sq, fisher_spur):
                    if p.grad is None:
                        continue
                    m_hat = m / bc1
                    v_hat = v / bc2
                    fs_hat = fs / bc2
                    v_sqrt = v_hat.sqrt()
                    if args.curv_mode == "wiener":
                        w = v_hat / (v_hat + fs_hat + 1e-12)
                    else:
                        w = v_sqrt / (v_sqrt + fs_hat.sqrt() + 1e-12)
                    w_norm = w / global_mean_w

                    step_update = w_norm * (m_hat / (v_sqrt + args.adam_eps))
                    if args.weight_decay > 0:
                        p.mul_(1.0 - lr_now * args.weight_decay)
                    p.add_((-lr_now * step_update).to(dtype=p.dtype))

            model.zero_grad(set_to_none=True)
            macro_batches.clear()

            if global_step % args.log_every == 0 or global_step == 1:
                proj_info = (
                    f" | proj={proj_count}/{max(1, total_grad_tensors)}"
                    if args.ortho_proj
                    else ""
                )
                print(
                    f"  [{tag}] step {global_step}/{total_steps} | task_loss={task_loss_val:.4f} | "
                    f"spur_loss={spur_loss_val:.4f} | mean_w={global_mean_w:.3f}{proj_info} | "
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
            "method": f"09_auto_curv_adamw:{tag}",
            "model_path": model_path,
            "curv_mode": args.curv_mode,
            "ortho_proj": args.ortho_proj,
            "train_file": args.train_file,
            "steps": global_step,
            "elapsed_sec": round(time.time() - t0, 2),
            "args": vars(args),
        },
    )


if __name__ == "__main__":
    main()
