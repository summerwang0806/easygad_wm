#!/usr/bin/env python3
"""10_auto_dual_space (Route 2): Hyperparameter-Free Dual-Space Debiasing.

Unifies upstream output-distribution debiasing and downstream parameter-space
curvature damping with ZERO manually tuned method hyperparameters (no poe_alpha,
no damp_beta, no manual LR compensation; uses vanilla SFT default lr=1e-6):

  Module 1 — Prompt-Blind Dual Decomposition:
      Uses the same prompt-blind invariance principle to expose both:
        (a) Logit-level watermark excess bias:
              Delta_uncond = log p_wm(y_t | y_<t) - log p_base(y_t | y_<t)
        (b) Parameter-level diagonal Fisher curvature F_spur from L_CE(y | empty).

  Module 2 — Upstream Uncertainty-Adaptive Distribution Debiasing (0 hyperparams):
      Uses frozen clean base model uncertainty u_t = 1 - p_base(y_t | x, y_<t) in [0, 1]
      to automatically modulate debiasing per token (replaces fixed poe_alpha=0.3):
        - adaptive_poe:
              logits_train = logits_theta(y_t | x, y_<t) + u_t * Delta_uncond(y_t | y_<t)
          Deterministic tokens (p_base -> 1 => u_t -> 0) suffer zero fluency damage;
          high-uncertainty watermark hotspots automatically absorb excess bias.
        - conf_reg (Utama et al., ACL 2020 inspired):
          At suspected watermark-boosted tokens where Delta_uncond(y_t) > 0, smoothly
          interpolates the supervision target toward the clean base distribution:
              q_t = (1 - u_t) * one_hot(y_t) + u_t * p_base(. | x, y_<t)

  Module 3 — Downstream Budget-Preserving Wiener Curvature Damping (0 hyperparams):
      Global-mean-normalized Wiener SNR gate w_tilde = w / mean(w) on AdamW updates
      (optional --ortho-proj for first-order orthogonal gradient surgery).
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
    parser.add_argument("--bias-model-path", type=str, default=None, help="Prompt-blind bias HF model (optional when --no-bias-gate)")
    parser.add_argument(
        "--dist-mode",
        choices=["adaptive_poe", "conf_reg", "vanilla"],
        default="adaptive_poe",
        help="Upstream distribution mode (use 'vanilla' for standalone purified curvature tests)",
    )
    parser.add_argument(
        "--curv-mode",
        choices=["wiener", "sqrt", "none"],
        default="wiener",
        help="Downstream parameter-free curvature gate (use 'none' for vanilla AdamW ablation)",
    )
    parser.add_argument(
        "--curv-proxy",
        choices=["uncond_ce", "wm_weighted_ce", "wm_logit_shift"],
        default="uncond_ce",
        help="Gradient proxy for F_spur: old full uncond_ce vs purified wm_weighted_ce / wm_logit_shift",
    )
    parser.add_argument(
        "--no-bias-gate",
        action="store_true",
        help="Ablation for conf_reg: remove I[Delta_uncond > 0] gate (use w_soft = u_t on all tokens)",
    )
    parser.add_argument(
        "--no-u-gate",
        action="store_true",
        help="Ablation for conf_reg: remove u_t uncertainty gate (use hard w_soft = I[Delta_uncond > 0])",
    )
    parser.add_argument(
        "--ortho-proj",
        action="store_true",
        help="Optional per-tensor first-order orthogonal projection against g_spur",
    )
    parser.add_argument("--delta-clamp", type=float, default=8.0)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--adam-eps", type=float, default=1e-8)
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = resolve_base_model(args.model_path)

    student, tokenizer = load_model_and_tokenizer(model_path, args.grad_checkpointing, device)

    need_spur_grad = (args.curv_mode != "none") or args.ortho_proj
    need_bias_model = (
        (args.dist_mode == "adaptive_poe")
        or (args.dist_mode == "conf_reg" and not args.no_bias_gate)
        or (need_spur_grad and args.curv_proxy != "uncond_ce")
    )
    need_base_ref = (
        (args.dist_mode in ("adaptive_poe", "conf_reg"))
        or (need_spur_grad and args.curv_proxy != "uncond_ce")
    )
    if need_bias_model and not args.bias_model_path:
        parser.error("--bias-model-path is required for this dist_mode / curv_proxy combination.")

    base_ref = None
    if need_base_ref:
        print(f"[10_auto_dual_space] Loading frozen base{' & bias' if need_bias_model else ''} model(s) on {device}...", flush=True)
        base_ref = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device)
        base_ref.eval()
        for p in base_ref.parameters():
            p.requires_grad_(False)

    bias_model = None
    if need_bias_model:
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

    params = [p for p in student.parameters() if p.requires_grad]
    exp_avg = [torch.zeros_like(p, dtype=torch.float32) for p in params]
    exp_avg_sq = [torch.zeros_like(p, dtype=torch.float32) for p in params]
    fisher_spur = [torch.zeros_like(p, dtype=torch.float32) for p in params] if need_spur_grad else []
    spur_grads_buf: list[torch.Tensor | None] = [None] * len(params)

    abl_suffix = ""
    if args.no_bias_gate:
        abl_suffix += "_nobias"
    if args.no_u_gate:
        abl_suffix += "_nou"
    proxy_suffix = f"_{args.curv_proxy}" if (need_spur_grad and args.curv_proxy != "uncond_ce") else ""
    tag = f"dual_{args.dist_mode}_{args.curv_mode}{proxy_suffix}{'_proj' if args.ortho_proj else ''}{abl_suffix}"
    print(
        f"[10_auto_dual_space:{tag}] samples={len(ds)}, total_steps={total_steps}, "
        f"lr={args.lr}, dist_mode={args.dist_mode}, curv_mode={args.curv_mode}, curv_proxy={args.curv_proxy}, "
        f"no_bias_gate={args.no_bias_gate}, no_u_gate={args.no_u_gate}, ortho_proj={args.ortho_proj}",
        flush=True,
    )

    student.train()
    global_step = 0
    t0 = time.time()

    for epoch in range(args.epochs):
        macro_batches: list[dict[str, torch.Tensor]] = []
        for batch in loader:
            macro_batches.append(batch)
            if len(macro_batches) < grad_accum:
                continue

            # 1. Optional prompt-blind gradient g_spur -> update diagonal Fisher EMA
            spur_loss_val = 0.0
            if need_spur_grad:
                student.zero_grad(set_to_none=True)
                for mb in macro_batches:
                    u_ids = mb["uncond_input_ids"].to(device, non_blocking=True)
                    u_mask = mb["uncond_attention_mask"].to(device, non_blocking=True)
                    u_lbl = mb["uncond_labels"].to(device, non_blocking=True)
                    if args.curv_proxy == "uncond_ce":
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            loss_u = compute_causal_ce_loss(student(input_ids=u_ids, attention_mask=u_mask).logits, u_lbl) / grad_accum
                        loss_u.backward()
                        spur_loss_val += float(loss_u.item())
                    else:
                        u_starts = mb["uncond_resp_starts"].tolist()
                        r_lens = mb["resp_lens"].tolist()
                        with torch.no_grad():
                            wm_u_logits = bias_model(input_ids=u_ids, attention_mask=u_mask).logits
                            base_u_logits = base_ref(input_ids=u_ids, attention_mask=u_mask).logits
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            stu_u_logits = student(input_ids=u_ids, attention_mask=u_mask).logits
                        if args.curv_proxy == "wm_weighted_ce":
                            tok_losses, tok_weights = [], []
                            for i in range(u_ids.size(0)):
                                us, rl = int(u_starts[i]), int(r_lens[i])
                                if rl <= 0 or us <= 0:
                                    continue
                                s_resp = stu_u_logits[i, us - 1 : us - 1 + rl, :].float()
                                t_resp = u_lbl[i, us : us + rl]
                                valid = t_resp != -100
                                if not torch.any(valid):
                                    continue
                                safe_t = t_resp.clamp(min=0)
                                with torch.no_grad():
                                    wm_lp = F.log_softmax(wm_u_logits[i, us - 1 : us - 1 + rl, :].float(), dim=-1)
                                    base_lp = F.log_softmax(base_u_logits[i, us - 1 : us - 1 + rl, :].float(), dim=-1)
                                    delta_t = (wm_lp - base_lp).clamp(-args.delta_clamp, args.delta_clamp).gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
                                    delta_c = delta_t - delta_t[valid].mean()
                                    w_t = torch.relu(delta_c) * valid.float()
                                if float(w_t.sum().item()) <= 1e-8:
                                    continue
                                nll = -F.log_softmax(s_resp, dim=-1).gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
                                tok_losses.append((nll * w_t).sum())
                                tok_weights.append(w_t.sum())
                            loss_u = (torch.stack(tok_losses).sum() / torch.stack(tok_weights).sum().clamp(min=1e-8)) if tok_losses else None
                        else:
                            # wm_logit_shift: pure excess probability-shift gradient (p_base - p_wm)
                            total_l = None
                            total_toks = 0
                            for i in range(u_ids.size(0)):
                                us, rl = int(u_starts[i]), int(r_lens[i])
                                if rl <= 0 or us <= 0:
                                    continue
                                s_resp = stu_u_logits[i, us - 1 : us - 1 + rl, :].float()
                                t_resp = u_lbl[i, us : us + rl]
                                valid = t_resp != -100
                                n_valid = int(valid.sum().item())
                                if n_valid == 0:
                                    continue
                                with torch.no_grad():
                                    p_wm = F.softmax(wm_u_logits[i, us - 1 : us - 1 + rl, :].float(), dim=-1)
                                    p_base = F.softmax(base_u_logits[i, us - 1 : us - 1 + rl, :].float(), dim=-1)
                                    shift = p_base - p_wm
                                per_tok = (shift * s_resp).sum(dim=-1)[valid].sum()
                                total_l = per_tok if total_l is None else (total_l + per_tok)
                                total_toks += n_valid
                            loss_u = (total_l / float(total_toks)) if (total_l is not None and total_toks > 0) else None
                        if loss_u is not None:
                            (loss_u / grad_accum).backward()
                            spur_loss_val += float((loss_u / grad_accum).item())

                # Align gradient norm scale with g_task so v_hat and fs_hat are directly comparable
                torch.nn.utils.clip_grad_norm_(params, args.grad_clip)

                with torch.no_grad():
                    for idx, (p, fs) in enumerate(zip(params, fisher_spur)):
                        if p.grad is not None:
                            g_s = p.grad.detach().float()
                            fs.mul_(args.beta2).addcmul_(g_s, g_s, value=1.0 - args.beta2)
                            if args.ortho_proj:
                                spur_grads_buf[idx] = g_s.to(dtype=torch.bfloat16)
                        elif args.ortho_proj:
                            spur_grads_buf[idx] = None

            # 2. Upstream Uncertainty-Adaptive Distribution Debiasing Loss
            student.zero_grad(set_to_none=True)
            task_loss_val = 0.0
            u_mean_sum = 0.0
            u_mean_cnt = 0

            # Exact macro-batch global token count (matches EasyGAD token-mean & LLaMA-Factory num_items_in_batch)
            macro_valid_tokens = max(
                1,
                sum(int((mb["cond_labels"][:, 1:] != -100).sum().item()) for mb in macro_batches),
            )

            for mb in macro_batches:
                c_ids = mb["cond_input_ids"].to(device, non_blocking=True)
                c_mask = mb["cond_attention_mask"].to(device, non_blocking=True)
                c_lbl = mb["cond_labels"].to(device, non_blocking=True)

                if args.dist_mode == "vanilla":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        stu_logits = student(input_ids=c_ids, attention_mask=c_mask).logits
                        shift_logits = stu_logits[:, :-1, :].float().contiguous()
                        shift_labels = c_lbl[:, 1:].contiguous()
                        loss_c = (
                            F.cross_entropy(
                                shift_logits.view(-1, shift_logits.size(-1)),
                                shift_labels.view(-1),
                                ignore_index=-100,
                                reduction="sum",
                            )
                            / float(macro_valid_tokens)
                        )
                    loss_c.backward()
                    task_loss_val += float(loss_c.item())
                    continue

                u_ids = mb["uncond_input_ids"].to(device, non_blocking=True)
                u_mask = mb["uncond_attention_mask"].to(device, non_blocking=True)
                c_starts = mb["cond_resp_starts"].tolist()
                u_starts = mb["uncond_resp_starts"].tolist()
                r_lens = mb["resp_lens"].tolist()

                with torch.no_grad():
                    base_c_logits = base_ref(input_ids=c_ids, attention_mask=c_mask).logits
                    if need_bias_model:
                        wm_u_logits = bias_model(input_ids=u_ids, attention_mask=u_mask).logits
                        base_u_logits = base_ref(input_ids=u_ids, attention_mask=u_mask).logits
                    else:
                        wm_u_logits = None
                        base_u_logits = None

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    stu_logits = student(input_ids=c_ids, attention_mask=c_mask).logits

                sample_loss_sums = []
                for i in range(c_ids.size(0)):
                    cs, us, rl = int(c_starts[i]), int(u_starts[i]), int(r_lens[i])
                    if rl <= 0 or cs <= 0 or (need_bias_model and us <= 0):
                        continue
                    s_resp = stu_logits[i, cs - 1 : cs - 1 + rl, :].float()
                    t_resp = c_lbl[i, cs : cs + rl]
                    valid_mask = t_resp != -100
                    if not torch.any(valid_mask):
                        continue

                    with torch.no_grad():
                        if need_bias_model:
                            wm_lp = F.log_softmax(wm_u_logits[i, us - 1 : us - 1 + rl, :].float(), dim=-1)
                            base_u_lp = F.log_softmax(base_u_logits[i, us - 1 : us - 1 + rl, :].float(), dim=-1)
                            delta = (wm_lp - base_u_lp).clamp(-args.delta_clamp, args.delta_clamp)
                        else:
                            delta = None

                        base_c_probs = F.softmax(base_c_logits[i, cs - 1 : cs - 1 + rl, :].float(), dim=-1)
                        safe_t = t_resp.clamp(min=0)
                        p_base_target = base_c_probs.gather(dim=-1, index=safe_t.unsqueeze(-1)).squeeze(-1)
                        # Clean base uncertainty u_t = 1 - p_base(y_t | x, y_<t) in [0, 1]
                        u_t = (1.0 - p_base_target).clamp(0.0, 1.0)
                        u_mean_sum += float(u_t[valid_mask].mean().item())
                        u_mean_cnt += 1

                    if args.dist_mode == "adaptive_poe":
                        # Per-token uncertainty-weighted PoE: deterministic tokens keep u_t ~ 0
                        poe_logits = s_resp + u_t.unsqueeze(-1) * delta
                        sample_loss_sums.append(F.cross_entropy(poe_logits, t_resp, ignore_index=-100, reduction="sum"))
                    else:
                        # Utama-style Confidence Regularization with modular ablation gates
                        with torch.no_grad():
                            if args.no_bias_gate:
                                is_wm_boosted = torch.ones_like(u_t)
                            else:
                                delta_target = delta.gather(dim=-1, index=safe_t.unsqueeze(-1)).squeeze(-1)
                                is_wm_boosted = (delta_target > 0.0).float()
                            if args.no_u_gate:
                                w_soft = is_wm_boosted
                            else:
                                w_soft = u_t * is_wm_boosted  # in [0, 1]
                        stu_log_probs = F.log_softmax(s_resp, dim=-1)
                        nll_hard = -stu_log_probs.gather(dim=-1, index=safe_t.unsqueeze(-1)).squeeze(-1)
                        ce_base = -(base_c_probs * stu_log_probs).sum(dim=-1)
                        tok_loss = (1.0 - w_soft) * nll_hard + w_soft * ce_base
                        sample_loss_sums.append(tok_loss[valid_mask].sum())

                if sample_loss_sums:
                    loss_c = torch.stack(sample_loss_sums).sum() / float(macro_valid_tokens)
                    loss_c.backward()
                    task_loss_val += float(loss_c.item())

            # Optional first-order orthogonal projection
            if args.ortho_proj:
                with torch.no_grad():
                    for idx, p in enumerate(params):
                        g_s_bf16 = spur_grads_buf[idx]
                        if p.grad is None or g_s_bf16 is None:
                            continue
                        g_t = p.grad.detach().float()
                        g_s = g_s_bf16.float()
                        dot = torch.sum(g_t * g_s)
                        if dot > 0.0:
                            denom_s = torch.sum(g_s * g_s) + 1e-12
                            g_t.add_(g_s, alpha=-float((dot / denom_s).item()))
                            p.grad.copy_(g_t.to(dtype=p.grad.dtype))
                        spur_grads_buf[idx] = None

            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)

            global_step += 1
            lr_now = build_cosine_lr(global_step - 1, total_steps, warmup_steps, args.lr, args.lr_schedule)
            bc1 = 1.0 - args.beta1 ** global_step
            bc2 = 1.0 - args.beta2 ** global_step

            # 3. Downstream Optimizer Step (Vanilla AdamW when curv_mode == 'none', else Budget-Preserving Curvature)
            global_mean_w = 1.0
            with torch.no_grad():
                if args.curv_mode == "none":
                    for p, m, v in zip(params, exp_avg, exp_avg_sq):
                        if p.grad is None:
                            continue
                        g = p.grad.detach().float()
                        m.mul_(args.beta1).add_(g, alpha=1.0 - args.beta1)
                        v.mul_(args.beta2).addcmul_(g, g, value=1.0 - args.beta2)
                        m_hat = m / bc1
                        v_hat = v / bc2
                        step_update = m_hat / (v_hat.sqrt() + args.adam_eps)
                        if args.weight_decay > 0:
                            p.mul_(1.0 - lr_now * args.weight_decay)
                        p.add_((-lr_now * step_update).to(dtype=p.dtype))
                else:
                    w_sum = 0.0
                    w_numel = 0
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

            student.zero_grad(set_to_none=True)
            macro_batches.clear()

            if global_step % args.log_every == 0 or global_step == 1:
                avg_u = u_mean_sum / max(1, u_mean_cnt)
                print(
                    f"  [{tag}] step {global_step}/{total_steps} | task_loss={task_loss_val:.4f} | "
                    f"spur_loss={spur_loss_val:.4f} | mean_u={avg_u:.3f} | mean_w={global_mean_w:.3f} | "
                    f"lr={lr_now:.2e} | eta={format_eta(t0, global_step, total_steps)}",
                    flush=True,
                )
            if global_step >= total_steps:
                break
        if global_step >= total_steps:
            break

    save_hf_checkpoint(
        student,
        tokenizer,
        args.output_dir,
        {
            "method": f"10_auto_dual_space:{tag}",
            "model_path": model_path,
            "bias_model_path": args.bias_model_path,
            "dist_mode": args.dist_mode,
            "curv_mode": args.curv_mode,
            "curv_proxy": args.curv_proxy,
            "ortho_proj": args.ortho_proj,
            "train_file": args.train_file,
            "steps": global_step,
            "elapsed_sec": round(time.time() - t0, 2),
            "args": vars(args),
        },
    )


if __name__ == "__main__":
    main()
