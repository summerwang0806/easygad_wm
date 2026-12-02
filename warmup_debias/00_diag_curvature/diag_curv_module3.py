#!/usr/bin/env python3
"""Module 3 (Curvature Damping) Zero-Training Diagnostic.

Directly answers Problem 4 ("Does diagonal curvature damping actually have
coordinate-level selectivity between watermark and task directions, or was
R1/R2 just hidden LR shrinkage and R3 idling at ~1.0?"):

Without training any new model (~2-3 min on 1 GPU, <10GB VRAM):
  1. Builds exact orthonormal white-box axes (u_task, u_wm, u_rand) from:
       - base_model : Qwen2.5-0.5B
       - ctrl_model : clean_gad_control
       - wm_model   : wd_d3f_01_vanilla (fallback: kgw_delta3_warmup)
  2. Over `num_steps` macro-steps (matching training batch_size=8, grad_clip=0.2),
     accumulates task AdamW moments (m_task, v_task) and compares 3 candidate
     diagonal Fisher curvature proxies:
       (a) old_uncond_ce   : grad L_CE(y | empty)              [exact R3 09/10]
       (b) wm_weighted_ce  : bias-weighted grad L_CE(y|empty)  [only Delta > mean]
       (c) wm_logit_shift  : pure excess shift grad <(p_base - p_wm), z_theta>
  3. Reports for each proxy:
       - Raw unclipped norm ||g_proxy|| / ||g_task|| (diagnoses R1/R2 bug!)
       - Gradient cosine alignments with g_task, u_wm, u_task
       - Normalized Wiener gate w_tilde = w / mean(w) distribution (p10/p50/p90/std)
       - White-box directional Rayleigh quotients:
           scale(u_wm)  = sum_i w_tilde_i * u_wm_i^2
           scale(u_task)= sum_i w_tilde_i * u_task_i^2
           Selectivity  = scale(u_task) / scale(u_wm)  (>1 means damps WM harder)
       - Actual AdamW update step projection onto u_wm vs u_task and
         WM/Task leakage ratio change vs Vanilla AdamW.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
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
    compute_causal_ce_loss,
    load_model_and_tokenizer,
    resolve_base_model,
    set_seed,
)


def resolve_first_existing(candidates: list[str]) -> str:
    for c in candidates:
        if c and Path(c).exists():
            return c
    return candidates[0]


def dict_dot(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> float:
    return sum(float((a[k] * b[k]).sum().item()) for k in a if k in b)


def dict_norm(a: dict[str, torch.Tensor]) -> float:
    return math.sqrt(max(dict_dot(a, a), 1e-18))


def compute_wm_weighted_ce_loss(
    stu_u_logits: torch.Tensor,
    wm_u_logits: torch.Tensor,
    base_u_logits: torch.Tensor,
    u_lbl: torch.Tensor,
    u_starts: list[int],
    r_lens: list[int],
    delta_clamp: float = 8.0,
) -> torch.Tensor | None:
    """Prompt-blind CE weighted ONLY by positive centered bias Delta_uncond(y_t)."""
    tok_losses = []
    tok_weights = []
    for i in range(stu_u_logits.size(0)):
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
            delta_t = (wm_lp - base_lp).clamp(-delta_clamp, delta_clamp).gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
            # Center per sequence to strip global 14B-vs-0.5B domain offset
            delta_c = delta_t - delta_t[valid].mean()
            w_t = torch.relu(delta_c) * valid.float()
        if float(w_t.sum().item()) <= 1e-8:
            continue
        nll = -F.log_softmax(s_resp, dim=-1).gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
        tok_losses.append((nll * w_t).sum())
        tok_weights.append(w_t.sum())
    if not tok_losses:
        return None
    return torch.stack(tok_losses).sum() / torch.stack(tok_weights).sum().clamp(min=1e-8)


def compute_wm_logit_shift_loss(
    stu_u_logits: torch.Tensor,
    wm_u_logits: torch.Tensor,
    base_u_logits: torch.Tensor,
    u_lbl: torch.Tensor,
    u_starts: list[int],
    r_lens: list[int],
) -> torch.Tensor | None:
    """Pure excess probability-shift loss whose logit gradient is exactly (p_base - p_wm).

    Unlike L_CE(y | empty), this has ZERO general English prediction-error
    contamination: d/dz_theta <(p_base - p_wm), z_theta> = p_base - p_wm.
    """
    total_loss = None
    total_toks = 0
    for i in range(stu_u_logits.size(0)):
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
            shift = p_base - p_wm  # zero-sum across vocab; points along -Delta_wm
        per_tok = (shift * s_resp).sum(dim=-1)[valid].sum()
        total_loss = per_tok if total_loss is None else (total_loss + per_tok)
        total_toks += n_valid
    if total_loss is None or total_toks == 0:
        return None
    return total_loss / float(total_toks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=str, default=None)
    parser.add_argument("--ctrl-model", type=str, default=None)
    parser.add_argument("--wm-model", type=str, default=None)
    parser.add_argument("--bias-model-path", type=str, default=None)
    parser.add_argument("--train-file", type=str, default=str(DEFAULT_TRAIN_DATA))
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(REPO_ROOT / "warmup_debias/00_diag_curvature/results_module3"),
    )
    parser.add_argument("--num-steps", type=int, default=16, help="Number of macro-steps (x batch_size samples)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--grad-clip", type=float, default=0.2)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--adam-eps", type=float, default=1e-8)
    parser.add_argument("--max-prompt-len", type=int, default=512)
    parser.add_argument("--max-response-len", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_path = resolve_base_model(args.base_model)
    ctrl_path = args.ctrl_model or resolve_first_existing(
        [
            "/app/wwx/EasyGAD/checkpoints/gad_05b_cleanwarmup_cleangad_control/gad/global_step_1813/actor/huggingface",
            "/shared/wwx/EasyGAD/checkpoints/gad_05b_cleanwarmup_cleangad_control/gad/global_step_1813/actor/huggingface",
        ]
    )
    wm_path = args.wm_model or resolve_first_existing(
        [
            str(REPO_ROOT / "checkpoints/warmup_debias_delta3_fp32/01_vanilla_sft_ctrl/hf_model"),
            "/app/wwx/EasyGAD/checkpoints/te_old_st_Qwen2.5-0.5B_gamma0.5_delta3_new/warmup/global_step_1813/actor/huggingface",
            "/shared/wwx/EasyGAD/checkpoints/te_old_st_Qwen2.5-0.5B_gamma0.5_delta3_new/warmup/global_step_1813/actor/huggingface",
        ]
    )
    bias_path = args.bias_model_path or resolve_first_existing(
        [
            str(REPO_ROOT / "checkpoints/warmup_debias_delta3_fp32/02_prompt_blind_poe/step1_uncond_bias/hf_model"),
        ]
    )

    print(f"[DiagM3] base_model : {base_path}", flush=True)
    print(f"[DiagM3] ctrl_model : {ctrl_path}", flush=True)
    print(f"[DiagM3] wm_model   : {wm_path}", flush=True)
    print(f"[DiagM3] bias_model : {bias_path}", flush=True)

    # 1. Build orthonormal white-box axes (u_task, u_wm, u_rand) on CPU
    print("[DiagM3] Building white-box axes (u_task, u_wm, u_rand) on CPU...", flush=True)
    base_sd = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=torch.float32, trust_remote_code=True).state_dict()
    ctrl_sd = AutoModelForCausalLM.from_pretrained(ctrl_path, torch_dtype=torch.float32, trust_remote_code=True).state_dict()
    wm_sd = AutoModelForCausalLM.from_pretrained(wm_path, torch_dtype=torch.float32, trust_remote_code=True).state_dict()

    delta_task: dict[str, torch.Tensor] = {}
    delta_total: dict[str, torch.Tensor] = {}
    for k in base_sd:
        if k in ctrl_sd and k in wm_sd and base_sd[k].is_floating_point():
            delta_task[k] = ctrl_sd[k] - base_sd[k]
            delta_total[k] = wm_sd[k] - base_sd[k]
    del base_sd, ctrl_sd, wm_sd

    proj = dict_dot(delta_total, delta_task) / max(dict_dot(delta_task, delta_task), 1e-18)
    delta_wm = {k: delta_total[k] - proj * delta_task[k] for k in delta_total}
    norm_task = dict_norm(delta_task)
    norm_wm = dict_norm(delta_wm)
    u_task = {k: v / norm_task for k, v in delta_task.items()}
    u_wm = {k: v / norm_wm for k, v in delta_wm.items()}
    del delta_task, delta_total, delta_wm

    rng_dir = {k: torch.randn_like(v) for k, v in u_task.items()}
    p1 = dict_dot(rng_dir, u_task)
    p2 = dict_dot(rng_dir, u_wm)
    rng_dir = {k: rng_dir[k] - p1 * u_task[k] - p2 * u_wm[k] for k in rng_dir}
    norm_rng = dict_norm(rng_dir)
    u_rand = {k: v / norm_rng for k, v in rng_dir.items()}
    del rng_dir
    print(f"[DiagM3] Axes ready: ||Delta_task||={norm_task:.4f}, ||Delta_wm||={norm_wm:.4f}", flush=True)

    # 2. Load student (fp32), frozen base_ref (bf16), frozen bias_model (bf16)
    student, tokenizer = load_model_and_tokenizer(base_path, grad_checkpointing=True, device=device)
    student.train()

    base_ref = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device)
    base_ref.eval()
    for p in base_ref.parameters():
        p.requires_grad_(False)

    bias_model = AutoModelForCausalLM.from_pretrained(bias_path, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device)
    bias_model.eval()
    for p in bias_model.parameters():
        p.requires_grad_(False)

    num_samples = args.num_steps * args.batch_size
    ds = WarmupSFTDataset(
        args.train_file,
        tokenizer,
        max_prompt_len=args.max_prompt_len,
        max_response_len=args.max_response_len,
        max_samples=num_samples,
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

    named_params = [(n, p) for n, p in student.named_parameters() if p.requires_grad]
    params = [p for _, p in named_params]
    param_names = [n for n, _ in named_params]

    # Keep EMA buffers on CPU so VRAM stays <10 GB even on busy 40GB GPUs
    proxy_names = ["old_uncond_ce", "wm_weighted_ce", "wm_logit_shift"]
    m_task_cpu = {n: torch.zeros_like(p, dtype=torch.float32, device="cpu") for n, p in named_params}
    v_task_cpu = {n: torch.zeros_like(p, dtype=torch.float32, device="cpu") for n, p in named_params}
    f_proxy_cpu = {
        pn: {n: torch.zeros_like(p, dtype=torch.float32, device="cpu") for n, p in named_params}
        for pn in proxy_names
    }
    g_mean_task = {n: torch.zeros_like(p, dtype=torch.float32, device="cpu") for n, p in named_params}
    g_mean_proxy = {
        pn: {n: torch.zeros_like(p, dtype=torch.float32, device="cpu") for n, p in named_params}
        for pn in proxy_names
    }

    raw_norms: dict[str, list[float]] = {"task": [], **{pn: [] for pn in proxy_names}}

    macro_batches: list[dict[str, torch.Tensor]] = []
    step = 0
    print(f"[DiagM3] Running {args.num_steps} macro-steps (batch_size={args.batch_size})...", flush=True)

    for batch in loader:
        macro_batches.append(batch)
        if len(macro_batches) < grad_accum:
            continue
        step += 1

        def collect_grad(tag: str) -> tuple[float, dict[str, torch.Tensor]]:
            raw_norm = float(torch.nn.utils.clip_grad_norm_(params, args.grad_clip).item())
            raw_norms[tag].append(raw_norm)
            g_dict = {}
            for n, p in named_params:
                if p.grad is not None:
                    g_dict[n] = p.grad.detach().float().cpu()
                else:
                    g_dict[n] = torch.zeros_like(p, dtype=torch.float32, device="cpu")
            student.zero_grad(set_to_none=True)
            return raw_norm, g_dict

        # (0) Conditional task gradient g_task
        student.zero_grad(set_to_none=True)
        for mb in macro_batches:
            c_ids = mb["cond_input_ids"].to(device, non_blocking=True)
            c_mask = mb["cond_attention_mask"].to(device, non_blocking=True)
            c_lbl = mb["cond_labels"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = compute_causal_ce_loss(student(input_ids=c_ids, attention_mask=c_mask).logits, c_lbl) / grad_accum
            loss.backward()
        _, g_task = collect_grad("task")
        for n in param_names:
            g = g_task[n]
            m_task_cpu[n].mul_(args.beta1).add_(g, alpha=1.0 - args.beta1)
            v_task_cpu[n].mul_(args.beta2).addcmul_(g, g, value=1.0 - args.beta2)
            g_mean_task[n].add_(g)

        # (1) old_uncond_ce: grad L_CE(y | empty)
        student.zero_grad(set_to_none=True)
        for mb in macro_batches:
            u_ids = mb["uncond_input_ids"].to(device, non_blocking=True)
            u_mask = mb["uncond_attention_mask"].to(device, non_blocking=True)
            u_lbl = mb["uncond_labels"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = compute_causal_ce_loss(student(input_ids=u_ids, attention_mask=u_mask).logits, u_lbl) / grad_accum
            loss.backward()
        _, g_old = collect_grad("old_uncond_ce")
        for n in param_names:
            g = g_old[n]
            f_proxy_cpu["old_uncond_ce"][n].mul_(args.beta2).addcmul_(g, g, value=1.0 - args.beta2)
            g_mean_proxy["old_uncond_ce"][n].add_(g)

        # Precompute frozen bias_model and base_ref uncond logits once per micro-batch for proxies (2) and (3)
        cached_ref = []
        with torch.no_grad():
            for mb in macro_batches:
                u_ids = mb["uncond_input_ids"].to(device, non_blocking=True)
                u_mask = mb["uncond_attention_mask"].to(device, non_blocking=True)
                wm_u = bias_model(input_ids=u_ids, attention_mask=u_mask).logits
                base_u = base_ref(input_ids=u_ids, attention_mask=u_mask).logits
                cached_ref.append((wm_u, base_u))

        # (2) wm_weighted_ce: bias-weighted prompt-blind CE
        student.zero_grad(set_to_none=True)
        for mb, (wm_u, base_u) in zip(macro_batches, cached_ref):
            u_ids = mb["uncond_input_ids"].to(device, non_blocking=True)
            u_mask = mb["uncond_attention_mask"].to(device, non_blocking=True)
            u_lbl = mb["uncond_labels"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                stu_u = student(input_ids=u_ids, attention_mask=u_mask).logits
            loss = compute_wm_weighted_ce_loss(
                stu_u, wm_u, base_u, u_lbl, mb["uncond_resp_starts"].tolist(), mb["resp_lens"].tolist()
            )
            if loss is not None:
                (loss / grad_accum).backward()
        _, g_wce = collect_grad("wm_weighted_ce")
        for n in param_names:
            g = g_wce[n]
            f_proxy_cpu["wm_weighted_ce"][n].mul_(args.beta2).addcmul_(g, g, value=1.0 - args.beta2)
            g_mean_proxy["wm_weighted_ce"][n].add_(g)

        # (3) wm_logit_shift: pure excess probability-shift gradient (p_base - p_wm)
        student.zero_grad(set_to_none=True)
        for mb, (wm_u, base_u) in zip(macro_batches, cached_ref):
            u_ids = mb["uncond_input_ids"].to(device, non_blocking=True)
            u_mask = mb["uncond_attention_mask"].to(device, non_blocking=True)
            u_lbl = mb["uncond_labels"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                stu_u = student(input_ids=u_ids, attention_mask=u_mask).logits
            loss = compute_wm_logit_shift_loss(
                stu_u, wm_u, base_u, u_lbl, mb["uncond_resp_starts"].tolist(), mb["resp_lens"].tolist()
            )
            if loss is not None:
                (loss / grad_accum).backward()
        _, g_shift = collect_grad("wm_logit_shift")
        for n in param_names:
            g = g_shift[n]
            f_proxy_cpu["wm_logit_shift"][n].mul_(args.beta2).addcmul_(g, g, value=1.0 - args.beta2)
            g_mean_proxy["wm_logit_shift"][n].add_(g)

        del cached_ref
        macro_batches.clear()

        if step % 4 == 0 or step == 1 or step == args.num_steps:
            print(
                f"  step {step}/{args.num_steps} | raw_norm: task={raw_norms['task'][-1]:.3f}, "
                f"old_ce={raw_norms['old_uncond_ce'][-1]:.3f}, "
                f"wm_wce={raw_norms['wm_weighted_ce'][-1]:.3f}, "
                f"wm_shift={raw_norms['wm_logit_shift'][-1]:.3f}",
                flush=True,
            )
        if step >= args.num_steps:
            break

    # 3. Analyze all 3 curvature proxies against Vanilla AdamW on CPU
    bc1 = 1.0 - args.beta1 ** step
    bc2 = 1.0 - args.beta2 ** step

    adam_step = {}
    v_hat_map = {}
    for n in param_names:
        m_hat = m_task_cpu[n] / bc1
        v_hat = v_task_cpu[n] / bc2
        v_hat_map[n] = v_hat
        adam_step[n] = -m_hat / (v_hat.sqrt() + args.adam_eps)

    adam_proj_wm = dict_dot(adam_step, u_wm)
    adam_proj_task = dict_dot(adam_step, u_task)
    adam_leakage = abs(adam_proj_wm) / max(abs(adam_proj_task), 1e-12)

    avg_task_norm = float(np.mean(raw_norms["task"]))
    g_task_norm = dict_norm(g_mean_task)

    results = {
        "steps": step,
        "batch_size": args.batch_size,
        "grad_clip": args.grad_clip,
        "avg_raw_task_grad_norm": round(avg_task_norm, 4),
        "task_cos_u_wm": round(-dict_dot(g_mean_task, u_wm) / max(g_task_norm, 1e-18), 5),
        "task_cos_u_task": round(-dict_dot(g_mean_task, u_task) / max(g_task_norm, 1e-18), 5),
        "vanilla_adam_step": {
            "proj_u_wm": round(adam_proj_wm, 5),
            "proj_u_task": round(adam_proj_task, 5),
            "wm_to_task_leakage": round(adam_leakage, 5),
        },
        "proxies": {},
    }

    for pn in proxy_names:
        g_p = g_mean_proxy[pn]
        g_p_norm = dict_norm(g_p)
        cos_g_task = dict_dot(g_p, g_mean_task) / max(g_p_norm * g_task_norm, 1e-18)
        cos_u_wm = -dict_dot(g_p, u_wm) / max(g_p_norm, 1e-18)
        cos_u_task = -dict_dot(g_p, u_task) / max(g_p_norm, 1e-18)

        # Compute Wiener weights w_i = v_hat / (v_hat + fs_hat + 1e-12)
        w_sum = 0.0
        w_numel = 0
        w_map = {}
        for n in param_names:
            v_hat = v_hat_map[n]
            fs_hat = f_proxy_cpu[pn][n] / bc2
            w = v_hat / (v_hat + fs_hat + 1e-12)
            w_map[n] = w
            w_sum += float(w.sum().item())
            w_numel += w.numel()
        global_mean_w = (w_sum / max(1, w_numel)) + 1e-12

        # Compute Rayleigh quotients, quantiles (subsampled for speed), and damped AdamW step
        scale_wm = 0.0
        scale_task = 0.0
        scale_rand = 0.0
        curv_proj_wm = 0.0
        curv_proj_task = 0.0
        samples_for_q = []

        for n in param_names:
            w_norm = w_map[n] / global_mean_w
            if n in u_wm:
                scale_wm += float((w_norm * (u_wm[n] ** 2)).sum().item())
                scale_task += float((w_norm * (u_task[n] ** 2)).sum().item())
                scale_rand += float((w_norm * (u_rand[n] ** 2)).sum().item())
                d_step = w_norm * adam_step[n]
                curv_proj_wm += float((d_step * u_wm[n]).sum().item())
                curv_proj_task += float((d_step * u_task[n]).sum().item())
            flat = w_norm.view(-1)
            stride = max(1, flat.numel() // 4096)
            samples_for_q.append(flat[::stride].numpy())

        q_arr = np.concatenate(samples_for_q)
        p10, p50, p90 = np.percentile(q_arr, [10, 50, 90])
        w_std = float(np.std(q_arr))
        selectivity = scale_task / max(scale_wm, 1e-12)
        curv_leakage = abs(curv_proj_wm) / max(abs(curv_proj_task), 1e-12)
        leakage_change_pct = (curv_leakage - adam_leakage) / max(adam_leakage, 1e-12) * 100.0
        avg_proxy_norm = float(np.mean(raw_norms[pn]))

        results["proxies"][pn] = {
            "avg_raw_grad_norm": round(avg_proxy_norm, 4),
            "raw_norm_ratio_vs_task": round(avg_proxy_norm / max(avg_task_norm, 1e-12), 3),
            "cos_with_g_task": round(cos_g_task, 5),
            "cos_neg_with_u_wm": round(cos_u_wm, 5),
            "cos_neg_with_u_task": round(cos_u_task, 5),
            "global_mean_w": round(global_mean_w, 4),
            "w_tilde_std": round(w_std, 4),
            "w_tilde_p10": round(float(p10), 4),
            "w_tilde_p50": round(float(p50), 4),
            "w_tilde_p90": round(float(p90), 4),
            "rayleigh_scale_u_wm": round(scale_wm, 4),
            "rayleigh_scale_u_task": round(scale_task, 4),
            "rayleigh_scale_u_rand": round(scale_rand, 4),
            "coord_selectivity_task_over_wm": round(selectivity, 4),
            "step_proj_u_wm": round(curv_proj_wm, 5),
            "step_proj_u_task": round(curv_proj_task, 5),
            "wm_to_task_leakage": round(curv_leakage, 5),
            "leakage_change_vs_vanilla_pct": round(leakage_change_pct, 2),
        }

    # Save JSON + clean Markdown report
    json_path = out_dir / "diag_module3_report.json"
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        "# Module 3 (Diagonal Curvature Damping) Zero-Training Diagnostic",
        "",
        f"- **Steps**: `{step}` macro-steps (`batch_size={args.batch_size}`, `grad_clip={args.grad_clip}`)",
        f"- **Avg raw unclipped `||g_task||`**: `{results['avg_raw_task_grad_norm']}` "
        f"(vs `grad_clip={args.grad_clip}` -> ratio `{results['avg_raw_task_grad_norm']/args.grad_clip:.1f}x`)",
        f"- **Vanilla AdamW step**: `proj(u_wm)={adam_proj_wm:+.4f}`, `proj(u_task)={adam_proj_task:+.4f}`, "
        f"**WM/Task leakage = `{adam_leakage:.4f}`**",
        "",
        "## 1. Curvature Proxy Coordinate Selectivity & Update Leakage",
        "",
        "| Curvature Proxy | Raw `||g||` | `cos(g, g_task)` | `mean(w)` | `w_tilde` p10 / p50 / p90 (`std`) | `scale(u_wm)` ↓ | `scale(u_task)` ↑ | **Selectivity (`task/wm`)** ↑ | Step WM/Task Leakage ↓ | vs Vanilla |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for pn in proxy_names:
        r = results["proxies"][pn]
        md_lines.append(
            f"| `{pn}` | {r['avg_raw_grad_norm']:.3f} ({r['raw_norm_ratio_vs_task']:.2f}x) | "
            f"{r['cos_with_g_task']:+.4f} | {r['global_mean_w']:.3f} | "
            f"{r['w_tilde_p10']:.2f} / {r['w_tilde_p50']:.2f} / {r['w_tilde_p90']:.2f} ({r['w_tilde_std']:.2f}) | "
            f"{r['rayleigh_scale_u_wm']:.4f} | {r['rayleigh_scale_u_task']:.4f} | "
            f"**{r['coord_selectivity_task_over_wm']:.4f}** | "
            f"{r['wm_to_task_leakage']:.4f} | `{r['leakage_change_vs_vanilla_pct']:+.2f}%` |"
        )

    best_pn = max(proxy_names, key=lambda k: results["proxies"][k]["coord_selectivity_task_over_wm"])
    best_sel = results["proxies"][best_pn]["coord_selectivity_task_over_wm"]
    best_leak_chg = results["proxies"][best_pn]["leakage_change_vs_vanilla_pct"]
    md_lines += [
        "",
        "## 2. Automatic Decision Guide",
        "",
        f"- Best proxy by coordinate selectivity: **`{best_pn}`** (`Selectivity = {best_sel:.4f}`, `Leakage change = {best_leak_chg:+.2f}%`).",
        "- **Rule of thumb**:",
        "  - If `Selectivity` is near `1.00` (e.g. `< 1.15`) AND `Leakage change` is near `0%` (not `< -15%`): diagonal Fisher coordinates are entangled across watermark & task -> **CUT Module 3**.",
        "  - If a purified proxy (`wm_weighted_ce` or `wm_logit_shift`) achieves `Selectivity >= 1.25` OR reduces WM/Task leakage by `>= 20%`: **TEST Exp 4** with that proxy.",
        "",
        f"Elapsed: {time.time() - t0:.1f}s",
    ]
    md_text = "\n".join(md_lines)
    md_path = out_dir / "diag_module3_report.md"
    md_path.write_text(md_text, encoding="utf-8")
    print("\n" + md_text + "\n", flush=True)
    print(f"[DiagM3] Saved report -> {md_path}", flush=True)


if __name__ == "__main__":
    main()
