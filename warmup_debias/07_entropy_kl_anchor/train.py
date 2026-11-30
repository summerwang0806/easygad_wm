#!/usr/bin/env python3
"""07_entropy_kl_anchor (C1): Clean-Base Entropy-Adaptive KL-Anchored Warmup SFT.

Lightweight watermark-agnostic baseline exploiting the universal entropy budget:
  - Uses the frozen clean base model theta_0 to measure conditional entropy H_t
    at each response token position.
  - Low-entropy tokens (facts, syntax, reasoning pivots): standard CE weight ~ 1.
  - High-entropy tokens (lexical synonyms where watermarks hide): down-weight
    one-hot CE and anchor student distribution back to clean base p_{theta_0}
    via forward KL divergence.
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
    parser.add_argument("--entropy-tau", type=float, default=2.0, help="Entropy threshold scale (nats)")
    parser.add_argument("--kl-max-weight", type=float, default=0.5, help="Max KL anchor weight on high-entropy tokens")
    parser.add_argument("--min-ce-weight", type=float, default=0.1, help="Min CE weight on very high-entropy tokens")
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = resolve_base_model(args.model_path)

    student, tokenizer = load_model_and_tokenizer(model_path, args.grad_checkpointing, device)
    base_ref = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device)
    base_ref.eval()
    for p in base_ref.parameters():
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
        f"[07_entropy_kl_anchor] samples={len(ds)}, total_steps={total_steps}, lr={args.lr}, "
        f"tau={args.entropy_tau}, kl_max={args.kl_max_weight}",
        flush=True,
    )

    student.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    accum_ce = 0.0
    accum_kl = 0.0
    t0 = time.time()

    for epoch in range(args.epochs):
        for micro_idx, batch in enumerate(loader):
            c_ids = batch["cond_input_ids"].to(device, non_blocking=True)
            c_mask = batch["cond_attention_mask"].to(device, non_blocking=True)
            c_lbl = batch["cond_labels"].to(device, non_blocking=True)

            with torch.no_grad():
                ref_logits = base_ref(input_ids=c_ids, attention_mask=c_mask).logits[:, :-1, :].float()
                ref_log_probs = F.log_softmax(ref_logits, dim=-1)
                ref_probs = ref_log_probs.exp()
                entropy = -(ref_probs * ref_log_probs).sum(dim=-1)  # [B, T-1]

                # Smooth gating: high entropy -> gate -> 1.0
                gate = (1.0 - torch.exp(-entropy / max(args.entropy_tau, 1e-4))).clamp(0.0, 1.0)
                ce_w = (1.0 - gate).clamp(min=args.min_ce_weight)
                kl_w = args.kl_max_weight * gate

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                stu_logits = student(input_ids=c_ids, attention_mask=c_mask).logits[:, :-1, :].float()
            shift_labels = c_lbl[:, 1:]
            valid_mask = (shift_labels != -100)
            denom = valid_mask.sum().clamp(min=1).float()

            stu_log_probs = F.log_softmax(stu_logits, dim=-1)
            safe_labels = shift_labels.clamp(min=0)
            tok_nll = -stu_log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)

            # Forward KL: KL(p_ref || p_stu) = sum p_ref * (log p_ref - log p_stu)
            tok_kl = (ref_probs * (ref_log_probs - stu_log_probs)).sum(dim=-1)

            ce_loss = (tok_nll * ce_w * valid_mask).sum() / denom
            kl_loss = (tok_kl * kl_w * valid_mask).sum() / denom
            loss = (ce_loss + kl_loss) / grad_accum
            loss.backward()

            accum_ce += float(ce_loss.item()) / grad_accum
            accum_kl += float(kl_loss.item()) / grad_accum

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
                        f"  [ent-kl] step {global_step}/{total_steps} | ce={accum_ce:.4f} | "
                        f"kl={accum_kl:.4f} | lr={lr_now:.2e} | eta={format_eta(t0, global_step, total_steps)}",
                        flush=True,
                    )
                accum_ce = 0.0
                accum_kl = 0.0
                if global_step >= total_steps:
                    break
        if global_step >= total_steps:
            break

    save_hf_checkpoint(
        student,
        tokenizer,
        args.output_dir,
        {
            "method": "07_entropy_kl_anchor",
            "model_path": model_path,
            "entropy_tau": args.entropy_tau,
            "kl_max_weight": args.kl_max_weight,
            "min_ce_weight": args.min_ce_weight,
            "train_file": args.train_file,
            "steps": global_step,
            "elapsed_sec": round(time.time() - t0, 2),
            "args": vars(args),
        },
    )


if __name__ == "__main__":
    main()
