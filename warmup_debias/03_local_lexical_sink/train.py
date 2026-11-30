#!/usr/bin/env python3
"""03_local_lexical_sink: MemSinks-inspired Temporary Local-Token Watermark Sink.

Adapts MemSinks' "train-time sink isolation -> post-warmup discard" paradigm to
watermarks by changing the routing key from Sequence-ID to local preceding token
context (y_{t-1}, y_{t-2}) — completely blind to the prompt x:
  - A lightweight bottleneck residual sink MLP maps the frozen input embeddings
    of (y_{t-1}, y_{t-2}) to vocab logits with a higher learning rate (lr_sink).
  - Watermark local transition bias is consistent across all prompts and gets
    absorbed quickly by the low-resistance sink; prompt-dependent task semantics
    interfere inside the prompt-blind sink and stay in the main student backbone.
  - After Warmup, the sink module is completely discarded and only the clean
    student HF model is saved.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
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


class LocalLexicalSink(nn.Module):
    """Prompt-blind local 2-token (y_{t-1}, y_{t-2}) residual logit sink."""

    def __init__(self, hidden_size: int, vocab_size: int, bottleneck_dim: int = 128) -> None:
        super().__init__()
        self.proj_in = nn.Linear(hidden_size * 2, bottleneck_dim)
        self.act = nn.SiLU()
        self.proj_out = nn.Linear(bottleneck_dim, vocab_size, bias=True)
        # Zero-init output so at step 0 the sink adds zero distortion
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(self, emb_seq: torch.Tensor) -> torch.Tensor:
        # emb_seq: [B, T, H], aligned with input_ids[:, t] predicting input_ids[:, t+1]
        prev1 = emb_seq
        prev2 = torch.zeros_like(emb_seq)
        prev2[:, 1:, :] = emb_seq[:, :-1, :]
        feat = torch.cat([prev1, prev2], dim=-1)
        return self.proj_out(self.act(self.proj_in(feat)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_train_args(parser)
    parser.add_argument("--sink-dim", type=int, default=128, help="Bottleneck dim of temporary lexical sink")
    parser.add_argument("--sink-lr-mult", type=float, default=50.0, help="Higher LR multiplier for sink absorption")
    parser.add_argument("--sink-l2", type=float, default=1e-4, help="Mild L2 reg on sink logits to avoid stealing fluency")
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = resolve_base_model(args.model_path)

    model, tokenizer = load_model_and_tokenizer(model_path, args.grad_checkpointing, device)
    hidden_size = int(model.config.hidden_size)
    vocab_size = int(model.config.vocab_size)
    sink = LocalLexicalSink(hidden_size, vocab_size, bottleneck_dim=args.sink_dim).to(device=device, dtype=torch.float32)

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

    optimizer = torch.optim.AdamW(
        [
            {"params": list(model.parameters()), "lr": args.lr, "weight_decay": args.weight_decay, "lr_mult": 1.0},
            {"params": list(sink.parameters()), "lr": args.lr * args.sink_lr_mult, "weight_decay": 0.01, "lr_mult": args.sink_lr_mult},
        ]
    )

    print(
        f"[03_local_lexical_sink] samples={len(ds)}, total_steps={total_steps}, "
        f"lr={args.lr}, sink_lr={args.lr * args.sink_lr_mult:.2e}, sink_dim={args.sink_dim}",
        flush=True,
    )

    model.train()
    sink.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    accum_loss = 0.0
    t0 = time.time()

    embed_layer = model.get_input_embeddings()

    for epoch in range(args.epochs):
        for micro_idx, batch in enumerate(loader):
            c_ids = batch["cond_input_ids"].to(device, non_blocking=True)
            c_mask = batch["cond_attention_mask"].to(device, non_blocking=True)
            c_lbl = batch["cond_labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=c_ids, attention_mask=c_mask)
                with torch.no_grad():
                    tok_emb = embed_layer(c_ids).detach()
                sink_logits = sink(tok_emb)

                combined_logits = out.logits + sink_logits
                ce_loss = compute_causal_ce_loss(combined_logits, c_lbl)
                reg_loss = args.sink_l2 * (sink_logits.float().pow(2).mean())
                loss = (ce_loss + reg_loss) / grad_accum
            loss.backward()
            accum_loss += float(ce_loss.item()) / grad_accum

            if (micro_idx + 1) % grad_accum == 0:
                base_lr_now = build_cosine_lr(global_step, total_steps, warmup_steps, args.lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = base_lr_now * pg["lr_mult"]
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                torch.nn.utils.clip_grad_norm_(sink.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % args.log_every == 0 or global_step == 1:
                    sink_std = float(sink_logits.detach().float().std().item())
                    print(
                        f"  [sink] step {global_step}/{total_steps} | ce={accum_loss:.4f} | "
                        f"sink_std={sink_std:.4f} | lr={base_lr_now:.2e} | eta={format_eta(t0, global_step, total_steps)}",
                        flush=True,
                    )
                accum_loss = 0.0
                if global_step >= total_steps:
                    break
        if global_step >= total_steps:
            break

    # Discard sink completely — save only the clean student model
    save_hf_checkpoint(
        model,
        tokenizer,
        args.output_dir,
        {
            "method": "03_local_lexical_sink",
            "model_path": model_path,
            "sink_dim": args.sink_dim,
            "sink_lr_mult": args.sink_lr_mult,
            "sink_l2": args.sink_l2,
            "train_file": args.train_file,
            "steps": global_step,
            "elapsed_sec": round(time.time() - t0, 2),
            "args": vars(args),
        },
    )


if __name__ == "__main__":
    main()
