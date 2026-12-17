#!/usr/bin/env python3
"""01_vanilla_sft_ctrl: Unified Standard Warmup / SeqKD SFT trainer.

Uses pure-PyTorch fp32 master weights + bf16 autocast, T=1.0 standard causal CE,
batch size 8, lr 1e-6, grad_clip 0.2, 3% linear warmup + constant LR, and 1 epoch.

By default (`--loss-agg global_token_mean`), accumulates exact token-level CE sum
across all micro-batches in each gradient accumulation window and divides by the
total valid response tokens across the global batch (mathematically identical to
single-pass global batch_size=8 token-mean CE, with zero micro-batch length bias).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from warmup_debias.common.data import WarmupSFTDataset, make_collate_fn
from warmup_debias.common.train_utils import (
    add_common_train_args,
    build_cosine_lr,
    compute_causal_ce_loss,
    count_valid_causal_tokens,
    format_eta,
    load_model_and_tokenizer,
    resolve_base_model,
    save_hf_checkpoint,
    set_seed,
)


def _run_self_test() -> None:
    """Verify global_token_mean across micro-batches matches full-batch token-mean CE."""
    torch.manual_seed(0)
    bsz, seq_len, vocab = 8, 17, 31
    # Construct deliberately unequal response lengths across micro-batches (short vs long)
    resp_lens = [3, 4, 14, 15, 2, 16, 5, 13]
    inputs = torch.randint(0, vocab, (bsz, seq_len))
    labels = torch.full((bsz, seq_len), -100, dtype=torch.long)
    for i, rl in enumerate(resp_lens):
        labels[i, seq_len - rl :] = inputs[i, seq_len - rl :]

    emb_full = nn.Embedding(vocab, vocab)
    emb_acc = nn.Embedding(vocab, vocab)
    emb_acc.load_state_dict(emb_full.state_dict())

    # Full-batch reference (single forward of batch_size=8)
    for label_smoothing in (0.0, 0.1):
        emb_full.zero_grad(set_to_none=True)
        emb_acc.zero_grad(set_to_none=True)

        logits_full = emb_full(inputs)
        loss_full = compute_causal_ce_loss(
            logits_full, labels, reduction="mean", label_smoothing=label_smoothing
        )
        loss_full.backward()

        # Chunked micro_batch_size=2 with global_token_mean accumulation
        chunks = [(inputs[i : i + 2], labels[i : i + 2]) for i in range(0, bsz, 2)]
        total_tokens = sum(count_valid_causal_tokens(lbl) for _, lbl in chunks)
        loss_acc = 0.0
        for x_mb, y_mb in chunks:
            logits_mb = emb_acc(x_mb)
            loss_sum = compute_causal_ce_loss(
                logits_mb, y_mb, reduction="sum", label_smoothing=label_smoothing
            )
            contrib = loss_sum / float(total_tokens)
            contrib.backward()
            loss_acc += float(contrib.item())

        loss_diff = abs(float(loss_full.item()) - loss_acc)
        grad_diff = float((emb_full.weight.grad - emb_acc.weight.grad).abs().max().item())
        assert loss_diff < 1e-6, f"loss mismatch (ls={label_smoothing}): {loss_diff}"
        assert grad_diff < 1e-6, f"grad mismatch (ls={label_smoothing}): {grad_diff}"

    print(
        "[01_vanilla_sft_ctrl] self-test PASSED: "
        "global_token_mean (micro_bsz=2 x 4) matches full-batch (bsz=8) CE & gradients (<1e-6).",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run CPU equivalence self-test for global_token_mean and exit.",
    )
    if "--self-test" in sys.argv[1:]:
        _run_self_test()
        return

    add_common_train_args(parser)
    parser.add_argument(
        "--loss-agg",
        choices=["global_token_mean", "micro_mean"],
        default="global_token_mean",
        help="Loss aggregation across gradient accumulation window (default: exact global_token_mean).",
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.0,
        help="Optional label smoothing epsilon in [0, 1) for standard SFT CE.",
    )
    args = parser.parse_args()

    if not (0.0 <= args.label_smoothing < 1.0):
        parser.error("--label-smoothing must be in [0.0, 1.0).")

    set_seed(args.seed)
    dl_gen = torch.Generator()
    dl_gen.manual_seed(int(args.seed))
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
        generator=dl_gen,
    )

    total_steps = (len(loader) // grad_accum) * args.epochs
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = int(total_steps * args.warmup_ratio)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, foreach=False)

    print(
        f"[01_vanilla_sft_ctrl] samples={len(ds)}, batch_size={args.batch_size}, "
        f"micro_bsz={args.micro_batch_size}, grad_accum={grad_accum}, total_steps={total_steps}, "
        f"lr={args.lr}, schedule={args.lr_schedule}, loss_agg={args.loss_agg}, "
        f"label_smoothing={args.label_smoothing}",
        flush=True,
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    total_tokens_seen = 0
    t0 = time.time()

    for epoch in range(args.epochs):
        macro_batches: list[dict[str, torch.Tensor]] = []
        for batch in loader:
            macro_batches.append(batch)
            if len(macro_batches) < grad_accum:
                continue

            accum_loss = 0.0
            if args.loss_agg == "global_token_mean":
                total_valid_tokens = sum(
                    count_valid_causal_tokens(mb["cond_labels"]) for mb in macro_batches
                )
                if total_valid_tokens == 0:
                    macro_batches = []
                    continue
                total_tokens_seen += total_valid_tokens

                for mb in macro_batches:
                    c_ids = mb["cond_input_ids"].to(device, non_blocking=True)
                    c_mask = mb["cond_attention_mask"].to(device, non_blocking=True)
                    c_lbl = mb["cond_labels"].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = model(input_ids=c_ids, attention_mask=c_mask)
                        loss_sum = compute_causal_ce_loss(
                            out.logits,
                            c_lbl,
                            reduction="sum",
                            label_smoothing=args.label_smoothing,
                        )
                        loss = loss_sum / float(total_valid_tokens)
                    loss.backward()
                    accum_loss += float(loss.item())
            else:
                for mb in macro_batches:
                    c_ids = mb["cond_input_ids"].to(device, non_blocking=True)
                    c_mask = mb["cond_attention_mask"].to(device, non_blocking=True)
                    c_lbl = mb["cond_labels"].to(device, non_blocking=True)
                    total_tokens_seen += count_valid_causal_tokens(mb["cond_labels"])
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = model(input_ids=c_ids, attention_mask=c_mask)
                        loss = (
                            compute_causal_ce_loss(
                                out.logits,
                                c_lbl,
                                reduction="mean",
                                label_smoothing=args.label_smoothing,
                            )
                            / grad_accum
                        )
                    loss.backward()
                    accum_loss += float(loss.item())

            macro_batches = []
            lr_now = build_cosine_lr(
                global_step,
                total_steps,
                warmup_steps,
                args.lr,
                schedule=args.lr_schedule,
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
            "method": "01_vanilla_sft_ctrl",
            "model_path": model_path,
            "train_file": args.train_file,
            "steps": global_step,
            "total_valid_tokens": total_tokens_seen,
            "loss_agg": args.loss_agg,
            "label_smoothing": args.label_smoothing,
            "lr_schedule": args.lr_schedule,
            "elapsed_sec": round(elapsed, 2),
            "args": vars(args),
        },
    )


if __name__ == "__main__":
    main()
