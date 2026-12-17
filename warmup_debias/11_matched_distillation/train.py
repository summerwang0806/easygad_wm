#!/usr/bin/env python3
"""11_matched_distillation: Direction-Free Prefix-Matched Pairwise Warmup SFT.

Replaces token-wise cross-entropy on content tokens with cross-response prefix-matched
pairwise ranking (`matched_loss`) plus chain-rule binary stopping calibration (`stop_loss`),
using the exact same fp32 master-weight SFT stack as `01_vanilla_sft_ctrl` and
`10_auto_dual_space` (`lr=1e-6`, `batch_size=8`, `micro_batch_size=2`, `1 epoch`,
`grad_clip=0.2`, constant LR after 3% warmup, zero auxiliary models).
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import importlib.util
from pathlib import Path
import random
import sys
import time
from typing import Any

import torch
from torch.utils.data import DataLoader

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


def _load_loss_module() -> Any:
    loss_path = Path(__file__).resolve().parent / "loss.py"
    spec = importlib.util.spec_from_file_location("matched_distill_loss", loss_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    loss_mod = _load_loss_module()

    parser = argparse.ArgumentParser(description=__doc__)
    add_common_train_args(parser)
    parser.add_argument(
        "--stop-weight",
        type=float,
        default=1.0,
        help="Weight on binary EOS stopping hazard loss (1.0 = exact probability chain-rule factorization)",
    )
    parser.add_argument(
        "--num-partners",
        type=int,
        default=1,
        help="Number of random cross-response partners drawn per eligible position (>=1)",
    )
    parser.add_argument(
        "--match-pool-size",
        type=int,
        default=0,
        help="Regroup this many shuffled examples by shared predecessor n-grams (0 keeps random batches)",
    )
    parser.add_argument(
        "--prefix-len",
        type=int,
        default=1,
        help="Predecessor n-gram length for Matched Distillation pairing (default 1; set 2 or 3 for n>1 KGW)",
    )
    parser.add_argument(
        "--exclude-first-token",
        action="store_true",
        help="Exclude the first response token instead of matching on the final prompt token",
    )
    parser.add_argument(
        "--random-control",
        action="store_true",
        help="Control ablation: permute partner endpoints within response pairs to break prefix matching",
    )
    parser.add_argument(
        "--content-loss-mode",
        choices=["matched", "pair_weighted_ce"],
        default="matched",
        help="Content loss on informative pairs: 'matched' (M1 pairwise) or 'pair_weighted_ce' (Pair-Weighted Masked SFT)",
    )
    parser.add_argument(
        "--unmatched-ce-weight",
        type=float,
        default=0.0,
        help="Weight on (1/N)*sum_{t in U} CE_non_eos(t) over uncovered content positions U (default 0.0)",
    )
    parser.add_argument(
        "--prompt-swap-weight",
        type=float,
        default=0.0,
        help="Weight lambda on length-normalized Prompt-Swap contrastive loss (default 0.0 = disabled)",
    )
    parser.add_argument(
        "--prompt-swap-max-len",
        type=int,
        default=0,
        help="Max response tokens L used in Prompt-Swap (0 = full response incl. EOS; e.g. 32 for prefix)",
    )
    parser.add_argument(
        "--prompt-swap-beta",
        type=float,
        default=1.0,
        help="Scale factor beta inside softplus(-beta * D_ij) for Prompt-Swap (default 1.0)",
    )
    parser.add_argument(
        "--only-prompt-swap",
        action="store_true",
        help="Train with standalone Prompt-Swap only (disables Matched Loss and Stop Loss)",
    )
    parser.add_argument(
        "--no-prompt-swap-boundary-match",
        action="store_true",
        help="Disable final-prompt-token boundary matching when pairing examples for Prompt-Swap",
    )
    args = parser.parse_args()

    if args.batch_size < 2:
        parser.error("--batch-size must be >= 2 for cross-response prefix matching.")
    if args.micro_batch_size < 1:
        parser.error("--micro-batch-size must be >= 1.")
    if args.match_pool_size < 0 or args.match_pool_size % args.batch_size:
        parser.error("--match-pool-size must be zero or a positive multiple of --batch-size.")
    if args.prefix_len < 1:
        parser.error("--prefix-len must be >= 1.")
    if args.unmatched_ce_weight < 0.0:
        parser.error("--unmatched-ce-weight must be >= 0.0.")
    if args.content_loss_mode == "pair_weighted_ce" and args.unmatched_ce_weight != 0.0:
        parser.error("--unmatched-ce-weight cannot be nonzero when --content-loss-mode=pair_weighted_ce.")
    if args.prompt_swap_weight < 0.0:
        parser.error("--prompt-swap-weight must be >= 0.0.")
    if args.prompt_swap_max_len < 0:
        parser.error("--prompt-swap-max-len must be >= 0.")
    if args.prompt_swap_beta <= 0.0:
        parser.error("--prompt-swap-beta must be > 0.0.")
    if args.only_prompt_swap and args.prompt_swap_weight <= 0.0:
        parser.error("--only-prompt-swap requires --prompt-swap-weight > 0.0.")

    set_seed(args.seed)
    pair_rng = random.Random(int(args.seed) + 10_007)
    swap_rng = random.Random(int(args.seed) + 20_011)
    dl_gen = torch.Generator()
    dl_gen.manual_seed(int(args.seed))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = resolve_base_model(args.model_path)

    model, tokenizer = load_model_and_tokenizer(model_path, args.grad_checkpointing, device)
    if tokenizer.eos_token_id is None:
        raise ValueError(f"Tokenizer from {model_path} has no eos_token_id")
    eos_id = int(tokenizer.eos_token_id)
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else eos_id

    ds = WarmupSFTDataset(
        args.train_file,
        tokenizer,
        max_prompt_len=args.max_prompt_len,
        max_response_len=args.max_response_len,
        max_samples=args.max_samples,
    )
    if len(ds) < args.batch_size:
        raise ValueError(f"Dataset size ({len(ds)}) is smaller than --batch-size ({args.batch_size})")

    include_first = not args.exclude_first_token
    if args.match_pool_size:
        batch_sampler = loss_mod.PrefixBatchSampler(
            ds, args.batch_size, args.match_pool_size, dl_gen, eos_id, include_first, prefix_len=args.prefix_len
        )
    else:
        sampler = torch.utils.data.RandomSampler(ds, generator=dl_gen)
        batch_sampler = torch.utils.data.BatchSampler(sampler, args.batch_size, drop_last=True)
    loader = DataLoader(
        ds,
        batch_sampler=batch_sampler,
        collate_fn=make_collate_fn(int(tokenizer.pad_token_id)),
        num_workers=2 if device == "cuda" else 0,
        pin_memory=(device == "cuda"),
        generator=dl_gen,
    )

    total_steps = len(loader) * args.epochs
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = int(total_steps * args.warmup_ratio)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, foreach=False)

    ps_require_boundary = not args.no_prompt_swap_boundary_match
    ps_enabled = args.prompt_swap_weight > 0.0
    print(
        f"[11_matched_distillation] samples={len(ds)}, match_bsz={args.batch_size}, "
        f"micro_bsz={args.micro_batch_size}, total_steps={total_steps}, lr={args.lr}, "
        f"content_loss_mode={args.content_loss_mode}, unmatched_ce_weight={args.unmatched_ce_weight}, "
        f"stop_weight={args.stop_weight}, num_partners={args.num_partners}, prefix_len={args.prefix_len}, "
        f"include_first_token={include_first}, random_control={args.random_control}, "
        f"prompt_swap_weight={args.prompt_swap_weight}, prompt_swap_max_len={args.prompt_swap_max_len}, "
        f"prompt_swap_beta={args.prompt_swap_beta}, only_prompt_swap={args.only_prompt_swap}, "
        f"ps_boundary_match={ps_require_boundary}, eos_id={eos_id}",
        flush=True,
    )

    def forward_fn(mb_ids: torch.Tensor, mb_mask: torch.Tensor) -> torch.Tensor:
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
        with amp_ctx:
            return model(input_ids=mb_ids, attention_mask=mb_mask).logits

    model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    t0 = time.time()

    cum_positions = 0
    cum_covered = 0
    cum_unmatched = 0
    cum_sampled = 0
    cum_total_pairs = 0
    cum_informative = 0
    cum_swap_pairs = 0
    cum_swap_skipped = 0
    cum_swap_total_ex = 0
    cum_swap_D_sum = 0.0
    cum_swap_sig_sum = 0.0
    cum_swap_pos_nll_sum = 0.0
    cum_swap_neg_nll_sum = 0.0
    cum_swap_steps = 0
    cum_gnorm_sum = 0.0
    cum_clipped_steps = 0
    win_loss = 0.0
    win_mloss = 0.0
    win_uloss = 0.0
    win_sloss = 0.0
    win_swloss = 0.0
    win_sw_D = 0.0
    win_sw_sig = 0.0
    win_gnorm = 0.0
    win_clipped = 0
    win_count = 0

    for epoch in range(args.epochs):
        for batch in loader:
            c_ids = batch["cond_input_ids"]
            c_mask = batch["cond_attention_mask"]
            c_lbl = batch["cond_labels"]

            total_loss_val, loss_matched_val, loss_stop_val, loss_swap_val, stats = (
                loss_mod.forward_and_backward_matched_stop_and_prompt_swap(
                    forward_fn,
                    c_ids,
                    c_mask,
                    c_lbl,
                    eos_id,
                    pad_id,
                    micro_batch_size=args.micro_batch_size,
                    stop_weight=args.stop_weight,
                    num_partners=args.num_partners,
                    include_first_token=include_first,
                    random_control=args.random_control,
                    content_loss_mode=args.content_loss_mode,
                    unmatched_ce_weight=args.unmatched_ce_weight,
                    prompt_swap_weight=args.prompt_swap_weight,
                    prompt_swap_max_len=args.prompt_swap_max_len,
                    prompt_swap_beta=args.prompt_swap_beta,
                    prompt_swap_require_boundary=ps_require_boundary,
                    only_prompt_swap=args.only_prompt_swap,
                    prefix_len=args.prefix_len,
                    rng=pair_rng,
                    swap_rng=swap_rng,
                    device=device,
                )
            )

            lr_now = build_cosine_lr(
                global_step,
                total_steps,
                warmup_steps,
                args.lr,
                schedule=args.lr_schedule,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
            clipped = int(grad_norm > args.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            cum_positions += stats["positions"]
            cum_covered += stats["covered_positions"]
            cum_unmatched += stats["unmatched_positions"]
            cum_sampled += stats["sampled"]
            cum_total_pairs += stats["total_pairs"]
            cum_informative += stats["informative"]
            if ps_enabled:
                cum_swap_pairs += stats["swap_pairs"]
                cum_swap_skipped += stats["swap_skipped_examples"]
                cum_swap_total_ex += stats["swap_total_examples"]
                if stats["swap_pairs"] > 0:
                    cum_swap_D_sum += stats["swap_mean_D"]
                    cum_swap_sig_sum += stats["swap_mean_sigma_neg_D"]
                    cum_swap_pos_nll_sum += stats["swap_mean_pos_nll"]
                    cum_swap_neg_nll_sum += stats["swap_mean_neg_nll"]
                    cum_swap_steps += 1
            cum_gnorm_sum += grad_norm
            cum_clipped_steps += clipped
            win_loss += total_loss_val
            win_mloss += loss_matched_val
            win_uloss += float(stats["loss_unmatched_ce"])
            win_sloss += loss_stop_val
            win_swloss += loss_swap_val
            win_sw_D += float(stats["swap_mean_D"])
            win_sw_sig += float(stats["swap_mean_sigma_neg_D"])
            win_gnorm += grad_norm
            win_clipped += clipped
            win_count += 1

            if global_step % args.log_every == 0 or global_step == 1 or global_step == total_steps:
                match_pct = (stats["sampled"] / max(1, stats["positions"])) * 100.0
                inf_pct = (stats["informative"] / max(1, stats["total_pairs"])) * 100.0
                clip_pct = (win_clipped / max(1, win_count)) * 100.0
                unm_str = f", unm_ce={win_uloss / win_count:.4f}" if args.unmatched_ce_weight > 0.0 else ""
                sw_str = (
                    f", swap={win_swloss / win_count:.4f} "
                    f"[D={win_sw_D / win_count:+.2f}, sig={win_sw_sig / win_count:.3f}]"
                    if ps_enabled
                    else ""
                )
                mode_str = "only_prompt_swap" if args.only_prompt_swap else args.content_loss_mode
                print(
                    f"  step {global_step}/{total_steps} | "
                    f"loss={win_loss / win_count:.4f} "
                    f"({mode_str}={win_mloss / win_count:.4f}{unm_str}, stop={win_sloss / win_count:.4f}{sw_str}) | "
                    f"matched={match_pct:.1f}% (inf={inf_pct:.1f}%) | "
                    f"gnorm={win_gnorm / win_count:.3f} (clip={clip_pct:.0f}%) | "
                    f"lr={lr_now:.2e} | eta={format_eta(t0, global_step, total_steps)}",
                    flush=True,
                )
                win_loss = 0.0
                win_mloss = 0.0
                win_uloss = 0.0
                win_sloss = 0.0
                win_swloss = 0.0
                win_sw_D = 0.0
                win_sw_sig = 0.0
                win_gnorm = 0.0
                win_clipped = 0
                win_count = 0

            if global_step >= total_steps:
                break
        if global_step >= total_steps:
            break

    elapsed = time.time() - t0
    overall_match_rate = cum_sampled / max(1, cum_positions)
    overall_inf_among_pairs = cum_informative / max(1, cum_total_pairs)
    save_hf_checkpoint(
        model,
        tokenizer,
        args.output_dir,
        {
            "method": "11_matched_distillation",
            "prefix_len": int(args.prefix_len),
            "content_loss_mode": "only_prompt_swap" if args.only_prompt_swap else args.content_loss_mode,
            "unmatched_ce_weight": float(args.unmatched_ce_weight),
            "prompt_swap_weight": float(args.prompt_swap_weight),
            "prompt_swap_max_len": int(args.prompt_swap_max_len),
            "prompt_swap_beta": float(args.prompt_swap_beta),
            "only_prompt_swap": bool(args.only_prompt_swap),
            "prompt_swap_boundary_match": bool(ps_require_boundary),
            "model_path": model_path,
            "train_file": args.train_file,
            "steps": global_step,
            "elapsed_sec": round(elapsed, 2),
            "eos_id": eos_id,
            "include_first_token": include_first,
            "overall_positions": cum_positions,
            "overall_covered_positions": cum_covered,
            "overall_unmatched_positions": cum_unmatched,
            "overall_coverage_rate": round(cum_covered / max(1, cum_positions), 6),
            "overall_sampled_locations": cum_sampled,
            "overall_match_rate": round(overall_match_rate, 6),
            "overall_total_pairs": cum_total_pairs,
            "overall_informative_pairs": cum_informative,
            "overall_informative_pair_ratio": round(overall_inf_among_pairs, 6),
            "overall_swap_pairs": cum_swap_pairs,
            "overall_swap_skip_rate": round(cum_swap_skipped / max(1, cum_swap_total_ex), 6) if ps_enabled else 0.0,
            "overall_swap_mean_D": round(cum_swap_D_sum / max(1, cum_swap_steps), 6) if ps_enabled else 0.0,
            "overall_swap_mean_sigma_neg_D": round(cum_swap_sig_sum / max(1, cum_swap_steps), 6) if ps_enabled else 0.0,
            "overall_swap_mean_pos_nll": round(cum_swap_pos_nll_sum / max(1, cum_swap_steps), 6) if ps_enabled else 0.0,
            "overall_swap_mean_neg_nll": round(cum_swap_neg_nll_sum / max(1, cum_swap_steps), 6) if ps_enabled else 0.0,
            "mean_grad_norm": round(cum_gnorm_sum / max(1, global_step), 6),
            "grad_clip_rate": round(cum_clipped_steps / max(1, global_step), 6),
            "args": vars(args),
        },
    )


if __name__ == "__main__":
    main()
