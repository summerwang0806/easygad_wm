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
import copy
import importlib
import importlib.util
import math
import os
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


def _load_unm_module() -> Any:
    unm_path = Path(__file__).resolve().parent / "unm_supervision.py"
    spec = importlib.util.spec_from_file_location("matched_distill_unm_supervision", unm_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    loss_mod = _load_loss_module()
    balance_mod = importlib.import_module("warmup_debias.11_matched_distillation.m3_balance")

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
        "--match-pool-policy", choices=("overlap", "gain", "norm_gain"), default="overlap",
        help="Use the original overlap heuristic, marginal coverage gain, or sqrt-length-normalized gain with pool batch shuffle",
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
        "--pair-loss-fn",
        choices=list(loss_mod.PAIR_LOSS_FNS),
        default="logistic",
        help="Margin loss phi(Delta) applied to the cross-context difference Delta (default 'logistic')",
    )
    parser.add_argument(
        "--pair-loss-margin",
        type=float,
        default=1.0,
        help="Margin hyperparameter m > 0 for hinge / squared_hinge pair loss (default 1.0)",
    )
    parser.add_argument(
        "--pair-loss-scale",
        type=float,
        default=1.0,
        help="Positive multiplicative scale factor on phi(Delta), e.g. 2.0 to match sigmoid slope at Delta=0 (default 1.0)",
    )
    parser.add_argument(
        "--unmatched-ce-weight",
        type=float,
        default=0.0,
        help="Weight on (1/N)*sum_{t in U} CE_non_eos(t) over uncovered content positions U (default 0.0)",
    )
    parser.add_argument(
        "--m3-weight",
        type=float,
        default=0.0,
        help="Weight lambda on M3 Unmatched Context Prediction cosine loss (default 0.0 = disabled)",
    )
    parser.add_argument(
        "--m3-window",
        type=int,
        default=8,
        help="Number of future content tokens averaged for M3 target representation (default 8)",
    )
    parser.add_argument(
        "--m3-min-future",
        type=int,
        default=4,
        help="Minimum future content tokens required for an unmatched position to enter M3 (default 4)",
    )
    parser.add_argument(
        "--m3-future-skip",
        type=int,
        default=1,
        help="Tokens skipped starting from current target y_t when forming M3 future window (default 1 = skip y_t)",
    )
    parser.add_argument(
        "--m3-head-lr",
        type=float,
        default=1e-3,
        help="Learning rate for training-only M3 linear prediction head W (default 1e-3; <=0 uses --lr)",
    )
    parser.add_argument(
        "--m3-head-init",
        choices=["orthogonal", "eye", "xavier"],
        default="orthogonal",
        help="Initialization for M3 linear prediction head W (default 'orthogonal')",
    )
    parser.add_argument(
        "--m3-head-grad-clip",
        type=float,
        default=1.0,
        help="Separate gradient clip norm for M3 prediction head W so backbone grad_clip is unaffected",
    )
    parser.add_argument(
        "--mtp-horizon",
        type=int,
        default=0,
        help="Watermark-blind horizon-shifted MTP step k (0 = disabled; >=2 predicts y_{t+k} hiding key y_{t+k-1})",
    )
    parser.add_argument(
        "--mtp-weight",
        type=float,
        default=0.0,
        help="Loss weight on HorizonMTP cross-entropy (default 0.0 = disabled)",
    )
    parser.add_argument(
        "--mtp-lr-mult",
        type=float,
        default=20.0,
        help="Learning rate multiplier for the disposable HorizonMTP auxiliary block relative to --lr (default 20.0)",
    )
    parser.add_argument(
        "--mtp-scope",
        choices=["all", "unmatched"],
        default="all",
        help="Target scope for HorizonMTP: 'all' valid non-EOS targets (default) or 'unmatched' only",
    )
    parser.add_argument(
        "--pair-dedupe",
        choices=["none", "distinct", "canonical", "collapse", "rb_cross", "rb_cross_uniform", "rb_intra"],
        default="none",
        help="none (legacy), distinct (without replacement), canonical (distinct then unique edges), "
             "collapse (same draws as none, retain one copy per undirected edge), "
             "rb_cross (exact Rao-Blackwellized complete cross-response pair graph), "
             "rb_cross_uniform (complete cross-response pair graph with uniform edge weights 1.0), "
             "or rb_intra (rb_cross + intra-response fallback on structurally unmatched singleton prefixes)",
    )
    parser.add_argument(
        "--rb-edge-keep-ratio",
        type=float,
        default=1.0,
        help="For rb_cross* modes, fraction q in (0, 1] of complete-graph edges sampled without replacement "
             "(with exact Horvitz-Thompson scaling m_u/k; default 1.0 = full complete graph).",
    )
    parser.add_argument(
        "--pair-degree-norm",
        choices=["none", "inv_sqrt", "inv_max", "inv_deg_avg", "sinkhorn"],
        default="none",
        help="M3 structural degree balancing on the batch pair graph (strictly target-free, preserves exact watermark invariance; inv_deg_avg uses 0.5*(1/deg_p + 1/deg_q))",
    )
    parser.add_argument(
        "--pair-sinkhorn-iters",
        type=int,
        default=5,
        help="Fixed Sinkhorn-Knopp balancing iterations when --pair-degree-norm=sinkhorn (default 5)",
    )
    parser.add_argument(
        "--pair-prefix-balance",
        choices=["none", "ht_sqrt", "ht_clipped", "auto_kl_df", "df_pow"],
        default="none",
        help="M3 self-adaptive corpus prefix rebalancing (all modes strictly target-free; ht_sqrt/ht_clipped/auto_kl_df are parameter-free)",
    )
    parser.add_argument(
        "--pair-df-alpha",
        type=float,
        default=0.0,
        help="Explicit DF exponent used only when --pair-prefix-balance=df_pow (default 0.0)",
    )
    parser.add_argument(
        "--unm-mode",
        choices=[
            "none",
            "pnce_base",
            "pnce_ema",
            "pnce_zero",
            "base_kl",
            "ema_kl",
            "local_ema",
            "local_consistency",
            "ent_ce",
            "pnce_base_plus_base_kl",
            "pnce_ema_plus_base_kl",
            "pnce_ema_plus_ema_kl",
        ],
        default="none",
        help="Unmatched-position supervision mode (default 'none')",
    )
    parser.add_argument(
        "--unm-weight",
        type=float,
        default=1.0,
        help="U weight for fixed, pcgrad or alternate. Omit for automatic weighting policies.",
    )
    parser.add_argument(
        "--unm-policy",
        choices=balance_mod.POLICIES,
        default="fixed",
        help="Coordinate M and U. Non-fixed policies require unmatched-only pnce_base.",
    )
    parser.add_argument(
        "--unm-pnce-k",
        type=int,
        default=4,
        help="Number of corpus-wide same-prefix negatives K for Prefix-InfoNCE (default 4)",
    )
    parser.add_argument(
        "--unm-pnce-scope",
        choices=["unmatched_only", "all_eligible"],
        default="unmatched_only",
        help="Apply Prefix-InfoNCE only on unmatched positions U_corp or all corpus-matchable positions",
    )
    parser.add_argument(
        "--unm-kl-weight",
        type=float,
        default=0.25,
        help="Secondary weight on singleton Base-KL / EMA-KL in hybrid pnce_*_plus_*_kl modes (default 0.25)",
    )
    parser.add_argument(
        "--unm-ent-conf",
        type=float,
        default=0.90,
        help="Frozen Base confidence threshold for FixMatch/KGW entropy-gated safe CE (default 0.90)",
    )
    parser.add_argument(
        "--unm-ema-decay",
        type=float,
        default=0.99,
        help="EMA decay for Mean-Teacher model in ema_kl modes (default 0.99)",
    )
    parser.add_argument(
        "--unm-ema-temp",
        type=float,
        default=1.0,
        help="Sharpening temperature for EMA teacher distribution in ema_kl modes (default 1.0)",
    )
    parser.add_argument(
        "--unm-bank-ema-decay",
        type=float,
        default=0.05,
        help="Online update rate for MoCo-EMA prefix marginal table q_ema(y|u) (default 0.05)",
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
    loss_mod.pair_loss_equal_constant(
        pair_loss_fn=args.pair_loss_fn,
        pair_loss_margin=args.pair_loss_margin,
        pair_loss_scale=args.pair_loss_scale,
    )

    use_local = args.unm_mode in ("local_ema", "local_consistency")
    mtp_enabled = args.mtp_horizon > 0 or args.mtp_weight > 0.0
    if mtp_enabled:
        if args.mtp_horizon < 2 or not math.isfinite(args.mtp_weight) or args.mtp_weight <= 0.0:
            parser.error("HorizonMTP requires both --mtp-horizon >= 2 and finite --mtp-weight > 0.")
        if not math.isfinite(args.mtp_lr_mult) or args.mtp_lr_mult <= 0.0:
            parser.error("--mtp-lr-mult must be positive and finite.")
        if (args.content_loss_mode != "matched" or args.unm_mode != "none" or args.m3_weight > 0.0
                or args.unmatched_ce_weight > 0.0 or args.prompt_swap_weight > 0.0 or args.only_prompt_swap):
            parser.error("HorizonMTP requires standard matched loss without other auxiliary objectives.")
    if use_local and (args.unm_weight != 1.0 or args.unm_policy != "fixed" or args.unm_ema_temp != 1.0
                      or args.unm_pnce_scope != "unmatched_only" or args.content_loss_mode != "matched"
                      or args.only_prompt_swap or args.prompt_swap_weight or args.unmatched_ce_weight
                      or args.m3_weight or args.random_control):
        parser.error("Local U requires standard matching and default U controls without other auxiliaries.")
    if args.unm_policy != "fixed":
        if (args.unm_mode != "pnce_base" or args.unm_pnce_scope != "unmatched_only"
                or args.content_loss_mode != "matched" or args.only_prompt_swap
                or args.prompt_swap_weight or args.unmatched_ce_weight or args.m3_weight):
            parser.error("Non-fixed --unm-policy requires matched and unmatched-only pnce_base without other auxiliaries.")
        if args.unm_policy in balance_mod.AUTO_WEIGHT and args.unm_weight != 1.0:
            parser.error(f"{args.unm_policy} selects U weight automatically. Omit --unm-weight.")
        if not math.isfinite(args.unm_weight) or args.unm_weight < 0 or args.unm_pnce_k < 1:
            parser.error("Expected finite nonnegative --unm-weight and positive --unm-pnce-k.")
    if args.batch_size < 2:
        parser.error("--batch-size must be >= 2 for cross-response prefix matching.")
    if args.micro_batch_size < 1:
        parser.error("--micro-batch-size must be >= 1.")
    if args.match_pool_size < 0 or args.match_pool_size % args.batch_size:
        parser.error("--match-pool-size must be zero or a positive multiple of --batch-size.")
    if not args.match_pool_size and args.match_pool_policy != "overlap":
        parser.error("--match-pool-policy gain requires a positive pool.")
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
    if args.m3_weight < 0.0:
        parser.error("--m3-weight must be >= 0.0.")
    if args.m3_window < 1:
        parser.error("--m3-window must be >= 1.")
    if args.m3_min_future < 1 or args.m3_min_future > args.m3_window:
        parser.error("--m3-min-future must satisfy 1 <= --m3-min-future <= --m3-window.")
    if args.m3_future_skip < 1:
        parser.error("--m3-future-skip must be >= 1.")
    if args.m3_weight > 0.0 and (args.prompt_swap_weight > 0.0 or args.only_prompt_swap):
        parser.error("--m3-weight > 0.0 cannot be combined with Prompt-Swap.")

    set_seed(args.seed)
    pair_rng = random.Random(int(args.seed) + 10_007)
    swap_rng = random.Random(int(args.seed) + 20_011)
    unm_rng = random.Random(int(args.seed) + 40_009)
    dl_gen = torch.Generator()
    dl_gen.manual_seed(int(args.seed))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if os.getenv("M3_REQUIRE_CUDA") == "1" and device != "cuda":
        raise RuntimeError("M3 search worker cannot see the assigned CUDA device")
    model_path = resolve_base_model(args.model_path)

    handoff = os.getenv("M3_GPU_HANDOFF") == "1"
    # Keep the handoff buffer held through CPU weight load, dataset tokenization,
    # and sampler construction before moving the model onto GPU.
    model, tokenizer = load_model_and_tokenizer(model_path, args.grad_checkpointing, "cpu" if handoff else device)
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
            ds, args.batch_size, args.match_pool_size, dl_gen, eos_id, include_first,
            prefix_len=args.prefix_len, policy=args.match_pool_policy,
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

    m3_enabled = args.m3_weight > 0.0
    prefix_balance_weights, prefix_balance_meta = loss_mod.compute_corpus_prefix_balance_weights(
        ds,
        eos_id,
        include_first_token=include_first,
        prefix_len=args.prefix_len,
        mode=args.pair_prefix_balance,
        batch_size=args.batch_size,
        match_pool_size=args.match_pool_size,
        seed=args.seed,
        df_alpha=args.pair_df_alpha,
    )
    if args.pair_dedupe != "none" or args.pair_degree_norm != "none" or args.pair_prefix_balance != "none":
        print(
            f"[11_matched] M3 Pair-Graph enabled: dedupe={args.pair_dedupe}, "
            f"degree_norm={args.pair_degree_norm} (sinkhorn_iters={args.pair_sinkhorn_iters}), "
            f"prefix_balance={prefix_balance_meta}",
            flush=True,
        )

    if handoff:
        from diagnostics.m3_auto.gpu import gpu_ready
        gpu_ready()
        model.to(device)
    balance = (balance_mod.M3Balance(args.unm_policy, args.unm_weight, model.parameters())
               if args.unm_mode == "pnce_base" and not args.prompt_swap_weight else None)

    local_u = None
    if use_local:
        local_mod = importlib.import_module("warmup_debias.11_matched_distillation.local_u")
        local_u = local_mod.LocalU(model, args.unm_mode, args.seed, args.unm_ema_decay)
        print(
            f"[11_matched] {args.unm_mode} structural U only, confidence=sum(q^2), "
            f"dropout={local_u.dropout:.5f}, EMA={local_u.decay if local_u.teacher is not None else None}",
            flush=True,
        )
    unm_mod = _load_unm_module() if args.unm_mode != "none" and not use_local else None
    unm_prefix_bank: Any = None
    unm_bank_meta: dict[str, Any] = {}
    unm_ref_model: Any = None
    unm_ref_is_ema = False
    if unm_mod is not None:
        if unm_mod.unm_uses_pnce(args.unm_mode):
            unm_prefix_bank = unm_mod.build_corpus_prefix_bank(
                ds,
                eos_id,
                prefix_len=args.prefix_len,
                include_first_token=include_first,
                ema_decay=args.unm_bank_ema_decay,
            )
            if unm_mod.unm_needs_base_marginal_prepass(args.unm_mode):
                unm_bank_meta = unm_mod.precompute_base_prefix_marginal(
                    model,
                    ds,
                    make_collate_fn(int(tokenizer.pad_token_id)),
                    unm_prefix_bank,
                    device=device,
                    batch_size=max(4, min(16, args.batch_size)),
                )
            else:
                unm_bank_meta = unm_prefix_bank.summary_dict()
        if unm_mod.unm_uses_base_model(args.unm_mode) or unm_mod.unm_uses_ema_model(args.unm_mode):
            unm_ref_is_ema = unm_mod.unm_uses_ema_model(args.unm_mode)
            ref_dtype = torch.bfloat16 if device == "cuda" else torch.float32
            unm_ref_model = copy.deepcopy(model).to(device=device, dtype=ref_dtype).eval()
            for p_ref in unm_ref_model.parameters():
                p_ref.requires_grad_(False)
        print(
            f"[11_matched] Unmatched Supervision enabled: mode={args.unm_mode}, "
            f"policy={args.unm_policy}, weight={args.unm_weight}, "
            f"pnce_k={args.unm_pnce_k}, scope={args.unm_pnce_scope}, kl_w={args.unm_kl_weight}, "
            f"ent_conf={args.unm_ent_conf}, ref_ema={unm_ref_is_ema}, bank={unm_bank_meta}",
            flush=True,
        )

    def unm_ref_forward_fn(mb_ids: torch.Tensor, mb_mask: torch.Tensor) -> torch.Tensor:
        assert unm_ref_model is not None
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
        with torch.no_grad(), amp_ctx:
            return unm_ref_model(input_ids=mb_ids, attention_mask=mb_mask).logits
    m3_head: torch.nn.Linear | None = None
    m3_e0_centered: torch.Tensor | None = None
    m3_head_base_lr = args.m3_head_lr if args.m3_head_lr > 0.0 else args.lr
    lm_head_hook_handle: Any = None
    captured_last_hidden: list[torch.Tensor] = []

    if m3_enabled:
        in_emb = model.get_input_embeddings()
        out_emb = model.get_output_embeddings()
        if in_emb is None or out_emb is None:
            raise ValueError("Model must expose get_input_embeddings() and get_output_embeddings() for M3.")
        m3_e0_centered, _ = loss_mod.build_centered_frozen_embeddings(ds, in_emb.weight, eos_id)
        embed_dim = int(m3_e0_centered.size(1))
        m3_head_cpu = torch.nn.Linear(embed_dim, embed_dim, bias=False, dtype=torch.float32)
        m3_gen = torch.Generator(device="cpu").manual_seed(int(args.seed) + 30_013)
        if args.m3_head_init == "eye":
            torch.nn.init.eye_(m3_head_cpu.weight)
        elif args.m3_head_init == "xavier":
            torch.nn.init.xavier_uniform_(m3_head_cpu.weight, generator=m3_gen)
        else:
            torch.nn.init.orthogonal_(m3_head_cpu.weight, generator=m3_gen)
        m3_head = m3_head_cpu.to(device)
        m3_head.train()

        param_groups = [
            {"params": list(model.parameters()), "lr": args.lr, "base_lr": args.lr},
            {"params": list(m3_head.parameters()), "lr": m3_head_base_lr, "base_lr": m3_head_base_lr},
        ]
        optimizer = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay, foreach=False)
        horizon_mtp = None
    elif mtp_enabled:
        mtp_mod = importlib.import_module("warmup_debias.11_matched_distillation.mtp")
        horizon_mtp = mtp_mod.HorizonMTP(model, horizon=args.mtp_horizon, scope=args.mtp_scope).to(device)
        horizon_mtp.register_hook()
        horizon_mtp.train()
        mtp_base_lr = args.lr * args.mtp_lr_mult
        param_groups = [
            {"params": list(model.parameters()), "lr": args.lr, "base_lr": args.lr},
            {"params": list(horizon_mtp.parameters()), "lr": mtp_base_lr, "base_lr": mtp_base_lr},
        ]
        optimizer = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay, foreach=False)
        print(
            f"[11_matched] HorizonMTP enabled: horizon={args.mtp_horizon}, weight={args.mtp_weight}, "
            f"scope={args.mtp_scope}, aux_lr={mtp_base_lr:.2e}",
            flush=True,
        )
    else:
        horizon_mtp = None
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, foreach=False)

    if m3_enabled or args.unm_mode == "local_consistency":
        def _capture_pre_lm_head(_mod: Any, inputs: tuple[Any, ...]) -> None:
            captured_last_hidden.clear()
            captured_last_hidden.append(inputs[0])

        lm_head_hook_handle = model.get_output_embeddings().register_forward_pre_hook(_capture_pre_lm_head)

    ps_require_boundary = not args.no_prompt_swap_boundary_match
    ps_enabled = args.prompt_swap_weight > 0.0
    print(
        f"[11_matched_distillation] samples={len(ds)}, match_bsz={args.batch_size}, "
        f"micro_bsz={args.micro_batch_size}, total_steps={total_steps}, lr={args.lr}, "
        f"content_loss_mode={args.content_loss_mode}, pair_loss_fn={args.pair_loss_fn} "
        f"(margin={args.pair_loss_margin}, scale={args.pair_loss_scale}), unmatched_ce_weight={args.unmatched_ce_weight}, "
        f"m3_weight={args.m3_weight}, m3_window={args.m3_window}, m3_min_future={args.m3_min_future}, "
        f"m3_future_skip={args.m3_future_skip}, m3_head_lr={m3_head_base_lr if m3_enabled else 0.0}, "
        f"m3_head_init={args.m3_head_init if m3_enabled else 'none'}, "
        f"stop_weight={args.stop_weight}, num_partners={args.num_partners}, prefix_len={args.prefix_len}, "
        f"include_first_token={include_first}, random_control={args.random_control}, "
        f"prompt_swap_weight={args.prompt_swap_weight}, prompt_swap_max_len={args.prompt_swap_max_len}, "
        f"prompt_swap_beta={args.prompt_swap_beta}, only_prompt_swap={args.only_prompt_swap}, "
        f"ps_boundary_match={ps_require_boundary}, eos_id={eos_id}",
        flush=True,
    )

    def forward_fn(mb_ids: torch.Tensor, mb_mask: torch.Tensor) -> Any:
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
        if horizon_mtp is not None:
            horizon_mtp.clear_capture()
            with amp_ctx:
                out = model(input_ids=mb_ids, attention_mask=mb_mask, output_hidden_states=True)
            logits = out.logits
            penult = out.hidden_states[-2]
            meta_args, meta_kwargs = horizon_mtp.pop_meta()
            del out
            return logits, None, (penult, meta_args, meta_kwargs)
        with amp_ctx:
            logits = model(input_ids=mb_ids, attention_mask=mb_mask).logits
        if lm_head_hook_handle is None:
            return logits
        if not captured_last_hidden:
            raise RuntimeError("M3 pre-lm_head hook did not capture last_hidden_state.")
        last_hidden = captured_last_hidden.pop()
        captured_last_hidden.clear()
        if last_hidden.ndim != 3 or last_hidden.shape[:2] != logits.shape[:2]:
            raise RuntimeError(
                f"M3 captured hidden shape {tuple(last_hidden.shape)} incompatible with logits {tuple(logits.shape)}."
            )
        return logits, last_hidden

    model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    t0 = time.time()

    cum_positions = 0
    cum_covered = 0
    cum_unmatched = 0
    cum_m3_positions = 0
    cum_m3_loss_sum = 0.0
    cum_m3_steps = 0
    cum_m3_hgnorm_sum = 0.0
    cum_sampled = 0
    cum_total_pairs = 0
    cum_informative = 0
    cum_dup_removed = 0
    max_node_deg_seen = 0
    cum_intra_pairs = 0
    cum_intra_positions = 0
    cum_unm_pnce_pos = 0
    cum_unm_kl_pos = 0
    cum_local_confidence = cum_local_loss = 0.0
    cum_mtp_pos = 0
    cum_mtp_collisions = 0
    cum_mtp_loss = 0.0
    win_mtp_loss = 0.0
    win_mtp_gnorm = 0.0
    cum_unm_ent_pos = 0
    cum_eff_total_cov = 0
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
    win_m3loss = 0.0
    win_m3_hgnorm = 0.0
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
                    m3_weight=args.m3_weight,
                    m3_head=m3_head,
                    m3_e0_centered=m3_e0_centered,
                    m3_window=args.m3_window,
                    m3_min_future=args.m3_min_future,
                    m3_future_skip=args.m3_future_skip,
                    prompt_swap_weight=args.prompt_swap_weight,
                    prompt_swap_max_len=args.prompt_swap_max_len,
                    prompt_swap_beta=args.prompt_swap_beta,
                    prompt_swap_require_boundary=ps_require_boundary,
                    only_prompt_swap=args.only_prompt_swap,
                    prefix_len=args.prefix_len,
                    pair_dedupe=args.pair_dedupe,
                    pair_degree_norm=args.pair_degree_norm,
                    pair_sinkhorn_iters=args.pair_sinkhorn_iters,
                    prefix_weights=prefix_balance_weights,
                    rb_edge_keep_ratio=args.rb_edge_keep_ratio,
                    pair_loss_fn=args.pair_loss_fn,
                    pair_loss_margin=args.pair_loss_margin,
                    pair_loss_scale=args.pair_loss_scale,
                    unm_mode=args.unm_mode,
                    unm_weight=args.unm_weight,
                    unm_pnce_k=args.unm_pnce_k,
                    unm_pnce_scope=args.unm_pnce_scope,
                    unm_kl_weight=args.unm_kl_weight,
                    unm_ent_conf=args.unm_ent_conf,
                    unm_ema_temp=args.unm_ema_temp,
                    unm_prefix_bank=unm_prefix_bank,
                    unm_ref_forward_fn=unm_ref_forward_fn if unm_ref_model is not None else None,
                    unm_rng=unm_rng,
                    local_u=local_u,
                    horizon_mtp=horizon_mtp,
                    mtp_weight=args.mtp_weight,
                    unm_balance=balance if args.unm_policy != "fixed" else None,
                    rng=pair_rng,
                    swap_rng=swap_rng,
                    device=device,
                )
            )
            if balance is not None and args.unm_policy == "fixed":
                balance.record_fixed(stats)
            cum_dup_removed += int(stats.get("duplicate_pairs_removed", 0))
            max_node_deg_seen = max(max_node_deg_seen, int(stats.get("max_node_degree", 0)))
            cum_intra_pairs += int(stats.get("intra_fallback_pairs", 0))
            cum_intra_positions += int(stats.get("intra_fallback_positions", 0))
            cum_unm_pnce_pos += int(stats.get("unm_pnce_positions", 0))
            cum_unm_kl_pos += int(stats.get("unm_kl_positions", 0))
            if use_local:
                cum_local_confidence += stats["local_confidence_sum"]
                cum_local_loss += stats["loss_unm_kl"]
            cum_unm_ent_pos += int(stats.get("unm_ent_positions", 0))
            cum_eff_total_cov += int(stats.get("effective_total_covered", stats.get("covered_positions", 0)))

            lr_now = build_cosine_lr(
                global_step,
                total_steps,
                warmup_steps,
                args.lr,
                schedule=args.lr_schedule,
            )
            for pg in optimizer.param_groups:
                pg_base = float(pg.get("base_lr", args.lr))
                pg["lr"] = build_cosine_lr(
                    global_step,
                    total_steps,
                    warmup_steps,
                    pg_base,
                    schedule=args.lr_schedule,
                )
            grad_norm = float(torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.grad_clip, error_if_nonfinite=balance is not None or use_local or mtp_enabled
            ).item())
            clipped = int(grad_norm > args.grad_clip)
            head_grad_norm = 0.0
            if m3_enabled and m3_head is not None:
                head_grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(m3_head.parameters(), args.m3_head_grad_clip).item()
                )
            mtp_grad_norm = 0.0
            if horizon_mtp is not None:
                mtp_grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        horizon_mtp.parameters(), args.m3_head_grad_clip, error_if_nonfinite=True
                    ).item()
                )
                cum_mtp_pos += int(stats.get("mtp_positions", 0))
                cum_mtp_collisions += int(stats.get("mtp_collisions", 0))
                cum_mtp_loss += float(stats.get("loss_mtp", 0.0))
                win_mtp_loss += float(stats.get("loss_mtp", 0.0))
                win_mtp_gnorm += mtp_grad_norm
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if unm_mod is not None and unm_ref_is_ema and unm_ref_model is not None:
                unm_mod.update_ema_model(unm_ref_model, model, decay=args.unm_ema_decay)
            if local_u is not None:
                local_u.after_step(model)
            if horizon_mtp is not None:
                horizon_mtp.after_step()
            global_step += 1

            cum_positions += stats["positions"]
            cum_covered += stats["covered_positions"]
            cum_unmatched += stats["unmatched_positions"]
            if m3_enabled:
                cum_m3_positions += int(stats.get("m3_positions", 0))
                if int(stats.get("m3_positions", 0)) > 0:
                    cum_m3_loss_sum += float(stats.get("loss_m3", 0.0))
                    cum_m3_steps += 1
                cum_m3_hgnorm_sum += head_grad_norm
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
            win_m3loss += float(stats.get("loss_m3", 0.0))
            win_m3_hgnorm += head_grad_norm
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
                if use_local:
                    unm_str += (f", {args.unm_mode}(last)={stats['loss_unm_kl']:.6g} "
                                f"U={stats['unm_kl_positions']} "
                                f"confidence={stats['local_confidence_sum']/max(1, stats['unm_kl_positions']):.4f}")
                if balance is not None:
                    bal = stats["unm_balance"]
                    unm_str += (f", pnce(last)={stats['loss_unm_pnce']:.4f} "
                                f"[{args.unm_policy} M={bal['m_weight']:.4f} U={bal['u_weight']:.4f}")
                    if "cosine" in bal:
                        unm_str += f" cos={bal['cosine']:+.4f} ratio={bal['grad_ratio']:.4f}"
                    unm_str += "]"
                m3_pct = (int(stats.get("m3_positions", 0)) / max(1, stats["unmatched_positions"])) * 100.0
                m3_str = (
                    f", m3={win_m3loss / win_count:.4f} [u'={m3_pct:.1f}%, hgn={win_m3_hgnorm / win_count:.3f}]"
                    if m3_enabled
                    else ""
                )
                if horizon_mtp is not None:
                    m3_str += (
                        f", mtp(k={args.mtp_horizon})={win_mtp_loss / win_count:.4f} "
                        f"[pos={stats.get('mtp_positions', 0)}, aux_gn={win_mtp_gnorm / win_count:.3f}]"
                    )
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
                    f"({mode_str}={win_mloss / win_count:.4f}{unm_str}{m3_str}, stop={win_sloss / win_count:.4f}{sw_str}) | "
                    f"matched={match_pct:.1f}% (inf={inf_pct:.1f}%) | "
                    f"gnorm={win_gnorm / win_count:.3f} (clip={clip_pct:.0f}%) | "
                    f"lr={lr_now:.2e} | eta={format_eta(t0, global_step, total_steps)}",
                    flush=True,
                )
                win_loss = 0.0
                win_mloss = 0.0
                win_uloss = 0.0
                win_m3loss = 0.0
                win_m3_hgnorm = 0.0
                win_mtp_loss = 0.0
                win_mtp_gnorm = 0.0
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

    if lm_head_hook_handle is not None:
        lm_head_hook_handle.remove()
    if horizon_mtp is not None:
        horizon_mtp.remove_hook()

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
            "pair_loss_fn": str(args.pair_loss_fn),
            "pair_loss_margin": float(args.pair_loss_margin),
            "pair_loss_scale": float(args.pair_loss_scale),
            "unmatched_ce_weight": float(args.unmatched_ce_weight),
            "m3_weight": float(args.m3_weight),
            "m3_window": int(args.m3_window),
            "m3_min_future": int(args.m3_min_future),
            "m3_future_skip": int(args.m3_future_skip),
            "m3_head_lr": float(m3_head_base_lr) if m3_enabled else 0.0,
            "m3_head_init": str(args.m3_head_init) if m3_enabled else "none",
            "pair_dedupe": str(args.pair_dedupe),
            "pair_degree_norm": str(args.pair_degree_norm),
            "pair_sinkhorn_iters": int(args.pair_sinkhorn_iters),
            "pair_prefix_balance": prefix_balance_meta,
            "overall_duplicate_pairs_removed": cum_dup_removed,
            "overall_max_node_degree": max_node_deg_seen,
            "overall_intra_fallback_pairs": cum_intra_pairs,
            "overall_intra_fallback_positions": cum_intra_positions,
            "unm_mode": str(args.unm_mode),
            "unm_weight": float(args.unm_weight),
            "unm_policy": args.unm_policy,
            "unm_balance": balance.summary() if balance is not None else None,
            "unm_pnce_k": int(args.unm_pnce_k),
            "unm_pnce_scope": str(args.unm_pnce_scope),
            "unm_kl_weight": float(args.unm_kl_weight),
            "unm_ent_conf": float(args.unm_ent_conf),
            "unm_bank_meta": unm_bank_meta,
            **({"local_u": {
                "scope": "no_cross_response_match",
                "weighting": "sum_q_squared",
                "dropout": local_u.dropout,
                "ema_decay": local_u.decay if local_u.teacher is not None else None,
                "mean_confidence": cum_local_confidence / max(1, cum_unm_kl_pos),
                "mean_loss": cum_local_loss / max(1, global_step),
            }} if local_u is not None else {}),
            **({"mtp": {
                "horizon": int(args.mtp_horizon),
                "weight": float(args.mtp_weight),
                "lr_mult": float(args.mtp_lr_mult),
                "scope": str(args.mtp_scope),
                "total_positions": cum_mtp_pos,
                "total_collisions": cum_mtp_collisions,
                "mean_loss": cum_mtp_loss / max(1, global_step),
            }} if horizon_mtp is not None else {}),
            "overall_unm_pnce_positions": cum_unm_pnce_pos,
            "overall_unm_kl_positions": cum_unm_kl_pos,
            "overall_unm_ent_positions": cum_unm_ent_pos,
            "overall_effective_total_coverage_rate": round(cum_eff_total_cov / max(1, cum_positions), 6),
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
            "overall_m3_positions": cum_m3_positions,
            "overall_m3_unmatched_coverage": round(cum_m3_positions / max(1, cum_unmatched), 6) if m3_enabled else 0.0,
            "overall_m3_mean_loss": round(cum_m3_loss_sum / max(1, cum_m3_steps), 6) if m3_enabled else 0.0,
            "overall_m3_mean_head_grad_norm": round(cum_m3_hgnorm_sum / max(1, global_step), 6) if m3_enabled else 0.0,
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
