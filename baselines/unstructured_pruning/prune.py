#!/usr/bin/env python3
"""Post-distillation Baseline: Unstructured Magnitude Pruning (aligned with WM-Basin).

Starts strictly from a Warmup SFT checkpoint (NOT GAD), zeroes out the smallest
`prune_ratio` fraction of weights in Linear layers (excluding embeddings and lm_head),
and saves a standard BF16 HF checkpoint ready for vLLM Dolly-500 & WM-Basin evaluation.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from warmup_debias.common.train_utils import save_hf_checkpoint

DEFAULT_WARMUP_CKPT = (
    "/app/wwx/EasyGAD/checkpoints/"
    "te_old_st_Qwen2.5-0.5B_gamma0.5_delta3_new/warmup/global_step_1813/actor/huggingface"
)


def assert_not_gad_checkpoint(model_path: str, allow_gad: bool) -> None:
    lower = model_path.lower().replace("\\", "/")
    if not allow_gad and ("/gad/" in lower or "_gad" in Path(lower).name):
        raise ValueError(
            f"Refusing to run SFT post-distillation baseline on a GAD checkpoint: {model_path}\n"
            "Please pass a Warmup SFT checkpoint (e.g. .../warmup/global_step_1813/actor/huggingface), "
            "or pass --allow-gad explicitly if you truly intend to prune a GAD model."
        )


def collect_prunable_weights(model: torch.nn.Module) -> list[tuple[str, torch.Tensor]]:
    items: list[tuple[str, torch.Tensor]] = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            if "lm_head" in name or "embed_tokens" in name or "embed_out" in name:
                continue
            items.append((name, module.weight.data))
    return items


@torch.no_grad()
def apply_unstructured_pruning(
    model: torch.nn.Module,
    prune_ratio: float,
    scope: str = "layer",
) -> dict[str, float | int]:
    """Zero out smallest-magnitude weights in-place and return pruning stats."""
    targets = collect_prunable_weights(model)
    total_params = sum(w.numel() for _, w in targets)
    pruned_params = 0
    l2_delta_sq = 0.0
    l2_orig_sq = 0.0

    if prune_ratio <= 0.0:
        return {
            "prunable_params": total_params,
            "pruned_params": 0,
            "actual_sparsity": 0.0,
            "rel_l2_change": 0.0,
        }

    if scope == "global":
        all_abs = torch.cat([w.abs().float().view(-1) for _, w in targets])
        k = int(all_abs.numel() * prune_ratio)
        thresh = float(torch.kthvalue(all_abs, k).values.item()) if k > 0 else -1.0
        for _name, w in targets:
            wf = w.float()
            l2_orig_sq += float((wf * wf).sum().item())
            mask = wf.abs() <= thresh
            pruned_params += int(mask.sum().item())
            removed = wf[mask]
            l2_delta_sq += float((removed * removed).sum().item())
            w[mask] = 0
    elif scope == "layer":
        for _name, w in targets:
            wf = w.float()
            l2_orig_sq += float((wf * wf).sum().item())
            k = int(wf.numel() * prune_ratio)
            if k <= 0:
                continue
            thresh = float(torch.kthvalue(wf.abs().view(-1), k).values.item())
            mask = wf.abs() <= thresh
            pruned_params += int(mask.sum().item())
            removed = wf[mask]
            l2_delta_sq += float((removed * removed).sum().item())
            w[mask] = 0
    else:
        raise ValueError(f"Unknown scope: {scope}")

    rel_l2 = math.sqrt(l2_delta_sq) / max(math.sqrt(l2_orig_sq), 1e-12)
    return {
        "prunable_params": total_params,
        "pruned_params": pruned_params,
        "actual_sparsity": round(pruned_params / max(1, total_params), 6),
        "rel_l2_change": round(rel_l2, 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--warmup-model",
        type=str,
        default=DEFAULT_WARMUP_CKPT,
        help="Path to the Warmup SFT checkpoint to prune (must NOT be GAD).",
    )
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for pruned HF checkpoint.")
    parser.add_argument(
        "--prune-ratio",
        type=float,
        default=0.10,
        help="Fraction of Linear weights to zero out (e.g., 0.10, 0.20, 0.30).",
    )
    parser.add_argument(
        "--scope",
        choices=["layer", "global"],
        default="layer",
        help="Layer-wise or global magnitude threshold (default: layer).",
    )
    parser.add_argument(
        "--allow-gad",
        action="store_true",
        help="Override safety guard that prevents pruning a GAD checkpoint.",
    )
    args = parser.parse_args()

    if not 0.0 <= args.prune_ratio < 1.0:
        raise ValueError(f"--prune-ratio must be in [0, 1), got {args.prune_ratio}")

    assert_not_gad_checkpoint(args.warmup_model, args.allow_gad)

    t0 = time.time()
    print(
        f"[baseline:unstructured_pruning] Loading Warmup SFT ckpt: {args.warmup_model}\n"
        f"  prune_ratio={args.prune_ratio:.2%}, scope={args.scope}",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.warmup_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.warmup_model,
        torch_dtype=torch.float32,
        trust_remote_code=True,
    )

    stats = apply_unstructured_pruning(model, args.prune_ratio, scope=args.scope)
    elapsed = time.time() - t0
    print(
        f"[baseline:unstructured_pruning] Done in {elapsed:.1f}s | "
        f"sparsity={stats['actual_sparsity']:.2%} | rel_l2_change={stats['rel_l2_change']:.4f}",
        flush=True,
    )

    save_hf_checkpoint(
        model,
        tokenizer,
        args.output_dir,
        {
            "method": "baseline_unstructured_pruning",
            "warmup_model": args.warmup_model,
            "prune_ratio": args.prune_ratio,
            "scope": args.scope,
            "stats": stats,
            "elapsed_sec": round(elapsed, 2),
        },
    )


if __name__ == "__main__":
    main()
