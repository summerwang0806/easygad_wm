"""Shared training utilities: path resolution, seeding, loss helpers, checkpoint saving."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_BASE_MODEL_CANDIDATES = [
    "/app/public_models/Qwen2.5-0.5B",
    "/shared/public_models/Qwen2.5-0.5B",
]

DEFAULT_TRAIN_DATA = REPO_ROOT / "data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet"


def resolve_base_model(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    for cand in DEFAULT_BASE_MODEL_CANDIDATES:
        if Path(cand).exists():
            return cand
    return DEFAULT_BASE_MODEL_CANDIDATES[0]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def add_common_train_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--model-path", type=str, default=None, help="Base student HF model path")
    parser.add_argument("--train-file", type=str, default=str(DEFAULT_TRAIN_DATA), help="Watermarked training parquet")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to save HF checkpoint & metrics")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8, help="Effective global batch size (matches EasyGAD=8)")
    parser.add_argument("--micro-batch-size", type=int, default=2, help="Per-step micro batch size")
    parser.add_argument("--lr", type=float, default=1e-6, help="Learning rate (matches EasyGAD LR_warmup=1e-6)")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=0.2, help="Grad clip norm (matches EasyGAD=0.2)")
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--lr-schedule", choices=["constant", "cosine"], default="constant", help="LR schedule (EasyGAD uses constant)")
    parser.add_argument("--max-prompt-len", type=int, default=1024)
    parser.add_argument("--max-response-len", type=int, default=1024)
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap for smoke testing")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional max optimizer steps for smoke testing")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grad-checkpointing", action="store_true", default=True)
    return parser


def load_model_and_tokenizer(
    model_path: str,
    grad_checkpointing: bool = True,
    device: str = "cuda",
) -> tuple[Any, Any]:
    """Load model in fp32 master weights (matching verl FSDP) to prevent bf16 underflow at lr=1e-6."""
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float32,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    if grad_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model.to(device)
    return model, tokenizer


def count_valid_causal_tokens(labels: torch.Tensor) -> int:
    """Count non-(-100) next-token prediction targets in shifted causal labels."""
    return int((labels[:, 1:] != -100).sum().item())


def compute_causal_ce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Standard shifted next-token cross-entropy over non-(-100) positions."""
    shift_logits = logits[:, :-1, :].float().contiguous()
    shift_labels = labels[:, 1:].contiguous()
    loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction=reduction,
        label_smoothing=float(label_smoothing),
    )
    return loss


def build_cosine_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    schedule: str = "constant",
) -> float:
    if total_steps <= 0:
        return base_lr
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    if schedule == "constant":
        return base_lr
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return base_lr * 0.5 * (1.0 + float(np.cos(np.pi * progress)))


def save_hf_checkpoint(
    model: Any,
    tokenizer: Any,
    output_dir: str | Path,
    metadata: dict[str, Any],
) -> Path:
    out = Path(output_dir)
    hf_dir = out / "hf_model"
    hf_dir.mkdir(parents=True, exist_ok=True)
    # Save compact bf16 weights for fast vLLM / wm_basin loading
    model.to(torch.bfloat16)
    model.save_pretrained(str(hf_dir))
    tokenizer.save_pretrained(str(hf_dir))
    meta_path = out / "train_summary.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"[Saved] HF checkpoint -> {hf_dir}", flush=True)
    return hf_dir


def format_eta(start_time: float, step: int, total_steps: int) -> str:
    if step <= 0:
        return "?"
    elapsed = time.time() - start_time
    rem = elapsed * (total_steps - step) / step
    return f"{rem / 60:.1f}m"
