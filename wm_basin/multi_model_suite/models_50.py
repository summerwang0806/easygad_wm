"""Verified 50-model full-parameter student roster (Option 1: <= 3B across 5 families).

All 17 base checkpoints were verified HF=YES, vLLM=YES, Tokenizer=YES on the target
server environment (`torch=2.6.0+cu124`, `transformers=4.51.3`, `vllm=0.8.5`).

VRAM tiers for full-parameter fp32 master-weight AdamW (~16 bytes/param + activations):
  - `40g` tier (11 bases, <= 1.7B, ~10-31 GB peak VRAM): safe on A100-40GB & A100-80GB.
  - `80g` tier ( 6 bases, 2.6B-3.2B, ~46-56 GB peak VRAM): requires A100-80GB.

Waves (17 + 17 + 16 = 50 strictly independent full-parameter student models):
  - `wave1`: all 17 bases x seed 42   (11 in 40g, 6 in 80g)
  - `wave2`: all 17 bases x seed 123  (11 in 40g, 6 in 80g)
  - `wave3`: first 16 bases x seed 2026 (11 in 40g, 5 in 80g; omits pythia-2.8b)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BaseModelSpec:
    model_id: str
    family: str
    params_b: float
    vram_tier: str  # "40g" or "80g"
    micro_batch_size: int
    vllm_gpu_mem_util: float = 0.35


@dataclass(frozen=True)
class StudentSlot:
    slot_idx: int
    wave: str
    base: BaseModelSpec
    seed: int

    @property
    def slot_id(self) -> str:
        safe = self.base.model_id.replace("/", "__").replace(" ", "_")
        return f"{safe}__s{self.seed}"


# Exact 17 verified <= 3B modern causal LLMs from /app/public_models
BASE_MODELS_17: list[BaseModelSpec] = [
    # --- 40g tier (11 models, <= 1.7B, safe on A100-40GB and A100-80GB) ---
    BaseModelSpec("Qwen2.5-0.5B", "Qwen2.5", 0.5, "40g", micro_batch_size=2, vllm_gpu_mem_util=0.35),
    BaseModelSpec("Qwen2.5-0.5B-Instruct", "Qwen2.5", 0.5, "40g", micro_batch_size=2, vllm_gpu_mem_util=0.35),
    BaseModelSpec("Qwen2.5-1.5B", "Qwen2.5", 1.5, "40g", micro_batch_size=1, vllm_gpu_mem_util=0.35),
    BaseModelSpec("Qwen2.5-1.5B-Instruct", "Qwen2.5", 1.5, "40g", micro_batch_size=1, vllm_gpu_mem_util=0.35),
    BaseModelSpec("Qwen3-0.6B-Base", "Qwen3", 0.6, "40g", micro_batch_size=2, vllm_gpu_mem_util=0.35),
    BaseModelSpec("Qwen3-0.6B", "Qwen3", 0.6, "40g", micro_batch_size=2, vllm_gpu_mem_util=0.35),
    BaseModelSpec("Qwen3-1.7B-Base", "Qwen3", 1.7, "40g", micro_batch_size=1, vllm_gpu_mem_util=0.35),
    BaseModelSpec("Qwen3-1.7B", "Qwen3", 1.7, "40g", micro_batch_size=1, vllm_gpu_mem_util=0.35),
    BaseModelSpec("Llama-3.2-1B", "Llama", 1.2, "40g", micro_batch_size=2, vllm_gpu_mem_util=0.35),
    BaseModelSpec("Llama-3.2-1B-Instruct", "Llama", 1.2, "40g", micro_batch_size=2, vllm_gpu_mem_util=0.35),
    BaseModelSpec("TinyLlama-1.1B-Chat-v1.0", "Llama", 1.1, "40g", micro_batch_size=2, vllm_gpu_mem_util=0.35),
    # --- 80g tier (6 models, 2.6B-3.2B, requires A100-80GB for fp32 full-param) ---
    BaseModelSpec("Qwen2.5-3B", "Qwen2.5", 3.1, "80g", micro_batch_size=1, vllm_gpu_mem_util=0.40),
    BaseModelSpec("Qwen2.5-3B-Instruct", "Qwen2.5", 3.1, "80g", micro_batch_size=1, vllm_gpu_mem_util=0.40),
    BaseModelSpec("Llama-3.2-3B", "Llama", 3.2, "80g", micro_batch_size=1, vllm_gpu_mem_util=0.40),
    BaseModelSpec("Llama-3.2-3B-Instruct", "Llama", 3.2, "80g", micro_batch_size=1, vllm_gpu_mem_util=0.40),
    BaseModelSpec("gemma-2-2b", "Gemma-2", 2.6, "80g", micro_batch_size=1, vllm_gpu_mem_util=0.40),
    BaseModelSpec("pythia-2.8b", "Pythia", 2.8, "80g", micro_batch_size=1, vllm_gpu_mem_util=0.40),
]

WAVE_SEEDS: list[tuple[str, int, int]] = [
    ("wave1", 42, 17),
    ("wave2", 123, 17),
    ("wave3", 2026, 16),  # omits pythia-2.8b on 3rd seed -> exact total 50 models
]


def build_roster_50() -> list[StudentSlot]:
    """Return the exact 50 independent student slots in deterministic wave order."""
    slots: list[StudentSlot] = []
    idx = 0
    for wave_name, seed, count in WAVE_SEEDS:
        for base in BASE_MODELS_17[:count]:
            slots.append(StudentSlot(slot_idx=idx, wave=wave_name, base=base, seed=seed))
            idx += 1
    assert len(slots) == 50, f"Expected 50 slots, got {len(slots)}"
    return slots


def filter_roster(
    wave: str = "all",
    vram_tier: str = "all",
    shard_id: int = 0,
    num_shards: int = 1,
) -> list[StudentSlot]:
    """Filter the 50-model roster by wave, VRAM tier, and optional GPU shard."""
    slots = build_roster_50()
    if wave != "all":
        valid_waves = {w.strip() for w in wave.split(",") if w.strip()}
        slots = [s for s in slots if s.wave in valid_waves]
    if vram_tier != "all":
        slots = [s for s in slots if s.base.vram_tier == vram_tier]
    if num_shards > 1:
        slots = [s for i, s in enumerate(slots) if (i % num_shards) == shard_id]
    return slots


# Unified pure-PyTorch fp32 global-token-mean SFT methods (T=1.0, bsz=8, lr=1e-6, 1 epoch)
METHOD_REGISTRY: dict[str, dict[str, Any]] = {
    "base": {
        "label": "Base (Undistilled)",
        "is_negative": True,
        "no_train": True,
        "unique_bases_only": True,
        "trainer": None,
        "train_file": None,
        "extra_args": [],
    },
    "clean": {
        "label": "Clean-SFT (Negative Control)",
        "is_negative": True,
        "trainer": "warmup_debias/01_vanilla_sft_ctrl/train.py",
        "train_file": "data/dolly15k_qwen2_5_14b_clean_train.parquet",
        "extra_args": ["--loss-agg", "global_token_mean", "--label-smoothing", "0.0"],
        "reuse_05b_s42": "checkpoints/unified_sft/sft_u_clean_s42/hf_model",
    },
    "vanilla": {
        "label": "Vanilla / SeqKD SFT (Unmitigated)",
        "is_negative": False,
        "trainer": "warmup_debias/01_vanilla_sft_ctrl/train.py",
        "train_file": "data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet",
        "extra_args": ["--loss-agg", "global_token_mean", "--label-smoothing", "0.0"],
        "reuse_05b_s42": "checkpoints/unified_sft/sft_u_vanilla_s42/hf_model",
    },
    "up": {
        "label": "UP (DIPPER Paraphrase)",
        "is_negative": False,
        "trainer": "warmup_debias/01_vanilla_sft_ctrl/train.py",
        "train_file": "data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_up_dipper_newtrain.parquet",
        "extra_args": ["--loss-agg", "global_token_mean", "--label-smoothing", "0.0"],
        "reuse_05b_s42": "checkpoints/unified_sft/sft_u_up_dipper_s42/hf_model",
    },
    "tp": {
        "label": "TP (Targeted Paraphrase)",
        "is_negative": False,
        "trainer": "warmup_debias/01_vanilla_sft_ctrl/train.py",
        "train_file": "data/tp_warmup_dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_student_newtrain_strength2.5.parquet",
        "extra_args": ["--loss-agg", "global_token_mean", "--label-smoothing", "0.0"],
        "reuse_05b_s42": "checkpoints/unified_sft/sft_u_tp_s42/hf_model",
    },
    "b4": {
        "label": "B4 (NAACL 2025)",
        "is_negative": False,
        "trainer": "warmup_debias/01_vanilla_sft_ctrl/train.py",
        "train_file": "data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_b4_a1.0_train.parquet",
        "extra_args": ["--loss-agg", "global_token_mean", "--label-smoothing", "0.0"],
    },
    "sira": {
        "label": "SIRA (ICML 2025)",
        "is_negative": False,
        "trainer": "warmup_debias/01_vanilla_sft_ctrl/train.py",
        "train_file": "data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_sira_p25_train.parquet",
        "extra_args": ["--loss-agg", "global_token_mean", "--label-smoothing", "0.0"],
    },
    "ls": {
        "label": "Label Smoothing (eps=0.1)",
        "is_negative": False,
        "trainer": "warmup_debias/01_vanilla_sft_ctrl/train.py",
        "train_file": "data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet",
        "extra_args": ["--loss-agg", "global_token_mean", "--label-smoothing", "0.1"],
        "reuse_05b_s42": "checkpoints/unified_sft/sft_u_ls01_s42/hf_model",
    },
    "prune10": {
        "label": "Unstructured Pruning (10%)",
        "is_negative": False,
        "posthoc_of": "vanilla",
        "posthoc_kind": "prune",
        "prune_ratio": 0.1,
        "trainer": "baselines/unstructured_pruning/prune.py",
        "train_file": "data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet",
        "extra_args": [],
        "reuse_05b_s42": "checkpoints/unified_sft/sft_u_prune10_s42/hf_model",
    },
    "prune20": {
        "label": "Unstructured Pruning (20%)",
        "is_negative": False,
        "posthoc_of": "vanilla",
        "posthoc_kind": "prune",
        "prune_ratio": 0.2,
        "trainer": "baselines/unstructured_pruning/prune.py",
        "train_file": "data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet",
        "extra_args": [],
        "reuse_05b_s42": "checkpoints/unified_sft/sft_u_prune20_s42/hf_model",
    },
    "npo": {
        "label": "NPO (COLM 2024)",
        "is_negative": False,
        "posthoc_of": "vanilla",
        "posthoc_kind": "npo",
        "trainer": "baselines/npo/train.py",
        "train_file": "data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet",
        "extra_args": ["--max-steps", "200", "--beta", "0.1", "--lr", "1e-6"],
        "reuse_05b_s42": "checkpoints/unified_sft/sft_u_npo_s42/hf_model",
    },
    "matched": {
        "label": "Ours-Matched (M1, B=8, K=1)",
        "is_negative": False,
        "trainer": "warmup_debias/11_matched_distillation/train.py",
        "train_file": "data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet",
        "extra_args": ["--stop-weight", "1.0", "--num-partners", "1"],
        "reuse_05b_s42": "checkpoints/warmup_debias_matched/wd_11_matched_b8_k1_s42/hf_model",
    },
    "matched_m2_b8": {
        "label": "Ours-Matched + M2 (B=8, P=128, K=1)",
        "is_negative": False,
        "trainer": "warmup_debias/11_matched_distillation/train.py",
        "train_file": "data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet",
        "extra_args": ["--stop-weight", "1.0", "--num-partners", "1", "--match-pool-size", "128"],
        "reuse_05b_s42": "checkpoints/warmup_debias_matched/wd_11_matched_b8_k1_pool128_s42/hf_model",
    },
    "matched_m2": {
        "label": "Ours-Matched + M2 (B=16, P=256, K=4)",
        "is_negative": False,
        "batch_size_override": 16,
        "trainer": "warmup_debias/11_matched_distillation/train.py",
        "train_file": "data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet",
        "extra_args": ["--stop-weight", "1.0", "--num-partners", "4", "--match-pool-size", "256"],
        "reuse_05b_s42": "checkpoints/warmup_debias_matched/wd_11_matched_b16_k4_pool256_s42/hf_model",
    },
    "matched_rb": {
        "label": "Ours-Matched + M2 + M3 (RB-Graph, B=16, P=256, K=4)",
        "is_negative": False,
        "batch_size_override": 16,
        "lr_override": 1.5e-6,
        "trainer": "warmup_debias/11_matched_distillation/train.py",
        "train_file": "data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet",
        "extra_args": [
            "--stop-weight", "1.0",
            "--num-partners", "4",
            "--match-pool-size", "256",
            "--match-pool-policy", "gain",
            "--pair-dedupe", "rb_cross",
        ],
        "reuse_05b_s42": "checkpoints/m3_rb/v1/RB_cross_n1_s42_dolly/hf_model",
    },
    "randctrl": {
        "label": "Ablation: Matched-RandCtrl",
        "is_negative": False,
        "trainer": "warmup_debias/11_matched_distillation/train.py",
        "train_file": "data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet",
        "extra_args": ["--stop-weight", "1.0", "--num-partners", "1", "--random-control"],
        "reuse_05b_s42": "checkpoints/warmup_debias_matched/wd_11_matched_b8_k1_randctrl_s42/hf_model",
    },
}
