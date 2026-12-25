"""Keep v1 optimizers/evaluators but separate experiments and checkpoint validation."""
from __future__ import annotations

import math
from pathlib import Path

from diagnostics.m3_auto.jobs import Jobs, base_train_args, model_present, read
from .plan import Cell


def train_args(cell: Cell, domain: str, student: str, ckpt: Path) -> dict:
    args = base_train_args(cell.n, 42, domain, student, ckpt)
    m = cell.method
    args.update(match_pool_policy="gain" if m.gain else "overlap",
                pair_dedupe="collapse" if m.collapse else "none",
                pair_degree_norm="none", pair_prefix_balance="none",
                unm_mode=m.local, unm_weight=1.0, unm_policy="fixed",
                m3_weight=0.0, unmatched_ce_weight=0.0, prompt_swap_weight=0.0)
    return args


def check_train(ckpt: Path, args: dict) -> dict:
    s = read(ckpt / "train_summary.json")
    if not model_present(ckpt / "hf_model") or s["steps"] <= 0 or not math.isfinite(s["mean_grad_norm"]):
        raise ValueError(f"Incomplete training in {ckpt}")
    for k, v in args.items():
        if s["args"][k] != v:
            raise ValueError(f"Training argument {k} differs for {ckpt}")
    if any(s["args"].get(k) for k in ("max_steps", "max_samples", "random_control",
                                      "exclude_first_token", "only_prompt_swap")):
        raise ValueError("Wrong training protocol")
    local = args["unm_mode"] != "none"
    u = s["overall_positions"] - s["overall_sampled_locations"]
    if (s["unm_bank_meta"] or s["overall_unm_pnce_positions"] or s["overall_unm_ent_positions"]
            or s["overall_unm_kl_positions"] != (u if local else 0)):
        raise ValueError("Unexpected supervision outside structural U")
    if local and not (u > 0 and 0 < s["local_u"]["mean_confidence"] <= 1
                      and math.isfinite(s["local_u"]["mean_loss"])):
        raise ValueError("Missing or invalid local U diagnostics")
    if args["pair_dedupe"] == "collapse" and s["overall_duplicate_pairs_removed"] <= 0:
        raise ValueError("No duplicates collapsed on the full training set")
    keys = ("steps", "elapsed_sec", "mean_grad_norm", "grad_clip_rate", "overall_coverage_rate",
            "overall_positions", "overall_sampled_locations", "overall_duplicate_pairs_removed",
            "overall_max_node_degree", "overall_total_pairs", "overall_unm_kl_positions")
    return dict({k: s[k] for k in keys}, local_u=s.get("local_u"), args=args)


class ABJobs(Jobs):
    training_args = staticmethod(train_args)
    validate_training = staticmethod(check_train)

    def __init__(self, run_id: str, student: str, teacher: str, total_gb: float):
        super().__init__(run_id, student, teacher, total_gb, reuse=False)
        self.out = Path("diagnostics/results/m3_ab") / run_id
        self.ckpt = Path("checkpoints/m3_ab") / run_id
        # Same prompts, lengths and scoring as v1. Keep a margin outside vLLM.
        self.util = f"{12 / total_gb:.5f}"
        self.eval_gb = 16.0

    def admission(self, cell, domain):
        ckpt = self.ckpt / cell.job(domain)
        if (ckpt / "train_summary.json").is_file():
            try:
                check_train(ckpt, train_args(cell, domain, self.student, ckpt))
                return self.eval_gb
            except (OSError, KeyError, ValueError, TypeError):
                pass
        return self.train_gb
