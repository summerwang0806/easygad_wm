#!/usr/bin/env python3
"""E0b Diagnostic: Synthetic KGW Normalization Residual R & Real-Data Prompt-Swap Saturation.

Part 1 (Pure CPU, ~2s):
  Constructs a controlled synthetic conditional language model with prompt-dependent clean
  distributions and 1-gram KGW watermark bias (gamma=0.5, delta in {2, 3, 5}). Measures:
    - Exact numerator bias cancellation error (must be 0.0 for all L)
    - Target-side normalization residual |R| (both summed and length-normalized)
    - Relative residual ratio |R| / |D_clean| across L in {1, 4, 8, 16, 32, 64}
    - Signed green-bias correlation of R

Part 2 (Optional GPU/CPU with base model, ~1-2 min):
  Evaluates the base student (e.g. Qwen2.5-0.5B) on 200 real Dolly training examples to measure:
    - Final-prompt-token boundary match / skip rate
    - Initial D_sum (unnormalized) vs D_mean (length-normalized) distributions for L=32 & L=full
    - Non-saturation rate mean(sigmoid(-beta * D)) and saturation rate P(sigmoid < 0.01)
      for beta in {0.5, 1.0, 2.0}, guiding beta selection before training.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_loss_module() -> Any:
    loss_path = Path(__file__).resolve().parent / "loss.py"
    spec = importlib.util.spec_from_file_location("matched_distill_loss_e0b", loss_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * q
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (s[hi] - s[lo]) * (idx - lo))


def run_synthetic_residual_study(
    *,
    vocab_size: int = 256,
    num_prompts: int = 32,
    num_pairs: int = 200,
    gamma: float = 0.5,
    deltas: tuple[float, ...] = (2.0, 3.0, 5.0),
    lengths: tuple[int, ...] = (1, 4, 8, 16, 32, 64),
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Measure exact numerator cancellation and target-side normalization residual R under KGW."""
    gen = torch.Generator().manual_seed(seed)
    max_L = max(lengths)

    # Clean model logits: z_clean(v | q, prev) = base_bigram[prev, v] + prompt_topic[q, v]
    # Base bigram is shared across prompts; prompt_topic encodes prompt-dependent task knowledge.
    base_bigram = torch.randn(vocab_size, vocab_size, generator=gen, dtype=torch.float64) * 1.2
    prompt_topic = torch.randn(num_prompts, vocab_size, generator=gen, dtype=torch.float64) * 1.1
    # Shared assistant boundary token = 0
    boundary_tok = 0

    # Fixed 1-gram KGW green mask: for each prev, exactly floor(gamma * V) green tokens.
    n_green = int(round(gamma * vocab_size))
    green_mask = torch.zeros(vocab_size, vocab_size, dtype=torch.float64)
    for prev in range(vocab_size):
        perm = torch.randperm(vocab_size, generator=gen)
        green_mask[prev, perm[:n_green]] = 1.0

    results: list[dict[str, Any]] = []
    for delta in deltas:
        bias_table = delta * green_mask  # [V, V]

        # Sample watermarked responses of length max_L for each prompt
        prompt_indices = torch.randint(0, num_prompts, (num_pairs * 2,), generator=gen).tolist()
        # Ensure pairs have distinct prompts
        pairs_q: list[tuple[int, int]] = []
        for k in range(num_pairs):
            qi = prompt_indices[2 * k]
            qj = prompt_indices[2 * k + 1]
            if qi == qj:
                qj = (qj + 1) % num_prompts
            pairs_q.append((qi, qj))

        # Pre-generate watermarked responses r_i (from q_i) and r_j (from q_j)
        def sample_wm_response(q: int) -> list[int]:
            prev = boundary_tok
            seq: list[int] = []
            for _ in range(max_L):
                z = base_bigram[prev] + prompt_topic[q] + bias_table[prev]
                probs = F.softmax(z, dim=-1)
                tok = int(torch.multinomial(probs, num_samples=1, generator=gen).item())
                seq.append(tok)
                prev = tok
            return seq

        pair_resps = [(sample_wm_response(qi), sample_wm_response(qj)) for qi, qj in pairs_q]

        for L in lengths:
            max_num_err = 0.0
            abs_R_mean_list: list[float] = []
            abs_D_clean_mean_list: list[float] = []
            abs_R_sum_list: list[float] = []
            signed_R_mean_list: list[float] = []
            green_frac_list: list[float] = []

            for (qi, qj), (ri_full, rj_full) in zip(pairs_q, pair_resps):
                ri = ri_full[:L]
                rj = rj_full[:L]

                def seq_stats(q: int, r: list[int]) -> tuple[float, float, float, float]:
                    """Return (clean_logp_sum, wm_logp_sum, bias_num_sum, logM_sum)."""
                    prev = boundary_tok
                    clean_lp = 0.0
                    wm_lp = 0.0
                    b_sum = 0.0
                    logm_sum = 0.0
                    for tok in r:
                        zc = base_bigram[prev] + prompt_topic[q]
                        zw = zc + bias_table[prev]
                        lse_c = float(torch.logsumexp(zc, dim=-1).item())
                        lse_w = float(torch.logsumexp(zw, dim=-1).item())
                        clean_lp += float(zc[tok].item()) - lse_c
                        wm_lp += float(zw[tok].item()) - lse_w
                        b_sum += float(bias_table[prev, tok].item())
                        # log M(c) = log Z_wm(c) - log Z_clean(c)
                        logm_sum += lse_w - lse_c
                        prev = tok
                    return clean_lp, wm_lp, b_sum, logm_sum

                c_ii, w_ii, b_ii, m_ii = seq_stats(qi, ri)
                c_ji, w_ji, b_ji, m_ji = seq_stats(qj, ri)
                c_jj, w_jj, b_jj, m_jj = seq_stats(qj, rj)
                c_ij, w_ij, b_ij, m_ij = seq_stats(qi, rj)

                # Exact numerator cancellation check: (b_ii - b_ji) + (b_jj - b_ij) == 0
                num_err = abs((b_ii - b_ji) + (b_jj - b_ij))
                if num_err > max_num_err:
                    max_num_err = num_err

                d_clean_sum = (c_ii - c_ji) + (c_jj - c_ij)
                d_wm_sum = (w_ii - w_ji) + (w_jj - w_ij)
                # Note: d_wm_sum - d_clean_sum == -((m_ii - m_ji) + (m_jj - m_ij))
                r_sum = d_wm_sum - d_clean_sum
                r_mean = r_sum / float(L)
                d_clean_mean = d_clean_sum / float(L)

                abs_R_sum_list.append(abs(r_sum))
                abs_R_mean_list.append(abs(r_mean))
                abs_D_clean_mean_list.append(abs(d_clean_mean))
                signed_R_mean_list.append(r_mean)
                green_frac_list.append((b_ii + b_jj) / (2.0 * L * delta))

            mean_abs_R = sum(abs_R_mean_list) / len(abs_R_mean_list)
            mean_abs_D = sum(abs_D_clean_mean_list) / len(abs_D_clean_mean_list)
            mean_signed_R = sum(signed_R_mean_list) / len(signed_R_mean_list)
            ratio = mean_abs_R / max(1e-12, mean_abs_D)
            results.append(
                {
                    "delta": float(delta),
                    "L": int(L),
                    "max_numerator_bias_err": max_num_err,
                    "mean_abs_D_clean_per_tok": mean_abs_D,
                    "mean_abs_R_per_tok": mean_abs_R,
                    "mean_abs_R_sum": sum(abs_R_sum_list) / len(abs_R_sum_list),
                    "mean_signed_R_per_tok": mean_signed_R,
                    "rel_residual_ratio": ratio,
                    "sampled_green_rate": sum(green_frac_list) / len(green_frac_list),
                }
            )
    return results


def run_real_data_saturation_study(
    *,
    model_path: str,
    train_file: str,
    num_samples: int = 200,
    batch_size: int = 8,
    micro_batch_size: int = 2,
    short_len: int = 32,
    betas: tuple[float, ...] = (0.5, 1.0, 2.0),
    seed: int = 42,
) -> dict[str, Any]:
    """Measure initial Prompt-Swap margin D and saturation rate on real Dolly samples."""
    from torch.utils.data import DataLoader
    from warmup_debias.common.data import WarmupSFTDataset, make_collate_fn
    from warmup_debias.common.train_utils import load_model_and_tokenizer, resolve_base_model, set_seed

    loss_mod = _load_loss_module()
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    resolved_path = resolve_base_model(model_path)
    model, tokenizer = load_model_and_tokenizer(resolved_path, grad_checkpointing=False, device=device)
    model.eval()

    eos_id = int(tokenizer.eos_token_id)
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else eos_id
    ds = WarmupSFTDataset(train_file, tokenizer, max_samples=num_samples)
    dl_gen = torch.Generator().manual_seed(seed)
    sampler = torch.utils.data.RandomSampler(ds, generator=dl_gen)
    batch_sampler = torch.utils.data.BatchSampler(sampler, batch_size, drop_last=True)
    loader = DataLoader(
        ds,
        batch_sampler=batch_sampler,
        collate_fn=make_collate_fn(pad_id),
        num_workers=0,
    )

    def forward_fn(mb_ids: torch.Tensor, mb_mask: torch.Tensor) -> torch.Tensor:
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
        with torch.no_grad(), amp_ctx:
            return model(input_ids=mb_ids, attention_mask=mb_mask).logits

    summary: dict[str, Any] = {
        "model_path": resolved_path,
        "train_file": str(train_file),
        "num_samples": len(ds),
        "device": device,
        "configs": {},
    }

    for label, max_len in ((f"L={short_len}", short_len), ("L=full", 0)):
        rng = random.Random(seed + 20_011)
        d_mean_list: list[float] = []
        d_sum_list: list[float] = []
        pos_nll_list: list[float] = []
        neg_nll_list: list[float] = []
        total_ex = 0
        skipped_ex = 0

        for batch in loader:
            c_ids = batch["cond_input_ids"]
            c_mask = batch["cond_attention_mask"]
            c_lbl = batch["cond_labels"]
            plan = loss_mod.build_prompt_swap_plan(
                c_ids, c_mask, c_lbl, max_resp_len=max_len, require_boundary_match=True, rng=rng
            )
            total_ex += plan.total_examples
            skipped_ex += plan.skipped_examples

            for i, j in plan.pairs:
                q_i, r_i = plan.prompt_ids[i], plan.resp_ids[i]
                q_j, r_j = plan.prompt_ids[j], plan.resp_ids[j]
                l_ii, l_jj, l_ji, l_ij = loss_mod._eval_seq_mean_logprobs_chunked(
                    forward_fn,
                    [q_i, q_j, q_j, q_i],
                    [r_i, r_j, r_i, r_j],
                    pad_id,
                    micro_batch_size,
                    device,
                )
                l_ii_v = float(l_ii.item())
                l_jj_v = float(l_jj.item())
                l_ji_v = float(l_ji.item())
                l_ij_v = float(l_ij.item())

                d_mean = (l_ii_v - l_ji_v) + (l_jj_v - l_ij_v)
                d_sum = (l_ii_v - l_ji_v) * len(r_i) + (l_jj_v - l_ij_v) * len(r_j)
                d_mean_list.append(d_mean)
                d_sum_list.append(d_sum)
                pos_nll_list.extend((-l_ii_v, -l_jj_v))
                neg_nll_list.extend((-l_ji_v, -l_ij_v))

        def _dist_stats(vals: list[float], beta: float) -> dict[str, float]:
            if not vals:
                return {"mean_D": 0.0, "p50_D": 0.0, "p90_D": 0.0, "mean_sig": 0.0, "sat_lt001_pct": 0.0}
            sigs = [float(torch.sigmoid(torch.tensor(-beta * v, dtype=torch.float64)).item()) for v in vals]
            sat = sum(1 for s in sigs if s < 0.01) / len(sigs) * 100.0
            return {
                "mean_D": sum(vals) / len(vals),
                "p50_D": _percentile(vals, 0.50),
                "p90_D": _percentile(vals, 0.90),
                "mean_sig": sum(sigs) / len(sigs),
                "sat_lt001_pct": sat,
            }

        cfg_entry: dict[str, Any] = {
            "num_pairs": len(d_mean_list),
            "boundary_skip_rate_pct": (skipped_ex / max(1, total_ex)) * 100.0,
            "mean_pos_nll": sum(pos_nll_list) / max(1, len(pos_nll_list)),
            "mean_neg_nll": sum(neg_nll_list) / max(1, len(neg_nll_list)),
            "unnormalized_sum_beta1": _dist_stats(d_sum_list, 1.0),
            "length_norm_by_beta": {f"beta={b}": _dist_stats(d_mean_list, b) for b in betas},
        }
        summary["configs"][label] = cfg_entry

    return summary


def render_markdown(synth_rows: list[dict[str, Any]], real_summary: dict[str, Any] | None) -> str:
    lines: list[str] = []
    lines.append("# Prompt-Swap E0b 前置诊断报告（残差 $R$ & 初始梯度饱和度）")
    lines.append("")
    lines.append(f"- Generated (UTC): `{datetime.now(timezone.utc).isoformat()}`")
    lines.append("")
    lines.append("## 1. 合成 KGW 1-gram 残差 $R$ 量化（纯 CPU）")
    lines.append("")
    lines.append("| $\\delta$ | $L$ | 分子抵消误差 | 绿词采样率 | $|D_{\\text{clean}}|$ / tok | $|R|$ / tok | $|R|$ 总和 | $\\mathbb{E}[R]$ / tok | $|R| / |D_{\\text{clean}}|$ |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in synth_rows:
        lines.append(
            f"| {r['delta']:.1f} | {r['L']} | `{r['max_numerator_bias_err']:.1e}` "
            f"| {r['sampled_green_rate']*100:.1f}% | {r['mean_abs_D_clean_per_tok']:.4f} "
            f"| {r['mean_abs_R_per_tok']:.4f} | {r['mean_abs_R_sum']:.4f} "
            f"| {r['mean_signed_R_per_tok']:+.4f} | {r['rel_residual_ratio']*100:.2f}% |"
        )
    lines.append("")

    if real_summary is not None:
        lines.append("## 2. 真实 Dolly 训练集初始饱和度检查（Base 学生）")
        lines.append("")
        lines.append(f"- Model: `{real_summary['model_path']}` | Samples: `{real_summary['num_samples']}` | Device: `{real_summary['device']}`")
        lines.append("")
        lines.append("| 配置 | 归一化方式 | $\\beta$ | 有效对数 | 边界跳过率 | Mean Pos NLL | Mean Neg NLL | Mean $D$ | p50 $D$ | p90 $D$ | Mean $\\sigma(-\\beta D)$ | 饱和率 ($\\sigma<0.01$) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for cfg_name, c in real_summary["configs"].items():
            u = c["unnormalized_sum_beta1"]
            lines.append(
                f"| {cfg_name} | Unnorm Sum | 1.0 | {c['num_pairs']} | {c['boundary_skip_rate_pct']:.2f}% "
                f"| {c['mean_pos_nll']:.3f} | {c['mean_neg_nll']:.3f} "
                f"| {u['mean_D']:+.2f} | {u['p50_D']:+.2f} | {u['p90_D']:+.2f} "
                f"| {u['mean_sig']:.4f} | {u['sat_lt001_pct']:.1f}% |"
            )
            for b_key, s in c["length_norm_by_beta"].items():
                b_val = b_key.split("=")[1]
                lines.append(
                    f"| {cfg_name} | **Len-Norm Mean** | {b_val} | {c['num_pairs']} | {c['boundary_skip_rate_pct']:.2f}% "
                    f"| {c['mean_pos_nll']:.3f} | {c['mean_neg_nll']:.3f} "
                    f"| {s['mean_D']:+.3f} | {s['p50_D']:+.3f} | {s['p90_D']:+.3f} "
                    f"| **{s['mean_sig']:.4f}** | **{s['sat_lt001_pct']:.1f}%** |"
                )
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true", help="Run only Part 1 (synthetic residual study)")
    parser.add_argument("--model-path", type=str, default=None, help="Base student model path for Part 2")
    parser.add_argument(
        "--train-file",
        type=str,
        default=str(REPO_ROOT / "data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet"),
    )
    parser.add_argument("--num-samples", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--short-len", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "diagnostics/results/matched_distillation/prompt_swap",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("[E0b] Running Part 1: synthetic KGW normalization residual study (CPU)...", flush=True)
    synth_rows = run_synthetic_residual_study(seed=args.seed)
    for r in synth_rows:
        assert r["max_numerator_bias_err"] < 1e-12, f"Numerator bias did not cancel: {r}"

    real_summary: dict[str, Any] | None = None
    if not args.cpu_only:
        print(f"[E0b] Running Part 2: real-data saturation study on {args.num_samples} samples...", flush=True)
        real_summary = run_real_data_saturation_study(
            model_path=args.model_path,
            train_file=args.train_file,
            num_samples=args.num_samples,
            batch_size=args.batch_size,
            micro_batch_size=args.micro_batch_size,
            short_len=args.short_len,
            seed=args.seed,
        )

    md_text = render_markdown(synth_rows, real_summary)
    out_md = args.out_dir / "PROMPT_SWAP_E0B_DIAG.md"
    out_json = args.out_dir / "prompt_swap_e0b_diag.json"
    out_md.write_text(md_text, encoding="utf-8")
    out_json.write_text(
        json.dumps({"synthetic_residual": synth_rows, "real_saturation": real_summary}, indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    print(md_text, flush=True)
    print(f"[E0b] Wrote {out_md}", flush=True)


if __name__ == "__main__":
    main()
