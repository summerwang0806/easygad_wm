#!/usr/bin/env python3
"""Experiment H1 (Mechanism Diagnostic): Gradient projection along Delta_wm & Delta_task by stratum.

Measures the exact descent-step alignment -<grad L_SFT(theta_0; B), u_wm> and
-<grad L_SFT(theta_0; B), u_task> across mini-batches from each retention stratum
(Low / Mid / High, plus optional Clean-UP control).

Positive -<g, u_wm> means standard SFT gradient descent on that stratum pushes weights
INTO the watermark basin. If H1 holds, -<g, u_wm> should increase monotonically from Low -> Mid -> High.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from diagnostics.common.metrics import aggregate_scalar, write_json_atomic
from warmup_debias.common.data import WarmupSFTDataset, make_collate_fn
from warmup_debias.common.train_utils import compute_causal_ce_loss, load_model_and_tokenizer, set_seed


def _load_mod11() -> Any:
    spec = importlib.util.spec_from_file_location("wm_basin_plot11", REPO_ROOT / "wm_basin/11_plot_watermark_basins.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--strata",
        nargs="+",
        required=True,
        help="Pairs of name=parquet_path (e.g. low=... mid=... high=... clean_up=...)",
    )
    p.add_argument("--eval-model", type=str, default=None, help="Checkpoint where gradients are evaluated (default: Base 0.5B)")
    p.add_argument("--ref-model-name", type=str, default="wd_d3f_01_vanilla", help="Homologous watermarked origin for u_wm")
    p.add_argument("--ref-model-path", type=str, default=None)
    p.add_argument("--task-ctrl-name", type=str, default="clean_warmup_control", help="Homologous clean control for u_task")
    p.add_argument("--task-ctrl-path", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-batches", type=int, default=64, help="Mini-batches evaluated per stratum (default: 64)")
    p.add_argument("--max-prompt-len", type=int, default=1024)
    p.add_argument("--max-response-len", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "diagnostics/results/exp_h1")
    args = p.parse_args(argv)

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mod11 = _load_mod11()
    reg = mod11.DEFAULT_MODELS

    base_path = mod11.resolve_checkpoint_path(reg["base_qwen25_05b"]["path"])
    eval_path = mod11.resolve_checkpoint_path(args.eval_model or base_path)
    ref_path = mod11.resolve_checkpoint_path(args.ref_model_path or reg[args.ref_model_name]["path"])
    ctrl_path = mod11.resolve_checkpoint_path(args.task_ctrl_path or reg[args.task_ctrl_name]["path"])

    print(
        f"[h1_grad_diag] Building homologous axes: ref={args.ref_model_name}, task_ctrl={args.task_ctrl_name}",
        flush=True,
    )
    base_sd = mod11.load_cpu_state_fp32(base_path)
    ctrl_sd = mod11.load_cpu_state_fp32(ctrl_path)
    ref_sd = mod11.load_cpu_state_fp32(ref_path)
    param_keys = sorted(base_sd.keys())
    u_wm, u_task, axes_meta = mod11.build_orthogonal_axes(base_sd, ctrl_sd, ref_sd, param_keys)
    del base_sd, ctrl_sd, ref_sd
    gc.collect()

    model, tokenizer = load_model_and_tokenizer(eval_path, grad_checkpointing=True, device=device)
    model.eval()
    name_to_param = dict(model.named_parameters())
    # Keep unit axes on GPU in bfloat16 (~1.9 GB total) so inner products run in ~2ms instead of CPU copy
    axis_dtype = torch.bfloat16 if device == "cuda" else torch.float32
    u_wm_dev = {k: u_wm[k].to(device=device, dtype=axis_dtype) for k in param_keys}
    u_task_dev = {k: u_task[k].to(device=device, dtype=axis_dtype) for k in param_keys}
    del u_wm, u_task
    gc.collect()

    results: list[dict[str, Any]] = []
    for spec in args.strata:
        if "=" not in spec:
            raise ValueError(f"Expected name=parquet_path in --strata, got: {spec}")
        sname, pq_str = spec.split("=", 1)
        set_seed(args.seed)
        ds = WarmupSFTDataset(
            pq_str,
            tokenizer,
            max_prompt_len=args.max_prompt_len,
            max_response_len=args.max_response_len,
            max_samples=args.batch_size * args.num_batches,
        )
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=True,
            collate_fn=make_collate_fn(tokenizer.pad_token_id),
        )

        push_wm_list: list[float] = []
        push_task_list: list[float] = []
        cos_wm_list: list[float] = []
        cos_task_list: list[float] = []
        gnorm_list: list[float] = []
        t0 = time.time()

        for b_idx, batch in enumerate(loader):
            if b_idx >= args.num_batches:
                break
            model.zero_grad(set_to_none=True)
            c_ids = batch["cond_input_ids"].to(device, non_blocking=True)
            c_mask = batch["cond_attention_mask"].to(device, non_blocking=True)
            c_lbl = batch["cond_labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                out = model(input_ids=c_ids, attention_mask=c_mask)
                loss = compute_causal_ce_loss(out.logits, c_lbl)
            loss.backward()

            dot_wm = 0.0
            dot_task = 0.0
            sq_norm = 0.0
            with torch.no_grad():
                for k in param_keys:
                    g = name_to_param[k].grad
                    if g is None:
                        continue
                    gf = g.detach().float()
                    sq_norm += float(torch.sum(gf * gf).item())
                    # Descent direction is -g
                    dot_wm -= float(torch.sum(gf * u_wm_dev[k].float()).item())
                    dot_task -= float(torch.sum(gf * u_task_dev[k].float()).item())

            gnorm = math.sqrt(max(sq_norm, 1e-24))
            push_wm_list.append(dot_wm)
            push_task_list.append(dot_task)
            cos_wm_list.append(dot_wm / gnorm)
            cos_task_list.append(dot_task / gnorm)
            gnorm_list.append(gnorm)
            if (b_idx + 1) % 32 == 0 or (b_idx + 1) == args.num_batches:
                print(f"  [{sname}] {b_idx + 1}/{args.num_batches} batches ({time.time() - t0:.1f}s)", flush=True)

        rec = {
            "stratum": sname,
            "parquet": pq_str,
            "num_batches": len(push_wm_list),
            "push_wm": aggregate_scalar(push_wm_list),
            "push_task": aggregate_scalar(push_task_list),
            "cos_wm": aggregate_scalar(cos_wm_list),
            "cos_task": aggregate_scalar(cos_task_list),
            "grad_norm": aggregate_scalar(gnorm_list),
            "elapsed_sec": round(time.time() - t0, 2),
        }
        results.append(rec)
        print(
            f"[h1_grad_diag] {sname:14s} ({rec['num_batches']} batches) | "
            f"-<g, u_wm>={rec['push_wm']['mean']:+.4f}±{rec['push_wm']['std']:.4f} | "
            f"cos_wm={rec['cos_wm']['mean']:+.5f} | cos_task={rec['cos_task']['mean']:+.5f}",
            flush=True,
        )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "eval_model": eval_path,
        "ref_origin": args.ref_model_name,
        "ref_origin_path": ref_path,
        "task_ctrl": args.task_ctrl_name,
        "task_ctrl_path": ctrl_path,
        "axes_meta": axes_meta,
        "batch_size": args.batch_size,
        "num_batches": args.num_batches,
        "seed": args.seed,
        "results": results,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.out_dir / "grad_projection_diag.json", payload)

    md = [
        "# Experiment H1: Gradient Projection Contribution Along $\\hat{\\Delta}_{\\text{wm}}$",
        "",
        f"- **Eval Point ($\\theta_0$)**: `{eval_path}`",
        f"- **Homologous Ref Origin**: `{args.ref_model_name}` | **Task Control**: `{args.task_ctrl_name}`",
        f"- **Mini-batches**: `{args.num_batches} x bsz={args.batch_size}` (seed={args.seed})",
        "",
        "| Stratum | Batches | $-\\langle g, u_{\\text{wm}}\\rangle$ (`mean±std`) | $\\cos(-g, u_{\\text{wm}})$ | $-\\langle g, u_{\\text{task}}\\rangle$ | $\\cos(-g, u_{\\text{task}})$ | $\\|g\\|_2$ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        pw, pt = r["push_wm"], r["push_task"]
        cw, ct, gn = r["cos_wm"], r["cos_task"], r["grad_norm"]
        md.append(
            f"| `{r['stratum']}` | {r['num_batches']} | `{pw['mean']:+.4f}±{pw['std']:.4f}` | "
            f"`{cw['mean']:+.5f}±{cw['std']:.5f}` | `{pt['mean']:+.4f}±{pt['std']:.4f}` | "
            f"`{ct['mean']:+.5f}±{ct['std']:.5f}` | `{gn['mean']:.2f}` |"
        )
    (args.out_dir / "grad_projection_diag.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[h1_grad_diag] Saved -> {args.out_dir / 'grad_projection_diag.md'}", flush=True)


if __name__ == "__main__":
    main()
