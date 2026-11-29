#!/usr/bin/env python3
"""Step 0 Prior Diagnostic: Directional Curvature & SAM Surrogate Gap along Watermark Axis.

Measures (without training any new model, ~3-5 min on 1 GPU):
  1. Using existing checkpoints:
       - theta_base : /app/public_models/Qwen2.5-0.5B
       - theta_ctrl : clean_gad_control
       - theta_wm   : kgw_delta6_warmup
     Constructs the exact Chang et al. Eq.(1) orthonormal axes:
       - u_task : normalized (theta_ctrl - theta_base)
       - u_wm   : normalized residual of (theta_wm - theta_base) orthogonal to u_task
       - u_rand : random unit vector orthogonal to both u_task and u_wm
  2. At theta_wm, evaluates directional loss curvature / SAM surrogate gap:
       Delta_L(rho, u) = 0.5 * (L(theta + rho*u) + L(theta - rho*u)) - L(theta)
     both globally AND layer-by-layer (early / middle / late / lm_head)
     on BOTH conditional SFT loss L_task(y|x) and prompt-blind loss L_uncond(y).
  3. Also measures gradient alignment cos(grad L_task, grad L_uncond) along u_wm vs u_task.

This directly tells us:
  - Whether the watermark basin has higher L_train curvature than task directions
    (especially in late layers / lm_head -> validates B3 Output-Head SAM).
  - How strongly L_uncond aligns with u_wm vs u_task (-> validates A1/B1/B2).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from warmup_debias.common.data import WarmupSFTDataset, make_collate_fn
from warmup_debias.common.train_utils import (
    DEFAULT_TRAIN_DATA,
    compute_causal_ce_loss,
    resolve_base_model,
    set_seed,
)
from transformers import AutoModelForCausalLM, AutoTokenizer


def classify_param_group(name: str, num_layers: int = 24) -> str:
    if "lm_head" in name:
        return "lm_head"
    if "embed_tokens" in name:
        return "embed"
    if "model.layers." in name:
        try:
            idx = int(name.split("model.layers.")[1].split(".")[0])
        except Exception:
            return "middle"
        if idx < num_layers // 3:
            return "early"
        if idx >= num_layers - 3:
            return "late_3"
        return "middle"
    return "other"


@torch.no_grad()
def eval_losses(model: torch.nn.Module, batches: list[dict[str, torch.Tensor]], device: str) -> tuple[float, float]:
    model.eval()
    cond_sum, uncond_sum, n = 0.0, 0.0, 0
    for batch in batches:
        c_ids = batch["cond_input_ids"].to(device)
        c_mask = batch["cond_attention_mask"].to(device)
        c_lbl = batch["cond_labels"].to(device)
        out_c = model(input_ids=c_ids, attention_mask=c_mask)
        loss_c = compute_causal_ce_loss(out_c.logits, c_lbl)

        u_ids = batch["uncond_input_ids"].to(device)
        u_mask = batch["uncond_attention_mask"].to(device)
        u_lbl = batch["uncond_labels"].to(device)
        out_u = model(input_ids=u_ids, attention_mask=u_mask)
        loss_u = compute_causal_ce_loss(out_u.logits, u_lbl)

        cond_sum += float(loss_c.item())
        uncond_sum += float(loss_u.item())
        n += 1
    return cond_sum / max(1, n), uncond_sum / max(1, n)


@torch.no_grad()
def add_direction_(model: torch.nn.Module, direction: dict[str, torch.Tensor], scale: float, group_filter: str | None = None) -> None:
    for name, p in model.named_parameters():
        if name not in direction:
            continue
        if group_filter is not None and classify_param_group(name) != group_filter:
            continue
        p.add_(direction[name].to(device=p.device, dtype=p.dtype), alpha=scale)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=str, default=None)
    parser.add_argument(
        "--ctrl-model",
        type=str,
        default="/app/wwx/EasyGAD/checkpoints/gad_05b_cleanwarmup_cleangad_control/gad/global_step_1813/actor/huggingface",
    )
    parser.add_argument(
        "--wm-model",
        type=str,
        default="/app/wwx/EasyGAD/checkpoints/te_old_st_Qwen2.5-0.5B_gamma0.5_delta3_new/warmup/global_step_1813/actor/huggingface",
    )
    parser.add_argument("--train-file", type=str, default=str(DEFAULT_TRAIN_DATA))
    parser.add_argument("--output-dir", type=str, default=str(REPO_ROOT / "warmup_debias/00_diag_curvature/results"))
    parser.add_argument("--num-samples", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--rhos", type=float, nargs="+", default=[0.05, 0.15, 0.30])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_path = resolve_base_model(args.base_model)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Diag] Loading tokenizer & {args.num_samples} samples from {args.train_file}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    ds = WarmupSFTDataset(args.train_file, tokenizer, max_prompt_len=512, max_response_len=512, max_samples=args.num_samples)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=make_collate_fn(tokenizer.pad_token_id))
    batches = list(loader)

    print("[Diag] Computing Eq.(1) orthonormal axes (u_task, u_wm, u_rand) on CPU...", flush=True)
    base_sd = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=torch.float32, trust_remote_code=True).state_dict()
    ctrl_sd = AutoModelForCausalLM.from_pretrained(args.ctrl_model, torch_dtype=torch.float32, trust_remote_code=True).state_dict()
    wm_sd = AutoModelForCausalLM.from_pretrained(args.wm_model, torch_dtype=torch.float32, trust_remote_code=True).state_dict()

    delta_task: dict[str, torch.Tensor] = {}
    delta_total: dict[str, torch.Tensor] = {}
    for k in base_sd:
        if k in ctrl_sd and k in wm_sd and base_sd[k].is_floating_point():
            delta_task[k] = ctrl_sd[k] - base_sd[k]
            delta_total[k] = wm_sd[k] - base_sd[k]
    del base_sd, ctrl_sd, wm_sd

    def dot(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> float:
        return sum(float((a[k] * b[k]).sum().item()) for k in a)

    def norm(a: dict[str, torch.Tensor]) -> float:
        return math.sqrt(max(dot(a, a), 1e-18))

    proj = dot(delta_total, delta_task) / max(dot(delta_task, delta_task), 1e-18)
    delta_wm = {k: delta_total[k] - proj * delta_task[k] for k in delta_total}

    norm_task = norm(delta_task)
    norm_wm = norm(delta_wm)
    u_task = {k: v / norm_task for k, v in delta_task.items()}
    u_wm = {k: v / norm_wm for k, v in delta_wm.items()}

    # Random orthogonal unit direction
    rng_dir = {k: torch.randn_like(v) for k, v in u_task.items()}
    p1 = dot(rng_dir, u_task)
    p2 = dot(rng_dir, u_wm)
    rng_dir = {k: rng_dir[k] - p1 * u_task[k] - p2 * u_wm[k] for k in rng_dir}
    norm_rng = norm(rng_dir)
    u_rand = {k: v / norm_rng for k, v in rng_dir.items()}

    # Layer-group energy distribution of u_wm vs u_task
    group_energy: dict[str, dict[str, float]] = {}
    for grp in ["embed", "early", "middle", "late_3", "lm_head", "other"]:
        e_wm = sum(float((u_wm[k] ** 2).sum().item()) for k in u_wm if classify_param_group(k) == grp)
        e_task = sum(float((u_task[k] ** 2).sum().item()) for k in u_task if classify_param_group(k) == grp)
        group_energy[grp] = {"u_wm_energy": round(e_wm, 5), "u_task_energy": round(e_task, 5)}

    print(f"[Diag] Loading wm_model on {device} for curvature & gradient alignment probes...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.wm_model, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device)
    model.config.use_cache = False

    base_cond, base_uncond = eval_losses(model, batches, device)
    print(f"[Diag] Base loss at wm_model: L_cond={base_cond:.4f}, L_uncond={base_uncond:.4f}", flush=True)

    # 1. Global directional curvature: 0.5*(L(+rho*u) + L(-rho*u)) - L(0)
    directions = {"u_wm": u_wm, "u_task": u_task, "u_rand": u_rand}
    global_curv: dict[str, dict[str, dict[str, float]]] = {}
    for dname, dvec in directions.items():
        global_curv[dname] = {}
        for rho in args.rhos:
            add_direction_(model, dvec, +rho)
            lp_c, lp_u = eval_losses(model, batches, device)
            add_direction_(model, dvec, -2.0 * rho)
            lm_c, lm_u = eval_losses(model, batches, device)
            add_direction_(model, dvec, +rho)  # restore exact weights

            curv_c = 0.5 * (lp_c + lm_c) - base_cond
            curv_u = 0.5 * (lp_u + lm_u) - base_uncond
            global_curv[dname][f"rho={rho}"] = {
                "cond_curv": round(curv_c, 6),
                "uncond_curv": round(curv_u, 6),
                "cond_plus": round(lp_c - base_cond, 6),
                "cond_minus": round(lm_c - base_cond, 6),
            }
            print(f"  [{dname} rho={rho}] cond_curv={curv_c:+.6f}, uncond_curv={curv_u:+.6f}", flush=True)

    # 2. Layer-group directional curvature at middle rho
    mid_rho = args.rhos[len(args.rhos) // 2]
    layer_curv: dict[str, dict[str, float]] = {}
    for grp in ["early", "middle", "late_3", "lm_head"]:
        layer_curv[grp] = {}
        for dname, dvec in [("u_wm", u_wm), ("u_task", u_task)]:
            add_direction_(model, dvec, +mid_rho, group_filter=grp)
            lp_c, _ = eval_losses(model, batches, device)
            add_direction_(model, dvec, -2.0 * mid_rho, group_filter=grp)
            lm_c, _ = eval_losses(model, batches, device)
            add_direction_(model, dvec, +mid_rho, group_filter=grp)
            layer_curv[grp][f"{dname}_cond_curv"] = round(0.5 * (lp_c + lm_c) - base_cond, 6)

    # 3. Gradient alignment between L_cond and L_uncond with u_wm vs u_task (at base model!)
    del model
    torch.cuda.empty_cache()
    base_model = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device)
    base_model.config.use_cache = False

    def avg_grad(mode: str) -> dict[str, torch.Tensor]:
        base_model.zero_grad(set_to_none=True)
        for batch in batches[:8]:
            ids = batch[f"{mode}_input_ids"].to(device)
            mask = batch[f"{mode}_attention_mask"].to(device)
            lbl = batch[f"{mode}_labels"].to(device)
            loss = compute_causal_ce_loss(base_model(input_ids=ids, attention_mask=mask).logits, lbl) / 8.0
            loss.backward()
        return {k: p.grad.detach().float().cpu() for k, p in base_model.named_parameters() if p.grad is not None}

    g_cond = avg_grad("cond")
    g_uncond = avg_grad("uncond")
    grad_align = {
        "cos(g_cond, g_uncond)": round(dot(g_cond, g_uncond) / max(norm(g_cond) * norm(g_uncond), 1e-18), 5),
        "cos(-g_cond, u_wm)": round(-dot(g_cond, u_wm) / max(norm(g_cond), 1e-18), 5),
        "cos(-g_cond, u_task)": round(-dot(g_cond, u_task) / max(norm(g_cond), 1e-18), 5),
        "cos(-g_uncond, u_wm)": round(-dot(g_uncond, u_wm) / max(norm(g_uncond), 1e-18), 5),
        "cos(-g_uncond, u_task)": round(-dot(g_uncond, u_task) / max(norm(g_uncond), 1e-18), 5),
    }
    print(f"[Diag] Gradient alignment at base theta_0: {grad_align}", flush=True)

    report = {
        "norm_task": round(norm_task, 5),
        "norm_wm": round(norm_wm, 5),
        "base_loss_at_wm": {"cond": round(base_cond, 5), "uncond": round(base_uncond, 5)},
        "group_energy": group_energy,
        "global_curvature": global_curv,
        "layer_curvature_at_mid_rho": {"rho": mid_rho, "groups": layer_curv},
        "grad_alignment_at_theta0": grad_align,
    }
    with (out_dir / "curvature_diag.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Markdown summary
    md_lines = [
        "# Step 0 Curvature & Gradient Alignment Diagnostic",
        "",
        f"- `||Delta_task|| = {norm_task:.4f}`, `||Delta_wm|| = {norm_wm:.4f}`",
        f"- Loss at `kgw_delta6_warmup`: `L_cond = {base_cond:.4f}`, `L_uncond = {base_uncond:.4f}`",
        "",
        "## 1. Global Directional Curvature (`0.5*(L(+rho)+L(-rho)) - L(0)`)",
        "| Direction | " + " | ".join(f"rho={r} (cond / uncond)" for r in args.rhos) + " |",
        "|---|" + "|".join(["---:"] * len(args.rhos)) + "|",
    ]
    for dname in ["u_wm", "u_task", "u_rand"]:
        row = [dname]
        for r in args.rhos:
            v = global_curv[dname][f"rho={r}"]
            row.append(f"{v['cond_curv']:+.5f} / {v['uncond_curv']:+.5f}")
        md_lines.append("| " + " | ".join(row) + " |")

    md_lines += [
        "",
        f"## 2. Layer-Group Energy & Curvature (rho={mid_rho})",
        "| Layer Group | `u_wm` Energy | `u_task` Energy | `u_wm` Curv | `u_task` Curv |",
        "|---|---:|---:|---:|---:|",
    ]
    for grp in ["early", "middle", "late_3", "lm_head"]:
        ge = group_energy[grp]
        lc = layer_curv[grp]
        md_lines.append(
            f"| `{grp}` | {ge['u_wm_energy']:.4f} | {ge['u_task_energy']:.4f} | "
            f"{lc['u_wm_cond_curv']:+.5f} | {lc['u_task_cond_curv']:+.5f} |"
        )

    md_lines += [
        "",
        "## 3. Gradient Alignment at Clean Base `theta_0`",
        "```json",
        json.dumps(grad_align, indent=2),
        "```",
    ]
    (out_dir / "curvature_diag.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[Diag] Report saved to {out_dir / 'curvature_diag.md'}", flush=True)


if __name__ == "__main__":
    main()
