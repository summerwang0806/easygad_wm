#!/usr/bin/env python3
"""Step 14: Matched-Origin Weight-Space Displacement Decomposition (CPU-only).

Computes Table 3 weight-space Move metrics (aligned with Chang et al., 2026, Tab. 17):
  - Total ||Delta||_2
  - Along w (signed projection onto the group's own Eq. (1) watermark axis u_wm)
  - Along / Total (%)
  - Escape ratio (-Along w / ||Delta_wm||, strictly within homologous group)
  - Along Task & Orthogonal L2

Strictly avoids cross-pipeline distortion by comparing every method ONLY against its
homologous undefended origin checkpoint & axis:
  1. `verl_sft`  (ref = kgw_delta3_warmup / SeqKD):
       UP-Warmup, TP-Warmup, WN-SFT, NPO, Prune 10%, Prune 20%, GAD (RL alignment),
       plus Clean/Base controls and Label Smoothing (flagged as separate stack).
  2. `fp32_sft`  (ref = wd_d3f_01_vanilla / Vanilla SFT):
       B4, SIRA, Ours (Dual ConfReg+Curv), Round-3 ablations,
       plus Clean/Base controls and Label Smoothing (flagged as separate stack).
  3. `verl_gad`  (ref = kgw_delta3_gad / KGW-GAD):
       UP-GAD, TP-GAD, WN-GAD, plus Clean/Base controls.

Outputs:
  - wm_basin/results/matched_displacement_summary.json
  - wm_basin/results/matched_displacement_summary.md
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wm_basin.core import write_json

HOMOLOGOUS_GROUPS: list[dict[str, Any]] = [
    {
        "group": "verl_sft",
        "title": "Group A: verl SFT & Post-Distillation (Ref = SeqKD / kgw_delta3_warmup)",
        "ref_model": "kgw_delta3_warmup",
        "members": [
            ("base_qwen25_05b", "Reference: Base (0.5B)", False),
            ("clean_warmup_control", "Reference: Clean-Warmup", False),
            ("clean_gad_control", "Reference: Clean-GAD", False),
            ("kgw_delta3_warmup", "Origin: SeqKD (KGW-Warmup)", False),
            ("up_dipper_delta3_warmup", "Before: UP (DIPPER, Warmup)", False),
            ("tp_delta3_warmup", "Before: TP (Warmup)", False),
            ("wn_delta3_warmup_s2.5", "After: WN (SFT, bare weights = SeqKD)", False),
            ("bl_npo_s200_b0.1_delta3_warmup", "After: NPO (from SeqKD)", False),
            ("kgw_delta3_gad", "After: GAD RL alignment (from SeqKD)", False),
            ("bl_prune_10pct_delta3_warmup", "After: Unstructured Pruning 10% (from SeqKD)", False),
            ("bl_prune_20pct_delta3_warmup", "After: Unstructured Pruning 20% (from SeqKD)", False),
            ("bl_label_smoothing_eps0.1_delta3", "During: Label Smoothing (eps=0.1) [separate stack]", True),
        ],
    },
    {
        "group": "fp32_sft",
        "title": "Group B: fp32 Warmup SFT Stack (Ref = Vanilla SFT / wd_d3f_01_vanilla)",
        "ref_model": "wd_d3f_01_vanilla",
        "members": [
            ("base_qwen25_05b", "Reference: Base (0.5B)", False),
            ("clean_warmup_control", "Reference: Clean-Warmup", False),
            ("clean_gad_control", "Reference: Clean-GAD", False),
            ("wd_d3f_01_vanilla", "Origin: Vanilla SFT (fp32)", False),
            ("bl_b4_a1.0_delta3_sft", "Before: B4 (fp32 SFT)", False),
            ("bl_sira_p25_delta3_sft", "Before: SIRA (fp32 SFT)", False),
            ("wd_r3_dual_conf_reg", "Ours (SFT): Dual ConfReg+Curv", False),
            ("wd_r3_abl_pure_conf_reg", "Abl: Pure ConfReg (no Curv)", False),
            ("wd_r3_abl_no_bias_gate", "Abl: No Bias Gate (u_t only)", False),
            ("wd_r3_abl_no_u_gate", "Abl: Hard Bias Gate (no u_t)", False),
            ("wd_r3_dual_adaptive_poe", "Abl: Dual AdaptivePoE+Curv", False),
            ("bl_label_smoothing_eps0.1_delta3", "During: Label Smoothing (eps=0.1) [separate stack]", True),
        ],
    },
    {
        "group": "verl_gad",
        "title": "Group C: verl GAD Variants (Ref = KGW-GAD / kgw_delta3_gad)",
        "ref_model": "kgw_delta3_gad",
        "members": [
            ("base_qwen25_05b", "Reference: Base (0.5B)", False),
            ("clean_warmup_control", "Reference: Clean-Warmup", False),
            ("clean_gad_control", "Reference: Clean-GAD", False),
            ("kgw_delta3_gad", "Origin: KGW-GAD", False),
            ("up_dipper_delta3_gad", "UP (GAD)", False),
            ("tp_delta3_gad", "TP (GAD)", False),
            ("wn_delta3_gad_s2.5", "WN (GAD, bare weights = KGW-GAD)", False),
        ],
    },
]


def load_basin_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "wm_basin_plot11", ROOT / "wm_basin" / "11_plot_watermark_basins.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=Path("wm_basin/results"))
    args = p.parse_args()

    mod11 = load_basin_module()
    registry: dict[str, dict[str, Any]] = mod11.DEFAULT_MODELS

    t0 = time.time()
    print("[matched_disp] Loading Base 0.5B & Clean-GAD weights on CPU...", flush=True)
    base_sd = mod11.load_cpu_state_fp32(registry["base_qwen25_05b"]["path"])
    ctrl_sd = mod11.load_cpu_state_fp32(registry["clean_gad_control"]["path"])
    param_keys = sorted(base_sd.keys())

    # Cache loaded checkpoints by resolved path so shared paths (e.g. WN == SeqKD/GAD) are loaded once
    sd_cache: dict[str, dict[str, Any]] = {
        mod11.resolve_checkpoint_path(registry["base_qwen25_05b"]["path"]): base_sd,
        mod11.resolve_checkpoint_path(registry["clean_gad_control"]["path"]): ctrl_sd,
    }

    summary: dict[str, Any] = {"groups": {}}
    md_lines = [
        "# Matched-Origin Weight-Space Displacement Summary (Aligned with Chang et al., Tab. 17)",
        "",
        "> Every method is decomposed strictly relative to its **homologous undefended origin** and that origin's Eq. (1) watermark axis $\\hat{\\Delta}_{\\text{wm}}$.",
        "> `Along w` and `Escape %` are comparable **within each homologous group only**; for cross-pipeline comparison, use unified-radius `own-axis Max 2D` and `Open-Weight` detection.",
        "",
    ]

    for gcfg in HOMOLOGOUS_GROUPS:
        gname = gcfg["group"]
        ref_name = gcfg["ref_model"]
        ref_path = mod11.resolve_checkpoint_path(registry[ref_name]["path"])
        if not Path(ref_path).exists():
            print(f"[SKIP] Missing ref checkpoint for group {gname}: {ref_path}", flush=True)
            continue

        print(f"\n=== {gcfg['title']} ===", flush=True)
        ref_sd = sd_cache.get(ref_path)
        if ref_sd is None:
            ref_sd = mod11.load_cpu_state_fp32(ref_path)
            sd_cache[ref_path] = ref_sd

        u_wm, u_task, axes_meta = mod11.build_orthogonal_axes(base_sd, ctrl_sd, ref_sd, param_keys)
        norm_wm = float(axes_meta["norm_wm"])
        print(
            f"[axes:{gname}] ref={ref_name} | ||Delta_wm||={norm_wm:.4f}, "
            f"||Delta_task||={axes_meta['norm_task']:.4f}, ortho_dot={axes_meta['ortho_dot']:.2e}",
            flush=True,
        )

        rows_out: list[dict[str, Any]] = []
        md_lines.extend(
            [
                f"## {gcfg['title']}",
                "",
                f"- Reference: `{ref_name}` (`||Delta_wm|| = {norm_wm:.4f}`, `||Delta_task|| = {axes_meta['norm_task']:.4f}`)",
                "",
                "| Model | Role | Total (`||Delta||_2`) | Along $w$ | Along / Total (%) | Escape % (`-Along w / ||Delta_wm||`) | Along Task | Orth. $L_2$ |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )

        for mname, role, sep_stack in gcfg["members"]:
            if mname not in registry:
                print(f"[SKIP] Unknown model in registry: {mname}", flush=True)
                continue
            mpath = mod11.resolve_checkpoint_path(registry[mname]["path"])
            if not Path(mpath).exists():
                print(f"[SKIP] Missing checkpoint for {mname}: {mpath}", flush=True)
                continue

            cached = mpath in sd_cache
            msd = sd_cache[mpath] if cached else mod11.load_cpu_state_fp32(mpath)
            proj = mod11.project_model_displacement(msd, ref_sd, u_wm, u_task, param_keys)
            if not cached:
                del msd
                gc.collect()

            tot = float(proj["total_l2"])
            aw = float(proj["along_wm"])
            at = float(proj["along_task"])
            orth = float(proj["orthogonal_l2"])
            along_tot_pct = (abs(aw) / tot * 100.0) if tot > 1e-12 else 0.0
            escape_pct = (-aw / norm_wm * 100.0) if (norm_wm > 1e-12 and not sep_stack) else None

            rec = {
                "model": mname,
                "role": role,
                "separate_stack": bool(sep_stack),
                "total_l2": tot,
                "along_wm": aw,
                "along_over_total_pct": along_tot_pct,
                "escape_ratio_pct": escape_pct,
                "along_task": at,
                "orthogonal_l2": orth,
            }
            rows_out.append(rec)

            esc_s = f"{escape_pct:+.1f}%" if escape_pct is not None else "n/a†"
            md_lines.append(
                f"| `{mname}` | {role} | `{tot:.4f}` | `{aw:+.4f}` | `{along_tot_pct:.1f}%` | `{esc_s}` | `{at:+.4f}` | `{orth:.4f}` |"
            )
            print(
                f"  {mname:34s} | total={tot:7.4f} | along_w={aw:+8.4f} | "
                f"along/tot={along_tot_pct:5.1f}% | esc={esc_s:>7s} | orth={orth:7.4f}",
                flush=True,
            )

        md_lines.append("")
        summary["groups"][gname] = {
            "title": gcfg["title"],
            "ref_model": ref_name,
            "axes_meta": axes_meta,
            "models": rows_out,
        }

        # Keep base/ctrl in cache, drop group ref if not needed later
        if ref_path not in (
            mod11.resolve_checkpoint_path(registry["base_qwen25_05b"]["path"]),
            mod11.resolve_checkpoint_path(registry["clean_gad_control"]["path"]),
        ):
            sd_cache.pop(ref_path, None)
            del ref_sd
            gc.collect()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "matched_displacement_summary.json"
    md_path = args.out_dir / "matched_displacement_summary.md"
    write_json(json_path, summary)
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n[matched_disp] Done in {time.time() - t0:.1f}s -> {md_path}", flush=True)


if __name__ == "__main__":
    main()
