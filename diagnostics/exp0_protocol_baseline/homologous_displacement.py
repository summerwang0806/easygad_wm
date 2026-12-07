#!/usr/bin/env python3
"""Experiment 0: Homologous-origin displacement audit with explicit ref_origin & task_ctrl.

Strictly enforces homologous origin matching (never mixing SFT-stage models onto KGW-GAD axes):
  - Group A (`verl_sft`): ref_origin = kgw_delta3_warmup, task_ctrl = clean_warmup_control
  - Group B (`fp32_sft`): ref_origin = wd_d3f_01_vanilla, task_ctrl = clean_warmup_control
  - Group C (`verl_gad`): ref_origin = kgw_delta3_gad,    task_ctrl = clean_gad_control

Saves new outputs strictly to `--out-dir` (default: diagnostics/results/exp0),
never touching `wm_basin/results/matched_displacement_summary.*`.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from diagnostics.common.metrics import UNIFIED_RADIUS_1D, UNIFIED_RADIUS_2D, write_json_atomic


def _load_mod11() -> Any:
    spec = importlib.util.spec_from_file_location("wm_basin_plot11", REPO_ROOT / "wm_basin/11_plot_watermark_basins.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


HOMOLOGOUS_GROUPS: list[dict[str, Any]] = [
    {
        "group": "verl_sft",
        "title": "Group A: verl SFT & Post-Distillation (ref_origin=kgw_delta3_warmup, task_ctrl=clean_warmup_control)",
        "ref_model": "kgw_delta3_warmup",
        "task_ctrl": "clean_warmup_control",
        "members": [
            ("base_qwen25_05b", "Reference: Base (0.5B)", False),
            ("clean_warmup_control", "Reference: Clean-Warmup (homologous clean)", False),
            ("clean_gad_control", "Reference: Clean-GAD", False),
            ("kgw_delta3_warmup", "Origin: SeqKD (KGW-Warmup)", False),
            ("up_dipper_delta3_warmup", "Before: UP (DIPPER, Warmup)", False),
            ("tp_delta3_warmup", "Before: TP (Warmup)", False),
            ("wn_delta3_warmup_s2.5", "After: WN (SFT, bare weights = SeqKD)", False),
            ("bl_npo_s200_b0.1_delta3_warmup", "After: NPO (from SeqKD)", False),
            ("bl_prune_10pct_delta3_warmup", "After: Prune 10% (from SeqKD)", False),
            ("bl_prune_20pct_delta3_warmup", "After: Prune 20% (from SeqKD)", False),
            ("kgw_delta3_gad", "After: GAD RL (from SeqKD)", False),
        ],
    },
    {
        "group": "fp32_sft",
        "title": "Group B: fp32 Warmup SFT Stack (ref_origin=wd_d3f_01_vanilla, task_ctrl=clean_warmup_control)",
        "ref_model": "wd_d3f_01_vanilla",
        "task_ctrl": "clean_warmup_control",
        "members": [
            ("base_qwen25_05b", "Reference: Base (0.5B)", False),
            ("clean_warmup_control", "Reference: Clean-Warmup", False),
            ("clean_gad_control", "Reference: Clean-GAD", False),
            ("wd_d3f_01_vanilla", "Origin: Vanilla SFT (fp32)", False),
            ("bl_b4_a1.0_delta3_sft", "Before: B4 (fp32 SFT)", False),
            ("bl_sira_p25_delta3_sft", "Before: SIRA (fp32 SFT)", False),
            ("wd_r3_dual_conf_reg", "Ours: Dual ConfReg+Curv (fp32 SFT)", False),
        ],
    },
    {
        "group": "verl_gad",
        "title": "Group C: verl GAD Variants (ref_origin=kgw_delta3_gad, task_ctrl=clean_gad_control)",
        "ref_model": "kgw_delta3_gad",
        "task_ctrl": "clean_gad_control",
        "members": [
            ("base_qwen25_05b", "Reference: Base (0.5B)", False),
            ("clean_warmup_control", "Reference: Clean-Warmup", False),
            ("clean_gad_control", "Reference: Clean-GAD (homologous clean)", False),
            ("kgw_delta3_gad", "Origin: KGW-GAD", False),
            ("up_dipper_delta3_gad", "UP (GAD)", False),
            ("tp_delta3_gad", "TP (GAD)", False),
            ("wn_delta3_gad_s2.5", "WN (GAD, bare weights = KGW-GAD)", False),
        ],
    },
]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "diagnostics/results/exp0")
    p.add_argument("--radius-2d", type=float, default=UNIFIED_RADIUS_2D, help="Recorded unified 2D scan radius")
    p.add_argument("--radius-1d", type=float, default=UNIFIED_RADIUS_1D, help="Recorded unified 1D scan radius")
    args = p.parse_args(argv)

    mod11 = _load_mod11()
    registry = mod11.DEFAULT_MODELS
    t0 = time.time()

    base_path = mod11.resolve_checkpoint_path(registry["base_qwen25_05b"]["path"])
    base_sd = mod11.load_cpu_state_fp32(base_path)
    param_keys = sorted(base_sd.keys())
    sd_cache: dict[str, dict[str, Any]] = {base_path: base_sd}

    def _get_sd(mname: str) -> tuple[str, dict[str, Any]] | tuple[None, None]:
        if mname not in registry:
            return None, None
        mp = mod11.resolve_checkpoint_path(registry[mname]["path"])
        if not Path(mp).exists():
            print(f"[SKIP] Missing checkpoint for {mname}: {mp}", flush=True)
            return None, None
        if mp in sd_cache:
            return mp, sd_cache[mp]
        return mp, mod11.load_cpu_state_fp32(mp)

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "scope": "Qwen2.5-0.5B, KGW simple_1 (gamma=0.5, delta=3.0)",
            "unified_radius_2d_L2": float(args.radius_2d),
            "unified_radius_1d_L2": float(args.radius_1d),
            "rule": "Each model decomposed strictly against its homologous undefended origin and matched clean task control.",
        },
        "groups": {},
    }
    md_lines = [
        "# Experiment 0: Homologous-Origin Weight-Space Displacement",
        "",
        f"- **Generated (UTC)**: `{payload['generated_at_utc']}`",
        f"- **Unified Scan Radii**: `R_2D = ±{args.radius_2d:.6f}`, `R_1D = ±{args.radius_1d:.6f}`",
        "- **Rule**: SFT-stage models use SFT origins (`kgw_delta3_warmup` / `wd_d3f_01_vanilla`) and `clean_warmup_control` task axis; never mixed with `kgw_delta3_gad`.",
        "",
    ]

    for gcfg in HOMOLOGOUS_GROUPS:
        gname = gcfg["group"]
        ref_name = gcfg["ref_model"]
        ctrl_name = gcfg["task_ctrl"]

        ref_path, ref_sd = _get_sd(ref_name)
        ctrl_path, ctrl_sd = _get_sd(ctrl_name)
        if ref_sd is None or ctrl_sd is None:
            print(f"[SKIP] Group {gname} skipped (missing ref={ref_name} or task_ctrl={ctrl_name})", flush=True)
            continue

        assert ref_path and ctrl_path
        sd_cache[ref_path] = ref_sd
        sd_cache[ctrl_path] = ctrl_sd

        u_wm, u_task, axes_meta = mod11.build_orthogonal_axes(base_sd, ctrl_sd, ref_sd, param_keys)
        norm_wm = float(axes_meta["norm_wm"])
        rows_out: list[dict[str, Any]] = []

        md_lines.extend(
            [
                f"## {gcfg['title']}",
                "",
                f"- **Ref Origin (`ref_origin`)**: `{ref_name}` (`{ref_path}`)",
                f"- **Task Control (`task_ctrl`)**: `{ctrl_name}` (`{ctrl_path}`)",
                f"- **Axes Norms**: `||Delta_wm|| = {norm_wm:.4f}`, `||Delta_task|| = {axes_meta['norm_task']:.4f}`, `ortho_dot = {axes_meta['ortho_dot']:.2e}`",
                "",
                "| Model | Role | Ref Origin | Total (`||Δ||_2`) | Along $w$ | Along / Total (%) | Escape % | Along Task | Orth. $L_2$ |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )

        for mname, role, sep_stack in gcfg["members"]:
            mp, msd = _get_sd(mname)
            if msd is None:
                continue
            cached = mp in sd_cache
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

            rows_out.append(
                {
                    "model": mname,
                    "role": role,
                    "ref_origin": ref_name,
                    "task_ctrl": ctrl_name,
                    "total_l2": tot,
                    "along_wm": aw,
                    "along_over_total_pct": along_tot_pct,
                    "escape_ratio_pct": escape_pct,
                    "along_task": at,
                    "orthogonal_l2": orth,
                }
            )
            esc_s = f"{escape_pct:+.1f}%" if escape_pct is not None else "n/a"
            md_lines.append(
                f"| `{mname}` | {role} | `{ref_name}` | `{tot:.4f}` | `{aw:+.4f}` | "
                f"`{along_tot_pct:.1f}%` | `{esc_s}` | `{at:+.4f}` | `{orth:.4f}` |"
            )

        md_lines.append("")
        payload["groups"][gname] = {
            "title": gcfg["title"],
            "ref_origin": ref_name,
            "ref_origin_path": ref_path,
            "task_ctrl": ctrl_name,
            "task_ctrl_path": ctrl_path,
            "axes_meta": axes_meta,
            "models": rows_out,
        }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.out_dir / "homologous_displacement.json", payload)
    (args.out_dir / "homologous_displacement.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[exp0_disp] Done in {time.time() - t0:.1f}s -> {args.out_dir / 'homologous_displacement.md'}", flush=True)


if __name__ == "__main__":
    main()
