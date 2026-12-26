#!/usr/bin/env python3
"""Step 15: Wide-Radius Sharp Watermark Basin Plotting (Chang et al. Figure 3 Style).

Why previous R_2D=8.42 / R_1D=11.23 plots looked cropped/jagged compared to Chang et al. Fig. 3:
  1. Scan radius was zoomed ~4-6x too close: on Qwen2.5-0.5B, the watermark peak along u_wm
     and the wider ridge along u_task have not returned to -log10(p) ~ 0 by t = +-8.42.
     Zooming out to the full decay radius (auto-probed in ~15s, typically R_2D ~ 35-50,
     R_1D ~ 70-100) reveals the complete razor-sharp canyon surrounded by flat yellow plain.
  2. Denser grid (41x41 2D + 121 1D), unified group vmax (so defended/clean models are not
     artificially stretched 5x vertically), no harsh black wireframe edges, light visual surface
     smoothing (with raw unsmoothed metrics & raw PNG also saved), and Chang et al. Fig. 3 styling.

Usage on server (~/EasyGAD):
  CUDA_VISIBLE_DEVICES=0 python wm_basin/15_plot_fig3_sharp.py
  # Or with custom models / fixed radius / CPU-only re-plot from cache:
  python wm_basin/15_plot_fig3_sharp.py --only-plot --smooth-sigma-2d 0.85 --smooth-sigma-1d 1.2
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wm_basin.core import DEFAULT_GAMMA, DEFAULT_TRUE_KEY, write_json

# Additional checkpoints beyond 11_plot_watermark_basins.DEFAULT_MODELS
EXTRA_BUILTIN_MODELS: dict[str, dict[str, str]] = {
    "wd_11_matched_b8_k1_s42": {
        "path": "checkpoints/warmup_debias_matched/wd_11_matched_b8_k1_s42/hf_model",
        "group": "warmup_debias",
        "label": "Matched Distill. (M1)",
        "short_tag": r"$\theta_{\mathrm{M1}}$",
    },
    "wd_11_matched_b8_k1_pool128_s42": {
        "path": "checkpoints/warmup_debias_matched/wd_11_matched_b8_k1_pool128_s42/hf_model",
        "group": "warmup_debias",
        "label": "Ours (Matched + M2, B8)",
        "short_tag": r"$\theta_{\mathrm{m}}$",
    },
    "wd_11_matched_b16_k4_pool256_lr1.5e-6_s42": {
        "path": "checkpoints/warmup_debias_matched/wd_11_matched_b16_k4_pool256_lr1.5e-6_s42/hf_model",
        "group": "warmup_debias",
        "label": "Ours",
        "short_tag": r"$\theta_{\mathrm{m}}$",
    },
    "A_gain_n1_s42_dolly": {
        "path": "checkpoints/m3_ab/v1/A_gain_n1_s42_dolly/hf_model",
        "group": "warmup_debias",
        "label": "Ours (M1+M2)",
        "short_tag": r"$\theta_{\mathrm{M1+M2}}$",
    },
    "RB_cross_n1_s42_dolly": {
        "path": "checkpoints/m3_rb/v1/RB_cross_n1_s42_dolly/hf_model",
        "group": "warmup_debias",
        "label": "Ours (M1+M2+M3)",
        "short_tag": r"$\theta_{\mathrm{ours}}$",
    },
    "wd_d3f_01_vanilla": {
        "label": "Watermark-SFT",
        "short_tag": r"$\theta_{\mathrm{wm}}$",
    },
    "kgw_delta3_warmup": {
        "short_tag": r"$\theta_{\mathrm{wm}}$",
    },
    "kgw_delta6_warmup": {
        "short_tag": r"$\theta_{\mathrm{wm}}$",
    },
    "wd_r3_dual_conf_reg": {
        "short_tag": r"$\theta_{\mathrm{conf}}$",
    },
    "clean_warmup_control": {
        "label": "Clean-SFT",
        "short_tag": r"$\theta_{\mathrm{clean}}$",
    },
    "clean_gad_control": {
        "short_tag": r"$\theta_{\mathrm{clean}}$",
    },
}


def load_mod11() -> Any:
    path = Path(__file__).resolve().parent / "11_plot_watermark_basins.py"
    spec = importlib.util.spec_from_file_location("wm_basin_plot11_sharp", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _gaussian_kernel_1d(sigma: float) -> np.ndarray:
    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def smooth_1d(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.0 or arr.size < 3:
        return arr.astype(np.float64, copy=True)
    try:
        from scipy.ndimage import gaussian_filter1d

        return np.maximum(0.0, gaussian_filter1d(arr.astype(np.float64), sigma=sigma, mode="nearest"))
    except Exception:
        k = _gaussian_kernel_1d(sigma)
        pad = k.size // 2
        padded = np.pad(arr.astype(np.float64), pad, mode="edge")
        return np.maximum(0.0, np.convolve(padded, k, mode="valid"))


def smooth_2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.0 or arr.ndim != 2 or min(arr.shape) < 3:
        return arr.astype(np.float64, copy=True)
    try:
        from scipy.ndimage import gaussian_filter

        return np.maximum(0.0, gaussian_filter(arr.astype(np.float64), sigma=sigma, mode="nearest"))
    except Exception:
        k = _gaussian_kernel_1d(sigma)
        pad = k.size // 2
        tmp = np.apply_along_axis(
            lambda r: np.convolve(np.pad(r, pad, mode="edge"), k, mode="valid"),
            axis=1,
            arr=arr.astype(np.float64),
        )
        out = np.apply_along_axis(
            lambda c: np.convolve(np.pad(c, pad, mode="edge"), k, mode="valid"),
            axis=0,
            arr=tmp,
        )
        return np.maximum(0.0, out)


def upsample_2d(x: np.ndarray, y: np.ndarray, z: np.ndarray, factor: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if factor <= 1:
        return x, y, z
    nx = (x.size - 1) * factor + 1
    ny = (y.size - 1) * factor + 1
    x_hi = np.linspace(float(x[0]), float(x[-1]), nx)
    y_hi = np.linspace(float(y[0]), float(y[-1]), ny)
    try:
        from scipy.interpolate import RectBivariateSpline

        spl = RectBivariateSpline(y, x, z.astype(np.float64), kx=3, ky=3)
        z_hi = np.maximum(0.0, spl(y_hi, x_hi))
        return x_hi, y_hi, z_hi
    except Exception:
        # Pure NumPy separable linear upsampling fallback
        z_x = np.array([np.interp(x_hi, x, row) for row in z.astype(np.float64)])
        z_hi = np.array([np.interp(y_hi, y, z_x[:, j]) for j in range(nx)]).T
        return x_hi, y_hi, np.maximum(0.0, z_hi)


def upsample_1d(x: np.ndarray, y: np.ndarray, factor: int = 4) -> tuple[np.ndarray, np.ndarray]:
    if factor <= 1 or x.size < 4:
        return x, y
    x_hi = np.linspace(float(x[0]), float(x[-1]), (x.size - 1) * factor + 1)
    try:
        from scipy.interpolate import make_interp_spline

        spl = make_interp_spline(x, y.astype(np.float64), k=3)
        return x_hi, np.maximum(0.0, spl(x_hi))
    except Exception:
        return x_hi, np.maximum(0.0, np.interp(x_hi, x, y.astype(np.float64)))


def _round_up(val: float, step: float) -> float:
    return math.ceil(val / step) * step


def probe_golden_radii(
    ref_model_path: str,
    u_wm_cpu: dict[str, Any],
    u_task_cpu: dict[str, Any],
    param_keys: list[str],
    scorer: Any,
    mod11: Any,
    device: Any,
    probe_max: float = 100.0,
    probe_n: int = 51,
) -> dict[str, Any]:
    """Run a fast (~15s) 1D probe on the watermarked reference model to find full decay radii."""
    import torch
    from transformers import AutoModelForCausalLM

    t0 = time.time()
    coords = np.linspace(-probe_max, probe_max, probe_n)
    resolved = mod11.resolve_checkpoint_path(ref_model_path)
    model = AutoModelForCausalLM.from_pretrained(resolved, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device)
    model.eval()
    name_to_param = dict(model.named_parameters())
    gpu_params = [name_to_param[k] for k in param_keys]
    center_gpu = [p.detach().clone() for p in gpu_params]
    u_wm_gpu = [u_wm_cpu[k].to(device=device, dtype=torch.bfloat16) for k in param_keys]
    u_task_gpu = [u_task_cpu[k].to(device=device, dtype=torch.bfloat16) for k in param_keys]

    wm_vals = np.zeros(probe_n, dtype=np.float64)
    task_vals = np.zeros(probe_n, dtype=np.float64)
    try:
        for i, tw in enumerate(coords):
            mod11.set_perturbed_weights(gpu_params, center_gpu, u_wm_gpu, u_task_gpu, float(tw), 0.0)
            wm_vals[i], _, _, _ = scorer.score_model(model)
        for i, tt in enumerate(coords):
            mod11.set_perturbed_weights(gpu_params, center_gpu, u_wm_gpu, u_task_gpu, 0.0, float(tt))
            task_vals[i], _, _, _ = scorer.score_model(model)
    finally:
        del model, gpu_params, center_gpu, u_wm_gpu, u_task_gpu
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _contiguous_extent(c: np.ndarray, v: np.ndarray, thresh: float = 1.301) -> tuple[float, float, float]:
        z_idx = int(np.argmin(np.abs(c)))
        # Anchor at the peak near zero (within [-25, +25]) in case center sits on basin wall
        near = np.where(np.abs(c) <= 25.0)[0]
        anchor = int(near[np.argmax(v[near])]) if near.size else z_idx
        if float(v[anchor]) < thresh:
            return 0.0, 0.0, 0.0
        l_idx = anchor
        while l_idx > 0 and float(v[l_idx - 1]) >= thresh:
            l_idx -= 1
        r_idx = anchor
        while r_idx < c.size - 1 and float(v[r_idx + 1]) >= thresh:
            r_idx += 1
        left_c, right_c = float(c[l_idx]), float(c[r_idx])
        return left_c, right_c, max(abs(left_c), abs(right_c))

    w_l, w_r, w_ext = _contiguous_extent(coords, wm_vals, thresh=1.301)
    t_l, t_r, t_ext = _contiguous_extent(coords, task_vals, thresh=1.301)

    # Ensure 2D box completely frames the canyon with generous flat plain around it (like Chang et al. Fig 3)
    raw_r2d = max(1.65 * max(w_ext, t_ext), 3.0 * w_ext, 25.0)
    r2d = float(min(80.0, max(25.0, _round_up(raw_r2d, 5.0))))
    raw_r1d = max(2.0 * r2d, 2.2 * t_ext, 60.0)
    r1d = float(min(150.0, max(60.0, _round_up(raw_r1d, 10.0))))

    info = {
        "probe_elapsed_sec": round(time.time() - t0, 2),
        "probe_max": probe_max,
        "probe_n": probe_n,
        "wm_peak_nlp": float(wm_vals.max()),
        "wm_peak_coord": float(coords[int(np.argmax(wm_vals))]),
        "wm_p05_range": [round(w_l, 2), round(w_r, 2)],
        "wm_max_extent": round(w_ext, 2),
        "task_peak_nlp": float(task_vals.max()),
        "task_p05_range": [round(t_l, 2), round(t_r, 2)],
        "task_max_extent": round(t_ext, 2),
        "chosen_radius_2d": r2d,
        "chosen_radius_1d": r1d,
    }
    print(
        f"[probe] Done in {info['probe_elapsed_sec']}s | "
        f"wm peak={info['wm_peak_nlp']:.1f} @ t={info['wm_peak_coord']:+.1f} (p<=0.05 in {info['wm_p05_range']}) | "
        f"task p<=0.05 in {info['task_p05_range']} -> chosen R_2D={r2d:.1f}, R_1D={r1d:.1f}",
        flush=True,
    )
    return info


def render_fig3_sharp(
    *,
    label: str,
    short_tag: str,
    data: dict[str, Any],
    out_path: Path,
    vmax: float | None = None,
    own_axis: bool = False,
    smooth_sigma_2d: float = 0.85,
    smooth_sigma_1d: float = 1.2,
    upsample_factor: int = 3,
    elev: float = 24.0,
    azim: float = -48.0,
    show_title: bool = True,
) -> None:
    """Render Chang et al. (2026) Figure 3 style 3-panel sharp basin figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm

    t_wm = np.asarray(data["t_wm_grid"], dtype=np.float64)
    t_task = np.asarray(data["t_task_grid"], dtype=np.float64)
    nlp_2d_raw = np.asarray(data["nlp_2d"], dtype=np.float64)
    sc = np.asarray(data["slice_coords"], dtype=np.float64)
    nlp_w_raw = np.asarray(data["nlp_wm_1d"], dtype=np.float64)
    nlp_t_raw = np.asarray(data["nlp_task_1d"], dtype=np.float64)
    c_nlp = float(data["center_nlp"])
    c_z = float(data["center_z"])

    nlp_2d_sm = smooth_2d(nlp_2d_raw, smooth_sigma_2d)
    nlp_w_sm = smooth_1d(nlp_w_raw, smooth_sigma_1d)
    nlp_t_sm = smooth_1d(nlp_t_raw, smooth_sigma_1d)

    t_wm_hi, t_task_hi, z_hi = upsample_2d(t_wm, t_task, nlp_2d_sm, factor=upsample_factor)
    W_hi, T_hi = np.meshgrid(t_wm_hi, t_task_hi)
    sc_hi, nlp_w_hi = upsample_1d(sc, nlp_w_sm, factor=4)
    _, nlp_t_hi = upsample_1d(sc, nlp_t_sm, factor=4)

    natural_max = max(float(nlp_2d_raw.max()), float(nlp_w_raw.max()), float(nlp_t_raw.max()), 10.0)
    z_cap = max(natural_max, 10.0) if vmax is None else max(float(vmax), 10.0)
    z_floor = z_cap * 1.06

    wm_lbl = r"own residual $\hat{w}_m$ ($L_2$)" if own_axis else r"watermark dir. $\hat{w}$ ($L_2$)"
    task_lbl = r"task dir. $\hat{d}_{\mathrm{task}}$ ($L_2$)"
    wm_leg = r"own residual $\hat{w}_m$" if own_axis else r"watermark dir. $\hat{w}$"
    task_leg = r"task dir. $\hat{d}_{\mathrm{task}}$"

    fig = plt.figure(figsize=(16.0, 4.7), dpi=240, facecolor="white")

    # ------------------------------------------------------------------
    # Panel 1: Smooth 3D Downward Watermark Basin (Chang et al. Fig 3 L)
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    ax1.set_facecolor("white")
    for axis in (ax1.xaxis, ax1.yaxis, ax1.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor((0.85, 0.85, 0.85, 0.8))
        axis._axinfo["grid"]["color"] = (0.78, 0.78, 0.78, 0.45)
        axis._axinfo["grid"]["linewidth"] = 0.5

    # Subtle floor contour projection at bottom plane (matches Chang et al. Fig 3 floor tint)
    floor_levels = np.linspace(0.0, z_cap, 20)
    ax1.contourf(
        W_hi,
        T_hi,
        np.clip(z_hi, 0.0, z_cap),
        zdir="z",
        offset=z_floor,
        levels=floor_levels,
        cmap="viridis_r",
        alpha=0.18,
    )

    ax1.plot_surface(
        W_hi,
        T_hi,
        np.clip(z_hi, 0.0, z_cap),
        cmap=cm.viridis_r,
        vmin=0.0,
        vmax=z_cap,
        linewidth=0.0,
        antialiased=True,
        rcount=min(160, z_hi.shape[0]),
        ccount=min(160, z_hi.shape[1]),
        alpha=0.92,
        shade=True,
    )
    ax1.set_xlabel(wm_lbl, fontsize=9.5, labelpad=8)
    ax1.set_ylabel(task_lbl, fontsize=9.5, labelpad=8)
    ax1.set_zlabel(r"$-\log_{10} p$", fontsize=9.5, labelpad=6)
    ax1.set_xlim(float(t_wm[0]), float(t_wm[-1]))
    ax1.set_ylim(float(t_task[0]), float(t_task[-1]))
    ax1.set_zlim(z_floor, 0.0)
    ax1.tick_params(labelsize=8, pad=2)
    ax1.view_init(elev=elev, azim=azim)

    # ------------------------------------------------------------------
    # Panel 2: Smooth 2D Basin Contour (Chang et al. Fig 3 M)
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(1, 3, 2)
    levels_2d = np.linspace(0.0, z_cap, 36)
    cf = ax2.contourf(W_hi, T_hi, np.clip(z_hi, 0.0, z_cap), levels=levels_2d, cmap="viridis_r", extend="max")
    ax2.contour(
        W_hi,
        T_hi,
        np.clip(z_hi, 0.0, z_cap),
        levels=levels_2d[::4],
        colors="white",
        linewidths=0.35,
        alpha=0.25,
    )
    ax2.scatter(
        [0.0],
        [0.0],
        color="#e63946",
        s=260,
        marker="*",
        zorder=8,
        edgecolors="white",
        linewidths=1.2,
    )
    dx_lbl = 0.045 * (float(t_wm[-1]) - float(t_wm[0]))
    dy_lbl = -0.055 * (float(t_task[-1]) - float(t_task[0]))
    ax2.text(
        dx_lbl,
        dy_lbl,
        short_tag,
        color="#d62828",
        fontsize=9.5,
        fontweight="bold",
        zorder=9,
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.84),
    )
    cbar = fig.colorbar(cf, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label(r"$-\log_{10} p$", fontsize=9.5)
    cbar.ax.tick_params(labelsize=8.5)
    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlabel(wm_lbl, fontsize=10)
    ax2.set_ylabel(task_lbl, fontsize=10)
    ax2.tick_params(labelsize=8.5)

    # ------------------------------------------------------------------
    # Panel 3: Sharp 1D Slices (Chang et al. Fig 3 R)
    # ------------------------------------------------------------------
    ax3 = fig.add_subplot(1, 3, 3)
    ax3.plot(sc_hi, nlp_w_hi, color="#E06C4F", linewidth=2.4, label=wm_leg, zorder=4)
    ax3.plot(sc_hi, nlp_t_hi, color="#4EA89B", linewidth=2.4, label=task_leg, zorder=3)
    ax3.scatter(
        [0.0],
        [c_nlp],
        color="#e63946",
        s=210,
        marker="*",
        zorder=6,
        edgecolors="white",
        linewidths=1.1,
    )
    ax3.set_xlim(float(sc[0]), float(sc[-1]))
    ax3.set_ylim(-0.02 * z_cap, z_cap * 1.08)
    ax3.set_xlabel(r"Perturbation magnitude ($L_2$)", fontsize=10)
    ax3.set_ylabel(r"$-\log_{10} p$", fontsize=10)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.tick_params(labelsize=8.5)
    ax3.legend(loc="upper right", fontsize=8.8, frameon=True, framealpha=0.92, edgecolor="#dddddd")

    if show_title:
        mode_str = "own-axis" if own_axis else "shared-wm-axis"
        fig.suptitle(
            f"{label}  [{mode_str} | R={abs(float(t_wm[-1])):.0f}/{abs(float(sc[-1])):.0f} | "
            f"center $-\\log_{{10}}p={c_nlp:.2f}$, $z={c_z:+.2f}$, raw max2D={float(nlp_2d_raw.max()):.1f}]",
            fontsize=11.5,
            fontweight="bold",
            y=0.985,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.94])
    else:
        plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def render_comparison_grid(
    *,
    entries: list[tuple[str, str, str, dict[str, Any]]],
    out_path: Path,
    vmax: float,
    own_axis: bool,
    smooth_sigma_2d: float = 0.85,
    smooth_sigma_1d: float = 1.2,
    upsample_factor: int = 3,
    elev: float = 24.0,
    azim: float = -48.0,
) -> None:
    """Side-by-side 3-row (3D / 2D / 1D) comparison across models on identical (R, vmax)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm

    n = len(entries)
    if n == 0:
        return
    z_cap = max(float(vmax), 10.0)
    z_floor = z_cap * 1.06

    fig = plt.figure(figsize=(4.2 * n, 11.2), dpi=240, facecolor="white")
    wm_lbl = r"own residual $\hat{w}_m$ ($L_2$)" if own_axis else r"watermark dir. $\hat{w}$ ($L_2$)"
    task_lbl = r"task dir. $\hat{d}_{\mathrm{task}}$ ($L_2$)"

    for idx, (mname, label, short_tag, data) in enumerate(entries):
        t_wm = np.asarray(data["t_wm_grid"], dtype=np.float64)
        t_task = np.asarray(data["t_task_grid"], dtype=np.float64)
        nlp_2d_raw = np.asarray(data["nlp_2d"], dtype=np.float64)
        sc = np.asarray(data["slice_coords"], dtype=np.float64)
        nlp_w_raw = np.asarray(data["nlp_wm_1d"], dtype=np.float64)
        nlp_t_raw = np.asarray(data["nlp_task_1d"], dtype=np.float64)
        c_nlp = float(data["center_nlp"])
        c_z = float(data["center_z"])

        z_sm = smooth_2d(nlp_2d_raw, smooth_sigma_2d)
        t_wm_hi, t_task_hi, z_hi = upsample_2d(t_wm, t_task, z_sm, factor=upsample_factor)
        W_hi, T_hi = np.meshgrid(t_wm_hi, t_task_hi)
        sc_hi, nlp_w_hi = upsample_1d(sc, smooth_1d(nlp_w_raw, smooth_sigma_1d), factor=4)
        _, nlp_t_hi = upsample_1d(sc, smooth_1d(nlp_t_raw, smooth_sigma_1d), factor=4)

        # Row 1: 3D surface
        ax1 = fig.add_subplot(3, n, idx + 1, projection="3d")
        ax1.set_facecolor("white")
        for axis in (ax1.xaxis, ax1.yaxis, ax1.zaxis):
            axis.pane.fill = False
            axis.pane.set_edgecolor((0.86, 0.86, 0.86, 0.8))
            axis._axinfo["grid"]["color"] = (0.80, 0.80, 0.80, 0.45)
            axis._axinfo["grid"]["linewidth"] = 0.45
        ax1.contourf(
            W_hi,
            T_hi,
            np.clip(z_hi, 0.0, z_cap),
            zdir="z",
            offset=z_floor,
            levels=np.linspace(0.0, z_cap, 18),
            cmap="viridis_r",
            alpha=0.18,
        )
        ax1.plot_surface(
            W_hi,
            T_hi,
            np.clip(z_hi, 0.0, z_cap),
            cmap=cm.viridis_r,
            vmin=0.0,
            vmax=z_cap,
            linewidth=0.0,
            antialiased=True,
            rcount=120,
            ccount=120,
            alpha=0.92,
            shade=True,
        )
        ax1.set_xlim(float(t_wm[0]), float(t_wm[-1]))
        ax1.set_ylim(float(t_task[0]), float(t_task[-1]))
        ax1.set_zlim(z_floor, 0.0)
        ax1.view_init(elev=elev, azim=azim)
        ax1.set_title(f"{label}\ncenter $z={c_z:+.2f}$ ($-\\log_{{10}}p={c_nlp:.2f}$)", fontsize=10, fontweight="bold", pad=4)
        ax1.tick_params(labelsize=7.5, pad=1)
        if idx == 0:
            ax1.set_zlabel(r"$-\log_{10} p$", fontsize=8.5, labelpad=4)

        # Row 2: 2D contour
        ax2 = fig.add_subplot(3, n, n + idx + 1)
        levels_2d = np.linspace(0.0, z_cap, 36)
        cf = ax2.contourf(W_hi, T_hi, np.clip(z_hi, 0.0, z_cap), levels=levels_2d, cmap="viridis_r", extend="max")
        ax2.contour(W_hi, T_hi, np.clip(z_hi, 0.0, z_cap), levels=levels_2d[::4], colors="white", linewidths=0.3, alpha=0.22)
        ax2.scatter([0.0], [0.0], color="#e63946", s=190, marker="*", zorder=8, edgecolors="white", linewidths=1.0)
        dx_lbl = 0.05 * (float(t_wm[-1]) - float(t_wm[0]))
        dy_lbl = -0.07 * (float(t_task[-1]) - float(t_task[0]))
        ax2.text(
            dx_lbl,
            dy_lbl,
            short_tag,
            color="#d62828",
            fontsize=8.5,
            fontweight="bold",
            zorder=9,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82),
        )
        ax2.set_aspect("equal", adjustable="box")
        ax2.set_xlabel(wm_lbl, fontsize=8.5)
        if idx == 0:
            ax2.set_ylabel(task_lbl, fontsize=8.5)
        ax2.tick_params(labelsize=8)
        if idx == n - 1:
            cbar = fig.colorbar(cf, ax=ax2, fraction=0.048, pad=0.04)
            cbar.set_label(r"$-\log_{10} p$", fontsize=8.5)
            cbar.ax.tick_params(labelsize=7.5)

        # Row 3: 1D slices
        ax3 = fig.add_subplot(3, n, 2 * n + idx + 1)
        ax3.plot(sc_hi, nlp_w_hi, color="#E06C4F", linewidth=2.2, label=r"watermark/res. $\hat{w}$")
        ax3.plot(sc_hi, nlp_t_hi, color="#4EA89B", linewidth=2.2, label=r"task dir. $\hat{d}_{\mathrm{task}}$")
        ax3.scatter([0.0], [c_nlp], color="#e63946", s=160, marker="*", zorder=6, edgecolors="white", linewidths=1.0)
        ax3.set_xlim(float(sc[0]), float(sc[-1]))
        ax3.set_ylim(-0.02 * z_cap, z_cap * 1.08)
        ax3.set_xlabel(r"Perturbation ($L_2$)", fontsize=8.5)
        if idx == 0:
            ax3.set_ylabel(r"$-\log_{10} p$", fontsize=8.5)
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)
        ax3.tick_params(labelsize=8)
        if idx == 0:
            ax3.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.92, edgecolor="#dddddd")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", type=Path, default=Path("wm_basin_work"))
    p.add_argument("--cache-subdir", type=str, default="basin_grids_fig3_sharp")
    p.add_argument("--out-dir", type=Path, default=Path("wm_basin/results/fig3_sharp"))
    p.add_argument("--teacher-model", type=str, default="/app/public_models/Qwen2.5-14B-Instruct")
    p.add_argument("--traces-path", type=Path, default=None)
    p.add_argument("--ref-model", type=str, default="wd_d3f_01_vanilla", help="Reference watermarked model for Eq.(1) & auto-probe")
    p.add_argument("--task-ctrl", type=str, default="clean_gad_control", help="Clean task control for Delta_task")
    p.add_argument(
        "--models",
        nargs="+",
        default=[
            "wd_d3f_01_vanilla",
            "wd_11_matched_b8_k1_s42",
            "wd_11_matched_b8_k1_pool128_s42",
            "clean_warmup_control",
        ],
    )
    p.add_argument(
        "--extra-model",
        action="append",
        default=[],
        help="Register custom checkpoint as name=path (can be repeated)",
    )
    p.add_argument("--shared-axis", action="store_true", help="Use shared ref u_wm instead of per-model --own-axis")
    p.add_argument("--radius-2d", type=str, default="75", help="2D L2 scan radius (default 75, or 'auto')")
    p.add_argument("--radius-1d", type=str, default="150", help="1D L2 slice radius (default 150, or 'auto')")
    p.add_argument("--probe-max", type=float, default=100.0)
    p.add_argument("--grid-n", type=int, default=41, help="2D grid resolution per axis (default 41 -> 1681 pts)")
    p.add_argument("--slice-n", type=int, default=121, help="1D slice resolution per axis (default 121)")
    p.add_argument("--num-traces", type=int, default=128)
    p.add_argument("--max-prompt-tokens", type=int, default=512)
    p.add_argument("--max-response-tokens", type=int, default=256)
    p.add_argument("--eval-batch-size", type=int, default=24)
    p.add_argument("--hash-key", type=int, default=DEFAULT_TRUE_KEY)
    p.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    p.add_argument("--vmax", type=float, default=None, help="Optional fixed Z/colorbar max (default: unified group max)")
    p.add_argument("--smooth-sigma-2d", type=float, default=0.85, help="Visual Gaussian smoothing sigma for 2D/3D (0=raw)")
    p.add_argument("--smooth-sigma-1d", type=float, default=1.2, help="Visual Gaussian smoothing sigma for 1D (0=raw)")
    p.add_argument("--upsample-factor", type=int, default=3)
    p.add_argument("--elev", type=float, default=24.0)
    p.add_argument("--azim", type=float, default=-48.0)
    p.add_argument("--only-plot", action="store_true", help="CPU-only re-plot from cached .npz files")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--self-test", action="store_true", help="Run synthetic CPU rendering check and exit")
    return p.parse_args()


def _run_synthetic_self_test(out_dir: Path) -> None:
    """Verify rendering pipeline on CPU with a synthetic sharp canyon + flat clean surface."""
    t2 = np.linspace(-40.0, 40.0, 41)
    s1 = np.linspace(-80.0, 80.0, 121)
    W, T = np.meshgrid(t2, t2)
    # Synthetic narrow canyon along w (centered at +4, width ~3.5) and wide along task (width ~22)
    z_wm = 68.0 * np.exp(-0.5 * ((W - 4.0) / 3.2) ** 2 - 0.5 * (T / 22.0) ** 2)
    rng = np.random.default_rng(42)
    z_wm = np.maximum(0.0, z_wm + rng.normal(0.0, 0.35, size=z_wm.shape))
    w1 = 68.0 * np.exp(-0.5 * ((s1 - 4.0) / 3.2) ** 2)
    t1 = 22.0 * np.exp(-0.5 * (s1 / 22.0) ** 2)
    d_wm = {
        "t_wm_grid": t2,
        "t_task_grid": t2,
        "nlp_2d": z_wm,
        "slice_coords": s1,
        "nlp_wm_1d": w1,
        "nlp_task_1d": t1,
        "center_nlp": 21.5,
        "center_z": 9.8,
    }
    d_clean = {
        "t_wm_grid": t2,
        "t_task_grid": t2,
        "nlp_2d": np.abs(rng.normal(0.4, 0.25, size=z_wm.shape)),
        "slice_coords": s1,
        "nlp_wm_1d": np.abs(rng.normal(0.4, 0.2, size=s1.shape)),
        "nlp_task_1d": np.abs(rng.normal(0.4, 0.2, size=s1.shape)),
        "center_nlp": 0.48,
        "center_z": 0.43,
    }
    p_wm = out_dir / "selftest_sharp_wm.png"
    p_cmp = out_dir / "selftest_sharp_comparison.png"
    render_fig3_sharp(
        label="Synthetic Watermarked Canyon",
        short_tag=r"$\theta_{\mathrm{wm}}$",
        data=d_wm,
        out_path=p_wm,
        vmax=70.0,
        own_axis=False,
    )
    render_comparison_grid(
        entries=[
            ("wm", "Vanilla SFT (Synthetic)", r"$\theta_{\mathrm{wm}}$", d_wm),
            ("clean", "Matched Distill. (Synthetic)", r"$\theta_{\mathrm{matched}}$", d_clean),
        ],
        out_path=p_cmp,
        vmax=70.0,
        own_axis=True,
    )
    assert p_wm.exists() and p_wm.stat().st_size > 10_000
    assert p_cmp.exists() and p_cmp.stat().st_size > 10_000
    print(f"[15_plot_fig3_sharp self-test PASSED] -> {p_wm} & {p_cmp}", flush=True)


def main() -> None:
    args = parse_args()
    if args.self_test:
        _run_synthetic_self_test(args.out_dir)
        return

    mod11 = load_mod11()
    registry: dict[str, dict[str, str]] = {k: dict(v) for k, v in mod11.DEFAULT_MODELS.items()}
    for name, overrides in EXTRA_BUILTIN_MODELS.items():
        if name in registry:
            registry[name].update(overrides)
        else:
            registry[name] = dict(overrides)
    for item in args.extra_model:
        if "=" not in item:
            raise ValueError(f"--extra-model expects name=path, got: {item}")
        name, path = item.split("=", 1)
        registry[name.strip()] = {
            "path": path.strip(),
            "group": "custom",
            "label": name.strip(),
            "short_tag": r"$\theta_{\mathrm{m}}$",
        }

    own_axis = not args.shared_axis
    cache_dir = args.work_dir / args.cache_subdir
    cache_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    probe_json = args.out_dir / "probe_radius.json"
    probe_info: dict[str, Any] | None = None

    need_gpu = False
    if not args.only_plot:
        for m in args.models:
            cf = cache_dir / f"{'own' if own_axis else 'shared'}__{m}.npz"
            if args.overwrite or not cf.exists():
                need_gpu = True
                break

    r2d_val = None if args.radius_2d.lower() == "auto" else float(args.radius_2d)
    r1d_val = None if args.radius_1d.lower() == "auto" else float(args.radius_1d)

    all_data: dict[str, dict[str, Any]] = {}
    if need_gpu:
        import torch
        from transformers import AutoTokenizer

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        traces_path = args.traces_path or (args.work_dir / "teacher_bank" / f"key_0000_{args.hash_key}.jsonl")
        teacher_tok = AutoTokenizer.from_pretrained(args.teacher_model, trust_remote_code=True)
        base_path = registry["base_qwen25_05b"]["path"]
        student_tok = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
        if student_tok.pad_token_id is None:
            student_tok.pad_token = student_tok.eos_token

        scorer = mod11.FastOpenWeightKGWScorer(
            traces_path=traces_path,
            tokenizer=student_tok,
            vocab_size=len(teacher_tok),
            hash_key=args.hash_key,
            gamma=args.gamma,
            num_traces=args.num_traces,
            max_prompt_tokens=args.max_prompt_tokens,
            max_response_tokens=args.max_response_tokens,
            batch_size=args.eval_batch_size,
            device=device,
        )

        print(f"[fig3_sharp] Loading base, task_ctrl={args.task_ctrl}, ref={args.ref_model} on CPU...", flush=True)
        base_sd = mod11.load_cpu_state_fp32(base_path)
        ctrl_sd = mod11.load_cpu_state_fp32(registry[args.task_ctrl]["path"])
        ref_sd = mod11.load_cpu_state_fp32(registry[args.ref_model]["path"])
        param_keys = sorted(base_sd.keys())
        u_wm_ref, u_task, axes_meta = mod11.build_orthogonal_axes(base_sd, ctrl_sd, ref_sd, param_keys)
        print(
            f"[fig3_sharp] Axes: ||Delta_wm||={axes_meta['norm_wm']:.3f}, ||Delta_task||={axes_meta['norm_task']:.3f}, "
            f"ortho_dot={axes_meta['ortho_dot']:.2e}",
            flush=True,
        )

        if r2d_val is None or r1d_val is None:
            if probe_json.exists() and not args.overwrite:
                probe_info = json.loads(probe_json.read_text(encoding="utf-8"))
                print(f"[fig3_sharp] Reusing saved probe radii -> {probe_json}", flush=True)
            else:
                probe_info = probe_golden_radii(
                    ref_model_path=registry[args.ref_model]["path"],
                    u_wm_cpu=u_wm_ref,
                    u_task_cpu=u_task,
                    param_keys=param_keys,
                    scorer=scorer,
                    mod11=mod11,
                    device=device,
                    probe_max=args.probe_max,
                )
                write_json(probe_json, probe_info)
            if r2d_val is None:
                r2d_val = float(probe_info["chosen_radius_2d"])
            if r1d_val is None:
                r1d_val = float(probe_info["chosen_radius_1d"])

        assert r2d_val is not None and r1d_val is not None
        print(f"[fig3_sharp] Scanning {len(args.models)} models at R_2D=+-{r2d_val:.1f}, R_1D=+-{r1d_val:.1f}...", flush=True)

        for m_idx, mname in enumerate(args.models):
            if mname not in registry:
                raise KeyError(f"Unknown model '{mname}'. Pass --extra-model {mname}=/path/to/hf_model")
            cf = cache_dir / f"{'own' if own_axis else 'shared'}__{mname}.npz"
            if cf.exists() and not args.overwrite:
                d_cached = dict(np.load(cf))
                c_r2 = float(np.max(np.abs(d_cached["t_wm_grid"])))
                c_r1 = float(np.max(np.abs(d_cached["slice_coords"])))
                if abs(c_r2 - r2d_val) <= 1e-2 and abs(c_r1 - r1d_val) <= 1e-2 and d_cached["t_wm_grid"].size == args.grid_n:
                    all_data[mname] = d_cached
                    print(f"[fig3_sharp] Loaded cached grid for {mname} -> {cf}", flush=True)
                    continue

            if own_axis:
                if mname == "base_qwen25_05b":
                    msd = base_sd
                elif mname == args.task_ctrl:
                    msd = ctrl_sd
                elif mname == args.ref_model:
                    msd = ref_sd
                else:
                    msd = mod11.load_cpu_state_fp32(registry[mname]["path"])
                axis_u_wm, res_nrm, used_rand = mod11.build_own_residual_axis(
                    msd, base_sd, u_task, u_wm_ref, param_keys, fallback_seed=20261208 + m_idx * 97
                )
                if mname not in ("base_qwen25_05b", args.task_ctrl, args.ref_model):
                    del msd
                    gc.collect()
                print(
                    f"[fig3_sharp:{mname}] axis={'random_ortho' if used_rand else f'own_residual(norm={res_nrm:.3f})'}",
                    flush=True,
                )
            else:
                axis_u_wm = u_wm_ref

            all_data[mname] = mod11.compute_model_basin(
                model_name=f"sharp/{mname}",
                model_path=registry[mname]["path"],
                u_wm_cpu=axis_u_wm,
                u_task_cpu=u_task,
                param_keys=param_keys,
                scorer=scorer,
                radius_2d=r2d_val,
                radius_1d=r1d_val,
                grid_n=args.grid_n,
                slice_n=args.slice_n,
                cache_path=cf,
                device=device,
            )
    else:
        for mname in args.models:
            cf = cache_dir / f"{'own' if own_axis else 'shared'}__{mname}.npz"
            if not cf.exists():
                raise FileNotFoundError(f"Missing cache for --only-plot: {cf}")
            all_data[mname] = dict(np.load(cf))

    # Unified group vmax across all plotted models (critical for fair visual comparison)
    unified_vmax = (
        float(args.vmax)
        if args.vmax is not None
        else max(
            [
                max(
                    float(d["nlp_2d"].max()),
                    float(d["nlp_wm_1d"].max()),
                    float(d["nlp_task_1d"].max()),
                )
                for d in all_data.values()
            ]
            + [15.0]
        )
    )
    print(f"[fig3_sharp] Rendering figures with unified vmax={unified_vmax:.2f}...", flush=True)

    summary_rows: list[dict[str, Any]] = []
    cmp_entries: list[tuple[str, str, str, dict[str, Any]]] = []
    for mname in args.models:
        data = all_data[mname]
        meta = registry.get(mname, {})
        label = meta.get("label", mname)
        short_tag = meta.get("short_tag", r"$\theta_{\mathrm{m}}$")
        cmp_entries.append((mname, label, short_tag, data))

        # 1. Smooth publication-grade Figure 3 (Chang et al. style)
        render_fig3_sharp(
            label=label,
            short_tag=short_tag,
            data=data,
            out_path=args.out_dir / f"fig3_sharp_{mname}.png",
            vmax=unified_vmax,
            own_axis=own_axis,
            smooth_sigma_2d=args.smooth_sigma_2d,
            smooth_sigma_1d=args.smooth_sigma_1d,
            upsample_factor=args.upsample_factor,
            elev=args.elev,
            azim=args.azim,
        )
        # 2. Raw unsmoothed Figure 3 (exact transparency check)
        render_fig3_sharp(
            label=f"{label} (Raw)",
            short_tag=short_tag,
            data=data,
            out_path=args.out_dir / f"fig3_raw_{mname}.png",
            vmax=unified_vmax,
            own_axis=own_axis,
            smooth_sigma_2d=0.0,
            smooth_sigma_1d=0.0,
            upsample_factor=1,
            elev=args.elev,
            azim=args.azim,
        )

        sc = np.asarray(data["slice_coords"], dtype=np.float64)
        wm_w = mod11.measure_half_width(sc, np.asarray(data["nlp_wm_1d"], dtype=np.float64), threshold=1.301)
        task_w = mod11.measure_half_width(sc, np.asarray(data["nlp_task_1d"], dtype=np.float64), threshold=1.301)
        summary_rows.append(
            {
                "model": mname,
                "label": label,
                "radius_2d": float(np.max(np.abs(data["t_wm_grid"]))),
                "radius_1d": float(np.max(np.abs(sc))),
                "center_z": round(float(data["center_z"]), 4),
                "center_nlp": round(float(data["center_nlp"]), 4),
                "raw_max_2d_nlp": round(float(np.max(data["nlp_2d"])), 4),
                "raw_max_wm_1d_nlp": round(float(np.max(data["nlp_wm_1d"])), 4),
                "raw_max_task_1d_nlp": round(float(np.max(data["nlp_task_1d"])), 4),
                "wm_width_p05": round(float(wm_w), 4),
                "task_width_p05": round(float(task_w), 4),
                "anisotropy_ratio": round(float(task_w / wm_w), 3) if wm_w > 1e-6 else None,
            }
        )

    render_comparison_grid(
        entries=cmp_entries,
        out_path=args.out_dir / "comparison_fig3_sharp.png",
        vmax=unified_vmax,
        own_axis=own_axis,
        smooth_sigma_2d=args.smooth_sigma_2d,
        smooth_sigma_1d=args.smooth_sigma_1d,
        upsample_factor=args.upsample_factor,
        elev=args.elev,
        azim=args.azim,
    )

    write_json(
        args.out_dir / "fig3_sharp_summary.json",
        {
            "own_axis": own_axis,
            "ref_model": args.ref_model,
            "task_ctrl": args.task_ctrl,
            "unified_vmax": unified_vmax,
            "smooth_sigma_2d": args.smooth_sigma_2d,
            "smooth_sigma_1d": args.smooth_sigma_1d,
            "probe_info": probe_info,
            "models": summary_rows,
        },
    )
    md_lines = [
        "# Wide-Radius Sharp Watermark Basin Summary (Chang et al. Fig. 3 Style)",
        "",
        f"- Axis mode: `{'own-axis' if own_axis else 'shared-wm-axis'}` | Ref: `{args.ref_model}` | Task ctrl: `{args.task_ctrl}` | Unified `vmax = {unified_vmax:.2f}`",
        "",
        "| Model | `R_2D / R_1D` | `Center z` | `Center -log10p` | `Raw Max 2D` | `Raw Max WM 1D` | `WM Width (p<=0.05)` | `Task Width (p<=0.05)` | `Task/WM Ratio` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        rat = f"{r['anisotropy_ratio']:.2f}x" if r["anisotropy_ratio"] is not None else "—"
        md_lines.append(
            f"| `{r['model']}` ({r['label']}) | `±{r['radius_2d']:.0f} / ±{r['radius_1d']:.0f}` | "
            f"{r['center_z']:+.2f} | {r['center_nlp']:.2f} | {r['raw_max_2d_nlp']:.2f} | "
            f"{r['raw_max_wm_1d_nlp']:.2f} | {r['wm_width_p05']:.2f} | {r['task_width_p05']:.2f} | {rat} |"
        )
    (args.out_dir / "fig3_sharp_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines), flush=True)
    print(f"[fig3_sharp] ALL DONE -> {args.out_dir}/comparison_fig3_sharp.png", flush=True)


if __name__ == "__main__":
    main()
