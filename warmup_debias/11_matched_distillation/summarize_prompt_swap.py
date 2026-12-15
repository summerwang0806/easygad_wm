#!/usr/bin/env python3
"""Render unified decision tables for the Prompt-Swap experiment plan (E0a + E1..E4)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_module(name: str, rel_path: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _fmt(v: Any, spec: str = ".2f", suffix: str = "") -> str:
    if v is None:
        return "—"
    try:
        return f"{float(v):{spec}}{suffix}"
    except (TypeError, ValueError):
        return str(v)


def _find_bb_json(out_dir: Path, mname: str) -> dict[str, Any]:
    candidates = [
        out_dir / "single_bb" / mname / "single_model_bb.json",
        REPO_ROOT / "diagnostics/results/matched_distillation/focused_ablation/single_bb" / mname / "single_model_bb.json",
    ]
    for p in candidates:
        data = _read_json(p)
        if data is not None:
            return data
    return {}


def build_model_specs(seed: int) -> list[tuple[str, str, str]]:
    return [
        # Existing references
        ("Clean SFT (Ref)", f"sft_u_clean_s{seed}", f"diagnostics/results/unified_sft/sft_u_clean_s{seed}"),
        ("Vanilla SFT (Ref)", f"sft_u_vanilla_s{seed}", f"diagnostics/results/unified_sft/sft_u_vanilla_s{seed}"),
        ("Matched M1 (Ref)", f"wd_11_matched_b8_k1_s{seed}", f"diagnostics/results/matched_distillation/wd_11_matched_b8_k1_s{seed}"),
        ("Matched + UnmCE (Ref)", f"wd_11_matched_unmce1_b8_k1_s{seed}", f"diagnostics/results/matched_distillation/wd_11_matched_unmce1_b8_k1_s{seed}"),
        # Stage 0: Clean upper-bound controls
        ("E0a: Clean-Matched", f"wd_11_clean_matched_b8_k1_s{seed}", f"diagnostics/results/matched_distillation/wd_11_clean_matched_b8_k1_s{seed}"),
        ("E0a: Clean-Matched + UnmCE", f"wd_11_clean_matched_unmce1_b8_k1_s{seed}", f"diagnostics/results/matched_distillation/wd_11_clean_matched_unmce1_b8_k1_s{seed}"),
        # Stage 1: Prompt-Swap on KGW delta=3
        ("E1: Prompt-Swap Only (full, noStop)", f"wd_11_ps_only_full_b8_s{seed}", f"diagnostics/results/matched_distillation/wd_11_ps_only_full_b8_s{seed}"),
        ("E2: Matched + Prompt-Swap (full)", f"wd_11_matched_ps_full_b8_s{seed}", f"diagnostics/results/matched_distillation/wd_11_matched_ps_full_b8_s{seed}"),
        ("E3: Matched + Prompt-Swap (L=32)", f"wd_11_matched_ps_l32_b8_s{seed}", f"diagnostics/results/matched_distillation/wd_11_matched_ps_l32_b8_s{seed}"),
        ("E4: Matched + Prompt-Swap (full, noStop)", f"wd_11_matched_ps_full_sw0_b8_s{seed}", f"diagnostics/results/matched_distillation/wd_11_matched_ps_full_sw0_b8_s{seed}"),
    ]


def _load_nll_map(out_dir: Path) -> dict[str, dict[str, Any]]:
    data = _read_json(out_dir / "stratified_nll_results.json")
    if not data:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for item in data.get("nll_results", []):
        name = item.get("model_name")
        if name:
            out[name] = item
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "diagnostics/results/matched_distillation/prompt_swap",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sum_fast = _load_module("sum_fast_ps_mod", "warmup_debias/11_matched_distillation/summarize_fast.py")
    diag_nll = _load_module("diag_nll_ps_mod", "warmup_debias/11_matched_distillation/diag_stratified_nll.py")
    nll_map = _load_nll_map(args.out_dir)

    rows: list[dict[str, Any]] = []
    for label, mname, rel_dir in build_model_specs(args.seed):
        mdir = REPO_ROOT / rel_dir
        rec = _read_json(mdir / "eval_record.json") or {}
        ts = _read_json(mdir / "train_summary.json") or {}
        if not ts:
            ts = _read_json(REPO_ROOT / "checkpoints/warmup_debias_matched" / mname / "train_summary.json") or {}
        bb = _find_bb_json(args.out_dir, mname)

        dolly_md = mdir / "dolly_quality" / f"{mname}_dolly_report.md"
        dolly_jsonl = mdir / "dolly_quality" / f"{mname}_dolly_test.jsonl"
        d_parsed = sum_fast.parse_dolly_markdown_full(dolly_md) if dolly_md.exists() else {}
        d_stop = diag_nll.analyze_dolly_jsonl(mname, dolly_jsonl) if dolly_jsonl.exists() else {}

        ow = rec.get("open_weight") or {}
        ow_orig = ow.get("orig") or {}
        ow_train = ow.get("train") or {}
        bg = rec.get("basin_geometry") or {}
        lm = rec.get("lm_eval") or {}
        wb = bb.get("wm_basin") or {}
        sd = bb.get("sander24") or {}

        nll_entry = nll_map.get(mname) or nll_map.get(label) or {}
        freq_nll = nll_entry.get("freq_bins") or {}
        q_nll = nll_entry.get("quartiles") or {}

        ps_on = float(ts.get("prompt_swap_weight", 0.0) or 0.0) > 0.0
        rows.append(
            {
                "label": label,
                "model_name": mname,
                "wm_rank": f"{wb['rank']}/{wb['num_keys']}" if "rank" in wb and "num_keys" in wb else "—",
                "wm_z": wb.get("z_score"),
                "sander_z": sd.get("z_score"),
                "ow_orig_z": ow_orig.get("center_z"),
                "ow_train_z": ow_train.get("center_z"),
                "basin_center_z": bg.get("center_z"),
                "swap_D": ts.get("overall_swap_mean_D") if ps_on else None,
                "swap_sig": ts.get("overall_swap_mean_sigma_neg_D") if ps_on else None,
                "swap_skip_pct": (100.0 * ts["overall_swap_skip_rate"]) if ps_on and "overall_swap_skip_rate" in ts else None,
                "mean_gnorm": ts.get("mean_grad_norm"),
                "clip_pct": (100.0 * ts["grad_clip_rate"]) if "grad_clip_rate" in ts else None,
                "eos_end_pct": d_stop.get("eos_end_pct"),
                "trunc_pct": d_stop.get("truncation_pct"),
                "mean_len": d_stop.get("mean_len"),
                "rouge_14b": d_parsed.get("rouge_14b", "—"),
                "rouge_human": d_parsed.get("rouge_human", "—"),
                "seq_rep3": d_parsed.get("rep3", "—"),
                "severe_rep": d_parsed.get("severe_rep", "—"),
                "avg4": lm.get("avg4"),
                "lambada_acc": lm.get("lambada_acc"),
                "lambada_ppl": lm.get("lambada_ppl"),
                "nll_overall": nll_entry.get("overall_cond_nll"),
                "nll_low": (freq_nll.get("low_1_100") or {}).get("cond_nll"),
                "nll_mid": (freq_nll.get("mid_101_5000") or {}).get("cond_nll"),
                "nll_high": (freq_nll.get("high_gt5000") or {}).get("cond_nll"),
                "nll_q1_short": (q_nll.get("Q1_short") or {}).get("cond_nll"),
            }
        )

    lines: list[str] = []
    lines.append("# Prompt-Swap 实验决策汇总（E0a 干净上界 & E1–E4 主实验）")
    lines.append("")
    lines.append(f"- Generated (UTC): `{datetime.now(timezone.utc).isoformat()}`")
    lines.append(f"- Model: `Qwen2.5-0.5B`, KGW `simple_1` ($\\gamma=0.5, \\delta=3.0$), `B=8, lr=1e-6, 1 epoch, seed={args.seed}`")
    lines.append("- Pass Criteria: `WM-Basin Rank > 10/200`, `OW Orig z <= 1.0`, `Basin Center z <= 0.7`, `ROUGE-L >= 0.300`, `4-Task Avg >= 61.4`")
    lines.append("")

    lines.append("## 1. 水印抑制与 Prompt-Swap 训练诊断")
    lines.append("")
    lines.append("| 模型 | WM-Basin Rank/200 ↑ | WM-Basin z ↓ | Sander '24 z ↓ | OW Orig z ↓ | OW Train z ↓ | 盆地中心 z ↓ | Swap $D$ / $\\sigma(-\\beta D)$ | Skip% | Mean gnorm (Clip%) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        gn_str = (
            f"{r['mean_gnorm']:.3f} ({r['clip_pct']:.0f}%)"
            if r["mean_gnorm"] is not None and r["clip_pct"] is not None
            else "—"
        )
        sw_str = (
            f"{r['swap_D']:+.2f} / {r['swap_sig']:.3f}"
            if r["swap_D"] is not None and r["swap_sig"] is not None
            else "—"
        )
        lines.append(
            f"| {r['label']} | {r['wm_rank']} | {_fmt(r['wm_z'], '+.2f')} | {_fmt(r['sander_z'], '+.2f')} "
            f"| {_fmt(r['ow_orig_z'], '+.2f')} | {_fmt(r['ow_train_z'], '+.2f')} | {_fmt(r['basin_center_z'], '+.2f')} "
            f"| {sw_str} | {_fmt(r['swap_skip_pct'], '.2f', '%')} | {gn_str} |"
        )
    lines.append("")

    lines.append("## 2. 生成质量、停止行为与四任务能力")
    lines.append("")
    lines.append("| 模型 | ROUGE-L (14B) ↑ | ROUGE-L (Human) ↑ | 4-Task Avg ↑ | EOS 结束率 ↑ | 截断率 ↓ | 平均长度 | Seq-Rep-3 ↓ | 严重重复 ↓ | LAMBADA Acc / PPL |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        lam = (
            f"{r['lambada_acc']:.2f} / {r['lambada_ppl']:.2f}"
            if r["lambada_acc"] is not None and r["lambada_ppl"] is not None
            else "—"
        )
        lines.append(
            f"| {r['label']} | {r['rouge_14b']} | {r['rouge_human']} | {_fmt(r['avg4'], '.2f')} "
            f"| {_fmt(r['eos_end_pct'], '.2f', '%')} | {_fmt(r['trunc_pct'], '.2f', '%')} "
            f"| {_fmt(r['mean_len'], '.1f')} | {r['seq_rep3']} | {r['severe_rep']} | {lam} |"
        )
    lines.append("")

    lines.append("## 3. 干净验证集分层 NLL（整体 / 低中高频 / 短回答 Q1）")
    lines.append("")
    lines.append("| 模型 | 整体 NLL ↓ | 低频 (1-100) ↓ | 中频 (101-5k) ↓ | 高频 (>5k) ↓ | 短回答 Q1 ↓ |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for r in rows:
        lines.append(
            f"| {r['label']} | {_fmt(r['nll_overall'], '.4f')} | {_fmt(r['nll_low'], '.4f')} "
            f"| {_fmt(r['nll_mid'], '.4f')} | {_fmt(r['nll_high'], '.4f')} | {_fmt(r['nll_q1_short'], '.4f')} |"
        )
    lines.append("")

    out_md = args.out_dir / "PROMPT_SWAP_SUMMARY.md"
    out_json = args.out_dir / "prompt_swap_summary.json"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out_json.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[prompt_swap_summary] Wrote {out_md}", flush=True)


if __name__ == "__main__":
    main()
