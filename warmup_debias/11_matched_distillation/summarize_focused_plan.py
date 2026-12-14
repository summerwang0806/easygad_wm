#!/usr/bin/env python3
"""Render a compact decision table for the 4 focused experiments (Stop Loss & Unmatched Tokens)."""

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


MODELS_ORDERED = [
    ("Clean SFT (Ref)", "sft_u_clean_s42", "diagnostics/results/unified_sft/sft_u_clean_s42"),
    ("Vanilla SFT (Ref)", "sft_u_vanilla_s42", "diagnostics/results/unified_sft/sft_u_vanilla_s42"),
    ("M1 (Existing)", "wd_11_matched_b8_k1_s42", "diagnostics/results/matched_distillation/wd_11_matched_b8_k1_s42"),
    ("M1 w/o Stop (New #2)", "wd_11_matched_b8_k1_sw0_s42", "diagnostics/results/matched_distillation/wd_11_matched_b8_k1_sw0_s42"),
    ("Pair-Weighted Masked SFT (New #3)", "wd_11_masked_pwce_b8_k1_s42", "diagnostics/results/matched_distillation/wd_11_masked_pwce_b8_k1_s42"),
    ("M1 + Unmatched CE (New #4)", "wd_11_matched_unmce1_b8_k1_s42", "diagnostics/results/matched_distillation/wd_11_matched_unmce1_b8_k1_s42"),
    ("M1+M2 B8 P128 (Existing)", "wd_11_matched_b8_k1_pool128_s42", "diagnostics/results/matched_distillation/wd_11_matched_b8_k1_pool128_s42"),
    ("M1+M2 B16 P256 K4 (Existing)", "wd_11_matched_b16_k4_pool256_lr1.5e-6_s42", "diagnostics/results/matched_distillation/wd_11_matched_b16_k4_pool256_lr1.5e-6_s42"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "diagnostics/results/matched_distillation/focused_ablation",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sum_fast = _load_module("sum_fast_mod", "warmup_debias/11_matched_distillation/summarize_fast.py")
    diag_nll = _load_module("diag_nll_mod", "warmup_debias/11_matched_distillation/diag_stratified_nll.py")

    rows: list[dict[str, Any]] = []
    for label, mname, rel_dir in MODELS_ORDERED:
        mdir = REPO_ROOT / rel_dir
        rec = _read_json(mdir / "eval_record.json") or {}
        ts = _read_json(mdir / "train_summary.json") or {}
        bb = _read_json(args.out_dir / "single_bb" / mname / "single_model_bb.json") or {}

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

        rows.append(
            {
                "label": label,
                "model_name": mname,
                "coverage_pct": (100.0 * ts["overall_coverage_rate"]) if "overall_coverage_rate" in ts else None,
                "mean_gnorm": ts.get("mean_grad_norm"),
                "clip_pct": (100.0 * ts["grad_clip_rate"]) if "grad_clip_rate" in ts else None,
                "wm_rank": f"{wb['rank']}/{wb['num_keys']}" if "rank" in wb and "num_keys" in wb else "—",
                "wm_z": wb.get("z_score"),
                "sander_z": sd.get("z_score"),
                "ow_orig_z": ow_orig.get("center_z"),
                "ow_train_z": ow_train.get("center_z"),
                "basin_center_z": bg.get("center_z"),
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
            }
        )

    lines: list[str] = []
    lines.append("# 聚焦实验决策汇总（Stop Loss 必要性 & 未配对 53.2% Token 处理）")
    lines.append("")
    lines.append(f"- Generated (UTC): `{datetime.now(timezone.utc).isoformat()}`")
    lines.append("- Model: `Qwen2.5-0.5B`, KGW `simple_1` ($\\gamma=0.5, \\delta=3.0$), `B=8, K=1, lr=1e-6, 1 epoch, seed=42`")
    lines.append("- Single-model black-box protocol: `500 prompts × 4 responses` (1 model-level WM-Basin Rank/z + Sander '24 z)")
    lines.append("")

    lines.append("## 1. 水印迁移对比（单模型黑盒 + 白盒 OW + 盆地几何）")
    lines.append("")
    lines.append("| 模型 | 覆盖率 | WM-Basin Rank/200 | WM-Basin z | Sander '24 z | OW Orig z | OW Train z | 盆地中心 z | Mean gnorm (Clip%) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        gn_str = (
            f"{r['mean_gnorm']:.3f} ({r['clip_pct']:.0f}%)"
            if r["mean_gnorm"] is not None and r["clip_pct"] is not None
            else "—"
        )
        lines.append(
            f"| {r['label']} | {_fmt(r['coverage_pct'], '.2f', '%')} | {r['wm_rank']} "
            f"| {_fmt(r['wm_z'], '+.2f')} | {_fmt(r['sander_z'], '+.2f')} "
            f"| {_fmt(r['ow_orig_z'], '+.2f')} | {_fmt(r['ow_train_z'], '+.2f')} "
            f"| {_fmt(r['basin_center_z'], '+.2f')} | {gn_str} |"
        )
    lines.append("")

    lines.append("## 2. 停止行为、生成质量与通用能力（LAMBADA 记于末列作诊断参照）")
    lines.append("")
    lines.append("| 模型 | EOS 正常结束率 ↑ | 截断率 ↓ | 平均长度 | Seq-Rep-3 ↓ | 严重重复 ↓ | ROUGE-L (14B) ↑ | ROUGE-L (Human) ↑ | 4-Task Avg ↑ | LAMBADA Acc / PPL |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        lam = (
            f"{r['lambada_acc']:.2f} / {r['lambada_ppl']:.2f}"
            if r["lambada_acc"] is not None and r["lambada_ppl"] is not None
            else "—"
        )
        lines.append(
            f"| {r['label']} | {_fmt(r['eos_end_pct'], '.2f', '%')} | {_fmt(r['trunc_pct'], '.2f', '%')} "
            f"| {_fmt(r['mean_len'], '.1f')} | {r['seq_rep3']} | {r['severe_rep']} "
            f"| {r['rouge_14b']} | {r['rouge_human']} | {_fmt(r['avg4'], '.2f')} | {lam} |"
        )
    lines.append("")

    out_md = args.out_dir / "FOCUSED_ABLATION_SUMMARY.md"
    out_json = args.out_dir / "focused_ablation_summary.json"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out_json.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[focused_summary] Wrote {out_md}", flush=True)


if __name__ == "__main__":
    main()
