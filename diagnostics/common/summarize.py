#!/usr/bin/env python3
"""Aggregate per-model/per-seed eval_record.json files into JSON + Markdown tables.

Features:
  - Groups records by `group` (reporting mean +/- std across seeds, plus seed count).
  - Emits both grouped summary tables and per-seed detail tables.
  - Always includes the multi-detector worst-case column (Worst Unseen & Worst All).
  - Always records protocol metadata: seeds, reference origin, task control, scan radii,
    and pinned lm_eval settings (few-shot, batch size, seed).
  - Optionally loads read-only reference rows from existing wm_basin/results/* summaries
    for side-by-side comparison without ever modifying existing files.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from diagnostics.common.metrics import (
    aggregate_seed_records,
    compute_worst_case_detector,
    fmt_mean_std,
    fmt_val,
    load_canonical_negative_window_scores,
    summarize_wm_basin_report,
    write_json_atomic,
)


def load_existing_reference_record(model_name: str, results_root: Path) -> dict[str, Any] | None:
    """Read-only lookup of an existing model across wm_basin/results summaries."""
    rec: dict[str, Any] = {
        "model_name": model_name,
        "group": f"ref:{model_name}",
        "seed": "existing",
        "source": "read_only_wm_basin_results",
    }

    mw_path = results_root / "mw100_summary.json"
    if mw_path.exists():
        neg_scores = load_canonical_negative_window_scores(mw_path)
        doc = json.loads(mw_path.read_text(encoding="utf-8"))
        for r in doc.get("multi_window_suspects", []):
            if r.get("suspect_name") == model_name:
                rec["wm_basin"] = summarize_wm_basin_report(r, neg_window_scores=neg_scores)
                break

    sd_path = results_root / "bb_sander24_summary.json"
    if sd_path.exists():
        doc = json.loads(sd_path.read_text(encoding="utf-8"))
        for r in doc.get("results", []):
            if r.get("suspect") == model_name:
                rec["sander24"] = r
                break

    ow_path = results_root / "open_weight_summary.json"
    if ow_path.exists():
        doc = json.loads(ow_path.read_text(encoding="utf-8"))
        for r in doc.get("results", []):
            if r.get("model") == model_name:
                rec["open_weight"] = {"orig": r.get("orig"), "train": r.get("train")}
                break

    for bg_sub in ("basin_plots_unified_r842", "basin_plots_unified_r842_clean_warmup"):
        bg_path = results_root / bg_sub / "basin_geometry_summary.json"
        if not bg_path.exists():
            continue
        doc = json.loads(bg_path.read_text(encoding="utf-8"))
        for key, val in doc.get("models", {}).items():
            if key.endswith(f"/{model_name}"):
                rec["basin_geometry"] = {
                    "center_neg_log10_p": val.get("center_neg_log10_p"),
                    "center_z": val.get("center_z"),
                    "max_2d_neg_log10_p": val.get("max_2d_neg_log10_p"),
                    "radius_2d_L2": val.get("radius_2d_L2"),
                    "radius_1d_L2": val.get("radius_1d_L2"),
                }
                break
        if "basin_geometry" in rec:
            break

    lme_path = REPO_ROOT / "baselines/results/lm_eval_all/summary_table9_lmeval.json"
    if lme_path.exists():
        lme_doc = json.loads(lme_path.read_text(encoding="utf-8"))
        if model_name in lme_doc:
            rec["lm_eval"] = lme_doc[model_name]

    if not any(k in rec for k in ("wm_basin", "sander24", "open_weight", "basin_geometry")):
        return None
    rec["worst_case"] = compute_worst_case_detector(rec)
    return rec


def _dominant_detector(dets: list[str]) -> str:
    if not dets:
        return "—"
    counts: dict[str, int] = defaultdict(int)
    for d in dets:
        counts[d] += 1
    top = max(counts.items(), key=lambda kv: kv[1])[0]
    return top if len(counts) == 1 else f"{top} ({counts[top]}/{len(dets)})"


def render_markdown_summary(
    title: str,
    grouped: dict[str, dict[str, Any]],
    group_order: list[str],
    records: list[dict[str, Any]],
    meta_notes: list[str],
    include_gsm8k: bool = False,
) -> str:
    lines: list[str] = [
        f"# {title}",
        "",
        f"- **Generated (UTC)**: `{datetime.now(timezone.utc).isoformat()}`",
        "- **Scope**: `Qwen2.5-0.5B` student, KGW `simple_1` ($\\gamma=0.5, \\delta=3.0$, $k^\\star=15485863$)",
    ]
    for note in meta_notes:
        lines.append(f"- {note}")
    lines.append("")

    # Table 1: Three-Detector + Worst-Case Summary (mean +/- std across seeds)
    lines.extend(
        [
            "## 1. 三类检测器与多检测器最坏情况汇总（按组 `mean ± std`）",
            "",
            "| Group | Seeds | WM TPR@1/5/10% | WM AUROC | WM Rank/200 (`p_rank`) | WM Pooled $z$ | Sander TPR@5/1/0.1% | Sander $z$ (`-log10p`) | OW-orig TPR@5% (`-log10p`) | OW-train TPR@5% (`-log10p`) | **Worst Unseen `-log10p`** | **Worst All `-log10p`** |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for g in group_order:
        agg = grouped[g]
        m = agg["metrics"]
        wm_tprs = (
            f"{fmt_mean_std(m['wm_tpr_1pct'], '.1f', '%')} / "
            f"{fmt_mean_std(m['wm_tpr_5pct'], '.1f', '%')} / "
            f"{fmt_mean_std(m['wm_tpr_10pct'], '.1f', '%')}"
        )
        wm_rk = f"{fmt_mean_std(m['wm_pooled_rank'], '.1f')} ({fmt_mean_std(m['wm_pooled_p_rank'], '.3f')})"
        sd_tprs = (
            f"{fmt_mean_std(m['sander_tpr_5pct'], '.1f', '%')} / "
            f"{fmt_mean_std(m['sander_tpr_1pct'], '.1f', '%')} / "
            f"{fmt_mean_std(m['sander_tpr_01pct'], '.1f', '%')}"
        )
        sd_z = f"{fmt_mean_std(m['sander_pooled_z'], '+.2f')} ({fmt_mean_std(m['sander_neg_log10_p'], '.2f')})"
        ow_o = f"{fmt_mean_std(m['ow_orig_tpr_5pct'], '.1f', '%')} ({fmt_mean_std(m['ow_orig_neg_log10_p'], '.2f')})"
        ow_t = f"{fmt_mean_std(m['ow_train_tpr_5pct'], '.1f', '%')} ({fmt_mean_std(m['ow_train_neg_log10_p'], '.2f')})"
        wu = f"{fmt_mean_std(m['worst_unseen_neg_log10_p'], '.2f')} [{_dominant_detector(agg['worst_unseen_detectors'])}]"
        wa = f"{fmt_mean_std(m['worst_all_neg_log10_p'], '.2f')} [{_dominant_detector(agg['worst_all_detectors'])}]"
        lines.append(
            f"| `{g}` | {agg['n_seeds']} | {wm_tprs} | {fmt_mean_std(m['wm_auroc'], '.3f')} | {wm_rk} | "
            f"{fmt_mean_std(m['wm_pooled_z'], '+.2f')} | {sd_tprs} | {sd_z} | {ow_o} | {ow_t} | {wu} | {wa} |"
        )
    lines.append("")

    # Table 2: Quality & Downstream Capability (Dolly-500 + lm_eval)
    has_quality = any(r.get("dolly_quality") or r.get("lm_eval") for r in records)
    if has_quality:
        gsm_hdr = " | GSM8K *(0.5B 噪声大，仅作辅助)* |" if include_gsm8k else " |"
        gsm_sep = "---:|" if include_gsm8k else ""
        lines.extend(
            [
                "## 2. 生成质量与通用能力指标（Dolly-500 + `lm_eval`）",
                "",
                f"| Group | Seeds | ROUGE-L (14B) ↑ | ROUGE-L (Human) ↑ | Seq-Rep-3 ↓ | Severe-Rep % ↓ | PPL (Llama-3-8B) ↓ | Avg4 (ARC/HS/PIQA/BoolQ) ↑ | LAMBADA Acc ↑{gsm_hdr}",
                f"|---|---:|---:|---:|---:|---:|---:|---:|---:|{gsm_sep}",
            ]
        )
        for g in group_order:
            agg = grouped[g]
            m = agg["metrics"]
            row = (
                f"| `{g}` | {agg['n_seeds']} | {fmt_mean_std(m['rouge_l_14b_clean'], '.4f')} | "
                f"{fmt_mean_std(m['rouge_l_human'], '.4f')} | {fmt_mean_std(m['seq_rep_3'], '.4f')} | "
                f"{fmt_mean_std(m['severe_rep_pct'], '.2f', '%')} | {fmt_mean_std(m['ppl_llama3_8b'], '.2f')} | "
                f"{fmt_mean_std(m['lmeval_avg4'], '.2f')} | {fmt_mean_std(m['lmeval_lambada_acc'], '.2f')}"
            )
            if include_gsm8k:
                row += f" | {fmt_mean_std(m['lmeval_gsm8k_aux'], '.2f')} |"
            else:
                row += " |"
            lines.append(row)
        lines.append("")

    # Table 3: Weight-Space Geometry & Homologous Displacement
    has_geom = any(r.get("basin_geometry") or r.get("displacement") for r in records)
    if has_geom:
        lines.extend(
            [
                "## 3. 参数空间几何与同源起点位移（统一扫描半径 + 显式参照点）",
                "",
                "| Model / Group | Ref Origin (`ref_origin`) | Task Ctrl | Scan Radii (`R_2D / R_1D`) | Center `-log10p` (`z`) | Max 2D `-log10p` | Total `||Δ||_2` | Along $w$ | Escape % |",
                "|---|---|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for r in records:
            bg = r.get("basin_geometry") or {}
            dp = r.get("displacement") or {}
            if not bg and not dp:
                continue
            ref_o = dp.get("ref_origin") or bg.get("ref_origin") or "—"
            t_ctrl = dp.get("task_ctrl") or bg.get("task_ctrl") or "—"
            radii = (
                f"`{bg['radius_2d_L2']:.2f} / {bg['radius_1d_L2']:.2f}`"
                if bg.get("radius_2d_L2") is not None
                else "—"
            )
            c_str = (
                f"{fmt_val(bg.get('center_neg_log10_p'), '.2f')} ({fmt_val(bg.get('center_z'), '+.2f')})"
                if bg
                else "—"
            )
            lines.append(
                f"| `{r['model_name']}` | `{ref_o}` | `{t_ctrl}` | {radii} | {c_str} | "
                f"{fmt_val(bg.get('max_2d_neg_log10_p'), '.2f')} | {fmt_val(dp.get('total_l2'), '.4f')} | "
                f"{fmt_val(dp.get('along_wm'), '+.4f')} | {fmt_val(dp.get('escape_ratio_pct'), '+.1f', '%')} |"
            )
        lines.append("")

    # Table 4: Per-Seed Detail Breakdown
    lines.extend(
        [
            "## 4. 逐模型 / 逐种子明细",
            "",
            "| Model (`model_name`) | Group | Seed | WM TPR@5% | WM AUROC | WM Rank (`p_rank`) | Sander `-log10p` | OW-orig `-log10p` | OW-train `-log10p` | Worst All `-log10p` |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in records:
        wb = r.get("wm_basin") or {}
        sd = r.get("sander24") or {}
        ow = r.get("open_weight") or {}
        wc = r.get("worst_case") or {}
        rk = (
            f"`{wb['pooled_rank']}/{wb.get('num_keys', 200)}` (`{wb['pooled_p_rank']:.3f}`)"
            if wb.get("pooled_rank") is not None
            else "—"
        )
        wa = (
            f"`{wc['worst_all_neg_log10_p']:.2f}` [{wc['worst_all_detector']}]"
            if wc.get("worst_all_neg_log10_p") is not None
            else "—"
        )
        lines.append(
            f"| `{r['model_name']}` | `{r.get('group', '—')}` | `{r.get('seed', '—')}` | "
            f"{fmt_val(wb.get('tpr_5pct'), '.1f', '%')} | {fmt_val(wb.get('auroc'), '.3f')} | {rk} | "
            f"{fmt_val(sd.get('pooled_neg_log10_p'), '.2f')} | "
            f"{fmt_val((ow.get('orig') or {}).get('neg_log10_p'), '.2f')} | "
            f"{fmt_val((ow.get('train') or {}).get('neg_log10_p'), '.2f')} | {wa} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, required=True, help="Directory containing <model>/eval_record.json")
    p.add_argument(
        "--extra-input-dirs",
        nargs="*",
        type=Path,
        default=[],
        help="Optional extra result dirs to pull read-only baseline groups from (e.g. exp_h3 Clean-UP for H2)",
    )
    p.add_argument(
        "--extra-groups",
        nargs="*",
        default=None,
        help="Optional whitelist of group names to import from --extra-input-dirs",
    )
    p.add_argument("--out-prefix", type=Path, required=True, help="Output path prefix (writes .json and .md)")
    p.add_argument("--title", type=str, default="Diagnostic Experiment Summary")
    p.add_argument(
        "--include-refs",
        nargs="*",
        default=[],
        help="Optional read-only reference models from wm_basin/results/ (e.g. clean_gad_control kgw_delta3_warmup)",
    )
    p.add_argument("--wm-results-root", type=Path, default=REPO_ROOT / "wm_basin/results")
    p.add_argument("--group-order", nargs="*", default=None)
    p.add_argument("--include-gsm8k", action="store_true")
    p.add_argument("--note", action="append", default=[], help="Extra metadata note(s) printed in header")
    args = p.parse_args(argv)

    records: list[dict[str, Any]] = []
    for ref_name in args.include_refs:
        ref_rec = load_existing_reference_record(ref_name, args.wm_results_root)
        if ref_rec is not None:
            records.append(ref_rec)

    for rec_path in sorted(args.input_dir.glob("*/eval_record.json")):
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        rec["worst_case"] = compute_worst_case_detector(rec)
        records.append(rec)

    extra_allow = set(args.extra_groups) if args.extra_groups else None
    seen_names = {r["model_name"] for r in records}
    for extra_dir in args.extra_input_dirs:
        if not extra_dir.exists():
            continue
        for rec_path in sorted(extra_dir.glob("*/eval_record.json")):
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            if rec.get("model_name") in seen_names:
                continue
            if extra_allow is not None and rec.get("group") not in extra_allow:
                continue
            rec["worst_case"] = compute_worst_case_detector(rec)
            records.append(rec)
            seen_names.add(rec["model_name"])

    if not records:
        raise FileNotFoundError(f"No eval_record.json found in {args.input_dir} and no references matched.")

    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_group[str(r.get("group", r["model_name"]))].append(r)

    grouped = {g: aggregate_seed_records(rs) for g, rs in by_group.items()}
    if args.group_order:
        order = [g for g in args.group_order if g in grouped] + [g for g in sorted(grouped) if g not in args.group_order]
    else:
        order = list(grouped.keys())

    # Auto-extract protocol notes (scan radii, ref origins, lm_eval settings)
    meta_notes = list(args.note)
    protocols = [r.get("protocol", {}) for r in records if r.get("protocol")]
    if protocols:
        radii_set = sorted({f"R_2D={p.get('radius_2d_L2')}, R_1D={p.get('radius_1d_L2')}" for p in protocols})
        ref_set = sorted({f"ref={p.get('ref_origin')}, task_ctrl={p.get('task_ctrl')}" for p in protocols})
        lme_set = sorted(
            {
                f"tasks={p.get('lmeval_tasks')}, fewshot={p.get('lmeval_fewshot')}, "
                f"bsz={p.get('lmeval_batch_size')}, seed={p.get('lmeval_seed')}"
                for p in protocols
            }
        )
        meta_notes.append(f"**Unified Basin Scan Radii**: `{'; '.join(radii_set)}`")
        meta_notes.append(f"**Homologous Reference Origin(s)**: `{'; '.join(ref_set)}`")
        meta_notes.append(f"**Pinned `lm_eval` Protocol**: `{'; '.join(lme_set)}`")

    md_text = render_markdown_summary(
        title=args.title,
        grouped=grouped,
        group_order=order,
        records=records,
        meta_notes=meta_notes,
        include_gsm8k=args.include_gsm8k,
    )

    json_path = Path(f"{args.out_prefix}.json")
    md_path = Path(f"{args.out_prefix}.md")
    write_json_atomic(
        json_path,
        {
            "title": args.title,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "notes": meta_notes,
            "group_order": order,
            "grouped": grouped,
            "records": records,
        },
    )
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md_text, encoding="utf-8")
    print(f"[summarize] Wrote {json_path} and {md_path} ({len(records)} records, {len(order)} groups)", flush=True)


if __name__ == "__main__":
    main()
