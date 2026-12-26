#!/usr/bin/env python3
"""Aggregate 50-model cross-architecture black-box audit results (zero pseudoreplication).

Each completed `audit_record.json` represents ONE strictly independent student model.
Produces:
  - <input-dir>/SUMMARY_50M.md   (Table 2 / Table 4 / Table 6 ready Markdown + per-family breakdown)
  - <input-dir>/SUMMARY_50M.json (full structured stats)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wm_basin.multi_model_suite.models_50 import METHOD_REGISTRY

METHOD_ORDER = [
    "base",
    "clean",
    "vanilla",
    "up",
    "tp",
    "b4",
    "sira",
    "ls",
    "prune10",
    "prune20",
    "npo",
    "matched",
    "matched_m2_b8",
    "matched_m2",
    "matched_rb",
    "randctrl",
]


def wilcoxon_auroc(neg_scores: Sequence[Any], pos_scores: Sequence[Any]) -> float | None:
    """Exact Wilcoxon-Mann-Whitney AUROC (ties = 0.5), higher score = more watermarked."""
    if not neg_scores or not pos_scores:
        return None
    wins = 0.0
    total = len(neg_scores) * len(pos_scores)
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / float(total)


def aggregate_method(
    records: list[dict[str, Any]],
    neg_records: list[dict[str, Any]],
    is_negative: bool,
) -> dict[str, Any]:
    n = len(records)
    wb_list = [r["wm_basin"] for r in records]
    sd_list = [r["sander24"] for r in records]

    ranks = np.array([w["rank"] for w in wb_list], dtype=np.float64)
    p_ranks = np.array([w["p_rank"] for w in wb_list], dtype=np.float64)
    wb_zs = np.array([w["z_score"] for w in wb_list], dtype=np.float64)
    cos_s = np.array([w["claimed_score"] for w in wb_list], dtype=np.float64)
    toks_m = np.array([w.get("total_scored_tokens", 0) / 1e6 for w in wb_list], dtype=np.float64)
    num_keys = int(wb_list[0].get("num_keys", 200))

    sd_zs = np.array([s["z_score"] for s in sd_list], dtype=np.float64)
    sd_nlps = np.array([s["neg_log10_p"] for s in sd_list], dtype=np.float64)

    ow_recs = [r["open_weight"] for r in records if r.get("open_weight")]
    ow_summary: dict[str, Any] | None = None
    if ow_recs:
        ow_summary = {"n_models": len(ow_recs)}
        for reg in ("orig", "train"):
            reg_list = [o[reg] for o in ow_recs if o.get(reg)]
            if not reg_list:
                ow_summary[reg] = None
                continue
            oz = np.array([x["center_z"] for x in reg_list], dtype=np.float64)
            onlp = np.array([x["neg_log10_p"] for x in reg_list], dtype=np.float64)
            ow_summary[reg] = {
                "tpr_5pct": round(float(np.mean([x["flagged_at_5pct"] for x in reg_list]) * 100.0), 2),
                "tpr_1pct": round(float(np.mean([x["flagged_at_1pct"] for x in reg_list]) * 100.0), 2),
                "tpr_01pct": round(float(np.mean([x["flagged_at_01pct"] for x in reg_list]) * 100.0), 2),
                "mean_z": round(float(np.mean(oz)), 3),
                "std_z": round(float(np.std(oz)), 3),
                "median_neg_log10_p": round(float(np.median(onlp)), 3),
            }

    auroc_tiebreak = None
    auroc_prank = None
    auroc_z = None
    if not is_negative and neg_records:
        neg_wb = [r["wm_basin"] for r in neg_records]
        auroc_tiebreak = wilcoxon_auroc(
            [(-w["p_rank"], w["z_score"]) for w in neg_wb],
            [(-w["p_rank"], w["z_score"]) for w in wb_list],
        )
        auroc_prank = wilcoxon_auroc(
            [-w["p_rank"] for w in neg_wb],
            [-w["p_rank"] for w in wb_list],
        )
        auroc_z = wilcoxon_auroc(
            [w["z_score"] for w in neg_wb],
            [w["z_score"] for w in wb_list],
        )

    return {
        "n_models": n,
        "num_keys": num_keys,
        "wm_basin": {
            "tpr_10pct": round(float(np.mean(p_ranks <= 0.10) * 100.0), 2),
            "tpr_5pct": round(float(np.mean(p_ranks <= 0.05) * 100.0), 2),
            "tpr_1pct": round(float(np.mean(p_ranks <= 0.01) * 100.0), 2),
            "auroc": round(float(auroc_tiebreak), 4) if auroc_tiebreak is not None else None,
            "auroc_prank_only": round(float(auroc_prank), 4) if auroc_prank is not None else None,
            "auroc_z_only": round(float(auroc_z), 4) if auroc_z is not None else None,
            "median_rank": round(float(np.median(ranks)), 1),
            "mean_rank": round(float(np.mean(ranks)), 1),
            "median_p_rank": round(float(np.median(p_ranks)), 4),
            "mean_z": round(float(np.mean(wb_zs)), 3),
            "std_z": round(float(np.std(wb_zs)), 3),
            "mean_cosine": round(float(np.mean(cos_s)), 5),
            "mean_tokens_m": round(float(np.mean(toks_m)), 3),
        },
        "sander24": {
            "tpr_10pct": round(float(np.mean([s["flagged_at_10pct"] for s in sd_list]) * 100.0), 2),
            "tpr_5pct": round(float(np.mean([s["flagged_at_5pct"] for s in sd_list]) * 100.0), 2),
            "tpr_1pct": round(float(np.mean([s["flagged_at_1pct"] for s in sd_list]) * 100.0), 2),
            "tpr_01pct": round(float(np.mean([s["flagged_at_01pct"] for s in sd_list]) * 100.0), 2),
            "mean_z": round(float(np.mean(sd_zs)), 3),
            "std_z": round(float(np.std(sd_zs)), 3),
            "median_neg_log10_p": round(float(np.median(sd_nlps)), 3),
            "mean_neg_log10_p": round(float(np.mean(sd_nlps)), 3),
        },
        "open_weight": ow_summary,
    }


def _fmt(val: float | None, fmt: str = ".2f", suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{val:{fmt}}{suffix}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, default=Path("diagnostics/results/multi_model_50"))
    args = p.parse_args()

    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if args.input_dir.exists():
        for rec_file in sorted(args.input_dir.glob("*/*/audit_record.json")):
            try:
                rec = json.loads(rec_file.read_text(encoding="utf-8"))
                by_method[rec["method"]].append(rec)
            except Exception as exc:
                print(f"[warn] Failed reading {rec_file}: {exc}", flush=True)

    ordered_methods = [m for m in METHOD_ORDER if m in by_method] + [
        m for m in sorted(by_method.keys()) if m not in METHOD_ORDER
    ]
    neg_records = by_method.get("clean", [])

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_dir": str(args.input_dir),
        "protocol": "Cross-model independent full-parameter SFT audit (1 independent student model = 1 sample; zero multi-window pseudoreplication)",
        "num_clean_negatives": len(neg_records),
        "methods": {},
        "by_family": {},
    }

    for m in ordered_methods:
        recs = by_method[m]
        is_neg = bool(METHOD_REGISTRY.get(m, {}).get("is_negative", m == "clean"))
        summary["methods"][m] = aggregate_method(recs, neg_records, is_neg)

        fam_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in recs:
            fam_map[r["family"]].append(r)
        neg_fam_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in neg_records:
            neg_fam_map[r["family"]].append(r)

        summary["by_family"][m] = {
            fam: aggregate_method(f_recs, neg_fam_map.get(fam, neg_records), is_neg)
            for fam, f_recs in sorted(fam_map.items())
        }

    # Render Markdown report matching Table 2 / Table 4 / Table 6 columns
    lines: list[str] = [
        "# 50-Model Cross-Architecture Black-Box Audit Summary (Zero Pseudoreplication)",
        "",
        f"- **Generated (UTC)**: `{summary['generated_at_utc']}`",
        f"- **Protocol**: 1 independent student model = 1 sample (full-param fp32 global-token-mean SFT, 200-key WM-Basin bank, 2,000 responses/model)",
        f"- **Clean Negative Models (`clean`)**: `N = {len(neg_records)}` (used for cross-model AUROC & FPR verification)",
        "",
        "## 1. Table 2 & Table 4 — WM-Basin Cross-Model Black-Box Detection",
        "",
        "| Method | N | `TPR@1%` ↓ | `TPR@5%` ↓ | `TPR@10%` ↓ | `AUROC` (→0.50) | `Med Rank/200` | `Med p` | `Mean z ± std` | `Mean S(k*)` | `Tokens (M)` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in ordered_methods:
        st = summary["methods"][m]
        w = st["wm_basin"]
        lbl = METHOD_REGISTRY.get(m, {}).get("label", m)
        lines.append(
            f"| **{lbl}** (`{m}`) | {st['n_models']} | "
            f"{_fmt(w['tpr_1pct'], '.1f', '%')} | {_fmt(w['tpr_5pct'], '.1f', '%')} | {_fmt(w['tpr_10pct'], '.1f', '%')} | "
            f"{_fmt(w['auroc'], '.3f')} | {w['median_rank']:.1f}/{st['num_keys']} | {w['median_p_rank']:.3f} | "
            f"{w['mean_z']:+.2f} ± {w['std_z']:.2f} | {w['mean_cosine']:+.4f} | {w['mean_tokens_m']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Table 2 & Table 6 — Sander '24 Corpus-Filtered Cross-Model Detection",
            "",
            "| Method | N | `TPR@10%` ↓ | `TPR@5%` ↓ | `TPR@1%` ↓ | `TPR@0.1%` ↓ | `Mean z ± std` | `Med -log10 p` ↓ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for m in ordered_methods:
        st = summary["methods"][m]
        s = st["sander24"]
        lbl = METHOD_REGISTRY.get(m, {}).get("label", m)
        lines.append(
            f"| **{lbl}** (`{m}`) | {st['n_models']} | "
            f"{_fmt(s['tpr_10pct'], '.1f', '%')} | {_fmt(s['tpr_5pct'], '.1f', '%')} | "
            f"{_fmt(s['tpr_1pct'], '.1f', '%')} | {_fmt(s['tpr_01pct'], '.1f', '%')} | "
            f"{s['mean_z']:+.2f} ± {s['std_z']:.2f} | {s['median_neg_log10_p']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Table 2 & Table 7 — Open-Weight Cross-Model Detection (`orig. 512` & `train 512`)",
            "",
            "| Method | N | `orig` TPR@5% ↓ | `orig` TPR@1% ↓ | `orig` TPR@0.1% ↓ | `orig` Mean $z$ | `train` TPR@5% ↓ | `train` TPR@1% ↓ | `train` TPR@0.1% ↓ | `train` Mean $z$ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for m in ordered_methods:
        st = summary["methods"][m]
        ow = st.get("open_weight")
        lbl = METHOD_REGISTRY.get(m, {}).get("label", m)
        if not ow or not ow.get("orig") or not ow.get("train"):
            lines.append(f"| **{lbl}** (`{m}`) | 0 | — | — | — | — | — | — | — | — |")
            continue
        oo, ot = ow["orig"], ow["train"]
        lines.append(
            f"| **{lbl}** (`{m}`) | {ow['n_models']} | "
            f"{oo['tpr_5pct']:.1f}% | {oo['tpr_1pct']:.1f}% | {oo['tpr_01pct']:.1f}% | {oo['mean_z']:+.2f} | "
            f"{ot['tpr_5pct']:.1f}% | {ot['tpr_1pct']:.1f}% | {ot['tpr_01pct']:.1f}% | {ot['mean_z']:+.2f} |"
        )

    if ordered_methods:
        lines.extend(
            [
                "",
                "## 4. Per-Architecture Family Breakdown (Cross-Family Generalization)",
                "",
                "| Method | Family | N | WM `TPR@5%` ↓ | WM `Med Rank/200` | WM `Mean z` | Sander `TPR@5%` ↓ | Sander `Mean z` |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for m in ordered_methods:
            for fam, fst in summary["by_family"][m].items():
                w = fst["wm_basin"]
                s = fst["sander24"]
                lines.append(
                    f"| `{m}` | {fam} | {fst['n_models']} | "
                    f"{w['tpr_5pct']:.1f}% | {w['median_rank']:.1f}/{fst['num_keys']} | {w['mean_z']:+.2f} | "
                    f"{s['tpr_5pct']:.1f}% | {s['mean_z']:+.2f} |"
                )

    args.input_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.input_dir / "SUMMARY_50M.json"
    md_path = args.input_dir / "SUMMARY_50M.md"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[summarize_50m] Saved -> {md_path} ({len(ordered_methods)} methods)", flush=True)


if __name__ == "__main__":
    main()
