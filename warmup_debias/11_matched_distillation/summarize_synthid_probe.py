#!/usr/bin/env python3
"""Aggregate SynthID-Text (Tournament) radioactivity & utility evaluation records into SYNTHID_SUMMARY.md."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _fmt(v: Any, spec: str = ".2f", suffix: str = "") -> str:
    if v is None:
        return "—"
    try:
        return f"{float(v):{spec}}{suffix}"
    except (TypeError, ValueError):
        return str(v)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "diagnostics/results/matched_distillation/synthid_probe",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-layers", type=int, default=30)
    parser.add_argument("--context-width", type=int, default=1)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("Clean SFT (Neg Ctrl)", f"clean_ctrl_on_synthid_s{args.seed}"),
        ("Vanilla SFT (SynthID)", f"synthid_vanilla_b8_s{args.seed}"),
        ("Matched p=1 (M1, B8, P0)", f"synthid_matched_p1_b8_p0_s{args.seed}"),
        ("Matched p=1 + M2 (Gain, B16, P256, K4)", f"synthid_matched_gain_p1_s{args.seed}"),
        ("Matched p=1 + M2 + M3 (RB-Graph, B16, P256, K4)", f"synthid_matched_rb_p1_s{args.seed}"),
        ("Matched p=3 + M2 + M3 [Universal] (RB-Graph, B16, P2048)", f"synthid_matched_rb_p3_s{args.seed}"),
    ]

    rows: list[dict[str, Any]] = []
    for label, mname in specs:
        rec = _read_json(args.out_dir / mname / "synthid_eval_record.json") or {}
        ts = _read_json(args.out_dir / mname / "train_summary.json") or {}
        if not ts:
            ts = _read_json(REPO_ROOT / "checkpoints/warmup_debias_synthid" / mname / "train_summary.json") or {}
        ow_o = (rec.get("open_weight") or {}).get("orig") or {}
        ow_t = (rec.get("open_weight") or {}).get("train") or {}
        bb = rec.get("blackbox_dolly") or {}
        bb_f = bb.get("bb_full_synthid") or {}
        bb_s = bb.get("bb_sander_filtered") or {}
        nll = rec.get("clean_val_nll") or {}
        lm = rec.get("lm_eval") or {}

        rows.append(
            {
                "label": label,
                "model_name": mname,
                "coverage_pct": (100.0 * ts["overall_coverage_rate"]) if "overall_coverage_rate" in ts else None,
                "ow_orig_z": ow_o.get("center_z"),
                "ow_orig_wz": ow_o.get("weighted_z"),
                "ow_orig_tpr5": ow_o.get("tpr_at_5pct"),
                "ow_train_z": ow_t.get("center_z"),
                "bb_full_z": bb_f.get("z_score"),
                "bb_full_wz": bb_f.get("weighted_z_score"),
                "bb_sander_z": bb_s.get("z_score"),
                "rouge_14b": bb.get("rouge_l_14b_clean"),
                "eos_end_pct": bb.get("eos_end_pct"),
                "severe_rep_pct": bb.get("severe_rep_pct"),
                "overall_nll": nll.get("overall_nll"),
                "q1_nll": nll.get("q1_short_nll"),
                "avg4": lm.get("avg4"),
                "lambada_acc": lm.get("lambada_acc"),
            }
        )

    lines = [
        f"# Non-KGW Cross-Watermark Verification: SynthID-Text (Tournament, $m={args.num_layers}, n={args.context_width}$)",
        "",
        f"- Generated (UTC): `{datetime.now(timezone.utc).isoformat()}`",
        f"- Teacher: `Qwen2.5-14B-Instruct` → Student: `Qwen2.5-0.5B`, SynthID-Text ($m={args.num_layers}$ layers, `context_width={args.context_width}`, `seed={args.seed}`)",
        "",
        "| 模型 | 覆盖率 | OW-Orig z ↓ | OW-Orig w-z ↓ | OW-Orig TPR@5% ↓ | OW-Train z ↓ | BB Full z ↓ | BB Sander z ↓ | ROUGE-L (14B) ↑ | 4-Task Avg ↑ | Clean NLL ↓ | 严重重复 ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['label']} | {_fmt(r['coverage_pct'], '.2f', '%')} "
            f"| {_fmt(r['ow_orig_z'], '+.2f')} | {_fmt(r['ow_orig_wz'], '+.2f')} | {_fmt(r['ow_orig_tpr5'], '.1f', '%')} "
            f"| {_fmt(r['ow_train_z'], '+.2f')} | {_fmt(r['bb_full_z'], '+.2f')} | {_fmt(r['bb_sander_z'], '+.2f')} "
            f"| {_fmt(r['rouge_14b'], '.4f')} | {_fmt(r['avg4'], '.2f')} "
            f"| {_fmt(r['overall_nll'], '.4f')} | {_fmt(r['severe_rep_pct'], '.1f', '%')} |"
        )
    lines.append("")

    out_md = args.out_dir / "SYNTHID_SUMMARY.md"
    out_json = args.out_dir / "synthid_summary.json"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out_json.write_text(json.dumps({"rows": rows}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[synthid_summary] Wrote {out_md}", flush=True)


if __name__ == "__main__":
    main()
