#!/usr/bin/env python3
"""Fill all remaining non-LLM-Judge gaps in Table 14 (tab:text-quality) in ~5 minutes.

Fills:
  1. Missing EOS End (%) across 10 models (pure CPU via diag_stratified_nll.py exact definition).
  2. Missing Full NLL & Q1 NLL across 6 baselines (B4, SIRA, LS, NPO, Prune10, Prune20; ~2 min on 4G VRAM).
  3. Missing Llama-3-8B PPL (Med. & NonRep) for Ours-Matched + M2 (B=8, P=128, K=1) (~2 min on 18G VRAM).

Completely isolated under `diagnostics/results/utility_audit/table14_gaps/`.
All GPU stages are wrapped in `diagnostics/utility_audit/gpu_guard.py`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
GPU_GUARD = REPO_ROOT / "diagnostics/utility_audit/gpu_guard.py"

MISSING_NLL_CHECKPOINTS: list[tuple[str, list[str]]] = [
    ("bl_b4_a1.0_delta3_sft", ["checkpoints/baselines/bl_b4_a1.0_delta3_sft/hf_model"]),
    ("bl_sira_p25_delta3_sft", ["checkpoints/baselines/bl_sira_p25_delta3_sft/hf_model"]),
    ("sft_u_ls01_s42", ["checkpoints/unified_sft/sft_u_ls01_s42/hf_model"]),
    ("sft_u_npo_s42", ["checkpoints/unified_sft/sft_u_npo_s42/hf_model"]),
    ("sft_u_prune10_s42", ["checkpoints/unified_sft/sft_u_prune10_s42/hf_model"]),
    ("sft_u_prune20_s42", ["checkpoints/unified_sft/sft_u_prune20_s42/hf_model"]),
]

DOLLY_JSONL_CANDIDATES: list[tuple[str, list[str]]] = [
    ("base_qwen25_05b", [
        "wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.jsonl",
        "diagnostics/results/utility_audit/dolly/base_qwen25_05b/base_qwen25_05b_dolly_test.jsonl",
    ]),
    ("sft_u_up_dipper_s42", [
        "diagnostics/results/unified_sft/sft_u_up_dipper_s42/dolly_quality/sft_u_up_dipper_s42_dolly_test.jsonl",
    ]),
    ("sft_u_tp_s42", [
        "diagnostics/results/unified_sft/sft_u_tp_s42/dolly_quality/sft_u_tp_s42_dolly_test.jsonl",
    ]),
    ("bl_b4_a1.0_delta3_sft", [
        "checkpoints/baselines/bl_b4_a1.0_delta3_sft/eval/bl_b4_a1.0_delta3_sft_dolly_test.jsonl",
        "diagnostics/results/baselines/bl_b4_a1.0_delta3_sft/dolly_quality/bl_b4_a1.0_delta3_sft_dolly_test.jsonl",
    ]),
    ("bl_sira_p25_delta3_sft", [
        "checkpoints/baselines/bl_sira_p25_delta3_sft/eval/bl_sira_p25_delta3_sft_dolly_test.jsonl",
        "diagnostics/results/baselines/bl_sira_p25_delta3_sft/dolly_quality/bl_sira_p25_delta3_sft_dolly_test.jsonl",
    ]),
    ("sft_u_ls01_s42", [
        "diagnostics/results/unified_sft/sft_u_ls01_s42/dolly_quality/sft_u_ls01_s42_dolly_test.jsonl",
    ]),
    ("wn_sft", [
        "diagnostics/results/unified_sft/sft_u_wn_s42/dolly_quality/sft_u_wn_s42_dolly_test.jsonl",
        "wn/wn_Qwen2.5-0.5B_gamma0.5_delta3_warmup_new.jsonl",
        "wn/wn_Qwen2.5-0.5B_gamma0.5_delta3_sft.jsonl",
        "wm_test/wn_sft_qwen2_5_0_5b_dolly15k_test.jsonl",
    ]),
    ("sft_u_npo_s42", [
        "diagnostics/results/unified_sft/sft_u_npo_s42/dolly_quality/sft_u_npo_s42_dolly_test.jsonl",
    ]),
    ("sft_u_prune10_s42", [
        "diagnostics/results/unified_sft/sft_u_prune10_s42/dolly_quality/sft_u_prune10_s42_dolly_test.jsonl",
    ]),
    ("sft_u_prune20_s42", [
        "diagnostics/results/unified_sft/sft_u_prune20_s42/dolly_quality/sft_u_prune20_s42_dolly_test.jsonl",
    ]),
]

POOL128_JSONL_CANDIDATES = [
    "diagnostics/results/matched_distillation/wd_11_matched_b8_k1_pool128_s42/dolly_quality/wd_11_matched_b8_k1_pool128_s42_dolly_test.jsonl",
]


def _first_existing(rel_paths: list[str], require_config: bool = False) -> Path | None:
    for rel in rel_paths:
        p = Path(rel)
        if not p.is_absolute():
            p = REPO_ROOT / p
        if require_config:
            if (p / "config.json").is_file():
                return p
        elif p.is_file():
            return p
    return None


def _resolve_dir(candidates: list[str]) -> str:
    for c in candidates:
        if Path(c).is_dir():
            return c
    return candidates[0]


def _run_guarded(gpu: str, min_gb: float, cmd: list[str]) -> None:
    full = [
        sys.executable,
        str(GPU_GUARD),
        "--gpus",
        str(gpu),
        "--min-total-gb",
        str(min_gb),
        "--max-retries",
        "60",
        "--wait-sec",
        "90",
        "--poll-sec",
        "60",
        "--",
        *cmd,
    ]
    print(f"[fill_t14] Launching on GPU {gpu} (min {min_gb:.0f}G): {' '.join(cmd[:4])} ...", flush=True)
    subprocess.run(full, cwd=str(REPO_ROOT), check=True)


def parse_ppl_from_report(report_path: Path) -> dict[str, float | None]:
    if not report_path.is_file():
        return {"overall_ppl": None, "median_ppl": None, "nonrep_ppl": None}
    text = report_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(
        r"^\|\s*kgw\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|",
        text,
        flags=re.MULTILINE,
    )
    if not m:
        return {"overall_ppl": None, "median_ppl": None, "nonrep_ppl": None}
    return {
        "overall_ppl": float(m.group(1)),
        "median_ppl": float(m.group(2)),
        "nonrep_ppl": float(m.group(3)),
    }


def render_summary(
    nll_json_path: Path,
    pool128_report_path: Path,
    missing_notes: list[str],
) -> str:
    nll_by_model: dict[str, dict[str, Any]] = {}
    eos_by_model: dict[str, dict[str, Any]] = {}
    if nll_json_path.is_file():
        doc = json.loads(nll_json_path.read_text(encoding="utf-8"))
        for r in doc.get("nll_results", []):
            nll_by_model[r["model_name"]] = r
        for d in doc.get("dolly_generation_stats", []):
            eos_by_model[d["model_name"]] = d

    ppl128 = parse_ppl_from_report(pool128_report_path)

    lines = [
        "# Table 14 Non-Judge Gaps Backfill Summary",
        "",
        f"- **Generated (UTC)**: `{datetime.now(timezone.utc).isoformat()}`",
        "",
        "## 1. Newly Filled `Full NLL` & `Q1 NLL` (6 Baselines)",
        "",
        "| Model | Full NLL ↓ | Q1 NLL ↓ |",
        "|---|---:|---:|",
    ]
    for name, _ in MISSING_NLL_CHECKPOINTS:
        r = nll_by_model.get(name, {})
        fnll = r.get("overall", {}).get("tok_full_nll")
        q1 = r.get("by_length", {}).get("Q1_short", {}).get("tok_cond_nll")
        fnll_s = f"`{fnll:.3f}`" if isinstance(fnll, (int, float)) else "—"
        q1_s = f"`{q1:.3f}`" if isinstance(q1, (int, float)) else "—"
        lines.append(f"| `{name}` | {fnll_s} | {q1_s} |")

    lines.extend([
        "",
        "## 2. Newly Filled `EOS End (%)` (10 Models, Same Definition as Stratified NLL Report)",
        "",
        "| Model | Samples | EOS End (%) ↑ | Truncation (%) ↓ | Mean Len |",
        "|---|---:|---:|---:|---:|",
    ])
    for name, _ in DOLLY_JSONL_CANDIDATES:
        d = eos_by_model.get(name)
        if not d:
            lines.append(f"| `{name}` | — | — | — | — |")
        else:
            lines.append(
                f"| `{name}` | `{d['num_samples']}` | `{d['eos_end_pct']:.1f}%` | "
                f"`{d['truncation_pct']:.1f}%` | `{d['mean_len']:.1f}` |"
            )

    lines.extend([
        "",
        "## 3. Newly Filled Llama-3-8B PPL for `Ours-Matched + M2 (B=8, P=128, K=1)`",
        "",
        "| Model | Overall PPL ↓ | PPL (Med.) ↓ | NonRep PPL ↓ |",
        "|---|---:|---:|---:|",
    ])
    def _p(v: float | None) -> str:
        return f"`{v:.2f}`" if isinstance(v, (int, float)) else "—"

    lines.append(
        f"| `wd_11_matched_b8_k1_pool128_s42` | {_p(ppl128['overall_ppl'])} | "
        f"{_p(ppl128['median_ppl'])} | {_p(ppl128['nonrep_ppl'])} |"
    )

    if missing_notes:
        lines.extend(["", "## Missing / Skipped Files", ""])
        for note in missing_notes:
            lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def _run_self_test() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        nll_json = td / "stratified_nll_results.json"
        nll_json.write_text(json.dumps({
            "nll_results": [
                {"model_name": "bl_b4_a1.0_delta3_sft", "overall": {"tok_full_nll": 1.251}, "by_length": {"Q1_short": {"tok_cond_nll": 0.921}}},
            ],
            "dolly_generation_stats": [
                {"model_name": "base_qwen25_05b", "num_samples": 500, "eos_end_pct": 85.4, "truncation_pct": 14.6, "mean_len": 310.2},
            ],
        }), encoding="utf-8")
        rep = td / "pool128_report.md"
        rep.write_text("| kgw | 2.451 | 2.794 | 2.912 | 458/500 | 500/500 | ok | False |\n", encoding="utf-8")
        md = render_summary(nll_json, rep, [])
        assert "`1.251`" in md and "`0.921`" in md and "`85.4%`" in md and "`2.79`" in md and "`2.91`" in md
    print("[SELF-TEST PASSED] fill_table14_gaps.py verified.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nll-gpu", type=str, default="4", help="GPU for 0.5B NLL forward (~4 GiB VRAM, ~2 min)")
    parser.add_argument("--ppl-gpu", type=str, default="6", help="GPU for Llama-3-8B PPL (~18 GiB VRAM, ~2 min)")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "diagnostics/results/utility_audit/table14_gaps")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        _run_self_test()
        return

    out_dir = args.out_dir if args.out_dir.is_absolute() else REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    missing_notes: list[str] = []

    # Auto-discover checkpoints & dolly JSONLs
    model_specs: list[str] = []
    for name, cands in MISSING_NLL_CHECKPOINTS:
        p = _first_existing(cands, require_config=True)
        if p is not None:
            model_specs.append(f"{name}={p}")
        else:
            missing_notes.append(f"Checkpoint not found for `{name}` (checked {cands})")

    dolly_specs: list[str] = []
    for name, cands in DOLLY_JSONL_CANDIDATES:
        p = _first_existing(cands, require_config=False)
        if p is None and name == "wn_sft":
            # Fallback glob for WN SFT JSONL under wn/ or diagnostics/
            for pat in ("wn/*warmup*.jsonl", "wn/*sft*.jsonl", "diagnostics/**/*wn*dolly_test.jsonl"):
                hits = [h for h in sorted(REPO_ROOT.glob(pat)) if "p_values" not in h.name and ".ppl." not in h.name]
                if hits:
                    p = hits[0]
                    break
        if p is not None:
            dolly_specs.append(f"{name}={p}")
        else:
            missing_notes.append(f"Dolly JSONL not found for `{name}`")

    # Step 1: NLL (6 baselines) + EOS End% (10 models) in one pass
    nll_json = out_dir / "stratified_nll_results.json"
    if not nll_json.is_file() or args.overwrite:
        cmd = [
            sys.executable,
            "warmup_debias/11_matched_distillation/diag_stratified_nll.py",
            "--batch-size",
            "8",
            "--out-dir",
            str(out_dir),
        ]
        if model_specs:
            cmd.extend(["--models", *model_specs])
        else:
            cmd.append("--dolly-only")
        if dolly_specs:
            cmd.extend(["--dolly-jsonl", *dolly_specs])
        _run_guarded(args.nll_gpu, 4.0 if model_specs else 0.0, cmd)
    else:
        print(f"[fill_t14] Skip existing {nll_json}", flush=True)

    # Step 2: Llama-3-8B PPL for Ours-Matched + M2 (B=8, P=128, K=1)
    pool128_report = out_dir / "wd_11_matched_b8_k1_pool128_s42_dolly_report.md"
    pool128_jsonl = _first_existing(POOL128_JSONL_CANDIDATES, require_config=False)
    base_jsonl = _first_existing(DOLLY_JSONL_CANDIDATES[0][1], require_config=False)
    ppl_model = _resolve_dir(["/app/public_models/Llama-3-8B", "/shared/public_models/Llama-3-8B"])
    teacher_model = _resolve_dir(["/app/public_models/Qwen2.5-14B-Instruct", "/shared/public_models/Qwen2.5-14B-Instruct"])
    base_model = _resolve_dir(["/app/public_models/Qwen2.5-0.5B", "/shared/public_models/Qwen2.5-0.5B"])

    if pool128_jsonl is None or base_jsonl is None:
        missing_notes.append(f"Missing pool128 or base JSONL for PPL ({pool128_jsonl}, {base_jsonl})")
    elif not pool128_report.is_file() or args.overwrite:
        _run_guarded(
            args.ppl_gpu,
            18.0,
            [
                sys.executable,
                "wm_test/evaluate_compare_metrics.py",
                "--kgw-file",
                str(pool128_jsonl),
                "--clean-file",
                str(base_jsonl),
                "--tokenizer",
                teacher_model,
                "--output",
                str(pool128_report),
                "--ppl-model",
                ppl_model,
                "--ppl-generation-tokenizer",
                base_model,
            ],
        )
    else:
        print(f"[fill_t14] Skip existing {pool128_report}", flush=True)

    # Step 3: Render & print summary
    summary_md = render_summary(nll_json, pool128_report, missing_notes)
    summary_path = REPO_ROOT / "diagnostics/results/utility_audit/TABLE14_GAPS_SUMMARY.md"
    summary_path.write_text(summary_md, encoding="utf-8")
    print("\n" + summary_md, flush=True)
    print(f"[fill_t14] Wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
