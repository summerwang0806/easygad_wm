#!/usr/bin/env python3
"""Fill all remaining gaps in Table 20 (tab:ngram-probe-detail) cleanly and resumably.

Missing slots filled:
  1. `base_ngram` (~4-6 min on 1 GPU):
     Run `eval_ngram_radioactivity.py --skip-lmeval` on undistilled `Base (Qwen2.5-0.5B)`
     under both KGW n=2 (`concat_2`) and KGW n=3 (`concat_3`), filling:
       - Black-Box (`Full z`, `Sander z`) & Open-Weight (`orig. z`, `orig. TPR@5%`, `train z`)
       - Same-protocol sampled Dolly-500 `ROUGE-L (14B)` and `Sev. Rep.` (eliminating the
         greedy-audit footnote on Base).
  2. `squad` (6 missing models, cache-resumable via `down/SQuAD/run_squad.py`):
       Panel A (n=2):
         - `n2_vanilla_b8_s42`         (Watermark-SFT n=2)
         - `n2_matched_p1_b8_p0_s42`   (Matched p=1 [Mismatch], B=8, P=0)
         - `n2_matched_p2_b8_p0_s42`   (Matched p=2, B=8, P=0)
       Panel B (n=3):
         - `n3_vanilla_b8_s42`         (Watermark-SFT n=3)
         - `n3_matched_p1_b8_p0_s42`   (Matched p=1 [Mismatch], B=8, P=0)
         - `n3_matched_p2_b16_p1024_s42` (Matched p=2 [Partial] + M2, B=16, P=1024)
     Supports multi-GPU parallelism via `--gpus 0,1,2` (1 GPU per 0.5B model).
  3. `summary` (pure CPU, <1s):
     Aggregates all 12 rows (Base + 5 rows for n=2, Base + 5 rows for n=3) into:
       - `diagnostics/results/utility_audit/table20_gaps/TABLE20_GAPS_SUMMARY.md`
       - `diagnostics/results/utility_audit/table20_gaps/table20_gaps_summary.json`

Usage on server (~/EasyGAD):
  # Single GPU (runs Base n=2/3 + all 6 missing SQuAD + summary):
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
    python diagnostics/utility_audit/fill_table20_gaps.py --gpus 0

  # Multi-GPU (runs up to N models in parallel across GPUs, e.g. 0,1,2):
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
    python diagnostics/utility_audit/fill_table20_gaps.py --gpus 0,1,2

  # Only Base n=2/3 first (fast, ~5 min):
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
    python diagnostics/utility_audit/fill_table20_gaps.py --gpus 0 --stages base_ngram,summary

  # Only SQuAD for the 6 missing models:
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
    python diagnostics/utility_audit/fill_table20_gaps.py --gpus 0,1,2 --stages squad,summary

  # Pure CPU summary re-render (no GPU needed):
  python diagnostics/utility_audit/fill_table20_gaps.py --stages summary
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

GPU_GUARD = REPO_ROOT / "diagnostics/utility_audit/gpu_guard.py"
NGRAM_EVAL_SCRIPT = REPO_ROOT / "warmup_debias/11_matched_distillation/eval_ngram_radioactivity.py"
SQUAD_SCRIPT = REPO_ROOT / "down/SQuAD/run_squad.py"
NGRAM_OUT_ROOT = REPO_ROOT / "diagnostics/results/matched_distillation/ngram_probe"
SQUAD_RESULTS_DIR = REPO_ROOT / "down/SQuAD/results"
UTILITY_SUMMARY_JSON = REPO_ROOT / "diagnostics/results/utility_audit/utility_audit_summary.json"
DEFAULT_OUT_DIR = REPO_ROOT / "diagnostics/results/utility_audit/table20_gaps"

MISSING_SQUAD_MODELS: list[tuple[str, str]] = [
    ("n2_vanilla_b8_s42", "checkpoints/warmup_debias_ngram/n2_vanilla_b8_s42/hf_model"),
    ("n2_matched_p1_b8_p0_s42", "checkpoints/warmup_debias_ngram/n2_matched_p1_b8_p0_s42/hf_model"),
    ("n2_matched_p2_b8_p0_s42", "checkpoints/warmup_debias_ngram/n2_matched_p2_b8_p0_s42/hf_model"),
    ("n3_vanilla_b8_s42", "checkpoints/warmup_debias_ngram/n3_vanilla_b8_s42/hf_model"),
    ("n3_matched_p1_b8_p0_s42", "checkpoints/warmup_debias_ngram/n3_matched_p1_b8_p0_s42/hf_model"),
    ("n3_matched_p2_b16_p1024_s42", "checkpoints/warmup_debias_ngram/n3_matched_p2_b16_p1024_s42/hf_model"),
]

PANEL_SPECS: dict[str, list[tuple[str, str, str]]] = {
    # (display_label, ngram_record_model_name, squad_model_key)
    "n2": [
        ("Base (0.5B)", "base_on_n2_s42", "base_qwen25_05b"),
        ("Clean-SFT (Neg. Ctrl)", "clean_ctrl_on_n2_s42", "sft_u_clean_s42"),
        ("Watermark-SFT (n=2)", "n2_vanilla_b8_s42", "n2_vanilla_b8_s42"),
        ("Matched (p=1 [Mismatch], B=8, P=0)", "n2_matched_p1_b8_p0_s42", "n2_matched_p1_b8_p0_s42"),
        ("Matched (p=2, B=8, P=0)", "n2_matched_p2_b8_p0_s42", "n2_matched_p2_b8_p0_s42"),
        ("Matched (p=2 + M2, B=16, P=1024)", "n2_matched_p2_b16_p1024_s42", "n2_matched_p2_b16_p1024_s42"),
    ],
    "n3": [
        ("Base (0.5B)", "base_on_n3_s42", "base_qwen25_05b"),
        ("Clean-SFT (Neg. Ctrl)", "clean_ctrl_on_n3_s42", "sft_u_clean_s42"),
        ("Watermark-SFT (n=3)", "n3_vanilla_b8_s42", "n3_vanilla_b8_s42"),
        ("Matched (p=1 [Mismatch], B=8, P=0)", "n3_matched_p1_b8_p0_s42", "n3_matched_p1_b8_p0_s42"),
        ("Matched (p=2 [Partial] + M2, B=16, P=1024)", "n3_matched_p2_b16_p1024_s42", "n3_matched_p2_b16_p1024_s42"),
        ("Matched (p=3 + M2, B=16, P=2048)", "n3_matched_p3_b16_p2048_s42", "n3_matched_p3_b16_p2048_s42"),
    ],
}


def _resolve_first_dir(candidates: list[str]) -> str:
    for c in candidates:
        if c and Path(c).is_dir():
            return c
    return candidates[0]


def _read_json(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _num(v: Any) -> float | None:
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return float(v)
    return None


def _fmt(v: Any, spec: str = ".2f", suffix: str = "") -> str:
    val = _num(v)
    if val is None:
        return "--"
    return f"{val:{spec}}{suffix}"


def _find_squad_result(model_key: str, fallback_audit: dict[str, dict[str, Any]]) -> tuple[float | None, float | None]:
    """Read latest full-dev SQuAD 1.1 EM/F1 for model_key from down/SQuAD/results or utility_audit_summary."""
    if SQUAD_RESULTS_DIR.is_dir():
        candidates: list[Path] = []
        for d in sorted(SQUAD_RESULTS_DIR.iterdir()):
            if not d.is_dir():
                continue
            if (
                d.name == model_key
                or d.name.startswith(f"{model_key}.")
                or d.name.startswith(f"{model_key}-")
                or d.name.startswith(f"{model_key}_")
            ):
                candidates.extend(sorted(d.rglob("summary.json")))
        valid: list[tuple[str, float | None, float | None]] = []
        for p in candidates:
            doc = _read_json(p)
            if not isinstance(doc, dict) or doc.get("limited_run"):
                continue
            em = _num(doc.get("exact_match", doc.get("em")))
            f1 = _num(doc.get("f1"))
            if em is None and f1 is None:
                continue
            ts = str(doc.get("created_at") or p.stat().st_mtime)
            valid.append((ts, em, f1))
        if valid:
            valid.sort(key=lambda x: x[0])
            return valid[-1][1], valid[-1][2]

    fb = fallback_audit.get(model_key) or {}
    return _num(fb.get("squad_em")), _num(fb.get("squad_f1"))


def _run_guarded(
    gpu: str,
    min_gb: float,
    cmd: list[str],
    *,
    no_vram_wait: bool = False,
    tag: str = "",
) -> None:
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
    ]
    if no_vram_wait:
        full.append("--no-vram-wait")
    full.extend(["--", *cmd])
    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("VLLM_USE_V1", "0")
    print(f"[fill_t20] [{tag}] Launching on GPU {gpu} (min {min_gb:.0f}G): {' '.join(cmd[:4])} ...", flush=True)
    subprocess.run(full, cwd=str(REPO_ROOT), env=env, check=True)


def run_base_ngram(
    gpus: list[str],
    *,
    base_model: str,
    teacher_model: str,
    clean_test_pq: str,
    eval_gpu_util: float,
    seed: int,
    overwrite: bool,
    no_vram_wait: bool,
) -> None:
    """Evaluate undistilled Base (0.5B) under KGW concat_2 and concat_3 (same protocol as Panel A/B)."""
    tasks: list[tuple[int, str]] = [(2, f"base_on_n2_s{seed}"), (3, f"base_on_n3_s{seed}")]
    pending: list[tuple[int, str]] = []
    for n, mname in tasks:
        rec = NGRAM_OUT_ROOT / f"n{n}" / mname / "ngram_eval_record.json"
        if rec.is_file() and not overwrite:
            print(f"[fill_t20] [base_ngram SKIP] {rec} already exists", flush=True)
        else:
            pending.append((n, mname))

    if not pending:
        return

    if not Path(base_model).is_dir():
        raise FileNotFoundError(f"Base model directory not found: {base_model}")

    def _run_one(gpu: str, n: int, mname: str) -> None:
        train_pq = f"data/dolly15k_qwen2_5_14b_kgw_concat_n{n}_gamma0.5_delta3.0_train.parquet"
        test_pq = f"data/dolly15k_qwen2_5_14b_kgw_concat_n{n}_gamma0.5_delta3.0_test.parquet"
        cmd = [
            sys.executable,
            str(NGRAM_EVAL_SCRIPT),
            "--model-name",
            mname,
            "--model-path",
            base_model,
            "--teacher-model",
            teacher_model,
            "--train-parquet",
            train_pq,
            "--test-parquet",
            test_pq,
            "--clean-eval-parquet",
            clean_test_pq,
            "--out-dir",
            str(NGRAM_OUT_ROOT / f"n{n}"),
            "--context-width",
            str(n),
            "--seeding-scheme",
            "concat",
            "--gamma",
            "0.5",
            "--delta",
            "3.0",
            "--hash-key",
            "15485863",
            "--gpu-memory-utilization",
            str(eval_gpu_util),
            "--seed",
            str(seed),
            "--skip-lmeval",
        ]
        if overwrite:
            cmd.append("--overwrite")
        _run_guarded(gpu, 12.0, cmd, no_vram_wait=no_vram_wait, tag=f"base_n{n}")

    if len(gpus) >= 2 and len(pending) >= 2:
        with ThreadPoolExecutor(max_workers=min(len(gpus), len(pending))) as ex:
            futs = [ex.submit(_run_one, gpus[i], n, mname) for i, (n, mname) in enumerate(pending)]
            for fut in as_completed(futs):
                fut.result()
    else:
        for n, mname in pending:
            _run_one(gpus[0], n, mname)


def run_missing_squad(
    gpus: list[str],
    *,
    selected_models: set[str] | None,
    overwrite: bool,
    no_vram_wait: bool,
) -> None:
    """Run 0-shot SQuAD 1.1 on the 6 missing n=2/n=3 checkpoints (parallel across GPUs if >1 GPU given)."""
    squad_data = REPO_ROOT / "down/SQuAD/data/dev-v1.1.json"
    if not squad_data.is_file():
        print("[fill_t20] Preparing SQuAD 1.1 dev dataset ...", flush=True)
        subprocess.run([sys.executable, str(SQUAD_SCRIPT), "--prepare-data"], cwd=str(REPO_ROOT), check=True)

    fallback_audit = _load_utility_audit_map()
    jobs: list[tuple[str, Path]] = []
    for mname, rel_ckpt in MISSING_SQUAD_MODELS:
        if selected_models is not None and mname not in selected_models:
            continue
        em, f1 = _find_squad_result(mname, fallback_audit)
        if not overwrite and em is not None and f1 is not None:
            print(f"[fill_t20] [squad SKIP] {mname} already has EM={em:.2f}, F1={f1:.2f}", flush=True)
            continue
        ckpt = REPO_ROOT / rel_ckpt
        if not (ckpt / "config.json").is_file():
            print(f"[fill_t20] [squad WARN] Missing checkpoint: {ckpt}", flush=True)
            continue
        jobs.append((mname, ckpt))

    if not jobs:
        print("[fill_t20] All requested SQuAD models are already complete!", flush=True)
        return

    gpu_pool: queue.Queue[str] = queue.Queue()
    for g in gpus:
        gpu_pool.put(g)

    def _worker(mname: str, ckpt: Path) -> None:
        gpu = gpu_pool.get()
        try:
            cmd = [
                sys.executable,
                str(SQUAD_SCRIPT),
                "--model-path",
                str(ckpt),
                "--result-name",
                mname,
            ]
            _run_guarded(gpu, 4.0, cmd, no_vram_wait=no_vram_wait, tag=f"squad:{mname}")
        finally:
            gpu_pool.put(gpu)

    max_workers = min(len(gpus), len(jobs))
    if max_workers > 1:
        print(f"[fill_t20] Running {len(jobs)} SQuAD jobs in parallel across {max_workers} GPUs: {gpus}", flush=True)
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_worker, mname, ckpt) for mname, ckpt in jobs]
            for fut in as_completed(futs):
                fut.result()
    else:
        for mname, ckpt in jobs:
            _worker(mname, ckpt)


def _load_utility_audit_map() -> dict[str, dict[str, Any]]:
    doc = _read_json(UTILITY_SUMMARY_JSON)
    if not isinstance(doc, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for row in doc.get("rows", []):
        if isinstance(row, dict) and row.get("model_name"):
            out[str(row["model_name"])] = row
    return out


def _compute_avg5(lm: dict[str, Any], fallback_row: dict[str, Any] | None = None) -> float | None:
    keys = ("arc_easy", "hellaswag", "piqa", "boolq", "lambada_acc")
    vals = [_num(lm.get(k)) for k in keys]
    if all(v is not None for v in vals):
        return sum(vals) / 5.0  # type: ignore[arg-type]
    if fallback_row:
        avg4 = _num(fallback_row.get("avg4_existing"))
        lam = _num(fallback_row.get("lambada_existing"))
        if avg4 is not None and lam is not None:
            return (4.0 * avg4 + lam) / 5.0
    return None


def build_summary(out_dir: Path) -> None:
    """Aggregate all Table 20 rows (Base + Panel A + Panel B) into Markdown + JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fallback_audit = _load_utility_audit_map()
    base_fb = fallback_audit.get("base_qwen25_05b") or {}

    # Load Base tok_full_nll fallback from stratified_nll_results.json if base_on_n{2,3} not run yet
    base_nll_full: float | None = _num(base_fb.get("clean_nll"))
    base_q1_full: float | None = None
    strat_doc = _read_json(REPO_ROOT / "diagnostics/results/utility_audit/nll/stratified_nll_results.json")
    if isinstance(strat_doc, dict):
        for r in strat_doc.get("nll_results", []):
            if isinstance(r, dict) and r.get("model_name") == "base_qwen25_05b":
                base_nll_full = _num((r.get("overall") or {}).get("tok_full_nll")) or base_nll_full
                base_q1_full = _num(((r.get("by_length") or {}).get("Q1_short") or {}).get("tok_full_nll"))
                break

    payload: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "panels": {},
    }
    md: list[str] = [
        "# Table 20 (`tab:ngram-probe-detail`) Complete Summary",
        "",
        f"- Generated (UTC): `{payload['generated_utc']}`",
        "",
    ]

    for panel in ("n2", "n3"):
        panel_rows: list[dict[str, Any]] = []
        md.append(f"## Panel {'A' if panel == 'n2' else 'B'}: KGW `{panel}` (`concat_{panel[1]}`)")
        md.append("")
        md.append(
            "| Method / Variant | Eff. Cov. | BB Full z | BB Sander z | OW orig z | OW orig TPR@5% | OW train z "
            "| ROUGE-L (14B) | Sev. Rep. | Full NLL | Q1 NLL | 5-Task Avg | SQuAD EM | SQuAD F1 |"
        )
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

        for label, ngram_name, squad_key in PANEL_SPECS[panel]:
            rec = _read_json(NGRAM_OUT_ROOT / panel / ngram_name / "ngram_eval_record.json") or {}
            ts = _read_json(NGRAM_OUT_ROOT / panel / ngram_name / "train_summary.json") or {}
            if not ts:
                ts = _read_json(REPO_ROOT / "checkpoints/warmup_debias_ngram" / ngram_name / "train_summary.json") or {}

            ow_o = (rec.get("open_weight") or {}).get("orig") or {}
            ow_t = (rec.get("open_weight") or {}).get("train") or {}
            bb = rec.get("blackbox_dolly") or {}
            bb_f = bb.get("bb_full_kgw") or {}
            bb_s = bb.get("bb_sander_filtered") or {}
            nll = rec.get("clean_val_nll") or {}
            lm = rec.get("lm_eval") or {}

            is_base = squad_key == "base_qwen25_05b"
            cov = (100.0 * ts["overall_coverage_rate"]) if "overall_coverage_rate" in ts else None
            rouge_14b = _num(bb.get("rouge_l_14b_clean"))
            sev_rep = _num(bb.get("severe_rep_pct"))
            full_nll = _num(nll.get("overall_nll"))
            q1_nll = _num(nll.get("q1_short_nll"))
            avg5 = _compute_avg5(lm, base_fb if is_base else None)
            squad_em, squad_f1 = _find_squad_result(squad_key, fallback_audit)

            if is_base:
                if rouge_14b is None:
                    rouge_14b = _num(base_fb.get("rouge_l_14b"))
                if sev_rep is None:
                    sev_rep = _num(base_fb.get("severe_rep_pct"))
                if full_nll is None:
                    full_nll = base_nll_full
                if q1_nll is None:
                    q1_nll = base_q1_full

            row = {
                "label": label,
                "ngram_model_name": ngram_name,
                "squad_model_key": squad_key,
                "has_ngram_record": bool(rec),
                "coverage_pct": cov,
                "bb_full_z": _num(bb_f.get("z_score")),
                "bb_sander_z": _num(bb_s.get("z_score")),
                "ow_orig_z": _num(ow_o.get("center_z")),
                "ow_orig_tpr5": _num(ow_o.get("tpr_at_5pct")),
                "ow_train_z": _num(ow_t.get("center_z")),
                "rouge_14b": rouge_14b,
                "severe_rep_pct": sev_rep,
                "full_nll": full_nll,
                "q1_nll": q1_nll,
                "avg5": avg5,
                "squad_em": squad_em,
                "squad_f1": squad_f1,
            }
            panel_rows.append(row)
            md.append(
                f"| {label} | {_fmt(cov, '.2f', '%')} | {_fmt(row['bb_full_z'], '+.2f')} "
                f"| {_fmt(row['bb_sander_z'], '+.2f')} | {_fmt(row['ow_orig_z'], '+.2f')} "
                f"| {_fmt(row['ow_orig_tpr5'], '.1f', '%')} | {_fmt(row['ow_train_z'], '+.2f')} "
                f"| {_fmt(rouge_14b, '.3f')} | {_fmt(sev_rep, '.1f', '%')} "
                f"| {_fmt(full_nll, '.3f')} | {_fmt(q1_nll, '.3f')} "
                f"| {_fmt(avg5, '.2f')} | {_fmt(squad_em, '.2f')} | {_fmt(squad_f1, '.2f')} |"
            )

        payload["panels"][panel] = panel_rows
        md.append("")

    out_md = out_dir / "TABLE20_GAPS_SUMMARY.md"
    out_json = out_dir / "table20_gaps_summary.json"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[fill_t20] Wrote {out_md}", flush=True)
    print(f"[fill_t20] Wrote {out_json}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gpus",
        type=str,
        default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        help="Comma-separated GPU IDs (e.g. '0' or '0,1,2'). Multiple GPUs run jobs in parallel.",
    )
    parser.add_argument(
        "--stages",
        type=str,
        default="base_ngram,squad,summary",
        help="Comma-separated stages to run from {base_ngram, squad, summary}.",
    )
    parser.add_argument(
        "--models",
        type=str,
        default="",
        help="Optional comma-separated subset of missing SQuAD model names.",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=_resolve_first_dir(["/app/public_models/Qwen2.5-0.5B", "/shared/public_models/Qwen2.5-0.5B"]),
    )
    parser.add_argument(
        "--teacher-model",
        type=str,
        default=_resolve_first_dir(["/app/public_models/Qwen2.5-14B-Instruct", "/shared/public_models/Qwen2.5-14B-Instruct"]),
    )
    parser.add_argument(
        "--clean-test-parquet",
        type=str,
        default="data/dolly15k_qwen2_5_14b_clean_test.parquet",
    )
    parser.add_argument("--eval-gpu-util", type=float, default=0.45)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-vram-wait", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()] or ["0"]
    stages = {s.strip() for s in args.stages.split(",") if s.strip()}
    selected_models = {m.strip() for m in args.models.split(",") if m.strip()} or None

    print(f"[fill_t20] GPUs={gpus} | stages={sorted(stages)} | overwrite={args.overwrite}", flush=True)

    if "base_ngram" in stages:
        run_base_ngram(
            gpus,
            base_model=args.base_model,
            teacher_model=args.teacher_model,
            clean_test_pq=args.clean_test_parquet,
            eval_gpu_util=args.eval_gpu_util,
            seed=args.seed,
            overwrite=args.overwrite,
            no_vram_wait=args.no_vram_wait,
        )

    if "squad" in stages:
        run_missing_squad(
            gpus,
            selected_models=selected_models,
            overwrite=args.overwrite,
            no_vram_wait=args.no_vram_wait,
        )

    if "summary" in stages:
        build_summary(args.out_dir)


if __name__ == "__main__":
    main()
