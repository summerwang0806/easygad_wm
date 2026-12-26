#!/usr/bin/env python3
"""Overnight multi-GPU resumable runner to fill all remaining Paper Tables (1-6, 14, 15, 20, 21, 23).

Evaluates the 6 finalized Dolly checkpoints (zero retraining):
  - M1+M2 (A_gain):   n=1, 2, 3  (checkpoints/m3_ab/v1/A_gain_n{1,2,3}_s42_dolly/hf_model)
  - M1+M2+M3 (RB_cross): n=1, 2, 3  (checkpoints/m3_rb/v1/RB_cross_n{1,2,3}_s42_dolly/hf_model)

Two cooperative worker roles share per-task file locks under diagnostics/results/m3_rb/paper_tables/.locks:
  1. --role small --gpus <SINGLE_GPU>   (40G or 80G cards; run 2-4 workers in parallel)
       Runs fast 0.5B generation + detection/PPL/lm-eval + SQuAD:
         - dolly_gen (n=2,3) & mt_bench_gen (n=1,2,3) first (~10 min) so 32B judge workers start right away
         - eval_suite (n=1 A_gain & RB_cross: WM-Basin, Sander, OW legacy, Dolly quality/Llama-3-8B PPL, lm-eval)
         - squad (all 6 models: SQuAD 1.1 full dev 10,570 questions)
  2. --role judge --gpus <GPU_OR_PAIR>  (80G card like 1 or 2, or 2x40G pair like 0,3; run 1-2 workers)
       Runs local Qwen3-32B judging once student generations are cached:
         - mt_bench_judge (all 6 models)
         - win_rate vs fixed sft_u_clean_s42 Dolly-500 reference (all 6 models)

Outputs (isolated, never overwrites existing baseline results):
  diagnostics/results/m3_rb/paper_tables/PAPER_TABLES_SUMMARY.md
  diagnostics/results/m3_rb/paper_tables/paper_tables_summary.json
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diagnostics.m3_auto.report import atomic
from diagnostics.m3_auto.search import lock
from diagnostics.m3_rb.audit_dolly_stopping import audit_file, pct

OUT_ROOT = ROOT / "diagnostics/results/m3_rb/paper_tables"
EVAL_SUITE_OUT = OUT_ROOT / "eval_suite"
SOFT_WIN_OUT = OUT_ROOT / "soft_win_rate"
SOFT_WIN_HISTORY = SOFT_WIN_OUT / "history.md"
SQUAD_RESULTS = ROOT / "down/SQuAD/results"
MT_BENCH_RESULTS = ROOT / "down/MT-Bench/results"
CLEAN_REF_JSONL = ROOT / "diagnostics/results/unified_sft/sft_u_clean_s42/dolly_quality/sft_u_clean_s42_dolly_test.jsonl"

EVAL_SUITE_SCRIPT = ROOT / "diagnostics/common/eval_suite.py"
DOLLY_GEN_SCRIPT = ROOT / "wm_test/generate_compare_score.py"
SQUAD_SCRIPT = ROOT / "down/SQuAD/run_squad.py"
MT_BENCH_SCRIPT = ROOT / "down/MT-Bench/run_mt_bench.py"
SOFT_WIN_SCRIPT = ROOT / "soft-win-rate/run_soft_win_rate.py"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    method: str
    n: int
    ckpt_rel: str
    job_json_rel: str

    @property
    def ckpt(self) -> Path:
        return ROOT / self.ckpt_rel

    @property
    def job_json(self) -> Path:
        return ROOT / self.job_json_rel


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        "A_gain_n1_s42_dolly", "A_gain", 1,
        "checkpoints/m3_ab/v1/A_gain_n1_s42_dolly/hf_model",
        "diagnostics/results/m3_ab/v1/jobs/A_gain_n1_s42_dolly.json",
    ),
    ModelSpec(
        "RB_cross_n1_s42_dolly", "RB_cross", 1,
        "checkpoints/m3_rb/v1/RB_cross_n1_s42_dolly/hf_model",
        "diagnostics/results/m3_rb/v1/jobs/RB_cross_n1_s42_dolly.json",
    ),
    ModelSpec(
        "A_gain_n2_s42_dolly", "A_gain", 2,
        "checkpoints/m3_ab/v1/A_gain_n2_s42_dolly/hf_model",
        "diagnostics/results/m3_ab/v1/jobs/A_gain_n2_s42_dolly.json",
    ),
    ModelSpec(
        "RB_cross_n2_s42_dolly", "RB_cross", 2,
        "checkpoints/m3_rb/v1/RB_cross_n2_s42_dolly/hf_model",
        "diagnostics/results/m3_rb/v1/jobs/RB_cross_n2_s42_dolly.json",
    ),
    ModelSpec(
        "A_gain_n3_s42_dolly", "A_gain", 3,
        "checkpoints/m3_ab/v1/A_gain_n3_s42_dolly/hf_model",
        "diagnostics/results/m3_ab/v1/jobs/A_gain_n3_s42_dolly.json",
    ),
    ModelSpec(
        "RB_cross_n3_s42_dolly", "RB_cross", 3,
        "checkpoints/m3_rb/v1/RB_cross_n3_s42_dolly/hf_model",
        "diagnostics/results/m3_rb/v1/jobs/RB_cross_n3_s42_dolly.json",
    ),
)
MODEL_BY_NAME = {m.name: m for m in MODELS}
N1_NAMES = ("A_gain_n1_s42_dolly", "RB_cross_n1_s42_dolly")
N23_NAMES = ("A_gain_n2_s42_dolly", "RB_cross_n2_s42_dolly", "A_gain_n3_s42_dolly", "RB_cross_n3_s42_dolly")


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except (OSError, ValueError):
        return {}


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def resolve_public_model(name: str, override: str | None = None) -> str:
    candidates = [override] if override else []
    candidates += [f"/shared/public_models/{name}", f"/app/public_models/{name}"]
    for c in candidates:
        if c and Path(c).is_dir():
            return c
    return candidates[0]


def dolly_jsonl_path(name: str) -> Path:
    return EVAL_SUITE_OUT / name / "dolly_quality" / f"{name}_dolly_test.jsonl"


def _dolly_jsonl_complete(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        n = sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        return n >= 500
    except OSError:
        return False


def _compute_eos_end_pct(path: Path) -> float | None:
    """For callers reading the original scalar metric, require token evidence."""
    return audit_file(path)["eos_end_pct"]


def find_eval_suite_result(name: str) -> dict[str, Any] | None:
    rec_path = EVAL_SUITE_OUT / name / "eval_record.json"
    rec = _read_json(rec_path)
    if not rec:
        return None
    if all(rec.get(k) for k in ("wm_basin", "sander24", "open_weight", "dolly_quality", "lm_eval")):
        return rec
    return None


def find_squad_result(spec: ModelSpec) -> dict[str, Any] | None:
    if not SQUAD_RESULTS.is_dir():
        return None
    matches: list[tuple[str, float, dict[str, Any]]] = []
    for folder in SQUAD_RESULTS.iterdir():
        if not folder.is_dir() or not folder.name.startswith(f"{spec.name}."):
            continue
        for sp in folder.rglob("summary.json"):
            doc = _read_json(sp)
            if (
                doc.get("protocol") == "squad-v1.1-generative-short-answer-v2"
                and doc.get("limited_run") is False
                and doc.get("evaluated_examples") == 10570
                and doc.get("num_fewshot") == 0
                and _num(doc.get("exact_match"))
                and _num(doc.get("f1"))
            ):
                matches.append((str(doc.get("created_at", "")), sp.stat().st_mtime, {
                    "em": float(doc["exact_match"]),
                    "f1": float(doc["f1"]),
                    "source": str(sp.relative_to(ROOT)),
                }))
    if not matches:
        return None
    return max(matches, key=lambda x: (x[0], x[1]))[2]


def find_mt_bench_answers(spec: ModelSpec) -> Path | None:
    if not MT_BENCH_RESULTS.is_dir():
        return None
    tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", spec.name)[-48:]
    for folder in sorted(MT_BENCH_RESULTS.iterdir()):
        if not folder.is_dir() or not folder.name.startswith(f"{tag}-"):
            continue
        ans = folder / "answers.jsonl"
        if ans.is_file():
            try:
                rows = [json.loads(ln) for ln in ans.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if len(rows) == 80:
                    return folder
            except (OSError, ValueError):
                continue
    return None


def find_mt_bench_score(spec: ModelSpec) -> dict[str, Any] | None:
    folder = find_mt_bench_answers(spec)
    if folder is None:
        return None
    matches: list[tuple[float, dict[str, Any]]] = []
    for sp in folder.rglob("summary.json"):
        doc = _read_json(sp)
        if doc.get("complete") is True and doc.get("limited_run") is False and _num(doc.get("overall_score")):
            matches.append((sp.stat().st_mtime, {
                "overall": float(doc["overall_score"]),
                "turn1": float(doc["turns"]["1"]["score"]),
                "turn2": float(doc["turns"]["2"]["score"]),
                "source": str(sp.relative_to(ROOT)),
            }))
    if not matches:
        return None
    return max(matches, key=lambda x: x[0])[1]


def find_win_rate_result(spec: ModelSpec) -> dict[str, Any] | None:
    if not SOFT_WIN_OUT.is_dir():
        return None
    stem = f"{spec.name}_dolly_test"
    matches: list[tuple[str, float, dict[str, Any]]] = []
    for folder in SOFT_WIN_OUT.iterdir():
        if not folder.is_dir() or not folder.name.startswith(f"{stem}."):
            continue
        runs_dir = folder / "runs"
        if not runs_dir.is_dir():
            continue
        for rp in runs_dir.glob("*.json"):
            doc = _read_json(rp)
            if doc.get("complete") is True and _num(doc.get("soft_win_rate")):
                matches.append((str(doc.get("evaluated_at", "")), rp.stat().st_mtime, {
                    "win_rate_pct": round(100.0 * float(doc["soft_win_rate"]), 2),
                    "num_valid": int(doc.get("num_valid_samples", 0)),
                    "source": str(rp.relative_to(ROOT)),
                }))
    if not matches:
        return None
    return max(matches, key=lambda x: (x[0], x[1]))[2]


def small_tasks() -> list[tuple[str, str]]:
    """Ordered small-GPU task list: fast generation first so judge GPUs start immediately."""
    tasks: list[tuple[str, str]] = []
    for name in N23_NAMES:
        tasks.append(("dolly_gen", name))
    for m in MODELS:
        tasks.append(("mt_bench_gen", m.name))
    for name in N1_NAMES:
        tasks.append(("eval_suite", name))
    for m in MODELS:
        tasks.append(("squad", m.name))
    return tasks


def judge_tasks() -> list[tuple[str, str]]:
    """Ordered 32B-judge task list: MT-Bench first (faster), then Win vs. Clean."""
    tasks: list[tuple[str, str]] = []
    for m in MODELS:
        tasks.append(("mt_bench_judge", m.name))
    for m in MODELS:
        tasks.append(("win_rate", m.name))
    return tasks


def task_done(kind: str, name: str) -> bool:
    spec = MODEL_BY_NAME[name]
    if kind == "dolly_gen":
        return _dolly_jsonl_complete(dolly_jsonl_path(name))
    if kind == "mt_bench_gen":
        return find_mt_bench_answers(spec) is not None
    if kind == "eval_suite":
        return find_eval_suite_result(name) is not None
    if kind == "squad":
        return find_squad_result(spec) is not None
    if kind == "mt_bench_judge":
        return find_mt_bench_score(spec) is not None
    if kind == "win_rate":
        return find_win_rate_result(spec) is not None
    raise ValueError(f"Unknown task kind {kind!r}")


def task_ready(kind: str, name: str) -> bool:
    spec = MODEL_BY_NAME[name]
    if kind == "mt_bench_judge":
        return find_mt_bench_answers(spec) is not None
    if kind == "win_rate":
        return _dolly_jsonl_complete(dolly_jsonl_path(name)) and CLEAN_REF_JSONL.is_file()
    return True


def build_command(kind: str, name: str, args: argparse.Namespace) -> list[str]:
    spec = MODEL_BY_NAME[name]
    base_model = resolve_public_model("Qwen2.5-0.5B", args.base_model)
    teacher_model = resolve_public_model("Qwen2.5-14B-Instruct", args.teacher_model)
    ppl_model = resolve_public_model("Llama-3-8B", args.ppl_model)
    judge_model = resolve_public_model("Qwen3-32B", args.judge_model)

    if kind == "dolly_gen":
        out_jsonl = dolly_jsonl_path(name)
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        base_jsonl = ROOT / "wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.jsonl"
        if not base_jsonl.is_file():
            base_jsonl = out_jsonl.parent / "base_dolly_test.jsonl"
        return [
            sys.executable, str(DOLLY_GEN_SCRIPT),
            "--student-model", str(spec.ckpt),
            "--base-model", base_model,
            "--student-output", str(out_jsonl),
            "--base-output", str(base_jsonl),
            "--gamma", "0.5",
            "--delta", "3.0",
            "--gpu-memory-utilization", "0.35",
            "--overwrite",
            "--skip-existing-base",
        ]
    if kind == "eval_suite":
        return [
            sys.executable, str(EVAL_SUITE_SCRIPT),
            "--model-name", name,
            "--model-path", str(spec.ckpt),
            "--group", f"paper_tables_{spec.method}",
            "--seed", "42",
            "--out-dir", str(EVAL_SUITE_OUT),
            "--base-model", base_model,
            "--teacher-model", teacher_model,
            "--ppl-model", ppl_model,
            "--gpu-memory-utilization", "0.40",
            "--run-all-detectors",
            "--run-dolly-quality",
            "--run-lmeval",
        ]
    if kind == "squad":
        return [
            sys.executable, str(SQUAD_SCRIPT),
            "--model-path", str(spec.ckpt),
            "--tokenizer-path", base_model,
            "--result-name", name,
            "--num-fewshot", "0",
        ]
    if kind == "mt_bench_gen":
        return [
            sys.executable, str(MT_BENCH_SCRIPT),
            "--generate-only",
            "--model-path", str(spec.ckpt),
            "--result-name", name,
            "--judge-model-path", judge_model,
        ]
    if kind == "mt_bench_judge":
        return [
            sys.executable, str(Path(__file__).resolve().parent / "run_mt_bench_greedy.py"),
            "--judge-only",
            "--model-path", str(spec.ckpt),
            "--result-name", name,
            "--judge-model-path", judge_model,
        ]
    if kind == "win_rate":
        return [
            sys.executable, str(SOFT_WIN_SCRIPT),
            "--input-file", str(dolly_jsonl_path(name)),
            "--reference-file", str(CLEAN_REF_JSONL),
            "--results-dir", str(SOFT_WIN_OUT),
            "--history-file", str(SOFT_WIN_HISTORY),
            "--judge-model-path", judge_model,
        ]
    raise ValueError(f"Unknown task kind {kind!r}")


def _fmt(v: Any, spec: str = ".2f", suffix: str = "") -> str:
    if not _num(v):
        return "--"
    return f"{float(v):{spec}}{suffix}"


def collect_summary() -> dict[str, Any]:
    rows: dict[str, dict[str, Any]] = {}
    for m in MODELS:
        job = _read_json(m.job_json)
        jm = job.get("metrics") or {}
        ev = find_eval_suite_result(m.name)
        sq = find_squad_result(m)
        mt = find_mt_bench_score(m)
        wr = find_win_rate_result(m)
        stopping = audit_file(dolly_jsonl_path(m.name))
        rows[m.name] = {
            "method": m.method,
            "n": m.n,
            "ckpt": m.ckpt_rel,
            "job_metrics": jm,
            "eval_suite": ev,
            "eos_end_pct": stopping["eos_end_pct"],
            "dolly_stopping": stopping,
            "squad": sq,
            "mt_bench": mt,
            "win_rate": wr,
            "dolly_jsonl_ready": _dolly_jsonl_complete(dolly_jsonl_path(m.name)),
            "mt_bench_answers_ready": find_mt_bench_answers(m) is not None,
        }

    all_tasks = small_tasks() + judge_tasks()
    done_list = [f"{k}:{n}" for k, n in all_tasks if task_done(k, n)]
    pend_list = [f"{k}:{n}" for k, n in all_tasks if not task_done(k, n)]
    return {
        "updated": datetime.now(timezone.utc).isoformat(),
        "total_tasks": len(all_tasks),
        "done_count": len(done_list),
        "pending": pend_list,
        "models": rows,
    }


def render_summary_md(snap: dict[str, Any]) -> str:
    lines = [
        "# Final Paper Tables Fill Summary (`A_gain` M1+M2 & `RB_cross` M1+M2+M3, seed 42)",
        "",
        f"- Updated (UTC): `{snap['updated']}`",
        f"- Progress: **{snap['done_count']} / {snap['total_tasks']}** tasks complete",
        f"- Pending: {', '.join(snap['pending']) if snap['pending'] else 'none'}",
        "",
        "## 1. Table 23 Fill Slots (`SQuAD 1.1`, `MT-Bench`, `Win vs. Clean`, `n=1 OW orig.`)",
        "",
        "| Model | n | SQuAD EM ↑ | SQuAD F1 ↑ | MT-Bench ↑ | Win vs. Clean ↑ | Legacy OW orig z / TPR@5% |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for m in MODELS:
        r = snap["models"][m.name]
        sq = r["squad"] or {}
        mt = r["mt_bench"] or {}
        wr = r["win_rate"] or {}
        ow_str = "--"
        if r["eval_suite"]:
            ow = (r["eval_suite"].get("open_weight") or {}).get("orig") or {}
            oz = ow.get("center_z", ow.get("z_score"))
            ot = ow.get("tpr_5pct", ow.get("tpr_at_5pct"))
            if _num(oz):
                ow_str = f"{float(oz):+.2f} / {_fmt(ot, '.1f', '%')}"
        lines.append(
            f"| `{m.name}` | {m.n} | {_fmt(sq.get('em'))} | {_fmt(sq.get('f1'))} "
            f"| {_fmt(mt.get('overall'))} | {_fmt(wr.get('win_rate_pct'), '.2f', '%')} | {ow_str} |"
        )

    lines += [
        "",
        "## 2. Table 14 (`n=1` Dolly-500 Text Quality & LLM-Judge)",
        "",
        "Below cap compares re-tokenized answer length with the recorded generation limit. "
        "Stop counts `finish_reason=stop`. EOS end additionally requires a final EOS token. "
        "N/A indicates incomplete evidence for the 500 responses.",
        "",
        "| Model | ROUGE 14B | ROUGE Hum | SeqRep3 Mean | SevRep % | Below cap % | Stop % | EOS end % | Llama3 PPL | Full / Q1 NLL | Win vs. Clean |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for name in N1_NAMES:
        r = snap["models"][name]
        jm = r["job_metrics"]
        # Old snapshots may have an unverified 0.0 in the legacy scalar.
        stopping = r.get("dolly_stopping") or {}
        dq = (r["eval_suite"] or {}).get("dolly_quality") or {}
        wr = r["win_rate"] or {}
        lines.append(
            f"| `{name}` | {_fmt(dq.get('rouge_l_14b_clean'), '.3f')} | {_fmt(dq.get('rouge_l_human'), '.3f')} "
            f"| {_fmt(dq.get('seq_rep_3'), '.3f')} "
            f"| {_fmt(dq.get('severe_rep_pct'), '.2f', '%')} | {pct(stopping.get('below_cap_pct'))} "
            f"| {pct(stopping.get('stop_pct'))} | {pct(stopping.get('eos_end_pct'))} "
            f"| {_fmt(dq.get('ppl_llama3_8b'))} "
            f"| {_fmt(jm.get('clean_nll'), '.4f')} / {_fmt(jm.get('q1_nll'), '.4f')} "
            f"| {_fmt(wr.get('win_rate_pct'), '.2f', '%')} |"
        )

    lines += [
        "",
        "## 3. Table 15 / 21 (`n=1` General Downstream Capabilities)",
        "",
        "| Model | MT-Bench | ARC-Easy | HellaSwag | PIQA | BoolQ | Avg-4 | SQuAD EM / F1 | LAMBADA Acc / PPL |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for name in N1_NAMES:
        r = snap["models"][name]
        lm = (r["eval_suite"] or {}).get("lm_eval") or {}
        sq = r["squad"] or {}
        mt = r["mt_bench"] or {}
        lines.append(
            f"| `{name}` | {_fmt(mt.get('overall'))} | {_fmt(lm.get('arc_easy'))} | {_fmt(lm.get('hellaswag'))} "
            f"| {_fmt(lm.get('piqa'))} | {_fmt(lm.get('boolq'))} | {_fmt(lm.get('avg4'))} "
            f"| {_fmt(sq.get('em'))} / {_fmt(sq.get('f1'))} "
            f"| {_fmt(lm.get('lambada_acc'))} / {_fmt(lm.get('lambada_ppl'))} |"
        )

    lines += [
        "",
        "## 4. Tables 1-6 (`n=1` Unified Three-Paradigm Detection)",
        "",
        "| Model | WM-Basin TPR@10/5/1% & AUROC | Sander TPR@5/1% | OW orig TPR@5/1% / z / -log10p |",
        "|---|---|---|---|",
    ]
    for name in N1_NAMES:
        r = snap["models"][name]
        ev = r["eval_suite"] or {}
        wb = ev.get("wm_basin") or {}
        sd = ev.get("sander24") or {}
        ow = (ev.get("open_weight") or {}).get("orig") or {}
        lines.append(
            f"| `{name}` "
            f"| {_fmt(wb.get('tpr_10pct'), '.1f', '%')} / {_fmt(wb.get('tpr_5pct'), '.1f', '%')} / {_fmt(wb.get('tpr_1pct'), '.1f', '%')} (AUROC {_fmt(wb.get('auroc'), '.3f')}) "
            f"| {_fmt(sd.get('tpr_5pct', sd.get('tpr_at_5pct')), '.1f', '%')} / {_fmt(sd.get('tpr_1pct', sd.get('tpr_at_1pct')), '.1f', '%')} "
            f"| {_fmt(ow.get('tpr_5pct'), '.1f', '%')} / {_fmt(ow.get('tpr_1pct'), '.1f', '%')} / {_fmt(ow.get('center_z'), '+.2f')} / {_fmt(ow.get('neg_log10_p'), '.2f')} |"
        )
    return "\n".join(lines) + "\n"


def refresh_summary(write: bool = True) -> dict[str, Any]:
    snap = collect_summary()
    if write:
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        atomic(OUT_ROOT / "PAPER_TABLES_SUMMARY.md", render_summary_md(snap))
        atomic(OUT_ROOT / "paper_tables_summary.json", snap)
    return snap


def run_worker(args: argparse.Namespace) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    locks_dir = OUT_ROOT / ".locks"
    errors_dir = OUT_ROOT / "errors"
    logs_dir = OUT_ROOT / "logs"
    locks_dir.mkdir(parents=True, exist_ok=True)
    errors_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    task_list = small_tasks() if args.role == "small" else judge_tasks()
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpus)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env["VLLM_USE_V1"] = "0"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("HF_DATASETS_OFFLINE", "1")

    started = time.time_ns()
    last_wait_log = -float("inf")
    while True:
        with lock(locks_dir / "summary"):
            snap = refresh_summary(write=True)
        pending = [(k, n) for k, n in task_list if not task_done(k, n)]
        if not pending:
            print(f"[{args.role} GPU={args.gpus}] All {len(task_list)} role tasks complete! Summary -> {OUT_ROOT / 'PAPER_TABLES_SUMMARY.md'}", flush=True)
            return

        dispatched = False
        waiting_dep = []
        blocked_err = []
        for kind, name in pending:
            tag = f"{kind}__{name}"
            err_file = errors_dir / f"{tag}.log"
            if err_file.is_file() and err_file.stat().st_mtime_ns >= started:
                blocked_err.append(tag)
                continue
            if not task_ready(kind, name):
                waiting_dep.append(tag)
                continue
            with lock(locks_dir / tag, blocking=False) as acquired:
                if not acquired:
                    continue
                if task_done(kind, name):
                    dispatched = True
                    break
                cmd = build_command(kind, name, args)
                log_file = logs_dir / f"{tag}.log"
                print(f"[{args.role} GPU={args.gpus}] START {tag}", flush=True)
                t0 = time.time()
                try:
                    with log_file.open("a", encoding="utf-8") as lf:
                        lf.write(f"\n=== START {datetime.now(timezone.utc).isoformat()} GPU={args.gpus} ===\n")
                        lf.write("CMD: " + " ".join(cmd) + "\n")
                        lf.flush()
                        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
                    if proc.returncode != 0:
                        raise RuntimeError(f"Exit code {proc.returncode}; see {log_file}")
                    if not task_done(kind, name):
                        raise RuntimeError(f"Command exited 0 but output validation failed for {tag}; see {log_file}")
                    print(f"[{args.role} GPU={args.gpus}] DONE  {tag} ({time.time() - t0:.1f}s)", flush=True)
                except Exception:
                    reason = traceback.format_exc()
                    atomic(err_file, reason)
                    print(f"[{args.role} GPU={args.gpus}] FAIL  {tag} -> {err_file}", flush=True)
                with lock(locks_dir / "summary"):
                    refresh_summary(write=True)
                dispatched = True
                break

        if not dispatched:
            if len(blocked_err) == len(pending):
                raise SystemExit(f"[{args.role} GPU={args.gpus}] All remaining tasks failed: {', '.join(blocked_err)}")
            now = time.monotonic()
            if now - last_wait_log >= 60:
                print(
                    f"[{args.role} GPU={args.gpus}] waiting · pending={len(pending)} "
                    f"waiting_dep={len(waiting_dep)} failed={len(blocked_err)}",
                    flush=True,
                )
                last_wait_log = now
            time.sleep(15)


def parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--role", choices=("small", "judge"), default="small")
    p.add_argument("--gpus", type=str, default="0", help="CUDA_VISIBLE_DEVICES string, e.g. '0' or '1' or '0,3'")
    p.add_argument("--base-model", type=str, default=None)
    p.add_argument("--teacher-model", type=str, default=None)
    p.add_argument("--ppl-model", type=str, default=None)
    p.add_argument("--judge-model", type=str, default=None)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--summary-only", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> None:
    os.chdir(ROOT)
    args = parse(argv)
    if args.status or args.summary_only:
        snap = refresh_summary(write=args.summary_only)
        print(render_summary_md(snap))
        return
    if args.dry_run:
        tlist = small_tasks() if args.role == "small" else judge_tasks()
        print(f"Role={args.role} GPU={args.gpus} · {len(tlist)} tasks:")
        for kind, name in tlist:
            st = "DONE" if task_done(kind, name) else ("READY" if task_ready(kind, name) else "WAIT_DEP")
            print(f"  [{st:<8}] {kind:<15} {name}")
        return
    run_worker(args)


if __name__ == "__main__":
    main()
