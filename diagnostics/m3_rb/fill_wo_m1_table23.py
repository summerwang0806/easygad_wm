#!/usr/bin/env python3
"""Resumable multi-GPU runner for Table 25/23 extra Dolly slots of M2+M3 (w/o M1).

Evaluates the trained Dolly checkpoints from `ablate_wo_m1.py`:
  - `RB_wo_M1_n{1,2,3}_s42_dolly` (and optionally `M2_only_b16_n{1,2,3}_s42_dolly`)

Two cooperative worker roles share file locks under `diagnostics/results/m3_rb/wo_m1/table23/.locks`:
  1. `--role small --gpus <SINGLE_GPU>` (fits on shared 40G/80G cards, ~10-14 GiB VRAM):
       - `dolly_gen` (n=1,2,3): 500 Dolly-test generations for Win-Rate
       - `mt_bench_gen` (n=1,2,3): 80 MT-Bench 2-turn generations
       - `ow_legacy` (n=1 only): exact 512-trace `13_eval_open_weight.py` via `eval_suite.py --run-open-weight`
       - `squad` (n=1,2,3): SQuAD 1.1 full dev (10,570 questions, 0-shot)
  2. `--role judge --gpus <80G_GPU_OR_2x40G>` (uses local Qwen3-32B):
       - `mt_bench_judge` (n=1,2,3) via greedy-locked `run_mt_bench_greedy.py --judge-only`
       - `win_rate` (n=1,2,3) vs fixed `sft_u_clean_s42` Dolly-500 reference

Safe to launch while Stage 1 (`ablate_wo_m1.py`) is still running: each task waits until its
checkpoint (`hf_model/config.json`) exists, and judge tasks wait until generations are complete.

Outputs:
  diagnostics/results/m3_rb/wo_m1/table23/TABLE23_SUMMARY.md
  diagnostics/results/m3_rb/wo_m1/table23/table23_summary.json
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

from diagnostics.m3_auto.jobs import model_present
from diagnostics.m3_auto.report import atomic
from diagnostics.m3_auto.search import lock

OUT_ROOT = ROOT / "diagnostics/results/m3_rb/wo_m1/table23"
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

ALL_METHODS = ("RB_wo_M1", "M2_only_b16")
DEFAULT_METHODS = ("RB_wo_M1",)
ALL_NS = (1, 2, 3)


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


def build_models(run_id: str = "v1", methods: tuple[str, ...] | list[str] = DEFAULT_METHODS, ns: tuple[int, ...] | list[int] = ALL_NS) -> tuple[ModelSpec, ...]:
    specs: list[ModelSpec] = []
    for method in methods:
        for n in ns:
            name = f"{method}_n{n}_s42_dolly"
            specs.append(
                ModelSpec(
                    name=name,
                    method=method,
                    n=n,
                    ckpt_rel=f"checkpoints/m3_rb/wo_m1/{run_id}/{name}/hf_model",
                    job_json_rel=f"diagnostics/results/m3_rb/wo_m1/{run_id}/jobs/{name}.json",
                )
            )
    return tuple(specs)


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


def find_ow_legacy_result(name: str) -> dict[str, Any] | None:
    rec = _read_json(EVAL_SUITE_OUT / name / "eval_record.json")
    ow = rec.get("open_weight") if isinstance(rec, dict) else None
    if isinstance(ow, dict) and isinstance(ow.get("orig"), dict) and isinstance(ow.get("train"), dict):
        if _num(ow["orig"].get("center_z")) and _num(ow["train"].get("center_z")):
            return ow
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


def small_tasks(models: tuple[ModelSpec, ...]) -> list[tuple[str, str]]:
    """Ordered small-GPU task list: fast generation first so judge workers can start early."""
    tasks: list[tuple[str, str]] = []
    for m in models:
        tasks.append(("dolly_gen", m.name))
    for m in models:
        tasks.append(("mt_bench_gen", m.name))
    for m in models:
        if m.n == 1:
            tasks.append(("ow_legacy", m.name))
    for m in models:
        tasks.append(("squad", m.name))
    return tasks


def judge_tasks(models: tuple[ModelSpec, ...]) -> list[tuple[str, str]]:
    tasks: list[tuple[str, str]] = []
    for m in models:
        tasks.append(("mt_bench_judge", m.name))
    for m in models:
        tasks.append(("win_rate", m.name))
    return tasks


def _ckpt_ready(spec: ModelSpec) -> bool:
    summary = spec.ckpt.parent / "train_summary.json"
    return summary.is_file() and model_present(spec.ckpt)


def task_done(kind: str, spec: ModelSpec) -> bool:
    if kind == "dolly_gen":
        return _dolly_jsonl_complete(dolly_jsonl_path(spec.name))
    if kind == "mt_bench_gen":
        return find_mt_bench_answers(spec) is not None
    if kind == "ow_legacy":
        return find_ow_legacy_result(spec.name) is not None
    if kind == "squad":
        return find_squad_result(spec) is not None
    if kind == "mt_bench_judge":
        return find_mt_bench_score(spec) is not None
    if kind == "win_rate":
        return find_win_rate_result(spec) is not None
    raise ValueError(f"Unknown task kind {kind!r}")


def task_ready(kind: str, spec: ModelSpec) -> bool:
    if kind in ("dolly_gen", "mt_bench_gen", "ow_legacy", "squad"):
        return _ckpt_ready(spec)
    if kind == "mt_bench_judge":
        return _ckpt_ready(spec) and find_mt_bench_answers(spec) is not None
    if kind == "win_rate":
        return _dolly_jsonl_complete(dolly_jsonl_path(spec.name)) and CLEAN_REF_JSONL.is_file()
    raise ValueError(f"Unknown task kind {kind!r}")


def build_command(kind: str, spec: ModelSpec, args: argparse.Namespace) -> list[str]:
    base_model = resolve_public_model("Qwen2.5-0.5B", args.base_model)
    teacher_model = resolve_public_model("Qwen2.5-14B-Instruct", args.teacher_model)
    judge_model = resolve_public_model("Qwen3-32B", args.judge_model)

    if kind == "dolly_gen":
        out_jsonl = dolly_jsonl_path(spec.name)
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
            "--gpu-memory-utilization", str(args.vllm_util),
            "--overwrite",
            "--skip-existing-base",
        ]
    if kind == "ow_legacy":
        return [
            sys.executable, str(EVAL_SUITE_SCRIPT),
            "--model-name", spec.name,
            "--model-path", str(spec.ckpt),
            "--group", f"wo_m1_{spec.method}",
            "--seed", "42",
            "--out-dir", str(EVAL_SUITE_OUT),
            "--base-model", base_model,
            "--teacher-model", teacher_model,
            "--gpu-memory-utilization", str(args.vllm_util),
            "--run-open-weight",
        ]
    if kind == "squad":
        return [
            sys.executable, str(SQUAD_SCRIPT),
            "--model-path", str(spec.ckpt),
            "--tokenizer-path", base_model,
            "--result-name", spec.name,
            "--num-fewshot", "0",
        ]
    if kind == "mt_bench_gen":
        return [
            sys.executable, str(MT_BENCH_SCRIPT),
            "--generate-only",
            "--model-path", str(spec.ckpt),
            "--result-name", spec.name,
            "--judge-model-path", judge_model,
        ]
    if kind == "mt_bench_judge":
        return [
            sys.executable, str(Path(__file__).resolve().parent / "run_mt_bench_greedy.py"),
            "--judge-only",
            "--model-path", str(spec.ckpt),
            "--result-name", spec.name,
            "--judge-model-path", judge_model,
        ]
    if kind == "win_rate":
        return [
            sys.executable, str(SOFT_WIN_SCRIPT),
            "--input-file", str(dolly_jsonl_path(spec.name)),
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


def collect_summary(models: tuple[ModelSpec, ...]) -> dict[str, Any]:
    by_name = {m.name: m for m in models}
    rows: dict[str, dict[str, Any]] = {}
    for m in models:
        job = _read_json(m.job_json)
        jm = job.get("metrics") or {}
        tr = job.get("train") or {}
        ow_leg = find_ow_legacy_result(m.name)
        sq = find_squad_result(m)
        mt = find_mt_bench_score(m)
        wr = find_win_rate_result(m)
        rows[m.name] = {
            "method": m.method,
            "n": m.n,
            "ckpt": m.ckpt_rel,
            "ckpt_ready": _ckpt_ready(m),
            "job_metrics": jm,
            "coverage_pct": 100.0 * float(tr["overall_coverage_rate"]) if _num(tr.get("overall_coverage_rate")) else None,
            "ow_legacy": ow_leg,
            "squad": sq,
            "mt_bench": mt,
            "win_rate": wr,
            "dolly_jsonl_ready": _dolly_jsonl_complete(dolly_jsonl_path(m.name)),
            "mt_bench_answers_ready": find_mt_bench_answers(m) is not None,
        }

    all_tasks = small_tasks(models) + judge_tasks(models)
    done_list = [f"{k}:{n}" for k, n in all_tasks if task_done(k, by_name[n])]
    pend_list = [f"{k}:{n}" for k, n in all_tasks if not task_done(k, by_name[n])]
    return {
        "updated": datetime.now(timezone.utc).isoformat(),
        "total_tasks": len(all_tasks),
        "done_count": len(done_list),
        "pending": pend_list,
        "models": rows,
    }


def render_summary_md(snap: dict[str, Any], models: tuple[ModelSpec, ...]) -> str:
    lines = [
        "# Table 25/23 Complete Fill Summary (`M2 + M3 w/o M1`, Dolly-15k, KGW n=1,2,3, seed 42)",
        "",
        f"- Updated (UTC): `{snap['updated']}`",
        f"- Progress: **{snap['done_count']} / {snap['total_tasks']}** Stage-2 tasks complete",
        f"- Pending: {', '.join(snap['pending']) if snap['pending'] else 'none'}",
        "",
        "## 1. Ready-to-Fill Table 25/23 Rows (Exact Column Order)",
        "",
        "| Method / Panel | Eff. Cov. | BB Full z | BB Sander z | OW orig z | OW orig TPR@5% | OW train z | ROUGE-L (14B) | Sev. Rep. | Clean NLL (Full / Q1) | 5-Task Avg | SQuAD EM | SQuAD F1 | MT-Bench | Win vs. Clean |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for m in models:
        r = snap["models"][m.name]
        jm = r["job_metrics"]
        sq = r["squad"] or {}
        mt = r["mt_bench"] or {}
        wr = r["win_rate"] or {}
        if m.n == 1:
            ow = r["ow_legacy"] or {}
            ow_orig_z = (ow.get("orig") or {}).get("center_z")
            ow_orig_tpr = (ow.get("orig") or {}).get("tpr_5pct")
            ow_train_z = (ow.get("train") or {}).get("center_z")
        else:
            ow_orig_z = jm.get("ow_orig_z")
            ow_orig_tpr = jm.get("ow_orig_tpr5")
            ow_train_z = jm.get("ow_train_z")

        lines.append(
            f"| n={m.n} `{m.method}` "
            f"| {_fmt(r.get('coverage_pct'), '.2f', '%')} "
            f"| {_fmt(jm.get('bb_full_z'), '+.2f')} "
            f"| {_fmt(jm.get('bb_sander_z'), '+.2f')} "
            f"| {_fmt(ow_orig_z, '+.2f')} "
            f"| {_fmt(ow_orig_tpr, '.1f', '%')} "
            f"| {_fmt(ow_train_z, '+.2f')} "
            f"| {_fmt(jm.get('rouge_14b'), '.3f')} "
            f"| {_fmt(jm.get('severe_rep_pct'), '.1f', '%')} "
            f"| {_fmt(jm.get('clean_nll'), '.4f')} / {_fmt(jm.get('q1_nll'), '.4f')} "
            f"| {_fmt(jm.get('avg5'), '.2f')} "
            f"| {_fmt(sq.get('em'), '.2f')} "
            f"| {_fmt(sq.get('f1'), '.2f')} "
            f"| {_fmt(mt.get('overall'), '.2f')} "
            f"| {_fmt(wr.get('win_rate_pct'), '.2f', '%')} |"
        )
    return "\n".join(lines) + "\n"


def refresh_summary(models: tuple[ModelSpec, ...], write: bool = True) -> dict[str, Any]:
    snap = collect_summary(models)
    if write:
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        atomic(OUT_ROOT / "TABLE23_SUMMARY.md", render_summary_md(snap, models))
        atomic(OUT_ROOT / "table23_summary.json", snap)
    return snap


def run_worker(args: argparse.Namespace, models: tuple[ModelSpec, ...]) -> None:
    by_name = {m.name: m for m in models}
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    locks_dir = OUT_ROOT / ".locks"
    errors_dir = OUT_ROOT / "errors"
    logs_dir = OUT_ROOT / "logs"
    for d in (locks_dir, errors_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    task_list = small_tasks(models) if args.role == "small" else judge_tasks(models)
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
            refresh_summary(models, write=True)
        pending = [(k, n) for k, n in task_list if not task_done(k, by_name[n])]
        if not pending:
            print(
                f"[{args.role} GPU={args.gpus}] All {len(task_list)} role tasks complete! "
                f"Summary -> {OUT_ROOT / 'TABLE23_SUMMARY.md'}",
                flush=True,
            )
            return

        dispatched = False
        waiting_dep = []
        blocked_err = []
        for kind, name in pending:
            spec = by_name[name]
            tag = f"{kind}__{name}"
            err_file = errors_dir / f"{tag}.log"
            if err_file.is_file() and err_file.stat().st_mtime_ns >= started:
                blocked_err.append(tag)
                continue
            if not task_ready(kind, spec):
                waiting_dep.append(tag)
                continue
            with lock(locks_dir / tag, blocking=False) as acquired:
                if not acquired:
                    continue
                if task_done(kind, spec):
                    dispatched = True
                    break
                cmd = build_command(kind, spec, args)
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
                    if not task_done(kind, spec):
                        raise RuntimeError(f"Command exited 0 but output validation failed for {tag}; see {log_file}")
                    print(f"[{args.role} GPU={args.gpus}] DONE  {tag} ({time.time() - t0:.1f}s)", flush=True)
                except Exception:
                    reason = traceback.format_exc()
                    atomic(err_file, reason)
                    print(f"[{args.role} GPU={args.gpus}] FAIL  {tag} -> {err_file}", flush=True)
                with lock(locks_dir / "summary"):
                    refresh_summary(models, write=True)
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
    p.add_argument("--gpus", type=str, default="3", help="CUDA_VISIBLE_DEVICES string, e.g. '3' or '2' or '0,3'")
    p.add_argument("--run-id", default="v1")
    p.add_argument("--methods", nargs="+", choices=ALL_METHODS, default=list(DEFAULT_METHODS))
    p.add_argument("--ns", nargs="+", type=int, choices=ALL_NS, default=list(ALL_NS))
    p.add_argument("--vllm-util", type=float, default=0.25, help="vLLM gpu-memory-utilization for small 0.5B tasks")
    p.add_argument("--base-model", type=str, default=None)
    p.add_argument("--teacher-model", type=str, default=None)
    p.add_argument("--judge-model", type=str, default=None)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--summary-only", action="store_true")
    args = p.parse_args(argv)
    if not (0.05 <= args.vllm_util <= 0.90) or not re.fullmatch(r"[\w-]{1,48}", args.run_id):
        p.error("Invalid vllm-util or run-id")
    args.methods = list(dict.fromkeys(args.methods))
    args.ns = list(dict.fromkeys(args.ns))
    return args


def main(argv=None) -> None:
    os.chdir(ROOT)
    args = parse(argv)
    models = build_models(args.run_id, args.methods, args.ns)
    by_name = {m.name: m for m in models}
    if args.status or args.summary_only:
        snap = refresh_summary(models, write=args.summary_only)
        print(render_summary_md(snap, models))
        return
    if args.dry_run:
        tlist = small_tasks(models) if args.role == "small" else judge_tasks(models)
        print(f"Role={args.role} GPU={args.gpus} · {len(tlist)} tasks:")
        for kind, name in tlist:
            spec = by_name[name]
            st = "DONE" if task_done(kind, spec) else ("READY" if task_ready(kind, spec) else "WAIT_DEP")
            print(f"  [{st:<8}] {kind:<15} {name}")
        return
    run_worker(args, models)


if __name__ == "__main__":
    main()
