"""Focused two-phase n=1,2,3 validation for Route A (Gain + Edge).

Reuses the existing v1 manifest, checkpoints, job JSONs, WorkerGPU guard and
historical controls without modifying v1's M3_LEADERBOARD.md or champion.json.

Phase 1: complete A_gain_edge on n=1,3 (4 new jobs, reusing n=2).
Phase 2: complete A_gain on n=1,3 (4 new jobs, reusing n=2) for full ablations.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import re
from statistics import fmean
import time
import traceback

from diagnostics.m3_auto import scoring
from diagnostics.m3_auto.jobs import ROOT, read
from diagnostics.m3_auto.report import atomic
from diagnostics.m3_auto.search import lock, model_dir, preflight
from .anchors import controls
from .gpu import RetryGPU, WorkerGPU
from .jobs import ABJobs
from .plan import ACCURACY, Cell, DOMAINS, EDGE, GAIN, JOINT, paired, summary
from .report import load
from .search import init_run, manifest

CORE_MATH = ("chat_gsm8k", "comp_gsm8k", "math500")
SVAMP_MATH = ("chat_svamp", "comp_svamp")
PHASE_METHODS = {
    1: (JOINT,),
    2: (JOINT, GAIN),
}
ROUTE_A_METHODS = (EDGE, GAIN, JOINT)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpu", type=int, default=0, help="One physical GPU per terminal")
    p.add_argument("--run-id", default="v1", help="Share the v1 run directory to reuse n=2 results")
    p.add_argument("--phase", type=int, default=1, choices=(1, 2),
                   help="1 = complete A_gain_edge (4 jobs); 2 = also complete A_gain ablations (+4 jobs)")
    p.add_argument("--handoff-gb", type=float, default=20.0)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Preview pending jobs without touching GPUs")
    mode.add_argument("--status", action="store_true", help="Render the Route A ablation report without a GPU")
    mode.add_argument("--check", action="store_true", help="Verify server prerequisites and v1 manifest")
    args = p.parse_args(argv)
    if args.gpu < 0 or not 0 <= args.handoff_gb <= 24 or not re.fullmatch(r"[\w-]{1,48}", args.run_id):
        p.error("Use a nonnegative GPU id, handoff in [0,24] and a simple run id")
    return args


def target_jobs(phase: int) -> list[tuple[Cell, str]]:
    """Order n=3/n=1 Math before Dolly so strict Math gates surface early."""
    ordered: list[tuple[Cell, str]] = []
    for method in PHASE_METHODS[phase]:
        for domain in ("math", "dolly"):
            for n in (3, 1, 2):
                ordered.append((Cell(method, n), domain))
    return ordered


def _acc_deltas(row: dict) -> tuple[float, float, float]:
    mb = row["breakdown"]["math"]
    all5 = fmean(mb[k]["delta"] for k in ACCURACY)
    core3 = fmean(mb[k]["delta"] for k in CORE_MATH)
    svamp = fmean(mb[k]["delta"] for k in SVAMP_MATH)
    return all5, core3, svamp


def _across_n(rows: dict, method) -> dict | None:
    if not all(Cell(method, n) in rows for n in (1, 2, 3)):
        return None
    parts = [rows[Cell(method, n)] for n in (1, 2, 3)]
    agg = summary(rows, method, (1, 2, 3))
    agg["core3_delta"] = fmean(p["breakdown"]["math"][k]["delta"] for p in parts for k in CORE_MATH)
    agg["svamp_delta"] = fmean(p["breakdown"]["math"][k]["delta"] for p in parts for k in SVAMP_MATH)
    return agg


def _ref_across_n(ref_by_n: dict[int, dict]) -> dict:
    parts = [ref_by_n[n] for n in (1, 2, 3)]
    agg = scoring.aggregate(parts)
    agg["avg5_delta"] = fmean(p["breakdown"]["dolly"]["avg5"]["delta"] for p in parts)
    agg["math_acc_delta"] = fmean(p["breakdown"]["math"][k]["delta"] for p in parts for k in ACCURACY)
    agg["core3_delta"] = fmean(p["breakdown"]["math"][k]["delta"] for p in parts for k in CORE_MATH)
    agg["svamp_delta"] = fmean(p["breakdown"]["math"][k]["delta"] for p in parts for k in SVAMP_MATH)
    return agg


def _delta_line(label: str, child: dict, parent: dict) -> str:
    return (f"- {label} · D {child['dolly_score'] - parent['dolly_score']:+.4f} "
            f"M {child['math_score'] - parent['math_score']:+.4f} "
            f"Mean {child['mean_score'] - parent['mean_score']:+.4f}")


def render_report(snapshot: dict) -> str:
    phase = snapshot["phase"]
    required = snapshot["required"]
    pending = snapshot["pending"]
    done_cnt = len(required) - len(pending)
    lines = [
        "# Route A Validation · Gain + Edge (seed 42)",
        "",
        f"UTC {snapshot['updated']} · phase {phase} · {done_cnt}/{len(required)} phase jobs complete",
        "Pending · " + (", ".join(pending) or "none"),
        "",
        "M1+M2 = 0 for each n. All detection gates retained. SVAMP reported alongside GSM8K/MATH-500.",
        "",
        "## Cross-n summary (n=1,2,3 complete methods)",
        "",
        "| Method | Gate | Dolly | Math | Lower | Mean | Δ5T | ΔMath5 (pp) | ΔCore3 (pp) | ΔSVAMP (pp) | Notes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for label, agg in snapshot["cross_n"].items():
        gate = "PASS" if agg["gate"] else "FAIL"
        notes = "; ".join(agg["reasons"]) if agg["reasons"] else "all 6 gates pass"
        lines.append(
            f"| {label} | {gate} | {agg['dolly_score']:+.4f} | {agg['math_score']:+.4f} "
            f"| {agg['score']:+.4f} | {agg['mean_score']:+.4f} | {agg['avg5_delta']:+.2f} "
            f"| {agg['math_acc_delta']:+.2f} | {agg['core3_delta']:+.2f} | {agg['svamp_delta']:+.2f} | {notes} |"
        )

    lines += [
        "",
        "## Per-n paired results (Route A & controls)",
        "",
        "| Method | Gate | Dolly | Math | Lower | Mean | D 5T | NLL / Q1 | Rep | ROUGE | Chat GS / SV | Comp GS / SV / M500 | M NLL | Rep | ΔCore3 / ΔSVAMP |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|---:|---:|---|",
    ]
    for n in (1, 2, 3):
        for kind in ("m1", "m12", "pg"):
            s = snapshot["references"][kind][n]
            d, m = s["dolly"], s["math"]
            _, core3, svamp = _acc_deltas(s)
            lines.append(
                f"| {kind} n{n} | {'PASS' if s['gate'] else 'FAIL'} | {s['dolly_score']:+.4f} | {s['math_score']:+.4f} "
                f"| {s['score']:+.4f} | {s['mean_score']:+.4f} | {d['avg5']:.2f} | {d['clean_nll']:.4f} / {d['q1_nll']:.4f} "
                f"| {d['severe_rep_pct']:.1f} | {d['rouge_14b']:.4f} | {m['chat_gsm8k']:.2f} / {m['chat_svamp']:.2f} "
                f"| {m['comp_gsm8k']:.2f} / {m['comp_svamp']:.2f} / {m['math500']:.2f} "
                f"| {m['clean_nll']:.4f} | {m['severe_rep_pct']:.1f} | {core3:+.2f} / {svamp:+.2f} |"
            )
        for method in ROUTE_A_METHODS:
            tag = Cell(method, n).tag
            if tag not in snapshot["pairs"]:
                continue
            s = snapshot["pairs"][tag]
            d, m = s["dolly"], s["math"]
            _, core3, svamp = _acc_deltas(s)
            lines.append(
                f"| {tag} | {'PASS' if s['gate'] else 'FAIL'} | {s['dolly_score']:+.4f} | {s['math_score']:+.4f} "
                f"| {s['score']:+.4f} | {s['mean_score']:+.4f} | {d['avg5']:.2f} | {d['clean_nll']:.4f} / {d['q1_nll']:.4f} "
                f"| {d['severe_rep_pct']:.1f} | {d['rouge_14b']:.4f} | {m['chat_gsm8k']:.2f} / {m['chat_svamp']:.2f} "
                f"| {m['comp_gsm8k']:.2f} / {m['comp_svamp']:.2f} / {m['math500']:.2f} "
                f"| {m['clean_nll']:.4f} | {m['severe_rep_pct']:.1f} | {core3:+.2f} / {svamp:+.2f} |"
            )

    lines += ["", "## Ablation deltas", ""]
    lines.extend(snapshot["deltas"] or ["- Pending additional paired runs."])

    lines += [
        "",
        "## Route A domain evaluations & training diagnostics",
        "",
        "| Job | Gate | BB / filtered | OW train / orig | orig TPR % | Coverage % | Pairs removed | Grad norm |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for name, entry in snapshot["route_a_jobs"].items():
        d, tr = entry["metrics"], entry["train"]
        reason = ", ".join(scoring._gate(name.rsplit("_", 1)[1], d)) or "PASS"
        lines.append(
            f"| {name} | {reason.replace('|', '')} | {d['bb_full_z']:+.2f} / {d['bb_sander_z']:+.2f} "
            f"| {d['ow_train_z']:+.2f} / {d['ow_orig_z']:+.2f} | {d['ow_orig_tpr5']:.2f} "
            f"| {tr['overall_coverage_rate'] * 100:.2f} | {tr['overall_duplicate_pairs_removed']} "
            f"| {tr['mean_grad_norm']:.3f} |"
        )
    return "\n".join(lines)


def refresh_supplement(out: Path, references: dict, phase: int, write: bool = True):
    entries = load(out)
    required = target_jobs(phase)
    pending = [(c, d) for c, d in required if c.job(d) not in entries]
    rows = paired({k: v["metrics"] for k, v in entries.items()})

    cross_n = {
        "m1": _ref_across_n(references["m1"]),
        "m12 (anchor)": _ref_across_n(references["m12"]),
        "pg (legacy)": _ref_across_n(references["pg"]),
    }
    for m in ROUTE_A_METHODS:
        agg = _across_n(rows, m)
        if agg is not None:
            cross_n[m.name] = agg

    deltas: list[str] = []
    if JOINT.name in cross_n and GAIN.name in cross_n:
        deltas.append(_delta_line("A_gain_edge vs A_gain (M3 Edge across n)", cross_n[JOINT.name], cross_n[GAIN.name]))
    if JOINT.name in cross_n and EDGE.name in cross_n:
        deltas.append(_delta_line("A_gain_edge vs A_edge (M2 Gain across n)", cross_n[JOINT.name], cross_n[EDGE.name]))
    if GAIN.name in cross_n:
        deltas.append(_delta_line("A_gain vs m12 (new M2 across n)", cross_n[GAIN.name], cross_n["m12 (anchor)"]))
    for n in (1, 2, 3):
        if Cell(JOINT, n) in rows and Cell(GAIN, n) in rows:
            deltas.append(_delta_line(f"n{n} A_gain_edge vs A_gain (M3 Edge)", rows[Cell(JOINT, n)], rows[Cell(GAIN, n)]))
        if Cell(JOINT, n) in rows and Cell(EDGE, n) in rows:
            deltas.append(_delta_line(f"n{n} A_gain_edge vs A_edge (M2 Gain)", rows[Cell(JOINT, n)], rows[Cell(EDGE, n)]))

    route_a_names = {Cell(m, n).job(d) for m in ROUTE_A_METHODS for n in (1, 2, 3) for d in DOMAINS}
    route_a_jobs = {k: v for k, v in sorted(entries.items()) if k in route_a_names}
    pairs = {Cell(m, n).tag: rows[Cell(m, n)] for m in ROUTE_A_METHODS for n in (1, 2, 3) if Cell(m, n) in rows}

    snapshot = dict(
        updated=datetime.now(timezone.utc).isoformat(),
        phase=phase,
        required=[c.job(d) for c, d in required],
        pending=[c.job(d) for c, d in pending],
        references=references,
        cross_n=cross_n,
        pairs=pairs,
        deltas=deltas,
        route_a_jobs=route_a_jobs,
    )
    if write:
        atomic(out / "gain_edge_summary.json", snapshot)
        atomic(out / "GAIN_EDGE_REPORT.md", render_report(snapshot))
    return pending, snapshot


def work(args, runner: ABJobs, refs: dict, guard: WorkerGPU):
    out = runner.out
    locks = out / ".locks"
    started = time.time_ns()
    previous = None
    cooldown, oom = {}, {}
    last_log = -float("inf")
    while True:
        with lock(locks / "state"):
            marker = tuple(sorted(p.name for p in (out / "jobs").glob("*.json")))
            if marker != previous:
                todo, snapshot = refresh_supplement(out, refs, args.phase, write=True)
                previous = marker
                print(
                    f"[Phase {args.phase}] {len(snapshot['required']) - len(todo)}/{len(snapshot['required'])} "
                    f"complete · {len(todo)} pending",
                    flush=True,
                )
        if not todo:
            guard.release()
            print(f"[complete] {out / 'GAIN_EDGE_REPORT.md'}", flush=True)
            return

        free = guard.available_gb()
        now = time.monotonic()
        waitable, blocked = False, []
        # Preserve priority order while finishing already-trained checkpoints first.
        order = sorted(
            enumerate((runner.admission(c, d), c, d) for c, d in todo),
            key=lambda item: (item[1][0], item[0]),
        )
        for _, (needed, c, d) in order:
            name = c.job(d)
            output = out / "jobs" / f"{name}.json"
            error = out / "errors" / f"{name}.log"
            if (error.exists() and error.stat().st_mtime_ns >= started) or oom.get(name, 0) >= 2:
                blocked.append(name)
                continue
            waitable = True
            if now < cooldown.get(name, 0) or free < needed:
                continue
            with lock(locks / name, blocking=False) as acquired:
                if not acquired:
                    continue
                if output.exists() or (error.exists() and error.stat().st_mtime_ns >= started):
                    break
                print(f"[GPU {args.gpu}] {name}", flush=True)
                try:
                    data = runner.execute(c, d, guard)
                    with lock(locks / "state"):
                        atomic(output, data)
                except RetryGPU as exc:
                    guard.release()
                    if exc.__cause__ is not None:
                        oom[name] = oom.get(name, 0) + 1
                    cooldown[name] = time.monotonic() + 60
                    print(f"[release] {name} · {exc}", flush=True)
                except Exception:
                    guard.release()
                    reason = traceback.format_exc()
                    atomic(error, reason)
                    print(reason, flush=True)
                break
        else:
            guard.release()
            if not waitable:
                raise SystemExit("Incomplete. Check logs and relaunch to resume: " + ", ".join(blocked))
            if now - last_log >= 60:
                print(
                    f"[GPU {args.gpu}] waiting outside job locks · {free:.1f} GiB free · "
                    f"{len(todo)} pending · {len(blocked)} blocked here",
                    flush=True,
                )
                last_log = now
            time.sleep(10)


def main():
    os.chdir(ROOT)
    args = parse()
    refs = controls()
    out = Path("diagnostics/results/m3_ab") / args.run_id
    if args.status:
        _, snapshot = refresh_supplement(out, refs, args.phase, write=False)
        print(render_report(snapshot))
        return
    if args.dry_run:
        todo, snapshot = refresh_supplement(out, refs, args.phase, write=False)
        print(f"Phase {args.phase} target: {len(snapshot['required'])} jobs. Reused: {len(snapshot['required']) - len(todo)}. Pending ({len(todo)}):")
        for c, d in todo:
            print(" ", c.job(d))
        return

    student, teacher = model_dir("Qwen2.5-0.5B"), model_dir("Qwen2.5-14B-Instruct")
    check_args = argparse.Namespace(gpu=str(args.gpu), until=3, squad=False)
    total = preflight(check_args, student, teacher)
    runner = ABJobs(args.run_id, student, teacher, total)
    config = manifest(runner, refs, check_args)
    if args.check:
        if (out / "manifest.json").exists() and read(out / "manifest.json") != config:
            raise SystemExit("Existing run has a different manifest")
        print("Preflight passed. v1 manifest matches. No GPU training started.")
        return
    init_run(runner, config)
    with WorkerGPU(args.gpu, args.handoff_gb) as guard:
        work(args, runner, refs, guard)


if __name__ == "__main__":
    main()
