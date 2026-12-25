"""Fast 4-GPU screening and cross-n validation for M3-MTP on top of A_gain.

Phase 1 (4 jobs at n=2, ~25 min on 4 GPUs):
  - MTP_k2: A_gain + HorizonMTP(horizon=2, weight=0.1, lr_mult=20, scope=all)
  - MTP_k3: A_gain + HorizonMTP(horizon=3, weight=0.1, lr_mult=20, scope=all)
  Directly compared against completed v1 controls (m1, m12, A_gain, A_gain_edge).

Phase 2 (4 jobs at n=1,3 for a chosen winner):
  - Pass --phase 2 --winner MTP_k2 (or MTP_k3) to complete n=1 and n=3.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import fmean
import time
import traceback

from diagnostics.m3_auto import scoring
from diagnostics.m3_auto.jobs import Jobs, MATCHED, MATH_EVAL, ROOT, base_train_args, model_present, read
from diagnostics.m3_auto.report import atomic
from diagnostics.m3_auto.search import input_files, input_hashes, lock, model_dir, preflight
from diagnostics.m3_ab.anchors import controls
from diagnostics.m3_ab.gpu import RetryGPU, WorkerGPU
from diagnostics.m3_ab.plan import ACCURACY, DOMAINS

V1_JOBS = Path("diagnostics/results/m3_ab/v1/jobs")
CORE_MATH = ("chat_gsm8k", "comp_gsm8k", "math500")
SVAMP_MATH = ("chat_svamp", "comp_svamp")


@dataclass(frozen=True)
class MTPMethod:
    name: str
    horizon: int
    weight: float = 0.1
    lr_mult: float = 20.0
    scope: str = "all"


MTP_K2 = MTPMethod("MTP_k2", horizon=2, weight=0.1, lr_mult=20.0, scope="all")
MTP_K3 = MTPMethod("MTP_k3", horizon=3, weight=0.1, lr_mult=20.0, scope="all")
METHODS = {m.name: m for m in (MTP_K2, MTP_K3)}


@dataclass(frozen=True)
class Cell:
    method: MTPMethod
    n: int

    @property
    def tag(self) -> str:
        return f"{self.method.name}_n{self.n}_s42"

    def job(self, domain: str) -> str:
        return f"{self.tag}_{domain}"


def train_args(cell: Cell, domain: str, student: str, ckpt: Path) -> dict:
    args = base_train_args(cell.n, 42, domain, student, ckpt)
    m = cell.method
    args.update(
        match_pool_policy="gain",
        pair_dedupe="none",
        pair_degree_norm="none",
        pair_prefix_balance="none",
        unm_mode="none",
        unm_weight=1.0,
        unm_policy="fixed",
        m3_weight=0.0,
        unmatched_ce_weight=0.0,
        prompt_swap_weight=0.0,
        mtp_horizon=m.horizon,
        mtp_weight=m.weight,
        mtp_lr_mult=m.lr_mult,
        mtp_scope=m.scope,
    )
    return args


def check_train(ckpt: Path, args: dict) -> dict:
    s = read(ckpt / "train_summary.json")
    if not model_present(ckpt / "hf_model") or s["steps"] <= 0 or not math.isfinite(s["mean_grad_norm"]):
        raise ValueError(f"Incomplete training in {ckpt}")
    for k, v in args.items():
        if s["args"][k] != v:
            raise ValueError(f"Training argument {k} differs for {ckpt}")
    mtp_info = s.get("mtp")
    if not (isinstance(mtp_info, dict) and mtp_info.get("horizon") == args["mtp_horizon"]
            and mtp_info.get("total_positions", 0) > 0 and math.isfinite(mtp_info.get("mean_loss", float("nan")))):
        raise ValueError(f"Missing or invalid HorizonMTP diagnostics in {ckpt}")
    keys = (
        "steps", "elapsed_sec", "mean_grad_norm", "grad_clip_rate", "overall_coverage_rate",
        "overall_positions", "overall_sampled_locations", "overall_total_pairs",
    )
    return dict({k: s[k] for k in keys}, mtp=mtp_info, args=args)


class MTPJobs(Jobs):
    training_args = staticmethod(train_args)
    validate_training = staticmethod(check_train)

    def __init__(self, run_id: str, student: str, teacher: str, total_gb: float):
        super().__init__(run_id, student, teacher, total_gb, reuse=False)
        self.out = Path("diagnostics/results/m3_mtp") / run_id
        self.ckpt = Path("checkpoints/m3_mtp") / run_id
        self.util = f"{12 / total_gb:.5f}"
        self.eval_gb = 16.0

    def admission(self, cell: Cell, domain: str) -> float:
        ckpt = self.ckpt / cell.job(domain)
        if (ckpt / "train_summary.json").is_file():
            try:
                check_train(ckpt, train_args(cell, domain, self.student, ckpt))
                return self.eval_gb
            except (OSError, KeyError, ValueError, TypeError):
                pass
        return self.train_gb


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--run-id", default="v1")
    p.add_argument("--phase", type=int, default=1, choices=(1, 2),
                   help="1 = screen MTP_k2 and MTP_k3 at n=2 (4 jobs); 2 = expand winner to n=1,3 (+4 jobs)")
    p.add_argument("--winner", choices=tuple(METHODS), default=None,
                   help="Required when --phase 2: which MTP candidate to expand to n=1,3")
    p.add_argument("--handoff-gb", type=float, default=20.0)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = p.parse_args(argv)
    if args.gpu < 0 or not 0 <= args.handoff_gb <= 24 or not re.fullmatch(r"[\w-]{1,48}", args.run_id):
        p.error("Invalid gpu, handoff-gb or run-id")
    if args.phase == 2 and args.winner is None:
        p.error("--phase 2 requires --winner (MTP_k2 or MTP_k3)")
    return args


def target_jobs(phase: int, winner: str | None = None) -> list[tuple[Cell, str]]:
    if phase == 1:
        return [
            (Cell(MTP_K2, 2), "math"),
            (Cell(MTP_K2, 2), "dolly"),
            (Cell(MTP_K3, 2), "math"),
            (Cell(MTP_K3, 2), "dolly"),
        ]
    assert winner is not None
    m = METHODS[winner]
    return [
        (Cell(m, 3), "math"),
        (Cell(m, 1), "math"),
        (Cell(m, 3), "dolly"),
        (Cell(m, 1), "dolly"),
        (Cell(m, 2), "math"),
        (Cell(m, 2), "dolly"),
    ]


def _load_v1_controls() -> dict[tuple[str, int], dict]:
    out: dict[tuple[str, int], dict] = {}
    if not V1_JOBS.is_dir():
        return out
    for name in ("A_gain", "A_gain_edge"):
        for n in (1, 2, 3):
            dp = V1_JOBS / f"{name}_n{n}_s42_dolly.json"
            mp = V1_JOBS / f"{name}_n{n}_s42_math.json"
            if dp.is_file() and mp.is_file():
                out[(name, n)] = scoring.score(n, read(dp)["metrics"], read(mp)["metrics"])
    return out


def _load_mtp_jobs(out: Path) -> dict[str, dict]:
    data: dict[str, dict] = {}
    for m in METHODS.values():
        for n in (1, 2, 3):
            for d in DOMAINS:
                name = Cell(m, n).job(d)
                p = out / "jobs" / f"{name}.json"
                if p.is_file():
                    entry = read(p)
                    if entry.get("job") != name:
                        raise ValueError(f"Incorrect job payload in {p}")
                    scoring._gate(d, entry["metrics"])
                    data[name] = entry
    return data


def _acc_deltas(row: dict) -> tuple[float, float, float]:
    mb = row["breakdown"]["math"]
    return (
        fmean(mb[k]["delta"] for k in ACCURACY),
        fmean(mb[k]["delta"] for k in CORE_MATH),
        fmean(mb[k]["delta"] for k in SVAMP_MATH),
    )


def render_report(snapshot: dict) -> str:
    req = snapshot["required"]
    pend = snapshot["pending"]
    lines = [
        "# M3-MTP Screening · Watermark-Blind Horizon-Shifted Multi-Token Prediction (seed 42)",
        "",
        f"UTC {snapshot['updated']} · phase {snapshot['phase']} · {len(req) - len(pend)}/{len(req)} complete",
        "Pending · " + (", ".join(pend) or "none"),
        "",
        "Base M1+M2 = A_gain (Marginal Coverage Gain). Anchor 0.0000 = historical M1+M2.",
        "",
        "## Paired results vs M1, M1+M2 (A_gain), and A_gain_edge",
        "",
        "| Method | Gate | Dolly | Math | Lower | Mean | vs A_gain (D / M) | D 5T | NLL / Q1 | Rep | ROUGE | Chat GS / SV | Comp GS / SV / M500 | M NLL | Rep |",
        "|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|---|---|---:|---:|",
    ]
    v1_ctrl = snapshot["v1_controls"]
    widths = sorted({n for _, n in snapshot["pairs"]} | {2})
    for n in widths:
        base_gain = v1_ctrl.get(("A_gain", n))
        rows_to_show = [
            (f"m1 n{n}", snapshot["references"]["m1"][n]),
            (f"m12 (old) n{n}", snapshot["references"]["m12"][n]),
        ]
        if base_gain is not None:
            rows_to_show.append((f"A_gain (M1+M2) n{n}", base_gain))
        if ("A_gain_edge", n) in v1_ctrl:
            rows_to_show.append((f"A_gain_edge n{n}", v1_ctrl[("A_gain_edge", n)]))
        for m in METHODS.values():
            if (m.name, n) in snapshot["pairs"]:
                rows_to_show.append((f"{m.name} n{n}", snapshot["pairs"][(m.name, n)]))
        for label, s in rows_to_show:
            d, m_rec = s["dolly"], s["math"]
            if base_gain is not None:
                vs = f"{s['dolly_score'] - base_gain['dolly_score']:+.3f} / {s['math_score'] - base_gain['math_score']:+.3f}"
            else:
                vs = "—"
            lines.append(
                f"| {label} | {'PASS' if s['gate'] else 'FAIL'} | {s['dolly_score']:+.4f} | {s['math_score']:+.4f} "
                f"| {s['score']:+.4f} | {s['mean_score']:+.4f} | {vs} | {d['avg5']:.2f} "
                f"| {d['clean_nll']:.4f} / {d['q1_nll']:.4f} | {d['severe_rep_pct']:.1f} | {d['rouge_14b']:.4f} "
                f"| {m_rec['chat_gsm8k']:.2f} / {m_rec['chat_svamp']:.2f} "
                f"| {m_rec['comp_gsm8k']:.2f} / {m_rec['comp_svamp']:.2f} / {m_rec['math500']:.2f} "
                f"| {m_rec['clean_nll']:.4f} | {m_rec['severe_rep_pct']:.1f} |"
            )

    if snapshot["cross_n"]:
        lines += [
            "",
            "## Cross-n summary (n=1,2,3 complete)",
            "",
            "| Method | Gate | Dolly | Math | Lower | Mean | Δ5T | ΔMath5 (pp) | ΔCore3 (pp) | ΔSVAMP (pp) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for label, agg in snapshot["cross_n"].items():
            lines.append(
                f"| {label} | {'PASS' if agg['gate'] else 'FAIL'} | {agg['dolly_score']:+.4f} | {agg['math_score']:+.4f} "
                f"| {agg['score']:+.4f} | {agg['mean_score']:+.4f} | {agg['avg5_delta']:+.2f} "
                f"| {agg['math_acc_delta']:+.2f} | {agg['core3_delta']:+.2f} | {agg['svamp_delta']:+.2f} |"
            )

    lines += [
        "",
        "## Completed M3-MTP domain evaluations & watermark audit",
        "",
        "| Job | Gate | BB / filtered | OW train / orig | orig TPR % | MTP pos | Collisions | MTP loss | Grad norm |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, entry in sorted(snapshot["jobs"].items()):
        d, tr = entry["metrics"], entry["train"]
        mtp_info = tr["mtp"]
        reason = ", ".join(scoring._gate(name.rsplit("_", 1)[1], d)) or "PASS"
        lines.append(
            f"| {name} | {reason.replace('|', '')} | {d['bb_full_z']:+.2f} / {d['bb_sander_z']:+.2f} "
            f"| {d['ow_train_z']:+.2f} / {d['ow_orig_z']:+.2f} | {d['ow_orig_tpr5']:.2f} "
            f"| {mtp_info['total_positions']} | {mtp_info['total_collisions']} "
            f"| {mtp_info['mean_loss']:.4f} | {tr['mean_grad_norm']:.3f} |"
        )
    return "\n".join(lines)


def _agg3(parts: list[dict]) -> dict:
    agg = scoring.aggregate(parts)
    agg["avg5_delta"] = fmean(p["breakdown"]["dolly"]["avg5"]["delta"] for p in parts)
    agg["math_acc_delta"] = fmean(p["breakdown"]["math"][k]["delta"] for p in parts for k in ACCURACY)
    agg["core3_delta"] = fmean(p["breakdown"]["math"][k]["delta"] for p in parts for k in CORE_MATH)
    agg["svamp_delta"] = fmean(p["breakdown"]["math"][k]["delta"] for p in parts for k in SVAMP_MATH)
    return agg


def refresh(out: Path, refs: dict, phase: int, winner: str | None = None, write: bool = True):
    entries = _load_mtp_jobs(out)
    required = target_jobs(phase, winner)
    pending = [(c, d) for c, d in required if c.job(d) not in entries]
    v1_ctrl = _load_v1_controls()
    pairs: dict[tuple[str, int], dict] = {}
    for m in METHODS.values():
        for n in (1, 2, 3):
            c = Cell(m, n)
            if c.job("dolly") in entries and c.job("math") in entries:
                pairs[(m.name, n)] = scoring.score(
                    n, entries[c.job("dolly")]["metrics"], entries[c.job("math")]["metrics"]
                )

    cross_n: dict[str, dict] = {}
    for m in METHODS.values():
        if all((m.name, n) in pairs for n in (1, 2, 3)):
            if not cross_n:
                cross_n["m1"] = _agg3([refs["m1"][n] for n in (1, 2, 3)])
                cross_n["m12 (old)"] = _agg3([refs["m12"][n] for n in (1, 2, 3)])
                if all(("A_gain", n) in v1_ctrl for n in (1, 2, 3)):
                    cross_n["A_gain (M1+M2)"] = _agg3([v1_ctrl[("A_gain", n)] for n in (1, 2, 3)])
                if all(("A_gain_edge", n) in v1_ctrl for n in (1, 2, 3)):
                    cross_n["A_gain_edge"] = _agg3([v1_ctrl[("A_gain_edge", n)] for n in (1, 2, 3)])
            cross_n[m.name] = _agg3([pairs[(m.name, n)] for n in (1, 2, 3)])

    snapshot = dict(
        updated=datetime.now(timezone.utc).isoformat(),
        phase=phase,
        winner=winner,
        required=[c.job(d) for c, d in required],
        pending=[c.job(d) for c, d in pending],
        references=refs,
        v1_controls=v1_ctrl,
        pairs=pairs,
        cross_n=cross_n,
        jobs=entries,
    )
    if write:
        atomic(out / "M3_MTP_REPORT.md", render_report(snapshot))
        serializable = dict(snapshot, v1_controls={f"{k[0]}_n{k[1]}": v for k, v in v1_ctrl.items()},
                            pairs={f"{k[0]}_n{k[1]}": v for k, v in pairs.items()})
        atomic(out / "mtp_summary.json", serializable)
    return pending, snapshot


def build_manifest(runner: MTPJobs, refs: dict, check_args) -> dict:
    sources = [Path(MATCHED) / (name + ".py") for name in ("train", "loss", "mtp", "eval_ngram_radioactivity")]
    sources += [Path(MATH_EVAL), Path("warmup_debias/common/data.py"), Path("warmup_debias/common/train_utils.py")]
    sources += [Path("diagnostics/m3_auto/scoring.py"), Path("diagnostics/m3_auto/jobs.py"), Path("diagnostics/m3_mtp/screen.py")]
    files = input_files(check_args, runner.student, runner.teacher)
    for root in (Path(runner.student), Path(runner.teacher)):
        files.update(p for name in ("tokenizer.json", "merges.txt", "vocab.json", "generation_config.json")
                     if (p := root / name).is_file())
    files.update(p for p in Path(runner.student).iterdir() if p.suffix in (".bin", ".safetensors"))
    return dict(
        version=1,
        code=input_hashes(sources),
        inputs=input_hashes(files),
        seed=42,
        references=hashlib.sha256(json.dumps(refs, sort_keys=True).encode()).hexdigest(),
    )


def init_run(runner: MTPJobs, config: dict) -> None:
    out = runner.out
    with lock(out / ".locks" / "state"):
        path = out / "manifest.json"
        if path.is_file():
            if read(path) != config:
                raise ValueError("Different M3-MTP code, protocol or inputs. Refusing to mix results.")
        elif any((out / "jobs").glob("*.json")) or any(runner.ckpt.glob("*/train_summary.json")):
            raise ValueError("Missing manifest for existing M3-MTP artifacts.")
        else:
            atomic(path, config)


def work(args, runner: MTPJobs, refs: dict, guard: WorkerGPU) -> None:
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
                todo, snap = refresh(out, refs, args.phase, args.winner, write=True)
                previous = marker
                print(
                    f"[M3-MTP Phase {args.phase}] {len(snap['required']) - len(todo)}/{len(snap['required'])} "
                    f"complete · {len(todo)} pending",
                    flush=True,
                )
        if not todo:
            guard.release()
            print(f"[complete] {out / 'M3_MTP_REPORT.md'}", flush=True)
            return

        free = guard.available_gb()
        now = time.monotonic()
        waitable, blocked = False, []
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
    out = Path("diagnostics/results/m3_mtp") / args.run_id
    if args.status:
        _, snap = refresh(out, refs, args.phase, args.winner, write=False)
        print(render_report(snap))
        return
    if args.dry_run:
        todo, snap = refresh(out, refs, args.phase, args.winner, write=False)
        print(f"M3-MTP Phase {args.phase}: {len(snap['required'])} target jobs, {len(todo)} pending:")
        for c, d in todo:
            print(" ", c.job(d))
        return

    student, teacher = model_dir("Qwen2.5-0.5B"), model_dir("Qwen2.5-14B-Instruct")
    check_args = argparse.Namespace(gpu=str(args.gpu), until=3, squad=False)
    total = preflight(check_args, student, teacher)
    runner = MTPJobs(args.run_id, student, teacher, total)
    config = build_manifest(runner, refs, check_args)
    if args.check:
        if (out / "manifest.json").exists() and read(out / "manifest.json") != config:
            raise SystemExit("Existing M3-MTP run has a different manifest")
        print("Preflight passed. No GPU training started.")
        return
    init_run(runner, config)
    with WorkerGPU(args.gpu, args.handoff_gb) as guard:
        work(args, runner, refs, guard)


if __name__ == "__main__":
    main()
