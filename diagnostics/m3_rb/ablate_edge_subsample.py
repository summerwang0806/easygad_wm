"""Module 3 Edge-Subsampling Ablation: Complete Graph (q=1.0) vs Without-Replacement Edge Subsampling (q in {0.10, 0.25, 0.50}).

Tests whether subsampling a fraction q of undirected edges from the complete cross-response
prefix graph (strictly without replacement, strictly target-free for exact zero watermark bias,
with exact Horvitz-Thompson inclusion scaling m_u / k so E[L_q | batch] == L_RB_cross) saves
compute or improves quality relative to full complete-graph Rao-Blackwellization (`RB_cross`, q=1.0).

Existing completed controls loaded read-only (never modified or overwritten):
  - A_gain   (M1+M2 baseline, random K-sampling w/ replacement): diagnostics/results/m3_ab/v1/jobs
  - RB_cross (Full M3, q=1.00 complete pair graph):              diagnostics/results/m3_rb/v1/jobs
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from statistics import fmean
import time
import traceback

from diagnostics.m3_auto import scoring
from diagnostics.m3_auto.jobs import Jobs, ROOT, base_train_args, model_present, read
from diagnostics.m3_auto.report import atomic
from diagnostics.m3_auto.search import lock, model_dir, preflight
from diagnostics.m3_ab.anchors import controls
from diagnostics.m3_ab.gpu import RetryGPU, WorkerGPU
from diagnostics.m3_ab.plan import ACCURACY, DOMAINS

V1_AB_JOBS = Path("diagnostics/results/m3_ab/v1/jobs")
V1_RB_JOBS = Path("diagnostics/results/m3_rb/v1/jobs")
ALL_NS = (1, 2, 3)


@dataclass(frozen=True)
class SubsampleMethod:
    name: str
    keep_ratio: float
    description: str


SUBSAMPLE_METHODS = (
    SubsampleMethod("RB_sub10", 0.10, "RB-Graph 10% edges sampled without replacement (HT-scaled)"),
    SubsampleMethod("RB_sub25", 0.25, "RB-Graph 25% edges sampled without replacement (HT-scaled)"),
    SubsampleMethod("RB_sub50", 0.50, "RB-Graph 50% edges sampled without replacement (HT-scaled)"),
)
METHODS = {m.name: m for m in SUBSAMPLE_METHODS}
METHOD_NAMES = tuple(m.name for m in SUBSAMPLE_METHODS)


@dataclass(frozen=True)
class Cell:
    method: SubsampleMethod
    n: int

    @property
    def tag(self) -> str:
        return f"{self.method.name}_n{self.n}_s42"

    def job(self, domain: str) -> str:
        return f"{self.tag}_{domain}"


def train_args(cell: Cell, domain: str, student: str, ckpt: Path) -> dict:
    args = base_train_args(cell.n, 42, domain, student, ckpt)
    args.update(
        match_pool_policy="gain",
        pair_dedupe="rb_cross",
        pair_degree_norm="none",
        pair_prefix_balance="none",
        rb_edge_keep_ratio=cell.method.keep_ratio,
        unm_mode="none",
        unm_weight=1.0,
        unm_policy="fixed",
        m3_weight=0.0,
        unmatched_ce_weight=0.0,
        prompt_swap_weight=0.0,
    )
    return args


def check_train(ckpt: Path, args: dict) -> dict:
    s = read(ckpt / "train_summary.json")
    if not model_present(ckpt / "hf_model") or s["steps"] <= 0 or not math.isfinite(s["mean_grad_norm"]):
        raise ValueError(f"Incomplete training in {ckpt}")
    for k, v in args.items():
        got = s["args"].get(k)
        if isinstance(v, float):
            if got is None or abs(float(got) - v) > 1e-9:
                raise ValueError(f"Training argument {k} differs for {ckpt}: expected {v!r}, got {got!r}")
        elif got != v:
            raise ValueError(f"Training argument {k} differs for {ckpt}: expected {v!r}, got {got!r}")
    if s.get("overall_informative_pairs", 0) <= 0:
        raise ValueError(f"No informative pairs logged in {ckpt}")
    keys = (
        "steps", "elapsed_sec", "mean_grad_norm", "grad_clip_rate", "overall_coverage_rate",
        "overall_positions", "overall_sampled_locations", "overall_total_pairs",
        "overall_informative_pairs", "overall_max_node_degree",
    )
    return dict({k: s.get(k, 0) for k in keys}, args=args)


class SubsampleJobs(Jobs):
    training_args = staticmethod(train_args)
    validate_training = staticmethod(check_train)

    def __init__(self, run_id: str, student: str, teacher: str, total_gb: float):
        super().__init__(run_id, student, teacher, total_gb, reuse=False)
        self.out = Path("diagnostics/results/m3_rb/edge_subsample") / run_id
        self.ckpt = Path("checkpoints/m3_rb/edge_subsample") / run_id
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


def _load_job(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def render_report(out_dir: Path, ns: list[int]) -> Path:
    base_controls = controls()
    lines = [
        "# Module 3 Edge-Subsampling Ablation (Without Replacement, HT-Scaled)",
        "",
        f"- Generated (UTC): `{datetime.now(timezone.utc).isoformat()}`",
        "- Protocol: exact same M1 + M2 (`gain`) + M3 (`rb_cross` degree weighting), varying kept edge fraction `q in {0.10, 0.25, 0.50, 1.00}`.",
        "",
        "## 1. Dolly Results (Runtime, Edge Count, Detection & Quality)",
        "",
        "| Method | n | Keep q | Train Time (s) | Total Pairs | Inf Pairs | BB Full / Sander z | OW train z | 5-Task Avg ↑ | Clean NLL ↓ | Q1 NLL ↓ | Sev. Rep. ↓ | ROUGE-L ↑ |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]

    all_rows: list[tuple[str, float, Path]] = []
    for n in ns:
        all_rows.extend([
            (f"A_gain (M1+M2)", 0.0, V1_AB_JOBS / f"A_gain_n{n}_s42_{{dom}}.json"),
            (f"RB_sub10", 0.10, out_dir / "jobs" / f"RB_sub10_n{n}_s42_{{dom}}.json"),
            (f"RB_sub25", 0.25, out_dir / "jobs" / f"RB_sub25_n{n}_s42_{{dom}}.json"),
            (f"RB_sub50", 0.50, out_dir / "jobs" / f"RB_sub50_n{n}_s42_{{dom}}.json"),
            (f"RB_cross (Full M3)", 1.00, V1_RB_JOBS / f"RB_cross_n{n}_s42_{{dom}}.json"),
        ])

    summary_rows: dict[str, list[dict]] = {"dolly": [], "math": []}

    for n in ns:
        specs = [
            ("A_gain (M1+M2)", "rand", V1_AB_JOBS / f"A_gain_n{n}_s42_dolly.json"),
            ("RB_sub10", "10%", out_dir / "jobs" / f"RB_sub10_n{n}_s42_dolly.json"),
            ("RB_sub25", "25%", out_dir / "jobs" / f"RB_sub25_n{n}_s42_dolly.json"),
            ("RB_sub50", "50%", out_dir / "jobs" / f"RB_sub50_n{n}_s42_dolly.json"),
            ("RB_cross (Full)", "100%", V1_RB_JOBS / f"RB_cross_n{n}_s42_dolly.json"),
        ]
        for label, q_str, jp in specs:
            d = _load_job(jp)
            if not d:
                lines.append(f"| {label} | {n} | {q_str} | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |")
                continue
            m = d.get("metrics") or {}
            tr = d.get("train") or {}
            summary_rows["dolly"].append({"label": label, "n": n, "q": q_str, "train": tr, "metrics": m})
            lines.append(
                f"| {label} | {n} | {q_str} | {tr.get('elapsed_sec', 0):.1f} | "
                f"{tr.get('overall_total_pairs', 0):,} | {tr.get('overall_informative_pairs', 0):,} | "
                f"{m.get('bb_full_z', 0):+.2f} / {m.get('bb_sander_z', 0):+.2f} | {m.get('ow_train_z', 0):+.2f} | "
                f"{m.get('avg5', 0):.2f} | {m.get('clean_nll', 0):.4f} | {m.get('q1_nll', 0):.4f} | "
                f"{m.get('severe_rep_pct', 0):.1f}% | {m.get('rouge_14b', 0):.4f} |"
            )

    lines.extend([
        "",
        "## 2. Math Results (Runtime, Edge Count, Detection & Accuracy)",
        "",
        "| Method | n | Keep q | Train Time (s) | Total Pairs | Inf Pairs | BB Full / Sander z | 5-Acc Avg ↑ | Chat GSM / SVAMP | Comp GSM / SVAMP / M500 | Math NLL ↓ | Math Rep. ↓ |",
        "|---|---:|---:|---:|---:|---:|---|---:|---|---|---:|---:|",
    ])
    for n in ns:
        specs = [
            ("A_gain (M1+M2)", "rand", V1_AB_JOBS / f"A_gain_n{n}_s42_math.json"),
            ("RB_sub10", "10%", out_dir / "jobs" / f"RB_sub10_n{n}_s42_math.json"),
            ("RB_sub25", "25%", out_dir / "jobs" / f"RB_sub25_n{n}_s42_math.json"),
            ("RB_sub50", "50%", out_dir / "jobs" / f"RB_sub50_n{n}_s42_math.json"),
            ("RB_cross (Full)", "100%", V1_RB_JOBS / f"RB_cross_n{n}_s42_math.json"),
        ]
        for label, q_str, jp in specs:
            d = _load_job(jp)
            if not d:
                lines.append(f"| {label} | {n} | {q_str} | -- | -- | -- | -- | -- | -- | -- | -- | -- |")
                continue
            m = d.get("metrics") or {}
            tr = d.get("train") or {}
            acc5 = fmean([float(m.get(k, 0.0)) for k in ACCURACY]) if all(k in m for k in ACCURACY) else 0.0
            summary_rows["math"].append({"label": label, "n": n, "q": q_str, "train": tr, "metrics": m, "acc5": acc5})
            lines.append(
                f"| {label} | {n} | {q_str} | {tr.get('elapsed_sec', 0):.1f} | "
                f"{tr.get('overall_total_pairs', 0):,} | {tr.get('overall_informative_pairs', 0):,} | "
                f"{m.get('bb_full_z', 0):+.2f} / {m.get('bb_sander_z', 0):+.2f} | {acc5:.2f} | "
                f"{m.get('chat_gsm8k', 0):.2f} / {m.get('chat_svamp', 0):.2f} | "
                f"{m.get('comp_gsm8k', 0):.2f} / {m.get('comp_svamp', 0):.2f} / {m.get('math500', 0):.2f} | "
                f"{m.get('clean_nll', 0):.4f} | {m.get('severe_rep_pct', 0):.1f}% |"
            )

    lines.append("")
    out_md = out_dir / "EDGE_SUBSAMPLE_REPORT.md"
    out_json = out_dir / "edge_subsample_summary.json"
    atomic(out_md, "\n".join(lines) + "\n")
    atomic(out_json, json.dumps({"ns": ns, "rows": summary_rows}, indent=2, ensure_ascii=False) + "\n")
    print(f"[edge_subsample] Wrote {out_md}", flush=True)
    return out_md


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--run-id", default="v1")
    p.add_argument("--methods", nargs="+", choices=METHOD_NAMES, default=list(METHOD_NAMES))
    p.add_argument("--ns", nargs="+", type=int, choices=ALL_NS, default=[1], help="Default: n=1 (fast check)")
    p.add_argument("--domains", nargs="+", choices=("dolly", "math"), default=["dolly", "math"])
    p.add_argument("--handoff-gb", type=float, default=16.0)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summary-only", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> None:
    os.chdir(ROOT)
    args = parse(argv)
    out_dir = Path("diagnostics/results/m3_rb/edge_subsample") / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(Cell(METHODS[m], n), dom) for n in args.ns for m in args.methods for dom in args.domains]
    if args.summary_only:
        render_report(out_dir, args.ns)
        return
    if args.dry_run:
        print(f"[edge_subsample] run_id={args.run_id} | GPU={args.gpu} | {len(tasks)} tasks:")
        for cell, dom in tasks:
            jp = out_dir / "jobs" / f"{cell.job(dom)}.json"
            st = "DONE" if jp.is_file() else "PENDING"
            print(f"  [{st:7s}] {cell.job(dom)} (q={cell.method.keep_ratio})")
        return

    student = model_dir("Qwen2.5-0.5B")
    teacher = model_dir("Qwen2.5-14B-Instruct")
    check_args = argparse.Namespace(gpu=str(args.gpu), until=max(args.ns), squad=False)
    total_gb = preflight(check_args, student, teacher)
    runner = SubsampleJobs(args.run_id, student, teacher, total_gb)
    locks = out_dir / ".locks"
    locks.mkdir(parents=True, exist_ok=True)
    (out_dir / "jobs").mkdir(parents=True, exist_ok=True)
    (out_dir / "errors").mkdir(parents=True, exist_ok=True)

    with WorkerGPU(args.gpu, args.handoff_gb) as guard:
        for cell, dom in tasks:
            jname = cell.job(dom)
            jp = out_dir / "jobs" / f"{jname}.json"
            if jp.is_file():
                print(f"[edge_subsample] SKIP {jname} (done)", flush=True)
                continue
            while not jp.is_file():
                needed = runner.admission(cell, dom)
                free = guard.available_gb()
                if free < needed:
                    print(
                        f"[GPU {args.gpu}] waiting for VRAM · free={free:.1f} GiB < need={needed:.1f} GiB ({jname})",
                        flush=True,
                    )
                    guard.release()
                    time.sleep(30)
                    continue
                with lock(locks / jname, blocking=False) as acquired:
                    if not acquired:
                        print(f"[edge_subsample] {jname} locked by another worker; skipping", flush=True)
                        break
                    if jp.is_file():
                        break
                    print(f"[GPU {args.gpu}] START {jname} (q={cell.method.keep_ratio})", flush=True)
                    t0 = time.time()
                    try:
                        data = runner.execute(cell, dom, guard)
                        with lock(locks / "state"):
                            atomic(jp, data)
                            render_report(out_dir, args.ns)
                        print(f"[GPU {args.gpu}] DONE {jname} in {time.time() - t0:.1f}s", flush=True)
                    except RetryGPU as exc:
                        guard.release()
                        print(f"[GPU {args.gpu}] RETRY {jname} in 60s · {exc}", flush=True)
                        time.sleep(60)
                    except Exception:
                        guard.release()
                        reason = traceback.format_exc()
                        atomic(out_dir / "errors" / f"{jname}.log", reason)
                        print(reason, flush=True)
                        raise

    with lock(locks / "state"):
        render_report(out_dir, args.ns)


if __name__ == "__main__":
    main()
