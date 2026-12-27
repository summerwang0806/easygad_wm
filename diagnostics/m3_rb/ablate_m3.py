"""2x2 component ablation runner for Module 3 (Complete Pair-Graph x Node-Degree Weighting).

Isolates the two sub-components of Module 3 (`RB_cross`) on top of fixed M1 + M2 (`A_gain`):
  - Part 1 (Complete Pair Graph): all cross-response same-prefix undirected edges vs random K-sampling.
  - Part 2 (Node-Degree Weighting): w({p,q}) = 0.5 * (1/deg_p + 1/deg_q) vs uniform edge average (w=1).

New ablation methods executed by this script (seed 42, n=1,2,3, Dolly + Math):
  - Full_uniform: pair_dedupe="rb_cross_uniform", pair_degree_norm="none"
      Complete cross-response pair graph WITHOUT degree weighting (all edges averaged uniformly).
  - Sampled_deg:  pair_dedupe="collapse", pair_degree_norm="inv_deg_avg"
      Random sampled deduplicated pair graph WITH exact node-degree balancing weight.

Existing completed controls loaded read-only (never modified or overwritten):
  - A_gain      (M1+M2 baseline, random K-sampling with replacement): diagnostics/results/m3_ab/v1/jobs
  - A_gain_edge (Sampled deduped + uniform edge average):             diagnostics/results/m3_ab/v1/jobs
  - RB_cross    (Full M3: Complete graph + node-degree weighting):    diagnostics/results/m3_rb/v1/jobs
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

V1_AB_JOBS = Path("diagnostics/results/m3_ab/v1/jobs")
V1_RB_JOBS = Path("diagnostics/results/m3_rb/v1/jobs")
CORE_MATH = ("chat_gsm8k", "comp_gsm8k", "math500")
SVAMP_MATH = ("chat_svamp", "comp_svamp")
ALL_NS = (1, 2, 3)


@dataclass(frozen=True)
class AblationMethod:
    name: str
    pool_policy: str
    pair_dedupe: str
    pair_degree_norm: str
    description: str


FULL_UNIFORM = AblationMethod(
    name="Full_uniform",
    pool_policy="gain",
    pair_dedupe="rb_cross_uniform",
    pair_degree_norm="none",
    description="Complete cross-response pair graph + uniform edge average (w=1, w/o Part 2)",
)
SAMPLED_DEG = AblationMethod(
    name="Sampled_deg",
    pool_policy="gain",
    pair_dedupe="collapse",
    pair_degree_norm="inv_deg_avg",
    description="Sampled deduplicated pair graph + node-degree weighting (w/o Part 1, w/ Part 2)",
)

ABLATION_METHODS = (FULL_UNIFORM, SAMPLED_DEG)
METHODS = {m.name: m for m in ABLATION_METHODS}
METHOD_NAMES = tuple(m.name for m in ABLATION_METHODS)


@dataclass(frozen=True)
class Cell:
    method: AblationMethod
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
        match_pool_policy=m.pool_policy,
        pair_dedupe=m.pair_dedupe,
        pair_degree_norm=m.pair_degree_norm,
        pair_prefix_balance="none",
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
        if s["args"][k] != v:
            raise ValueError(f"Training argument {k} differs for {ckpt}: expected {v!r}, got {s['args'][k]!r}")
    if s.get("pair_dedupe") != args["pair_dedupe"]:
        raise ValueError(f"pair_dedupe mismatch in {ckpt}")
    if s.get("pair_degree_norm") != args["pair_degree_norm"]:
        raise ValueError(f"pair_degree_norm mismatch in {ckpt}")
    if s.get("overall_informative_pairs", 0) <= 0:
        raise ValueError(f"No informative pairs logged in {ckpt}")
    keys = (
        "steps", "elapsed_sec", "mean_grad_norm", "grad_clip_rate", "overall_coverage_rate",
        "overall_positions", "overall_sampled_locations", "overall_total_pairs",
        "overall_informative_pairs", "overall_duplicate_pairs_removed",
        "overall_max_node_degree", "overall_intra_fallback_pairs", "overall_intra_fallback_positions",
    )
    return dict({k: s.get(k, 0) for k in keys}, args=args)


class AblationJobs(Jobs):
    training_args = staticmethod(train_args)
    validate_training = staticmethod(check_train)

    def __init__(self, run_id: str, student: str, teacher: str, total_gb: float):
        super().__init__(run_id, student, teacher, total_gb, reuse=False)
        self.out = Path("diagnostics/results/m3_rb/ablation") / run_id
        self.ckpt = Path("checkpoints/m3_rb/ablation") / run_id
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
    p.add_argument(
        "--methods",
        nargs="+",
        choices=METHOD_NAMES,
        default=list(METHOD_NAMES),
        help="Ablation methods to run (default: Full_uniform Sampled_deg)",
    )
    p.add_argument(
        "--ns",
        nargs="+",
        type=int,
        choices=ALL_NS,
        default=list(ALL_NS),
        help="Prefix widths n to run (default: 1 2 3)",
    )
    p.add_argument(
        "--domains",
        nargs="+",
        choices=("math", "dolly"),
        default=["math", "dolly"],
        help="Domains to run (default: math dolly; math queued first for multi-GPU pipelining)",
    )
    p.add_argument("--handoff-gb", type=float, default=20.0)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = p.parse_args(argv)
    if args.gpu < 0 or not 0 <= args.handoff_gb <= 24 or not re.fullmatch(r"[\w-]{1,48}", args.run_id):
        p.error("Invalid gpu, handoff-gb or run-id")
    # Preserve order while deduplicating user-provided lists.
    args.methods = list(dict.fromkeys(args.methods))
    args.ns = list(dict.fromkeys(args.ns))
    args.domains = list(dict.fromkeys(args.domains))
    return args


def target_jobs(
    methods: list[str] | tuple[str, ...] = METHOD_NAMES,
    ns: list[int] | tuple[int, ...] = ALL_NS,
    domains: list[str] | tuple[str, ...] = ("math", "dolly"),
) -> list[tuple[Cell, str]]:
    """Build ordered job list: method-major so Full_uniform completes first on 6 GPUs."""
    jobs: list[tuple[Cell, str]] = []
    for name in methods:
        m = METHODS[name]
        for d in domains:
            for n in ns:
                jobs.append((Cell(m, n), d))
    return jobs


def _load_existing_baselines() -> tuple[dict[tuple[str, int], dict], dict[str, dict]]:
    """Load read-only completed controls: A_gain, A_gain_edge (m3_ab/v1) and RB_cross (m3_rb/v1)."""
    pairs: dict[tuple[str, int], dict] = {}
    raw_jobs: dict[str, dict] = {}
    sources = (
        (V1_AB_JOBS, ("A_gain", "A_gain_edge")),
        (V1_RB_JOBS, ("RB_cross",)),
    )
    for root, names in sources:
        if not root.is_dir():
            continue
        for name in names:
            for n in ALL_NS:
                dp = root / f"{name}_n{n}_s42_dolly.json"
                mp = root / f"{name}_n{n}_s42_math.json"
                if dp.is_file():
                    raw_jobs[f"{name}_n{n}_s42_dolly"] = read(dp)
                if mp.is_file():
                    raw_jobs[f"{name}_n{n}_s42_math"] = read(mp)
                if dp.is_file() and mp.is_file():
                    pairs[(name, n)] = scoring.score(
                        n,
                        raw_jobs[f"{name}_n{n}_s42_dolly"]["metrics"],
                        raw_jobs[f"{name}_n{n}_s42_math"]["metrics"],
                    )
    return pairs, raw_jobs


def _load_ablation_jobs(out: Path) -> dict[str, dict]:
    data: dict[str, dict] = {}
    for m in ABLATION_METHODS:
        for n in ALL_NS:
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


def _agg3(parts: list[dict]) -> dict:
    agg = scoring.aggregate(parts)
    agg["avg5_delta"] = fmean(p["breakdown"]["dolly"]["avg5"]["delta"] for p in parts)
    agg["math_acc_delta"] = fmean(p["breakdown"]["math"][k]["delta"] for p in parts for k in ACCURACY)
    agg["core3_delta"] = fmean(p["breakdown"]["math"][k]["delta"] for p in parts for k in CORE_MATH)
    agg["svamp_delta"] = fmean(p["breakdown"]["math"][k]["delta"] for p in parts for k in SVAMP_MATH)
    agg["dolly_avg5"] = fmean(p["dolly"]["avg5"] for p in parts)
    agg["math_avg5"] = fmean(p["math"][k] for p in parts for k in ACCURACY)
    agg["dolly_nll"] = fmean(p["dolly"]["clean_nll"] for p in parts)
    agg["math_nll"] = fmean(p["math"]["clean_nll"] for p in parts)
    agg["dolly_rep"] = fmean(p["dolly"]["severe_rep_pct"] for p in parts)
    agg["math_rep"] = fmean(p["math"]["severe_rep_pct"] for p in parts)
    return agg


def _contrast_row(label: str, lhs_name: str, rhs_name: str, cross_n: dict[str, dict]) -> str | None:
    if lhs_name not in cross_n or rhs_name not in cross_n:
        return None
    a, b = cross_n[lhs_name], cross_n[rhs_name]
    return (
        f"| {label} | `{lhs_name} - {rhs_name}` "
        f"| {a['dolly_score'] - b['dolly_score']:+.4f} "
        f"| {a['math_score'] - b['math_score']:+.4f} "
        f"| {a['mean_score'] - b['mean_score']:+.4f} "
        f"| {a['dolly_avg5'] - b['dolly_avg5']:+.2f} "
        f"| {a['math_avg5'] - b['math_avg5']:+.2f} "
        f"| {a['dolly_nll'] - b['dolly_nll']:+.4f} "
        f"| {a['math_nll'] - b['math_nll']:+.4f} "
        f"| {a['math_rep'] - b['math_rep']:+.2f} |"
    )


def render_report(snapshot: dict) -> str:
    req = snapshot["required"]
    pend = snapshot["pending"]
    lines = [
        "# Module 3 Component Ablation · Complete Pair-Graph x Node-Degree Weighting (seed 42)",
        "",
        f"UTC {snapshot['updated']} · {len(req) - len(pend)}/{len(req)} target jobs complete",
        "Pending · " + (", ".join(pend) or "none"),
        "",
        "## 1. 2x2 Factorial Design (all rows enable Module 1 + Module 2; ablates inside Module 3)",
        "",
        "| Method | Modules Enabled (Paper Notation) | M3a: Complete Graph | M3b: Degree Weighting | `pair_dedupe` | `pair_degree_norm` | Status |",
        "|---|---|---|---|---|---|---|",
        "| `A_gain` | M1 + M2 (no M3) | No (random K w/ repl.) | Expected anchor-equal | `none` | `none` | Existing baseline |",
        "| `A_gain_edge` | M1 + M2 + dedupe (w/o M3a, w/o M3b) | No (sampled deduped) | No (uniform edge avg) | `collapse` | `none` | Existing 2x2 (0, 0) |",
        "| `Sampled_deg` | **M1 + M2 + M3b** (w/o M3a, w/ M3b) | No (sampled deduped) | Yes (`0.5*(1/d_p+1/d_q)`) | `collapse` | `inv_deg_avg` | **NEW 2x2 (0, 1)** |",
        "| `Full_uniform` | **M1 + M2 + M3a** (w/ M3a, w/o M3b) | Yes (all cross edges) | No (uniform edge avg) | `rb_cross_uniform` | `none` | **NEW 2x2 (1, 0)** |",
        "| `RB_cross` | **M1 + M2 + M3 (M3a + M3b)** | Yes (all cross edges) | Yes (`0.5*(1/d_p+1/d_q)`) | `rb_cross` | `none` | Existing 2x2 (1, 1) |",
    ]

    cross_n = snapshot["cross_n"]
    if cross_n:
        lines += [
            "",
            "## 2. Cross-n Summary (n=1,2,3 complete)",
            "",
            "| Method | Gate | Dolly | Math | Lower | Mean | D 5T ↑ | M 5-Acc ↑ | D NLL ↓ | M NLL ↓ | D Rep ↓ | M Rep ↓ |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        order = ("m1", "m12 (old)", "A_gain", "A_gain_edge", "Sampled_deg", "Full_uniform", "RB_cross")
        for label in order:
            if label not in cross_n:
                continue
            agg = cross_n[label]
            lines.append(
                f"| {label} | {'PASS' if agg['gate'] else 'FAIL'} | {agg['dolly_score']:+.4f} "
                f"| {agg['math_score']:+.4f} | {agg['score']:+.4f} | {agg['mean_score']:+.4f} "
                f"| {agg['dolly_avg5']:.2f} | {agg['math_avg5']:.2f} "
                f"| {agg['dolly_nll']:.4f} | {agg['math_nll']:.4f} "
                f"| {agg['dolly_rep']:.2f}% | {agg['math_rep']:.2f}% |"
            )

        contrasts = [
            _contrast_row("Part 2 (Degree Weighting) on Complete Graph", "RB_cross", "Full_uniform", cross_n),
            _contrast_row("Part 2 (Degree Weighting) on Sampled Graph", "Sampled_deg", "A_gain_edge", cross_n),
            _contrast_row("Part 1 (Complete Graph) w/ Degree Weighting", "RB_cross", "Sampled_deg", cross_n),
            _contrast_row("Part 1 (Complete Graph) vs M1+M2 Baseline", "RB_cross", "A_gain", cross_n),
            _contrast_row("Part 1 (Complete Graph) w/o Degree Weighting", "Full_uniform", "A_gain_edge", cross_n),
        ]
        contrasts = [row for row in contrasts if row is not None]
        if contrasts:
            lines += [
                "",
                "## 3. Isolated Component Contrasts (Cross-n Mean Deltas)",
                "",
                "| Effect Tested | Contrast | ΔDolly ↑ | ΔMath ↑ | ΔMean ↑ | ΔD 5T ↑ | ΔM 5-Acc ↑ | ΔD NLL ↓ | ΔM NLL ↓ | ΔM Rep (pp) ↓ |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                *contrasts,
            ]

    lines += [
        "",
        "## 4. Per-n Paired Results",
        "",
        "| Method | Gate | Dolly | Math | Lower | Mean | vs RB_cross (D / M) | D 5T | NLL / Q1 | Rep | ROUGE | Chat GS / SV | Comp GS / SV / M500 | M NLL | Rep | ΔCore3 / ΔSVAMP |",
        "|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|---|---|---:|---:|---|",
    ]
    base_pairs = snapshot["baseline_pairs"]
    ab_pairs = snapshot["pairs"]
    all_pairs = {**base_pairs, **ab_pairs}
    widths = sorted({n for _, n in all_pairs} | set(snapshot["ns"]))
    method_order = ("A_gain", "A_gain_edge", "Sampled_deg", "Full_uniform", "RB_cross")
    for n in widths:
        rb_ref = all_pairs.get(("RB_cross", n))
        for mname in method_order:
            if (mname, n) not in all_pairs:
                continue
            s = all_pairs[(mname, n)]
            d, m_rec = s["dolly"], s["math"]
            _, core3, svamp = _acc_deltas(s)
            if rb_ref is not None:
                vs = f"{s['dolly_score'] - rb_ref['dolly_score']:+.3f} / {s['math_score'] - rb_ref['math_score']:+.3f}"
            else:
                vs = "—"
            lines.append(
                f"| {mname} n{n} | {'PASS' if s['gate'] else 'FAIL'} | {s['dolly_score']:+.4f} | {s['math_score']:+.4f} "
                f"| {s['score']:+.4f} | {s['mean_score']:+.4f} | {vs} | {d['avg5']:.2f} "
                f"| {d['clean_nll']:.4f} / {d['q1_nll']:.4f} | {d['severe_rep_pct']:.1f} | {d['rouge_14b']:.4f} "
                f"| {m_rec['chat_gsm8k']:.2f} / {m_rec['chat_svamp']:.2f} "
                f"| {m_rec['comp_gsm8k']:.2f} / {m_rec['comp_svamp']:.2f} / {m_rec['math500']:.2f} "
                f"| {m_rec['clean_nll']:.4f} | {m_rec['severe_rep_pct']:.1f} | {core3:+.2f} / {svamp:+.2f} |"
            )

    lines += [
        "",
        "## 5. Domain Evaluations & Pair-Graph Diagnostics",
        "",
        "| Job | Gate | BB / filtered | OW train / orig | orig TPR % | Cov % | Total pairs | Inf pairs | Dups rem | Max deg | Grad norm |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    all_jobs = {**snapshot["baseline_jobs"], **snapshot["jobs"]}
    for name, entry in sorted(all_jobs.items()):
        d, tr = entry["metrics"], entry["train"]
        reason = ", ".join(scoring._gate(name.rsplit("_", 1)[1], d)) or "PASS"
        inf_str = str(tr["overall_informative_pairs"]) if "overall_informative_pairs" in tr else "—"
        lines.append(
            f"| {name} | {reason.replace('|', '')} | {d['bb_full_z']:+.2f} / {d['bb_sander_z']:+.2f} "
            f"| {d['ow_train_z']:+.2f} / {d['ow_orig_z']:+.2f} | {d['ow_orig_tpr5']:.2f} "
            f"| {100.0 * tr.get('overall_coverage_rate', 0.0):.2f} "
            f"| {tr.get('overall_total_pairs', 0)} | {inf_str} "
            f"| {tr.get('overall_duplicate_pairs_removed', 0)} "
            f"| {tr.get('overall_max_node_degree', 0)} | {tr.get('mean_grad_norm', 0.0):.3f} |"
        )
    return "\n".join(lines)


def refresh(
    out: Path,
    refs: dict,
    methods: list[str] | tuple[str, ...] = METHOD_NAMES,
    ns: list[int] | tuple[int, ...] = ALL_NS,
    domains: list[str] | tuple[str, ...] = ("math", "dolly"),
    write: bool = True,
):
    entries = _load_ablation_jobs(out)
    required = target_jobs(methods, ns, domains)
    pending = [(c, d) for c, d in required if c.job(d) not in entries]
    base_pairs, base_jobs = _load_existing_baselines()

    ab_pairs: dict[tuple[str, int], dict] = {}
    for m in ABLATION_METHODS:
        for n in ALL_NS:
            c = Cell(m, n)
            if c.job("dolly") in entries and c.job("math") in entries:
                ab_pairs[(m.name, n)] = scoring.score(
                    n, entries[c.job("dolly")]["metrics"], entries[c.job("math")]["metrics"]
                )

    all_pairs = {**base_pairs, **ab_pairs}
    cross_n: dict[str, dict] = {
        "m1": _agg3([refs["m1"][n] for n in ALL_NS]),
        "m12 (old)": _agg3([refs["m12"][n] for n in ALL_NS]),
    }
    for name in ("A_gain", "A_gain_edge", "Sampled_deg", "Full_uniform", "RB_cross"):
        if all((name, n) in all_pairs for n in ALL_NS):
            cross_n[name] = _agg3([all_pairs[(name, n)] for n in ALL_NS])

    snapshot = dict(
        updated=datetime.now(timezone.utc).isoformat(),
        methods=list(methods),
        ns=list(ns),
        domains=list(domains),
        required=[c.job(d) for c, d in required],
        pending=[c.job(d) for c, d in pending],
        references=refs,
        baseline_pairs=base_pairs,
        baseline_jobs=base_jobs,
        pairs=ab_pairs,
        cross_n=cross_n,
        jobs=entries,
    )
    if write:
        atomic(out / "M3_ABLATION_REPORT.md", render_report(snapshot))
        serializable = dict(
            snapshot,
            baseline_pairs={f"{k[0]}_n{k[1]}": v for k, v in base_pairs.items()},
            pairs={f"{k[0]}_n{k[1]}": v for k, v in ab_pairs.items()},
        )
        atomic(out / "ablation_summary.json", serializable)
    return pending, snapshot


def build_manifest(runner: AblationJobs, refs: dict, check_args) -> dict:
    sources = [Path(MATCHED) / (name + ".py") for name in ("train", "loss", "eval_ngram_radioactivity")]
    sources += [Path(MATH_EVAL), Path("warmup_debias/common/data.py"), Path("warmup_debias/common/train_utils.py")]
    sources += [
        Path("diagnostics/m3_auto/scoring.py"),
        Path("diagnostics/m3_auto/jobs.py"),
        Path("diagnostics/m3_rb/ablate_m3.py"),
    ]
    files = input_files(check_args, runner.student, runner.teacher)
    for root in (Path(runner.student), Path(runner.teacher)):
        files.update(
            p for name in ("tokenizer.json", "merges.txt", "vocab.json", "generation_config.json")
            if (p := root / name).is_file()
        )
    files.update(p for p in Path(runner.student).iterdir() if p.suffix in (".bin", ".safetensors"))
    return dict(
        version=1,
        code=input_hashes(sources),
        inputs=input_hashes(files),
        seed=42,
        references=hashlib.sha256(json.dumps(refs, sort_keys=True).encode()).hexdigest(),
    )


def init_run(runner: AblationJobs, config: dict) -> None:
    out = runner.out
    with lock(out / ".locks" / "state"):
        path = out / "manifest.json"
        if path.is_file():
            if read(path) != config:
                raise ValueError("Different M3-Ablation code, protocol or inputs. Refusing to mix results.")
        elif any((out / "jobs").glob("*.json")) or any(runner.ckpt.glob("*/train_summary.json")):
            raise ValueError("Missing manifest for existing M3-Ablation artifacts.")
        else:
            atomic(path, config)


def work(args, runner: AblationJobs, refs: dict, guard: WorkerGPU) -> None:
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
                todo, snap = refresh(out, refs, args.methods, args.ns, args.domains, write=True)
                previous = marker
                print(
                    f"[M3-Ablation] {len(snap['required']) - len(todo)}/{len(snap['required'])} "
                    f"complete · {len(todo)} pending",
                    flush=True,
                )
        if not todo:
            guard.release()
            print(f"[complete] {out / 'M3_ABLATION_REPORT.md'}", flush=True)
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
    out = Path("diagnostics/results/m3_rb/ablation") / args.run_id
    if args.status:
        _, snap = refresh(out, refs, args.methods, args.ns, args.domains, write=False)
        print(render_report(snap))
        return
    if args.dry_run:
        todo, snap = refresh(out, refs, args.methods, args.ns, args.domains, write=False)
        print(f"M3-Ablation ({args.run_id}): {len(snap['required'])} target jobs, {len(todo)} pending:")
        for c, d in todo:
            print(" ", c.job(d))
        return

    student, teacher = model_dir("Qwen2.5-0.5B"), model_dir("Qwen2.5-14B-Instruct")
    check_args = argparse.Namespace(gpu=str(args.gpu), until=3, squad=False)
    total = preflight(check_args, student, teacher)
    runner = AblationJobs(args.run_id, student, teacher, total)
    config = build_manifest(runner, refs, check_args)
    if args.check:
        if (out / "manifest.json").exists() and read(out / "manifest.json") != config:
            raise SystemExit("Existing M3-Ablation run has a different manifest")
        print("Preflight passed. No GPU training started.")
        return
    init_run(runner, config)
    with WorkerGPU(args.gpu, args.handoff_gb) as guard:
        work(args, runner, refs, guard)


if __name__ == "__main__":
    main()
