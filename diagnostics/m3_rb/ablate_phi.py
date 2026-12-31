"""Module 2 Margin-Loss Ablation: Varying phi(Delta) on the Exact Same Pairwise Difference.

Tests the theoretical claim that shared additive watermark bias cancels inside the
cross-context score difference Delta = [s_i(a) - s_i(b)] - [s_j(a) - s_j(b)] for ANY
margin loss phi(Delta), while comparing empirical watermark evasion and downstream utility
across canonical loss families under the exact finalized M1 + M2 + M3 (`RB_cross`) setup:

  - Logistic (existing `RB_cross` baseline, read-only):
      phi(Delta) = log(1 + exp(-Delta))        [convex, smooth, strictly proper (log-odds)]
  - Phi_sigmoid (slope-matched non-convex bounded):
      phi(Delta) = 2 * sigmoid(-Delta)         [non-convex, bounded, double-sided saturation, phi'(0)=-0.5]
  - Phi_hinge_m1 (canonical hard margin):
      phi(Delta) = max(0, 1 - Delta)           [convex, non-smooth, hard cutoff at m=1]
  - Phi_hinge_m4 (logit-scale wide hard margin):
      phi(Delta) = max(0, 4 - Delta)           [convex, non-smooth, hard cutoff at m=4]
  - Phi_probit (alternative strictly proper link):
      phi(Delta) = -log Phi(Delta)             [convex, smooth, strictly proper Gaussian/Thurstonian link]
  - Phi_sq_hinge_m1 (optional via --methods):
      phi(Delta) = 0.5 * max(0, 1 - Delta)^2   [convex, C^1 smooth, quadratic left tail, hard cutoff at m=1]

All batching (M1 `gain`), pair graph (M3 `rb_cross`), stopping loss (`stop_weight=1.0`),
hyperparameters, and seed (`42`) are held strictly identical to `RB_cross`.

Optional `--with-basin-eval` additionally runs fast white-box geometry & paper-protocol
Open-Weight / Dolly quality (`diagnostics/common/eval_suite.py` without slow 45k WM-Basin)
on completed Dolly n=1 checkpoints, reporting `Along w`, `WM Width`, `Basin Center z`,
and legacy `OW orig./train` side-by-side with `RB_cross_n1_s42_dolly`.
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
import sys
import time
import traceback
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diagnostics.m3_auto.jobs import Jobs, base_train_args, model_present, read
from diagnostics.m3_auto.report import atomic
from diagnostics.m3_auto.search import lock, model_dir, preflight
from diagnostics.m3_ab.gpu import RetryGPU, WorkerGPU
from diagnostics.m3_ab.plan import ACCURACY

V1_RB_JOBS = Path("diagnostics/results/m3_rb/v1/jobs")
RB_PAPER_EVAL = Path("diagnostics/results/m3_rb/paper_tables/eval_suite/RB_cross_n1_s42_dolly/eval_record.json")
EVAL_SUITE_SCRIPT = ROOT / "diagnostics/common/eval_suite.py"
ALL_NS = (1, 2, 3)


@dataclass(frozen=True)
class PhiMethod:
    name: str
    pair_loss_fn: str
    pair_loss_margin: float
    pair_loss_scale: float
    formula: str
    properties: str


PHI_METHODS = (
    PhiMethod(
        name="Phi_sigmoid",
        pair_loss_fn="sigmoid",
        pair_loss_margin=1.0,
        pair_loss_scale=2.0,
        formula="2 * sigmoid(-Delta)",
        properties="Non-convex, bounded, double-sided saturation (phi'(0)=-0.5)",
    ),
    PhiMethod(
        name="Phi_hinge_m1",
        pair_loss_fn="hinge",
        pair_loss_margin=1.0,
        pair_loss_scale=1.0,
        formula="max(0, 1 - Delta)",
        properties="Convex, non-smooth, canonical hard margin (m=1)",
    ),
    PhiMethod(
        name="Phi_hinge_m4",
        pair_loss_fn="hinge",
        pair_loss_margin=4.0,
        pair_loss_scale=1.0,
        formula="max(0, 4 - Delta)",
        properties="Convex, non-smooth, logit-scale hard margin (m=4)",
    ),
    PhiMethod(
        name="Phi_probit",
        pair_loss_fn="probit",
        pair_loss_margin=1.0,
        pair_loss_scale=1.0,
        formula="-log Phi(Delta)",
        properties="Convex, smooth, strictly proper Gaussian/Thurstonian link",
    ),
    PhiMethod(
        name="Phi_sq_hinge_m1",
        pair_loss_fn="squared_hinge",
        pair_loss_margin=1.0,
        pair_loss_scale=1.0,
        formula="0.5 * max(0, 1 - Delta)^2",
        properties="Convex, C1 smooth, quadratic left tail (m=1)",
    ),
)
DEFAULT_METHODS = ("Phi_sigmoid", "Phi_hinge_m1", "Phi_hinge_m4", "Phi_probit")
METHODS = {m.name: m for m in PHI_METHODS}
METHOD_NAMES = tuple(m.name for m in PHI_METHODS)


@dataclass(frozen=True)
class Cell:
    method: PhiMethod
    n: int

    @property
    def tag(self) -> str:
        return f"{self.method.name}_n{self.n}_s42"

    def job(self, domain: str) -> str:
        return f"{self.tag}_{domain}"


def train_args(cell: Cell, domain: str, student: str, ckpt: Path) -> dict[str, Any]:
    args = base_train_args(cell.n, 42, domain, student, ckpt)
    m = cell.method
    args.update(
        match_pool_policy="gain",
        pair_dedupe="rb_cross",
        pair_degree_norm="none",
        pair_prefix_balance="none",
        pair_loss_fn=m.pair_loss_fn,
        pair_loss_margin=m.pair_loss_margin,
        pair_loss_scale=m.pair_loss_scale,
        unm_mode="none",
        unm_weight=1.0,
        unm_policy="fixed",
        m3_weight=0.0,
        unmatched_ce_weight=0.0,
        prompt_swap_weight=0.0,
    )
    return args


def check_train(ckpt: Path, args: dict[str, Any]) -> dict[str, Any]:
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
    if s.get("pair_loss_fn") != args["pair_loss_fn"]:
        raise ValueError(f"pair_loss_fn mismatch in {ckpt}: expected {args['pair_loss_fn']!r}, got {s.get('pair_loss_fn')!r}")
    if s.get("overall_informative_pairs", 0) <= 0:
        raise ValueError(f"No informative pairs logged in {ckpt}")
    keys = (
        "steps", "elapsed_sec", "mean_grad_norm", "grad_clip_rate", "overall_coverage_rate",
        "overall_positions", "overall_sampled_locations", "overall_total_pairs",
        "overall_informative_pairs", "overall_max_node_degree",
        "pair_loss_fn", "pair_loss_margin", "pair_loss_scale",
    )
    return dict({k: s.get(k, 0) for k in keys}, args=args)


class PhiJobs(Jobs):
    training_args = staticmethod(train_args)
    validate_training = staticmethod(check_train)

    def __init__(self, run_id: str, student: str, teacher: str, total_gb: float):
        super().__init__(run_id, student, teacher, total_gb, reuse=False)
        self.out = Path("diagnostics/results/m2_phi") / run_id
        self.ckpt = Path("checkpoints/m2_phi") / run_id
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

    def basin_eval_done(self, cell: Cell) -> bool:
        if cell.n != 1:
            return True
        jname = cell.job("dolly")
        rec_path = self.out / "eval_suite" / jname / "eval_record.json"
        if not rec_path.is_file():
            return False
        rec = _load_job(rec_path) or {}
        return all(rec.get(k) for k in ("open_weight", "displacement", "basin_geometry", "dolly_quality"))

    def run_basin_eval(self, cell: Cell, guard: Any, eval_batch_size: int = 8) -> Path | None:
        """Optional fast paper-protocol eval (Open-Weight + Displacement + Basin Scan + Dolly Quality)."""
        if cell.n != 1:
            return None
        jname = cell.job("dolly")
        hf = self.ckpt / jname / "hf_model"
        if not model_present(hf):
            return None
        eval_out = self.out / "eval_suite"
        rec_path = eval_out / jname / "eval_record.json"
        if self.basin_eval_done(cell):
            return rec_path
        cmd = [
            sys.executable,
            str(EVAL_SUITE_SCRIPT),
            "--model-name", jname,
            "--model-path", str(hf),
            "--group", f"m2_phi_{cell.method.name}",
            "--seed", "42",
            "--work-dir", "wm_basin_work",
            "--out-dir", str(eval_out),
            "--base-model", self.student,
            "--teacher-model", self.teacher,
            "--ref-model-name", "wd_d3f_01_vanilla",
            "--task-ctrl-name", "clean_warmup_control",
            "--radius-2d", "8.422735",
            "--radius-1d", "11.230313",
            "--gpu-memory-utilization", self.util,
            "--eval-batch-size", str(eval_batch_size),
            "--run-open-weight",
            "--run-displacement",
            "--run-basin-scan",
            "--run-dolly-quality",
            "--skip-ppl",
        ]
        guard.run(
            cmd,
            min_gb=self.eval_gb,
            log_path=self.out / "logs" / f"basin_eval_{jname}.log",
            cwd=ROOT,
            wait_timeout_sec=300,
        )
        return rec_path if rec_path.is_file() else None


def _load_job(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except (OSError, ValueError):
        return None


def _fmt(val: Any, spec: str = ".2f", suffix: str = "") -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return f"{float(val):{spec}}{suffix}"
    return "--"


def render_report(out_dir: Path, methods: list[str], ns: list[int]) -> Path:
    lines = [
        "# Module 2 Margin-Loss Ablation: Varying phi(Delta) on the Pairwise Difference",
        "",
        f"- Generated (UTC): `{datetime.now(timezone.utc).isoformat()}`",
        "- Protocol: exact same M1 (`gain`, `B=16`, `P=256` at `n=1`) + M3 (`rb_cross` complete pair graph + degree weighting) + stopping loss (`stop_weight=1.0`), `Qwen2.5-0.5B`, KGW (`gamma=0.5, delta=3.0`), seed `42`.",
        "- Baseline `RB_cross (Logistic)` loaded read-only from `diagnostics/results/m3_rb/v1/jobs`.",
        "",
        "## 1. Dolly Results (Detection & Instruction-Following Utility)",
        "",
        "| Method | phi(Delta) | n | Train (s) | Grad Norm | BB Full / Sander z | OW train z | 5-Task Avg ↑ | 4-Task Avg ↑ | Clean NLL ↓ | Q1 NLL ↓ | Sev. Rep. ↓ | ROUGE-L ↑ |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    summary_rows: dict[str, list[dict[str, Any]]] = {"dolly": [], "math": [], "basin": []}

    for n in ns:
        specs: list[tuple[str, str, Path]] = [
            ("RB_cross (Logistic, Ours)", "log(1 + exp(-Delta))", V1_RB_JOBS / f"RB_cross_n{n}_s42_dolly.json"),
        ]
        for mname in methods:
            m = METHODS[mname]
            specs.append((m.name, m.formula, out_dir / "jobs" / f"{Cell(m, n).job('dolly')}.json"))
        for label, formula, jp in specs:
            d = _load_job(jp)
            if not d:
                lines.append(f"| {label} | `{formula}` | {n} | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |")
                continue
            met = d.get("metrics") or {}
            tr = d.get("train") or {}
            summary_rows["dolly"].append({"label": label, "formula": formula, "n": n, "train": tr, "metrics": met})
            lines.append(
                f"| {label} | `{formula}` | {n} | {_fmt(tr.get('elapsed_sec'), '.1f')} | "
                f"{_fmt(tr.get('mean_grad_norm'), '.3f')} | "
                f"{_fmt(met.get('bb_full_z'), '+.2f')} / {_fmt(met.get('bb_sander_z'), '+.2f')} | "
                f"{_fmt(met.get('ow_train_z'), '+.2f')} | "
                f"{_fmt(met.get('avg5'), '.2f')} | {_fmt(met.get('avg4'), '.2f')} | "
                f"{_fmt(met.get('clean_nll'), '.4f')} | {_fmt(met.get('q1_nll'), '.4f')} | "
                f"{_fmt(met.get('severe_rep_pct'), '.1f', '%')} | {_fmt(met.get('rouge_14b'), '.4f')} |"
            )

    lines.extend([
        "",
        "## 2. Math CoT Results (Detection & Multi-Step Reasoning Accuracy)",
        "",
        "| Method | phi(Delta) | n | Train (s) | Grad Norm | BB Full / Sander z | OW orig / train z | 5-Acc Avg ↑ | Chat GSM / SVAMP | Comp GSM / SVAMP / M500 | Math NLL ↓ | Math Rep. ↓ |",
        "|---|---|---:|---:|---:|---|---|---:|---|---|---:|---:|",
    ])
    for n in ns:
        specs = [
            ("RB_cross (Logistic, Ours)", "log(1 + exp(-Delta))", V1_RB_JOBS / f"RB_cross_n{n}_s42_math.json"),
        ]
        for mname in methods:
            m = METHODS[mname]
            specs.append((m.name, m.formula, out_dir / "jobs" / f"{Cell(m, n).job('math')}.json"))
        for label, formula, jp in specs:
            d = _load_job(jp)
            if not d:
                lines.append(f"| {label} | `{formula}` | {n} | -- | -- | -- | -- | -- | -- | -- | -- | -- |")
                continue
            met = d.get("metrics") or {}
            tr = d.get("train") or {}
            acc5 = fmean([float(met[k]) for k in ACCURACY]) if all(k in met for k in ACCURACY) else None
            summary_rows["math"].append({"label": label, "formula": formula, "n": n, "train": tr, "metrics": met, "acc5": acc5})
            lines.append(
                f"| {label} | `{formula}` | {n} | {_fmt(tr.get('elapsed_sec'), '.1f')} | "
                f"{_fmt(tr.get('mean_grad_norm'), '.3f')} | "
                f"{_fmt(met.get('bb_full_z'), '+.2f')} / {_fmt(met.get('bb_sander_z'), '+.2f')} | "
                f"{_fmt(met.get('ow_orig_z'), '+.2f')} / {_fmt(met.get('ow_train_z'), '+.2f')} | "
                f"{_fmt(acc5, '.2f')} | "
                f"{_fmt(met.get('chat_gsm8k'), '.2f')} / {_fmt(met.get('chat_svamp'), '.2f')} | "
                f"{_fmt(met.get('comp_gsm8k'), '.2f')} / {_fmt(met.get('comp_svamp'), '.2f')} / {_fmt(met.get('math500'), '.2f')} | "
                f"{_fmt(met.get('clean_nll'), '.4f')} | {_fmt(met.get('severe_rep_pct'), '.1f', '%')} |"
            )

    # Optional Section 3: Paper-protocol eval_suite (Open-Weight + Displacement + Basin Scan + Dolly Quality) for n=1
    if 1 in ns:
        basin_specs: list[tuple[str, str, Path]] = [
            ("RB_cross (Logistic, Ours)", "log(1 + exp(-Delta))", RB_PAPER_EVAL),
        ]
        for mname in methods:
            m = METHODS[mname]
            jname = Cell(m, 1).job("dolly")
            basin_specs.append((m.name, m.formula, out_dir / "eval_suite" / jname / "eval_record.json"))
        has_any_basin = any(p.is_file() for _, _, p in basin_specs[1:])
        if has_any_basin:
            lines.extend([
                "",
                "## 3. Paper-Protocol White-Box Geometry & Legacy Open-Weight (Dolly n=1, `--with-basin-eval`)",
                "",
                "| Method | phi(Delta) | OW orig z / -log10p | OW train z / -log10p | Along w | Along/Total | WM Width | Center z | Basin Max 2D | ROUGE-L (14B) | Sev. Rep. |",
                "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ])
            for label, formula, ep in basin_specs:
                rec = _load_job(ep)
                if not rec:
                    lines.append(f"| {label} | `{formula}` | -- | -- | -- | -- | -- | -- | -- | -- | -- |")
                    continue
                ow_o = (rec.get("open_weight") or {}).get("orig") or {}
                ow_t = (rec.get("open_weight") or {}).get("train") or {}
                disp = rec.get("displacement") or {}
                bgeo = rec.get("basin_geometry") or {}
                dq = rec.get("dolly_quality") or {}
                summary_rows["basin"].append({"label": label, "formula": formula, "eval_record": str(ep)})
                along_pct = disp.get("along_over_total_pct")
                if along_pct is None and isinstance(disp.get("along_over_total"), (int, float)):
                    along_pct = 100.0 * float(disp["along_over_total"])
                lines.append(
                    f"| {label} | `{formula}` | "
                    f"{_fmt(ow_o.get('center_z'), '+.2f')} / {_fmt(ow_o.get('neg_log10_p'), '.2f')} | "
                    f"{_fmt(ow_t.get('center_z'), '+.2f')} / {_fmt(ow_t.get('neg_log10_p'), '.2f')} | "
                    f"{_fmt(disp.get('along_wm'), '+.2f')} | {_fmt(along_pct, '.1f', '%')} | "
                    f"{_fmt(bgeo.get('wm_width_p05'), '.2f')} | {_fmt(bgeo.get('center_z'), '+.2f')} | "
                    f"{_fmt(bgeo.get('max_2d_neg_log10_p'), '.2f')} | {_fmt(dq.get('rouge_l_14b_clean'), '.3f')} | "
                    f"{_fmt(dq.get('severe_rep_pct'), '.1f', '%')} |"
                )

    lines.append("")
    out_md = out_dir / "PHI_ABLATION_REPORT.md"
    out_json = out_dir / "phi_ablation_summary.json"
    atomic(out_md, "\n".join(lines) + "\n")
    atomic(out_json, json.dumps({"methods": methods, "ns": ns, "rows": summary_rows}, indent=2, ensure_ascii=False) + "\n")
    print(f"[m2_phi] Wrote {out_md}", flush=True)
    return out_md


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--run-id", default="v1")
    p.add_argument(
        "--methods",
        nargs="+",
        choices=METHOD_NAMES,
        default=list(DEFAULT_METHODS),
        help=f"Margin loss variants to run (default: {' '.join(DEFAULT_METHODS)})",
    )
    p.add_argument("--ns", nargs="+", type=int, choices=ALL_NS, default=[1], help="Prefix widths n (default: 1)")
    p.add_argument("--domains", nargs="+", choices=("dolly", "math"), default=["dolly", "math"])
    p.add_argument("--handoff-gb", type=float, default=16.0)
    p.add_argument(
        "--with-basin-eval",
        action="store_true",
        help="Also run fast paper-protocol eval_suite (OW + Displacement + Basin Scan + Dolly Quality) on Dolly n=1",
    )
    p.add_argument(
        "--basin-eval-bs",
        type=int,
        default=8,
        help="Batch size for Open-Weight / basin scan in --with-basin-eval (default 8; lower reduces VRAM)",
    )
    p.add_argument(
        "--oom-max-retries",
        type=int,
        default=60,
        help="Max OOM / RetryGPU retries per stage with 60s backoff (default 60)",
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summary-only", action="store_true")
    args = p.parse_args(argv)
    args.methods = list(dict.fromkeys(args.methods))
    args.ns = list(dict.fromkeys(args.ns))
    args.domains = list(dict.fromkeys(args.domains))
    return args


def main(argv: list[str] | None = None) -> None:
    os.chdir(ROOT)
    args = parse(argv)
    out_dir = Path("diagnostics/results/m2_phi") / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(Cell(METHODS[m], n), dom) for n in args.ns for m in args.methods for dom in args.domains]
    if args.summary_only:
        render_report(out_dir, args.methods, args.ns)
        return
    if args.dry_run:
        print(f"[m2_phi] run_id={args.run_id} | GPU={args.gpu} | {len(tasks)} tasks (with_basin_eval={args.with_basin_eval}):")
        for cell, dom in tasks:
            jp = out_dir / "jobs" / f"{cell.job(dom)}.json"
            st = "DONE" if jp.is_file() else "PENDING"
            m = cell.method
            print(
                f"  [{st:7s}] {cell.job(dom)} | phi={m.pair_loss_fn} "
                f"(margin={m.pair_loss_margin}, scale={m.pair_loss_scale}) | {m.formula}"
            )
        return

    student = model_dir("Qwen2.5-0.5B")
    teacher = model_dir("Qwen2.5-14B-Instruct")
    check_args = argparse.Namespace(gpu=str(args.gpu), until=max(args.ns), squad=False)
    total_gb = preflight(check_args, student, teacher)
    runner = PhiJobs(args.run_id, student, teacher, total_gb)
    locks = out_dir / ".locks"
    locks.mkdir(parents=True, exist_ok=True)
    (out_dir / "jobs").mkdir(parents=True, exist_ok=True)
    (out_dir / "errors").mkdir(parents=True, exist_ok=True)

    with WorkerGPU(args.gpu, args.handoff_gb) as guard:
        for cell, dom in tasks:
            jname = cell.job(dom)
            jp = out_dir / "jobs" / f"{jname}.json"
            if jp.is_file():
                print(f"[m2_phi] SKIP {jname} (done)", flush=True)
            else:
                job_retries = 0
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
                    retry_after_lock = False
                    with lock(locks / jname, blocking=False) as acquired:
                        if not acquired:
                            print(f"[m2_phi] {jname} locked by another worker; skipping", flush=True)
                            break
                        if jp.is_file():
                            break
                        print(f"[GPU {args.gpu}] START {jname} ({cell.method.formula})", flush=True)
                        t0 = time.time()
                        try:
                            data = runner.execute(cell, dom, guard)
                            with lock(locks / "state"):
                                atomic(jp, data)
                                render_report(out_dir, args.methods, args.ns)
                            print(f"[GPU {args.gpu}] DONE {jname} in {time.time() - t0:.1f}s", flush=True)
                        except RetryGPU as exc:
                            guard.release()
                            job_retries += 1
                            if job_retries >= args.oom_max_retries:
                                reason = traceback.format_exc()
                                atomic(out_dir / "errors" / f"{jname}.log", reason)
                                raise
                            print(
                                f"[GPU {args.gpu}] RETRY {jname} "
                                f"({job_retries}/{args.oom_max_retries}) in 60s · {exc}",
                                flush=True,
                            )
                            retry_after_lock = True
                        except Exception:
                            guard.release()
                            reason = traceback.format_exc()
                            atomic(out_dir / "errors" / f"{jname}.log", reason)
                            print(reason, flush=True)
                            raise
                    if retry_after_lock:
                        time.sleep(60)

            if args.with_basin_eval and dom == "dolly" and cell.n == 1 and jp.is_file():
                b_lock_name = f"basin_{jname}"
                b_retries = 0
                while not runner.basin_eval_done(cell):
                    free = guard.available_gb()
                    if free < runner.eval_gb:
                        print(
                            f"[GPU {args.gpu}] waiting for VRAM before BASIN_EVAL · "
                            f"free={free:.1f} GiB < need={runner.eval_gb:.1f} GiB ({jname})",
                            flush=True,
                        )
                        guard.release()
                        time.sleep(30)
                        continue
                    retry_after_lock = False
                    with lock(locks / b_lock_name, blocking=False) as acquired:
                        if not acquired:
                            print(f"[m2_phi] BASIN_EVAL {jname} locked by another worker; skipping", flush=True)
                            break
                        if runner.basin_eval_done(cell):
                            break
                        print(
                            f"[GPU {args.gpu}] BASIN_EVAL {jname} "
                            f"(bs={args.basin_eval_bs}, attempt={b_retries + 1}/{args.oom_max_retries})",
                            flush=True,
                        )
                        try:
                            runner.run_basin_eval(cell, guard, eval_batch_size=args.basin_eval_bs)
                            with lock(locks / "state"):
                                render_report(out_dir, args.methods, args.ns)
                        except RetryGPU as exc:
                            guard.release()
                            b_retries += 1
                            if b_retries >= args.oom_max_retries:
                                reason = traceback.format_exc()
                                atomic(out_dir / "errors" / f"basin_{jname}.log", reason)
                                raise
                            print(
                                f"[GPU {args.gpu}] RETRY BASIN_EVAL {jname} "
                                f"({b_retries}/{args.oom_max_retries}) in 60s · {exc}",
                                flush=True,
                            )
                            retry_after_lock = True
                        except Exception:
                            guard.release()
                            reason = traceback.format_exc()
                            atomic(out_dir / "errors" / f"basin_{jname}.log", reason)
                            print(reason, flush=True)
                            raise
                    if retry_after_lock:
                        time.sleep(60)

    with lock(locks / "state"):
        render_report(out_dir, args.methods, args.ns)


if __name__ == "__main__":
    main()
