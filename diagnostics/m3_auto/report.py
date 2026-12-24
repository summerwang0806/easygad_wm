"""Rebuild reports from complete immutable per-domain results under the queue lock."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from statistics import fmean, pstdev
from tempfile import NamedTemporaryFile

from . import scoring
from .jobs import read
from .plan import Cell, DOMAINS, HISTORY, Method, rank, stages


def atomic(path: Path, value):
    text = value if isinstance(value, str) else json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        f.write(text + "\n")
    os.replace(f.name, path)


def controls(reuse: bool):
    return {Cell(m, 1, 42).tag: scoring.manual(name) for m, name in HISTORY.items()} if reuse else {}


def squad_record(out: Path, cell: Cell) -> Path:
    """A seed-42 leader can differ from an earlier multi-seed winner."""
    job = cell.job("dolly")
    old = out / "squad" / f"n{cell.n}.json"
    if old.is_file() and f"_{job}." in read(old).get("file", ""):
        return old
    return out / "squad" / f"{job}.json"


def load_cells(out, options, prior):
    rows = dict(prior)
    jobs = {}
    for rd, cells, parents in stages(rows, options.finalists, options.seeds, options.replicate_all):
        if rd > options.until:
            break
        for c in cells:
            if c.tag in rows:
                continue
            for d in DOMAINS:
                key = c.job(d)
                path = out / "jobs" / f"{key}.json"
                if path.is_file():
                    rec = read(path)
                    if rec["job"] != key:
                        raise ValueError(f"Mismatched job file {path}")
                    jobs[key] = rec
            if all(c.job(d) in jobs for d in DOMAINS):
                pair = scoring.score(c.n, *(jobs[c.job(d)]["metrics"] for d in DOMAINS))
                rows[c.tag] = dict(pair, seed=c.seed, source="search",
                                   train={d: jobs[c.job(d)]["train"] for d in DOMAINS},
                                   models={d: jobs[c.job(d)]["model"] for d in DOMAINS})
    return rows, jobs


def table_line(name, rec):
    gate = "PASS" if rec["gate"] else "FAIL"
    return (f"| {name} | {gate} | {rec['dolly_score']:+.4f} | {rec['math_score']:+.4f} | "
            f"{rec['score']:+.4f} | {rec['mean_score']:+.4f} |")


def details(rows):
    lines = ["", "## Individual results", "",
             "| Method / n / seed | Gate | D 5T | D NLL | Q1 | D Rep | ROUGE | Chat GS / SV | Comp GS / SV / M500 | M NLL | M Rep |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    reasons, weights, checks = [], [], []
    for tag, r in rows.items():
        d, m = r["dolly"], r["math"]
        lines.append(f"| {tag} | {'PASS' if r['gate'] else 'FAIL'} | {d['avg5']:.2f} | {d['clean_nll']:.4f} | "
                     f"{d['q1_nll']:.4f} | {d['severe_rep_pct']:.1f} | {d['rouge_14b']:.4f} | "
                     f"{m['chat_gsm8k']:.2f} / {m['chat_svamp']:.2f} | "
                     f"{m['comp_gsm8k']:.2f} / {m['comp_svamp']:.2f} / {m['math500']:.2f} | "
                     f"{m['clean_nll']:.4f} | {m['severe_rep_pct']:.1f} |")
        reasons.extend(f"- {tag} — {why}" for why in r["reasons"])
        for label, metrics in (("Dolly", d), ("Math", m)):
            checks.append(f"| {tag} | {label} | {metrics['bb_full_z']:+.3f} | {metrics['bb_sander_z']:+.3f} | "
                          f"{metrics['ow_orig_z']:+.3f} | {metrics['ow_orig_tpr5']:.2f} | {metrics['ow_train_z']:+.3f} |")
        for domain, t in r.get("train", {}).items():
            if "historical" in t:
                continue
            b = t["unm_balance"]
            diag = " | ".join("–" if b[k] is None else f"{b[k]:.4f}"
                              for k in ("mean_cosine", "conflict_rate", "mean_grad_ratio"))
            weights.append(f"| {tag} | {domain} | {b['mean_u_weight']:.4f} | {b['u_active_rate']:.1%} | "
                           f"{b['active_content_coverage_rate']:.1%} | "
                           f"{diag} | {t['grad_clip_rate']:.1%} |")
            if b["u_active_rate"] == 0:
                reasons.append(f"- {tag} {domain} — U inactive for the entire training run")
    if reasons:
        lines += ["", "## Failed gates and diagnostic warnings", ""] + reasons
    if weights:
        lines += ["", "## Training diagnostics", "",
                  "| Cell | Domain | Mean U coefficient | U active steps | Active content | Cos | Conflict | Relative U norm | Clipped |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"] + weights
    if checks:
        lines += ["", "## Detection metrics", "",
                  "Dolly n=1 OW orig uses the current evaluator windows. Do not compare to the older paper rows.",
                  "", "| Cell | Domain | Full z | Sander z | OW orig z | TPR@5% | OW train z |",
                  "|---|---|---:|---:|---:|---:|---:|"] + checks
    return lines


def final_result(ranking, rows):
    leader = next((r for r in ranking if r["gate"]), None)
    if not leader:
        return dict(status="no_eligible_method", champion=None, best_eligible=None)
    method = leader["method"]
    subset = {k: rows[k] for k in leader["cells"]}
    stats = {}
    for n in (1, 2, 3):
        group = [r for r in subset.values() if r["n"] == n]
        if not group:
            raise ValueError("Incomplete final comparison")
        stats[n] = {"seeds": [r["seed"] for r in group]}
        for domain in DOMAINS:
            stats[n][domain] = {}
            for metric in scoring.METRICS[domain]:
                values = [r[domain][metric] for r in group]
                stats[n][domain][metric] = dict(mean=fmean(values), std=pstdev(values) if len(values) > 1 else None)
    improved = leader["score"] > 0
    return dict(status="dual_gain" if improved else "best_tradeoff_only",
                best_eligible=method.name, champion=method.name if improved else None,
                config=asdict(method), scores={k: leader[k] for k in ("dolly_score", "math_score", "score")},
                metrics_by_n=stats, records=subset)


def refresh(out, options, prior):
    """Return the next batch of schedulable jobs. Caller holds the state lock."""
    rows, jobs = load_cells(out, options, prior)
    timestamp = datetime.now(timezone.utc).isoformat()
    seeds = (42, *options.seeds) if options.until == 4 else (42,)
    lines = ["# M3 search · exploratory", "", f"Updated UTC {timestamp} · Training seeds {', '.join(map(str, seeds))}", "",
             "Rank by the lower domain score, break ties by the two-domain mean. "
             "Every cell must pass. M1+M2 is zero for each n. SQuAD and judges are excluded.",
             "Historical PG-only results are references. See history.json for raw metrics and per-column deltas."]
    header = ["| Method | Gate | Dolly | Math | Lower ↑ | Mean ↑ |", "|---|---|---:|---:|---:|---:|"]
    pg = [scoring.pg(n) for n in (1, 2, 3)]
    lines += ["", "## References", ""] + header
    lines += [table_line(f"PG n={r['n']}", r) for r in pg]
    lines += [table_line("PG across n", scoring.aggregate(pg))]
    if prior:
        lines += ["", "Reused B 0.3 and 0.5 at n=1, seed 42 from m3u_pnce_base_sweep."]
    todo, result = [], None
    for rd, cells, parents in stages(rows, options.finalists, options.seeds, options.replicate_all):
        if rd > options.until:
            break
        ranked = rank(cells, rows)
        done = sum(c.tag in rows for c in cells)
        lines += ["", f"## Round {rd} · {done}/{len(cells)} paired evaluations", ""] + header
        lines += [table_line(r["method"].name, r) for r in ranked]
        atomic(out / "rounds" / f"r{rd}.json",
               dict(population=[asdict(c) for c in cells], parents=parents, complete=done == len(cells),
                    ranked=[dict(r, method=asdict(r["method"])) for r in ranked]))
        todo = [(c, d) for c in cells if c.tag not in rows for d in DOMAINS if c.job(d) not in jobs]
        if todo:
            lines += ["", "Pending · " + ", ".join(c.job(d) for c, d in todo)]
            break
        if rd == options.until and rd >= 3:
            result = final_result(ranked, rows)
            result.update(final_round=rd, training_seeds=list(seeds), squad=[])
            if result["best_eligible"]:
                best = Method(**result["config"])
                for n in (1, 2, 3):
                    path = squad_record(out, Cell(best, n, 42))
                    if path.is_file():
                        result["squad"].append(read(path))
            atomic(out / "champion.json", result)
            lines[4:4] = [f"**{result['status']}** · Best eligible method = {result['best_eligible']}", ""]
            for s in result["squad"]:
                lines.append(f"\nSQuAD n={s['n']} · EM {s['em']:.2f} · F1 {s['f1']:.2f}")
    atomic(out / "history.json", dict(updated=timestamp, cells=rows, references=pg))
    atomic(out / "M3_LEADERBOARD.md", "\n".join(lines + details(rows)))
    return todo, result
