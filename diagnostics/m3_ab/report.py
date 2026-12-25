"""One read-only snapshot for reporting, resuming and stage decisions."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from diagnostics.m3_auto import scoring
from diagnostics.m3_auto.jobs import read
from diagnostics.m3_auto.report import atomic
from .plan import Cell, METHODS, PARENTS, jobs, plan


def load(out: Path):
    data = {}
    for cell, domain in jobs(METHODS, (1, 2, 3)):
        name = cell.job(domain)
        path = out / "jobs" / f"{name}.json"
        if path.is_file():
            entry = read(path)
            if entry["job"] != name:
                raise ValueError(f"Incorrect result in {path}")
            metrics = entry["metrics"]
            scoring._gate(domain, metrics)
            if any(k not in metrics for k in scoring.METRICS[domain]):
                raise ValueError(f"Missing {domain} scores in {path}")
            data[name] = entry
    return data


def contrasts(rows):
    deltas = {}
    for c, r in rows.items():
        for parent in PARENTS.get(c.method, ()):
            pc = Cell(parent, c.n)
            if pc not in rows:
                continue
            delta = {k: round(r[k] - rows[pc][k], 6) for k in ("dolly_score", "math_score", "mean_score")}
            deltas[f"{c.tag} vs {parent.name}"] = delta
    return deltas


def board(snapshot):
    result, jobs_done = snapshot["selection"], snapshot["jobs"]
    rd = result["stages"][-1]
    lines = ["# M3 A/B · exploratory, seed 42", "",
             f"UTC {snapshot['updated']} · {result['status']} · champion = {result['champion'] or 'none'}",
             f"R{rd['round']} {rd['name']} · {len(rd['required']) - len(rd['pending'])}/{len(rd['required'])}"
             f" · {len(jobs_done)} new domain results · 18 historical references",
             "", "M1+M2 = 0 for each n. Judge and SQuAD excluded. All detection gates retained.",
             "M1 differs in training configuration. Dolly n1 baseline uses legacy OW windows.",
             "", "Pending · " + (", ".join(rd["pending"]) or "none"),
             "", "## Promotion", ""]
    for name, info in result["screen"].items():
        why = ", ".join(info["rejected"]) or ("promoted" if name in result["finalists"] else "outscored")
        lines.append(f"- {name} · {why}")
    for name, why in result["n3_rejections"].items():
        lines.append(f"- {name} · eliminated on n3 Math · {', '.join(why)}")
    for name, info in result["final"].items():
        s = info["summary"]
        why = ", ".join(info["rejected"]) or ("selected" if name == result["champion"] else
              "provisional" if name == result["provisional"] and not result["champion"] else "outscored")
        lines.append(f"- {name} across n · D {s['dolly_score']:+.4f} M {s['math_score']:+.4f}"
                     f" · Δ5T {s['avg5_delta']:+.2f} ΔMath accuracy {s['math_acc_delta']:+.2f} pp · {why}")
    lines += ["", "## Paired results and controls", "",
              "| Method | Gate | Dolly | Math | Lower | Mean | D 5T | NLL / Q1 | Rep | ROUGE | Chat GS / SV | Comp GS / SV / M500 | M NLL | Rep |",
              "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|---:|---:|"]
    rows = {f"{kind} n{n}": row for kind, widths in snapshot["references"].items() for n, row in widths.items()}
    rows.update(snapshot["pairs"])
    for name, s in rows.items():
        d, m = s["dolly"], s["math"]
        lines.append(f"| {name} | {'PASS' if s['gate'] else 'FAIL'} | {s['dolly_score']:+.4f} | {s['math_score']:+.4f} "
                     f"| {s['score']:+.4f} | {s['mean_score']:+.4f} | {d['avg5']:.2f} | {d['clean_nll']:.4f} / {d['q1_nll']:.4f} "
                     f"| {d['severe_rep_pct']:.1f} | {d['rouge_14b']:.4f} | {m['chat_gsm8k']:.2f} / {m['chat_svamp']:.2f} "
                     f"| {m['comp_gsm8k']:.2f} / {m['comp_svamp']:.2f} / {m['math500']:.2f} "
                     f"| {m['clean_nll']:.4f} | {m['severe_rep_pct']:.1f} |")
    lines += ["", "## Component deltas", ""]
    for name, info in result["final"].items():
        for parent, ablation in info.get("ablations", {}).items():
            delta = ablation["delta"]
            gate = "PASS" if ablation["summary"]["gate"] else "FAIL"
            lines.append(f"- {name} vs {parent} ({gate}) across n · D {delta['dolly_score']:+.4f} M {delta['math_score']:+.4f}")
    for name, row in snapshot["contrasts"].items():
        lines.append(f"- {name} · D {row['dolly_score']:+.4f} M {row['math_score']:+.4f}")
    lines += ["", "## Completed domain evaluations", "",
              "| Job | Gate | BB / filtered | OW train / orig | orig TPR % | Pairs removed | U count | Mean confidence | U loss |",
              "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for name, entry in jobs_done.items():
        d, train = entry["metrics"], entry["train"]
        reason = ", ".join(scoring._gate(name.rsplit("_", 1)[1], d)) or "PASS"
        local = train.get("local_u")
        local_stats = f"{local['mean_confidence']:.5f} | {local['mean_loss']:.5g}" if local else "— | —"
        lines.append(f"| {name} | {reason.replace('|', '')} | {d['bb_full_z']:+.2f} / {d['bb_sander_z']:+.2f} "
                     f"| {d['ow_train_z']:+.2f} / {d['ow_orig_z']:+.2f} | {d['ow_orig_tpr5']:.2f} "
                     f"| {train['overall_duplicate_pairs_removed']} | {train['overall_unm_kl_positions']} | {local_stats} |")
    return "\n".join(lines)


def refresh(out, references, until=5, write=True):
    entries = load(out)
    todo, result, rows = plan({k: v["metrics"] for k, v in entries.items()}, until)
    snapshot = dict(updated=datetime.now(timezone.utc).isoformat(), references=references, jobs=entries,
                    selection=result, pairs={c.tag: r for c, r in rows.items()}, contrasts=contrasts(rows))
    if write:
        atomic(out / "history.json", snapshot)
        atomic(out / "champion.json", result)
        atomic(out / "M3_LEADERBOARD.md", board(snapshot))
    return todo, snapshot
