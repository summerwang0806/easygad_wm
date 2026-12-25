"""Deterministic single-seed promotion using the v1 Table 16/23 score.

A changes the local M2 grouping rule and/or removes repeated undirected
draws. B retains original M2 and uses a local non-EOS soft target on U.
The second round crosses the best B with the very same edge treatment as
A. The gain-only M2 arm is a control throughout. The final guard against a
task regression uses the unweighted mean change in the five Math accuracies
and the change in Dolly 5T, averaged equally over widths.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from statistics import fmean

from diagnostics.m3_auto import scoring

DOMAINS = ("math", "dolly")
ACCURACY = ("chat_gsm8k", "chat_svamp", "comp_gsm8k", "comp_svamp", "math500")
STAGES = ("n2 main effects", "n2 interactions", "n3 Math gate",
          "complete n1 and n3", "winner ablations")


@dataclass(frozen=True)
class Method:
    name: str
    gain: bool = False
    collapse: bool = False
    local: str = "none"


# The unchanged fourth corner of each comparison is the historical M1+M2.
GAIN = Method("A_gain", gain=True)  # M2-only control, never credited to M3
EDGE = Method("A_edge", collapse=True)
JOINT = Method("A_gain_edge", gain=True, collapse=True)
EMA = Method("B_ema", local="local_ema")
VIEW = Method("B_view", local="local_consistency")
CROSS = {m: Method(m.name + "_edge", collapse=True, local=m.local) for m in (EMA, VIEW)}
PARENTS = {JOINT: (GAIN, EDGE), **{child: (m, EDGE) for m, child in CROSS.items()}}
FIRST = (EDGE, GAIN, EMA, VIEW)
METHODS = (*FIRST, JOINT, *CROSS.values())


@dataclass(frozen=True)
class Cell:
    method: Method
    n: int

    @property
    def tag(self):
        return f"{self.method.name}_n{self.n}_s42"

    def job(self, domain):
        return f"{self.tag}_{domain}"


def jobs(methods, widths, domains=DOMAINS):
    return [(Cell(m, n), d) for n, d, m in product(widths, domains, methods)]


def paired(records):
    rows = {}
    for m, n in product(METHODS, (1, 2, 3)):
        c = Cell(m, n)
        if all(c.job(d) in records for d in DOMAINS):
            rows[c] = scoring.score(n, records[c.job("dolly")], records[c.job("math")])
    return rows


def summary(rows, method, widths):
    parts = [rows[Cell(method, n)] for n in widths]
    result = scoring.aggregate(parts)
    result["avg5_delta"] = fmean(r["breakdown"]["dolly"]["avg5"]["delta"] for r in parts)
    result["math_acc_delta"] = fmean(r["breakdown"]["math"][k]["delta"]
                                      for r in parts for k in ACCURACY)
    return result


def key(s, m):
    return (-s["score"], -s["mean_score"], m.name)


def rejects(s, final):
    reasons = list(s["reasons"])
    if s["mean_score"] <= 0:
        reasons.append("nonpositive two-domain mean")
    if final:
        if s["score"] <= 0:
            reasons.append("not above M1+M2 in both domains")
        if s["avg5_delta"] < 0 or s["math_acc_delta"] < 0:
            reasons.append("mean Dolly 5T or mean Math task accuracy regressed")
    return reasons


def plan(records, until=5):
    """Recompute a queue from verified job metrics. Return (pending, decisions, paired rows).

    No synthetic partner for partial metrics. A single-domain n3 failure stops
    that finalist before n1. No candidate is promoted from an unfinished stage.
    """
    rows = paired(records)
    result = dict(stages=[], screen={}, finalists=[], n3_rejections={}, final={},
                  status="running", champion=None, provisional=None)

    def stage(rd, required):
        pending = [(c, d) for c, d in required if c.job(d) not in records]
        result["stages"].append(dict(round=rd, name=STAGES[rd - 1],
                                     required=[c.job(d) for c, d in required],
                                     pending=[c.job(d) for c, d in pending]))
        if not pending and until == rd and rd < len(STAGES):
            result["status"] = "paused"
        return pending

    def stop():
        result["status"] = "no_eligible_method"
        return [], result, rows

    todo = stage(1, jobs(FIRST, [2]))
    if todo or until == 1:
        return todo, result, rows

    base = {m: rows[Cell(m, 2)] for m in FIRST}
    interactions = []
    if any(base[m]["gate"] for m in (EDGE, GAIN)):
        interactions.append(JOINT)
    passed_b = [m for m in (EMA, VIEW) if base[m]["gate"]]
    if passed_b:
        best_b = min(passed_b, key=lambda m: key(base[m], m))
        interactions.append(CROSS[best_b])
    todo = stage(2, jobs(interactions, [2]))
    if todo or until == 2:
        return todo, result, rows

    finalists = []
    for track in ("A", "B"):
        candidates = []
        for m in (*FIRST, *interactions):
            if m == GAIN or not m.name.startswith(track):
                continue
            s = summary(rows, m, [2])
            reasons = rejects(s, final=False)
            # Only pay for two components if they improve over both simpler
            # passing alternatives on the screening mean.
            for p in PARENTS.get(m, ()):
                parent = base[p]
                if parent["gate"] and s["mean_score"] <= parent["mean_score"]:
                    reasons.append(f"no mean gain over {p.name}")
            result["screen"][m.name] = dict(summary=s, rejected=reasons)
            if not reasons:
                candidates.append(m)
        if candidates:
            finalists.append(min(candidates, key=lambda m: key(rows[Cell(m, 2)], m)))
    result["finalists"] = [m.name for m in finalists]
    if not finalists:
        return stop()

    todo = stage(3, jobs(finalists, [3], ["math"]))
    if todo or until == 3:
        return todo, result, rows
    survivors = []
    for m in finalists:
        reasons = scoring._gate("math", records[Cell(m, 3).job("math")])
        if reasons:
            result["n3_rejections"][m.name] = reasons
        else:
            survivors.append(m)
    if not survivors:
        return stop()

    todo = stage(4, jobs(survivors, [3], ["dolly"]) + jobs(survivors, [1]))
    if todo or until == 4:
        return todo, result, rows
    qualified = []
    for m in survivors:
        s = summary(rows, m, [1, 2, 3])
        reasons = rejects(s, final=True)
        result["final"][m.name] = dict(summary=s, rejected=reasons)
        if not reasons:
            qualified.append(m)
    if not qualified:
        return stop()

    leader = min(qualified, key=lambda m: key(result["final"][m.name]["summary"], m))
    result["provisional"] = leader.name
    # Only fill missing corners for the provisional winner, never the entire grid.
    parents = PARENTS.get(leader, ())
    todo = stage(5, jobs(parents, [1, 3]))
    if todo:
        return todo, result, rows
    row = result["final"][leader.name]
    # A fully observed simpler arm can win without any extra training. Avoid
    # promoting a second compound that still lacks its own parent comparisons.
    simpler = {m for m in qualified if m not in PARENTS}
    row["ablations"] = {}
    for p in parents:
        s = summary(rows, p, [1, 2, 3])
        delta = {k: row["summary"][k] - s[k] for k in ("dolly_score", "math_score", "mean_score")}
        row["ablations"][p.name] = dict(summary=s, delta=delta)
        if s["gate"] and delta["mean_score"] <= 0:
            row["rejected"].append(f"no overall mean gain over {p.name}")
        if p != GAIN:
            reasons = rejects(s, final=True)
            result["final"][p.name] = dict(summary=s, rejected=reasons)
            if not reasons:
                simpler.add(p)
    choices = simpler if row["rejected"] else simpler | {leader}
    if not choices:
        result["status"] = "inconclusive_ablation"
    else:
        winner = min(choices, key=lambda m: key(result["final"][m.name]["summary"], m))
        result.update(status="complete", champion=winner.name)
    return [], result, rows
