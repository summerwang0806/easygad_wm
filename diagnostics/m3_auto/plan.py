"""Deterministic promotion and replication. No GPU or file IO here."""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product
from typing import Any

from . import scoring

ADAPTIVE = ("cosine", "cov", "norm_cosine", "pcgrad_norm")
DOMAINS = ("dolly", "math")


@dataclass(frozen=True)
class Method:
    policy: str
    weight: float = 1.0
    k: int = 8

    @property
    def name(self) -> str:
        suffix = "" if self.policy in ADAPTIVE else f"_w{self.weight:g}".replace(".", "p")
        return f"{self.policy}{suffix}_k{self.k}"


HISTORY = {Method("fixed", 0.3): "pb_B_w03", Method("fixed", 0.5): "pb_B_w05"}
FIRST = (
    Method("cosine"), Method("cov"), Method("fixed", 0.15),
    Method("pcgrad", 0.3), Method("alternate", 0.3),
    Method("norm_cosine"), Method("pcgrad_norm"), *HISTORY,
)


@dataclass(frozen=True)
class Cell:
    method: Method
    n: int
    seed: int

    @property
    def tag(self) -> str:
        return f"{self.method.name}_n{self.n}_s{self.seed}"

    def job(self, domain: str) -> str:
        return f"{self.tag}_{domain}"


def rank(cells: list[Cell], records: dict[str, dict[str, Any]]) -> list[dict]:
    """Only complete methods. A failed gate in *any* cell disqualifies the method."""
    rows = []
    for method in dict.fromkeys(c.method for c in cells):
        keys = [c.tag for c in cells if c.method == method]
        if not all(key in records for key in keys):
            continue
        summary = scoring.aggregate([records[key] for key in keys])
        rows.append(dict(summary, method=method, cells=keys))
    return sorted(rows, key=lambda r: (not r["gate"], -r["score"], -r["mean_score"], r["method"].name))


def eligible(ranked: list[dict]) -> list[Method]:
    return [r["method"] for r in ranked if r["gate"]]


def refine(passed: list[Method]) -> dict[Method, Method]:
    """Only mutate successful parents. Keep the M1/M2 sampler and LR frozen.

    Test K=16 for the two leaders (one adaptive if available), then interpolate
    toward a lower weight for the best fixed control. No K for M1 changes.
    """
    children = {}
    if not passed:
        return children
    parents = passed[:2]
    if not any(m.policy in ADAPTIVE for m in parents):
        adaptive = next((m for m in passed if m.policy in ADAPTIVE), None)
        if adaptive:
            parents = [passed[0], adaptive]
    for parent in parents:
        children[replace(parent, k=16)] = parent
    best = next((m for m in passed if m.policy == "fixed"), None)
    if best:
        lower = max((m.weight for m in FIRST if m.policy == "fixed" and m.weight < best.weight), default=0.0)
        children[replace(best, weight=round((lower + best.weight) / 2, 4))] = best
    return children


def stages(records: dict[str, dict], finalists: int, seeds: tuple[int, ...], replicate_all: bool):
    """Yield one stage at a time, stopping at the first incomplete barrier.

    Every stage's population is derived ONLY from preceding complete stages.
    Returning the entire comparison set makes it impossible to rank validation
    scores for n=2,3 against a method evaluated on n=1 alone.
    """
    first = [Cell(m, 1, 42) for m in FIRST]
    yield 1, first, {}
    if not all(c.tag in records for c in first):
        return
    children = refine(eligible(rank(first, records)))
    screen = first + [Cell(m, 1, 42) for m in children]
    yield 2, screen, {m.name: p.name for m, p in children.items()}
    if not all(c.tag in records for c in screen):
        return
    leaders = eligible(rank(screen, records))[:finalists]
    cross = [Cell(m, n, 42) for m, n in product(leaders, (1, 2, 3))]
    yield 3, cross, {}
    if not all(c.tag in records for c in cross):
        return
    survivors = eligible(rank(cross, records))
    confirm = [c for c in cross if c.method in survivors]
    confirm += [Cell(m, n, s) for s, m, n in product(seeds, survivors, (1, 2, 3) if replicate_all else (1,))]
    yield 4, confirm, {}
