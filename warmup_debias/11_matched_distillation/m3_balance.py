"""Coordinate PG matched content (M) and unmatched Prefix-InfoNCE (U).

All policies use one optimizer update per logical batch. Stopping calibration
is added exactly once and never participates in the content gradient geometry.
"""
from __future__ import annotations

import math
from typing import Iterable

import torch


GRAD_POLICIES = ("cosine", "norm_cosine", "pcgrad", "pcgrad_norm")
POLICIES = ("fixed", "cov", "alternate", *GRAD_POLICIES)
AUTO_WEIGHT = ("cosine", "norm_cosine", "cov", "pcgrad_norm")


class _RelativeVariation:
    """Running population CoV of loss / historical mean loss (Welford)."""

    def __init__(self):
        self.n = 0
        self.mean = self.ratio_mean = self.m2 = 0.0

    def update(self, value: float) -> float:
        ratio = value / self.mean if self.mean > 0 else 1.0
        self.n += 1
        self.mean += (value - self.mean) / self.n
        delta = ratio - self.ratio_mean
        self.ratio_mean += delta / self.n
        self.m2 += delta * (ratio - self.ratio_mean)
        return math.sqrt(max(0.0, self.m2 / self.n)) / self.ratio_mean


def _dot(xs, ys, zero: torch.Tensor) -> torch.Tensor:
    # One scalar per parameter, no flattened copy of the entire 0.5B model.
    parts = [torch.dot(x.reshape(-1), y.reshape(-1))
             for x, y in zip(xs, ys) if x is not None and y is not None]
    return torch.stack(parts).sum() if parts else zero.new_zeros(())


class M3Balance:
    """Per-run controller. Coefficients are detached from the training graph.

    Non-fixed policies fall back to M + stop on missing U or zero gradients,
    and to stop alone when no informative pair is present. The fixed reference
    uses the original loss path in loss.py, including its empty-M behavior.
    """

    def __init__(self, policy: str, weight: float, parameters: Iterable[torch.Tensor]):
        if policy not in POLICIES:
            raise ValueError(f"Unknown --unm-policy {policy!r}")
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("--unm-weight must be finite and nonnegative")
        if policy in AUTO_WEIGHT and weight != 1.0:
            raise ValueError(f"{policy} selects U weight automatically. Omit --unm-weight.")
        self.policy = policy
        self.weight = weight
        self.params = tuple(dict.fromkeys(p for p in parameters if p.requires_grad))
        if policy in GRAD_POLICIES and not self.params:
            raise ValueError("Gradient policies need trainable model parameters")
        self.m_variation = _RelativeVariation()
        self.u_variation = _RelativeVariation()
        self.steps = self.m_missing = self.u_missing = self.zero_grad = 0
        self.u_active = self.u_active_positions = 0
        self.content_positions = self.active_positions = 0
        self.grad_steps = self.conflicts = self.capped = 0
        self.wm_sum = self.wu_sum = self.cos_sum = 0.0
        self.gm_sum = self.gu_sum = self.ratio_sum = 0.0

    def _gradient_mix(self, m: torch.Tensor, u: torch.Tensor, info: dict) -> tuple[float, float]:
        # Ordinary backward supports reentrant gradient checkpointing. Keep
        # the M buffers and reuse the U buffers for the actual update. No
        # second stochastic forward, no intermediate clipping or Adam step.
        if any(p.grad is not None for p in self.params):
            raise RuntimeError("M3 gradient policies require zero_grad(set_to_none=True) per step")
        m.backward(retain_graph=True)
        gm = [p.grad for p in self.params]
        for p in self.params:
            p.grad = None
        u.backward(retain_graph=True)
        gu = [p.grad for p in self.params]
        mm, uu, mu = torch.stack((_dot(gm, gm, m), _dot(gu, gu, m), _dot(gm, gu, m))).tolist()
        if not all(math.isfinite(v) for v in (mm, uu, mu)):
            raise FloatingPointError("Non-finite M3 gradient statistics")
        nm, nu = math.sqrt(mm), math.sqrt(uu)
        wm, wu = 1.0, 0.0
        if nm > 0 and nu > 0:
            cos = max(-1.0, min(1.0, mu / (nm * nu)))
            cap = min(1.0, nm / nu)
            if cap < 1 and (self.policy == "pcgrad_norm" or (self.policy == "norm_cosine" and cos > 0)):
                self.capped += 1
            if self.policy in ("cosine", "norm_cosine"):
                wu = max(0.0, cos) * (cap if self.policy == "norm_cosine" else 1.0)
                ratio = wu * nu / nm
            else:
                # One-sided PCGrad: keep M intact, remove only the conflicting
                # component of U. Express the projection as scalar weights.
                wu = cap if self.policy == "pcgrad_norm" else self.weight
                wm = 1.0 - wu * min(0.0, mu / mm)
                ratio = wu * nu / nm * math.sqrt(max(0.0, 1.0 - min(0.0, cos) ** 2))
            info.update(cosine=cos, grad_norm_m=nm, grad_norm_u=nu, grad_ratio=ratio)
            self.grad_steps += 1
            self.conflicts += int(cos < 0)
            self.cos_sum += cos
            self.gm_sum += nm
            self.gu_sum += nu
            self.ratio_sum += ratio
        else:
            self.zero_grad += 1
        with torch.no_grad():
            for p, a, b in zip(self.params, gm, gu):
                if b is None or wu == 0.0:
                    p.grad = a.mul_(wm) if a is not None else None
                else:
                    b.mul_(wu)
                    if a is not None:
                        b.add_(a, alpha=wm)
        return wm, wu

    def _record(self, wm: float, wu: float, stats: dict, info: dict) -> None:
        count = stats["unm_pnce_positions"]
        self.steps += 1
        self.m_missing += int(stats["informative"] == 0)
        self.u_missing += int(count == 0)
        self.wm_sum += wm
        self.wu_sum += wu
        if wu > 0 and count:
            self.u_active += 1
            self.u_active_positions += count
        # Coverage of nonzero coefficient masks, not a per-token gradient
        # nonzero test. For fixed all_eligible count M/U overlap only once.
        self.content_positions += stats["positions"]
        if wm > 0:
            self.active_positions += stats["covered_positions"]
        if wu > 0:
            self.active_positions += stats["unm_pnce_unmatched_positions"] if wm > 0 else count
        stats["unm_balance"] = dict(info, m_weight=wm, u_weight=wu)

    def record_fixed(self, stats: dict) -> None:
        self._record(1.0, self.weight, stats, {})

    def backward(self, m: torch.Tensor, u: torch.Tensor, stop: torch.Tensor,
                 equal_fraction: float, stats: dict) -> torch.Tensor:
        """Apply the non-fixed policy and return its detached reporting surrogate."""
        if self.policy == "fixed":
            raise ValueError("Use the original total_loss.backward() for fixed weighting")
        m_val, u_val, stop_val = torch.stack((m.detach(), u.detach(), stop.detach())).tolist()
        if not all(math.isfinite(v) for v in (m_val, u_val, stop_val)):
            raise FloatingPointError("Non-finite M3 loss")
        count = stats["unm_pnce_positions"]
        has_m = stats["informative"] > 0
        wm, wu = float(has_m), 0.0
        info = {}
        if has_m and count and self.policy in GRAD_POLICIES:
            wm, wu = self._gradient_mix(m, u, info)
            stop.backward()
            reported = wm * m.detach() + wu * u.detach() + stop.detach()
        else:
            if has_m and count:
                if self.policy == "alternate":
                    # Match expected content scale of M + wU before clipping.
                    wm, wu = (2.0, 0.0) if self.steps % 2 == 0 else (0.0, 2.0 * self.weight)
                elif self.policy == "cov":
                    # Track informative loss means, independent of the changing
                    # equal-target mass and U fraction. Optimize the original
                    # normalized losses. Anchor M at 1, bound the U share in [0,1].
                    m_mean = max(0.0, m_val - math.log(2.0) * equal_fraction) / max(1e-12, 1 - equal_fraction)
                    cm = self.m_variation.update(m_mean)
                    cu = self.u_variation.update(u_val * stats["positions"] / count)
                    wu = cu / (cm + cu) if cm + cu > 0 else 0.5
                    info.update(cov_m=cm, cov_u=cu)
            loss = stop
            if wm:
                loss = loss + wm * m
            if wu:
                loss = loss + wu * u
            loss.backward()
            reported = loss.detach()
        self._record(wm, wu, stats, info)
        return reported

    def summary(self) -> dict:
        n, g = max(1, self.steps), self.grad_steps
        return {
            "policy": self.policy, "steps": self.steps,
            "mean_m_weight": self.wm_sum / n, "mean_u_weight": self.wu_sum / n,
            "u_active_rate": self.u_active / n, "u_active_positions": self.u_active_positions,
            "active_content_coverage_rate": self.active_positions / max(1, self.content_positions),
            "m_missing_steps": self.m_missing, "u_missing_steps": self.u_missing,
            "zero_grad_steps": self.zero_grad, "grad_steps": g, "capped_steps": self.capped,
            "mean_cosine": self.cos_sum / g if g else None,
            "conflict_rate": self.conflicts / g if g else None,
            "mean_grad_norm_m": self.gm_sum / g if g else None,
            "mean_grad_norm_u": self.gu_sum / g if g else None,
            "mean_grad_ratio": self.ratio_sum / g if g else None,
        }
