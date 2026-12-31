#!/usr/bin/env python3
"""Watermark-invariant prefix-matched pairwise loss + chain-rule stopping loss.

Extends `icml2027/matched_distillation.py` for full-scale LLM SFT with:
  1. Optional prompt-boundary matching (`include_first_token=True`): uses the
     final prompt token `input_ids[row, resp_start - 1]` as `prev` for the first
     response token so `Qwen2.5-0.5B-Base` learns assistant turn initiation while
     preserving exact `bias[prev, v]` zero-gradient invariance (`gb == 0`).
  2. Exact cross-micro-batch sparse gathering: pairs are matched across the full
     global batch `B` (e.g. `B=8` or `16`), while forward passes run in small
     VRAM-friendly micro-batches (`micro_batch_size=2`), immediately extracting
     only the sparse 1D scalar logits and freeing `[mB, T, V]` tensors.
  3. Chain-rule factorized binary stopping loss (`binary_stopping_loss_sum`):
     calibrates `P(Y_t = EOS | h_t)` with exact probability chain-rule weight 1.0
     without observing non-EOS watermarked token identities.

Run `python warmup_debias/11_matched_distillation/loss.py` for CPU self-tests.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import math
import random
from typing import Any

import torch
import torch.nn.functional as F

LOG2 = math.log(2.0)
PAIR_LOSS_FNS: tuple[str, ...] = ("logistic", "sigmoid", "hinge", "probit", "squared_hinge")


def pair_loss_equal_constant(
    *,
    pair_loss_fn: str = "logistic",
    pair_loss_margin: float = 1.0,
    pair_loss_scale: float = 1.0,
) -> float:
    """Return phi(0) for equal-target pairs (Delta == 0) under the selected margin loss."""
    if pair_loss_fn not in PAIR_LOSS_FNS:
        raise ValueError(f"Unsupported pair_loss_fn={pair_loss_fn!r}; expected one of {PAIR_LOSS_FNS}")
    scale = float(pair_loss_scale)
    margin_m = float(pair_loss_margin)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"pair_loss_scale must be finite and > 0, got {pair_loss_scale!r}")
    if pair_loss_fn in ("hinge", "squared_hinge") and (not math.isfinite(margin_m) or margin_m <= 0.0):
        raise ValueError(f"pair_loss_margin must be finite and > 0 for {pair_loss_fn}, got {pair_loss_margin!r}")
    if pair_loss_fn == "logistic":
        return scale * LOG2
    if pair_loss_fn == "sigmoid":
        return scale * 0.5
    if pair_loss_fn == "hinge":
        return scale * margin_m
    if pair_loss_fn == "squared_hinge":
        return scale * 0.5 * margin_m * margin_m
    # probit: -log(Phi(0)) = log(2)
    return scale * LOG2


def evaluate_pair_margin_loss(
    margin: torch.Tensor,
    *,
    pair_loss_fn: str = "logistic",
    pair_loss_margin: float = 1.0,
    pair_loss_scale: float = 1.0,
) -> tuple[torch.Tensor, float]:
    """Evaluate phi(Delta) elementwise on `margin` and return `(losses, phi(0))`.

    Every option depends strictly on the cross-context score difference
    `Delta = (s_i(a) - s_i(b)) + (s_j(b) - s_j(a))`, guaranteeing exact invariance
    and zero gradient wrt any shared additive prefix-conditioned bias `u_p(v)`.
    """
    equal_const = pair_loss_equal_constant(
        pair_loss_fn=pair_loss_fn,
        pair_loss_margin=pair_loss_margin,
        pair_loss_scale=pair_loss_scale,
    )
    scale = float(pair_loss_scale)
    if pair_loss_fn == "logistic":
        vals = F.softplus(-margin)
    elif pair_loss_fn == "sigmoid":
        vals = torch.sigmoid(-margin)
    elif pair_loss_fn == "hinge":
        vals = F.relu(float(pair_loss_margin) - margin)
    elif pair_loss_fn == "squared_hinge":
        hinge = F.relu(float(pair_loss_margin) - margin)
        vals = 0.5 * hinge * hinge
    elif pair_loss_fn == "probit":
        vals = -torch.special.log_ndtr(margin)
    else:
        raise ValueError(f"Unsupported pair_loss_fn={pair_loss_fn!r}")
    if scale != 1.0:
        vals = vals * scale
    return vals, equal_const


class PrefixBatchSampler(torch.utils.data.BatchSampler):
    """Regroup shuffled examples within a bounded pool to share more rare prefixes.

    Each batch starts with the next unassigned example. Prefer examples that
    share distinct predecessor tokens with the batch, downweighting ubiquitous
    tokens by inverse square root of document frequency. Pairing still happens
    inside each batch, with the original cross-response matching rule.
    """

    def __init__(self, dataset, batch_size, pool_size, generator, eos_id, include_first_token,
                 prefix_len: int = 1, policy: str = "overlap"):
        if policy not in ("overlap", "gain", "norm_gain"):
            raise ValueError(f"Unknown pool policy {policy!r}")
        self.policy = policy
        self._gen = generator
        if pool_size < batch_size or pool_size % batch_size:
            raise ValueError("pool_size must be a positive multiple of batch_size")
        if prefix_len < 1:
            raise ValueError(f"prefix_len must be >= 1, got {prefix_len}")
        sampler = torch.utils.data.RandomSampler(dataset, generator=generator)
        super().__init__(sampler, batch_size, drop_last=True)
        self.pool_size = pool_size
        self.prefix_len = int(prefix_len)
        self.prefixes = []
        counts = Counter()
        for example in dataset:
            start = len(example.cond_input_ids) - example.response_len
            start = max(prefix_len, start) if include_first_token else start + prefix_len
            tokens = example.cond_input_ids
            if prefix_len == 1:
                prefixes = {
                    tokens[t - 1] for t in range(start, len(tokens))
                    if tokens[t] != eos_id and tokens[t - 1] != eos_id
                }
            else:
                prefixes = {
                    tuple(tokens[t - prefix_len : t])
                    for t in range(start, len(tokens))
                    if tokens[t] != eos_id and eos_id not in tokens[t - prefix_len : t]
                }
            self.prefixes.append(prefixes)
            counts.update(prefixes)
        self.weights = {token: 1 / math.sqrt(count) for token, count in counts.items()}

    def __iter__(self):
        pool = []
        for batch in super().__iter__():
            pool.extend(batch)
            if len(pool) == self.pool_size:
                yield from self._group(pool)
                pool = []
        if pool:
            yield from self._group(pool)

    def _group(self, pool):
        candidates = defaultdict(list)
        for i in pool:
            for token in self.prefixes[i]:
                candidates[token].append(i)

        gain = self.policy in ("gain", "norm_gain")
        norm = self.policy == "norm_gain"
        denom = {i: math.sqrt(max(len(self.prefixes[i]), 1)) for i in pool} if norm else None

        # Dictionary order breaks ties in the original shuffled order.
        remaining = dict.fromkeys(pool)
        batches = []
        while remaining:
            batch = [next(iter(remaining))]
            del remaining[batch[0]]
            seen = set()
            once = set()
            scores = Counter()
            while len(batch) < self.batch_size:
                # A prefix present in exactly one response unlocks two matched
                # response-prefix incidences. Subsequent joins unlock only one.
                # norm_gain divides by sqrt(|prefixes_i|) so short responses are not
                # starved to the tail of the pool, then shuffles yielded batches.
                current = self.prefixes[batch[-1]]
                new = current - seen
                for token in new:
                    increment = self.weights[token] * (2 if gain else 1)
                    for i in candidates[token]:
                        if i in remaining:
                            scores[i] += increment
                if gain:
                    for token in current & once:
                        for i in candidates[token]:
                            if i in remaining:
                                scores[i] -= self.weights[token]
                    once.difference_update(current)
                    once.update(new)
                seen.update(current)
                if norm:
                    assert denom is not None
                    chosen = max(remaining, key=lambda i: scores[i] / denom[i])
                else:
                    chosen = max(remaining, key=scores.__getitem__)
                del remaining[chosen]
                batch.append(chosen)
            if norm:
                batches.append(batch)
            else:
                yield batch
        if norm and batches:
            order = torch.randperm(len(batches), generator=self._gen).tolist()
            for idx in order:
                yield batches[idx]


@dataclass
class MatchedPairPlan:
    positions: int
    sampled_locations: int
    total_pairs: int
    informative_pairs: int
    different_prefix: int
    rows: list[int]
    cols: list[int]
    toks: list[int]
    eligible_rows: list[int] = field(default_factory=list)
    eligible_cols: list[int] = field(default_factory=list)
    eligible_targets: list[int] = field(default_factory=list)
    pair_weights: list[float] = field(default_factory=list)
    total_weight: float = 0.0
    equal_weight: float = 0.0
    duplicate_pairs_removed: int = 0
    max_node_degree: int = 0
    effective_weight_entropy: float = 0.0
    intra_fallback_pairs: int = 0
    intra_fallback_positions: int = 0
    # No other response in the batch has the same eligible prefix. In
    # particular, equal-target pairs must never enter this set.
    structural_unmatched: list[tuple[int, int]] = field(default_factory=list)

    def covered_position_set(self) -> set[tuple[int, int]]:
        return set(zip(self.rows[::2], self.cols[::2]))

    def stats_dict(self) -> dict[str, Any]:
        covered = len(self.covered_position_set())
        return {
            "positions": self.positions,
            "covered_positions": covered,
            "unmatched_positions": self.positions - covered,
            "sampled": self.sampled_locations,
            "total_pairs": self.total_pairs,
            "informative": self.informative_pairs,
            "different_prefix": self.different_prefix,
            "duplicate_pairs_removed": self.duplicate_pairs_removed,
            "max_node_degree": self.max_node_degree,
            "effective_weight_entropy": self.effective_weight_entropy,
            "intra_fallback_pairs": self.intra_fallback_pairs,
            "intra_fallback_positions": self.intra_fallback_positions,
        }


def compute_corpus_prefix_balance_weights(
    dataset: Any,
    eos_id: int,
    *,
    include_first_token: bool = True,
    prefix_len: int = 1,
    mode: str = "none",
    batch_size: int = 16,
    match_pool_size: int = 0,
    seed: int = 42,
    df_alpha: float = 0.0,
) -> tuple[dict[Any, float] | None, dict[str, Any]]:
    """Compute strictly target-free, prefix-only rebalancing weights on CPU before training.

    All statistics depend ONLY on predecessor n-gram prefixes `u` and response-level
    co-occurrence structure (never on successor target tokens `y`), guaranteeing exact
    watermark bias cancellation (`max |gb| == 0`).

    Modes:
      - `none`      : disabled (returns None).
      - `ht_sqrt`   : parameter-free variance-stabilized Horvitz-Thompson `c_hat(u)^(-1/2)`,
                      where `c_hat(u) = (covered_pos(u) + 1) / (total_pos(u) + 1)`.
      - `ht_clipped`: parameter-free inverse propensity `1 / c_hat(u)` with automatic ESS
                      cap so effective sample size stays >= 50% of covered positions.
      - `auto_kl_df`: parameter-free moment-matched `DF(u)^(-alpha*)`, solving the unique
                      1D convex `alpha* in [0, 0.75]` minimizing KL(q_corpus || q_weighted).
      - `df_pow`    : explicit `DF(u)^(-df_alpha)` (for sensitivity ablation).
    """
    valid_modes = ("none", "ht_sqrt", "ht_clipped", "auto_kl_df", "df_pow")
    if mode not in valid_modes:
        raise ValueError(f"Unsupported prefix_balance mode={mode!r}; expected one of {valid_modes}")
    if mode == "none":
        return None, {"prefix_balance_mode": "none", "solved_alpha": 0.0}

    pos_counts: Counter[Any] = Counter()
    doc_freq: Counter[Any] = Counter()
    ex_prefix_counts: list[Counter[Any]] = []
    for example in dataset:
        tokens = example.cond_input_ids
        start = len(tokens) - example.response_len
        start = max(prefix_len, start) if include_first_token else start + prefix_len
        c_ex: Counter[Any] = Counter()
        if prefix_len == 1:
            for t in range(start, len(tokens)):
                if tokens[t] == eos_id or tokens[t - 1] == eos_id:
                    continue
                c_ex[tokens[t - 1]] += 1
        else:
            for t in range(start, len(tokens)):
                if tokens[t] == eos_id:
                    continue
                win = tokens[t - prefix_len : t]
                if eos_id in win:
                    continue
                c_ex[tuple(win)] += 1
        ex_prefix_counts.append(c_ex)
        pos_counts.update(c_ex)
        doc_freq.update(c_ex.keys())

    if not pos_counts:
        return None, {"prefix_balance_mode": mode, "solved_alpha": 0.0}

    # Fast target-free structural dry-run of the exact batch sampler to obtain
    # empirical structural coverage M(u) per prefix u (never inspects target y).
    cov_counts: Counter[Any] = Counter()
    if mode in ("ht_sqrt", "ht_clipped", "auto_kl_df"):
        gen = torch.Generator()
        gen.manual_seed(int(seed))
        if match_pool_size > 0 and len(dataset) >= batch_size:
            dry_sampler: Any = PrefixBatchSampler(
                dataset,
                batch_size,
                match_pool_size,
                gen,
                eos_id,
                include_first_token,
                prefix_len=prefix_len,
            )
        else:
            dry_sampler = torch.utils.data.BatchSampler(
                torch.utils.data.RandomSampler(dataset, generator=gen),
                min(batch_size, len(dataset)),
                drop_last=(len(dataset) >= batch_size),
            )
        for batch_idxs in dry_sampler:
            p_docs: Counter[Any] = Counter()
            p_pos: Counter[Any] = Counter()
            for idx in batch_idxs:
                c_ex = ex_prefix_counts[idx]
                for u, cnt in c_ex.items():
                    p_docs[u] += 1
                    p_pos[u] += cnt
            for u, n_docs in p_docs.items():
                if n_docs >= 2:
                    cov_counts[u] += p_pos[u]

    covered_keys = [u for u, c in cov_counts.items() if c > 0] if cov_counts else list(pos_counts.keys())
    meta: dict[str, Any] = {
        "prefix_balance_mode": mode,
        "num_unique_prefixes": len(pos_counts),
        "num_covered_prefixes": len(covered_keys),
        "solved_alpha": 0.0,
    }

    raw_weights: dict[Any, float] = {}
    if mode == "df_pow":
        alpha = float(df_alpha)
        meta["solved_alpha"] = alpha
        for u, df in doc_freq.items():
            raw_weights[u] = float(df) ** (-alpha)
    elif mode == "ht_sqrt":
        for u, tot in pos_counts.items():
            c_hat = (float(cov_counts.get(u, 0)) + 1.0) / (float(tot) + 1.0)
            raw_weights[u] = 1.0 / math.sqrt(c_hat)
    elif mode == "ht_clipped":
        inv_c: dict[Any, float] = {}
        for u, tot in pos_counts.items():
            c_hat = (float(cov_counts.get(u, 0)) + 1.0) / (float(tot) + 1.0)
            inv_c[u] = 1.0 / c_hat
        # Parameter-free automatic ESS cap: find largest cap so weighted ESS >= 0.5 * N_cov
        cov_vals = sorted((inv_c[u], cov_counts.get(u, 1)) for u in covered_keys)
        total_cov = float(sum(cnt for _, cnt in cov_vals))
        lo_cap, hi_cap = 1.0, max((v for v, _ in cov_vals), default=1.0)
        for _ in range(30):
            mid = 0.5 * (lo_cap + hi_cap)
            sw = 0.0
            sw2 = 0.0
            for v, cnt in cov_vals:
                wv = mid if v > mid else v
                sw += cnt * wv
                sw2 += cnt * wv * wv
            ess_ratio = ((sw * sw) / max(sw2, 1e-12)) / max(total_cov, 1.0)
            if ess_ratio >= 0.5:
                lo_cap = mid
            else:
                hi_cap = mid
        cap_val = lo_cap
        meta["auto_ess_cap"] = round(cap_val, 4)
        for u, v in inv_c.items():
            raw_weights[u] = min(v, cap_val)
    elif mode == "auto_kl_df":
        # Solve unique 1D convex alpha* in [0, 0.75] minimizing KL(q_corpus || q_weighted(alpha))
        # over covered prefixes, where q_corpus(u) ~ pos_counts[u] and q_weighted(u) ~ cov_counts[u] * DF(u)^(-alpha).
        tot_p = float(sum(pos_counts[u] for u in covered_keys))
        q_c = [float(pos_counts[u]) / max(tot_p, 1.0) for u in covered_keys]
        e_u = [float(cov_counts.get(u, 1)) for u in covered_keys]
        log_df = [math.log(max(1, doc_freq[u])) for u in covered_keys]

        def kl_obj(alpha_v: float) -> float:
            # KL(q_c || q_w) = const + log(sum_u e_u * df_u^(-a)) - sum_u q_c(u) * (log(e_u) - a*log(df_u))
            ws = [e * math.exp(-alpha_v * ldf) for e, ldf in zip(e_u, log_df)]
            z = sum(ws)
            if z <= 0.0:
                return 1e9
            kl = 0.0
            for qc, w in zip(q_c, ws):
                if qc > 0.0:
                    kl += qc * math.log(qc / max(w / z, 1e-30))
            return kl

        a_lo, a_hi = 0.0, 0.75
        phi = (math.sqrt(5.0) - 1.0) / 2.0
        c1 = a_hi - phi * (a_hi - a_lo)
        c2 = a_lo + phi * (a_hi - a_lo)
        f1, f2 = kl_obj(c1), kl_obj(c2)
        for _ in range(36):
            if f1 < f2:
                a_hi = c2
                c2, f2 = c1, f1
                c1 = a_hi - phi * (a_hi - a_lo)
                f1 = kl_obj(c1)
            else:
                a_lo = c1
                c1, f1 = c2, f2
                c2 = a_lo + phi * (a_hi - a_lo)
                f2 = kl_obj(c2)
        alpha_star = 0.5 * (a_lo + a_hi)
        meta["solved_alpha"] = round(alpha_star, 6)
        meta["kl_before"] = round(kl_obj(0.0), 6)
        meta["kl_after"] = round(kl_obj(alpha_star), 6)
        for u, df in doc_freq.items():
            raw_weights[u] = float(df) ** (-alpha_star)

    # Normalize weights so mean weight over structurally covered positions is exactly 1.0
    if cov_counts:
        w_sum = sum(raw_weights.get(u, 1.0) * cnt for u, cnt in cov_counts.items())
        n_sum = float(sum(cov_counts.values()))
    else:
        w_sum = sum(raw_weights.get(u, 1.0) * cnt for u, cnt in pos_counts.items())
        n_sum = float(sum(pos_counts.values()))
    mean_w = w_sum / max(n_sum, 1.0)
    if mean_w > 0.0:
        for u in raw_weights:
            raw_weights[u] /= mean_w
    meta["weight_min"] = round(min(raw_weights.values()), 4) if raw_weights else 1.0
    meta["weight_max"] = round(max(raw_weights.values()), 4) if raw_weights else 1.0
    return raw_weights, meta


def _compute_structural_edge_weights(
    edges: list[tuple[tuple[int, int], tuple[int, int], Any]],
    *,
    degree_norm: str = "none",
    sinkhorn_iters: int = 5,
    prefix_weights: dict[Any, float] | None = None,
) -> tuple[list[float], int, float]:
    """Compute strictly target-free structural edge weights on the batch pair graph."""
    if not edges:
        return [], 0, 0.0
    deg: Counter[tuple[int, int]] = Counter()
    for p1, p2, _ in edges:
        deg[p1] += 1
        deg[p2] += 1
    max_deg = max(deg.values()) if deg else 0

    if degree_norm == "none":
        weights = [
            float(prefix_weights.get(u, 1.0)) if prefix_weights is not None else 1.0
            for _, _, u in edges
        ]
    elif degree_norm == "inv_sqrt":
        weights = [
            (float(prefix_weights.get(u, 1.0)) if prefix_weights is not None else 1.0)
            / math.sqrt(float(deg[p1] * deg[p2]))
            for p1, p2, u in edges
        ]
    elif degree_norm == "inv_max":
        weights = [
            (float(prefix_weights.get(u, 1.0)) if prefix_weights is not None else 1.0)
            / float(max(deg[p1], deg[p2]))
            for p1, p2, u in edges
        ]
    elif degree_norm == "inv_deg_avg":
        weights = [
            (float(prefix_weights.get(u, 1.0)) if prefix_weights is not None else 1.0)
            * 0.5
            * (1.0 / float(deg[p1]) + 1.0 / float(deg[p2]))
            for p1, p2, u in edges
        ]
    elif degree_norm == "sinkhorn":
        # Symmetric Sinkhorn-Knopp doubly-stochastic balancing toward target node marginal c(p) = prefix_weight(u).
        node_target: dict[tuple[int, int], float] = {}
        for p1, p2, u in edges:
            t_val = float(prefix_weights.get(u, 1.0)) if prefix_weights is not None else 1.0
            node_target[p1] = t_val
            node_target[p2] = t_val
        weights = [1.0] * len(edges)
        n_iters = max(1, int(sinkhorn_iters))
        for _ in range(n_iters):
            node_sum: dict[tuple[int, int], float] = defaultdict(float)
            for (p1, p2, _), w in zip(edges, weights):
                node_sum[p1] += w
                node_sum[p2] += w
            for idx, (p1, p2, _) in enumerate(edges):
                s1 = max(node_sum[p1], 1e-12)
                s2 = max(node_sum[p2], 1e-12)
                weights[idx] *= math.sqrt((node_target[p1] / s1) * (node_target[p2] / s2))
    else:
        raise ValueError(f"Unsupported degree_norm={degree_norm!r}")

    w_tot = sum(weights)
    if w_tot > 0.0:
        ent = -sum((w / w_tot) * math.log(max(w / w_tot, 1e-30)) for w in weights if w > 0.0)
    else:
        ent = 0.0
    return weights, max_deg, ent


def build_matched_pair_plan(
    labels: torch.Tensor,
    eos_id: int,
    *,
    input_ids: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    rng: Any = None,
    num_partners: int = 1,
    include_first_token: bool = True,
    random_control: bool = False,
    prefix_len: int = 1,
    pair_dedupe: str = "none",
    pair_degree_norm: str = "none",
    pair_sinkhorn_iters: int = 5,
    prefix_weights: dict[Any, float] | None = None,
    rb_edge_keep_ratio: float = 1.0,
) -> MatchedPairPlan:
    """Match cross-response positions sharing the same n-gram predecessor window on CPU.

    Partner selection and structural pair-graph balancing (`pair_dedupe`, `pair_degree_norm`,
    `prefix_weights`) are performed strictly BEFORE reading successor target tokens `y`,
    guaranteeing exact zero-watermark invariance (`max |gb| == 0`).
    """
    if labels.ndim != 2:
        raise ValueError(f"Expected 2D labels [B, T], got shape {tuple(labels.shape)}")
    if num_partners < 1:
        raise ValueError(f"num_partners must be >= 1, got {num_partners}")
    if prefix_len < 1:
        raise ValueError(f"prefix_len must be >= 1, got {prefix_len}")
    if pair_dedupe not in ("none", "distinct", "canonical", "collapse", "rb_cross", "rb_cross_uniform", "rb_intra"):
        raise ValueError(f"Unsupported pair_dedupe={pair_dedupe!r}")
    if not (0.0 < float(rb_edge_keep_ratio) <= 1.0):
        raise ValueError(f"rb_edge_keep_ratio must be in (0.0, 1.0], got {rb_edge_keep_ratio!r}")
    if pair_degree_norm not in ("none", "inv_sqrt", "inv_max", "inv_deg_avg", "sinkhorn"):
        raise ValueError(f"Unsupported pair_degree_norm={pair_degree_norm!r}")
    if pair_dedupe in ("rb_cross", "rb_cross_uniform", "rb_intra"):
        if random_control:
            raise ValueError(f"random_control=True is not supported with pair_dedupe={pair_dedupe!r}")
        if pair_degree_norm != "none":
            raise ValueError(
                f"pair_dedupe={pair_dedupe!r} defines its own complete-graph edge weighting; "
                f"expected pair_degree_norm='none', got {pair_degree_norm!r}"
            )
    if include_first_token and input_ids is None:
        raise ValueError("input_ids [B, T] is required when include_first_token=True")
    if input_ids is not None and input_ids.shape != labels.shape:
        raise ValueError(f"input_ids shape {tuple(input_ids.shape)} != labels shape {tuple(labels.shape)}")
    if attention_mask is not None and attention_mask.shape != labels.shape:
        raise ValueError(
            f"attention_mask shape {tuple(attention_mask.shape)} != labels shape {tuple(labels.shape)}"
        )

    rng = rng if rng is not None else random
    y_cpu = labels.detach().cpu().tolist()
    x_cpu = input_ids.detach().cpu().tolist() if (include_first_token and input_ids is not None) else None
    m_cpu = attention_mask.detach().cpu().tolist() if attention_mask is not None else None
    prev_src = x_cpu if x_cpu is not None else y_cpu

    groups: dict[Any, dict[int, list[tuple[int, int]]]] = defaultdict(lambda: defaultdict(list))
    eligible_rows: list[int] = []
    eligible_cols: list[int] = []
    eligible_targets: list[int] = []
    n_positions = 0
    for row, y_seq in enumerate(y_cpu):
        seq_len = len(y_seq)
        src_row = prev_src[row]
        mask_row = m_cpu[row] if m_cpu is not None else None
        for t in range(prefix_len - 1, seq_len - 1):
            target = y_seq[t + 1]
            if target == -100 or target == eos_id:
                continue
            if prefix_len == 1:
                if mask_row is not None and mask_row[t] == 0:
                    continue
                prev_key: Any = src_row[t]
                if prev_key == -100 or prev_key == eos_id:
                    continue
            else:
                w_start = t - prefix_len + 1
                if mask_row is not None and any(mask_row[k] == 0 for k in range(w_start, t + 1)):
                    continue
                win = src_row[w_start : t + 1]
                if any(tok == -100 or tok == eos_id for tok in win):
                    continue
                prev_key = tuple(win)
            groups[prev_key][row].append((row, t))
            eligible_rows.append(row)
            eligible_cols.append(t)
            eligible_targets.append(target)
            n_positions += 1

    if pair_dedupe in ("rb_cross", "rb_cross_uniform", "rb_intra"):
        # Complete Pair-Graph modes (all strictly target-free -> exact zero watermark bias):
        #   - rb_cross:         exact Rao-Blackwellized node-balanced weight 0.5 * (1/|N(p)| + 1/|N(q)|)
        #   - rb_cross_uniform: complete cross-response graph with uniform edge weight 1.0 (ablation w/o degree weighting)
        #   - rb_intra:         rb_cross + intra-response fallback on singleton prefixes
        e_rows: list[int] = []
        e_cols: list[int] = []
        e_toks: list[int] = []
        e_weights: list[float] = []
        total_pairs_rb = 0
        total_weight_rb = 0.0
        equal_weight_rb = 0.0
        sampled_locations = 0
        intra_pairs_rb = 0
        intra_positions_rb = 0
        structural_unmatched: list[tuple[int, int]] = []
        max_deg_rb = 0
        w_log_w_sum = 0.0
        allow_intra = pair_dedupe == "rb_intra"
        uniform_edge = pair_dedupe == "rb_cross_uniform"
        use_edge_weights = (not uniform_edge) or (prefix_weights is not None)

        for prev_key, rows_map in groups.items():
            pref_w = float(prefix_weights.get(prev_key, 1.0)) if prefix_weights is not None else 1.0
            if len(rows_map) < 2:
                locs = next(iter(rows_map.values()))
                m = len(locs)
                if not allow_intra or m < 2:
                    structural_unmatched.extend(locs)
                    continue
                sampled_locations += m
                intra_positions_rb += m
                deg_in = m - 1
                if deg_in > max_deg_rb:
                    max_deg_rb = deg_in
                w_in = (1.0 / float(deg_in)) * pref_w
                n_edges_in = (m * (m - 1)) // 2
                total_pairs_rb += n_edges_in
                intra_pairs_rb += n_edges_in
                total_weight_rb += n_edges_in * w_in
                if w_in > 0.0:
                    w_log_w_sum += n_edges_in * w_in * math.log(w_in)
                for u_i in range(m):
                    i, t = locs[u_i]
                    a = y_cpu[i][t + 1]
                    for u_j in range(u_i + 1, m):
                        j, s = locs[u_j]
                        b = y_cpu[j][s + 1]
                        if a != b:
                            e_rows.extend((i, i, j, j))
                            e_cols.extend((t, t, s, s))
                            e_toks.extend((a, b, b, a))
                            e_weights.append(w_in)
                        else:
                            equal_weight_rb += w_in
                continue

            row_locs = list(rows_map.values())
            n_u = sum(len(locs) for locs in row_locs)
            sampled_locations += n_u
            n_rows = len(row_locs)
            if rb_edge_keep_ratio < 1.0:
                # Target-free without-replacement edge subsampling with exact Horvitz-Thompson
                # inclusion-probability scaling (m_u / k) so E[L_q | batch] == L_RB_cross exactly
                # and watermark invariance (max |gb| == 0) is strictly preserved.
                group_edges: list[tuple[int, int, int, int, float]] = []
                for idx_a in range(n_rows):
                    locs_a = row_locs[idx_a]
                    c_a = len(locs_a)
                    deg_a = n_u - c_a
                    if deg_a > max_deg_rb:
                        max_deg_rb = deg_a
                    inv_a = 1.0 / float(deg_a)
                    for idx_b in range(idx_a + 1, n_rows):
                        locs_b = row_locs[idx_b]
                        c_b = len(locs_b)
                        deg_b = n_u - c_b
                        if deg_b > max_deg_rb:
                            max_deg_rb = deg_b
                        w_ab = pref_w if uniform_edge else 0.5 * (inv_a + 1.0 / float(deg_b)) * pref_w
                        for i, t in locs_a:
                            for j, s in locs_b:
                                group_edges.append((i, t, j, s, w_ab))
                m_u = len(group_edges)
                k_keep = max(1, min(m_u, int(round(float(rb_edge_keep_ratio) * m_u))))
                kept_edges = group_edges if k_keep >= m_u else rng.sample(group_edges, k_keep)
                ht_scale = float(m_u) / float(k_keep)
                total_pairs_rb += k_keep
                for i, t, j, s, w_ab in kept_edges:
                    w_eff = w_ab * ht_scale
                    total_weight_rb += w_eff
                    if w_eff > 0.0:
                        w_log_w_sum += w_eff * math.log(w_eff)
                    a = y_cpu[i][t + 1]
                    b = y_cpu[j][s + 1]
                    if a != b:
                        e_rows.extend((i, i, j, j))
                        e_cols.extend((t, t, s, s))
                        e_toks.extend((a, b, b, a))
                        if use_edge_weights or ht_scale != 1.0:
                            e_weights.append(w_eff)
                    else:
                        equal_weight_rb += w_eff
                continue
            for idx_a in range(n_rows):
                locs_a = row_locs[idx_a]
                c_a = len(locs_a)
                deg_a = n_u - c_a
                if deg_a > max_deg_rb:
                    max_deg_rb = deg_a
                inv_a = 1.0 / float(deg_a)
                for idx_b in range(idx_a + 1, n_rows):
                    locs_b = row_locs[idx_b]
                    c_b = len(locs_b)
                    deg_b = n_u - c_b
                    if deg_b > max_deg_rb:
                        max_deg_rb = deg_b
                    w_ab = pref_w if uniform_edge else 0.5 * (inv_a + 1.0 / float(deg_b)) * pref_w
                    n_edges_ab = c_a * c_b
                    total_pairs_rb += n_edges_ab
                    total_weight_rb += n_edges_ab * w_ab
                    if w_ab > 0.0:
                        w_log_w_sum += n_edges_ab * w_ab * math.log(w_ab)
                    for i, t in locs_a:
                        a = y_cpu[i][t + 1]
                        for j, s in locs_b:
                            b = y_cpu[j][s + 1]
                            if a != b:
                                e_rows.extend((i, i, j, j))
                                e_cols.extend((t, t, s, s))
                                e_toks.extend((a, b, b, a))
                                if use_edge_weights:
                                    e_weights.append(w_ab)
                            else:
                                equal_weight_rb += w_ab

        if total_weight_rb > 0.0:
            weight_ent_rb = math.log(total_weight_rb) - (w_log_w_sum / total_weight_rb)
        else:
            weight_ent_rb = 0.0

        return MatchedPairPlan(
            positions=n_positions,
            sampled_locations=sampled_locations,
            total_pairs=total_pairs_rb,
            informative_pairs=len(e_rows) // 4,
            different_prefix=0,
            rows=e_rows,
            cols=e_cols,
            toks=e_toks,
            eligible_rows=eligible_rows,
            eligible_cols=eligible_cols,
            eligible_targets=eligible_targets,
            pair_weights=e_weights,
            total_weight=total_weight_rb,
            equal_weight=equal_weight_rb,
            duplicate_pairs_removed=0,
            max_node_degree=max_deg_rb,
            effective_weight_entropy=weight_ent_rb,
            intra_fallback_pairs=intra_pairs_rb,
            intra_fallback_positions=intra_positions_rb,
            structural_unmatched=structural_unmatched,
        )

    left: list[tuple[int, int]] = []
    right: list[tuple[int, int]] = []
    edge_keys: list[Any] = []
    sampled_locations = 0
    structural_unmatched = []
    for prev_key, rows_map in groups.items():
        if len(rows_map) < 2:
            structural_unmatched.extend(next(iter(rows_map.values())))
            continue
        for row, locations in rows_map.items():
            sampled_locations += len(locations)
            others = [pos for r, items in rows_map.items() if r != row for pos in items]
            if pair_dedupe in ("none", "collapse"):
                for _ in range(num_partners):
                    left.extend(locations)
                    right.extend(rng.choices(others, k=len(locations)))
                    edge_keys.extend([prev_key] * len(locations))
            else:
                n_oth = len(others)
                k_eff = min(num_partners, n_oth)
                for loc in locations:
                    if k_eff == n_oth:
                        picked = list(others)
                    elif k_eff == 1:
                        picked = [others[rng.randrange(n_oth)]]
                    else:
                        picked = rng.sample(others, k_eff)
                    for partner in picked:
                        left.append(loc)
                        right.append(partner)
                        edge_keys.append(prev_key)

    if random_control and left:
        blocks: dict[tuple[int, int], list[int]] = defaultdict(list)
        for idx, ((i, _), (j, _)) in enumerate(zip(left, right)):
            blocks[(i, j)].append(idx)
        for idxs in blocks.values():
            vals = [right[k] for k in idxs]
            rng.shuffle(vals)
            for k, val in zip(idxs, vals):
                right[k] = val

    # Optional canonical undirected edge deduplication (strictly before inspecting targets y)
    dup_removed = 0
    if pair_dedupe in ("canonical", "collapse") and left:
        seen_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        u_left: list[tuple[int, int]] = []
        u_right: list[tuple[int, int]] = []
        u_keys: list[Any] = []
        for p1, p2, pk in zip(left, right, edge_keys):
            e_canon = (p1, p2) if p1 <= p2 else (p2, p1)
            if e_canon in seen_edges:
                dup_removed += 1
                continue
            seen_edges.add(e_canon)
            u_left.append(e_canon[0])
            u_right.append(e_canon[1])
            u_keys.append(pk)
        left, right, edge_keys = u_left, u_right, u_keys

    use_weights = (pair_degree_norm != "none") or (prefix_weights is not None)
    if use_weights and left:
        struct_edges = list(zip(left, right, edge_keys))
        struct_weights, max_deg, weight_ent = _compute_structural_edge_weights(
            struct_edges,
            degree_norm=pair_degree_norm,
            sinkhorn_iters=pair_sinkhorn_iters,
            prefix_weights=prefix_weights,
        )
    else:
        struct_weights = []
        deg_c: Counter[tuple[int, int]] = Counter()
        for p1, p2 in zip(left, right):
            deg_c[p1] += 1
            deg_c[p2] += 1
        max_deg = max(deg_c.values()) if deg_c else 0
        weight_ent = math.log(len(left)) if left else 0.0

    e_rows: list[int] = []
    e_cols: list[int] = []
    e_toks: list[int] = []
    e_weights: list[float] = []
    total_weight = 0.0
    equal_weight = 0.0
    mismatched = 0
    for idx, ((i, t), (j, s)) in enumerate(zip(left, right)):
        if prefix_len == 1:
            mismatched += int(prev_src[i][t] != prev_src[j][s])
        else:
            mismatched += int(
                prev_src[i][t - prefix_len + 1 : t + 1] != prev_src[j][s - prefix_len + 1 : s + 1]
            )
        w_e = struct_weights[idx] if use_weights else 1.0
        total_weight += w_e
        a, b = y_cpu[i][t + 1], y_cpu[j][s + 1]
        if a != b:
            e_rows.extend((i, i, j, j))
            e_cols.extend((t, t, s, s))
            e_toks.extend((a, b, b, a))
            if use_weights:
                e_weights.append(w_e)
        else:
            equal_weight += w_e

    return MatchedPairPlan(
        positions=n_positions,
        sampled_locations=sampled_locations,
        total_pairs=len(left),
        informative_pairs=len(e_rows) // 4,
        different_prefix=mismatched,
        rows=e_rows,
        cols=e_cols,
        toks=e_toks,
        eligible_rows=eligible_rows,
        eligible_cols=eligible_cols,
        eligible_targets=eligible_targets,
        pair_weights=e_weights,
        total_weight=total_weight,
        equal_weight=equal_weight,
        duplicate_pairs_removed=dup_removed,
        max_node_degree=max_deg,
        effective_weight_entropy=weight_ent,
        structural_unmatched=structural_unmatched,
    )


def compute_matched_loss_from_scores(
    scores_flat: torch.Tensor | None,
    plan: MatchedPairPlan,
    zero_anchor: torch.Tensor,
    *,
    pair_loss_fn: str = "logistic",
    pair_loss_margin: float = 1.0,
    pair_loss_scale: float = 1.0,
) -> torch.Tensor:
    """Compute normalized pairwise margin loss phi(Delta) from gathered [4*M] float32 scores."""
    equal_const = pair_loss_equal_constant(
        pair_loss_fn=pair_loss_fn,
        pair_loss_margin=pair_loss_margin,
        pair_loss_scale=pair_loss_scale,
    )
    if plan.informative_pairs == 0 or scores_flat is None or scores_flat.numel() == 0:
        const = equal_const if plan.total_pairs > 0 else 0.0
        return zero_anchor * 0.0 + const
    scores = scores_flat.float().reshape(-1, 4)
    margin = (scores[:, 0] - scores[:, 1]) + (scores[:, 2] - scores[:, 3])
    pair_losses, _ = evaluate_pair_margin_loss(
        margin,
        pair_loss_fn=pair_loss_fn,
        pair_loss_margin=pair_loss_margin,
        pair_loss_scale=pair_loss_scale,
    )
    if plan.pair_weights:
        w = torch.tensor(plan.pair_weights, device=scores.device, dtype=torch.float32)
        denom = max(float(plan.total_weight), 1e-12)
        return ((pair_losses * w).sum() + float(plan.equal_weight) * equal_const) / denom
    equal_term = (plan.total_pairs - plan.informative_pairs) * equal_const
    return (pair_losses.sum() + equal_term) / float(plan.total_pairs)


def matched_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    eos_id: int,
    *,
    input_ids: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    rng: Any = None,
    num_partners: int = 1,
    include_first_token: bool = False,
    random_control: bool = False,
    prefix_len: int = 1,
    pair_dedupe: str = "none",
    pair_degree_norm: str = "none",
    pair_sinkhorn_iters: int = 5,
    prefix_weights: dict[Any, float] | None = None,
    rb_edge_keep_ratio: float = 1.0,
    pair_loss_fn: str = "logistic",
    pair_loss_margin: float = 1.0,
    pair_loss_scale: float = 1.0,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Single-tensor `[B, T, V]` interface compatible with `icml2027/matched_distillation.py`."""
    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError("Expected unshifted logits [B, T, V] and labels [B, T]")
    plan = build_matched_pair_plan(
        labels,
        eos_id,
        input_ids=input_ids,
        attention_mask=attention_mask,
        rng=rng,
        num_partners=num_partners,
        include_first_token=include_first_token,
        random_control=random_control,
        prefix_len=prefix_len,
        pair_dedupe=pair_dedupe,
        pair_degree_norm=pair_degree_norm,
        pair_sinkhorn_iters=pair_sinkhorn_iters,
        prefix_weights=prefix_weights,
        rb_edge_keep_ratio=rb_edge_keep_ratio,
    )
    if plan.informative_pairs == 0:
        loss = compute_matched_loss_from_scores(
            None,
            plan,
            logits[0, 0, 0].float(),
            pair_loss_fn=pair_loss_fn,
            pair_loss_margin=pair_loss_margin,
            pair_loss_scale=pair_loss_scale,
        )
        return loss, plan.stats_dict()
    r_idx = torch.tensor(plan.rows, device=logits.device, dtype=torch.long)
    c_idx = torch.tensor(plan.cols, device=logits.device, dtype=torch.long)
    v_idx = torch.tensor(plan.toks, device=logits.device, dtype=torch.long)
    scores_flat = logits[r_idx, c_idx, v_idx].float()
    loss = compute_matched_loss_from_scores(
        scores_flat,
        plan,
        logits[0, 0, 0].float(),
        pair_loss_fn=pair_loss_fn,
        pair_loss_margin=pair_loss_margin,
        pair_loss_scale=pair_loss_scale,
    )
    return loss, plan.stats_dict()


@dataclass
class ChunkGatherSpec:
    r_start: int
    r_end: int
    local_rows: list[int]
    cols: list[int]
    toks: list[int]


def prepare_microbatch_gather_plan(
    plan: MatchedPairPlan,
    batch_size: int,
    micro_batch_size: int,
) -> tuple[list[ChunkGatherSpec], list[int]]:
    """Partition and deduplicate flat query triples `(row, col, tok)` across micro-batches `[r_start, r_end)`.

    Returns `(chunk_specs, inv_perm)` such that concatenating `logits_chunk[local_rows, cols, toks]`
    across all chunks and indexing with `inv_perm` reconstructs the exact original `4 * M` flat order
    while gathering each unique `(row, col, tok)` triple at most once per micro-batch.
    """
    if micro_batch_size < 1:
        raise ValueError(f"micro_batch_size must be >= 1, got {micro_batch_size}")
    num_chunks = (batch_size + micro_batch_size - 1) // micro_batch_size
    chunk_specs: list[ChunkGatherSpec] = []
    chunk_lookup: list[dict[tuple[int, int, int], int]] = [{} for _ in range(num_chunks)]
    for c in range(num_chunks):
        rs = c * micro_batch_size
        re = min(batch_size, rs + micro_batch_size)
        chunk_specs.append(ChunkGatherSpec(r_start=rs, r_end=re, local_rows=[], cols=[], toks=[]))

    flat_chunk_and_local: list[tuple[int, int]] = []
    for r, col, tok in zip(plan.rows, plan.cols, plan.toks):
        c = r // micro_batch_size
        spec = chunk_specs[c]
        lr = r - spec.r_start
        key = (lr, col, tok)
        local_idx = chunk_lookup[c].get(key)
        if local_idx is None:
            local_idx = len(spec.local_rows)
            chunk_lookup[c][key] = local_idx
            spec.local_rows.append(lr)
            spec.cols.append(col)
            spec.toks.append(tok)
        flat_chunk_and_local.append((c, local_idx))

    offsets: list[int] = []
    off = 0
    for spec in chunk_specs:
        offsets.append(off)
        off += len(spec.local_rows)
    inv_perm = [offsets[c] + local_idx for c, local_idx in flat_chunk_and_local]
    return chunk_specs, inv_perm


def _logsumexp_non_eos(v_logits: torch.Tensor, eos_id: int) -> torch.Tensor:
    """Compute `logsumexp_{v != eos_id} v_logits[:, v]` using zero-copy slice views."""
    vocab_size = v_logits.size(-1)
    if not (0 <= eos_id < vocab_size):
        raise ValueError(f"eos_id={eos_id} out of range for vocab_size={vocab_size}")
    if eos_id == 0:
        return torch.logsumexp(v_logits[:, 1:], dim=-1)
    if eos_id == vocab_size - 1:
        return torch.logsumexp(v_logits[:, :-1], dim=-1)
    lse_left = torch.logsumexp(v_logits[:, :eos_id], dim=-1)
    lse_right = torch.logsumexp(v_logits[:, eos_id + 1 :], dim=-1)
    return torch.logaddexp(lse_left, lse_right)


def conditional_non_eos_ce(
    v_logits: torch.Tensor,
    targets: torch.Tensor,
    eos_id: int,
) -> torch.Tensor:
    """Exact per-position conditional cross-entropy `-log P(y | h, y != EOS)`.

    Satisfies the exact chain-rule identity:
      conditional_non_eos_ce(s, y) + BCEWithLogits(s[EOS] - lse_{v!=EOS}(s), 0) == CE_full(s, y)
    for every non-EOS target `y != eos_id`.
    """
    logits_f = v_logits.float()
    lse_non_eos = _logsumexp_non_eos(logits_f, eos_id)
    target_scores = logits_f.gather(1, targets.unsqueeze(1)).squeeze(1)
    return lse_non_eos - target_scores


def binary_stopping_loss_sum(
    logits: torch.Tensor,
    labels: torch.Tensor,
    eos_id: int,
) -> tuple[torch.Tensor, int]:
    """Exact Bernoulli stopping hazard negative log-likelihood summed over valid positions.

    Computes `eta = s[eos_id] - logsumexp_{v != eos_id} s[v]` using zero-copy slice views
    (no in-place tensor mutations and no extra `[M, V]` buffer allocation).
    """
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid = shift_labels != -100
    n_valid = int(valid.sum().item())
    if n_valid == 0:
        return logits[0, 0, 0].float() * 0.0, 0

    v_logits = shift_logits[valid].float()
    s_neg = _logsumexp_non_eos(v_logits, eos_id)

    eta = v_logits[:, eos_id] - s_neg
    is_eos = (shift_labels[valid] == eos_id).float()
    loss_sum = F.binary_cross_entropy_with_logits(eta, is_eos, reduction="sum")
    return loss_sum, n_valid


def build_centered_frozen_embeddings(
    dataset: Any,
    init_embed_weight: torch.Tensor,
    eos_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build CPU float32 frozen centered token embedding table `E0 - mu` for M3 targets.

    `mu` is computed strictly over non-EOS response content tokens in `dataset`
    (never touching held-out or oracle data). Returns `(e0_centered, mu)`.
    """
    e0_cpu = init_embed_weight.detach().cpu().float()
    vocab_size, _ = e0_cpu.shape
    counts = torch.zeros(vocab_size, dtype=torch.float64)

    buf: list[int] = []
    for ex in dataset:
        resp_start = len(ex.cond_input_ids) - ex.response_len
        for tok in ex.cond_input_ids[resp_start:]:
            if 0 <= tok < vocab_size and tok != eos_id:
                buf.append(int(tok))
        if len(buf) >= 262_144:
            t_ids = torch.tensor(buf, dtype=torch.long)
            counts += torch.bincount(t_ids, minlength=vocab_size).to(torch.float64)
            buf.clear()
    if buf:
        t_ids = torch.tensor(buf, dtype=torch.long)
        counts += torch.bincount(t_ids, minlength=vocab_size).to(torch.float64)

    total = float(counts.sum().item())
    if total > 0.0:
        probs = counts / total
        mu = (probs.unsqueeze(0) @ e0_cpu.to(torch.float64)).squeeze(0).to(torch.float32)
    else:
        mu = torch.zeros(e0_cpu.size(1), dtype=torch.float32)

    e0_centered = (e0_cpu - mu.unsqueeze(0)).contiguous()
    e0_centered.requires_grad_(False)
    mu.requires_grad_(False)
    return e0_centered, mu


def prepare_m3_microbatch_targets(
    plan: MatchedPairPlan,
    labels: torch.Tensor,
    eos_id: int,
    e0_centered: torch.Tensor,
    chunk_specs: list[ChunkGatherSpec],
    micro_batch_size: int,
    *,
    window: int = 8,
    min_future: int = 4,
    future_skip: int = 1,
) -> tuple[list[list[int]], list[list[int]], list[torch.Tensor | None], int]:
    """Build per-microbatch unmatched query coordinates and future bag-of-embedding targets `r_t`.

    For each unmatched content position `(r, col) in U`:
      - `labels[r, col + 1]` is the immediate target `y_t`.
      - Skipping `future_skip` tokens (default `1`, skipping `y_t`), takes up to `window`
        subsequent content tokens `labels[r, col + 1 + future_skip : col + 1 + future_skip + window]`,
        stopping before `-100` or `eos_id`.
      - Keeps positions with at least `min_future` valid content tokens and nonzero target norm.
    """
    if window < 1:
        raise ValueError(f"m3 window must be >= 1, got {window}")
    if min_future < 1 or min_future > window:
        raise ValueError(f"m3 min_future must be in [1, {window}], got {min_future}")
    if future_skip < 1:
        raise ValueError(f"m3 future_skip must be >= 1, got {future_skip}")

    num_chunks = len(chunk_specs)
    m3_rows: list[list[int]] = [[] for _ in range(num_chunks)]
    m3_cols: list[list[int]] = [[] for _ in range(num_chunks)]
    m3_targets: list[torch.Tensor | None] = [None for _ in range(num_chunks)]
    if plan.positions == 0:
        return m3_rows, m3_cols, m3_targets, 0

    covered_set = plan.covered_position_set()
    y_cpu = labels.detach().cpu().tolist()
    vocab_size = int(e0_centered.size(0))

    flat_toks_per_chunk: list[list[int]] = [[] for _ in range(num_chunks)]
    offsets_per_chunk: list[list[int]] = [[] for _ in range(num_chunks)]
    cand_rows_per_chunk: list[list[int]] = [[] for _ in range(num_chunks)]
    cand_cols_per_chunk: list[list[int]] = [[] for _ in range(num_chunks)]

    for r, col in zip(plan.eligible_rows, plan.eligible_cols):
        if (r, col) in covered_set:
            continue
        seq = y_cpu[r]
        w_start = col + 1 + future_skip
        w_end = min(len(seq), w_start + window)
        if w_end - w_start < min_future:
            continue
        fut: list[int] = []
        for tok in seq[w_start:w_end]:
            if tok == -100 or tok == eos_id or not (0 <= tok < vocab_size):
                break
            fut.append(tok)
        if len(fut) < min_future:
            continue
        c = r // micro_batch_size
        offsets_per_chunk[c].append(len(flat_toks_per_chunk[c]))
        flat_toks_per_chunk[c].extend(fut)
        cand_rows_per_chunk[c].append(r - chunk_specs[c].r_start)
        cand_cols_per_chunk[c].append(col)

    total_valid = 0
    for c in range(num_chunks):
        if not cand_rows_per_chunk[c]:
            continue
        tok_t = torch.tensor(flat_toks_per_chunk[c], dtype=torch.long)
        off_t = torch.tensor(offsets_per_chunk[c], dtype=torch.long)
        bag_mean = F.embedding_bag(tok_t, e0_centered, off_t, mode="mean")
        valid_mask = bag_mean.norm(dim=-1) > 1e-8
        n_valid = int(valid_mask.sum().item())
        if n_valid == 0:
            continue
        if n_valid == bag_mean.size(0):
            m3_rows[c] = cand_rows_per_chunk[c]
            m3_cols[c] = cand_cols_per_chunk[c]
            m3_targets[c] = bag_mean
        else:
            keep = valid_mask.tolist()
            m3_rows[c] = [rv for rv, k in zip(cand_rows_per_chunk[c], keep) if k]
            m3_cols[c] = [cv for cv, k in zip(cand_cols_per_chunk[c], keep) if k]
            m3_targets[c] = bag_mean[valid_mask]
        total_valid += n_valid

    return m3_rows, m3_cols, m3_targets, total_valid


def forward_chunked_matched_and_stop_loss(
    forward_fn: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    eos_id: int,
    *,
    micro_batch_size: int = 2,
    stop_weight: float = 1.0,
    num_partners: int = 1,
    include_first_token: bool = True,
    random_control: bool = False,
    content_loss_mode: str = "matched",
    unmatched_ce_weight: float = 0.0,
    m3_weight: float = 0.0,
    m3_head: Any = None,
    m3_e0_centered: torch.Tensor | None = None,
    m3_window: int = 8,
    m3_min_future: int = 4,
    m3_future_skip: int = 1,
    prefix_len: int = 1,
    pair_dedupe: str = "none",
    pair_degree_norm: str = "none",
    pair_sinkhorn_iters: int = 5,
    prefix_weights: dict[Any, float] | None = None,
    rb_edge_keep_ratio: float = 1.0,
    pair_loss_fn: str = "logistic",
    pair_loss_margin: float = 1.0,
    pair_loss_scale: float = 1.0,
    unm_mode: str = "none",
    unm_weight: float = 1.0,
    unm_pnce_k: int = 4,
    unm_pnce_scope: str = "unmatched_only",
    unm_kl_weight: float = 0.25,
    unm_ent_conf: float = 0.90,
    unm_ema_temp: float = 1.0,
    unm_prefix_bank: Any = None,
    unm_ref_forward_fn: Any = None,
    unm_rng: Any = None,
    local_u: Any = None,
    horizon_mtp: Any = None,
    mtp_weight: float = 0.0,
    balance_terms: dict[str, Any] | None = None,
    rng: Any = None,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Run micro-batched forward passes while matching pairs across the FULL global batch.

    `forward_fn(mb_input_ids, mb_attention_mask)` returns unshifted `[mB, T_mb, V]` logits,
    or `(mb_logits, mb_hidden)` for the old M3 head or local consistency.
    Each micro-batch trims trailing right-padding to its active sequence length and immediately
    frees the full `[mB, T_mb, V]` logit tensor after gathering sparse scalar entries.

    Supported ablation modes (preserving the exact same `MatchedPairPlan`):
      - `content_loss_mode="matched"` (default): cross-response prefix-matched pairwise loss.
      - `content_loss_mode="pair_weighted_ce"`: Pair-Weighted Masked SFT control. Replaces
        each informative pair's `softplus(-m_ij)` with `(CE_i + CE_j) / 2` (EOS-excluded
        conditional CE), keeping identical positions, multiplicities, equal-target constant,
        and `plan.total_pairs` denominator.
      - `unmatched_ce_weight > 0.0`: adds `unmatched_ce_weight * (1/N) * sum_{t in U} CE_t`
        (EOS-excluded conditional CE over uncovered non-EOS positions `U`, normalized by
        total eligible content positions `N = plan.positions`) without rescaling `loss_matched`.
      - `m3_weight > 0.0`: adds `m3_weight * (1/|U'|) * sum_{t in U'} [1 - cos(W h_{<t}, r_t)]`
        over unmatched positions `U'` with at least `m3_min_future` future content tokens.
    """
    if content_loss_mode not in ("matched", "pair_weighted_ce"):
        raise ValueError(f"Unsupported content_loss_mode={content_loss_mode!r}")
    if unmatched_ce_weight < 0.0:
        raise ValueError(f"unmatched_ce_weight must be >= 0.0, got {unmatched_ce_weight}")
    if content_loss_mode == "pair_weighted_ce" and unmatched_ce_weight != 0.0:
        raise ValueError("unmatched_ce_weight cannot be combined with content_loss_mode='pair_weighted_ce'")
    if m3_weight < 0.0:
        raise ValueError(f"m3_weight must be >= 0.0, got {m3_weight}")
    if m3_weight > 0.0 and (m3_head is None or m3_e0_centered is None):
        raise ValueError("m3_head and m3_e0_centered are required when m3_weight > 0.0")

    bsz = input_ids.size(0)
    plan = build_matched_pair_plan(
        labels,
        eos_id,
        input_ids=input_ids,
        attention_mask=attention_mask,
        rng=rng,
        num_partners=num_partners,
        include_first_token=include_first_token,
        random_control=random_control,
        prefix_len=prefix_len,
        pair_dedupe=pair_dedupe,
        pair_degree_norm=pair_degree_norm,
        pair_sinkhorn_iters=pair_sinkhorn_iters,
        prefix_weights=prefix_weights,
        rb_edge_keep_ratio=rb_edge_keep_ratio,
    )
    chunk_specs, inv_perm = prepare_microbatch_gather_plan(plan, bsz, micro_batch_size)
    num_chunks = len(chunk_specs)

    # Pre-partition endpoint multiplicities for pair_weighted_ce (exact same endpoints & counts as M1).
    pw_chunk_rows: list[list[int]] = [[] for _ in range(num_chunks)]
    pw_chunk_cols: list[list[int]] = [[] for _ in range(num_chunks)]
    pw_chunk_toks: list[list[int]] = [[] for _ in range(num_chunks)]
    pw_chunk_mults: list[list[float]] = [[] for _ in range(num_chunks)]
    if content_loss_mode == "pair_weighted_ce" and plan.informative_pairs > 0:
        # In plan.rows/cols/toks, entries 4*k+0 and 4*k+2 are the true targets (i,t,a) and (j,s,b).
        endpoint_counts = Counter(zip(plan.rows[::2], plan.cols[::2], plan.toks[::2]))
        for (r, col, tok), mult in endpoint_counts.items():
            c = r // micro_batch_size
            pw_chunk_rows[c].append(r - chunk_specs[c].r_start)
            pw_chunk_cols[c].append(col)
            pw_chunk_toks[c].append(tok)
            pw_chunk_mults[c].append(float(mult))

    # Pre-partition uncovered non-EOS content positions U for unmatched CE ablation.
    unm_chunk_rows: list[list[int]] = [[] for _ in range(num_chunks)]
    unm_chunk_cols: list[list[int]] = [[] for _ in range(num_chunks)]
    unm_chunk_toks: list[list[int]] = [[] for _ in range(num_chunks)]
    unmatched_count_check = 0
    if unmatched_ce_weight > 0.0 and plan.positions > 0:
        covered_set = plan.covered_position_set()
        for r, col, tok in zip(plan.eligible_rows, plan.eligible_cols, plan.eligible_targets):
            if (r, col) not in covered_set:
                c = r // micro_batch_size
                unm_chunk_rows[c].append(r - chunk_specs[c].r_start)
                unm_chunk_cols[c].append(col)
                unm_chunk_toks[c].append(tok)
                unmatched_count_check += 1

    # Pre-partition M3 future context targets over eligible unmatched positions U'.
    if m3_weight > 0.0:
        assert m3_e0_centered is not None
        m3_chunk_rows, m3_chunk_cols, m3_chunk_targets, m3_eligible_total = prepare_m3_microbatch_targets(
            plan,
            labels,
            eos_id,
            m3_e0_centered,
            chunk_specs,
            micro_batch_size,
            window=m3_window,
            min_future=m3_min_future,
            future_skip=m3_future_skip,
        )
    else:
        m3_chunk_rows = [[] for _ in range(num_chunks)]
        m3_chunk_cols = [[] for _ in range(num_chunks)]
        m3_chunk_targets = [None for _ in range(num_chunks)]
        m3_eligible_total = 0

    # Pre-partition Unmatched-Position Supervision buckets (Prefix-InfoNCE / Base-KL / EMA-KL / Ent-CE)
    pnce_chunk_rows: list[list[int]] = [[] for _ in range(num_chunks)]
    pnce_chunk_cols: list[list[int]] = [[] for _ in range(num_chunks)]
    pnce_chunk_toks: list[list[int]] = [[] for _ in range(num_chunks)]
    pnce_chunk_prefs: list[list[Any]] = [[] for _ in range(num_chunks)]
    pnce_unmatched_count = 0

    ref_chunk_rows: list[list[int]] = [[] for _ in range(num_chunks)]
    ref_chunk_cols: list[list[int]] = [[] for _ in range(num_chunks)]
    ref_chunk_toks: list[list[int]] = [[] for _ in range(num_chunks)]

    unm_mod = None
    if unm_mode in ("local_ema", "local_consistency"):
        if local_u is None or local_u.mode != unm_mode:
            raise ValueError(f"Missing matching local_u for {unm_mode}")
        if (unm_weight != 1.0 or unm_prefix_bank is not None or unm_pnce_scope != "unmatched_only"
                or unmatched_ce_weight or m3_weight or content_loss_mode != "matched" or balance_terms is not None):
            raise ValueError("Local U requires plain matched loss without other auxiliary objectives")
        # Sort before partitioning to keep the perturbation stream independent of micro-batch size.
        for r, col in sorted(plan.structural_unmatched):
            c = r // micro_batch_size
            ref_chunk_rows[c].append(r - chunk_specs[c].r_start)
            ref_chunk_cols[c].append(col)
    elif local_u is not None:
        raise ValueError("local_u requires local_ema or local_consistency")
    elif unm_mode != "none" and plan.positions > 0:
        import importlib.util as _ilu
        from pathlib import Path as _Path

        _unm_path = _Path(__file__).resolve().parent / "unm_supervision.py"
        _spec = _ilu.spec_from_file_location("matched_distill_unm_supervision", _unm_path)
        assert _spec is not None and _spec.loader is not None
        if _spec.name in __import__("sys").modules:
            unm_mod = __import__("sys").modules[_spec.name]
        else:
            unm_mod = _ilu.module_from_spec(_spec)
            __import__("sys").modules[_spec.name] = unm_mod
            _spec.loader.exec_module(unm_mod)

        covered_set_u = plan.covered_position_set()
        ids_cpu_u = input_ids.detach().cpu().tolist()
        uses_pnce = unm_mod.unm_uses_pnce(unm_mode)
        uses_hybrid_kl = unm_mode.endswith("_plus_base_kl") or unm_mode.endswith("_plus_ema_kl")
        uses_standalone_ref = unm_mode in ("base_kl", "ema_kl", "ent_ce")

        for r, col, tok in zip(plan.eligible_rows, plan.eligible_cols, plan.eligible_targets):
            in_cov = (r, col) in covered_set_u
            c = r // micro_batch_size
            if uses_pnce and unm_prefix_bank is not None:
                pref = unm_mod._extract_prefix_key(ids_cpu_u[r], col, prefix_len)
                if (not in_cov or unm_pnce_scope == "all_eligible") and pref is not None and unm_prefix_bank.has_corpus_partner(pref):
                    pnce_chunk_rows[c].append(r - chunk_specs[c].r_start)
                    pnce_chunk_cols[c].append(col)
                    pnce_chunk_toks[c].append(tok)
                    pnce_chunk_prefs[c].append(pref)
                    if not in_cov:
                        pnce_unmatched_count += 1
                elif (not in_cov) and uses_hybrid_kl:
                    ref_chunk_rows[c].append(r - chunk_specs[c].r_start)
                    ref_chunk_cols[c].append(col)
                    ref_chunk_toks[c].append(tok)
            elif (not in_cov) and uses_standalone_ref:
                ref_chunk_rows[c].append(r - chunk_specs[c].r_start)
                ref_chunk_cols[c].append(col)
                ref_chunk_toks[c].append(tok)

    gathered_chunks: list[torch.Tensor] = []
    pw_ce_sum_total: torch.Tensor | None = None
    unm_ce_sum_total: torch.Tensor | None = None
    m3_sum_total: torch.Tensor | None = None
    m3_count_total = 0
    unm_pnce_sum_total: torch.Tensor | None = None
    unm_pnce_count_total = 0
    mtp_chunk_rows: list[list[int]] = [[] for _ in range(num_chunks)]
    mtp_chunk_cols: list[list[int]] = [[] for _ in range(num_chunks)]
    mtp_chunk_toks: list[list[int]] = [[] for _ in range(num_chunks)]
    mtp_collisions_total = 0
    mtp_sum_total: torch.Tensor | None = None
    mtp_count_total = 0
    if horizon_mtp is not None and mtp_weight > 0.0:
        import importlib as _imp

        _mtp_mod = _imp.import_module("warmup_debias.11_matched_distillation.mtp")
        allowed_mtp = set(plan.structural_unmatched) if horizon_mtp.scope == "unmatched" else None
        m_rows, m_cols, m_toks, mtp_collisions_total = _mtp_mod.build_mtp_targets(
            input_ids,
            labels,
            eos_id,
            horizon=horizon_mtp.horizon,
            prefix_len=prefix_len,
            allowed_targets=allowed_mtp,
        )
        for r, col, tok in zip(m_rows, m_cols, m_toks):
            c = r // micro_batch_size
            mtp_chunk_rows[c].append(r - chunk_specs[c].r_start)
            mtp_chunk_cols[c].append(col)
            mtp_chunk_toks[c].append(tok)
    unm_kl_sum_total: torch.Tensor | None = None
    confidence_sum: torch.Tensor | None = None
    unm_kl_count_total = 0
    unm_ent_sum_total: torch.Tensor | None = None
    unm_ent_count_total = 0
    stop_sum_total: torch.Tensor | None = None
    stop_count_total = 0
    zero_anchor: torch.Tensor | None = None
    unm_rng_use = unm_rng if unm_rng is not None else (rng if rng is not None else random.Random(42))

    for c_idx, spec in enumerate(chunk_specs):
        rs, re = spec.r_start, spec.r_end
        mb_mask_cpu = attention_mask[rs:re]
        # Trim trailing padding columns within this micro-batch (safe because all active
        # query cols satisfy attention_mask[row, col] == 1 and labels[row, col+1] != -100).
        active_lens = mb_mask_cpu.sum(dim=1)
        max_len = max(2, int(active_lens.max().item()))
        if spec.cols:
            max_len = max(max_len, max(spec.cols) + 2)
        if pw_chunk_cols[c_idx]:
            max_len = max(max_len, max(pw_chunk_cols[c_idx]) + 2)
        if unm_chunk_cols[c_idx]:
            max_len = max(max_len, max(unm_chunk_cols[c_idx]) + 2)
        if m3_chunk_cols[c_idx]:
            max_len = max(max_len, max(m3_chunk_cols[c_idx]) + 2)
        if pnce_chunk_cols[c_idx]:
            max_len = max(max_len, max(pnce_chunk_cols[c_idx]) + 2)
        if ref_chunk_cols[c_idx]:
            max_len = max(max_len, max(ref_chunk_cols[c_idx]) + 2)
        if mtp_chunk_cols[c_idx]:
            max_len = max(max_len, max(mtp_chunk_cols[c_idx]) + horizon_mtp.horizon + 1)
        max_len = min(max_len, input_ids.size(1))

        mb_ids = input_ids[rs:re, :max_len].to(device, non_blocking=True)
        mb_mask = mb_mask_cpu[:, :max_len].to(device, non_blocking=True)
        mb_lbl = labels[rs:re, :max_len].to(device, non_blocking=True)

        fwd_out = forward_fn(mb_ids, mb_mask)
        if isinstance(fwd_out, tuple):
            if len(fwd_out) == 3:
                mb_logits, mb_hidden, mb_mtp_pack = fwd_out
            else:
                mb_logits, mb_hidden = fwd_out
                mb_mtp_pack = None
        else:
            mb_logits, mb_hidden, mb_mtp_pack = fwd_out, None, None

        if zero_anchor is None:
            zero_anchor = mb_logits[0, 0, 0].float() * 0.0

        if content_loss_mode == "matched":
            if spec.local_rows:
                lr_t = torch.tensor(spec.local_rows, device=mb_logits.device, dtype=torch.long)
                c_t = torch.tensor(spec.cols, device=mb_logits.device, dtype=torch.long)
                v_t = torch.tensor(spec.toks, device=mb_logits.device, dtype=torch.long)
                gathered_chunks.append(mb_logits[lr_t, c_t, v_t].float())
        else:
            if pw_chunk_rows[c_idx]:
                lr_t = torch.tensor(pw_chunk_rows[c_idx], device=mb_logits.device, dtype=torch.long)
                c_t = torch.tensor(pw_chunk_cols[c_idx], device=mb_logits.device, dtype=torch.long)
                v_t = torch.tensor(pw_chunk_toks[c_idx], device=mb_logits.device, dtype=torch.long)
                w_t = torch.tensor(pw_chunk_mults[c_idx], device=mb_logits.device, dtype=torch.float32)
                pos_ce = conditional_non_eos_ce(mb_logits[lr_t, c_t, :], v_t, eos_id)
                mb_pw_sum = (pos_ce * w_t).sum()
                pw_ce_sum_total = mb_pw_sum if pw_ce_sum_total is None else (pw_ce_sum_total + mb_pw_sum)

        if unmatched_ce_weight > 0.0 and unm_chunk_rows[c_idx]:
            lr_t = torch.tensor(unm_chunk_rows[c_idx], device=mb_logits.device, dtype=torch.long)
            c_t = torch.tensor(unm_chunk_cols[c_idx], device=mb_logits.device, dtype=torch.long)
            v_t = torch.tensor(unm_chunk_toks[c_idx], device=mb_logits.device, dtype=torch.long)
            mb_unm_sum = conditional_non_eos_ce(mb_logits[lr_t, c_t, :], v_t, eos_id).sum()
            unm_ce_sum_total = mb_unm_sum if unm_ce_sum_total is None else (unm_ce_sum_total + mb_unm_sum)

        if m3_weight > 0.0 and m3_chunk_rows[c_idx]:
            if mb_hidden is None:
                raise ValueError("forward_fn must return (logits, last_hidden_state) when m3_weight > 0.0")
            tgt_cpu = m3_chunk_targets[c_idx]
            assert tgt_cpu is not None and m3_head is not None
            lr_t = torch.tensor(m3_chunk_rows[c_idx], device=mb_hidden.device, dtype=torch.long)
            c_t = torch.tensor(m3_chunk_cols[c_idx], device=mb_hidden.device, dtype=torch.long)
            h_q = mb_hidden[lr_t, c_t, :].float()
            pred_r = m3_head(h_q).float()
            tgt_r = tgt_cpu.to(device=mb_hidden.device, dtype=torch.float32, non_blocking=True)
            mb_m3_sum = (1.0 - F.cosine_similarity(pred_r, tgt_r, dim=-1, eps=1e-8)).sum()
            m3_sum_total = mb_m3_sum if m3_sum_total is None else (m3_sum_total + mb_m3_sum)
            m3_count_total += int(tgt_r.size(0))

        if unm_mod is not None and pnce_chunk_rows[c_idx]:
            use_off = unm_mode != "pnce_zero"
            upd_ema = unm_mode in ("pnce_ema", "pnce_ema_plus_base_kl", "pnce_ema_plus_ema_kl")
            mb_pnce_sum, mb_pnce_n = unm_mod.compute_pnce_microbatch_loss_sum(
                mb_logits,
                pnce_chunk_rows[c_idx],
                pnce_chunk_cols[c_idx],
                pnce_chunk_toks[c_idx],
                pnce_chunk_prefs[c_idx],
                unm_prefix_bank,
                num_negatives=unm_pnce_k,
                use_marginal_offset=use_off,
                update_ema=upd_ema,
                rng=unm_rng_use,
            )
            unm_pnce_sum_total = mb_pnce_sum if unm_pnce_sum_total is None else (unm_pnce_sum_total + mb_pnce_sum)
            unm_pnce_count_total += mb_pnce_n

        if local_u is not None and ref_chunk_rows[c_idx]:
            mb_kl, confidence = local_u.loss_sum(
                mb_ids, mb_mask, mb_logits, mb_hidden, ref_chunk_rows[c_idx], ref_chunk_cols[c_idx], eos_id
            )
            unm_kl_sum_total = mb_kl if unm_kl_sum_total is None else unm_kl_sum_total + mb_kl
            confidence_sum = confidence if confidence_sum is None else confidence_sum + confidence
            unm_kl_count_total += len(ref_chunk_rows[c_idx])
        elif unm_mod is not None and ref_chunk_rows[c_idx]:
            if unm_ref_forward_fn is None:
                raise ValueError(f"unm_ref_forward_fn is required for unm_mode={unm_mode!r}")
            ref_logits_full = unm_ref_forward_fn(mb_ids, mb_mask)
            lr_t = torch.tensor(ref_chunk_rows[c_idx], device=mb_logits.device, dtype=torch.long)
            c_t = torch.tensor(ref_chunk_cols[c_idx], device=mb_logits.device, dtype=torch.long)
            stu_sub = mb_logits[lr_t, c_t, :]
            ref_sub = ref_logits_full[lr_t, c_t, :]
            if unm_mode == "ent_ce":
                v_t = torch.tensor(ref_chunk_toks[c_idx], device=mb_logits.device, dtype=torch.long)
                mb_ent_sum, mb_ent_n = unm_mod.compute_entropy_gated_ce_sum(
                    stu_sub, ref_sub, v_t, eos_id, conf_threshold=unm_ent_conf
                )
                unm_ent_sum_total = mb_ent_sum if unm_ent_sum_total is None else (unm_ent_sum_total + mb_ent_sum)
                unm_ent_count_total += mb_ent_n
            else:
                r_temp = float(unm_ema_temp) if ("ema_kl" in unm_mode) else 1.0
                mb_kl_sum = unm_mod.compute_non_eos_kl_sum(stu_sub, ref_sub, eos_id, ref_temp=r_temp)
                unm_kl_sum_total = mb_kl_sum if unm_kl_sum_total is None else (unm_kl_sum_total + mb_kl_sum)
                unm_kl_count_total += len(ref_chunk_rows[c_idx])
            del ref_logits_full, stu_sub, ref_sub

        if horizon_mtp is not None and mtp_weight > 0.0 and mtp_chunk_rows[c_idx]:
            if mb_mtp_pack is None:
                raise ValueError("forward_fn must return (logits, last_hidden, mtp_pack) when horizon_mtp is enabled")
            penult_h, meta_args, meta_kwargs = mb_mtp_pack
            mb_mtp_sum = horizon_mtp.loss_sum(
                penult_h,
                meta_args,
                meta_kwargs,
                mtp_chunk_rows[c_idx],
                mtp_chunk_cols[c_idx],
                mtp_chunk_toks[c_idx],
                eos_id,
            )
            mtp_sum_total = mb_mtp_sum if mtp_sum_total is None else (mtp_sum_total + mb_mtp_sum)
            mtp_count_total += len(mtp_chunk_rows[c_idx])

        if stop_weight != 0.0:
            mb_stop_sum, mb_stop_n = binary_stopping_loss_sum(mb_logits, mb_lbl, eos_id)
            stop_sum_total = mb_stop_sum if stop_sum_total is None else (stop_sum_total + mb_stop_sum)
            stop_count_total += mb_stop_n

        del mb_logits, mb_hidden, mb_mtp_pack, fwd_out

    assert zero_anchor is not None
    if content_loss_mode == "matched":
        if gathered_chunks:
            cat_scores = torch.cat(gathered_chunks, dim=0)
            perm_t = torch.tensor(inv_perm, device=cat_scores.device, dtype=torch.long)
            ordered_scores = cat_scores[perm_t]
        else:
            ordered_scores = None
        loss_matched = compute_matched_loss_from_scores(
            ordered_scores,
            plan,
            zero_anchor,
            pair_loss_fn=pair_loss_fn,
            pair_loss_margin=pair_loss_margin,
            pair_loss_scale=pair_loss_scale,
        )
    else:
        if plan.informative_pairs == 0 or pw_ce_sum_total is None:
            const = LOG2 if plan.total_pairs > 0 else 0.0
            loss_matched = zero_anchor * 0.0 + const
        else:
            equal_term = (plan.total_pairs - plan.informative_pairs) * LOG2
            loss_matched = (0.5 * pw_ce_sum_total + equal_term) / float(plan.total_pairs)

    if unmatched_ce_weight > 0.0 and unm_ce_sum_total is not None and plan.positions > 0:
        loss_unmatched_ce = unm_ce_sum_total / float(plan.positions)
    else:
        loss_unmatched_ce = zero_anchor * 0.0

    if m3_weight > 0.0 and m3_sum_total is not None and m3_count_total > 0:
        loss_m3 = m3_sum_total / float(m3_count_total)
    else:
        loss_m3 = zero_anchor * 0.0

    if stop_weight != 0.0 and stop_sum_total is not None and stop_count_total > 0:
        loss_stop = stop_sum_total / float(stop_count_total)
    else:
        loss_stop = zero_anchor * 0.0

    denom_pos = float(max(1, plan.positions))
    loss_unm_pnce = (unm_pnce_sum_total / denom_pos) if (unm_pnce_sum_total is not None) else (zero_anchor * 0.0)
    if balance_terms is not None:
        # Keep the full logical-batch U tensor separate from the detached logs.
        balance_terms["u"] = loss_unm_pnce
        balance_terms["equal_fraction"] = plan.equal_weight / plan.total_weight if plan.total_weight else 0.0
    loss_unm_kl = (unm_kl_sum_total / denom_pos) if (unm_kl_sum_total is not None) else (zero_anchor * 0.0)
    loss_unm_ent = (unm_ent_sum_total / denom_pos) if (unm_ent_sum_total is not None) else (zero_anchor * 0.0)

    if horizon_mtp is not None and mtp_weight > 0.0 and mtp_sum_total is not None and mtp_count_total > 0:
        loss_mtp = mtp_sum_total / float(mtp_count_total)
    else:
        loss_mtp = zero_anchor * 0.0

    is_hybrid_kl = unm_mode.endswith("_plus_base_kl") or unm_mode.endswith("_plus_ema_kl")
    kl_eff_w = float(unm_kl_weight) if is_hybrid_kl else float(unm_weight)

    total_loss = (
        loss_matched
        + float(unmatched_ce_weight) * loss_unmatched_ce
        + float(stop_weight) * loss_stop
        + float(m3_weight) * loss_m3
        + float(mtp_weight) * loss_mtp
        + float(unm_weight) * loss_unm_pnce
        + kl_eff_w * loss_unm_kl
        + float(unm_weight) * loss_unm_ent
    )
    stats: dict[str, Any] = plan.stats_dict()
    stats["stop_positions"] = stop_count_total
    stats["content_loss_mode"] = content_loss_mode
    stats["loss_unmatched_ce"] = float(loss_unmatched_ce.detach().item())
    stats["m3_positions"] = m3_count_total
    stats["loss_m3"] = float(loss_m3.detach().item())
    stats["mtp_positions"] = mtp_count_total
    stats["mtp_collisions"] = mtp_collisions_total
    stats["loss_mtp"] = float(loss_mtp.detach().item())
    stats["unm_mode"] = unm_mode
    stats["unm_pnce_positions"] = unm_pnce_count_total
    stats["unm_pnce_unmatched_positions"] = pnce_unmatched_count
    stats["unm_kl_positions"] = unm_kl_count_total
    stats["unm_ent_positions"] = unm_ent_count_total
    stats["loss_unm_pnce"] = float(loss_unm_pnce.detach().item())
    stats["loss_unm_kl"] = float(loss_unm_kl.detach().item())
    if local_u is not None:
        if unm_kl_count_total != plan.positions - plan.sampled_locations:
            raise RuntimeError("Structural unmatched count does not agree with the pair plan")
        stats["local_confidence_sum"] = float(confidence_sum.item()) if confidence_sum is not None else 0.0
    stats["loss_unm_ent"] = float(loss_unm_ent.detach().item())
    stats["effective_total_covered"] = min(
        plan.positions,
        int(stats.get("covered_positions", 0)) + pnce_unmatched_count + unm_kl_count_total + unm_ent_count_total,
    )
    if unmatched_ce_weight > 0.0:
        assert unmatched_count_check == stats["unmatched_positions"]
    if m3_weight > 0.0:
        assert m3_count_total == m3_eligible_total
    return total_loss, loss_matched, loss_stop, stats


@dataclass
class PromptSwapPlan:
    """Batch-level pairing plan for length-normalized Prompt-Swap contrastive loss."""

    pairs: list[tuple[int, int]]
    prompt_ids: list[list[int]]
    resp_ids: list[list[int]]
    boundary_tokens: list[int]
    skipped_examples: int
    total_examples: int
    max_resp_len: int


def build_prompt_swap_plan(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    *,
    max_resp_len: int = 0,
    require_boundary_match: bool = True,
    rng: Any = None,
) -> PromptSwapPlan:
    """Extract (prompt, response) slices and form boundary-matched pairs across the batch.

    When `require_boundary_match=True` (default), two examples `(i, j)` are only paired if
    their final prompt tokens `prompt_i[-1]` and `prompt_j[-1]` match (ensuring the first
    response token shares an identical predecessor token under 1-gram KGW).
    `max_resp_len == 0` uses the full response (including EOS); `max_resp_len > 0` truncates
    each response to its first `max_resp_len` tokens.
    """
    if input_ids.ndim != 2 or labels.shape != input_ids.shape or attention_mask.shape != input_ids.shape:
        raise ValueError("Expected 2D input_ids, attention_mask, labels with identical [B, T] shape")
    if max_resp_len < 0:
        raise ValueError(f"max_resp_len must be >= 0, got {max_resp_len}")

    rng = rng if rng is not None else random
    bsz = input_ids.size(0)
    x_cpu = input_ids.detach().cpu().tolist()
    m_cpu = attention_mask.detach().cpu().tolist()
    y_cpu = labels.detach().cpu().tolist()

    prompt_ids_list: list[list[int]] = []
    resp_ids_list: list[list[int]] = []
    boundary_tokens: list[int] = []
    groups: dict[int, list[int]] = defaultdict(list)

    for row in range(bsz):
        seq_x = x_cpu[row]
        seq_m = m_cpu[row]
        seq_y = y_cpu[row]
        active_len = sum(1 for v in seq_m if v != 0)
        resp_start = -1
        for t in range(active_len):
            if seq_y[t] != -100:
                resp_start = t
                break
        if resp_start < 1 or resp_start >= active_len:
            prompt_ids_list.append([])
            resp_ids_list.append([])
            boundary_tokens.append(-1)
            continue

        resp_end = resp_start
        while resp_end < active_len and seq_y[resp_end] != -100:
            resp_end += 1

        p_ids = seq_x[:resp_start]
        r_ids = seq_y[resp_start:resp_end]
        if max_resp_len > 0:
            r_ids = r_ids[:max_resp_len]
        if not r_ids:
            prompt_ids_list.append([])
            resp_ids_list.append([])
            boundary_tokens.append(-1)
            continue

        b_tok = int(p_ids[-1])
        prompt_ids_list.append(p_ids)
        resp_ids_list.append(r_ids)
        boundary_tokens.append(b_tok)
        group_key = b_tok if require_boundary_match else 0
        groups[group_key].append(row)

    pairs: list[tuple[int, int]] = []
    for rows in groups.values():
        if len(rows) < 2:
            continue
        shuffled = list(rows)
        rng.shuffle(shuffled)
        for k in range(0, len(shuffled) - 1, 2):
            pairs.append((shuffled[k], shuffled[k + 1]))

    skipped = bsz - 2 * len(pairs)
    return PromptSwapPlan(
        pairs=pairs,
        prompt_ids=prompt_ids_list,
        resp_ids=resp_ids_list,
        boundary_tokens=boundary_tokens,
        skipped_examples=skipped,
        total_examples=bsz,
        max_resp_len=max_resp_len,
    )


def mean_response_logprob_from_logits(
    logits: torch.Tensor,
    prompt_lens: list[int],
    resp_lens: list[int],
    resp_targets: list[list[int]],
) -> list[torch.Tensor]:
    """Compute length-normalized mean log-prob `(1/L) sum_u log p(r_u | q, r_{<u})` per row."""
    out: list[torch.Tensor] = []
    for row, (p_len, r_len, targets) in enumerate(zip(prompt_lens, resp_lens, resp_targets)):
        if r_len <= 0:
            out.append(logits[row, 0, 0].float() * 0.0)
            continue
        # Predicting r[0..r_len-1] uses logits at positions p_len-1 .. p_len+r_len-2.
        pos_logits = logits[row, p_len - 1 : p_len - 1 + r_len, :].float()
        tgt_t = torch.tensor(targets, device=logits.device, dtype=torch.long)
        neg_logp = F.cross_entropy(pos_logits, tgt_t, reduction="mean")
        out.append(-neg_logp)
    return out


def _collate_seq_list(
    seqs: list[list[int]],
    pad_id: int,
    device: str | torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(s) for s in seqs)
    bsz = len(seqs)
    ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    mask = torch.zeros((bsz, max_len), dtype=torch.long)
    for row, s in enumerate(seqs):
        n = len(s)
        ids[row, :n] = torch.tensor(s, dtype=torch.long)
        mask[row, :n] = 1
    return ids.to(device, non_blocking=True), mask.to(device, non_blocking=True)


def _eval_seq_mean_logprobs_chunked(
    forward_fn: Any,
    prompts: list[list[int]],
    resps: list[list[int]],
    pad_id: int,
    micro_batch_size: int,
    device: str | torch.device,
) -> list[torch.Tensor]:
    """Run micro-batched forward passes over `(prompt, resp)` pairs and return scalar mean log-probs."""
    results: list[torch.Tensor] = []
    n = len(prompts)
    for start in range(0, n, micro_batch_size):
        end = min(n, start + micro_batch_size)
        sub_p = prompts[start:end]
        sub_r = resps[start:end]
        seqs = [p + r for p, r in zip(sub_p, sub_r)]
        mb_ids, mb_mask = _collate_seq_list(seqs, pad_id, device)
        mb_logits = forward_fn(mb_ids, mb_mask)
        results.extend(
            mean_response_logprob_from_logits(
                mb_logits,
                [len(p) for p in sub_p],
                [len(r) for r in sub_r],
                sub_r,
            )
        )
        del mb_logits
    return results


def forward_prompt_swap_loss(
    forward_fn: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    pad_id: int,
    *,
    micro_batch_size: int = 2,
    max_resp_len: int = 0,
    beta: float = 1.0,
    require_boundary_match: bool = True,
    rng: Any = None,
    device: str | torch.device = "cpu",
    accumulate_backward: bool = False,
    loss_scale: float = 1.0,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Standalone length-normalized Prompt-Swap contrastive loss.

    For each boundary-matched pair `(i, j)`:
      D_ij = [l_bar(r_i | q_i) - l_bar(r_i | q_j)] + [l_bar(r_j | q_j) - l_bar(r_j | q_i)]
      L_ij = softplus(-beta * D_ij)

    When `accumulate_backward=True`, each pair runs its own forward+backward immediately and
    frees its computation graph before moving to the next pair (constant O(micro_batch_size)
    peak activation memory, bit-exact gradients). Returns detached scalar mean loss in that mode.
    """
    plan = build_prompt_swap_plan(
        input_ids,
        attention_mask,
        labels,
        max_resp_len=max_resp_len,
        require_boundary_match=require_boundary_match,
        rng=rng,
    )
    num_pairs = len(plan.pairs)
    if num_pairs == 0:
        zero = torch.tensor(0.0, device=device, dtype=torch.float32)
        return zero, {
            "swap_pairs": 0,
            "swap_skipped_examples": plan.skipped_examples,
            "swap_total_examples": plan.total_examples,
            "swap_mean_D": 0.0,
            "swap_mean_sigma_neg_D": 0.0,
            "swap_mean_pos_nll": 0.0,
            "swap_mean_neg_nll": 0.0,
            "loss_prompt_swap": 0.0,
        }

    pair_losses: list[torch.Tensor] = []
    d_vals: list[float] = []
    sig_vals: list[float] = []
    pos_nlls: list[float] = []
    neg_nlls: list[float] = []

    for i, j in plan.pairs:
        q_i, r_i = plan.prompt_ids[i], plan.resp_ids[i]
        q_j, r_j = plan.prompt_ids[j], plan.resp_ids[j]
        # Order: (q_i, r_i), (q_j, r_j), (q_j, r_i), (q_i, r_j)
        l_ii, l_jj, l_ji, l_ij = _eval_seq_mean_logprobs_chunked(
            forward_fn,
            [q_i, q_j, q_j, q_i],
            [r_i, r_j, r_i, r_j],
            pad_id,
            micro_batch_size,
            device,
        )
        margin = (l_ii - l_ji) + (l_jj - l_ij)
        loss_pair = F.softplus(-float(beta) * margin)

        d_val = float(margin.detach().item())
        d_vals.append(d_val)
        sig_vals.append(float(torch.sigmoid(torch.tensor(-float(beta) * d_val)).item()))
        pos_nlls.extend((-float(l_ii.detach().item()), -float(l_jj.detach().item())))
        neg_nlls.extend((-float(l_ji.detach().item()), -float(l_ij.detach().item())))

        if accumulate_backward:
            scaled = (float(loss_scale) / float(num_pairs)) * loss_pair
            scaled.backward()
            pair_losses.append(loss_pair.detach())
        else:
            pair_losses.append(loss_pair)

    mean_loss = torch.stack(pair_losses).mean()
    stats = {
        "swap_pairs": num_pairs,
        "swap_skipped_examples": plan.skipped_examples,
        "swap_total_examples": plan.total_examples,
        "swap_mean_D": sum(d_vals) / len(d_vals),
        "swap_mean_sigma_neg_D": sum(sig_vals) / len(sig_vals),
        "swap_mean_pos_nll": sum(pos_nlls) / len(pos_nlls),
        "swap_mean_neg_nll": sum(neg_nlls) / len(neg_nlls),
        "loss_prompt_swap": float(mean_loss.detach().item()),
    }
    return mean_loss, stats


def _forward_and_backward_matched_stop_low_vram(
    forward_fn: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    eos_id: int,
    *,
    micro_batch_size: int = 2,
    stop_weight: float = 1.0,
    num_partners: int = 1,
    include_first_token: bool = True,
    random_control: bool = False,
    prefix_len: int = 1,
    pair_dedupe: str = "none",
    pair_degree_norm: str = "none",
    pair_sinkhorn_iters: int = 5,
    prefix_weights: dict[Any, float] | None = None,
    rb_edge_keep_ratio: float = 1.0,
    pair_loss_fn: str = "logistic",
    pair_loss_margin: float = 1.0,
    pair_loss_scale: float = 1.0,
    rng: Any = None,
    device: str | torch.device = "cpu",
) -> tuple[float, float, float, float, dict[str, Any]]:
    """Exact 2-pass decoupled backward for Matched + Stop (1 micro-batch graph in VRAM at a time).

    Mathematically identical to single-pass `forward_chunked_matched_and_stop_loss(...).backward()`:
      Pass 1 (torch.no_grad): gather detached scalar logits s_k across micro-batches, run
        exact `compute_matched_loss_from_scores(s)` backward ONLY wrt the 1D vector `s` to obtain
        exact upstream score gradients `g_k = dL_matched / ds_k`.
      Pass 2 (per micro-batch): forward ONE micro-batch, form
        `sum_{k in chunk} g_k * s_k + (stop_weight / N_stop) * stop_sum_chunk`,
        and call `.backward()` immediately before freeing the micro-batch graph.
    """
    bsz = input_ids.size(0)
    plan = build_matched_pair_plan(
        labels,
        eos_id,
        input_ids=input_ids,
        attention_mask=attention_mask,
        rng=rng,
        num_partners=num_partners,
        include_first_token=include_first_token,
        random_control=random_control,
        prefix_len=prefix_len,
        pair_dedupe=pair_dedupe,
        pair_degree_norm=pair_degree_norm,
        pair_sinkhorn_iters=pair_sinkhorn_iters,
        prefix_weights=prefix_weights,
        rb_edge_keep_ratio=rb_edge_keep_ratio,
    )
    chunk_specs, inv_perm = prepare_microbatch_gather_plan(plan, bsz, micro_batch_size)
    num_chunks = len(chunk_specs)

    chunk_max_lens: list[int] = []
    chunk_stop_counts: list[int] = []
    for spec in chunk_specs:
        rs, re = spec.r_start, spec.r_end
        mb_mask_cpu = attention_mask[rs:re]
        active_lens = mb_mask_cpu.sum(dim=1)
        max_len = max(2, int(active_lens.max().item()))
        if spec.cols:
            max_len = max(max_len, max(spec.cols) + 2)
        max_len = min(max_len, input_ids.size(1))
        chunk_max_lens.append(max_len)
        if stop_weight != 0.0:
            chunk_stop_counts.append(int((labels[rs:re, 1:max_len] != -100).sum().item()))
        else:
            chunk_stop_counts.append(0)
    total_stop_count = sum(chunk_stop_counts)

    # Pass 1: no_grad scalar logit gather for exact matched loss + upstream dL/ds gradients
    detached_chunks: list[torch.Tensor] = []
    chunk_score_lens: list[int] = []
    with torch.no_grad():
        for c_idx, spec in enumerate(chunk_specs):
            n_s = len(spec.local_rows)
            chunk_score_lens.append(n_s)
            if n_s == 0:
                continue
            rs, re = spec.r_start, spec.r_end
            max_len = chunk_max_lens[c_idx]
            mb_ids = input_ids[rs:re, :max_len].to(device, non_blocking=True)
            mb_mask = attention_mask[rs:re, :max_len].to(device, non_blocking=True)
            fwd_out = forward_fn(mb_ids, mb_mask)
            mb_logits = fwd_out[0] if isinstance(fwd_out, tuple) else fwd_out
            lr_t = torch.tensor(spec.local_rows, device=mb_logits.device, dtype=torch.long)
            c_t = torch.tensor(spec.cols, device=mb_logits.device, dtype=torch.long)
            v_t = torch.tensor(spec.toks, device=mb_logits.device, dtype=torch.long)
            detached_chunks.append(mb_logits[lr_t, c_t, v_t].float().detach())
            del mb_logits, fwd_out

    g_chunks: list[torch.Tensor | None] = [None] * num_chunks
    if detached_chunks:
        cat_scores = torch.cat(detached_chunks, dim=0).detach().requires_grad_(True)
        perm_t = torch.tensor(inv_perm, device=cat_scores.device, dtype=torch.long)
        ordered_scores = cat_scores[perm_t]
        zero_anchor = torch.zeros((), device=cat_scores.device, dtype=torch.float32)
        loss_matched = compute_matched_loss_from_scores(
            ordered_scores,
            plan,
            zero_anchor,
            pair_loss_fn=pair_loss_fn,
            pair_loss_margin=pair_loss_margin,
            pair_loss_scale=pair_loss_scale,
        )
        loss_matched_val = float(loss_matched.detach().item())
        if loss_matched.requires_grad:
            loss_matched.backward()
            assert cat_scores.grad is not None
            g_all = cat_scores.grad.detach()
            offset = 0
            for c_idx, n_s in enumerate(chunk_score_lens):
                if n_s > 0:
                    g_chunks[c_idx] = g_all[offset : offset + n_s]
                    offset += n_s
    else:
        zero_anchor = torch.zeros((), device=device, dtype=torch.float32)
        loss_matched = compute_matched_loss_from_scores(
            None,
            plan,
            zero_anchor,
            pair_loss_fn=pair_loss_fn,
            pair_loss_margin=pair_loss_margin,
            pair_loss_scale=pair_loss_scale,
        )
        loss_matched_val = float(loss_matched.detach().item())

    # Pass 2: per-micro-batch forward + immediate backward (constant O(1) activation VRAM)
    stop_sum_val = 0.0
    stop_count_check = 0
    for c_idx, spec in enumerate(chunk_specs):
        has_matched = (chunk_score_lens[c_idx] > 0) and (g_chunks[c_idx] is not None)
        has_stop = (stop_weight != 0.0) and (chunk_stop_counts[c_idx] > 0) and (total_stop_count > 0)
        if not (has_matched or has_stop):
            continue
        rs, re = spec.r_start, spec.r_end
        max_len = chunk_max_lens[c_idx]
        mb_ids = input_ids[rs:re, :max_len].to(device, non_blocking=True)
        mb_mask = attention_mask[rs:re, :max_len].to(device, non_blocking=True)
        mb_lbl = labels[rs:re, :max_len].to(device, non_blocking=True)
        fwd_out = forward_fn(mb_ids, mb_mask)
        mb_logits = fwd_out[0] if isinstance(fwd_out, tuple) else fwd_out

        mb_surr: torch.Tensor | None = None
        if has_matched:
            lr_t = torch.tensor(spec.local_rows, device=mb_logits.device, dtype=torch.long)
            c_t = torch.tensor(spec.cols, device=mb_logits.device, dtype=torch.long)
            v_t = torch.tensor(spec.toks, device=mb_logits.device, dtype=torch.long)
            s_c = mb_logits[lr_t, c_t, v_t].float()
            g_c = g_chunks[c_idx]
            assert g_c is not None
            mb_surr = (s_c * g_c).sum()

        if has_stop:
            mb_stop_sum, mb_stop_n = binary_stopping_loss_sum(mb_logits, mb_lbl, eos_id)
            stop_sum_val += float(mb_stop_sum.detach().item())
            stop_count_check += mb_stop_n
            stop_term = (float(stop_weight) / float(total_stop_count)) * mb_stop_sum
            mb_surr = stop_term if mb_surr is None else (mb_surr + stop_term)

        if mb_surr is not None and mb_surr.requires_grad:
            mb_surr.backward()
        del mb_logits, fwd_out, mb_surr

    loss_stop_val = (stop_sum_val / float(total_stop_count)) if (stop_weight != 0.0 and total_stop_count > 0) else 0.0
    total_loss_val = loss_matched_val + float(stop_weight) * loss_stop_val

    stats: dict[str, Any] = plan.stats_dict()
    stats.update(
        {
            "stop_positions": stop_count_check if stop_weight != 0.0 else 0,
            "content_loss_mode": "matched",
            "loss_unmatched_ce": 0.0,
            "m3_positions": 0,
            "loss_m3": 0.0,
            "mtp_positions": 0,
            "mtp_collisions": 0,
            "loss_mtp": 0.0,
            "unm_mode": "none",
            "unm_pnce_positions": 0,
            "unm_pnce_unmatched_positions": 0,
            "unm_kl_positions": 0,
            "unm_ent_positions": 0,
            "loss_unm_pnce": 0.0,
            "loss_unm_kl": 0.0,
            "loss_unm_ent": 0.0,
            "effective_total_covered": int(stats.get("covered_positions", 0)),
            "swap_pairs": 0,
            "swap_skipped_examples": 0,
            "swap_total_examples": int(input_ids.size(0)),
            "swap_mean_D": 0.0,
            "swap_mean_sigma_neg_D": 0.0,
            "swap_mean_pos_nll": 0.0,
            "swap_mean_neg_nll": 0.0,
            "loss_prompt_swap": 0.0,
        }
    )
    return total_loss_val, loss_matched_val, loss_stop_val, 0.0, stats


def forward_and_backward_matched_stop_and_prompt_swap(
    forward_fn: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    eos_id: int,
    pad_id: int,
    *,
    micro_batch_size: int = 2,
    stop_weight: float = 1.0,
    num_partners: int = 1,
    include_first_token: bool = True,
    random_control: bool = False,
    content_loss_mode: str = "matched",
    unmatched_ce_weight: float = 0.0,
    m3_weight: float = 0.0,
    m3_head: Any = None,
    m3_e0_centered: torch.Tensor | None = None,
    m3_window: int = 8,
    m3_min_future: int = 4,
    m3_future_skip: int = 1,
    prompt_swap_weight: float = 0.0,
    prompt_swap_max_len: int = 0,
    prompt_swap_beta: float = 1.0,
    prompt_swap_require_boundary: bool = True,
    only_prompt_swap: bool = False,
    prefix_len: int = 1,
    pair_dedupe: str = "none",
    pair_degree_norm: str = "none",
    pair_sinkhorn_iters: int = 5,
    prefix_weights: dict[Any, float] | None = None,
    rb_edge_keep_ratio: float = 1.0,
    pair_loss_fn: str = "logistic",
    pair_loss_margin: float = 1.0,
    pair_loss_scale: float = 1.0,
    unm_mode: str = "none",
    unm_weight: float = 1.0,
    unm_pnce_k: int = 4,
    unm_pnce_scope: str = "unmatched_only",
    unm_kl_weight: float = 0.25,
    unm_ent_conf: float = 0.90,
    unm_ema_temp: float = 1.0,
    unm_prefix_bank: Any = None,
    unm_ref_forward_fn: Any = None,
    unm_rng: Any = None,
    local_u: Any = None,
    horizon_mtp: Any = None,
    mtp_weight: float = 0.0,
    unm_balance: Any = None,
    rng: Any = None,
    swap_rng: Any = None,
    device: str | torch.device = "cpu",
) -> tuple[float, float, float, float, dict[str, Any]]:
    """Exact 2x-forward, low-VRAM forward+backward for Matched + Stop (+ M3 / Prompt-Swap).

    Reuses the positive forward pass `(q_i, r_i)` already performed by Matched+Stop to obtain
    `l_bar(r_i | q_i)` with zero extra positive forwards, then uses the exact chain-rule
    identity:
        d/dtheta softplus(-beta * D_ij) = -beta * sigmoid(-beta * D_ij) * dD_ij/dtheta
    so each swapped pair `[q_j + r_i, q_i + r_j]` runs its own micro-batched forward+backward
    immediately and frees its graph, before adding the exact positive surrogate term
    `-sum_i w_i * l_bar(r_i | q_i)` into the positive backward pass.

    Returns `(total_loss_val, content_loss_val, stop_loss_val, swap_loss_val, stats)`.
    """
    if unm_mode in ("local_ema", "local_consistency") and (only_prompt_swap or prompt_swap_weight > 0.0):
        raise ValueError("Local U cannot be combined with Prompt-Swap")
    if m3_weight > 0.0 and (only_prompt_swap or prompt_swap_weight > 0.0):
        raise ValueError("m3_weight > 0.0 cannot be combined with Prompt-Swap")
    if unm_balance is not None and (
        unm_mode != "pnce_base" or unm_pnce_scope != "unmatched_only"
        or unm_prefix_bank is None or content_loss_mode != "matched"
        or only_prompt_swap or prompt_swap_weight or unmatched_ce_weight or m3_weight
    ):
        raise ValueError("M3 balance requires matched loss and unmatched-only pnce_base without other auxiliary losses")
    if only_prompt_swap:
        if prompt_swap_weight <= 0.0:
            raise ValueError("only_prompt_swap=True requires prompt_swap_weight > 0.0")
        swap_loss, swap_stats = forward_prompt_swap_loss(
            forward_fn,
            input_ids,
            attention_mask,
            labels,
            pad_id,
            micro_batch_size=micro_batch_size,
            max_resp_len=prompt_swap_max_len,
            beta=prompt_swap_beta,
            require_boundary_match=prompt_swap_require_boundary,
            rng=swap_rng if swap_rng is not None else rng,
            device=device,
            accumulate_backward=True,
            loss_scale=prompt_swap_weight,
        )
        # Populate compatible keys for logging/summary
        stats: dict[str, Any] = {
            "positions": 0,
            "covered_positions": 0,
            "unmatched_positions": 0,
            "sampled": 0,
            "total_pairs": 0,
            "informative": 0,
            "different_prefix": 0,
            "stop_positions": 0,
            "content_loss_mode": "only_prompt_swap",
            "loss_unmatched_ce": 0.0,
            "m3_positions": 0,
            "loss_m3": 0.0,
            **swap_stats,
        }
        swap_val = float(swap_loss.item())
        return float(prompt_swap_weight) * swap_val, 0.0, 0.0, swap_val, stats

    if prompt_swap_weight <= 0.0:
        if (
            unm_balance is None
            and content_loss_mode == "matched"
            and unmatched_ce_weight == 0.0
            and m3_weight == 0.0
            and mtp_weight == 0.0
            and unm_mode == "none"
            and micro_batch_size < input_ids.size(0)
        ):
            return _forward_and_backward_matched_stop_low_vram(
                forward_fn,
                input_ids,
                attention_mask,
                labels,
                eos_id,
                micro_batch_size=micro_batch_size,
                stop_weight=stop_weight,
                num_partners=num_partners,
                include_first_token=include_first_token,
                random_control=random_control,
                prefix_len=prefix_len,
                pair_dedupe=pair_dedupe,
                pair_degree_norm=pair_degree_norm,
                pair_sinkhorn_iters=pair_sinkhorn_iters,
                prefix_weights=prefix_weights,
                rb_edge_keep_ratio=rb_edge_keep_ratio,
                pair_loss_fn=pair_loss_fn,
                pair_loss_margin=pair_loss_margin,
                pair_loss_scale=pair_loss_scale,
                rng=rng,
                device=device,
            )
        balance_terms = {} if unm_balance is not None else None
        total_loss, loss_matched, loss_stop, stats = forward_chunked_matched_and_stop_loss(
            forward_fn,
            input_ids,
            attention_mask,
            labels,
            eos_id,
            micro_batch_size=micro_batch_size,
            stop_weight=stop_weight,
            num_partners=num_partners,
            include_first_token=include_first_token,
            random_control=random_control,
            content_loss_mode=content_loss_mode,
            unmatched_ce_weight=unmatched_ce_weight,
            m3_weight=m3_weight,
            m3_head=m3_head,
            m3_e0_centered=m3_e0_centered,
            m3_window=m3_window,
            m3_min_future=m3_min_future,
            m3_future_skip=m3_future_skip,
            prefix_len=prefix_len,
            pair_dedupe=pair_dedupe,
            pair_degree_norm=pair_degree_norm,
            pair_sinkhorn_iters=pair_sinkhorn_iters,
            prefix_weights=prefix_weights,
            rb_edge_keep_ratio=rb_edge_keep_ratio,
            pair_loss_fn=pair_loss_fn,
            pair_loss_margin=pair_loss_margin,
            pair_loss_scale=pair_loss_scale,
            unm_mode=unm_mode,
            unm_weight=unm_weight,
            unm_pnce_k=unm_pnce_k,
            unm_pnce_scope=unm_pnce_scope,
            unm_kl_weight=unm_kl_weight,
            unm_ent_conf=unm_ent_conf,
            unm_ema_temp=unm_ema_temp,
            unm_prefix_bank=unm_prefix_bank,
            unm_ref_forward_fn=unm_ref_forward_fn,
            unm_rng=unm_rng,
            local_u=local_u,
            horizon_mtp=horizon_mtp,
            mtp_weight=mtp_weight,
            balance_terms=balance_terms,
            rng=rng,
            device=device,
        )
        if balance_terms is None:
            total_loss.backward()
        else:
            total_loss = unm_balance.backward(
                loss_matched, balance_terms["u"], float(stop_weight) * loss_stop,
                balance_terms["equal_fraction"], stats,
            )
        stats.update(
            {
                "swap_pairs": 0,
                "swap_skipped_examples": 0,
                "swap_total_examples": int(input_ids.size(0)),
                "swap_mean_D": 0.0,
                "swap_mean_sigma_neg_D": 0.0,
                "swap_mean_pos_nll": 0.0,
                "swap_mean_neg_nll": 0.0,
                "loss_prompt_swap": 0.0,
            }
        )
        return (
            float(total_loss.detach().item()),
            float(loss_matched.detach().item()),
            float(loss_stop.detach().item()),
            0.0,
            stats,
        )

    # Combined mode: Matched + Stop + Prompt-Swap with shared positive forward (exact 2x forward).
    if content_loss_mode not in ("matched", "pair_weighted_ce"):
        raise ValueError(f"Unsupported content_loss_mode={content_loss_mode!r}")
    if unmatched_ce_weight < 0.0:
        raise ValueError(f"unmatched_ce_weight must be >= 0.0, got {unmatched_ce_weight}")
    if content_loss_mode == "pair_weighted_ce" and unmatched_ce_weight != 0.0:
        raise ValueError("unmatched_ce_weight cannot be combined with content_loss_mode='pair_weighted_ce'")

    bsz = input_ids.size(0)
    plan = build_matched_pair_plan(
        labels,
        eos_id,
        input_ids=input_ids,
        attention_mask=attention_mask,
        rng=rng,
        num_partners=num_partners,
        include_first_token=include_first_token,
        random_control=random_control,
        prefix_len=prefix_len,
    )
    swap_plan = build_prompt_swap_plan(
        input_ids,
        attention_mask,
        labels,
        max_resp_len=prompt_swap_max_len,
        require_boundary_match=prompt_swap_require_boundary,
        rng=swap_rng if swap_rng is not None else rng,
    )
    chunk_specs, inv_perm = prepare_microbatch_gather_plan(plan, bsz, micro_batch_size)
    num_chunks = len(chunk_specs)

    pw_chunk_rows: list[list[int]] = [[] for _ in range(num_chunks)]
    pw_chunk_cols: list[list[int]] = [[] for _ in range(num_chunks)]
    pw_chunk_toks: list[list[int]] = [[] for _ in range(num_chunks)]
    pw_chunk_mults: list[list[float]] = [[] for _ in range(num_chunks)]
    if content_loss_mode == "pair_weighted_ce" and plan.informative_pairs > 0:
        endpoint_counts = Counter(zip(plan.rows[::2], plan.cols[::2], plan.toks[::2]))
        for (r, col, tok), mult in endpoint_counts.items():
            c = r // micro_batch_size
            pw_chunk_rows[c].append(r - chunk_specs[c].r_start)
            pw_chunk_cols[c].append(col)
            pw_chunk_toks[c].append(tok)
            pw_chunk_mults[c].append(float(mult))

    unm_chunk_rows: list[list[int]] = [[] for _ in range(num_chunks)]
    unm_chunk_cols: list[list[int]] = [[] for _ in range(num_chunks)]
    unm_chunk_toks: list[list[int]] = [[] for _ in range(num_chunks)]
    unmatched_count_check = 0
    if unmatched_ce_weight > 0.0 and plan.positions > 0:
        covered_set = plan.covered_position_set()
        for r, col, tok in zip(plan.eligible_rows, plan.eligible_cols, plan.eligible_targets):
            if (r, col) not in covered_set:
                c = r // micro_batch_size
                unm_chunk_rows[c].append(r - chunk_specs[c].r_start)
                unm_chunk_cols[c].append(col)
                unm_chunk_toks[c].append(tok)
                unmatched_count_check += 1

    active_swap_rows = {row for pair in swap_plan.pairs for row in pair}

    gathered_chunks: list[torch.Tensor] = []
    pw_ce_sum_total: torch.Tensor | None = None
    unm_ce_sum_total: torch.Tensor | None = None
    stop_sum_total: torch.Tensor | None = None
    stop_count_total = 0
    zero_anchor: torch.Tensor | None = None
    pos_ell: dict[int, torch.Tensor] = {}

    # Pass 1: Positive forward pass (shared by Matched, Stop, Unmatched CE, and Prompt-Swap positive terms)
    for c_idx, spec in enumerate(chunk_specs):
        rs, re = spec.r_start, spec.r_end
        mb_mask_cpu = attention_mask[rs:re]
        active_lens = mb_mask_cpu.sum(dim=1)
        max_len = max(2, int(active_lens.max().item()))
        if spec.cols:
            max_len = max(max_len, max(spec.cols) + 2)
        if pw_chunk_cols[c_idx]:
            max_len = max(max_len, max(pw_chunk_cols[c_idx]) + 2)
        if unm_chunk_cols[c_idx]:
            max_len = max(max_len, max(unm_chunk_cols[c_idx]) + 2)
        max_len = min(max_len, input_ids.size(1))

        mb_ids = input_ids[rs:re, :max_len].to(device, non_blocking=True)
        mb_mask = mb_mask_cpu[:, :max_len].to(device, non_blocking=True)
        mb_lbl = labels[rs:re, :max_len].to(device, non_blocking=True)

        mb_logits = forward_fn(mb_ids, mb_mask)
        if zero_anchor is None:
            zero_anchor = mb_logits[0, 0, 0].float() * 0.0

        if content_loss_mode == "matched":
            if spec.local_rows:
                lr_t = torch.tensor(spec.local_rows, device=mb_logits.device, dtype=torch.long)
                c_t = torch.tensor(spec.cols, device=mb_logits.device, dtype=torch.long)
                v_t = torch.tensor(spec.toks, device=mb_logits.device, dtype=torch.long)
                gathered_chunks.append(mb_logits[lr_t, c_t, v_t].float())
        else:
            if pw_chunk_rows[c_idx]:
                lr_t = torch.tensor(pw_chunk_rows[c_idx], device=mb_logits.device, dtype=torch.long)
                c_t = torch.tensor(pw_chunk_cols[c_idx], device=mb_logits.device, dtype=torch.long)
                v_t = torch.tensor(pw_chunk_toks[c_idx], device=mb_logits.device, dtype=torch.long)
                w_t = torch.tensor(pw_chunk_mults[c_idx], device=mb_logits.device, dtype=torch.float32)
                pos_ce = conditional_non_eos_ce(mb_logits[lr_t, c_t, :], v_t, eos_id)
                mb_pw_sum = (pos_ce * w_t).sum()
                pw_ce_sum_total = mb_pw_sum if pw_ce_sum_total is None else (pw_ce_sum_total + mb_pw_sum)

        if unmatched_ce_weight > 0.0 and unm_chunk_rows[c_idx]:
            lr_t = torch.tensor(unm_chunk_rows[c_idx], device=mb_logits.device, dtype=torch.long)
            c_t = torch.tensor(unm_chunk_cols[c_idx], device=mb_logits.device, dtype=torch.long)
            v_t = torch.tensor(unm_chunk_toks[c_idx], device=mb_logits.device, dtype=torch.long)
            mb_unm_sum = conditional_non_eos_ce(mb_logits[lr_t, c_t, :], v_t, eos_id).sum()
            unm_ce_sum_total = mb_unm_sum if unm_ce_sum_total is None else (unm_ce_sum_total + mb_unm_sum)

        if stop_weight != 0.0:
            mb_stop_sum, mb_stop_n = binary_stopping_loss_sum(mb_logits, mb_lbl, eos_id)
            stop_sum_total = mb_stop_sum if stop_sum_total is None else (stop_sum_total + mb_stop_sum)
            stop_count_total += mb_stop_n

        # Reuse positive forward logits to compute mean response log-prob for Prompt-Swap pairs.
        for local_r, global_r in enumerate(range(rs, re)):
            if global_r in active_swap_rows:
                p_len = len(swap_plan.prompt_ids[global_r])
                r_ids = swap_plan.resp_ids[global_r]
                pos_logits = mb_logits[local_r, p_len - 1 : p_len - 1 + len(r_ids), :].float()
                tgt_t = torch.tensor(r_ids, device=mb_logits.device, dtype=torch.long)
                pos_ell[global_r] = -F.cross_entropy(pos_logits, tgt_t, reduction="mean")

        del mb_logits

    assert zero_anchor is not None
    if content_loss_mode == "matched":
        if gathered_chunks:
            cat_scores = torch.cat(gathered_chunks, dim=0)
            perm_t = torch.tensor(inv_perm, device=cat_scores.device, dtype=torch.long)
            ordered_scores = cat_scores[perm_t]
        else:
            ordered_scores = None
        loss_matched = compute_matched_loss_from_scores(
            ordered_scores,
            plan,
            zero_anchor,
            pair_loss_fn=pair_loss_fn,
            pair_loss_margin=pair_loss_margin,
            pair_loss_scale=pair_loss_scale,
        )
    else:
        if plan.informative_pairs == 0 or pw_ce_sum_total is None:
            const = LOG2 if plan.total_pairs > 0 else 0.0
            loss_matched = zero_anchor * 0.0 + const
        else:
            equal_term = (plan.total_pairs - plan.informative_pairs) * LOG2
            loss_matched = (0.5 * pw_ce_sum_total + equal_term) / float(plan.total_pairs)

    if unmatched_ce_weight > 0.0 and unm_ce_sum_total is not None and plan.positions > 0:
        loss_unmatched_ce = unm_ce_sum_total / float(plan.positions)
    else:
        loss_unmatched_ce = zero_anchor * 0.0

    if stop_weight != 0.0 and stop_sum_total is not None and stop_count_total > 0:
        loss_stop = stop_sum_total / float(stop_count_total)
    else:
        loss_stop = zero_anchor * 0.0

    base_loss = (
        loss_matched
        + float(unmatched_ce_weight) * loss_unmatched_ce
        + float(stop_weight) * loss_stop
    )

    # Pass 2: Swapped pairs (q_j, r_i) and (q_i, r_j), one pair at a time, immediate backward on swapped graph.
    num_swap_pairs = len(swap_plan.pairs)
    swap_loss_vals: list[float] = []
    d_vals: list[float] = []
    sig_vals: list[float] = []
    pos_nlls: list[float] = []
    neg_nlls: list[float] = []
    pos_swap_surrogate = zero_anchor * 0.0

    if num_swap_pairs > 0:
        beta_f = float(prompt_swap_beta)
        scale = float(prompt_swap_weight) / float(num_swap_pairs)
        for i, j in swap_plan.pairs:
            q_i, r_i = swap_plan.prompt_ids[i], swap_plan.resp_ids[i]
            q_j, r_j = swap_plan.prompt_ids[j], swap_plan.resp_ids[j]

            l_ji, l_ij = _eval_seq_mean_logprobs_chunked(
                forward_fn,
                [q_j, q_i],
                [r_i, r_j],
                pad_id,
                micro_batch_size,
                device,
            )
            l_ii_val = float(pos_ell[i].detach().item())
            l_jj_val = float(pos_ell[j].detach().item())
            l_ji_val = float(l_ji.detach().item())
            l_ij_val = float(l_ij.detach().item())

            d_val = (l_ii_val - l_ji_val) + (l_jj_val - l_ij_val)
            d_t = torch.tensor(d_val, dtype=torch.float64)
            loss_val = float(F.softplus(-beta_f * d_t).item())
            sig_val = float(torch.sigmoid(-beta_f * d_t).item())

            swap_loss_vals.append(loss_val)
            d_vals.append(d_val)
            sig_vals.append(sig_val)
            pos_nlls.extend((-l_ii_val, -l_jj_val))
            neg_nlls.extend((-l_ji_val, -l_ij_val))

            # Exact chain-rule coefficient w_ij = scale * beta * sigmoid(-beta * D_ij)
            w_ij = scale * beta_f * sig_val
            # Backward on swapped sequences immediately and release their activation graph.
            (w_ij * (l_ji + l_ij)).backward()
            # Accumulate exact negative gradient weight on positive terms (differentiated in Pass 1 backward).
            pos_swap_surrogate = pos_swap_surrogate - w_ij * (pos_ell[i] + pos_ell[j])

    (base_loss + pos_swap_surrogate).backward()

    swap_loss_mean = sum(swap_loss_vals) / len(swap_loss_vals) if swap_loss_vals else 0.0
    base_loss_val = float(base_loss.detach().item())
    total_loss_val = base_loss_val + float(prompt_swap_weight) * swap_loss_mean

    stats = plan.stats_dict()
    stats["stop_positions"] = stop_count_total
    stats["content_loss_mode"] = content_loss_mode
    stats["loss_unmatched_ce"] = float(loss_unmatched_ce.detach().item())
    stats["swap_pairs"] = num_swap_pairs
    stats["swap_skipped_examples"] = swap_plan.skipped_examples
    stats["swap_total_examples"] = swap_plan.total_examples
    stats["swap_mean_D"] = sum(d_vals) / len(d_vals) if d_vals else 0.0
    stats["swap_mean_sigma_neg_D"] = sum(sig_vals) / len(sig_vals) if sig_vals else 0.0
    stats["swap_mean_pos_nll"] = sum(pos_nlls) / len(pos_nlls) if pos_nlls else 0.0
    stats["swap_mean_neg_nll"] = sum(neg_nlls) / len(neg_nlls) if neg_nlls else 0.0
    stats["loss_prompt_swap"] = swap_loss_mean
    if unmatched_ce_weight > 0.0:
        assert unmatched_count_check == stats["unmatched_positions"]

    return (
        total_loss_val,
        float(loss_matched.detach().item()),
        float(loss_stop.detach().item()),
        swap_loss_mean,
        stats,
    )


def _self_test() -> None:
    """Comprehensive CPU checks for watermark invariance and micro-batch equivalence."""
    torch.manual_seed(7)

    # 1. Exact backwards compatibility with icml2027/matched_distillation.py (include_first_token=False)
    y = torch.tensor([[-100, 2, 3, 2, 5, 9, -100], [-100, -100, 2, 4, 2, 7, 9]])
    x = torch.randn(2, 7, 10, dtype=torch.float64, requires_grad=True)
    bias = torch.randn(10, 10, dtype=torch.float64, requires_grad=True)
    shifted = x + bias[y.clamp_min(0)]
    plain, st = matched_loss(x, y, 9, rng=random.Random(42), include_first_token=False)
    test, _ = matched_loss(shifted, y, 9, rng=random.Random(42), include_first_token=False)
    assert st["positions"] == 6 and st["sampled"] == 4 and st["informative"] == 4 and st["different_prefix"] == 0
    gx, gb = torch.autograd.grad(test, (x, bias))
    torch.testing.assert_close(test, plain)
    torch.testing.assert_close(gx, torch.autograd.grad(plain, x)[0])
    torch.testing.assert_close(gb, torch.zeros_like(gb))

    # 2. Prompt-boundary first-token invariance + multi-partner invariance (include_first_token=True)
    inp = torch.tensor(
        [
            [5, 8, 2, 3, 2, 5, 9, 9, 9],
            [6, 8, 4, 2, 4, 7, 9, 9, 9],
            [1, 8, 3, 2, 6, 9, 9, 9, 9],
            [4, 8, 5, 3, 7, 2, 8, 9, 9],
        ]
    )
    mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1, 0],
        ]
    )
    lbl = torch.tensor(
        [
            [-100, -100, 2, 3, 2, 5, 9, -100, -100],
            [-100, -100, 4, 2, 4, 7, 9, -100, -100],
            [-100, -100, 3, 2, 6, 9, -100, -100, -100],
            [-100, -100, 5, 3, 7, 2, 8, 9, -100],
        ]
    )
    logits2 = torch.randn(4, 9, 11, dtype=torch.float64, requires_grad=True)
    bias2 = torch.randn(11, 11, dtype=torch.float64, requires_grad=True)
    shifted2 = logits2 + bias2[inp]
    l2_plain, st2 = matched_loss(
        logits2,
        lbl,
        9,
        input_ids=inp,
        attention_mask=mask,
        rng=random.Random(123),
        num_partners=3,
        include_first_token=True,
    )
    l2_shift, _ = matched_loss(
        shifted2,
        lbl,
        9,
        input_ids=inp,
        attention_mask=mask,
        rng=random.Random(123),
        num_partners=3,
        include_first_token=True,
    )
    gx2, gb2 = torch.autograd.grad(l2_shift, (logits2, bias2))
    torch.testing.assert_close(l2_plain, l2_shift)
    torch.testing.assert_close(gx2, torch.autograd.grad(l2_plain, logits2)[0])
    torch.testing.assert_close(gb2, torch.zeros_like(gb2))
    # First response token is predicted at index 1 (prompt ends at index 1 with token 8)
    assert gx2[:, 1, :].norm().item() > 0.0, "Expected nonzero gradient on first response token"

    # 3. Shuffled random_control breaks invariance as expected
    ctrl_loss, ctrl_st = matched_loss(
        logits2 + bias2[inp],
        lbl,
        9,
        input_ids=inp,
        attention_mask=mask,
        rng=random.Random(123),
        num_partners=3,
        include_first_token=True,
        random_control=True,
    )
    assert ctrl_st["different_prefix"] > 0
    assert torch.autograd.grad(ctrl_loss, bias2)[0].norm().item() > 0.0

    # 4. Exact equivalence between full-batch forward (mB=4) and chunked micro-batch forward (mB=1 & mB=2)
    embed = torch.nn.Embedding(11, 16, dtype=torch.float64)
    head = torch.nn.Linear(16, 11, bias=True, dtype=torch.float64)

    def run_with_mb(mb_size: int):
        embed.zero_grad(set_to_none=True)
        head.zero_grad(set_to_none=True)

        def fwd(ids_chunk: torch.Tensor, mask_chunk: torch.Tensor) -> torch.Tensor:
            # Causal toy mixer (cumulative masked mean) + linear head to test inter-position gradients
            h = embed(ids_chunk) * mask_chunk.unsqueeze(-1).to(torch.float64)
            csum = torch.cumsum(h, dim=1)
            denom = torch.arange(1, h.size(1) + 1, dtype=torch.float64, device=h.device).view(1, -1, 1)
            return head(csum / denom)

        tot, lm, ls, stats = forward_chunked_matched_and_stop_loss(
            fwd,
            inp,
            mask,
            lbl,
            9,
            micro_batch_size=mb_size,
            stop_weight=1.0,
            num_partners=2,
            include_first_token=True,
            rng=random.Random(999),
        )
        tot.backward()
        grads = [p.grad.detach().clone() for p in (*embed.parameters(), *head.parameters())]
        return tot.detach(), lm.detach(), ls.detach(), stats, grads

    tot4, lm4, ls4, st4, g4 = run_with_mb(4)
    tot2, lm2, ls2, st2_mb, g2 = run_with_mb(2)
    tot1, lm1, ls1, st1_mb, g1 = run_with_mb(1)
    assert st4 == st2_mb == st1_mb
    # Loss accumulators cast logits to float32 as in real training, so chunk sums agree to fp32 machine eps (~1e-7)
    torch.testing.assert_close(tot4, tot2, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(tot4, tot1, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(lm4, lm2, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(ls4, ls2, rtol=1e-6, atol=1e-6)
    for ga, gb_param, gc_param in zip(g4, g2, g1):
        torch.testing.assert_close(ga, gb_param, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(ga, gc_param, rtol=1e-6, atol=1e-6)

    # 5. PrefixBatchSampler (Module 2): exact permutation conservation + rare-prefix regrouping
    from types import SimpleNamespace

    # 8 examples: (0,4), (1,5), (2,6), (3,7) share distinct rare prefixes 10, 11, 12, 13
    toy_ds = [
        SimpleNamespace(cond_input_ids=[8, 10 + (i % 4), 20 + i, 9], response_len=3)
        for i in range(8)
    ]
    g_sam = torch.Generator().manual_seed(7)
    pbs = PrefixBatchSampler(toy_ds, batch_size=2, pool_size=8, generator=g_sam, eos_id=9, include_first_token=True)
    grouped_batches = list(pbs)
    assert len(grouped_batches) == 4 and all(len(b) == 2 for b in grouped_batches)
    flat_ids = [idx for b in grouped_batches for idx in b]
    assert sorted(flat_ids) == list(range(8)), "PrefixBatchSampler must be a lossless permutation"
    # Every pair sharing a rare prefix should now land in the same batch
    rare_shared = sum(
        1 for b in grouped_batches if (toy_ds[b[0]].cond_input_ids[1] == toy_ds[b[1]].cond_input_ids[1])
    )
    assert rare_shared == 4, f"Expected all 4 rare-prefix pairs grouped together, got {rare_shared}"

    # 6. Chain-rule exact identity: conditional_non_eos_ce + stop_bce == full-vocab CE
    toy_logits = torch.randn(12, 11, dtype=torch.float32)
    toy_targets = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 2, 5], dtype=torch.long)  # all != eos_id(9)
    full_ce = F.cross_entropy(toy_logits, toy_targets, reduction="none")
    cond_ce = conditional_non_eos_ce(toy_logits, toy_targets, eos_id=9)
    eta_toy = toy_logits[:, 9] - _logsumexp_non_eos(toy_logits, eos_id=9)
    stop_bce = F.binary_cross_entropy_with_logits(eta_toy, torch.zeros_like(eta_toy), reduction="none")
    torch.testing.assert_close(cond_ce + stop_bce, full_ce, rtol=1e-6, atol=1e-6)

    # 7. Pair-Weighted Masked SFT (`pair_weighted_ce`) & M1 + Unmatched CE (`unmatched_ce_weight=1.0`)
    #    Verify exact formula match and mB=4 vs mB=2 vs mB=1 equivalence.
    def run_ablation_with_mb(mb_size: int, content_mode: str, unm_w: float):
        embed.zero_grad(set_to_none=True)
        head.zero_grad(set_to_none=True)

        def fwd(ids_chunk: torch.Tensor, mask_chunk: torch.Tensor) -> torch.Tensor:
            h = embed(ids_chunk) * mask_chunk.unsqueeze(-1).to(torch.float64)
            csum = torch.cumsum(h, dim=1)
            denom = torch.arange(1, h.size(1) + 1, dtype=torch.float64, device=h.device).view(1, -1, 1)
            return head(csum / denom)

        tot, lc, ls, st = forward_chunked_matched_and_stop_loss(
            fwd,
            inp,
            mask,
            lbl,
            9,
            micro_batch_size=mb_size,
            stop_weight=1.0,
            num_partners=2,
            include_first_token=True,
            content_loss_mode=content_mode,
            unmatched_ce_weight=unm_w,
            rng=random.Random(999),
        )
        tot.backward()
        grads = [p.grad.detach().clone() for p in (*embed.parameters(), *head.parameters())]
        return tot.detach(), lc.detach(), ls.detach(), st, grads

    # 7a. Pair-Weighted Masked SFT: exact match vs explicit pair-by-pair loop + mB equivalence
    pw_tot4, pw_lc4, pw_ls4, pw_st4, pw_g4 = run_ablation_with_mb(4, "pair_weighted_ce", 0.0)
    pw_tot2, pw_lc2, pw_ls2, pw_st2, pw_g2 = run_ablation_with_mb(2, "pair_weighted_ce", 0.0)
    pw_tot1, pw_lc1, pw_ls1, pw_st1, pw_g1 = run_ablation_with_mb(1, "pair_weighted_ce", 0.0)
    assert pw_st4["covered_positions"] == st4["covered_positions"]
    assert pw_st4["total_pairs"] == st4["total_pairs"] and pw_st4["informative"] == st4["informative"]
    torch.testing.assert_close(pw_tot4, pw_tot2, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(pw_tot4, pw_tot1, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(pw_lc4, pw_lc2, rtol=1e-6, atol=1e-6)
    for ga, gb_param, gc_param in zip(pw_g4, pw_g2, pw_g1):
        torch.testing.assert_close(ga, gb_param, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(ga, gc_param, rtol=1e-6, atol=1e-6)

    # Explicit pair-by-pair reference for pair_weighted_ce
    with torch.no_grad():
        h_full = embed(inp) * mask.unsqueeze(-1).to(torch.float64)
        denom_full = torch.arange(1, h_full.size(1) + 1, dtype=torch.float64).view(1, -1, 1)
        full_logits = head(torch.cumsum(h_full, dim=1) / denom_full).float()
        ref_plan = build_matched_pair_plan(
            lbl, 9, input_ids=inp, attention_mask=mask, rng=random.Random(999),
            num_partners=2, include_first_token=True,
        )
        pair_ce_sum = 0.0
        for k in range(ref_plan.informative_pairs):
            ri, ci, ai = ref_plan.rows[4 * k], ref_plan.cols[4 * k], ref_plan.toks[4 * k]
            rj, cj, bj = ref_plan.rows[4 * k + 2], ref_plan.cols[4 * k + 2], ref_plan.toks[4 * k + 2]
            ce_i = conditional_non_eos_ce(full_logits[ri, ci].unsqueeze(0), torch.tensor([ai]), 9).item()
            ce_j = conditional_non_eos_ce(full_logits[rj, cj].unsqueeze(0), torch.tensor([bj]), 9).item()
            pair_ce_sum += 0.5 * (ce_i + ce_j)
        ref_pw_lc = (pair_ce_sum + (ref_plan.total_pairs - ref_plan.informative_pairs) * LOG2) / ref_plan.total_pairs
        assert abs(float(pw_lc4.item()) - ref_pw_lc) < 1e-6

    # Confirm Pair-Weighted Masked SFT responds to additive prefix bias (unlike Matched Loss where gb == 0)
    bias_pw = torch.randn(11, 11, dtype=torch.float64, requires_grad=True)
    logits_pw_base = torch.randn(4, 9, 11, dtype=torch.float64)
    pw_shift_tot, _, _, _ = forward_chunked_matched_and_stop_loss(
        lambda ids_c, _m: (logits_pw_base[: ids_c.size(0), : ids_c.size(1)] + bias_pw[ids_c]),
        inp,
        mask,
        lbl,
        9,
        micro_batch_size=4,
        stop_weight=0.0,
        num_partners=2,
        include_first_token=True,
        content_loss_mode="pair_weighted_ce",
        rng=random.Random(999),
    )
    gb_pw = torch.autograd.grad(pw_shift_tot, bias_pw)[0]
    assert gb_pw.norm().item() > 0.0, "Expected nonzero bias gradient for pair_weighted_ce"

    # 7b. M1 + Unmatched CE: exact partition + exact formula match + mB equivalence
    unm_tot4, unm_lc4, unm_ls4, unm_st4, unm_g4 = run_ablation_with_mb(4, "matched", 1.0)
    unm_tot2, unm_lc2, unm_ls2, unm_st2, unm_g2 = run_ablation_with_mb(2, "matched", 1.0)
    unm_tot1, unm_lc1, unm_ls1, unm_st1, unm_g1 = run_ablation_with_mb(1, "matched", 1.0)
    assert unm_st4["covered_positions"] + unm_st4["unmatched_positions"] == unm_st4["positions"]
    assert unm_st4["unmatched_positions"] > 0, "Expected at least one uncovered position in toy fixture"
    torch.testing.assert_close(unm_lc4, lm4, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(unm_tot4, unm_tot2, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(unm_tot4, unm_tot1, rtol=1e-6, atol=1e-6)
    for ga, gb_param, gc_param in zip(unm_g4, unm_g2, unm_g1):
        torch.testing.assert_close(ga, gb_param, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(ga, gc_param, rtol=1e-6, atol=1e-6)

    with torch.no_grad():
        cov_set = ref_plan.covered_position_set()
        unm_sum = 0.0
        for r, c, y_tok in zip(ref_plan.eligible_rows, ref_plan.eligible_cols, ref_plan.eligible_targets):
            if (r, c) not in cov_set:
                unm_sum += conditional_non_eos_ce(full_logits[r, c].unsqueeze(0), torch.tensor([y_tok]), 9).item()
        ref_unm_loss = unm_sum / float(ref_plan.positions)
        assert abs(unm_st4["loss_unmatched_ce"] - ref_unm_loss) < 1e-6
        assert abs(float(unm_tot4.item()) - (float(lm4.item()) + ref_unm_loss + float(ls4.item()))) < 1e-6

    # 8. Prompt-Swap tests:
    #    8a. L=1 exact equivalence to logit cross-difference & exact zero additive-bias gradient (gb == 0).
    ps_bias = torch.randn(11, 11, dtype=torch.float64, requires_grad=True)

    def fwd_ps_plain(ids_c: torch.Tensor, mask_c: torch.Tensor) -> torch.Tensor:
        h = embed(ids_c) * mask_c.unsqueeze(-1).to(torch.float64)
        csum = torch.cumsum(h, dim=1)
        denom = torch.arange(1, h.size(1) + 1, dtype=torch.float64, device=h.device).view(1, -1, 1)
        return head(csum / denom)

    def fwd_ps_biased(ids_c: torch.Tensor, mask_c: torch.Tensor) -> torch.Tensor:
        return fwd_ps_plain(ids_c, mask_c) + ps_bias[ids_c]

    ps_l1_plain, ps_st1 = forward_prompt_swap_loss(
        fwd_ps_plain, inp, mask, lbl, pad_id=9, micro_batch_size=2, max_resp_len=1, beta=1.0, rng=random.Random(321)
    )
    ps_l1_bias, _ = forward_prompt_swap_loss(
        fwd_ps_biased, inp, mask, lbl, pad_id=9, micro_batch_size=2, max_resp_len=1, beta=1.0, rng=random.Random(321)
    )
    assert ps_st1["swap_pairs"] == 2 and ps_st1["swap_skipped_examples"] == 0
    gb_ps_l1 = torch.autograd.grad(ps_l1_bias, ps_bias)[0]
    torch.testing.assert_close(ps_l1_plain, ps_l1_bias, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(gb_ps_l1, torch.zeros_like(gb_ps_l1), rtol=1e-6, atol=1e-6)

    #    8b. Boundary mismatch skips mismatched prompt cleanly (row 3 ends with token 7 instead of 8).
    inp_mis = inp.clone()
    inp_mis[3, 1] = 7
    ps_plan_mis = build_prompt_swap_plan(inp_mis, mask, lbl, max_resp_len=0, require_boundary_match=True, rng=random.Random(11))
    assert len(ps_plan_mis.pairs) == 1 and ps_plan_mis.skipped_examples == 2
    for pa, pb in ps_plan_mis.pairs:
        assert ps_plan_mis.boundary_tokens[pa] == ps_plan_mis.boundary_tokens[pb] == 8

    #    8c. Exact gradient equivalence: naive combined (matched+stop + lam*swap).backward()
    #        vs 2x-forward low-VRAM forward_and_backward_matched_stop_and_prompt_swap (mB=4, 2, 1)
    #        for both full response (max_resp_len=0) and truncated response (max_resp_len=2).
    for ps_max_len in (0, 2):
        # Naive reference
        embed.zero_grad(set_to_none=True)
        head.zero_grad(set_to_none=True)
        ref_base, ref_lm, ref_ls, _ = forward_chunked_matched_and_stop_loss(
            fwd_ps_plain, inp, mask, lbl, 9,
            micro_batch_size=4, stop_weight=1.0, num_partners=2, include_first_token=True, rng=random.Random(777),
        )
        ref_swap, ref_sw_st = forward_prompt_swap_loss(
            fwd_ps_plain, inp, mask, lbl, pad_id=9,
            micro_batch_size=4, max_resp_len=ps_max_len, beta=1.3, rng=random.Random(888),
        )
        ref_tot = ref_base + 0.7 * ref_swap
        ref_tot.backward()
        ref_grads = [p.grad.detach().clone() for p in (*embed.parameters(), *head.parameters())]

        for mb_sz in (4, 2, 1):
            embed.zero_grad(set_to_none=True)
            head.zero_grad(set_to_none=True)
            tot_v, lm_v, ls_v, sw_v, st_comb = forward_and_backward_matched_stop_and_prompt_swap(
                fwd_ps_plain, inp, mask, lbl, eos_id=9, pad_id=9,
                micro_batch_size=mb_sz, stop_weight=1.0, num_partners=2, include_first_token=True,
                prompt_swap_weight=0.7, prompt_swap_max_len=ps_max_len, prompt_swap_beta=1.3,
                rng=random.Random(777), swap_rng=random.Random(888),
            )
            got_grads = [p.grad.detach().clone() for p in (*embed.parameters(), *head.parameters())]
            assert abs(tot_v - float(ref_tot.item())) < 1e-6
            assert abs(lm_v - float(ref_lm.item())) < 1e-6
            assert abs(ls_v - float(ref_ls.item())) < 1e-6
            assert abs(sw_v - float(ref_swap.item())) < 1e-6
            assert st_comb["swap_pairs"] == ref_sw_st["swap_pairs"]
            for gr, gg in zip(ref_grads, got_grads):
                torch.testing.assert_close(gr, gg, rtol=1e-5, atol=1e-6)

    #    8d. Standalone only_prompt_swap=True (accumulate_backward) matches naive swap backward.
    embed.zero_grad(set_to_none=True)
    head.zero_grad(set_to_none=True)
    ref_only_sw, _ = forward_prompt_swap_loss(
        fwd_ps_plain, inp, mask, lbl, pad_id=9, micro_batch_size=4, max_resp_len=0, beta=1.0, rng=random.Random(555)
    )
    (1.2 * ref_only_sw).backward()
    ref_only_grads = [p.grad.detach().clone() for p in (*embed.parameters(), *head.parameters())]

    embed.zero_grad(set_to_none=True)
    head.zero_grad(set_to_none=True)
    tot_only, _, _, sw_only, st_only = forward_and_backward_matched_stop_and_prompt_swap(
        fwd_ps_plain, inp, mask, lbl, eos_id=9, pad_id=9,
        micro_batch_size=2, prompt_swap_weight=1.2, prompt_swap_max_len=0, prompt_swap_beta=1.0,
        only_prompt_swap=True, swap_rng=random.Random(555),
    )
    got_only_grads = [p.grad.detach().clone() for p in (*embed.parameters(), *head.parameters())]
    assert abs(sw_only - float(ref_only_sw.item())) < 1e-6
    assert abs(tot_only - 1.2 * float(ref_only_sw.item())) < 1e-6
    assert st_only["swap_pairs"] == 2
    for gr, gg in zip(ref_only_grads, got_only_grads):
        torch.testing.assert_close(gr, gg, rtol=1e-5, atol=1e-6)

    # 9. Higher-order n-gram prefix matching (n=2 and n=3):
    #    9a. Exact zero gradient for arbitrary 2-gram additive bias when prefix_len=2,
    #        and nonzero leak when mismatched prefix_len=1 is used on 2-gram bias.
    inp_n = torch.tensor(
        [
            [5, 8, 2, 3, 4, 2, 3, 6, 9],
            [5, 8, 5, 2, 3, 7, 8, 9, 9],
            [1, 8, 2, 3, 8, 5, 9, 9, 9],
            [6, 8, 2, 3, 1, 2, 3, 5, 9],
        ]
    )
    mask_n = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 0],
            [1, 1, 1, 1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
        ]
    )
    lbl_n = torch.tensor(
        [
            [-100, -100, 2, 3, 4, 2, 3, 6, 9],
            [-100, -100, 5, 2, 3, 7, 8, 9, -100],
            [-100, -100, 2, 3, 8, 5, 9, -100, -100],
            [-100, -100, 2, 3, 1, 2, 3, 5, 9],
        ]
    )
    logits_n = torch.randn(4, 9, 11, dtype=torch.float64, requires_grad=True)
    bias_2g = torch.randn(11, 11, 11, dtype=torch.float64, requires_grad=True)
    # Build 2-gram bias tensor at every position t >= 1: bias_2g[inp_n[:, t-1], inp_n[:, t], :]
    prev0 = torch.cat([torch.zeros_like(inp_n[:, :1]), inp_n[:, :-1]], dim=1)
    shifted_2g = logits_n + bias_2g[prev0, inp_n]

    l_n2_plain, st_n2 = matched_loss(
        logits_n, lbl_n, 9, input_ids=inp_n, attention_mask=mask_n,
        rng=random.Random(42), include_first_token=True, prefix_len=2,
    )
    l_n2_shift, _ = matched_loss(
        shifted_2g, lbl_n, 9, input_ids=inp_n, attention_mask=mask_n,
        rng=random.Random(42), include_first_token=True, prefix_len=2,
    )
    assert st_n2["informative"] > 0 and st_n2["different_prefix"] == 0
    gx_n2, gb_n2 = torch.autograd.grad(l_n2_shift, (logits_n, bias_2g))
    torch.testing.assert_close(l_n2_plain, l_n2_shift)
    torch.testing.assert_close(gx_n2, torch.autograd.grad(l_n2_plain, logits_n)[0])
    torch.testing.assert_close(gb_n2, torch.zeros_like(gb_n2))

    # Mismatched prefix_len=1 on 2-gram watermark MUST leak bias gradient (gb != 0)
    l_n1_on_2g, _ = matched_loss(
        logits_n + bias_2g[prev0, inp_n], lbl_n, 9, input_ids=inp_n, attention_mask=mask_n,
        rng=random.Random(42), include_first_token=True, prefix_len=1,
    )
    gb_n1_on_2g = torch.autograd.grad(l_n1_on_2g, bias_2g)[0]
    assert gb_n1_on_2g.norm().item() > 0.0, "Expected nonzero 2-gram bias leak when prefix_len=1"

    #    9b. Exact zero gradient for arbitrary 3-gram additive bias when prefix_len=3
    bias_3g = torch.randn(11, 11, 11, 11, dtype=torch.float64, requires_grad=True)
    prev_m2 = torch.cat([torch.zeros_like(inp_n[:, :2]), inp_n[:, :-2]], dim=1)
    shifted_3g = logits_n + bias_3g[prev_m2, prev0, inp_n]
    l_n3_plain, st_n3 = matched_loss(
        logits_n, lbl_n, 9, input_ids=inp_n, attention_mask=mask_n,
        rng=random.Random(42), include_first_token=True, prefix_len=3,
    )
    l_n3_shift, _ = matched_loss(
        shifted_3g, lbl_n, 9, input_ids=inp_n, attention_mask=mask_n,
        rng=random.Random(42), include_first_token=True, prefix_len=3,
    )
    assert st_n3["informative"] > 0 and st_n3["different_prefix"] == 0
    _, gb_n3 = torch.autograd.grad(l_n3_shift, (logits_n, bias_3g))
    torch.testing.assert_close(l_n3_plain, l_n3_shift)
    torch.testing.assert_close(gb_n3, torch.zeros_like(gb_n3))

    #    9c. PrefixBatchSampler with prefix_len=2 groups shared rare bigrams
    toy_ds_2g = [
        SimpleNamespace(cond_input_ids=[8, 10 + (i % 4), 30 + (i % 4), 50 + i, 9], response_len=4)
        for i in range(8)
    ]
    pbs_2g = PrefixBatchSampler(
        toy_ds_2g, batch_size=2, pool_size=8, generator=torch.Generator().manual_seed(7),
        eos_id=9, include_first_token=True, prefix_len=2,
    )
    batches_2g = list(pbs_2g)
    assert sorted(idx for b in batches_2g for idx in b) == list(range(8))
    shared_2g = sum(
        1 for b in batches_2g
        if tuple(toy_ds_2g[b[0]].cond_input_ids[1:3]) == tuple(toy_ds_2g[b[1]].cond_input_ids[1:3])
    )
    assert shared_2g == 4, f"Expected all 4 rare bigram pairs grouped, got {shared_2g}"

    # 10. M3 Unmatched Context Prediction:
    #     10a. Centered frozen embedding table E0 - mu exact match & grad isolation
    e0_raw = embed.weight.detach().clone().float()
    toy_m3_ds = [
        SimpleNamespace(cond_input_ids=[5, 8, 2, 3, 4, 2, 3, 6, 9], response_len=7),
        SimpleNamespace(cond_input_ids=[5, 8, 5, 2, 3, 7, 8, 9], response_len=6),
    ]
    e0_cent, mu_got = build_centered_frozen_embeddings(toy_m3_ds, e0_raw, eos_id=9)
    assert not e0_cent.requires_grad and not mu_got.requires_grad
    content_toks = [2, 3, 4, 2, 3, 6, 5, 2, 3, 7, 8]
    mu_ref = torch.stack([e0_raw[t] for t in content_toks], dim=0).mean(dim=0)
    torch.testing.assert_close(mu_got, mu_ref, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(e0_cent, e0_raw - mu_ref.unsqueeze(0), rtol=1e-6, atol=1e-6)

    #     10b. Exact formula match vs explicit loop + micro-batch (mB=4, 2, 1) grad equivalence + RNG isolation
    m3_proj = torch.nn.Linear(16, 16, bias=False, dtype=torch.float32)
    torch.nn.init.orthogonal_(m3_proj.weight)

    def run_m3_with_mb(mb_size: int, m3_w: float, min_fut: int = 3):
        embed.zero_grad(set_to_none=True)
        head.zero_grad(set_to_none=True)
        m3_proj.zero_grad(set_to_none=True)

        def fwd_with_h(ids_c: torch.Tensor, mask_c: torch.Tensor):
            h = embed(ids_c) * mask_c.unsqueeze(-1).to(torch.float64)
            csum = torch.cumsum(h, dim=1)
            denom = torch.arange(1, h.size(1) + 1, dtype=torch.float64, device=h.device).view(1, -1, 1)
            h_last = csum / denom
            return head(h_last), h_last

        tot, lc, ls, st_m3 = forward_chunked_matched_and_stop_loss(
            fwd_with_h,
            inp_n,
            mask_n,
            lbl_n,
            9,
            micro_batch_size=mb_size,
            stop_weight=1.0,
            num_partners=1,
            include_first_token=True,
            m3_weight=m3_w,
            m3_head=m3_proj if m3_w > 0.0 else None,
            m3_e0_centered=e0_cent if m3_w > 0.0 else None,
            m3_window=4,
            m3_min_future=min_fut,
            m3_future_skip=1,
            prefix_len=2,
            rng=random.Random(2026),
        )
        tot.backward()
        b_grads = [p.grad.detach().clone() for p in (*embed.parameters(), *head.parameters())]
        h_grad = m3_proj.weight.grad.detach().clone() if m3_proj.weight.grad is not None else None
        return tot.detach(), lc.detach(), ls.detach(), st_m3, b_grads, h_grad

    m3_tot0, m3_lc0, m3_ls0, m3_st0, _, m3_hg0 = run_m3_with_mb(4, 0.0)
    m3_tot4, m3_lc4, m3_ls4, m3_st4, m3_bg4, m3_hg4 = run_m3_with_mb(4, 0.25)
    m3_tot2, m3_lc2, m3_ls2, m3_st2, m3_bg2, m3_hg2 = run_m3_with_mb(2, 0.25)
    m3_tot1, m3_lc1, m3_ls1, m3_st1, m3_bg1, m3_hg1 = run_m3_with_mb(1, 0.25)
    assert m3_hg0 is None and m3_hg4 is not None and m3_hg4.norm().item() > 0.0
    assert m3_st4["m3_positions"] > 0
    # Pair plan and M1/Stop losses must be completely unchanged by enabling M3
    assert m3_st4["covered_positions"] == m3_st0["covered_positions"]
    assert m3_st4["informative"] == m3_st0["informative"]
    torch.testing.assert_close(m3_lc4, m3_lc0, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(m3_ls4, m3_ls0, rtol=1e-6, atol=1e-6)
    # Exact micro-batch equivalence across mB=4, 2, 1
    torch.testing.assert_close(m3_tot4, m3_tot2, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(m3_tot4, m3_tot1, rtol=1e-6, atol=1e-6)
    assert m3_hg2 is not None and m3_hg1 is not None
    torch.testing.assert_close(m3_hg4, m3_hg2, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(m3_hg4, m3_hg1, rtol=1e-6, atol=1e-6)
    for ga, gb_p, gc_p in zip(m3_bg4, m3_bg2, m3_bg1):
        torch.testing.assert_close(ga, gb_p, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(ga, gc_p, rtol=1e-6, atol=1e-6)

    # Explicit reference calculation for M3 loss
    with torch.no_grad():
        h_n = embed(inp_n) * mask_n.unsqueeze(-1).to(torch.float64)
        denom_n = torch.arange(1, h_n.size(1) + 1, dtype=torch.float64).view(1, -1, 1)
        h_last_full = (torch.cumsum(h_n, dim=1) / denom_n).float()
        plan_m3_ref = build_matched_pair_plan(
            lbl_n, 9, input_ids=inp_n, attention_mask=mask_n, rng=random.Random(2026),
            num_partners=1, include_first_token=True, prefix_len=2,
        )
        cov_m3 = plan_m3_ref.covered_position_set()
        manual_losses: list[float] = []
        for r, c in zip(plan_m3_ref.eligible_rows, plan_m3_ref.eligible_cols):
            if (r, c) in cov_m3:
                continue
            # Immediate target is lbl_n[r, c+1]; skip=1 starts at c+2, window=4 -> c+2..c+5
            fut_ids: list[int] = []
            for tok in lbl_n[r, c + 2 : c + 6].tolist():
                if tok == -100 or tok == 9:
                    break
                fut_ids.append(tok)
            if len(fut_ids) < 3:
                continue
            r_vec = e0_cent[fut_ids].mean(dim=0)
            if r_vec.norm().item() <= 1e-8:
                continue
            pred_vec = m3_proj(h_last_full[r, c])
            cos_v = F.cosine_similarity(pred_vec.unsqueeze(0), r_vec.unsqueeze(0), dim=-1, eps=1e-8).item()
            manual_losses.append(1.0 - cos_v)
        assert len(manual_losses) == m3_st4["m3_positions"]
        ref_m3_loss = sum(manual_losses) / len(manual_losses)
        assert abs(m3_st4["loss_m3"] - ref_m3_loss) < 1e-6
        assert abs(float(m3_tot4.item()) - (float(m3_tot0.item()) + 0.25 * ref_m3_loss)) < 1e-6

    #     10c. Zero eligible future positions fallback (no NaN, loss_m3 == 0.0)
    m3_tot_empty, _, _, m3_st_empty, _, _ = run_m3_with_mb(2, 0.25, min_fut=4)
    if m3_st_empty["m3_positions"] == 0:
        assert m3_st_empty["loss_m3"] == 0.0
        torch.testing.assert_close(m3_tot_empty, m3_tot0, rtol=1e-6, atol=1e-6)

    # 11. M3 Balanced Pair-Graph Supervision (Deduplication + Structural Degree/Sinkhorn + Self-Adaptive Prefix Balancing):
    #     11a. Exact watermark zero-gradient invariance (max |gb| == 0.0) across all modes
    toy_pg_ds = [
        SimpleNamespace(cond_input_ids=[8, 2, 3, 2, 4, 2, 5, 2, 6, 9], response_len=8),
        SimpleNamespace(cond_input_ids=[8, 2, 7, 3, 4, 5, 6, 7, 9], response_len=7),
        SimpleNamespace(cond_input_ids=[8, 3, 2, 7, 5, 4, 6, 9], response_len=6),
        SimpleNamespace(cond_input_ids=[8, 5, 2, 4, 3, 6, 7, 9], response_len=6),
    ]
    for pb_mode in ("none", "ht_sqrt", "ht_clipped", "auto_kl_df"):
        pw_map, pb_meta = compute_corpus_prefix_balance_weights(
            toy_pg_ds,
            eos_id=9,
            include_first_token=True,
            prefix_len=1,
            mode=pb_mode,
            batch_size=2,
            match_pool_size=4,
            seed=42,
        )
        assert pb_meta["prefix_balance_mode"] == pb_mode
        for d_norm in ("inv_sqrt", "inv_max", "sinkhorn"):
            bias_pg = torch.randn(10, 10, dtype=torch.float64, requires_grad=True)
            logits_pg = torch.randn(4, 9, 10, dtype=torch.float64, requires_grad=True)
            shifted_pg = logits_pg.clone()
            for r in range(4):
                for t in range(8):
                    if mask_n[r, t].item() == 1 and lbl_n[r, t + 1].item() not in (-100, 9):
                        shifted_pg[r, t] = shifted_pg[r, t] + bias_pg[inp_n[r, t].item()]
            lp_plain, st_pg = matched_loss(
                logits_pg, lbl_n, 9, input_ids=inp_n, attention_mask=mask_n,
                rng=random.Random(77), num_partners=4, include_first_token=True, prefix_len=1,
                pair_dedupe="canonical", pair_degree_norm=d_norm, pair_sinkhorn_iters=5,
                prefix_weights=pw_map,
            )
            lp_shift, _ = matched_loss(
                shifted_pg, lbl_n, 9, input_ids=inp_n, attention_mask=mask_n,
                rng=random.Random(77), num_partners=4, include_first_token=True, prefix_len=1,
                pair_dedupe="canonical", pair_degree_norm=d_norm, pair_sinkhorn_iters=5,
                prefix_weights=pw_map,
            )
            assert st_pg["informative"] > 0 and st_pg["different_prefix"] == 0
            _, gb_pg = torch.autograd.grad(lp_shift, (logits_pg, bias_pg))
            torch.testing.assert_close(lp_plain, lp_shift, rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(gb_pg, torch.zeros_like(gb_pg), rtol=1e-6, atol=1e-6)

    #     11b. Hub-weight suppression & canonical deduplication on 1-vs-6 star graph
    star_edges = [((0, 0), (1, j), 42) for j in range(6)]
    w_inv_max, mdeg_star, _ = _compute_structural_edge_weights(star_edges, degree_norm="inv_max")
    w_sink, _, _ = _compute_structural_edge_weights(star_edges, degree_norm="sinkhorn", sinkhorn_iters=5)
    assert mdeg_star == 6
    assert abs(sum(w_inv_max) - 1.0) < 1e-6, f"inv_max hub sum should be 1.0, got {sum(w_inv_max)}"
    assert sum(w_sink) < 3.0, f"sinkhorn should crush hub sum below raw 6.0, got {sum(w_sink)}"

    #     11c. Exact micro-batch equivalence (mB=4 vs mB=2 vs mB=1) under canonical + sinkhorn + auto_kl_df
    pw_auto, _ = compute_corpus_prefix_balance_weights(
        toy_pg_ds, eos_id=9, include_first_token=True, prefix_len=1, mode="auto_kl_df",
        batch_size=2, match_pool_size=4, seed=42,
    )
    def run_pg_mb(mb_sz: int):
        embed.zero_grad(set_to_none=True)
        head.zero_grad(set_to_none=True)
        def fwd_simple(ids_c, mask_c):
            return head(embed(ids_c) * mask_c.unsqueeze(-1).to(torch.float64))
        tot, lc, ls, _ = forward_chunked_matched_and_stop_loss(
            fwd_simple, inp_n, mask_n, lbl_n, 9, micro_batch_size=mb_sz, stop_weight=1.0,
            num_partners=4, include_first_token=True, prefix_len=1,
            pair_dedupe="canonical", pair_degree_norm="sinkhorn", pair_sinkhorn_iters=5,
            prefix_weights=pw_auto, rng=random.Random(123),
        )
        tot.backward()
        return tot.detach(), lc.detach(), [p.grad.detach().clone() for p in (*embed.parameters(), *head.parameters())]
    pg_t4, pg_c4, pg_g4 = run_pg_mb(4)
    pg_t2, pg_c2, pg_g2 = run_pg_mb(2)
    pg_t1, pg_c1, pg_g1 = run_pg_mb(1)
    torch.testing.assert_close(pg_t4, pg_t2, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(pg_t4, pg_t1, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(pg_c4, pg_c1, rtol=1e-6, atol=1e-6)
    for ga, gb_v, gc_v in zip(pg_g4, pg_g2, pg_g1):
        torch.testing.assert_close(ga, gb_v, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(ga, gc_v, rtol=1e-6, atol=1e-6)

    # 12. Unmatched-Position Supervision (Prefix-InfoNCE + Base-KL hybrid) bit-exact mB=4/2/1 equivalence
    import importlib.util as _ilu_t12
    import sys as _sys_t12
    from pathlib import Path as _Path_t12
    _u_spec = _ilu_t12.spec_from_file_location("matched_distill_unm_supervision", _Path_t12(__file__).resolve().parent / "unm_supervision.py")
    assert _u_spec is not None and _u_spec.loader is not None
    _u_mod = _ilu_t12.module_from_spec(_u_spec)
    _sys_t12.modules[_u_spec.name] = _u_mod
    _u_spec.loader.exec_module(_u_mod)
    toy_bank = _u_mod.build_corpus_prefix_bank(toy_pg_ds, eos_id=9, prefix_len=1, include_first_token=True)
    # Populate deterministic toy clean marginals
    for u_key, utoks in toy_bank.prefix_unique_toks.items():
        toy_bank.marginal_probs[u_key] = {tok: 1.0 / len(utoks) for tok in utoks}

    ref_embed = embed.weight.detach().clone()
    ref_head_w = head.weight.detach().clone()
    ref_head_b = head.bias.detach().clone()
    def ref_fwd_toy(ids_c, mask_c):
        with torch.no_grad():
            h = F.embedding(ids_c, ref_embed) * mask_c.unsqueeze(-1).to(torch.float64)
            return F.linear(h, ref_head_w, ref_head_b)

    def run_unm_mb(mb_sz: int):
        embed.zero_grad(set_to_none=True)
        head.zero_grad(set_to_none=True)
        def fwd_simple(ids_c, mask_c):
            return head(embed(ids_c) * mask_c.unsqueeze(-1).to(torch.float64))
        tot, lc, ls, st = forward_chunked_matched_and_stop_loss(
            fwd_simple, inp_n, mask_n, lbl_n, 9, micro_batch_size=mb_sz, stop_weight=1.0,
            num_partners=2, include_first_token=True, prefix_len=1,
            pair_dedupe="canonical", pair_degree_norm="sinkhorn",
            unm_mode="pnce_base_plus_base_kl", unm_weight=1.0, unm_pnce_k=3, unm_kl_weight=0.25,
            unm_prefix_bank=toy_bank, unm_ref_forward_fn=ref_fwd_toy,
            unm_rng=random.Random(999), rng=random.Random(123),
        )
        tot.backward()
        return tot.detach(), st, [p.grad.detach().clone() for p in (*embed.parameters(), *head.parameters())]
    u_t4, u_st4, u_g4 = run_unm_mb(4)
    u_t2, u_st2, u_g2 = run_unm_mb(2)
    u_t1, u_st1, u_g1 = run_unm_mb(1)
    assert u_st4["unm_pnce_positions"] > 0 or u_st4["unm_kl_positions"] > 0
    assert u_st4["effective_total_covered"] >= u_st4["covered_positions"]
    torch.testing.assert_close(u_t4, u_t2, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(u_t4, u_t1, rtol=1e-6, atol=1e-6)
    for ga, gb_v, gc_v in zip(u_g4, u_g2, u_g1):
        torch.testing.assert_close(ga, gb_v, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(ga, gc_v, rtol=1e-6, atol=1e-6)

    # 13. Alternative margin losses phi(Delta): exact zero watermark-bias gradient & low-VRAM equivalence
    for phi_fn, phi_m, phi_s in (
        ("logistic", 1.0, 1.0),
        ("sigmoid", 1.0, 2.0),
        ("hinge", 1.0, 1.0),
        ("hinge", 4.0, 1.0),
        ("probit", 1.0, 1.0),
        ("squared_hinge", 1.0, 1.0),
    ):
        x_phi = torch.randn(2, 7, 10, dtype=torch.float64, requires_grad=True)
        b_phi = torch.randn(10, 10, dtype=torch.float64, requires_grad=True)
        sh_phi = x_phi + b_phi[y.clamp_min(0)]
        l_plain, _ = matched_loss(
            x_phi, y, 9, rng=random.Random(42), include_first_token=False,
            pair_dedupe="rb_cross", pair_loss_fn=phi_fn, pair_loss_margin=phi_m, pair_loss_scale=phi_s,
        )
        l_shift, _ = matched_loss(
            sh_phi, y, 9, rng=random.Random(42), include_first_token=False,
            pair_dedupe="rb_cross", pair_loss_fn=phi_fn, pair_loss_margin=phi_m, pair_loss_scale=phi_s,
        )
        gx_p, gb_p = torch.autograd.grad(l_shift, (x_phi, b_phi))
        torch.testing.assert_close(l_shift, l_plain, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(gb_p, torch.zeros_like(gb_p), rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(gx_p, torch.autograd.grad(l_plain, x_phi)[0], rtol=1e-6, atol=1e-6)

    print(
        "[loss.py self-test PASSED] Exact watermark bias invariance (max |gb|=0.0 for n=1,2,3, Balanced Pair-Graph M3, "
        "and all phi(Delta) margin losses), "
        "n=1 mismatch leak on n=2 confirmed, prompt-boundary first-token matching, stopping hazard loss, "
        "chain-rule non-EOS CE identity, Pair-Weighted Masked SFT, M1+Unmatched CE, "
        "M3 Balanced Pair-Graph (canonical dedupe, inv_sqrt/inv_max/sinkhorn, ht_sqrt/ht_clipped/auto_kl_df, mB=4/2/1 exact), "
        "Prompt-Swap (L=1 exact gb==0, boundary skip, 2x-forward exact grad equivalence mB=4/2/1), "
        "bit-exact micro-batch sparse gather equivalence, and PrefixBatchSampler (n=1 & n=2)."
    )


if __name__ == "__main__":
    _self_test()
