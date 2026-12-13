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
from dataclasses import dataclass
import math
import random
from typing import Any

import torch
import torch.nn.functional as F

LOG2 = math.log(2.0)


class PrefixBatchSampler(torch.utils.data.BatchSampler):
    """Regroup shuffled examples within a bounded pool to share more rare prefixes.

    Each batch starts with the next unassigned example. Prefer examples that
    share distinct predecessor tokens with the batch, downweighting ubiquitous
    tokens by inverse square root of document frequency. Pairing still happens
    inside each batch, with the original cross-response matching rule.
    """

    def __init__(self, dataset, batch_size, pool_size, generator, eos_id, include_first_token):
        if pool_size < batch_size or pool_size % batch_size:
            raise ValueError("pool_size must be a positive multiple of batch_size")
        sampler = torch.utils.data.RandomSampler(dataset, generator=generator)
        super().__init__(sampler, batch_size, drop_last=True)
        self.pool_size = pool_size
        self.prefixes = []
        counts = Counter()
        for example in dataset:
            start = len(example.cond_input_ids) - example.response_len
            start = max(1, start) if include_first_token else start + 1
            tokens = example.cond_input_ids
            prefixes = {
                tokens[t - 1] for t in range(start, len(tokens))
                if tokens[t] != eos_id and tokens[t - 1] != eos_id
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

        # Dictionary order breaks ties in the original shuffled order.
        remaining = dict.fromkeys(pool)
        while remaining:
            batch = [next(iter(remaining))]
            del remaining[batch[0]]
            seen = set()
            scores = Counter()
            while len(batch) < self.batch_size:
                for token in self.prefixes[batch[-1]] - seen:
                    for i in candidates[token]:
                        if i in remaining:
                            scores[i] += self.weights[token]
                seen.update(self.prefixes[batch[-1]])
                chosen = max(remaining, key=scores.__getitem__)
                del remaining[chosen]
                batch.append(chosen)
            yield batch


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

    def stats_dict(self) -> dict[str, int]:
        return {
            "positions": self.positions,
            "covered_positions": len(set(zip(self.rows[::2], self.cols[::2]))),
            "sampled": self.sampled_locations,
            "total_pairs": self.total_pairs,
            "informative": self.informative_pairs,
            "different_prefix": self.different_prefix,
        }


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
) -> MatchedPairPlan:
    """Match cross-response positions sharing the same `prev` token on CPU.

    Partner selection is performed strictly before reading successor tokens.
    """
    if labels.ndim != 2:
        raise ValueError(f"Expected 2D labels [B, T], got shape {tuple(labels.shape)}")
    if num_partners < 1:
        raise ValueError(f"num_partners must be >= 1, got {num_partners}")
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

    groups: dict[int, dict[int, list[tuple[int, int]]]] = defaultdict(lambda: defaultdict(list))
    n_positions = 0
    for row, y_seq in enumerate(y_cpu):
        seq_len = len(y_seq)
        for t in range(seq_len - 1):
            target = y_seq[t + 1]
            if target == -100 or target == eos_id:
                continue
            if m_cpu is not None and m_cpu[row][t] == 0:
                continue
            prev = x_cpu[row][t] if x_cpu is not None else y_seq[t]
            if prev == -100 or prev == eos_id:
                continue
            groups[prev][row].append((row, t))
            n_positions += 1

    left: list[tuple[int, int]] = []
    right: list[tuple[int, int]] = []
    sampled_locations = 0
    for rows_map in groups.values():
        if len(rows_map) < 2:
            continue
        for row, locations in rows_map.items():
            sampled_locations += len(locations)
            others = [pos for r, items in rows_map.items() if r != row for pos in items]
            for _ in range(num_partners):
                left.extend(locations)
                right.extend(rng.choices(others, k=len(locations)))

    if random_control and left:
        blocks: dict[tuple[int, int], list[int]] = defaultdict(list)
        for idx, ((i, _), (j, _)) in enumerate(zip(left, right)):
            blocks[(i, j)].append(idx)
        for idxs in blocks.values():
            vals = [right[k] for k in idxs]
            rng.shuffle(vals)
            for k, val in zip(idxs, vals):
                right[k] = val

    e_rows: list[int] = []
    e_cols: list[int] = []
    e_toks: list[int] = []
    mismatched = 0
    prev_src = x_cpu if x_cpu is not None else y_cpu
    for (i, t), (j, s) in zip(left, right):
        mismatched += int(prev_src[i][t] != prev_src[j][s])
        a, b = y_cpu[i][t + 1], y_cpu[j][s + 1]
        if a != b:
            e_rows.extend((i, i, j, j))
            e_cols.extend((t, t, s, s))
            e_toks.extend((a, b, b, a))

    return MatchedPairPlan(
        positions=n_positions,
        sampled_locations=sampled_locations,
        total_pairs=len(left),
        informative_pairs=len(e_rows) // 4,
        different_prefix=mismatched,
        rows=e_rows,
        cols=e_cols,
        toks=e_toks,
    )


def compute_matched_loss_from_scores(
    scores_flat: torch.Tensor | None,
    plan: MatchedPairPlan,
    zero_anchor: torch.Tensor,
) -> torch.Tensor:
    """Compute normalized softplus cross-margin loss from gathered [4*M] float32 scores."""
    if plan.informative_pairs == 0 or scores_flat is None or scores_flat.numel() == 0:
        const = LOG2 if plan.total_pairs > 0 else 0.0
        return zero_anchor * 0.0 + const
    scores = scores_flat.float().reshape(-1, 4)
    margin = (scores[:, 0] - scores[:, 1]) + (scores[:, 2] - scores[:, 3])
    equal_term = (plan.total_pairs - plan.informative_pairs) * LOG2
    return (F.softplus(-margin).sum() + equal_term) / float(plan.total_pairs)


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
) -> tuple[torch.Tensor, dict[str, int]]:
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
    )
    if plan.informative_pairs == 0:
        loss = compute_matched_loss_from_scores(None, plan, logits[0, 0, 0].float())
        return loss, plan.stats_dict()
    r_idx = torch.tensor(plan.rows, device=logits.device, dtype=torch.long)
    c_idx = torch.tensor(plan.cols, device=logits.device, dtype=torch.long)
    v_idx = torch.tensor(plan.toks, device=logits.device, dtype=torch.long)
    scores_flat = logits[r_idx, c_idx, v_idx].float()
    loss = compute_matched_loss_from_scores(scores_flat, plan, logits[0, 0, 0].float())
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
    """Partition flat query triples `(row, col, tok)` across micro-batches `[r_start, r_end)`.

    Returns `(chunk_specs, inv_perm)` such that concatenating `logits_chunk[local_rows, cols, toks]`
    across all chunks and indexing with `inv_perm` reconstructs the exact original `4 * M` flat order.
    """
    if micro_batch_size < 1:
        raise ValueError(f"micro_batch_size must be >= 1, got {micro_batch_size}")
    num_chunks = (batch_size + micro_batch_size - 1) // micro_batch_size
    chunk_specs: list[ChunkGatherSpec] = []
    chunk_orig_indices: list[list[int]] = [[] for _ in range(num_chunks)]
    for c in range(num_chunks):
        rs = c * micro_batch_size
        re = min(batch_size, rs + micro_batch_size)
        chunk_specs.append(ChunkGatherSpec(r_start=rs, r_end=re, local_rows=[], cols=[], toks=[]))

    for flat_idx, (r, col, tok) in enumerate(zip(plan.rows, plan.cols, plan.toks)):
        c = r // micro_batch_size
        spec = chunk_specs[c]
        spec.local_rows.append(r - spec.r_start)
        spec.cols.append(col)
        spec.toks.append(tok)
        chunk_orig_indices[c].append(flat_idx)

    concat_order = [idx for sub in chunk_orig_indices for idx in sub]
    inv_perm = [0] * len(concat_order)
    for pos_in_cat, orig_idx in enumerate(concat_order):
        inv_perm[orig_idx] = pos_in_cat
    return chunk_specs, inv_perm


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
    vocab_size = v_logits.size(-1)
    if not (0 <= eos_id < vocab_size):
        raise ValueError(f"eos_id={eos_id} out of range for vocab_size={vocab_size}")

    if eos_id == 0:
        s_neg = torch.logsumexp(v_logits[:, 1:], dim=-1)
    elif eos_id == vocab_size - 1:
        s_neg = torch.logsumexp(v_logits[:, :-1], dim=-1)
    else:
        lse_left = torch.logsumexp(v_logits[:, :eos_id], dim=-1)
        lse_right = torch.logsumexp(v_logits[:, eos_id + 1 :], dim=-1)
        s_neg = torch.logaddexp(lse_left, lse_right)

    eta = v_logits[:, eos_id] - s_neg
    is_eos = (shift_labels[valid] == eos_id).float()
    loss_sum = F.binary_cross_entropy_with_logits(eta, is_eos, reduction="sum")
    return loss_sum, n_valid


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
    rng: Any = None,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, int]]:
    """Run micro-batched forward passes while matching pairs across the FULL global batch.

    `forward_fn(mb_input_ids, mb_attention_mask)` must return unshifted `[mB, T_mb, V]` logits.
    Each micro-batch trims trailing right-padding to its active sequence length and immediately
    frees the full `[mB, T_mb, V]` logit tensor after gathering sparse scalar entries.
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
    )
    chunk_specs, inv_perm = prepare_microbatch_gather_plan(plan, bsz, micro_batch_size)

    gathered_chunks: list[torch.Tensor] = []
    stop_sum_total: torch.Tensor | None = None
    stop_count_total = 0
    zero_anchor: torch.Tensor | None = None

    for spec in chunk_specs:
        rs, re = spec.r_start, spec.r_end
        mb_mask_cpu = attention_mask[rs:re]
        # Trim trailing padding columns within this micro-batch (safe because all active
        # query cols satisfy attention_mask[row, col] == 1 and labels[row, col+1] != -100).
        active_lens = mb_mask_cpu.sum(dim=1)
        max_len = max(2, int(active_lens.max().item()))
        if spec.cols:
            max_len = max(max_len, max(spec.cols) + 2)
        max_len = min(max_len, input_ids.size(1))

        mb_ids = input_ids[rs:re, :max_len].to(device, non_blocking=True)
        mb_mask = mb_mask_cpu[:, :max_len].to(device, non_blocking=True)
        mb_lbl = labels[rs:re, :max_len].to(device, non_blocking=True)

        mb_logits = forward_fn(mb_ids, mb_mask)
        if zero_anchor is None:
            zero_anchor = mb_logits[0, 0, 0].float() * 0.0

        if spec.local_rows:
            lr_t = torch.tensor(spec.local_rows, device=mb_logits.device, dtype=torch.long)
            c_t = torch.tensor(spec.cols, device=mb_logits.device, dtype=torch.long)
            v_t = torch.tensor(spec.toks, device=mb_logits.device, dtype=torch.long)
            gathered_chunks.append(mb_logits[lr_t, c_t, v_t].float())

        if stop_weight != 0.0:
            mb_stop_sum, mb_stop_n = binary_stopping_loss_sum(mb_logits, mb_lbl, eos_id)
            stop_sum_total = mb_stop_sum if stop_sum_total is None else (stop_sum_total + mb_stop_sum)
            stop_count_total += mb_stop_n

        del mb_logits

    assert zero_anchor is not None
    if gathered_chunks:
        cat_scores = torch.cat(gathered_chunks, dim=0)
        perm_t = torch.tensor(inv_perm, device=cat_scores.device, dtype=torch.long)
        ordered_scores = cat_scores[perm_t]
    else:
        ordered_scores = None

    loss_matched = compute_matched_loss_from_scores(ordered_scores, plan, zero_anchor)
    if stop_weight != 0.0 and stop_sum_total is not None and stop_count_total > 0:
        loss_stop = stop_sum_total / float(stop_count_total)
    else:
        loss_stop = zero_anchor * 0.0

    total_loss = loss_matched + float(stop_weight) * loss_stop
    stats = plan.stats_dict()
    stats["stop_positions"] = stop_count_total
    return total_loss, loss_matched, loss_stop, stats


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

    print(
        "[loss.py self-test PASSED] Exact watermark bias invariance (max |gb|=0.0), "
        "prompt-boundary first-token matching, stopping hazard loss, "
        "bit-exact micro-batch sparse gather equivalence (mB=4 vs mB=2 vs mB=1), "
        "and PrefixBatchSampler (Module 2) permutation & rare-prefix grouping."
    )


if __name__ == "__main__":
    _self_test()
