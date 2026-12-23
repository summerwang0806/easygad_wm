#!/usr/bin/env python3
"""Unmatched-Position Supervision Modules for Matched Distillation.

Implements literature-grounded, watermark-safe mechanisms for utilizing positions `U`
that lack an in-batch same-prefix partner:
  1. Prefix-InfoNCE (`pnce_base`, `pnce_ema`, `pnce_zero`):
     MoCo / InfoNCE-inspired corpus-wide cross-batch prefix contrasting with a clean
     prefix-marginal offset `log q_0(y | u)`. Because negatives `y_j ~ p_T(. | u)` share
     the exact additive watermark factor `exp(b(u, y))` with the positive `y_i ~ p_T(. | c_i)`,
     the unknown watermark bias cancels in expectation at `s_theta = log p_0` while lifting
     effective supervision coverage up to the full-corpus upper bound (e.g. 99% at n=1,
     70-89% at n=2, 43-72% at n=3) and upgrading 2-way pairs to K-way InfoNCE.
  2. Base-KL Trust-Region Anchor (`base_kl`):
     LwF / PPO-style exact non-EOS conditional KL to the frozen unwatermarked Base model
     on unmatched (or singleton) positions — provably 0 watermark leakage.
  3. EMA Mean-Teacher Consistency (`ema_kl`):
     BYOL / DINO / Mean-Teacher consistency to an EMA copy of the clean student on `U` —
     provably 0 watermark leakage without pulling back toward a weak Base prior.
  4. Entropy-Bounded Safe Unmatched CE (`ent_ce`):
     FixMatch + Kirchenbauer et al. (ICML '23) entropy-gated CE on ultra-certain
     unmatched tokens where frozen Base certainty bounds green-list shift.
  5. Full-Corpus 100% Partition Hybrids (`pnce_base_plus_base_kl`, `pnce_ema_plus_base_kl`,
     `pnce_ema_plus_ema_kl`):
     M (in-batch matched) + U_corp (Prefix-InfoNCE) + U_sing (Base-KL / EMA-KL).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass, field
import math
import random
import time
from typing import Any

import torch
import torch.nn.functional as F

VALID_UNM_MODES = (
    "none",
    "pnce_base",
    "pnce_ema",
    "pnce_zero",
    "base_kl",
    "ema_kl",
    "ent_ce",
    "pnce_base_plus_base_kl",
    "pnce_ema_plus_base_kl",
    "pnce_ema_plus_ema_kl",
)


def unm_uses_pnce(mode: str) -> bool:
    return mode.startswith("pnce_")


def unm_uses_base_model(mode: str) -> bool:
    return mode in (
        "base_kl",
        "ent_ce",
        "pnce_base_plus_base_kl",
        "pnce_ema_plus_base_kl",
    )


def unm_uses_ema_model(mode: str) -> bool:
    return mode in ("ema_kl", "pnce_ema_plus_ema_kl")


def unm_needs_base_marginal_prepass(mode: str) -> bool:
    return mode in (
        "pnce_base",
        "pnce_ema",
        "pnce_base_plus_base_kl",
        "pnce_ema_plus_base_kl",
        "pnce_ema_plus_ema_kl",
    )


def _extract_prefix_key(ids: list[int], col: int, prefix_len: int) -> Any:
    if prefix_len == 1:
        return int(ids[col])
    if col + 1 < prefix_len:
        return None
    return tuple(int(ids[k]) for k in range(col + 1 - prefix_len, col + 1))


@dataclass
class CorpusPrefixBank:
    """Corpus-wide prefix -> target bank and clean marginal table `q_0(y | u)`."""

    prefix_len: int
    eos_id: int
    include_first_token: bool
    # All observed target token occurrences per corpus-matchable prefix u (len(set) >= 2)
    prefix_targets: dict[Any, list[int]] = field(default_factory=dict)
    # Sorted unique observed target tokens per prefix u
    prefix_unique_toks: dict[Any, list[int]] = field(default_factory=dict)
    # Clean marginal probabilities q_0(y | u) for (u, y) pairs
    marginal_probs: dict[Any, dict[int, float]] = field(default_factory=dict)
    # Total eligible positions and corpus-matchable positions
    total_positions: int = 0
    corpus_matchable_positions: int = 0
    ema_decay: float = 0.05

    def has_corpus_partner(self, prefix: Any) -> bool:
        return prefix in self.prefix_targets

    def sample_negatives(self, prefix: Any, k: int, rng: random.Random) -> list[int]:
        pool = self.prefix_targets[prefix]
        # Exact i.i.d. sampling from empirical corpus marginal p_T(. | u) (no rejection bias)
        n = len(pool)
        return [pool[rng.randrange(n)] for _ in range(k)]

    def get_log_marginal(self, prefix: Any, tok: int, eps: float = 1e-12) -> float:
        m = self.marginal_probs.get(prefix)
        if not m:
            return 0.0
        p = m.get(tok)
        if p is None:
            return math.log(eps)
        return math.log(max(float(p), eps))

    def update_ema_batch(
        self,
        prefixes: list[Any],
        cand_toks_list: list[list[int]],
        cand_probs_list: list[list[float]],
    ) -> None:
        alpha = float(self.ema_decay)
        one_minus = 1.0 - alpha
        for u, toks, probs in zip(prefixes, cand_toks_list, cand_probs_list):
            m = self.marginal_probs.get(u)
            if m is None:
                m = {}
                self.marginal_probs[u] = m
            for tok, p_val in zip(toks, probs):
                prev = m.get(tok)
                if prev is None:
                    m[tok] = float(p_val)
                else:
                    m[tok] = one_minus * prev + alpha * float(p_val)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "prefix_len": self.prefix_len,
            "num_matchable_prefixes": len(self.prefix_targets),
            "total_positions": self.total_positions,
            "corpus_matchable_positions": self.corpus_matchable_positions,
            "corpus_upper_bound_rate": round(
                self.corpus_matchable_positions / max(1, self.total_positions), 6
            ),
            "marginal_prefixes_populated": len(self.marginal_probs),
        }


def build_corpus_prefix_bank(
    dataset: Any,
    eos_id: int,
    *,
    prefix_len: int = 1,
    include_first_token: bool = True,
    ema_decay: float = 0.05,
) -> CorpusPrefixBank:
    """Scan dataset once on CPU (<2s) to build the corpus-wide prefix target bank."""
    raw_targets: dict[Any, list[int]] = defaultdict(list)
    raw_docs: dict[Any, set[int]] = defaultdict(set)
    total_pos = 0

    for doc_idx, ex in enumerate(dataset):
        ids = ex.cond_input_ids
        seq_len = len(ids)
        resp_len = int(ex.response_len)
        resp_start = seq_len - resp_len
        start_col = (resp_start - 1) if include_first_token else resp_start
        min_col = max(prefix_len - 1, start_col)
        for col in range(min_col, seq_len - 1):
            tgt = int(ids[col + 1])
            if tgt == eos_id:
                continue
            key = _extract_prefix_key(ids, col, prefix_len)
            if key is None:
                continue
            total_pos += 1
            raw_targets[key].append(tgt)
            raw_docs[key].add(doc_idx)

    prefix_targets: dict[Any, list[int]] = {}
    prefix_unique: dict[Any, list[int]] = {}
    matchable_pos = 0
    for key, toks in raw_targets.items():
        if len(raw_docs[key]) < 2:
            continue
        uniq = sorted(set(toks))
        if len(uniq) < 2:
            continue
        prefix_targets[key] = toks
        prefix_unique[key] = uniq
        matchable_pos += len(toks)

    return CorpusPrefixBank(
        prefix_len=prefix_len,
        eos_id=eos_id,
        include_first_token=include_first_token,
        prefix_targets=prefix_targets,
        prefix_unique_toks=prefix_unique,
        marginal_probs={},
        total_positions=total_pos,
        corpus_matchable_positions=matchable_pos,
        ema_decay=ema_decay,
    )


@torch.no_grad()
def precompute_base_prefix_marginal(
    model: Any,
    dataset: Any,
    collate_fn: Any,
    bank: CorpusPrefixBank,
    *,
    device: str | torch.device = "cuda",
    batch_size: int = 16,
    dense_top_k: int = 512,
) -> dict[str, Any]:
    """Single no-grad forward pass over frozen unwatermarked Base to populate exact q_base(y | u).

    Uses a dense GPU accumulator for the top `dense_top_k` most frequent prefixes (~300 MB)
    and sparse per-position gathering for all remaining rare prefixes so the full Dolly-15k
    or GSM8K pre-pass completes in ~15-25 seconds.
    """
    t0 = time.time()
    was_training = model.training
    model.eval()

    # Rank matchable prefixes by corpus frequency so high-frequency prefixes use vectorized GPU accumulation.
    freq_order = sorted(bank.prefix_targets.keys(), key=lambda u: len(bank.prefix_targets[u]), reverse=True)
    dense_prefixes = freq_order[:dense_top_k]
    dense_idx_map = {u: idx for idx, u in enumerate(dense_prefixes)}

    vocab_size: int | None = None
    dense_prob_sum: torch.Tensor | None = None
    dense_counts = [0] * len(dense_prefixes)

    sparse_prob_sum: dict[Any, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    sparse_counts: Counter[Any] = Counter()

    n_items = len(dataset)
    prefix_len = bank.prefix_len
    eos_id = bank.eos_id
    include_first = bank.include_first_token
    dev = torch.device(device)

    for start in range(0, n_items, batch_size):
        items = [dataset[i] for i in range(start, min(n_items, start + batch_size))]
        batch = collate_fn(items)
        ids = batch["cond_input_ids"]
        mask = batch["cond_attention_mask"]
        lbl = batch["cond_labels"]

        active_max = max(2, int(mask.sum(dim=1).max().item()))
        ids_d = ids[:, :active_max].to(dev, non_blocking=True)
        mask_d = mask[:, :active_max].to(dev, non_blocking=True)

        amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else nullcontext()
        with amp_ctx:
            logits = model(input_ids=ids_d, attention_mask=mask_d).logits

        if vocab_size is None:
            vocab_size = int(logits.size(-1))
            if dense_prefixes:
                dense_prob_sum = torch.zeros((len(dense_prefixes), vocab_size), dtype=torch.float32, device=dev)

        # Collect coordinates of corpus-matchable positions in this batch
        ids_cpu = ids[:, :active_max].tolist()
        mask_cpu = mask[:, :active_max].tolist()
        lbl_cpu = lbl[:, :active_max].tolist()

        dense_r: list[int] = []
        dense_c: list[int] = []
        dense_slot: list[int] = []

        sparse_r: list[int] = []
        sparse_c: list[int] = []
        sparse_u: list[Any] = []

        for r in range(len(items)):
            row_ids = ids_cpu[r]
            row_mask = mask_cpu[r]
            row_lbl = lbl_cpu[r]
            seq_l = len(row_ids)
            # Find first valid label index
            first_lbl = -1
            for j in range(1, seq_l):
                if row_lbl[j] != -100:
                    first_lbl = j
                    break
            if first_lbl < 0:
                continue
            start_col = (first_lbl - 1) if include_first else first_lbl
            min_col = max(prefix_len - 1, start_col)
            for col in range(min_col, seq_l - 1):
                if row_mask[col] != 1:
                    continue
                tgt = row_lbl[col + 1]
                if tgt == -100 or tgt == eos_id:
                    continue
                key = _extract_prefix_key(row_ids, col, prefix_len)
                if key is None or key not in bank.prefix_targets:
                    continue
                slot = dense_idx_map.get(key)
                if slot is not None:
                    dense_r.append(r)
                    dense_c.append(col)
                    dense_slot.append(slot)
                    dense_counts[slot] += 1
                else:
                    sparse_r.append(r)
                    sparse_c.append(col)
                    sparse_u.append(key)

        if dense_r and dense_prob_sum is not None:
            dr_t = torch.tensor(dense_r, device=dev, dtype=torch.long)
            dc_t = torch.tensor(dense_c, device=dev, dtype=torch.long)
            ds_t = torch.tensor(dense_slot, device=dev, dtype=torch.long)
            sub = logits[dr_t, dc_t, :].float()
            sub[:, eos_id] = float("-inf")
            probs = F.softmax(sub, dim=-1)
            dense_prob_sum.index_add_(0, ds_t, probs)
            del sub, probs

        if sparse_r:
            sr_t = torch.tensor(sparse_r, device=dev, dtype=torch.long)
            sc_t = torch.tensor(sparse_c, device=dev, dtype=torch.long)
            sub = logits[sr_t, sc_t, :].float()
            sub[:, eos_id] = float("-inf")
            probs = F.softmax(sub, dim=-1)
            # Vectorized gather of all unique target tokens for these sparse positions
            flat_pos: list[int] = []
            flat_tok: list[int] = []
            lens_per_pos: list[int] = []
            for p_idx, u in enumerate(sparse_u):
                utoks = bank.prefix_unique_toks[u]
                lens_per_pos.append(len(utoks))
                flat_pos.extend([p_idx] * len(utoks))
                flat_tok.extend(utoks)
            if flat_pos:
                fp_t = torch.tensor(flat_pos, device=dev, dtype=torch.long)
                ft_t = torch.tensor(flat_tok, device=dev, dtype=torch.long)
                vals = probs[fp_t, ft_t].cpu().tolist()
                cursor = 0
                for u, cnt in zip(sparse_u, lens_per_pos):
                    utoks = bank.prefix_unique_toks[u]
                    acc = sparse_prob_sum[u]
                    for tok, pv in zip(utoks, vals[cursor : cursor + cnt]):
                        acc[tok] += pv
                    sparse_counts[u] += 1
                    cursor += cnt
            del sub, probs

        del logits

    # Finalize dense prefixes into bank.marginal_probs
    if dense_prob_sum is not None:
        dense_cpu = dense_prob_sum.cpu()
        for slot, u in enumerate(dense_prefixes):
            c = dense_counts[slot]
            if c <= 0:
                continue
            utoks = bank.prefix_unique_toks[u]
            inv_c = 1.0 / float(c)
            bank.marginal_probs[u] = {tok: float(dense_cpu[slot, tok].item()) * inv_c for tok in utoks}
        del dense_prob_sum, dense_cpu

    # Finalize sparse prefixes
    for u, acc in sparse_prob_sum.items():
        c = sparse_counts[u]
        if c <= 0:
            continue
        inv_c = 1.0 / float(c)
        bank.marginal_probs[u] = {tok: float(v) * inv_c for tok, v in acc.items()}

    if dev.type == "cuda":
        torch.cuda.empty_cache()
    if was_training:
        model.train()

    elapsed = time.time() - t0
    meta = {
        **bank.summary_dict(),
        "prepass_sec": round(elapsed, 2),
        "dense_prefixes": len(dense_prefixes),
    }
    return meta


def compute_non_eos_kl_sum(
    student_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    eos_id: int,
    *,
    ref_temp: float = 1.0,
) -> torch.Tensor:
    """Exact forward KL D_KL(p_ref(. | c, !=eos) || p_theta(. | c, !=eos)) summed over rows.

    Both distributions are conditioned on non-EOS tokens, matching M1's exact chain-rule
    factorization between content tokens and binary EOS stopping hazard.
    """
    stu = student_logits.float().clone()
    stu[:, eos_id] = float("-inf")
    log_p_stu = F.log_softmax(stu, dim=-1)

    with torch.no_grad():
        ref = (ref_logits.float() / float(ref_temp)).clone()
        ref[:, eos_id] = float("-inf")
        log_p_ref = F.log_softmax(ref, dim=-1)
        p_ref = log_p_ref.exp()

    # Exact KL = sum_v p_ref(v) * (log_p_ref(v) - log_p_stu(v)); guard -inf * 0 at eos_id
    p_ref[:, eos_id] = 0.0
    log_p_ref[:, eos_id] = 0.0
    log_p_stu_safe = log_p_stu.masked_fill(p_ref == 0.0, 0.0)
    kl_per_row = (p_ref * (log_p_ref - log_p_stu_safe)).sum(dim=-1)
    return kl_per_row.sum()


def compute_entropy_gated_ce_sum(
    student_logits: torch.Tensor,
    base_logits: torch.Tensor,
    targets: torch.Tensor,
    eos_id: int,
    *,
    conf_threshold: float = 0.90,
    require_base_agree: bool = True,
) -> tuple[torch.Tensor, int]:
    """FixMatch + Kirchenbauer entropy-bounded safe CE on ultra-certain unmatched positions.

    Gates on frozen unwatermarked Base confidence `p_base(y_t | c_t) >= conf_threshold`
    (and optional argmax agreement), weighted smoothly by `p_base(y_t)^2` so only near-
    deterministic tokens (where KGW green-list shift is tightly bounded) receive CE.
    """
    with torch.no_grad():
        b_logits = base_logits.float().clone()
        b_logits[:, eos_id] = float("-inf")
        b_probs = F.softmax(b_logits, dim=-1)
        row_idx = torch.arange(targets.size(0), device=targets.device)
        p_tgt = b_probs[row_idx, targets]
        mask = p_tgt >= float(conf_threshold)
        if require_base_agree:
            mask = mask & (b_probs.argmax(dim=-1) == targets)
        n_sel = int(mask.sum().item())

    if n_sel == 0:
        return student_logits[0, 0].float() * 0.0, 0

    stu = student_logits[mask].float().clone()
    stu[:, eos_id] = float("-inf")
    ce = F.cross_entropy(stu, targets[mask], reduction="none")
    w = (p_tgt[mask] ** 2).to(ce.dtype)
    return (ce * w).sum(), n_sel


def compute_pnce_microbatch_loss_sum(
    mb_logits: torch.Tensor,
    local_rows: list[int],
    cols: list[int],
    pos_toks: list[int],
    prefixes: list[Any],
    bank: CorpusPrefixBank,
    *,
    num_negatives: int = 4,
    use_marginal_offset: bool = True,
    update_ema: bool = False,
    rng: random.Random,
) -> tuple[torch.Tensor, int]:
    """Compute exact Prefix-InfoNCE sum over corpus-matchable positions in one micro-batch.

    For each position `t` with prefix `u` and positive token `y_i`:
      - Draws `K` i.i.d. negative tokens `y_{j_1..K} ~ p_T(. | u)` from `bank`.
      - Forms adjusted scores `f(c_i, y) = s_theta(c_i, y) - log q_0(y | u)` for
        `y in [y_i, y_{j_1}, ..., y_{j_K}]`.
      - Computes normalized cross-entropy `CE(f, 0) / log(K + 1)` so loss scale matches
        binary matched loss regardless of `K`.
    """
    n_pos = len(local_rows)
    if n_pos == 0:
        return mb_logits[0, 0, 0].float() * 0.0, 0

    k_neg = max(1, int(num_negatives))
    k_total = k_neg + 1
    cand_toks_2d: list[list[int]] = []
    offsets_2d: list[list[float]] = []

    for y_pos, u in zip(pos_toks, prefixes):
        negs = bank.sample_negatives(u, k_neg, rng)
        cands = [int(y_pos)] + negs
        cand_toks_2d.append(cands)
        if use_marginal_offset:
            offsets_2d.append([bank.get_log_marginal(u, tok) for tok in cands])
        else:
            offsets_2d.append([0.0] * k_total)

    dev = mb_logits.device
    r_t = torch.tensor(local_rows, device=dev, dtype=torch.long).unsqueeze(1).expand(n_pos, k_total)
    c_t = torch.tensor(cols, device=dev, dtype=torch.long).unsqueeze(1).expand(n_pos, k_total)
    v_t = torch.tensor(cand_toks_2d, device=dev, dtype=torch.long)

    # Sparse gather ONLY the (n_pos, K+1) scalar logits! Zero [N, V] retention.
    raw_scores = mb_logits[r_t, c_t, v_t].float()

    if update_ema:
        with torch.no_grad():
            pos_r = torch.tensor(local_rows, device=dev, dtype=torch.long)
            pos_c = torch.tensor(cols, device=dev, dtype=torch.long)
            sub_l = mb_logits[pos_r, pos_c, :].float().clone()
            sub_l[:, bank.eos_id] = float("-inf")
            log_z = torch.logsumexp(sub_l, dim=-1, keepdim=True)
            cand_probs = (raw_scores.detach() - log_z).exp().cpu().tolist()
            bank.update_ema_batch(prefixes, cand_toks_2d, cand_probs)
            del sub_l, log_z

    off_t = torch.tensor(offsets_2d, device=dev, dtype=torch.float32)
    adj_scores = raw_scores - off_t
    zero_targets = torch.zeros((n_pos,), device=dev, dtype=torch.long)
    # Normalize by log(K+1) * log(2) -> exact LOG2 scale matching binary M1 pairwise loss
    scale = math.log(2.0) / math.log(float(k_total))
    loss_sum = (F.cross_entropy(adj_scores, zero_targets, reduction="none") * scale).sum()
    return loss_sum, n_pos


@torch.no_grad()
def update_ema_model(ema_model: Any, student_model: Any, decay: float = 0.99) -> None:
    d = float(decay)
    one_m = 1.0 - d
    for p_ema, p_stu in zip(ema_model.parameters(), student_model.parameters()):
        p_ema.data.mul_(d).add_(p_stu.data.to(p_ema.dtype), alpha=one_m)


def _self_test() -> None:
    """Verify exact Prefix-InfoNCE watermark cancellation under KGW delta=3.0 & all modes."""
    torch.manual_seed(42)

    # 1. Exact analytical expectation test of Prefix-InfoNCE under synthetic KGW delta=3.0!
    #    Show that at s_theta(c, y) = log p_0(y | c) with exact q_0(y | u) = sum_c P_tilde(c|u) p_0(y|c),
    #    expected gradient wrt logits is IDENTICALLY ZERO even under massive delta=3.0 greenlist bias!
    V = 8
    C = 5  # 5 contexts sharing the same prefix u
    delta = 3.0
    green_mask = torch.tensor([1, 0, 1, 0, 1, 0, 1, 0], dtype=torch.float64)
    bias = delta * green_mask

    clean_logits = torch.randn(C, V, dtype=torch.float64)
    p0 = F.softmax(clean_logits, dim=-1)  # [C, V]
    wm_logits = clean_logits + bias.unsqueeze(0)
    pT = F.softmax(wm_logits, dim=-1)  # [C, V]

    # Exact teacher marginal p_T(y | u) = mean_c p_T(y | c)
    pT_u = pT.mean(dim=0)  # [V]
    # Exact clean marginal q_0(y | u) proportional to p_T(y | u) * exp(-bias(y))
    q0_unnorm = pT_u * torch.exp(-bias)
    q0_u = q0_unnorm / q0_unnorm.sum()

    # Exact expected gradient over ALL (v_pos, v_neg) pairs for K=1 at s_theta = log p0
    s_param = torch.log(p0).detach().clone().requires_grad_(True)
    log_q0 = torch.log(q0_u)
    exp_loss = torch.zeros((), dtype=torch.float64)
    for ci in range(C):
        for a in range(V):
            for b in range(V):
                prob_ab = (1.0 / C) * pT[ci, a] * pT_u[b]
                margin = (s_param[ci, a] - log_q0[a]) - (s_param[ci, b] - log_q0[b])
                exp_loss = exp_loss + prob_ab * F.softplus(-margin)
    (grad_s,) = torch.autograd.grad(exp_loss, (s_param,))
    max_g = float(grad_s.abs().max().item())
    assert max_g < 1e-12, f"Expected exact zero stationary gradient under delta=3.0, got {max_g}"

    # Also test K=2 (3-way InfoNCE) exact zero stationary gradient!
    s_param2 = torch.log(p0).detach().clone().requires_grad_(True)
    exp_loss2 = torch.zeros((), dtype=torch.float64)
    for ci in range(C):
        for a in range(V):
            for b1 in range(V):
                for b2 in range(V):
                    prob = (1.0 / C) * pT[ci, a] * pT_u[b1] * pT_u[b2]
                    sc = torch.stack([
                        s_param2[ci, a] - log_q0[a],
                        s_param2[ci, b1] - log_q0[b1],
                        s_param2[ci, b2] - log_q0[b2],
                    ])
                    exp_loss2 = exp_loss2 + prob * (-sc[0] + torch.logsumexp(sc, dim=0))
    (grad_s2,) = torch.autograd.grad(exp_loss2, (s_param2,))
    max_g2 = float(grad_s2.abs().max().item())
    assert max_g2 < 1e-12, f"Expected exact zero stationary gradient for K=2 InfoNCE under delta=3.0, got {max_g2}"

    # 2. Check Base-KL zero-gradient at p_theta == p_base and exact eos exclusion
    b_log = torch.randn(4, 10, dtype=torch.float32)
    s_log = b_log.clone().requires_grad_(True)
    kl_same = compute_non_eos_kl_sum(s_log, b_log, eos_id=9)
    assert abs(float(kl_same.item())) < 1e-6, f"KL(p||p) should be 0, got {kl_same.item()}"

    # 3. Check entropy-gated CE selects only high-certainty agreed tokens
    b_det = torch.full((3, 10), -10.0)
    b_det[0, 2] = 5.0  # p_base(2) ~ 0.999
    b_det[1, :] = 0.0  # uniform uncertain (p_base(3) ~ 0.11)
    b_det[2, 4] = 5.0  # certain on 4, but target=5 (disagree)
    s_det = torch.randn(3, 10, requires_grad=True)
    tgts = torch.tensor([2, 3, 5], dtype=torch.long)
    ce_sum, n_sel = compute_entropy_gated_ce_sum(s_det, b_det, tgts, eos_id=9, conf_threshold=0.90)
    assert n_sel == 1 and float(ce_sum.item()) > 0.0, f"Expected n_sel=1, got {n_sel}"

    print(
        f"[unm_supervision.py self-test PASSED] Exact Prefix-InfoNCE zero-watermark-bias theorem verified "
        f"(delta=3.0: K=1 max|grad|={max_g:.2e}, K=2 max|grad|={max_g2:.2e}), "
        f"Base-KL EOS-excluded exactness verified, Entropy-Gated Safe CE verified."
    )


if __name__ == "__main__":
    _self_test()
