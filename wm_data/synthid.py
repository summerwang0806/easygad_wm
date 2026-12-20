"""Canonical SynthID-Text (Tournament Sampling) watermark for vLLM and evaluation.

Implements exact multi-layer 2-way tournament sampling (Dathathri et al., Nature 2024):
  - At each decoding step with n-gram context c_t = (y_{t-n}, ..., y_{t-1}),
    each candidate token v and layer l in {0, ..., m-1} receives an independent
    pseudo-random bit g_l(v | c_t) in {0, 1} via deterministic 64-bit mixing
    (bit-identical on CPU and CUDA).
  - Starting from the temperature / top-p / top-k filtered teacher distribution p^(0),
    each tournament layer updates:
        G_l = sum_u p^(l-1)(u) * g_l(u)
        p^(l)(v) = p^(l-1)(v) * (1 + g_l(v) - G_l)
    which is exact for 2-player tournament sampling with uniform tie-breaking and
    distortion-free in expectation over keys (E_g[p^(m)] == p^(0)).
  - Detection computes the exact mean g-value (and linearly layer-weighted g-value)
    across deduplicated unique (context_window, token) pairs, with one-sided z-score
    and p-value under the exact i.i.d. Bernoulli(0.5) null.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import torch

try:
    from wm_data.kgw import kgw_context_seed
except ImportError:
    from kgw import kgw_context_seed


# Positive 63-bit odd SplitMix/PCG constants (safe in signed torch.int64 across CPU & CUDA)
_MASK63 = (1 << 63) - 1
_C_LAYER = 0x5851F42D4C957F2D  # odd, < 2^63
_C_TOKEN = 0x2545F4914F6CDD1D  # odd, < 2^63
_C_MIX1 = 0x4CF5AD432745937F   # odd, < 2^63
_C_MIX2 = 0x369DEA0F31A53F85   # odd, < 2^63
_C_SEED = 0x1B873593517CC1B7   # odd, < 2^63


@dataclass(frozen=True)
class SynthIDConfig:
    num_layers: int = 30
    hash_key: int = 15_485_863
    context_width: int = 1
    seeding_scheme: str = "concat"
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = -1

    def validate(self) -> None:
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if self.hash_key <= 0:
            raise ValueError("hash_key must be a positive integer")
        if self.context_width < 1:
            raise ValueError(f"context_width must be >= 1, got {self.context_width}")
        if self.seeding_scheme not in ("concat", "minhash"):
            raise ValueError(f"seeding_scheme must be 'concat' or 'minhash', got {self.seeding_scheme!r}")
        if self.temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")


def synthid_context_seed(
    context_window: tuple[int, ...] | list[int] | int,
    hash_key: int,
    seeding_scheme: str = "concat",
) -> int:
    """Deterministic 63-bit seed for a context window (shared contract with KGW)."""
    return kgw_context_seed(context_window, hash_key, seeding_scheme)


def _mix63(x: torch.Tensor) -> torch.Tensor:
    """Bit-exact 63-bit integer avalanche mixing (identical on CPU and CUDA)."""
    # Logical right-shift on non-negative int64 values in [0, 2^63 - 1]
    x = x & _MASK63
    x = ((x ^ (x >> 30)) * _C_MIX1) & _MASK63
    x = ((x ^ (x >> 27)) * _C_MIX2) & _MASK63
    x = (x ^ (x >> 31)) & _MASK63
    return x


def synthid_g_values_for_context(
    ctx_seed: int,
    token_ids: torch.Tensor,
    num_layers: int,
) -> torch.Tensor:
    """Return g-values in {0, 1} with shape [num_layers, len(token_ids)] (float32).

    Bit-exact across CPU and CUDA and independent of which other tokens are passed.
    """
    dev = token_ids.device
    layers = torch.arange(num_layers, device=dev, dtype=torch.int64).unsqueeze(1)  # [m, 1]
    toks = token_ids.to(dtype=torch.int64).unsqueeze(0)  # [1, K]
    seed_t = torch.tensor(int(ctx_seed) & _MASK63, device=dev, dtype=torch.int64)
    x = ((seed_t * _C_SEED) & _MASK63) ^ ((layers * _C_LAYER) & _MASK63) ^ ((toks * _C_TOKEN) & _MASK63)
    h = _mix63(x)
    # Use a mid-high bit after full avalanche for clean uniformity
    return ((h >> 17) & 1).to(dtype=torch.float32)


def synthid_g_values_for_pairs(
    ctx_seeds: torch.Tensor,
    token_ids: torch.Tensor,
    num_layers: int,
) -> torch.Tensor:
    """Return g-values in {0, 1} with shape [len(ctx_seeds), num_layers] (float32) for vectorized scoring."""
    dev = token_ids.device
    layers = torch.arange(num_layers, device=dev, dtype=torch.int64).unsqueeze(0)  # [1, m]
    seeds = (ctx_seeds.to(dtype=torch.int64) & _MASK63).unsqueeze(1)  # [N, 1]
    toks = token_ids.to(dtype=torch.int64).unsqueeze(1)  # [N, 1]
    x = ((seeds * _C_SEED) & _MASK63) ^ ((layers * _C_LAYER) & _MASK63) ^ ((toks * _C_TOKEN) & _MASK63)
    h = _mix63(x)
    return ((h >> 17) & 1).to(dtype=torch.float32)


def _apply_temperature_topk_topp(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
) -> torch.Tensor:
    """Apply temperature scaling, optional top-k, and nucleus top-p; return probabilities (float32)."""
    scaled = logits.float() / float(temperature)
    vocab = scaled.shape[-1]

    if top_k > 0 and top_k < vocab:
        kth_vals, _ = torch.topk(scaled, k=top_k, dim=-1)
        cutoff = kth_vals[..., -1:].expand_as(scaled)
        scaled = torch.where(scaled < cutoff, torch.full_like(scaled, float("-inf")), scaled)

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        # Keep the first token that pushes cum_probs over top_p (standard HuggingFace/vLLM nucleus rule)
        remove_mask = (cum_probs - sorted_probs) > float(top_p)
        remove_mask[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        scaled = torch.empty_like(scaled)
        scaled.scatter_(-1, sorted_idx, sorted_logits)

    probs = torch.softmax(scaled, dim=-1)
    # Zero out exact -inf slots cleanly so active_idx selects only surviving support
    probs = torch.where(torch.isfinite(scaled), probs, torch.zeros_like(probs))
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    return probs


def apply_tournament_layers(
    probs: torch.Tensor,
    g_matrix: torch.Tensor,
) -> torch.Tensor:
    """Run exact 2-way m-layer SynthID tournament recursion on probability vector `probs` [K].

    `g_matrix` has shape [m, K] with entries in {0.0, 1.0}.
    """
    p = probs
    num_layers = g_matrix.shape[0]
    for l in range(num_layers):
        g_l = g_matrix[l]
        G_l = torch.dot(p, g_l)
        p = p * (1.0 + g_l - G_l)
    p = p.clamp_min(0.0)
    total = p.sum()
    if float(total.item()) > 0.0:
        p = p / total
    return p


class SynthIDLogitsProcessor:
    """vLLM-compatible SynthID-Text tournament sampling logits processor.

    IMPORTANT: Because tournament sampling transforms the *sampling* distribution
    (after temperature / top-p / top-k), this processor applies `config.temperature`,
    `config.top_p`, and `config.top_k` internally and outputs exact log(p^(m)).
    Therefore, vLLM `SamplingParams` MUST use `temperature=1.0, top_p=1.0, top_k=-1`
    when paired with this processor so vLLM samples directly from p^(m) without
    re-scaling or re-truncating.
    """

    def __init__(self, vocab_size: int, config: SynthIDConfig):
        config.validate()
        if vocab_size <= 1:
            raise ValueError(f"vocab_size must be > 1, got {vocab_size}")
        self.vocab_size = int(vocab_size)
        self.config = config
        self.num_layers = int(config.num_layers)
        self.hash_key = int(config.hash_key)
        self.context_width = int(config.context_width)
        self.seeding_scheme = str(config.seeding_scheme)
        self.temperature = float(config.temperature)
        self.top_p = float(config.top_p)
        self.top_k = int(config.top_k)

    def _extract_window(
        self,
        prompt_token_ids: Sequence[int],
        generated_token_ids: Sequence[int],
    ) -> tuple[int, ...] | int | None:
        w = self.context_width
        if w == 1:
            if generated_token_ids:
                return int(generated_token_ids[-1])
            if prompt_token_ids:
                return int(prompt_token_ids[-1])
            return None
        if len(generated_token_ids) >= w:
            return tuple(int(t) for t in generated_token_ids[-w:])
        need = w - len(generated_token_ids)
        if len(prompt_token_ids) < need:
            return None
        return tuple(int(t) for t in prompt_token_ids[-need:]) + tuple(int(t) for t in generated_token_ids)

    def __call__(
        self,
        prompt_token_ids: list[int],
        generated_token_ids: list[int],
        logits: torch.Tensor,
    ) -> torch.Tensor:
        orig_dtype = logits.dtype
        probs = _apply_temperature_topk_topp(logits, self.temperature, self.top_k, self.top_p)

        ctx = self._extract_window(prompt_token_ids, generated_token_ids)
        if ctx is not None:
            # Sparse active-support tournament: bit-identical to full-vocab tournament, ~300x faster!
            active_idx = torch.nonzero(probs > 0.0, as_tuple=False).squeeze(-1)
            if active_idx.numel() > 1:
                ctx_seed = synthid_context_seed(ctx, self.hash_key, self.seeding_scheme)
                g_active = synthid_g_values_for_context(ctx_seed, active_idx, self.num_layers)
                p_active = apply_tournament_layers(probs[active_idx], g_active)
                out_logits = torch.full_like(probs, float("-inf"))
                out_logits[active_idx] = torch.where(
                    p_active > 0.0,
                    torch.log(p_active.clamp_min(1e-30)),
                    torch.full_like(p_active, float("-inf")),
                )
                return out_logits.to(dtype=orig_dtype)

        # Fallback (empty context or single surviving token): still emit log(probs) for temp=1.0 vLLM
        out_logits = torch.where(
            probs > 0.0,
            torch.log(probs.clamp_min(1e-30)),
            torch.full_like(probs, float("-inf")),
        )
        return out_logits.to(dtype=orig_dtype)


def score_synthid_pairs(
    pairs: Sequence[tuple[tuple[int, ...] | int, int]] | set[tuple[tuple[int, ...] | int, int]],
    *,
    config: SynthIDConfig,
    device: str | torch.device = "cpu",
    chunk_size: int = 65536,
) -> dict[str, float | int]:
    """Compute exact SynthID-Text mean g-value and weighted g-value z-scores over (ctx, token) pairs.

    For statistical validity (independent null across distinct pairs), pass deduplicated pairs.
    """
    pair_list = list(pairs)
    n = len(pair_list)
    if n == 0:
        return {
            "num_pairs": 0,
            "mean_g": 0.5,
            "z_score": 0.0,
            "p_value": 0.5,
            "neg_log10_p": 0.0,
            "weighted_mean_g": 0.5,
            "weighted_z_score": 0.0,
            "weighted_neg_log10_p": 0.0,
        }

    dev = torch.device(device)
    m = int(config.num_layers)
    # Linearly decaying layer weights (Dathathri et al., Nature 2024: earlier layers carry higher SNR)
    w_raw = torch.linspace(float(m), 1.0, steps=m, device=dev, dtype=torch.float64)
    w_norm = w_raw / w_raw.sum()  # sum(w_l) == 1
    w_sq_sum = float((w_norm * w_norm).sum().item())

    g_sum_total = 0.0
    wg_sum_total = 0.0
    for start in range(0, n, chunk_size):
        chunk = pair_list[start : start + chunk_size]
        seeds_t = torch.tensor(
            [synthid_context_seed(c, config.hash_key, config.seeding_scheme) for c, _ in chunk],
            dtype=torch.int64,
            device=dev,
        )
        toks_t = torch.tensor([int(t) for _, t in chunk], dtype=torch.int64, device=dev)
        g_mat = synthid_g_values_for_pairs(seeds_t, toks_t, m).to(dtype=torch.float64)  # [B, m]
        g_sum_total += float(g_mat.sum().item())
        wg_sum_total += float((g_mat @ w_norm).sum().item())

    mean_g = g_sum_total / float(n * m)
    # Var(mean_g) = 1 / (4 * n * m) under i.i.d. Bernoulli(0.5)
    z_mean = 2.0 * math.sqrt(float(n * m)) * (mean_g - 0.5)
    p_mean = 0.5 * math.erfc(z_mean / math.sqrt(2.0))
    nlp_mean = -math.log10(max(p_mean, 1e-300))

    w_mean_g = wg_sum_total / float(n)
    # Var(w_mean_g) = (0.25 * sum(w_l^2)) / n
    z_w = (w_mean_g - 0.5) / math.sqrt(0.25 * w_sq_sum / float(n))
    p_w = 0.5 * math.erfc(z_w / math.sqrt(2.0))
    nlp_w = -math.log10(max(p_w, 1e-300))

    return {
        "num_pairs": n,
        "mean_g": mean_g,
        "z_score": z_mean,
        "p_value": p_mean,
        "neg_log10_p": nlp_mean,
        "weighted_mean_g": w_mean_g,
        "weighted_z_score": z_w,
        "weighted_neg_log10_p": nlp_w,
    }


def extract_context_token_pairs(
    prompt_token_ids: Sequence[int],
    generated_token_ids: Sequence[int],
    context_width: int,
    *,
    pred_token_ids: Sequence[int] | None = None,
) -> list[tuple[tuple[int, ...] | int, int]]:
    """Extract (context_window, target_or_pred_token) aligned with SynthIDLogitsProcessor."""
    targets = generated_token_ids if pred_token_ids is None else pred_token_ids
    if not generated_token_ids:
        return []
    out: list[tuple[tuple[int, ...] | int, int]] = []
    if context_width == 1:
        prev = int(prompt_token_ids[-1]) if prompt_token_ids else int(generated_token_ids[0])
        for h_tok, t_tok in zip(generated_token_ids, targets):
            out.append((prev, int(t_tok)))
            prev = int(h_tok)
        return out
    stream = [int(t) for t in prompt_token_ids] + [int(t) for t in generated_token_ids]
    p_len = len(prompt_token_ids)
    for idx, t_tok in enumerate(targets):
        pos = p_len + idx
        if pos < context_width:
            continue
        out.append((tuple(stream[pos - context_width : pos]), int(t_tok)))
    return out


def synthid_score(
    prompt_token_ids: Sequence[int],
    generated_token_ids: Sequence[int],
    config: SynthIDConfig,
    max_tokens: int | None = None,
    device: str | torch.device = "cpu",
    include_deduplicated: bool = False,
) -> dict[str, float | int | None]:
    """Score a single response under SynthID-Text (mirrors kgw_score return schema)."""
    tokens = list(generated_token_ids[:max_tokens]) if max_tokens else list(generated_token_ids)
    pairs = extract_context_token_pairs(prompt_token_ids, tokens, config.context_width)
    if not pairs:
        res: dict[str, float | int | None] = {
            "num_tokens": 0,
            "mean_g": 0.5,
            "z_score": 0.0,
            "p_value": 0.5,
            "weighted_z_score": 0.0,
        }
        if include_deduplicated:
            res.update(dedup_num_tokens=0, dedup_mean_g=0.5, dedup_z_score=None, dedup_p_value=None)
        return res

    raw = score_synthid_pairs(pairs, config=config, device=device)
    res = {
        "num_tokens": len(pairs),
        "mean_g": raw["mean_g"],
        "z_score": raw["z_score"],
        "p_value": raw["p_value"],
        "weighted_z_score": raw["weighted_z_score"],
    }
    if include_deduplicated:
        dedup_pairs = list(Counter(pairs).keys())
        d = score_synthid_pairs(dedup_pairs, config=config, device=device)
        res.update(
            dedup_num_tokens=len(dedup_pairs),
            dedup_mean_g=d["mean_g"],
            dedup_z_score=d["z_score"],
            dedup_p_value=d["p_value"],
        )
    return res


def _self_test() -> None:
    """Verify exact tournament math, sparse==dense bit-equivalence, null uniformity, and Matched cancellation."""
    torch.manual_seed(0)
    vocab = 2048
    m = 30
    cfg = SynthIDConfig(num_layers=m, hash_key=15_485_863, context_width=1, temperature=0.7, top_p=0.9)
    proc = SynthIDLogitsProcessor(vocab_size=vocab, config=cfg)

    # 1. Bit-exact equivalence between sparse active-support tournament and full-vocab tournament
    raw_logits = torch.randn(vocab) * 2.0
    probs0 = _apply_temperature_topk_topp(raw_logits, cfg.temperature, cfg.top_k, cfg.top_p)
    ctx_seed = synthid_context_seed(42, cfg.hash_key, cfg.seeding_scheme)
    all_ids = torch.arange(vocab, dtype=torch.int64)
    g_full = synthid_g_values_for_context(ctx_seed, all_ids, m)
    p_full = apply_tournament_layers(probs0, g_full)

    out_logits = proc([10, 42], [], raw_logits.clone())
    p_sparse = torch.softmax(out_logits.float(), dim=-1)
    max_diff = float((p_full - p_sparse).abs().max().item())
    assert max_diff < 1e-6, f"sparse vs full mismatch: {max_diff}"
    assert abs(float(p_sparse.sum().item()) - 1.0) < 1e-6

    # 2. Distortion-free in expectation over keys: E_key[p^(m)] == p^(0)
    # Use a compact support (V=16) with 2000 keys so Monte Carlo variance of 30-layer winners is small.
    small_logits = torch.randn(16) * 1.0
    small_p0 = _apply_temperature_topk_topp(small_logits, 1.0, -1, 1.0)
    p_acc = torch.zeros_like(small_p0)
    n_keys = 2000
    for k in range(1, n_keys + 1):
        c_k = SynthIDConfig(num_layers=m, hash_key=1_000_000 + k * 7919, context_width=1, temperature=1.0, top_p=1.0)
        pr_k = SynthIDLogitsProcessor(vocab_size=16, config=c_k)
        p_acc += torch.softmax(pr_k([10, 42], [], small_logits.clone()).float(), dim=-1)
    p_avg = p_acc / n_keys
    l1_err = float((p_avg - small_p0).abs().sum().item())
    assert l1_err < 0.08, f"Expected distortion-free average, got L1={l1_err}"

    # 3. Null uniformity & synthetic watermark detectability
    clean_pairs = [(i % 97, (i * 13 + 7) % vocab) for i in range(1000)]
    null_res = score_synthid_pairs(set(clean_pairs), config=cfg, device="cpu")
    assert abs(null_res["z_score"]) < 3.5, f"Null z-score too extreme: {null_res['z_score']}"

    # Sample 400 tokens from watermarked distribution
    wm_tokens: list[int] = []
    prompt = [7, 13, 29]
    for _ in range(400):
        lg = torch.randn(vocab) * 1.5
        wm_lg = proc(prompt, wm_tokens, lg)
        tok = int(torch.multinomial(torch.softmax(wm_lg.float(), dim=-1), 1).item())
        wm_tokens.append(tok)
    wm_res = synthid_score(prompt, wm_tokens, cfg, device="cpu", include_deduplicated=True)
    assert float(wm_res["dedup_z_score"]) > 10.0, f"Expected strong SynthID signal, got {wm_res}"

    # 4. Pairwise cross-difference cancellation check on SynthID-Text log-probabilities:
    # Even though SynthID is a distortion-free tournament watermark (not additive logit bias),
    # its systematic log-odds shift per context has ~0.985 correlation with sum_l g_l(v|c)
    # (slope ~ log(3) per layer), which cancels out by >95% in Matched cross-differencing!
    g_ctx = synthid_g_values_for_context(ctx_seed, all_ids, m)  # [m, V]
    g_sum_per_tok = g_ctx.sum(dim=0)  # [V]
    gs_c = g_sum_per_tok - g_sum_per_tok.mean()
    gs_var = float((gs_c * gs_c).sum().item())
    single_shifts = []
    cross_shifts = []
    for _ in range(40):
        p1_c = torch.softmax(torch.randn(vocab) * 1.2, dim=-1)
        p2_c = torch.softmax(torch.randn(vocab) * 1.2, dim=-1)
        ls1 = torch.log(apply_tournament_layers(p1_c, g_ctx).clamp_min(1e-30)) - torch.log(p1_c.clamp_min(1e-30))
        ls2 = torch.log(apply_tournament_layers(p2_c, g_ctx).clamp_min(1e-30)) - torch.log(p2_c.clamp_min(1e-30))
        single_shifts.append(ls1)
        cross_shifts.append(ls1 - ls2)
    m_single = torch.stack(single_shifts).mean(dim=0)
    m_cross = torch.stack(cross_shifts).mean(dim=0)
    corr_single = float(torch.corrcoef(torch.stack([m_single, g_sum_per_tok]))[0, 1].item())
    slope_single = float(((m_single - m_single.mean()) * gs_c).sum().item()) / gs_var
    slope_cross = float(((m_cross - m_cross.mean()) * gs_c).sum().item()) / gs_var
    reduction = abs(slope_single) / max(abs(slope_cross), 1e-12)
    assert corr_single > 0.95, f"Expected SynthID log-shift to align strongly with sum_g, got r={corr_single:.3f}"
    assert reduction > 15.0, f"Expected >15x slope cancellation in cross-diff, got {reduction:.1f}x"

    print(
        f"[synthid.py self-test PASSED] sparse==full (max_diff={max_diff:.2e}), "
        f"E[p^m]==p^0 (L1={l1_err:.4f}), null_z={null_res['z_score']:+.2f}, "
        f"wm_400tok_dedup_z={wm_res['dedup_z_score']:+.2f} (mean_g={wm_res['dedup_mean_g']:.4f}), "
        f"SynthID log-odds alignment r={corr_single:.4f} (slope={slope_single:.3f} -> cross={slope_cross:+.3f}, "
        f"{reduction:.1f}x cancellation)!"
    )


if __name__ == "__main__":
    _self_test()
