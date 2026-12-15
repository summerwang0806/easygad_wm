"""Canonical KGW (Kirchenbauer et al.) watermark for vLLM (supports n >= 1 context windows).

For ``context_width == 1`` (default), uses the exact legacy ``simple_1`` seeding scheme:
``(hash_key * previous_token_id) % (2**63 - 1)`` for bit-exact backwards compatibility.
For ``context_width >= 2``, supports:
  - ``seeding_scheme="concat"`` (default): full n-gram BLAKE2b-64 hash over
    ``(hash_key, prev_{t-n+1}, ..., prev_t)`` (strictly depends on all n context tokens).
  - ``seeding_scheme="minhash"``: hashes ``min(window)`` using ``simple_1``.
"""

from __future__ import annotations

import hashlib
import math
import struct
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class KGWConfig:
    gamma: float = 0.25
    delta: float = 2.0
    hash_key: int = 15_485_863
    context_width: int = 1
    seeding_scheme: str = "concat"

    def validate(self) -> None:
        if not 0.0 < self.gamma < 1.0:
            raise ValueError(f"gamma must be in (0, 1), got {self.gamma}")
        if self.delta <= 0.0:
            raise ValueError(f"delta must be positive, got {self.delta}")
        if self.hash_key <= 0:
            raise ValueError("hash_key must be a positive integer")
        if self.context_width < 1:
            raise ValueError(f"context_width must be >= 1, got {self.context_width}")
        if self.seeding_scheme not in ("concat", "minhash"):
            raise ValueError(f"seeding_scheme must be 'concat' or 'minhash', got {self.seeding_scheme!r}")


def kgw_context_seed(
    context_window: tuple[int, ...] | list[int] | int,
    hash_key: int,
    seeding_scheme: str = "concat",
) -> int:
    """Deterministic 63-bit PRNG seed for an n-gram context window.

    Preserves exact ``simple_1`` seed ``(hash_key * prev) % (2**63 - 1)`` when
    ``len(context_window) == 1`` or ``seeding_scheme == 'minhash'``.
    """
    if isinstance(context_window, int):
        return (int(hash_key) * int(context_window)) % (2**63 - 1)
    n = len(context_window)
    if n == 0:
        raise ValueError("context_window must be non-empty")
    if n == 1:
        return (int(hash_key) * int(context_window[0])) % (2**63 - 1)
    if seeding_scheme == "minhash":
        return (int(hash_key) * int(min(context_window))) % (2**63 - 1)
    # Full n-gram concat hash (order-sensitive, collision-free across all n tokens)
    payload = struct.pack("<Q" + "q" * n, int(hash_key) & ((1 << 64) - 1), *(int(t) for t in context_window))
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    val = int.from_bytes(digest, "little") & ((1 << 63) - 1)
    return val if val > 0 else 1


class KGWLogitsProcessor:
    """vLLM-compatible KGW logits processor supporting context_width >= 1.

    The three-argument call signature is intentional: vLLM then supplies both
    prompt token IDs and already generated token IDs. This lets the first output
    tokens use the trailing prompt tokens as their KGW context window.
    """

    def __init__(self, vocab_size: int, config: KGWConfig):
        config.validate()
        if vocab_size <= 1:
            raise ValueError(f"vocab_size must be > 1, got {vocab_size}")
        self.vocab_size = int(vocab_size)
        self.gamma = float(config.gamma)
        self.delta = float(config.delta)
        self.hash_key = int(config.hash_key)
        self.context_width = int(config.context_width)
        self.seeding_scheme = str(config.seeding_scheme)
        self.greenlist_size = max(1, int(self.vocab_size * self.gamma))

    def _seed(self, context_window: tuple[int, ...] | int) -> int:
        return kgw_context_seed(context_window, self.hash_key, self.seeding_scheme)

    def _greenlist(self, context_window: tuple[int, ...] | int, device: torch.device) -> torch.Tensor:
        generator = torch.Generator(device=device)
        generator.manual_seed(self._seed(context_window))
        return torch.randperm(
            self.vocab_size,
            device=device,
            generator=generator,
        )[: self.greenlist_size]

    def _extract_window(
        self,
        prompt_token_ids: list[int],
        generated_token_ids: list[int],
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
        ctx = self._extract_window(prompt_token_ids, generated_token_ids)
        if ctx is None:
            return logits
        green_ids = self._greenlist(ctx, logits.device)
        logits[green_ids] += self.delta
        return logits


def kgw_score(
    prompt_token_ids: list[int],
    generated_token_ids: list[int],
    vocab_size: int,
    config: KGWConfig,
    max_tokens: int | None = None,
    device: str | torch.device | None = None,
    include_deduplicated: bool = False,
    greenlist_cache: OrderedDict | None = None,
) -> dict[str, float | int | None]:
    """Return green-token count, fraction, and one-sided KGW z-score (supports n >= 1)."""

    processor = KGWLogitsProcessor(vocab_size=vocab_size, config=config)
    tokens = generated_token_ids[:max_tokens] if max_tokens else generated_token_ids
    if not tokens:
        result = {"num_tokens": 0, "green_tokens": 0, "green_fraction": 0.0, "z_score": 0.0}
        if include_deduplicated:
            result.update(p_value=None, dedup_num_tokens=0, dedup_green_tokens=0,
                          dedup_green_fraction=0.0, dedup_z_score=None, dedup_p_value=None)
        return result

    # torch CPU and CUDA generators intentionally use different algorithms.
    # Detection must therefore reproduce the CUDA green lists used at generation.
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    w = int(config.context_width)
    # Build stream of (context_key, target_token) aligned with KGWLogitsProcessor.__call__.
    ctx_target_pairs: list[tuple[tuple[int, ...] | int, int]] = []
    if w == 1:
        previous = int(prompt_token_ids[-1]) if prompt_token_ids else int(tokens[0])
        for token_id in tokens:
            t_int = int(token_id)
            ctx_target_pairs.append((previous, t_int))
            previous = t_int
    else:
        full_stream = [int(t) for t in prompt_token_ids] + [int(t) for t in tokens]
        p_len = len(prompt_token_ids)
        for idx, token_id in enumerate(tokens):
            pos = p_len + idx
            if pos < w:
                continue
            win = tuple(full_stream[pos - w : pos])
            ctx_target_pairs.append((win, int(token_id)))

    if not ctx_target_pairs:
        result = {"num_tokens": 0, "green_tokens": 0, "green_fraction": 0.0, "z_score": 0.0}
        if include_deduplicated:
            result.update(p_value=None, dedup_num_tokens=0, dedup_green_tokens=0,
                          dedup_green_fraction=0.0, dedup_z_score=None, dedup_p_value=None)
        return result

    green_count = 0
    if include_deduplicated:
        pairs = Counter(ctx_target_pairs)
        by_context = defaultdict(list)
        for context, token in pairs:
            by_context[context].append(token)
        dedup_green_count = 0
        for context, next_tokens in by_context.items():
            key = (vocab_size, config.gamma, config.hash_key, w, config.seeding_scheme, str(device), context)
            mask = greenlist_cache.get(key) if greenlist_cache is not None else None
            if mask is None:
                mask = torch.zeros(vocab_size, dtype=torch.bool, device=device)
                mask[processor._greenlist(context, device)] = True
                if greenlist_cache is not None:
                    greenlist_cache[key] = mask
                    if len(greenlist_cache) > 256:
                        greenlist_cache.popitem(last=False)
            elif greenlist_cache is not None:
                greenlist_cache.move_to_end(key)
            flags = mask[torch.tensor(next_tokens, dtype=torch.long, device=device)].tolist()
            for token, is_green in zip(next_tokens, flags):
                if is_green:
                    green_count += pairs[(context, token)]
                    dedup_green_count += 1
    else:
        for context, token_id in ctx_target_pairs:
            green_ids = processor._greenlist(context, device)
            if bool((green_ids == int(token_id)).any()):
                green_count += 1

    n = len(ctx_target_pairs)
    expected = config.gamma * n
    variance = n * config.gamma * (1.0 - config.gamma)
    z_score = (green_count - expected) / math.sqrt(variance)
    result = {
        "num_tokens": n,
        "green_tokens": green_count,
        "green_fraction": green_count / n,
        "z_score": z_score,
    }
    if include_deduplicated:
        dedup_n = len(pairs)
        dedup_z = (dedup_green_count - config.gamma * dedup_n) / math.sqrt(
            dedup_n * config.gamma * (1.0 - config.gamma)
        )
        result.update(
            p_value=0.5 * math.erfc(z_score / math.sqrt(2.0)),
            dedup_num_tokens=dedup_n,
            dedup_green_tokens=dedup_green_count,
            dedup_green_fraction=dedup_green_count / dedup_n,
            dedup_z_score=dedup_z,
            dedup_p_value=0.5 * math.erfc(dedup_z / math.sqrt(2.0)),
        )
    return result
