"""Watermark-blind Horizon-Shifted Multi-Token Prediction (M3-MTP).

Branches a disposable auxiliary transformer layer (+ final norm) from the
penultimate backbone representation h^{(L-1)} to predict y_{t+k} (k >= 2)
through a detached LM head. Because k >= 2 keeps the immediate n-gram watermark
key token y_{t+k-1} strictly outside the causal receptive field of h_t, and
neither the real last layer T_L nor the output head W_lm receives M3 gradients,
the shared trunk 1..L-1 gains full-vocabulary multi-step semantic and reasoning
supervision without contaminating the k=1 output head.
"""
from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
from typing import Any

import torch
from torch.nn import functional as F


class _ChunkedDetachedCE(torch.autograd.Function):
    """Exact non-EOS full-vocabulary CE with detached linear head and O(chunk * V) VRAM.

    Saves only the hidden-space gradient dL/dh [M, D] instead of [M, V] logits,
    guaranteeing zero gradient into W_lm / b_lm across all micro-batches.
    """

    @staticmethod
    def forward(ctx, hidden: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None,
                targets: torch.Tensor, eos_id: int):
        if hidden.ndim != 2 or targets.ndim != 1 or hidden.size(0) != targets.size(0):
            raise ValueError("Expected hidden [M, D] and targets [M]")
        if not 0 <= eos_id < weight.size(0):
            raise ValueError(f"Invalid eos_id={eos_id} for vocab size {weight.size(0)}")
        w_det = weight.detach()
        b_det = None if bias is None else bias.detach()
        grad_h = torch.empty_like(hidden)
        total = hidden.new_zeros((), dtype=torch.float32)

        for start in range(0, hidden.size(0), 64):
            sl = slice(start, start + 64)
            h_c = hidden[sl].detach()
            tgt_c = targets[sl]
            logits = F.linear(h_c.to(w_det.dtype), w_det, b_det).float()
            logits[:, eos_id] = -torch.inf
            logp = logits.log_softmax(-1)
            idx = torch.arange(tgt_c.size(0), device=hidden.device)
            total.add_((-logp[idx, tgt_c]).sum())
            dlogits = logp.exp()
            dlogits[idx, tgt_c] -= 1.0
            dlogits[:, eos_id] = 0.0
            dh = torch.matmul(dlogits.to(w_det.dtype), w_det)
            grad_h[sl] = dh.to(hidden.dtype)

        ctx.save_for_backward(grad_h)
        return total

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, scale: torch.Tensor):
        (grad_h,) = ctx.saved_tensors
        return scale.to(grad_h.dtype) * grad_h, None, None, None, None


def _resolve_backbone_tail(model: torch.nn.Module) -> tuple[torch.nn.Module, torch.nn.Module | None]:
    """Return (last_decoder_layer, final_norm) for standard CausalLM architectures."""
    base = getattr(model, "model", None) or getattr(model, "transformer", None)
    if base is None:
        raise ValueError("HorizonMTP requires a causal LM exposing .model or .transformer")
    layers = getattr(base, "layers", None) or getattr(base, "h", None)
    if layers is None or len(layers) < 2:
        raise ValueError("HorizonMTP requires at least 2 transformer layers")
    norm = getattr(base, "norm", None) or getattr(base, "ln_f", None)
    return layers[-1], norm


def build_mtp_targets(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    eos_id: int,
    *,
    horizon: int,
    prefix_len: int,
    allowed_targets: set[tuple[int, int]] | None = None,
) -> tuple[list[int], list[int], list[int], int]:
    """Collect (row, hidden_col, target_token) for horizon-shifted prediction.

    Hidden state at `hidden_col = t` has observed `input_ids[row, :t+1]`.
    Its target is `labels[row, t + horizon]` (= `input_ids[row, t + horizon]`),
    so `input_ids[row, t + 1 .. t + horizon - 1]` — including the target's
    immediate watermark key token `t + horizon - 1` — lie strictly outside the
    causal receptive field of `hidden_col`.

    Explicitly excludes:
      - prompt/ignored targets (`labels == -100`) and EOS targets (`== eos_id`);
      - spans crossing an EOS token;
      - rare positions where the target's n-gram prefix equals the current
        position's n-gram prefix (`prefix_collision_skipped`).
    """
    if horizon < 2:
        raise ValueError(f"HorizonMTP requires horizon >= 2, got {horizon}")
    if prefix_len < 1:
        raise ValueError(f"prefix_len must be >= 1, got {prefix_len}")

    ids_cpu = input_ids.detach().cpu().tolist()
    lbl_cpu = labels.detach().cpu().tolist()
    rows: list[int] = []
    cols: list[int] = []
    toks: list[int] = []
    collisions = 0

    for b, (seq, lbl) in enumerate(zip(ids_cpu, lbl_cpu)):
        seq_len = len(seq)
        for t in range(0, seq_len - horizon):
            tgt_pos = t + horizon
            tgt = lbl[tgt_pos]
            if tgt == -100 or tgt == eos_id:
                continue
            # Never predict across an intervening EOS token.
            if any(seq[j] == eos_id for j in range(t + 1, tgt_pos)):
                continue
            if allowed_targets is not None and (b, tgt_pos - 1) not in allowed_targets:
                continue
            # Guard against the rare case where target's n-gram prefix equals current prefix.
            if t + 1 >= prefix_len:
                cur_pref = seq[t + 1 - prefix_len : t + 1]
                tgt_pref = seq[tgt_pos - prefix_len : tgt_pos]
                if cur_pref == tgt_pref:
                    collisions += 1
                    continue
            rows.append(b)
            cols.append(t)
            toks.append(int(tgt))
    return rows, cols, toks, collisions


class HorizonMTP(torch.nn.Module):
    """Disposable auxiliary transformer block branched from h^{(L-1)}."""

    def __init__(self, model: torch.nn.Module, horizon: int = 2, scope: str = "all"):
        super().__init__()
        if horizon < 2:
            raise ValueError(f"HorizonMTP requires horizon >= 2, got {horizon}")
        if scope not in ("all", "unmatched"):
            raise ValueError(f"Unsupported MTP scope {scope!r}; expected 'all' or 'unmatched'")
        self.horizon = int(horizon)
        self.scope = scope
        head = model.get_output_embeddings()
        if not isinstance(head, torch.nn.Linear):
            raise ValueError("HorizonMTP requires a linear LM output head")
        last_layer, final_norm = _resolve_backbone_tail(model)
        self.layer = deepcopy(last_layer)
        self.norm = deepcopy(final_norm) if final_norm is not None else torch.nn.Identity()
        for p in self.parameters():
            p.requires_grad_(True)
        # Keep references to parent model modules in a plain tuple so PyTorch
        # does NOT register them as submodules/parameters of HorizonMTP.
        self._refs = (head, last_layer)
        self._captured_meta: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self._hook_handle: Any = None
        self._head_weight: torch.Tensor | None = None
        self._head_bias: torch.Tensor | None = None

    def register_hook(self) -> None:
        if self._hook_handle is not None:
            return

        def _capture_last_layer_meta(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]):
            # Only capture metadata on the first forward pass per micro-batch;
            # ignore backward-time gradient-checkpointing recomputations.
            if not self._captured_meta:
                rest_args = args[1:] if len(args) > 1 else ()
                rest_kwargs = {k: v for k, v in kwargs.items() if k != "hidden_states"}
                self._captured_meta.append((rest_args, rest_kwargs))

        _, last_layer = self._refs
        self._hook_handle = last_layer.register_forward_pre_hook(
            _capture_last_layer_meta, with_kwargs=True
        )

    def remove_hook(self) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    def clear_capture(self) -> None:
        self._captured_meta.clear()

    def pop_meta(self) -> tuple[tuple[Any, ...], dict[str, Any]]:
        if not self._captured_meta:
            raise RuntimeError("HorizonMTP hook did not capture last-layer metadata")
        meta = self._captured_meta.pop()
        self._captured_meta.clear()
        return meta

    def after_step(self) -> None:
        self._head_weight = None
        self._head_bias = None

    def loss_sum(
        self,
        penult_hidden: torch.Tensor,
        meta_args: tuple[Any, ...],
        meta_kwargs: dict[str, Any],
        rows: list[int],
        cols: list[int],
        toks: list[int],
        eos_id: int,
    ) -> torch.Tensor:
        if not rows:
            return penult_hidden[0, 0, 0].float() * 0.0
        amp = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if penult_hidden.is_cuda
            else nullcontext()
        )
        with amp:
            layer_out = self.layer(penult_hidden, *meta_args, **meta_kwargs)
            aux_hidden = layer_out[0] if isinstance(layer_out, tuple) else layer_out
            aux_hidden = self.norm(aux_hidden)
        r_t = torch.tensor(rows, device=penult_hidden.device, dtype=torch.long)
        c_t = torch.tensor(cols, device=penult_hidden.device, dtype=torch.long)
        v_t = torch.tensor(toks, device=penult_hidden.device, dtype=torch.long)
        selected = aux_hidden[r_t, c_t, :]

        if self._head_weight is None:
            lm_head, _ = self._refs
            dtype = torch.bfloat16 if penult_hidden.is_cuda else lm_head.weight.dtype
            self._head_weight = lm_head.weight.detach().to(dtype)
            self._head_bias = (
                None if lm_head.bias is None else lm_head.bias.detach().to(dtype)
            )
        return _ChunkedDetachedCE.apply(selected, self._head_weight, self._head_bias, v_t, eos_id)
