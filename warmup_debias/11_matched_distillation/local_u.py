"""Local soft supervision on positions with no cross-response match.

There is no token label or retrieval bank input. The KL is conditional on
non-EOS, with a detached per-position weight sum_v q(v)^2. This is the
probability two independent draws from the teacher agree. loss.py divides
the weighted sum by the number of eligible positions in the logical batch.
"""

from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
import math

import torch
from torch.nn import functional as F


class _LocalKL(torch.autograd.Function):
    """First-order KL, retaining only its logit gradient, no FP32 softmax graph."""

    @staticmethod
    def forward(ctx, student, teacher, eos_id):
        if student.shape != teacher.shape or student.ndim != 2 or not 0 <= eos_id < student.shape[-1]:
            raise ValueError("Expected matching [U, vocabulary] logits and a valid EOS id")
        grad = torch.empty_like(student)
        total = student.new_zeros((), dtype=torch.float32)
        confidence = torch.zeros_like(total)

        def log_probs(x):
            # copy=True is needed even for FP32 logits, which must not be mutated.
            x = x.to(dtype=torch.float32, copy=True)
            x[:, eos_id] = -torch.inf
            return x.log_softmax(-1)

        # Bound FP32 temporaries for Qwen's 152k-way distribution.
        for start in range(0, len(student), 64):
            sl = slice(start, start + 64)
            logp, logq = log_probs(student[sl]), log_probs(teacher[sl])
            q = logq.exp()
            w = q.square().sum(-1)
            # Set the excluded coordinate to zero before the KL reduction.
            diff = logq - logp
            diff[:, eos_id] = 0.0
            total.add_((w * (q * diff).sum(-1)).sum())
            confidence.add_(w.sum())
            grad[sl] = (logp.exp() - q) * w[:, None]
        ctx.save_for_backward(grad)
        ctx.mark_non_differentiable(confidence)
        return total, confidence

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, scale, _):
        (grad,) = ctx.saved_tensors
        return scale * grad, None, None


class LocalU:
    """Qwen causal LM with a linear output head and no output soft-capping."""

    def __init__(self, model, mode: str, seed: int, decay: float = 0.99):
        if mode not in ("local_ema", "local_consistency"):
            raise ValueError(f"Unsupported local mode {mode!r}")
        self.mode = mode
        self.head = model.get_output_embeddings()
        if not isinstance(self.head, torch.nn.Linear) or self.head.in_features < 2:
            raise ValueError("Local U requires a linear LM output projection")
        self.decay = decay
        self.teacher = None
        self.dropout = 0.0
        self._head_weight = None
        self._mask_rng = torch.Generator(device="cpu").manual_seed(seed + 50_021)
        if mode == "local_ema":
            if not 0.0 < decay < 1.0:
                raise ValueError("Expected an EMA decay in (0, 1)")
            # The student takes tiny FP32 steps. BF16 EMA storage can silently
            # round many updates away at the learning rates used here.
            self.teacher = deepcopy(model).float().eval().requires_grad_(False)
        else:
            self.dropout = 1.0 / math.sqrt(self.head.in_features)

    @torch.no_grad()
    def after_step(self, model):
        self._head_weight = None
        if self.teacher is not None:
            for dst, src in zip(self.teacher.parameters(), model.parameters()):
                dst.lerp_(src, 1.0 - self.decay)

    def loss_sum(self, ids, mask, logits, hidden, rows, cols, eos_id):
        index = (torch.tensor(rows, device=ids.device), torch.tensor(cols, device=ids.device))
        if self.teacher is not None:
            # Only project U, avoiding a second padded [B, T, V] logits tensor.
            amp = torch.amp.autocast("cuda", dtype=torch.bfloat16) if ids.is_cuda else nullcontext()
            with torch.no_grad(), amp:
                features = self.teacher.base_model(input_ids=ids, attention_mask=mask, return_dict=True)
                target = self.teacher.get_output_embeddings()(features.last_hidden_state[index])
            prediction = logits[index]
        else:
            if hidden is None:
                raise ValueError("local_consistency requires the final hidden states")
            target = logits.detach()[index]
            # Inverted feature dropout on U only. Use a separate generator to
            # leave the pair sampler and forward RNG stream untouched.
            h = hidden[index]
            keep = torch.rand(h.shape, generator=self._mask_rng, device="cpu") >= self.dropout
            h = h * keep.to(h.device, non_blocking=True) / (1.0 - self.dropout)
            # Share one differentiable BF16 projection across all micro-batches
            # of this step instead of retaining a separate vocabulary matrix per view.
            if self._head_weight is None:
                dtype = torch.bfloat16 if ids.is_cuda else self.head.weight.dtype
                self._head_weight = self.head.weight.to(dtype)
            weight = self._head_weight
            bias = None if self.head.bias is None else self.head.bias.to(weight.dtype)
            prediction = F.linear(h.to(weight.dtype), weight, bias)
        return _LocalKL.apply(prediction, target, eos_id)
