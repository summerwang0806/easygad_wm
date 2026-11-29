"""Dataset loading and tokenization utilities aligned with EasyGAD Warmup SFT.

Each sample in `data/dolly15k_*_train.parquet` has:
  - `content`: list of {"role": ..., "content": ...} chat messages
  - `teacher_response`: string response from the teacher

We construct TWO views of the exact same untouched response text:
  1. Conditional view (prompt + response): for standard task SFT loss L_task(y | x).
  2. Unconditional / prompt-blind view (response only, prefixed with a minimal
     assistant/BOS boundary): for prompt-blind bias/sink/SAM/curvature losses
     L_spur(y | empty).

Crucially, the raw text is NEVER modified.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset


@dataclass
class SFTExample:
    cond_input_ids: list[int]
    cond_labels: list[int]
    uncond_input_ids: list[int]
    uncond_labels: list[int]
    response_len: int


def render_prompt_ids(tokenizer: Any, messages: list[dict[str, str]], max_prompt_len: int) -> list[int]:
    """Render chat messages into prompt token IDs matching Qwen2.5 chat template."""
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        parts = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages]
        prompt_text = "\n".join(parts) + "\nassistant: "
    ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    if len(ids) > max_prompt_len:
        ids = ids[:max_prompt_len]
    return ids


def get_uncond_prefix_ids(tokenizer: Any) -> list[int]:
    """Minimal prompt-blind prefix so the first response token has a valid context."""
    if tokenizer.bos_token_id is not None:
        return [int(tokenizer.bos_token_id)]
    if tokenizer.eos_token_id is not None:
        return [int(tokenizer.eos_token_id)]
    return [0]


class WarmupSFTDataset(Dataset):
    """Pre-tokenized Dolly15k teacher-response dataset with conditional & prompt-blind views."""

    def __init__(
        self,
        parquet_path: str | Path,
        tokenizer: Any,
        max_prompt_len: int = 1024,
        max_response_len: int = 1024,
        max_samples: int | None = None,
    ) -> None:
        super().__init__()
        table = pq.read_table(str(parquet_path), columns=["content", "teacher_response"])
        contents = table["content"].to_pylist()
        responses = table["teacher_response"].to_pylist()
        if max_samples is not None and max_samples > 0:
            contents = contents[:max_samples]
            responses = responses[:max_samples]

        eos_id = tokenizer.eos_token_id
        uncond_prefix = get_uncond_prefix_ids(tokenizer)

        self.examples: list[SFTExample] = []
        for msgs, resp in zip(contents, responses):
            if not resp or not isinstance(resp, str):
                continue
            prompt_ids = render_prompt_ids(tokenizer, msgs, max_prompt_len)
            resp_ids = tokenizer.encode(resp, add_special_tokens=False)
            if max_response_len > 0 and len(resp_ids) > max_response_len - 1:
                resp_ids = resp_ids[: max_response_len - 1]
            if eos_id is not None:
                resp_ids = resp_ids + [int(eos_id)]
            if len(resp_ids) < 2:
                continue

            cond_input_ids = prompt_ids + resp_ids
            cond_labels = [-100] * len(prompt_ids) + list(resp_ids)

            uncond_input_ids = list(uncond_prefix) + resp_ids
            uncond_labels = [-100] * len(uncond_prefix) + list(resp_ids)

            self.examples.append(
                SFTExample(
                    cond_input_ids=cond_input_ids,
                    cond_labels=cond_labels,
                    uncond_input_ids=uncond_input_ids,
                    uncond_labels=uncond_labels,
                    response_len=len(resp_ids),
                )
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> SFTExample:
        return self.examples[idx]


def make_collate_fn(pad_token_id: int):
    """Collate conditional and prompt-blind sequences into right-padded tensors."""

    def collate(batch: list[SFTExample]) -> dict[str, torch.Tensor]:
        max_cond = max(len(ex.cond_input_ids) for ex in batch)
        max_uncond = max(len(ex.uncond_input_ids) for ex in batch)
        bsz = len(batch)

        cond_input_ids = torch.full((bsz, max_cond), pad_token_id, dtype=torch.long)
        cond_attention_mask = torch.zeros((bsz, max_cond), dtype=torch.long)
        cond_labels = torch.full((bsz, max_cond), -100, dtype=torch.long)

        uncond_input_ids = torch.full((bsz, max_uncond), pad_token_id, dtype=torch.long)
        uncond_attention_mask = torch.zeros((bsz, max_uncond), dtype=torch.long)
        uncond_labels = torch.full((bsz, max_uncond), -100, dtype=torch.long)

        # Record where response starts in cond vs uncond so token-aligned methods
        # (like Prompt-Blind PoE) can align logits exactly on response positions.
        cond_resp_starts = torch.zeros(bsz, dtype=torch.long)
        uncond_resp_starts = torch.zeros(bsz, dtype=torch.long)
        resp_lens = torch.zeros(bsz, dtype=torch.long)

        for i, ex in enumerate(batch):
            cl = len(ex.cond_input_ids)
            cond_input_ids[i, :cl] = torch.tensor(ex.cond_input_ids, dtype=torch.long)
            cond_attention_mask[i, :cl] = 1
            cond_labels[i, :cl] = torch.tensor(ex.cond_labels, dtype=torch.long)

            ul = len(ex.uncond_input_ids)
            uncond_input_ids[i, :ul] = torch.tensor(ex.uncond_input_ids, dtype=torch.long)
            uncond_attention_mask[i, :ul] = 1
            uncond_labels[i, :ul] = torch.tensor(ex.uncond_labels, dtype=torch.long)

            cond_resp_starts[i] = cl - ex.response_len
            uncond_resp_starts[i] = ul - ex.response_len
            resp_lens[i] = ex.response_len

        return {
            "cond_input_ids": cond_input_ids,
            "cond_attention_mask": cond_attention_mask,
            "cond_labels": cond_labels,
            "uncond_input_ids": uncond_input_ids,
            "uncond_attention_mask": uncond_attention_mask,
            "uncond_labels": uncond_labels,
            "cond_resp_starts": cond_resp_starts,
            "uncond_resp_starts": uncond_resp_starts,
            "resp_lens": resp_lens,
        }

    return collate
