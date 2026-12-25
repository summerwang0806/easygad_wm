"""Offline unit tests for Watermark-Blind Horizon-Shifted Multi-Token Prediction (M3-MTP)."""
from __future__ import annotations

from contextlib import redirect_stdout
from importlib import import_module
from io import StringIO
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from warmup_debias.common.data import SFTExample

mtp = import_module("warmup_debias.11_matched_distillation.mtp")


class _TinyBlock(torch.nn.Module):
    """Minimal causal decoder block accepting optional kwargs/position_ids like Qwen2."""

    def __init__(self, d: int):
        super().__init__()
        self.proj = torch.nn.Linear(d, d)

    def forward(self, hidden_states, attention_mask=None, position_ids=None, **kwargs):
        out = hidden_states + torch.tanh(self.proj(hidden_states))
        if attention_mask is not None:
            out = out * attention_mask.unsqueeze(-1).to(out.dtype)
        return (out,)


class _TinyCausalLM(torch.nn.Module):
    """Two-layer causal LM exposing .model.layers, .model.norm, output_hidden_states and checkpointing."""

    def __init__(self, vocab: int = 24, d: int = 16, num_layers: int = 3, use_ckpt: bool = False):
        super().__init__()
        self.use_ckpt = use_ckpt
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(vocab, d)
        self.model.layers = torch.nn.ModuleList([_TinyBlock(d) for _ in range(num_layers)])
        self.model.norm = torch.nn.LayerNorm(d)
        self.lm_head = torch.nn.Linear(d, vocab, bias=False)

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids, attention_mask=None, output_hidden_states=False):
        h = self.model.embed_tokens(input_ids)
        pos = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0)
        all_h = () if output_hidden_states else None
        for layer in self.model.layers:
            if output_hidden_states:
                all_h += (h,)
            if self.use_ckpt and self.training:
                out = checkpoint(layer, h, attention_mask, pos, use_reentrant=False)
            else:
                out = layer(h, attention_mask=attention_mask, position_ids=pos)
            h = out[0]
        h = self.model.norm(h)
        if output_hidden_states:
            all_h += (h,)
        logits = self.lm_head(h)
        return SimpleNamespace(logits=logits, hidden_states=all_h)


class HorizonMTPTests(unittest.TestCase):
    def test_chunked_detached_ce_matches_dense_and_blocks_head_grad(self):
        torch.manual_seed(0)
        m, d, v, eos = 140, 12, 32, 3
        h1 = torch.randn(m, d, requires_grad=True)
        h2 = h1.detach().clone().requires_grad_(True)
        w1 = torch.randn(v, d, requires_grad=True)
        b1 = torch.randn(v, requires_grad=True)
        targets = torch.randint(0, v, (m,))
        targets[targets == eos] = 0

        loss_chunked = mtp._ChunkedDetachedCE.apply(h1, w1, b1, targets, eos)
        loss_chunked.backward()

        logits_ref = F.linear(h2, w1.detach(), b1.detach())
        logits_ref[:, eos] = -torch.inf
        loss_ref = F.cross_entropy(logits_ref, targets, reduction="sum")
        loss_ref.backward()

        self.assertTrue(torch.allclose(loss_chunked.detach(), loss_ref.detach(), atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(h1.grad, h2.grad, atol=1e-4, rtol=1e-4))
        self.assertIsNone(w1.grad)
        self.assertIsNone(b1.grad)

    def test_exact_layer_isolation_with_and_without_gradient_checkpointing(self):
        for use_ckpt in (False, True):
            torch.manual_seed(7)
            model = _TinyCausalLM(vocab=20, d=12, num_layers=3, use_ckpt=use_ckpt)
            model.train()
            horizon_mtp = mtp.HorizonMTP(model, horizon=2, scope="all")
            self.assertTrue(set(horizon_mtp.parameters()).isdisjoint(set(model.parameters())))
            horizon_mtp.register_hook()

            ids = torch.tensor([[1, 2, 4, 5, 6, 7, 19], [1, 3, 8, 9, 10, 11, 19]])
            mask = torch.ones_like(ids)
            labels = torch.tensor([[-100, -100, 4, 5, 6, 7, 19], [-100, -100, 8, 9, 10, 11, 19]])

            horizon_mtp.clear_capture()
            out = model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
            penult = out.hidden_states[-2]
            meta_args, meta_kwargs = horizon_mtp.pop_meta()
            rows, cols, toks, collisions = mtp.build_mtp_targets(
                ids, labels, eos_id=19, horizon=2, prefix_len=2
            )
            self.assertGreater(len(rows), 0)
            self.assertEqual(collisions, 0)

            loss = horizon_mtp.loss_sum(penult, meta_args, meta_kwargs, rows, cols, toks, eos_id=19)
            loss.backward()

            # Shared trunk (embed + layers[0..-2]) and auxiliary MTP block MUST get gradients.
            self.assertIsNotNone(model.model.embed_tokens.weight.grad)
            self.assertGreater(model.model.layers[0].proj.weight.grad.abs().sum().item(), 0.0)
            self.assertGreater(model.model.layers[1].proj.weight.grad.abs().sum().item(), 0.0)
            self.assertGreater(horizon_mtp.layer.proj.weight.grad.abs().sum().item(), 0.0)

            # Real last layer, real final norm, and lm_head MUST receive ZERO gradient from M3-MTP.
            self.assertIsNone(model.model.layers[-1].proj.weight.grad)
            self.assertIsNone(model.model.norm.weight.grad)
            self.assertIsNone(model.lm_head.weight.grad)
            horizon_mtp.remove_hook()

    def test_target_builder_guards_eos_and_prefix_collisions(self):
        # Sequence with repeated bigram (4, 5) at distance k=2 and an EOS at index 6.
        eos = 19
        ids = torch.tensor([[1, 4, 5, 4, 5, 7, eos, 8, 9]])
        labels = torch.tensor([[-100, -100, 5, 4, 5, 7, eos, 8, 9]])
        rows, cols, toks, collisions = mtp.build_mtp_targets(
            ids, labels, eos_id=eos, horizon=2, prefix_len=2
        )
        # t=0 -> tgt_pos=2 (tok=5): cur_pref not len 2 -> valid
        # t=1 -> tgt_pos=3 (tok=4): cur_pref=[1,4], tgt_pref=[4,5] -> valid
        # t=2 -> tgt_pos=4 (tok=5): cur_pref=[4,5], tgt_pref=[5,4] -> valid
        # t=3 -> tgt_pos=5 (tok=7): cur_pref=[5,4], tgt_pref=[4,5] -> valid
        # t=4 -> tgt_pos=6 (eos): excluded
        # t=5 -> tgt_pos=7 (crosses eos at 6): excluded
        # t=6 -> tgt_pos=8 (crosses eos at 6? t+1=7 != eos, tgt_pos=8 != eos -> valid)
        self.assertEqual(collisions, 0)
        self.assertNotIn(eos, toks)
        self.assertNotIn(5, cols)  # t=5 spans EOS at index 6

        # Exact prefix collision at distance k=2 for prefix_len=1: seq[t] == seq[t+1]
        ids2 = torch.tensor([[1, 5, 5, 8, eos]])
        lbl2 = torch.tensor([[-100, 5, 5, 8, eos]])
        r2, c2, t2, coll2 = mtp.build_mtp_targets(ids2, lbl2, eos_id=eos, horizon=2, prefix_len=1)
        # t=1 -> tgt_pos=3 (tok=8): cur_pref=[5], tgt_pref=[5] -> collision skipped!
        self.assertEqual(coll2, 1)
        self.assertNotIn(1, c2)

    def test_train_cli_offline_mtp_k2_and_k3(self):
        stub = SimpleNamespace(AutoTokenizer=None, AutoModelForCausalLM=None)
        with patch.dict(sys.modules, {"transformers": stub}):
            train = import_module("warmup_debias.11_matched_distillation.train")
        dataset = []
        for i in range(8):
            prefix = i // 2 if i < 6 else i - 3
            ids = [1, prefix, (i % 2) + 6, (i % 3) + 10, (i % 4) + 14, 23]
            dataset.append(SFTExample(ids, [-100, -100, *ids[2:]], [], [], 2))
        tok = SimpleNamespace(eos_token_id=23, pad_token_id=23)
        for horizon in (2, 3):
            model = _TinyCausalLM(vocab=24, d=12, num_layers=3, use_ckpt=True)
            flags = [
                "--output-dir", "/tmp/mtp_test",
                "--epochs", "1", "--batch-size", "4", "--micro-batch-size", "2",
                "--lr", "1e-3", "--match-pool-size", "8", "--match-pool-policy", "gain",
                "--prefix-len", "2", "--mtp-horizon", str(horizon), "--mtp-weight", "0.1",
            ]
            with (
                patch.object(sys, "argv", ["train.py", *flags]),
                redirect_stdout(StringIO()),
                patch.object(torch.cuda, "is_available", return_value=False),
                patch.object(train, "load_model_and_tokenizer", return_value=(model, tok)),
                patch.object(train, "WarmupSFTDataset", return_value=dataset),
                patch.object(train, "save_hf_checkpoint") as save,
            ):
                train.main()
            saved_model, _, _, meta = save.call_args.args
            self.assertIs(saved_model, model)
            self.assertFalse(any("mtp" in k for k in saved_model.state_dict()))
            self.assertEqual(meta["mtp"]["horizon"], horizon)
            self.assertGreater(meta["mtp"]["total_positions"], 0)
            self.assertGreater(meta["mtp"]["mean_loss"], 0.0)


if __name__ == "__main__":
    unittest.main()
