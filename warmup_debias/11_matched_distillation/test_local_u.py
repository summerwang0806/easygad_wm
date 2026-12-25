"""CPU checks, including a small offline trainer run with no model downloads."""

from importlib import import_module
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
package = "warmup_debias.11_matched_distillation."
loss = import_module(package + "loss")
local = import_module(package + "local_u")
MODES = ("local_ema", "local_consistency")
EOS = 12


class TinyBackbone(torch.nn.Embedding):
    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(last_hidden_state=super().forward(input_ids))


class TinyLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.base_model = TinyBackbone(13, 16)
        self.head = torch.nn.Linear(16, 13, bias=False)

    def get_output_embeddings(self):
        return self.head

    def forward(self, input_ids, **kwargs):
        h = self.base_model(input_ids).last_hidden_state
        return SimpleNamespace(hidden=h, logits=self.head(h))


class LocalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        # First two responses share prefix 2 with equal target 3, then
        # prefix 3 with *different* targets. The last two have no match.
        self.ids = torch.tensor([[2, 3, 4, EOS], [2, 3, 5, EOS],
                                 [6, 7, 1, EOS], [8, 8, 1, EOS]])
        self.labels = self.ids.clone()
        self.labels[:, 0] = -100

    def test_structural_scope(self):
        for dedupe in ("none", "canonical", "collapse"):
            plan = loss.build_matched_pair_plan(
                self.labels, EOS, input_ids=self.ids, num_partners=4, pair_dedupe=dedupe)
            self.assertEqual(sorted(plan.structural_unmatched), [(2, 0), (2, 1), (3, 0), (3, 1)])
            self.assertEqual(plan.positions - plan.sampled_locations, 4)
            self.assertNotIn((0, 0), plan.covered_position_set())  # equal target, still paired
            self.assertEqual(plan.stats_dict()["unmatched_positions"], 6)

    def test_long_prefixes_and_padding(self):
        ids = torch.tensor([[4, 2, 1, 7, EOS], [5, 2, 1, 7, EOS], [4, 2, 1, 8, EOS]])
        labels = torch.full_like(ids, -100)
        labels[:, 3:] = ids[:, 3:]
        mask = torch.ones_like(ids)
        for n, u in ((1, []), (2, []), (3, [(1, 2)])):
            opts = dict(input_ids=ids, attention_mask=mask, prefix_len=n)
            plan = loss.build_matched_pair_plan(labels, EOS, **opts)
            self.assertEqual(plan.structural_unmatched, u)
            # Vary target identities while preserving eligibility and context.
            self.assertEqual(loss.build_matched_pair_plan(labels.flip(0), EOS, **opts).structural_unmatched, u)
        mask[2, 0] = 0
        plan = loss.build_matched_pair_plan(labels, EOS, input_ids=ids, attention_mask=mask, prefix_len=3)
        self.assertEqual(sorted(plan.structural_unmatched), [(0, 2), (1, 2)])

    def test_weighted_kl_and_gradient_match_dense_reference(self):
        for eos in (0, 5, EOS):
            p = (torch.randn(129, 13) * 9).requires_grad_()
            q = (torch.randn(129, 13) * 9).requires_grad_()
            keep = torch.arange(13) != eos
            logq = q.detach()[:, keep].log_softmax(-1)
            logp = p[:, keep].log_softmax(-1)
            w = logq.exp().square().sum(-1)
            expected = (w * (logq.exp() * (logq - logp)).sum(-1)).sum()
            actual, conf = local._LocalKL.apply(p, q, eos)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(conf, w.sum())
            self.assertFalse(conf.requires_grad)
            (actual / 131).backward()
            self.assertIsNone(q.grad)
            torch.testing.assert_close(p.grad, torch.autograd.grad(expected / 131, p)[0])
            self.assertTrue((p.grad[:, eos] == 0).all())

    def _run(self, mode, micro_batch=4, dedupe="none", num_rows=4):
        torch.manual_seed(7)
        model = TinyLM()
        aux = local.LocalU(model, mode, 42)
        if aux.teacher is not None:
            with torch.no_grad():
                model.head.weight[2].add_(0.2)

        def fwd(ids, mask):
            out = model(ids)
            return out.logits, out.hidden

        ids = self.ids[:num_rows]
        value, matched, stop, _, stats = loss.forward_and_backward_matched_stop_and_prompt_swap(
            fwd, ids, torch.ones_like(ids), self.labels[:num_rows], EOS, EOS,
            micro_batch_size=micro_batch, unm_mode=mode, local_u=aux, num_partners=4,
            pair_dedupe=dedupe, rng=random.Random(42), stop_weight=0.0)
        self.assertAlmostEqual(value, matched + stats["loss_unm_kl"], places=6)
        self.assertEqual(stats["unm_pnce_positions"], 0)
        self.assertEqual(stats["unm_kl_positions"], stats["positions"] - stats["sampled"])
        self.assertEqual(stop, 0.)
        if aux.teacher is not None:
            self.assertTrue(all(p.grad is None for p in aux.teacher.parameters()))
            old = aux.teacher.head.weight.detach().clone()
            aux.after_step(model)
            torch.testing.assert_close(aux.teacher.head.weight, old.lerp(model.head.weight, .01))
        return stats, model.base_model.weight.grad, model.head.weight.grad

    def test_microbatch_and_dedupe(self):
        for mode in MODES:
            stats, g1, g2 = self._run(mode)
            self.assertGreater(stats["loss_unm_kl"], 0)
            self.assertEqual(stats["unm_kl_positions"], 4)
            self.assertGreater(float(g1[6:].abs().sum()), 0)
            self.assertTrue((g1[2] == 0).all())  # only an equal-target pair
            for mb in (1, 2):
                current, cg1, cg2 = self._run(mode, mb, "collapse")
                self.assertAlmostEqual(stats["loss_unm_kl"], current["loss_unm_kl"], places=6)
                torch.testing.assert_close(g1, cg1)
                torch.testing.assert_close(g2, cg2)

    def test_no_u_skips_auxiliary(self):
        for mode in MODES:
            with patch.object(local.LocalU, "loss_sum", side_effect=AssertionError):
                stats, _, _ = self._run(mode, num_rows=2)
            self.assertEqual(stats["loss_unm_kl"], 0)
            self.assertEqual(stats["local_confidence_sum"], 0)

    def test_trainer_offline(self):
        from warmup_debias.common.data import SFTExample
        stub = SimpleNamespace(AutoTokenizer=None, AutoModelForCausalLM=None)
        with patch.dict(sys.modules, {"transformers": stub}):
            train = import_module(package + "train")
        tokenizer = SimpleNamespace(eos_token_id=EOS, pad_token_id=EOS)
        dataset = [SFTExample(ids.tolist(), labels.tolist(), [], [], 3)
                   for ids, labels in zip(self.ids, self.labels)]
        for mode in MODES:
            argv = ["train.py", "--output-dir", "unused", "--batch-size", "4", "--epochs", "2",
                    "--lr", "0.01", "--unm-mode", mode, "--match-pool-size", "4",
                    "--pair-dedupe", "collapse", "--seed", "42"]
            with (patch.object(sys, "argv", argv),
                  patch.object(torch.cuda, "is_available", return_value=False),
                  patch.object(train, "load_model_and_tokenizer", return_value=(TinyLM(), tokenizer)),
                  patch.object(train, "WarmupSFTDataset", return_value=dataset),
                  patch.object(train, "_load_unm_module", side_effect=AssertionError),
                  patch.object(train, "save_hf_checkpoint") as save):
                train.main()
            meta = save.call_args.args[-1]
            self.assertEqual(meta["overall_unm_kl_positions"], 8)
            self.assertEqual(meta["overall_unm_pnce_positions"], 0)
            self.assertEqual(meta["unm_bank_meta"], {})
            self.assertGreater(meta["local_u"]["mean_loss"], 0)
            self.assertGreater(meta["local_u"]["mean_confidence"], 0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
