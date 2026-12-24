"""Run with python -B warmup_debias/11_matched_distillation/test_m3_balance.py."""

import importlib
import math
from pathlib import Path
import random
import sys
import unittest

import torch
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
package = "warmup_debias.11_matched_distillation."
loss = importlib.import_module(package + "loss")
balance = importlib.import_module(package + "m3_balance")
unm = importlib.import_module(package + "unm_supervision")


def _step(ctrl, param, u, *, has_m=True, count=2):
    param.grad = None
    stats = {"informative": int(has_m), "unm_pnce_positions": count, "positions": 4,
             "covered_positions": 2 if has_m else 0, "unm_pnce_unmatched_positions": count}
    m = param[0]
    stop = 3.0 * param[1]
    ctrl.backward(m, (param * torch.tensor(u)).sum(), stop, 0, stats)
    return stats["unm_balance"]


class BalanceTests(unittest.TestCase):
    def test_geometry_and_stop(self):
        p = torch.nn.Parameter(torch.ones(2))
        for policy, u, expected in [
            ("cosine", (3, 4), (2.8, 5.4)),
            ("cosine", (-3, 4), (1, 3)),
            ("norm_cosine", (3, 4), (1.36, 3.48)),
            ("norm_cosine", (0.5, 0), (1.5, 3)),
            ("pcgrad", (3, 4), (1.9, 4.2)),
            ("pcgrad", (-3, 4), (1, 4.2)),
            ("pcgrad_norm", (-3, 4), (1, 3.8)),
            ("pcgrad_norm", (-1, 0), (1, 3)),
        ]:
            with self.subTest(policy=policy, u=u):
                c = balance.M3Balance(policy, 0.3 if policy == "pcgrad" else 1.0, [p])
                _step(c, p, u)
                torch.testing.assert_close(p.grad, torch.tensor(expected, dtype=p.dtype))
                self.assertEqual(c.summary()["conflict_rate"], float(u[0] < 0))

    def test_empty_zero_and_nonfinite(self):
        p = torch.nn.Parameter(torch.ones(2))
        for policy in balance.POLICIES[1:]:
            c = balance.M3Balance(policy, 1.0, [p])
            _step(c, p, (1, 0), has_m=False)
            torch.testing.assert_close(p.grad, torch.tensor([0., 3.]))
            _step(c, p, (1, 0), count=0)
            torch.testing.assert_close(p.grad, torch.tensor([1., 3.]))
            self.assertEqual(c.summary()["u_active_positions"], 0)
            if policy in balance.GRAD_POLICIES:
                _step(c, p, (0, 0))
                torch.testing.assert_close(p.grad, torch.tensor([1., 3.]))
                self.assertEqual(c.summary()["zero_grad_steps"], 1)
            with self.assertRaises(FloatingPointError):
                _step(c, p, (float("nan"), 1))
        with self.assertRaises(ValueError):
            balance.M3Balance("cosine", 0.3, [p])

    def test_alternate_and_cov(self):
        p = torch.nn.Parameter(torch.ones(2))
        a = balance.M3Balance("alternate", .3, [p])
        _step(a, p, (3, 4))
        torch.testing.assert_close(p.grad, torch.tensor([2., 3.]))
        _step(a, p, (3, 4))
        torch.testing.assert_close(p.grad, torch.tensor([1.8, 5.4]))
        self.assertAlmostEqual(a.summary()["mean_u_weight"], .3)
        self.assertEqual(a.summary()["active_content_coverage_rate"], .5)
        c = balance.M3Balance("cov", 1.0, [p])
        self.assertEqual(_step(c, p, (0, 1))["u_weight"], .5)
        # U / N changes with count, but U mean stays constant.
        self.assertEqual(_step(c, p, (0, 2), count=4)["u_weight"], .5)
        self.assertEqual(_step(c, p, (0, 2))["u_weight"], 1.)

    def test_reentrant_full_batch(self):
        # Shared input/output weights and checkpointed inner layer. Every
        # informative edge crosses micro-batches in the split run.
        torch.manual_seed(371)
        e = torch.nn.Embedding(8, 5)
        layer = torch.nn.Linear(5, 5)
        params = list(e.parameters()) + list(layer.parameters())
        x = torch.tensor([[6, 1, 2, 7], [3, 1, 3, 7], [2, 4, 2, 7], [1, 5, 3, 7]])
        labels = x.clone()
        labels[:, :2] = -100
        bank = unm.CorpusPrefixBank(1, 7, True, prefix_targets={4: [2, 3], 5: [2, 3]},
                                    marginal_probs={p: {2: .5, 3: .5} for p in (4, 5)})
        def forward(ids, mask, reentrant=False):
            h = e(ids).cumsum(dim=1)
            out = checkpoint(layer, h, use_reentrant=True) if reentrant else layer(h)
            return out @ e.weight.T

        def args():
            return dict(num_partners=4, pair_dedupe="canonical", pair_degree_norm="sinkhorn",
                        prefix_weights={1: .8}, unm_mode="pnce_base", unm_pnce_k=8,
                        unm_prefix_bank=bank, unm_rng=random.Random(40051), rng=random.Random(10049))

        inputs = (x, torch.ones_like(x), labels, 7)
        terms = {}
        _, m, stop, stats = loss.forward_chunked_matched_and_stop_loss(
            forward, *inputs, micro_batch_size=4, balance_terms=terms, **args())
        self.assertEqual(stats["unm_pnce_positions"], 2)
        self.assertEqual(stats["informative"], 1)

        def grad(t):
            return torch.cat([g.reshape(-1) for g in torch.autograd.grad(t, params, retain_graph=True)])
        gm, gu, gs = grad(m), grad(terms["u"]), grad(stop)
        cos = float(torch.nn.functional.cosine_similarity(gm, gu, dim=0))
        self.assertGreater(float(gm.norm()), 0)
        self.assertGreater(float(gu.norm()), 0)
        for policy in balance.POLICIES:
            with self.subTest(policy=policy):
                for p in params:
                    p.grad = None
                w = 1. if policy in balance.AUTO_WEIGHT else .3
                c = balance.M3Balance(policy, w, params)
                *_, result = loss.forward_and_backward_matched_stop_and_prompt_swap(
                    lambda ids, mask: forward(ids, mask, True), *inputs, 7,
                    micro_batch_size=1, unm_weight=w,
                    unm_balance=c if policy != "fixed" else None, **args())
                if policy == "fixed":
                    c.record_fixed(result)
                if policy in balance.GRAD_POLICIES:
                    self.assertAlmostEqual(c.summary()["mean_cosine"], cos, places=5)
                    self.assertTrue(math.isfinite(c.summary()["mean_grad_ratio"]))
                got = torch.cat([p.grad.reshape(-1) for p in params])
                wm, wu = c.summary()["mean_m_weight"], c.summary()["mean_u_weight"]
                torch.testing.assert_close(got, wm * gm + wu * gu + gs, atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
