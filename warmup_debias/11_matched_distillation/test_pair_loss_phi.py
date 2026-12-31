"""Unit tests for alternative Module-2 margin losses phi(Delta)."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import random
import sys
import unittest

import torch

LOSS_PATH = Path(__file__).resolve().parent / "loss.py"
_SPEC = importlib.util.spec_from_file_location("matched_distill_loss_phi_test", LOSS_PATH)
assert _SPEC is not None and _SPEC.loader is not None
LOSS = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = LOSS
_SPEC.loader.exec_module(LOSS)


PHI_CONFIGS = (
    ("logistic", 1.0, 1.0),
    ("sigmoid", 1.0, 2.0),
    ("sigmoid", 1.0, 1.0),
    ("hinge", 1.0, 1.0),
    ("hinge", 4.0, 1.0),
    ("probit", 1.0, 1.0),
    ("squared_hinge", 1.0, 1.0),
    ("squared_hinge", 2.0, 1.0),
)


class PairLossPhiTests(unittest.TestCase):
    def test_slope_and_zero_constants(self) -> None:
        # Logistic and slope-matched sigmoid (scale=2.0) have identical slope -0.5 at Delta=0.
        d_log = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        v_log, c_log = LOSS.evaluate_pair_margin_loss(d_log, pair_loss_fn="logistic", pair_loss_scale=1.0)
        v_log.backward()
        self.assertAlmostEqual(float(v_log.item()), math.log(2.0), places=7)
        self.assertAlmostEqual(c_log, math.log(2.0), places=7)
        self.assertAlmostEqual(float(d_log.grad.item()), -0.5, places=7)

        d_sig = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        v_sig, c_sig = LOSS.evaluate_pair_margin_loss(d_sig, pair_loss_fn="sigmoid", pair_loss_scale=2.0)
        v_sig.backward()
        self.assertAlmostEqual(float(v_sig.item()), 1.0, places=7)
        self.assertAlmostEqual(c_sig, 1.0, places=7)
        self.assertAlmostEqual(float(d_sig.grad.item()), -0.5, places=7)

        d_prob = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        v_prob, c_prob = LOSS.evaluate_pair_margin_loss(d_prob, pair_loss_fn="probit", pair_loss_scale=1.0)
        v_prob.backward()
        self.assertAlmostEqual(float(v_prob.item()), math.log(2.0), places=7)
        self.assertAlmostEqual(c_prob, math.log(2.0), places=7)
        self.assertAlmostEqual(float(d_prob.grad.item()), -math.sqrt(2.0 / math.pi), places=6)

        for fn, m, s in PHI_CONFIGS:
            zero = torch.tensor(0.0, dtype=torch.float32)
            v0, c0 = LOSS.evaluate_pair_margin_loss(zero, pair_loss_fn=fn, pair_loss_margin=m, pair_loss_scale=s)
            self.assertAlmostEqual(float(v0.item()), c0, places=6, msg=f"{fn} m={m} s={s}")

    def test_exact_zero_watermark_bias_gradient_all_phi(self) -> None:
        torch.manual_seed(17)
        inp = torch.tensor(
            [
                [1, 8, 2, 3, 2, 5, 9, 0],
                [4, 8, 2, 4, 2, 7, 9, 0],
                [6, 8, 2, 6, 3, 5, 9, 0],
                [5, 8, 3, 7, 2, 4, 9, 0],
            ],
            dtype=torch.long,
        )
        mask = (inp != 0).long()
        lbl = inp.clone()
        lbl[:, :2] = -100
        lbl[mask == 0] = -100

        for dedupe in ("none", "rb_cross"):
            for fn, m, s in PHI_CONFIGS:
                # Scale logits small so hinge(m=1) is strictly active on most pairs
                x = (0.25 * torch.randn(4, 8, 10, dtype=torch.float64)).requires_grad_(True)
                bias = torch.randn(10, 10, dtype=torch.float64, requires_grad=True)
                shifted = x + bias[inp]
                l_plain, st = LOSS.matched_loss(
                    x, lbl, 9, input_ids=inp, attention_mask=mask, rng=random.Random(42),
                    include_first_token=True, pair_dedupe=dedupe,
                    pair_loss_fn=fn, pair_loss_margin=m, pair_loss_scale=s,
                )
                l_shift, _ = LOSS.matched_loss(
                    shifted, lbl, 9, input_ids=inp, attention_mask=mask, rng=random.Random(42),
                    include_first_token=True, pair_dedupe=dedupe,
                    pair_loss_fn=fn, pair_loss_margin=m, pair_loss_scale=s,
                )
                self.assertGreater(st["informative"], 0)
                gx_p = torch.autograd.grad(l_plain, x)[0]
                gx_s, gb_s = torch.autograd.grad(l_shift, (x, bias))
                torch.testing.assert_close(l_shift, l_plain, rtol=1e-6, atol=1e-6)
                torch.testing.assert_close(gx_s, gx_p, rtol=1e-6, atol=1e-6)
                torch.testing.assert_close(gb_s, torch.zeros_like(gb_s), rtol=1e-6, atol=1e-6)
                self.assertGreater(gx_p.norm().item(), 0.0, msg=f"Zero context grad for {dedupe} {fn} m={m}")

    def test_low_vram_two_pass_matches_single_pass_all_phi(self) -> None:
        torch.manual_seed(23)
        inp = torch.tensor(
            [
                [1, 8, 2, 3, 2, 5, 9, 0],
                [4, 8, 2, 4, 2, 7, 9, 0],
                [6, 8, 2, 6, 3, 5, 9, 0],
                [5, 8, 3, 7, 2, 4, 9, 0],
            ],
            dtype=torch.long,
        )
        mask = (inp != 0).long()
        lbl = inp.clone()
        lbl[:, :2] = -100
        lbl[mask == 0] = -100

        embed = torch.nn.Embedding(10, 12, dtype=torch.float64)
        head = torch.nn.Linear(12, 10, dtype=torch.float64)

        def fwd(ids_c: torch.Tensor, mask_c: torch.Tensor) -> torch.Tensor:
            return head(embed(ids_c) * mask_c.unsqueeze(-1).to(torch.float64))

        for fn, m, s in PHI_CONFIGS:
            # Single-pass reference (micro_batch_size == batch_size == 4)
            embed.zero_grad(set_to_none=True)
            head.zero_grad(set_to_none=True)
            tot_ref, lm_ref, ls_ref, _ = LOSS.forward_chunked_matched_and_stop_loss(
                fwd, inp, mask, lbl, 9, micro_batch_size=4, stop_weight=1.0,
                include_first_token=True, pair_dedupe="rb_cross",
                pair_loss_fn=fn, pair_loss_margin=m, pair_loss_scale=s, rng=random.Random(7),
            )
            tot_ref.backward()
            g_ref = [p.grad.detach().clone() for p in (*embed.parameters(), *head.parameters())]

            # 2-pass low-VRAM path (micro_batch_size=2 < batch_size=4)
            for mb in (2, 1):
                embed.zero_grad(set_to_none=True)
                head.zero_grad(set_to_none=True)
                tot_lv, lm_lv, ls_lv, _, _ = LOSS.forward_and_backward_matched_stop_and_prompt_swap(
                    fwd, inp, mask, lbl, 9, 0, micro_batch_size=mb, stop_weight=1.0,
                    include_first_token=True, pair_dedupe="rb_cross",
                    pair_loss_fn=fn, pair_loss_margin=m, pair_loss_scale=s, rng=random.Random(7),
                )
                g_lv = [p.grad.detach().clone() for p in (*embed.parameters(), *head.parameters())]
                self.assertAlmostEqual(tot_lv, float(tot_ref.item()), places=6, msg=f"{fn} mb={mb}")
                self.assertAlmostEqual(lm_lv, float(lm_ref.item()), places=6, msg=f"{fn} mb={mb}")
                self.assertAlmostEqual(ls_lv, float(ls_ref.item()), places=6, msg=f"{fn} mb={mb}")
                for ga, gb in zip(g_ref, g_lv):
                    torch.testing.assert_close(ga, gb, rtol=1e-6, atol=1e-6)

    def test_hinge_all_satisfied_zero_margin_gradient_edge_case(self) -> None:
        # When every pair satisfies Delta >> m, hinge loss is 0 and low-VRAM backward must still succeed cleanly.
        inp = torch.tensor([[1, 8, 2, 3, 9], [4, 8, 2, 4, 9]], dtype=torch.long)
        mask = torch.ones_like(inp)
        lbl = inp.clone()
        lbl[:, :2] = -100
        # Construct deterministic large positive margin on true targets (3 for row 0, 4 for row 1)
        scale = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)

        def fwd(ids_c: torch.Tensor, mask_c: torch.Tensor) -> torch.Tensor:
            out = torch.zeros(ids_c.size(0), ids_c.size(1), 10, dtype=torch.float64)
            # Row 0 starts with 1 -> favor tok 3 at col 2; row 1 starts with 4 -> favor tok 4 at col 2
            for r in range(ids_c.size(0)):
                if int(ids_c[r, 0].item()) == 1:
                    out[r, 2, 3] = 20.0
                else:
                    out[r, 2, 4] = 20.0
            return out * scale

        # With include_first_token=False, only the informative pair (prev=2 -> 3 vs 4) exists and has Delta=40 >> m=1 -> lm == 0.0.
        tot, lm, ls, _, st = LOSS.forward_and_backward_matched_stop_and_prompt_swap(
            fwd, inp, mask, lbl, 9, 0, micro_batch_size=1, stop_weight=1.0,
            include_first_token=False, pair_dedupe="rb_cross",
            pair_loss_fn="hinge", pair_loss_margin=1.0, pair_loss_scale=1.0, rng=random.Random(7),
        )
        self.assertEqual(st["informative"], 1)
        self.assertEqual(st["total_pairs"], 1)
        self.assertEqual(lm, 0.0)
        self.assertGreater(ls, 0.0)
        self.assertAlmostEqual(tot, ls, places=6)
        self.assertIsNotNone(scale.grad)
        self.assertTrue(torch.isfinite(scale.grad).item())

    def test_equal_target_pairs_yield_phi_zero(self) -> None:
        z = torch.tensor([[1, 2, 3, 4, 9], [1, 2, 3, 4, 9]], dtype=torch.long)
        x = torch.randn(2, 5, 10, dtype=torch.float64, requires_grad=True)
        for fn, m, s in PHI_CONFIGS:
            val, st = LOSS.matched_loss(
                x, z, 9, rng=random.Random(2), include_first_token=False,
                pair_dedupe="rb_cross", pair_loss_fn=fn, pair_loss_margin=m, pair_loss_scale=s,
            )
            expected = LOSS.pair_loss_equal_constant(pair_loss_fn=fn, pair_loss_margin=m, pair_loss_scale=s)
            self.assertEqual(st["informative"], 0)
            self.assertGreater(st["total_pairs"], 0)
            self.assertAlmostEqual(float(val.item()), expected, places=6)
            g = torch.autograd.grad(val, x)[0]
            torch.testing.assert_close(g, torch.zeros_like(g))

    def test_invalid_phi_args_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LOSS.pair_loss_equal_constant(pair_loss_fn="unknown")
        with self.assertRaises(ValueError):
            LOSS.pair_loss_equal_constant(pair_loss_fn="hinge", pair_loss_margin=0.0)
        with self.assertRaises(ValueError):
            LOSS.pair_loss_equal_constant(pair_loss_fn="sigmoid", pair_loss_scale=-1.0)


if __name__ == "__main__":
    unittest.main()
