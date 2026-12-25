"""CPU checks for the sampler and matched loss used in the M3 ablations."""
from __future__ import annotations

import importlib
import math
import random
from collections import Counter
from types import SimpleNamespace
import unittest

import torch

loss = importlib.import_module("warmup_debias.11_matched_distillation.loss")


def sampler(prefixes, batch=6, pool=6, n=1, **kwargs):
    # First target follows the prompt's final token. End the response with EOS.
    dataset = [SimpleNamespace(cond_input_ids=[*row, 97, 98], response_len=len(row) + 1)
               for row in prefixes]
    return loss.PrefixBatchSampler(dataset, batch, pool, torch.Generator().manual_seed(42),
                                   eos_id=98, include_first_token=True, prefix_len=n, **kwargs)


class TestGain(unittest.TestCase):
    def test_marginal_gain_and_original_overlap(self):
        rows = [(1, 2, 3), (1, 2), (1, 2), (3, 3, 3), (4,), (5,)]
        pool = [0, 4, 1, 2, 3, 5]
        original = [[0, 1, 2, 3, 4, 5]]
        self.assertEqual(list(sampler(rows)._group(pool)), original)
        self.assertEqual(list(sampler(rows, policy="overlap")._group(pool)), original)

        gain = sampler(rows, policy="gain")
        self.assertAlmostEqual(gain.weights[1], 1 / math.sqrt(3))
        self.assertAlmostEqual(gain.weights[3], 1 / math.sqrt(2))
        # After 0 and 1, row 3 gains 2/sqrt(2) vs row 2's 2/sqrt(3).
        # Each already shared prefix still contributes one, so 2 beats 4.
        self.assertEqual(list(gain._group(pool)), [[0, 1, 3, 2, 4, 5]])
        with self.assertRaises(ValueError):
            sampler(rows, policy="unknown")

    def test_gain_matches_brute_force_incidence_objective(self):
        rows = [(1, 2, 3), (1, 1), (2,), (1, 3), (2, 4), (3, 5),
                (1,), (1,), (1,), (1,), (1,), (2,)]
        df = Counter(t for row in rows for t in set(row))

        def value(batch):
            count = Counter(t for i in batch for t in set(rows[i]))
            return sum(c / math.sqrt(df[t]) for t, c in count.items() if c >= 2)

        gain = sampler(rows, batch=3, policy="gain")
        for pool in ([0, 1, 2, 3, 4, 5], [0, 5, 4, 3, 2, 1], [3, 2, 4, 1, 5, 0]):
            remaining = list(pool)
            for batch in gain._group(pool):
                chosen = []
                for index in batch:
                    best = max(remaining, key=lambda i: round(value(chosen + [i]), 12))
                    self.assertEqual(index, best)
                    remaining.remove(index)
                    chosen.append(index)
            self.assertEqual(remaining, [])

    def test_pool_membership_and_tail(self):
        for size in (15, 17):
            for n in (1, 2, 3):
                with self.subTest(size=size, n=n):
                    rows = [(i % 3, i % 4, i % 3, i % 5) for i in range(size)]
                    kwargs = dict(batch=3, pool=6, n=n)
                    original = list(sampler(rows, **kwargs))
                    gain = list(sampler(rows, policy="gain", **kwargs))
                    self.assertEqual(len(gain), 5)
                    self.assertTrue(all(len(b) == 3 for b in gain))
                    # Same dropped tail as the legacy sampler, no extra drops,
                    # duplication or movement across pools (including the final half pool).
                    self.assertEqual(len({i for batch in gain for i in batch}), 15)
                    for j in range(0, 5, 2):
                        self.assertCountEqual(sum(gain[j:j+2], []), sum(original[j:j+2], []))


def edges(plan):
    # Informative edges contribute four scores, two per endpoint.
    nodes = list(zip(plan.rows[::2], plan.cols[::2]))
    return [tuple(sorted(edge)) for edge in zip(nodes[::2], nodes[1::2])]


class TestCollapse(unittest.TestCase):
    def test_original_draws_and_exact_undirected_set(self):
        # Two sites per row, unique targets, several choices of partner per site.
        x = torch.tensor([[1, 2, 3, 10 + 2*i, 1, 2, 3, 11 + 2*i, 31] for i in range(5)])
        labels = torch.full_like(x, -100)
        labels[:, [3, 7, 8]] = x[:, [3, 7, 8]]
        for n in (1, 2, 3):
            for k in (1, 4):
                with self.subTest(n=n, k=k):
                    a, b = random.Random(42), random.Random(42)
                    options = dict(input_ids=x, prefix_len=n, num_partners=k)
                    raw = loss.build_matched_pair_plan(labels, 31, rng=a, **options)
                    unique = loss.build_matched_pair_plan(labels, 31, rng=b,
                                                          pair_dedupe="collapse", **options)
                    self.assertEqual(raw.total_pairs, 10 * k)
                    self.assertEqual(a.getstate(), b.getstate())
                    self.assertCountEqual(edges(unique), set(edges(raw)))
                    self.assertEqual(unique.duplicate_pairs_removed, raw.total_pairs - len(set(edges(raw))))
                    self.assertEqual(unique.covered_position_set(), raw.covered_position_set())
                    self.assertEqual(unique.different_prefix, 0)
                    if k == 4:
                        self.assertGreater(unique.duplicate_pairs_removed, 0)

    def test_mixed_equal_and_distinct_targets_loss_and_gradients(self):
        x = torch.tensor([[i, prev, target, 9] for i, (prev, target) in
                          enumerate([(1, 4), (1, 5), (2, 6), (2, 6), (3, 7)])])
        labels = x.clone()
        labels[:, :2] = -100
        args = dict(pair_dedupe="collapse", num_partners=4)
        plan = loss.build_matched_pair_plan(labels, 9, input_ids=x, **args)
        self.assertEqual((plan.total_pairs, plan.informative_pairs, plan.duplicate_pairs_removed), (2, 1, 14))
        self.assertEqual(plan.equal_weight, 1)
        self.assertEqual(plan.structural_unmatched, [(4, 1)])
        logits = torch.randn(5, 4, 10, generator=torch.Generator().manual_seed(5), requires_grad=True)
        margin = logits[0, 1, 4] - logits[0, 1, 5] + logits[1, 1, 5] - logits[1, 1, 4]
        expected = (torch.nn.functional.softplus(-margin) + math.log(2)) / 2
        expected_grad, = torch.autograd.grad(expected, logits)
        self.assertGreater(expected_grad.norm().item(), 0)
        direct, _ = loss.matched_loss(logits, labels, 9, input_ids=x, include_first_token=True, **args)
        _, chunked, _, _ = loss.forward_chunked_matched_and_stop_loss(
            lambda ids, mask: logits[ids[:, 0]], x, torch.ones_like(x), labels, 9,
            micro_batch_size=1, **args)
        for value in (direct, chunked):
            torch.testing.assert_close(value, expected)
            torch.testing.assert_close(torch.autograd.grad(value, logits)[0], expected_grad)

        equal, _ = loss.matched_loss(logits[2:4], labels[2:4], 9, input_ids=x[2:4],
                                     include_first_token=True, **args)
        self.assertAlmostEqual(equal.item(), math.log(2))
        self.assertEqual(torch.autograd.grad(equal, logits)[0].count_nonzero().item(), 0)


if __name__ == "__main__":
    unittest.main()
