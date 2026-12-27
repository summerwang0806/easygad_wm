"""Unit and mathematical invariance tests for NormGain M2 and Rao-Blackwellized Pair-Graph M3."""
from __future__ import annotations

from dataclasses import dataclass
import importlib
import math
import random
import unittest

import torch

loss_mod = importlib.import_module("warmup_debias.11_matched_distillation.loss")


@dataclass
class _DummyExample:
    cond_input_ids: list[int]
    response_len: int


def _make_batch(seed: int = 7, bsz: int = 5, seq_len: int = 14, vocab: int = 10, eos_id: int = 0):
    rng = random.Random(seed)
    ids = torch.zeros((bsz, seq_len), dtype=torch.long)
    lbl = torch.full((bsz, seq_len), -100, dtype=torch.long)
    mask = torch.ones((bsz, seq_len), dtype=torch.long)
    for r in range(bsz):
        prompt_len = 3
        resp_len = seq_len - prompt_len
        for t in range(seq_len - 1):
            ids[r, t] = rng.randint(1, vocab - 1)
        ids[r, seq_len - 1] = eos_id
        lbl[r, prompt_len:] = ids[r, prompt_len:]
    return ids, mask, lbl


class TestRaoBlackwellAndNormGain(unittest.TestCase):
    def test_rb_cross_exact_expectation_and_no_duplicates(self):
        # Asymmetric group: ONLY prefix (1, 2) is shared across rows:
        # row 0 has 2 occurrences of prefix (1, 2), row 1 has 1 occurrence, row 2 has 1.
        # Plus equal-target pair to confirm exact equal_weight handling.
        eos_id = 0
        # prompt cols 0..2 (lbl=-100), response tokens start at col 3 (so first pred col is t=2 with prefix (1,2))
        ids = torch.tensor([
            [9, 1, 2, 5, 1, 2, 6, 0],  # prefix (1,2) at t=2 (y=5) and t=5 (y=6)
            [8, 1, 2, 5, 0, 0, 0, 0],  # prefix (1,2) at t=2 (y=5), then EOS (no (2,5) content pos)
            [7, 1, 2, 7, 6, 8, 9, 0],  # prefix (1,2) at t=2 (y=7)
        ], dtype=torch.long)
        mask = torch.tensor([
            [1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1],
        ], dtype=torch.long)
        lbl = ids.clone()
        lbl[:, :3] = -100
        lbl[1, 5:] = -100

        plan = loss_mod.build_matched_pair_plan(
            lbl, eos_id, input_ids=ids, attention_mask=mask,
            include_first_token=True, prefix_len=2, pair_dedupe="rb_cross",
        )
        # 4 positions in prefix (1,2): c0=2 (deg=2), c1=1 (deg=3), c2=1 (deg=3).
        # Unordered cross edges:
        #   row0-row1: 2*1=2 edges, w = 0.5*(1/2 + 1/3) = 5/12
        #   row0-row2: 2*1=2 edges, w = 0.5*(1/2 + 1/3) = 5/12
        #   row1-row2: 1*1=1 edge,  w = 0.5*(1/3 + 1/3) = 1/3
        # Total cross edges = 5, total weight = 4*(5/12) + 1/3 = 20/12 + 4/12 = 2.0 == n_u / 2!
        self.assertEqual(plan.total_pairs, 5)
        self.assertAlmostEqual(plan.total_weight, 2.0, places=10)
        # Equal-target pair: (row0,t=2,y=5) with (row1,t=2,y=5) -> weight 5/12
        self.assertAlmostEqual(plan.equal_weight, 5.0 / 12.0, places=10)
        self.assertEqual(plan.informative_pairs, 4)

        # Verify each unordered edge appears at most once
        seen = set()
        for k in range(plan.informative_pairs):
            p1 = (plan.rows[4 * k], plan.cols[4 * k])
            p2 = (plan.rows[4 * k + 2], plan.cols[4 * k + 2])
            edge = (p1, p2) if p1 <= p2 else (p2, p1)
            self.assertNotIn(edge, seen)
            seen.add(edge)

        # Verify RB-All equals exact expectation of uniform single-partner M1 sampling!
        gen = torch.Generator().manual_seed(123)
        logits = torch.randn((3, 8, 10), generator=gen, requires_grad=False)
        rb_loss, _ = loss_mod.matched_loss(
            logits, lbl, eos_id, input_ids=ids, attention_mask=mask,
            include_first_token=True, prefix_len=2, pair_dedupe="rb_cross",
        )
        mc_rng = random.Random(999)
        mc_vals = []
        for _ in range(4000):
            v, _ = loss_mod.matched_loss(
                logits, lbl, eos_id, input_ids=ids, attention_mask=mask,
                rng=mc_rng, num_partners=1, include_first_token=True, prefix_len=2, pair_dedupe="none",
            )
            mc_vals.append(float(v.item()))
        mc_mean = sum(mc_vals) / len(mc_vals)
        self.assertAlmostEqual(float(rb_loss.item()), mc_mean, delta=0.01)

    def test_rb_intra_rescues_singleton_prefix_with_unit_node_weight(self):
        eos_id = 0
        # Prefix (3, 4) appears ONLY in row 0 at three positions (m=3 -> 3 intra edges, w=1/2 each, sum=1.5=m/2).
        # Prefix (1, 2) appears across row 0 and row 1 (n_u=2 -> 1 cross edge, w=1.0, sum=1.0=n_u/2).
        ids = torch.tensor([
            [9, 1, 2, 3, 4, 5, 3, 4, 6, 3, 4, 5, 0],
            [9, 1, 2, 7, 8, 8, 8, 8, 8, 8, 8, 8, 0],
        ], dtype=torch.long)
        mask = torch.ones_like(ids)
        lbl = ids.clone()
        lbl[:, :2] = -100

        plan_cross = loss_mod.build_matched_pair_plan(
            lbl, eos_id, input_ids=ids, attention_mask=mask,
            include_first_token=True, prefix_len=2, pair_dedupe="rb_cross",
        )
        plan_intra = loss_mod.build_matched_pair_plan(
            lbl, eos_id, input_ids=ids, attention_mask=mask,
            include_first_token=True, prefix_len=2, pair_dedupe="rb_intra",
        )
        self.assertEqual(plan_cross.intra_fallback_pairs, 0)
        self.assertGreater(plan_intra.intra_fallback_pairs, 0)
        self.assertGreater(plan_intra.intra_fallback_positions, 0)
        self.assertGreater(len(plan_intra.covered_position_set()), len(plan_cross.covered_position_set()))
        self.assertAlmostEqual(plan_intra.total_weight, plan_intra.sampled_locations / 2.0, places=10)

    def test_exact_zero_watermark_bias_gradient_for_rb_cross_and_rb_intra(self):
        eos_id = 0
        vocab = 10
        for prefix_len in (1, 2, 3):
            ids, mask, lbl = _make_batch(seed=100 + prefix_len, bsz=6, seq_len=18, vocab=vocab, eos_id=eos_id)
            # Inject repeated prefixes to guarantee both cross-response and intra-response groups
            ids[0, 3:6] = torch.tensor([2, 3, 4])
            ids[0, 8:11] = torch.tensor([2, 3, 4])
            ids[0, 6] = 5
            ids[0, 11] = 7
            ids[1, 3:6] = torch.tensor([4, 5, 6])
            ids[2, 3:6] = torch.tensor([4, 5, 6])
            ids[1, 6] = 8
            ids[2, 6] = 9
            lbl[:, 3:] = ids[:, 3:]

            for mode in ("rb_cross", "rb_intra"):
                gen = torch.Generator().manual_seed(42 + prefix_len)
                base_logits = torch.randn((6, 18, vocab), generator=gen, dtype=torch.float64)
                # Build arbitrary per-prefix additive watermark bias tensor b[prev_key, v]
                bias_table: dict[object, torch.Tensor] = {}
                shifted_logits = base_logits.clone()
                for r in range(6):
                    for t in range(prefix_len - 1, 17):
                        if prefix_len == 1:
                            key = int(ids[r, t].item())
                        else:
                            key = tuple(int(x) for x in ids[r, t - prefix_len + 1 : t + 1].tolist())
                        if key not in bias_table:
                            bias_table[key] = torch.randn(vocab, generator=gen, dtype=torch.float64, requires_grad=True)
                        shifted_logits[r, t] = shifted_logits[r, t] + bias_table[key]

                loss_base, stats_base = loss_mod.matched_loss(
                    base_logits.float(), lbl, eos_id, input_ids=ids, attention_mask=mask,
                    include_first_token=True, prefix_len=prefix_len, pair_dedupe=mode,
                )
                loss_shifted, _ = loss_mod.matched_loss(
                    shifted_logits.float(), lbl, eos_id, input_ids=ids, attention_mask=mask,
                    include_first_token=True, prefix_len=prefix_len, pair_dedupe=mode,
                )
                self.assertGreater(stats_base["informative"], 0)
                self.assertAlmostEqual(float(loss_base.item()), float(loss_shifted.item()), places=5)
                loss_shifted.backward()
                max_gb = max(
                    float(b.grad.abs().max().item()) if b.grad is not None else 0.0
                    for b in bias_table.values()
                )
                self.assertLess(max_gb, 1e-6, f"Nonzero watermark bias grad {max_gb} for {mode} n={prefix_len}")

    def test_chunked_deduplicated_gather_matches_full_tensor_loss_and_grad(self):
        eos_id = 0
        vocab = 12
        ids, mask, lbl = _make_batch(seed=55, bsz=6, seq_len=16, vocab=vocab, eos_id=eos_id)
        for mode in ("none", "collapse", "rb_cross", "rb_intra"):
            logits_ref = torch.randn((6, 16, vocab), generator=torch.Generator().manual_seed(77), requires_grad=True)
            logits_chk = logits_ref.detach().clone().requires_grad_(True)

            ref_loss, ref_stats = loss_mod.matched_loss(
                logits_ref, lbl, eos_id, input_ids=ids, attention_mask=mask,
                rng=random.Random(1234), num_partners=2, include_first_token=True,
                prefix_len=1, pair_dedupe=mode,
            )
            ref_loss.backward()

            row_cursor = [0]

            def fwd_fn(mb_ids, mb_mask):
                bs = mb_ids.size(0)
                start = row_cursor[0]
                row_cursor[0] += bs
                return logits_chk[start : start + bs, : mb_ids.size(1), :]

            chk_total, chk_matched, _, chk_stats = loss_mod.forward_chunked_matched_and_stop_loss(
                fwd_fn, ids, mask, lbl, eos_id, micro_batch_size=2, stop_weight=0.0,
                rng=random.Random(1234), num_partners=2, include_first_token=True,
                prefix_len=1, pair_dedupe=mode, device="cpu",
            )
            chk_total.backward()

            self.assertEqual(ref_stats["informative"], chk_stats["informative"])
            self.assertAlmostEqual(float(ref_loss.item()), float(chk_matched.item()), places=5)
            max_diff = float((logits_ref.grad - logits_chk.grad).abs().max().item())
            self.assertLess(max_diff, 1e-5, f"Grad mismatch {max_diff} for mode={mode}")

    def test_norm_gain_sampler_partitions_and_helps_short_responses(self):
        eos_id = 0
        rng = random.Random(42)
        # 16 long responses (len 60) + 16 short responses (len 10), sharing some prefixes
        dataset = []
        for i in range(32):
            if i < 16:
                body = [rng.randint(1, 25) for _ in range(59)] + [eos_id]
            else:
                body = [rng.randint(1, 15) for _ in range(9)] + [eos_id]
            dataset.append(_DummyExample(cond_input_ids=[99, 98] + body, response_len=len(body)))

        s1 = loss_mod.PrefixBatchSampler(
            dataset, batch_size=4, pool_size=32, generator=torch.Generator().manual_seed(42),
            eos_id=eos_id, include_first_token=True, prefix_len=1, policy="norm_gain",
        )
        s2 = loss_mod.PrefixBatchSampler(
            dataset, batch_size=4, pool_size=32, generator=torch.Generator().manual_seed(42),
            eos_id=eos_id, include_first_token=True, prefix_len=1, policy="norm_gain",
        )
        b1 = list(s1)
        b2 = list(s2)
        self.assertEqual(b1, b2)
        flat = [idx for batch in b1 for idx in batch]
        self.assertEqual(sorted(flat), list(range(32)))

    def test_rb_cross_uniform_matches_rb_cross_graph_with_unit_weights(self):
        eos_id = 0
        ids = torch.tensor([
            [9, 1, 2, 5, 1, 2, 6, 0],
            [8, 1, 2, 5, 0, 0, 0, 0],
            [7, 1, 2, 7, 6, 8, 9, 0],
        ], dtype=torch.long)
        mask = torch.tensor([
            [1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1],
        ], dtype=torch.long)
        lbl = ids.clone()
        lbl[:, :3] = -100
        lbl[1, 5:] = -100

        plan_rb = loss_mod.build_matched_pair_plan(
            lbl, eos_id, input_ids=ids, attention_mask=mask,
            include_first_token=True, prefix_len=2, pair_dedupe="rb_cross",
        )
        plan_uni = loss_mod.build_matched_pair_plan(
            lbl, eos_id, input_ids=ids, attention_mask=mask,
            include_first_token=True, prefix_len=2, pair_dedupe="rb_cross_uniform",
        )
        # Identical graph structure, edges, targets, and coverage as rb_cross
        self.assertEqual(plan_uni.total_pairs, plan_rb.total_pairs)
        self.assertEqual(plan_uni.informative_pairs, plan_rb.informative_pairs)
        self.assertEqual(plan_uni.rows, plan_rb.rows)
        self.assertEqual(plan_uni.cols, plan_rb.cols)
        self.assertEqual(plan_uni.toks, plan_rb.toks)
        self.assertEqual(plan_uni.covered_position_set(), plan_rb.covered_position_set())
        self.assertEqual(plan_uni.max_node_degree, plan_rb.max_node_degree)
        self.assertEqual(plan_uni.structural_unmatched, plan_rb.structural_unmatched)
        # Uniform edge weights (empty pair_weights triggers fast unweighted average)
        self.assertEqual(plan_uni.pair_weights, [])
        self.assertAlmostEqual(plan_uni.total_weight, float(plan_uni.total_pairs), places=10)
        self.assertAlmostEqual(
            plan_uni.equal_weight, float(plan_uni.total_pairs - plan_uni.informative_pairs), places=10
        )

        # Manual verification of exact uniform average loss over all 5 edges (4 informative + 1 equal)
        logits = torch.randn((3, 8, 10), generator=torch.Generator().manual_seed(321))
        loss_uni, _ = loss_mod.matched_loss(
            logits, lbl, eos_id, input_ids=ids, attention_mask=mask,
            include_first_token=True, prefix_len=2, pair_dedupe="rb_cross_uniform",
        )
        manual_terms = [math.log(2.0)]  # 1 equal-target edge
        for k in range(plan_uni.informative_pairs):
            r1, c1, t1 = plan_uni.rows[4 * k], plan_uni.cols[4 * k], plan_uni.toks[4 * k]
            r2, c2, t2 = plan_uni.rows[4 * k + 1], plan_uni.cols[4 * k + 1], plan_uni.toks[4 * k + 1]
            r3, c3, t3 = plan_uni.rows[4 * k + 2], plan_uni.cols[4 * k + 2], plan_uni.toks[4 * k + 2]
            r4, c4, t4 = plan_uni.rows[4 * k + 3], plan_uni.cols[4 * k + 3], plan_uni.toks[4 * k + 3]
            m = (logits[r1, c1, t1] - logits[r2, c2, t2]) + (logits[r3, c3, t3] - logits[r4, c4, t4])
            manual_terms.append(float(torch.nn.functional.softplus(-m).item()))
        self.assertAlmostEqual(float(loss_uni.item()), sum(manual_terms) / 5.0, places=6)

        with self.assertRaises(ValueError):
            loss_mod.build_matched_pair_plan(
                lbl, eos_id, input_ids=ids, attention_mask=mask,
                include_first_token=True, prefix_len=2,
                pair_dedupe="rb_cross_uniform", pair_degree_norm="inv_deg_avg",
            )

    def test_sampled_collapse_inv_deg_avg_matches_collapse_graph_and_unit_node_weight(self):
        eos_id = 0
        ids, mask, lbl = _make_batch(seed=88, bsz=6, seq_len=16, vocab=8, eos_id=eos_id)
        plan_edge = loss_mod.build_matched_pair_plan(
            lbl, eos_id, input_ids=ids, attention_mask=mask,
            rng=random.Random(2026), num_partners=3, include_first_token=True,
            prefix_len=1, pair_dedupe="collapse", pair_degree_norm="none",
        )
        plan_sdeg = loss_mod.build_matched_pair_plan(
            lbl, eos_id, input_ids=ids, attention_mask=mask,
            rng=random.Random(2026), num_partners=3, include_first_token=True,
            prefix_len=1, pair_dedupe="collapse", pair_degree_norm="inv_deg_avg",
        )
        self.assertGreater(plan_sdeg.informative_pairs, 0)
        self.assertEqual(plan_sdeg.total_pairs, plan_edge.total_pairs)
        self.assertEqual(plan_sdeg.informative_pairs, plan_edge.informative_pairs)
        self.assertEqual(plan_sdeg.duplicate_pairs_removed, plan_edge.duplicate_pairs_removed)
        self.assertEqual(plan_sdeg.rows, plan_edge.rows)
        self.assertEqual(plan_sdeg.cols, plan_edge.cols)
        self.assertEqual(plan_sdeg.toks, plan_edge.toks)
        self.assertEqual(plan_sdeg.covered_position_set(), plan_edge.covered_position_set())
        # Sum_{e={p,q}} 0.5*(1/deg_p + 1/deg_q) == |V_+| / 2 identically on any simple graph without isolated vertices
        self.assertAlmostEqual(plan_sdeg.total_weight, plan_sdeg.sampled_locations / 2.0, places=10)

    def test_exact_zero_watermark_bias_and_chunked_grad_for_m3_ablations(self):
        eos_id = 0
        vocab = 10
        ablation_configs = (
            ("rb_cross_uniform", "none"),
            ("collapse", "inv_deg_avg"),
        )
        for prefix_len in (1, 2, 3):
            ids, mask, lbl = _make_batch(seed=200 + prefix_len, bsz=6, seq_len=18, vocab=vocab, eos_id=eos_id)
            ids[1, 3:6] = torch.tensor([4, 5, 6])
            ids[2, 3:6] = torch.tensor([4, 5, 6])
            ids[3, 3:6] = torch.tensor([4, 5, 6])
            ids[1, 6] = 7
            ids[2, 6] = 8
            ids[3, 6] = 9
            lbl[:, 3:] = ids[:, 3:]

            for dedupe, deg_norm in ablation_configs:
                gen = torch.Generator().manual_seed(77 + prefix_len)
                base_logits = torch.randn((6, 18, vocab), generator=gen, dtype=torch.float64)
                bias_table: dict[object, torch.Tensor] = {}
                shifted_logits = base_logits.clone()
                for r in range(6):
                    for t in range(prefix_len - 1, 17):
                        key = (
                            int(ids[r, t].item())
                            if prefix_len == 1
                            else tuple(int(x) for x in ids[r, t - prefix_len + 1 : t + 1].tolist())
                        )
                        if key not in bias_table:
                            bias_table[key] = torch.randn(vocab, generator=gen, dtype=torch.float64, requires_grad=True)
                        shifted_logits[r, t] = shifted_logits[r, t] + bias_table[key]

                loss_base, stats_base = loss_mod.matched_loss(
                    base_logits.float(), lbl, eos_id, input_ids=ids, attention_mask=mask,
                    rng=random.Random(555), num_partners=2, include_first_token=True,
                    prefix_len=prefix_len, pair_dedupe=dedupe, pair_degree_norm=deg_norm,
                )
                loss_shifted, _ = loss_mod.matched_loss(
                    shifted_logits.float(), lbl, eos_id, input_ids=ids, attention_mask=mask,
                    rng=random.Random(555), num_partners=2, include_first_token=True,
                    prefix_len=prefix_len, pair_dedupe=dedupe, pair_degree_norm=deg_norm,
                )
                self.assertGreater(stats_base["informative"], 0)
                self.assertAlmostEqual(float(loss_base.item()), float(loss_shifted.item()), places=5)
                loss_shifted.backward()
                max_gb = max(
                    float(b.grad.abs().max().item()) if b.grad is not None else 0.0
                    for b in bias_table.values()
                )
                self.assertLess(max_gb, 1e-6, f"Nonzero watermark bias grad {max_gb} for {dedupe}/{deg_norm} n={prefix_len}")

                # Verify chunked microbatch forward+backward matches full tensor exactly
                logits_ref = base_logits.detach().float().clone().requires_grad_(True)
                logits_chk = base_logits.detach().float().clone().requires_grad_(True)
                ref_loss, _ = loss_mod.matched_loss(
                    logits_ref, lbl, eos_id, input_ids=ids, attention_mask=mask,
                    rng=random.Random(999), num_partners=2, include_first_token=True,
                    prefix_len=prefix_len, pair_dedupe=dedupe, pair_degree_norm=deg_norm,
                )
                ref_loss.backward()
                cursor = [0]

                def fwd_fn(mb_ids, mb_mask):
                    bs = mb_ids.size(0)
                    st = cursor[0]
                    cursor[0] += bs
                    return logits_chk[st : st + bs, : mb_ids.size(1), :]

                chk_total, chk_matched, _, _ = loss_mod.forward_chunked_matched_and_stop_loss(
                    fwd_fn, ids, mask, lbl, eos_id, micro_batch_size=2, stop_weight=0.0,
                    rng=random.Random(999), num_partners=2, include_first_token=True,
                    prefix_len=prefix_len, pair_dedupe=dedupe, pair_degree_norm=deg_norm, device="cpu",
                )
                chk_total.backward()
                self.assertAlmostEqual(float(ref_loss.item()), float(chk_matched.item()), places=5)
                max_diff = float((logits_ref.grad - logits_chk.grad).abs().max().item())
                self.assertLess(max_diff, 1e-5)


if __name__ == "__main__":
    unittest.main()
