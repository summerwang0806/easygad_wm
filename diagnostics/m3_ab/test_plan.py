"""Exercise the promotion policy through incremental, CPU-only job completions."""
import unittest

from diagnostics.m3_auto import scoring
from diagnostics.m3_ab.plan import (
    CROSS, EDGE, EMA, GAIN, JOINT, VIEW, Cell, plan,
)


def _metrics(n, domain, gain):
    """Synthetic control with one column changed to give exactly this domain score."""
    record = {k: spec[0][n - 1] for k, spec in scoring.METRICS[domain].items()}
    record.update(bb_full_z=0, bb_sander_z=0, ow_train_z=0, ow_orig_z=0, ow_orig_tpr5=0)
    if domain == "dolly":
        record["avg5"] += 2 * gain
    else:
        record["chat_gsm8k"] += 14 * gain
    return record


def _fill(records, pending, gains=None):
    for cell, domain in pending:
        name = cell.job(domain)
        if name in records:
            raise AssertionError(f"Already paid for {name}")
        records[name] = _metrics(cell.n, domain, (gains or {}).get(cell.method, 1))


def _screen(gains):
    records = {}
    for _ in range(2):
        _fill(records, plan(records)[0], gains)
    return records


class PlanTests(unittest.TestCase):
    def test_history_excluded_and_no_early_advancement(self):
        pending, _, _ = plan({})
        first = [f"{method}_n2_s42_{domain}" for domain in ("math", "dolly")
                 for method in ("A_edge", "A_gain", "B_ema", "B_view")]
        self.assertEqual([c.job(d) for c, d in pending], first)
        records = {}
        _fill(records, pending[:-1])
        remaining, result, rows = plan(records)
        self.assertEqual(remaining, pending[-1:])
        self.assertEqual(len(rows), 3)
        self.assertNotIn(Cell(VIEW, 2), rows)
        self.assertEqual(len(result["stages"]), 1)
        self.assertFalse(result["finalists"])

    def test_only_best_passing_b_crossed_using_weaker_domain_first(self):
        records = {}
        _fill(records, plan({})[0], {VIEW: .75})
        records[Cell(EMA, 2).job("math")] = _metrics(2, "math", .6)
        # EMA has a higher mean (.8 vs .75), but a lower worst domain.
        self.assertEqual({c.method for c, _ in plan(records)[0]}, {JOINT, CROSS[VIEW]})
        records[Cell(VIEW, 2).job("dolly")]["bb_full_z"] = 2
        self.assertEqual({c.method for c, _ in plan(records)[0]}, {JOINT, CROSS[EMA]})
        for row in records.values():
            row["bb_full_z"] = 2
        pending, result, _ = plan(records)
        self.assertFalse(pending)
        self.assertFalse(result["stages"][1]["required"])
        self.assertEqual(result["status"], "no_eligible_method")

    def test_gain_cannot_win_and_joint_must_beat_both_parents(self):
        records = _screen({GAIN: 2, JOINT: 2, EMA: 0, VIEW: -1, CROSS[EMA]: 0})
        todo, result, _ = plan(records)
        self.assertEqual(todo, [(Cell(EDGE, 3), "math")])
        self.assertEqual(result["finalists"], [EDGE.name])
        self.assertIn("no mean gain over A_gain", result["screen"][JOINT.name]["rejected"])
        self.assertIn("nonpositive two-domain mean", result["screen"][EMA.name]["rejected"])
        self.assertNotIn(GAIN.name, result["screen"])

    def test_n3_math_is_a_barrier_and_skips_failed_finalists(self):
        records = _screen({EMA: 1.5})
        todo, _, _ = plan(records)
        self.assertEqual(todo, [(Cell(EDGE, 3), "math"), (Cell(EMA, 3), "math")])
        _fill(records, todo[:1])
        records[Cell(EDGE, 3).job("math")]["ow_orig_tpr5"] = 11.29
        self.assertEqual(plan(records)[0], todo[1:])
        _fill(records, todo[1:])
        remainder, result, rows = plan(records)
        self.assertNotIn(Cell(EDGE, 3), rows)
        self.assertIn(EDGE.name, result["n3_rejections"])
        self.assertEqual(remainder, [(Cell(EMA, 3), "dolly"), (Cell(EMA, 1), "math"),
                                     (Cell(EMA, 1), "dolly")])
        records[Cell(EMA, 3).job("math")]["ow_orig_tpr5"] = 12.90
        self.assertEqual(plan(records)[1]["status"], "no_eligible_method")
        records[Cell(EMA, 3).job("math")]["ow_orig_tpr5"] = 0
        _fill(records, remainder)
        end, result, _ = plan(records)
        self.assertEqual((end, result["champion"]), ([], EMA.name))
        self.assertFalse(result["stages"][-1]["required"])

    def test_cross_width_final_gates_and_utility_checks(self):
        records = _screen({EMA: 1.5})
        for _ in range(2):
            _fill(records, plan(records)[0])
        records[Cell(EMA, 3).job("dolly")]["bb_full_z"] = -1.9
        changed = records[Cell(EDGE, 1).job("math")] = _metrics(1, "math", -2.1)
        todo, result, _ = plan(records)
        self.assertFalse(todo)
        self.assertEqual(result["status"], "no_eligible_method")
        self.assertFalse(result["final"][EMA.name]["summary"]["gate"])
        edge = result["final"][EDGE.name]
        self.assertLess(edge["summary"]["math_score"], 0)
        # Improving NLL cannot mask a negative mean across the five tasks.
        changed["clean_nll"] -= .07
        edge = plan(records)[1]["final"][EDGE.name]
        self.assertGreater(edge["summary"]["score"], 0)
        self.assertIn("mean Dolly 5T or mean Math task accuracy regressed", edge["rejected"])

    def test_full_budget_resume_and_until(self):
        # Both composite finalists advance. Only the winning parents cost R5 jobs.
        gains = {VIEW: 1.25, JOINT: 2, CROSS[VIEW]: 1.5}
        records = {}
        for rd, count in enumerate((8, 4, 2, 6, 8), 1):
            todo, result, _ = plan(records, until=rd)
            self.assertEqual(result["status"], "running")
            self.assertEqual(len(todo), count)
            if rd == 5:
                self.assertEqual(result["provisional"], JOINT.name)
                self.assertEqual({c.method for c, _ in todo}, {EDGE, GAIN})
                self.assertEqual({c.n for c, _ in todo}, {1, 3})
            _fill(records, reversed(todo[1:]), gains)
            last, result, _ = plan(records, until=rd)
            self.assertEqual(last, todo[:1])
            self.assertIsNone(result["champion"])
            _fill(records, last, gains)
            end, result, _ = plan(records, until=rd)
            self.assertFalse(end)
            self.assertEqual(len(result["stages"]), rd)
            if rd < 5:
                self.assertEqual(result["status"], "paused")
                self.assertIsNone(result["champion"])
        self.assertEqual(len(records), 28)
        self.assertEqual(result["finalists"], [JOINT.name, CROSS[VIEW].name])
        self.assertEqual((result["status"], result["champion"]), ("complete", JOINT.name))
        ablations = result["final"][JOINT.name]["ablations"]
        self.assertEqual(set(ablations), {GAIN.name, EDGE.name})
        self.assertEqual(ablations[EDGE.name]["delta"]["mean_score"], 1)
        self.assertEqual(plan(dict(reversed(list(records.items()))))[1], result)

    def test_b_winner_reuses_edge_and_can_drop_it_after_ablation(self):
        cross = CROSS[EMA]
        gains = {EMA: 1.25, cross: 1.5}
        records = _screen(gains)
        for _ in range(2):
            _fill(records, plan(records)[0], gains)
        todo, result, _ = plan(records)
        self.assertEqual(result["provisional"], cross.name)
        self.assertEqual(len(todo), 4)
        self.assertTrue(all(c.method == EMA for c, _ in todo))
        _fill(records, todo, {EMA: 2})
        end, result, _ = plan(records)
        self.assertFalse(end)
        self.assertEqual(len(records), 24)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["champion"], EMA.name)
        self.assertIn("no overall mean gain over B_ema", result["final"][cross.name]["rejected"])

    def test_gain_alone_cannot_be_claimed_as_m3(self):
        gains = {JOINT: 1.5, EDGE: 0, EMA: 0, VIEW: 0, CROSS[EMA]: 0}
        records = _screen(gains)
        for _ in range(3):
            _fill(records, plan(records)[0], {**gains, GAIN: 2})
        todo, result, _ = plan(records)
        self.assertFalse(todo)
        self.assertEqual(result["status"], "inconclusive_ablation")
        self.assertIsNone(result["champion"])


if __name__ == "__main__":
    unittest.main()
