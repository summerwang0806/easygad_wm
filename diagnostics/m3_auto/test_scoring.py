"""CPU-only regression tests using the committed evaluation records."""
import json
from pathlib import Path
import tempfile
import unittest

from diagnostics.m3_auto import scoring as s


class ScoringTests(unittest.TestCase):
    def test_real_controls(self):
        for n in (1, 2, 3):
            if n == 1:
                root = s.RESULTS / "m3_search/math_missing_controls"
                name = "math_n1_m1m2_b16_p256_k4"
                # No directly comparable Dolly n=1 JSON for this control.
                d = dict(s.pg(1)["dolly"], clean_nll=1.2642, q1_nll=0.9560,
                         severe_rep_pct=5.6, rouge_14b=0.273, avg5=58.80)
            else:
                root = s.RESULTS / f"math_distill/gsm8k_05b/ngram/n{n}"
                name = f"math_n{n}_matched_p{n}_s42"
                pool = {2: 1024, 3: 2048}[n]
                tag = f"n{n}_matched_p{n}_b16_p{pool}_s42"
                path = s.RESULTS / f"matched_distillation/ngram_probe/n{n}" / tag
                d = s.parse_dolly_eval(path / "ngram_eval_record.json", n, tag)
            m = s.parse_math_eval(root / "wm_audit" / name / "ngram_eval_record.json",
                                  root / "eval_5shot" / name / "math_5shot_metrics.json",
                                  root / "eval_chat" / name / "math_5shot_metrics.json", n, name)
            row = s.score(n, d, m)
            self.assertEqual(row["dolly_score"], 0)
            self.assertEqual(row["math_score"], 0)
            self.assertEqual(row["gate"], n != 3)
            if n == 3:
                self.assertIn("ow_orig_tpr5", row["reasons"][0])

    def test_historical_runs_and_weak_domain(self):
        rows = [s.manual(name) for name in s.MANUAL]
        self.assertTrue(all(row["gate"] for row in rows))
        best = max(rows, key=lambda r: r["score"])
        self.assertEqual(best["source"], "pb_B_w03")
        self.assertEqual(best["dolly"]["avg5"], 59.70)
        self.assertEqual(best["math"]["math500"], 21.4)
        self.assertIn("math500_strict", best["math"])
        self.assertNotIn("lambada_acc", best["breakdown"]["dolly"])
        self.assertGreater(best["mean_score"], 0)
        self.assertAlmostEqual(best["score"], -0.0307142857)
        self.assertTrue(s.aggregate([s.pg(n) for n in (1, 2, 3)])["gate"])

    def test_all_seeds_must_pass_and_widths_have_equal_weight(self):
        a, b = s.pg(1), s.pg(2)
        bad = s.score(1, dict(a["dolly"], bb_full_z=-1.65001, avg5=58), a["math"])
        summary = s.aggregate([a, bad, b])
        self.assertFalse(summary["gate"])
        self.assertIn("bb_full_z", summary["reasons"][0])
        expected = (a["dolly_score"] + bad["dolly_score"] + 2 * b["dolly_score"]) / 4
        self.assertAlmostEqual(summary["dolly_score"], expected)
        with self.assertRaises(ValueError):
            s.aggregate([])

    def test_no_silent_substitution(self):
        row = s.manual("pb_A_w05")
        for key, value in (("ow_train_z", None), ("clean_nll", 0), ("bb_full_z", float("nan")),
                           ("chat_svamp", float("inf")), ("math500", True), ("math500", 101)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                s.score(1, row["dolly"], {**row["math"], key: value})
        with self.assertRaises(ValueError):
            s.score(1, {}, row["math"])
        with self.assertRaises(ValueError):
            s.score(0, row["dolly"], row["math"])

    def test_invalid_or_partial_files(self):
        root = s.RESULTS / "m3u_pnce_base_sweep"
        path = root / "dolly/pb_B_w03/ngram_eval_record.json"
        with self.assertRaises(ValueError):
            s.parse_dolly_eval(path, 2)
        with self.assertRaises(ValueError):
            s.parse_dolly_eval(path, 1, "wrong_model")
        with self.assertRaises(ValueError):
            s.parse_math_eval(root / "math_wm/pb_B_w03/ngram_eval_record.json",
                              root / "math_comp/pb_B_w03/math_5shot_metrics.json",
                              root / "math_chat/pb_B_w05/math_5shot_metrics.json", 1)
        with tempfile.TemporaryDirectory() as tmp:
            partial = Path(tmp) / "bad.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            del data["lm_eval"]["lambada_acc"]
            partial.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                s.parse_dolly_eval(partial, 1)
            chat = root / "math_chat/pb_B_w03/math_5shot_metrics.json"
            with self.assertRaises(ValueError):
                s.parse_math_benchmark(chat, "completion")
            data = json.loads(chat.read_text(encoding="utf-8"))
            data["limited"] = True
            partial.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                s.parse_math_benchmark(partial, "chat")


if __name__ == "__main__":
    unittest.main()
