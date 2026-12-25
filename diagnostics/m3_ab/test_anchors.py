"""Check the committed controls against Tables 16 and 23 without using a GPU."""
import unittest
from unittest.mock import patch

from diagnostics.m3_ab import anchors
from diagnostics.m3_auto import scoring


class AnchorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = anchors.controls()

    def test_score_and_status(self):
        self.assertEqual(set(self.rows), {"m1", "m12", "pg"})
        for kind, records in self.rows.items():
            self.assertEqual(set(records), {1, 2, 3})
            for n, row in records.items():
                with self.subTest(kind=kind, n=n):
                    self.assertEqual(row["seed"], 42)
                    self.assertTrue(row["source"])
                    fresh = scoring.score(n, row["dolly"], row["math"])
                    self.assertEqual(fresh, {key: row[key] for key in fresh})
                    self.assertEqual(row["gate"], kind == "pg" or n != 3)
                    if not row["gate"]:
                        self.assertEqual(row["reasons"], ["math ow_orig_tpr5=11.29%>10%"])
                    if kind == "m12":
                        self.assertEqual((row["dolly_score"], row["math_score"]), (0, 0))
                    if kind == "pg":
                        self.assertEqual(row, scoring.pg(n))

    def test_m1_paper_columns(self):
        # M1, B=8, P=0, K=1. Compare at the paper's displayed precision.
        examples = {
            "dolly": [(1.2752, .9688, 7.0, .263, 59.18),
                      (1.2988, .9957, 12.4, .268, 58.53),
                      (1.3149, 1.0058, 15.8, .267, 60.17)],
            "math": [(37.60, 56.50, 39.88, 58.00, 19.20, .3142, 30.8),
                     (38.97, 54.30, 41.47, 55.50, 21.80, .3189, 30.4),
                     (39.73, 52.20, 40.64, 55.30, 20.60, .3369, 34.2)],
        }
        for domain, refs in examples.items():
            for n, ref in enumerate(refs, start=1):
                with self.subTest(domain=domain, n=n):
                    metrics = self.rows["m1"][n][domain]
                    self.assertEqual(tuple(round(metrics[k], v[2])
                                           for k, v in scoring.METRICS[domain].items()), ref)

    def test_dolly_legacy_protocol(self):
        for kind, expected in (("m1", (-.41, -.42, .83, 1.59, 1.54)),
                               ("m12", (-.09, -.14, .62, 0.0, 1.59))):
            row = self.rows[kind][1]
            self.assertIn("legacy OW", row["source"])
            keys = ("bb_full_z", "bb_sander_z", "ow_orig_z", "ow_orig_tpr5", "ow_train_z")
            self.assertEqual(tuple(round(row["dolly"][k], 2) for k in keys), expected)

    def test_refuse_changed_m12_even_if_totals_cancel(self):
        original = anchors._math

        def changed(kind, n):
            metrics, source = original(kind, n)
            if kind == "m12" and n == 2:
                metrics["chat_gsm8k"] += 1
                metrics["chat_svamp"] -= 1
            return metrics, source

        with patch.object(anchors, "_math", changed), self.assertRaisesRegex(ValueError, r"M1\+M2 n=2"):
            anchors.controls()


if __name__ == "__main__":
    unittest.main()
