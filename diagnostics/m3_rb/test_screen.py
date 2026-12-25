"""Unit tests for diagnostics/m3_rb/screen.py."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from diagnostics.m3_ab.anchors import controls
from diagnostics.m3_rb import screen


class TestM3RBScreen(unittest.TestCase):
    def test_phase1_and_phase2_job_lists(self):
        p1 = screen.target_jobs(1)
        self.assertEqual(len(p1), 6)
        self.assertEqual(
            [c.job(d) for c, d in p1],
            [
                "RB_cross_n2_s42_math",
                "RB_intra_n2_s42_math",
                "NG_RB_cross_n2_s42_math",
                "RB_cross_n2_s42_dolly",
                "RB_intra_n2_s42_dolly",
                "NG_RB_cross_n2_s42_dolly",
            ],
        )

        p2 = screen.target_jobs(2, "RB_cross")
        self.assertEqual(len(p2), 6)
        self.assertTrue(all(c.method == screen.RB_CROSS for c, _ in p2))

        p2_ab = screen.target_jobs(2, "NG_RB_cross", with_m2_ablation=True)
        self.assertEqual(len(p2_ab), 12)
        self.assertEqual(sum(1 for c, _ in p2_ab if c.method == screen.NORM_GAIN), 6)

    def test_train_args_for_each_candidate(self):
        a_cross = screen.train_args(screen.Cell(screen.RB_CROSS, 2), "math", "stu", Path("ckpt"))
        self.assertEqual(a_cross["match_pool_policy"], "gain")
        self.assertEqual(a_cross["pair_dedupe"], "rb_cross")
        self.assertEqual(a_cross["pair_degree_norm"], "none")
        self.assertEqual(a_cross["pair_prefix_balance"], "none")

        a_intra = screen.train_args(screen.Cell(screen.RB_INTRA, 2), "dolly", "stu", Path("ckpt"))
        self.assertEqual(a_intra["match_pool_policy"], "gain")
        self.assertEqual(a_intra["pair_dedupe"], "rb_intra")

        a_ng = screen.train_args(screen.Cell(screen.NG_RB_CROSS, 2), "math", "stu", Path("ckpt"))
        self.assertEqual(a_ng["match_pool_policy"], "norm_gain")
        self.assertEqual(a_ng["pair_dedupe"], "rb_cross")

    def test_refresh_and_report_render_empty_run(self):
        refs = controls()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            pending, snap = screen.refresh(out, refs, phase=1, write=True)
            self.assertEqual(len(pending), 6)
            report_text = (out / "M3_RB_REPORT.md").read_text(encoding="utf-8")
            self.assertIn("M3-RB Screening", report_text)
            self.assertIn("A_gain (M1+M2) n2", report_text)
            self.assertIn("A_gain_edge n2", report_text)
            summary = json.loads((out / "rb_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(len(summary["pending"]), 6)

    def test_parse_validation(self):
        args = screen.parse(["--gpu", "1", "--phase", "1", "--dry-run"])
        self.assertEqual(args.gpu, 1)
        self.assertTrue(args.dry_run)
        with self.assertRaises(SystemExit):
            screen.parse(["--phase", "2"])


if __name__ == "__main__":
    unittest.main()
