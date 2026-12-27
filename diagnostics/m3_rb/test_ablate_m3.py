"""Unit tests for diagnostics/m3_rb/ablate_m3.py."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from diagnostics.m3_ab.anchors import controls
from diagnostics.m3_rb import ablate_m3, screen


class TestM3ComponentAblation(unittest.TestCase):
    def test_default_and_filtered_job_lists(self):
        all_jobs = ablate_m3.target_jobs()
        self.assertEqual(len(all_jobs), 12)
        self.assertEqual(
            [c.job(d) for c, d in all_jobs],
            [
                "Full_uniform_n1_s42_math",
                "Full_uniform_n2_s42_math",
                "Full_uniform_n3_s42_math",
                "Full_uniform_n1_s42_dolly",
                "Full_uniform_n2_s42_dolly",
                "Full_uniform_n3_s42_dolly",
                "Sampled_deg_n1_s42_math",
                "Sampled_deg_n2_s42_math",
                "Sampled_deg_n3_s42_math",
                "Sampled_deg_n1_s42_dolly",
                "Sampled_deg_n2_s42_dolly",
                "Sampled_deg_n3_s42_dolly",
            ],
        )

        sub = ablate_m3.target_jobs(methods=["Full_uniform"], ns=[2], domains=["dolly"])
        self.assertEqual([c.job(d) for c, d in sub], ["Full_uniform_n2_s42_dolly"])

    def test_train_args_identical_to_rb_cross_except_m3_knobs(self):
        for n in (1, 2, 3):
            for domain in ("math", "dolly"):
                ref = screen.train_args(screen.Cell(screen.RB_CROSS, n), domain, "stu", Path("ckpt"))
                fu = ablate_m3.train_args(ablate_m3.Cell(ablate_m3.FULL_UNIFORM, n), domain, "stu", Path("ckpt"))
                sd = ablate_m3.train_args(ablate_m3.Cell(ablate_m3.SAMPLED_DEG, n), domain, "stu", Path("ckpt"))

                self.assertEqual(fu["pair_dedupe"], "rb_cross_uniform")
                self.assertEqual(fu["pair_degree_norm"], "none")
                self.assertEqual(sd["pair_dedupe"], "collapse")
                self.assertEqual(sd["pair_degree_norm"], "inv_deg_avg")

                for k in ref:
                    if k in ("pair_dedupe", "pair_degree_norm"):
                        continue
                    self.assertEqual(fu[k], ref[k], f"Full_uniform mismatch on {k} for n={n} {domain}")
                    self.assertEqual(sd[k], ref[k], f"Sampled_deg mismatch on {k} for n={n} {domain}")

    def test_refresh_and_report_render_empty_and_completed(self):
        refs = controls()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            pending, snap = ablate_m3.refresh(out, refs, write=True)
            self.assertEqual(len(pending), 12)
            report_text = (out / "M3_ABLATION_REPORT.md").read_text(encoding="utf-8")
            self.assertIn("Module 3 Component Ablation", report_text)
            self.assertIn("`Full_uniform`", report_text)
            self.assertIn("`Sampled_deg`", report_text)
            self.assertIn("RB_cross", report_text)
            summary = json.loads((out / "ablation_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(len(summary["pending"]), 12)

            # Populate mock completed jobs cloned from existing RB_cross metrics to verify 2x2 contrast table
            rb_dir = ablate_m3.V1_RB_JOBS
            if rb_dir.is_dir():
                (out / "jobs").mkdir(parents=True, exist_ok=True)
                for m in ablate_m3.ABLATION_METHODS:
                    for n in (1, 2, 3):
                        for d in ("dolly", "math"):
                            src = json.loads((rb_dir / f"RB_cross_n{n}_s42_{d}.json").read_text(encoding="utf-8"))
                            name = ablate_m3.Cell(m, n).job(d)
                            src["job"] = name
                            (out / "jobs" / f"{name}.json").write_text(json.dumps(src), encoding="utf-8")
                pending2, snap2 = ablate_m3.refresh(out, refs, write=True)
                self.assertEqual(pending2, [])
                report2 = (out / "M3_ABLATION_REPORT.md").read_text(encoding="utf-8")
                self.assertIn("Part 2 (Degree Weighting) on Complete Graph", report2)
                self.assertIn("Part 2 (Degree Weighting) on Sampled Graph", report2)
                self.assertIn("Part 1 (Complete Graph) w/ Degree Weighting", report2)
                self.assertIn("`RB_cross - Full_uniform`", report2)
                self.assertIn("`Sampled_deg - A_gain_edge`", report2)
                self.assertIn("`RB_cross - Sampled_deg`", report2)

    def test_parse_validation(self):
        args = ablate_m3.parse(["--gpu", "2", "--methods", "Full_uniform", "--ns", "1", "2", "--dry-run"])
        self.assertEqual(args.gpu, 2)
        self.assertEqual(args.methods, ["Full_uniform"])
        self.assertEqual(args.ns, [1, 2])
        self.assertTrue(args.dry_run)
        with self.assertRaises(SystemExit):
            ablate_m3.parse(["--methods", "Unknown"])


if __name__ == "__main__":
    unittest.main()
