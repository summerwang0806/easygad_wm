"""Unit tests for diagnostics/m3_rb/ablate_wo_m1.py and fill_wo_m1_table23.py."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from diagnostics.m3_ab.anchors import controls
from diagnostics.m3_rb import ablate_wo_m1, fill_wo_m1_table23, screen


class TestWoM1Ablation(unittest.TestCase):
    def test_default_and_filtered_job_lists(self):
        jobs = ablate_wo_m1.target_jobs()
        self.assertEqual(len(jobs), 6)
        self.assertEqual(
            [c.job(d) for c, d in jobs],
            [
                "RB_wo_M1_n1_s42_dolly",
                "RB_wo_M1_n2_s42_dolly",
                "RB_wo_M1_n3_s42_dolly",
                "RB_wo_M1_n1_s42_math",
                "RB_wo_M1_n2_s42_math",
                "RB_wo_M1_n3_s42_math",
            ],
        )

        both = ablate_wo_m1.target_jobs(methods=["RB_wo_M1", "M2_only_b16"], ns=[1], domains=["math"])
        self.assertEqual([c.job(d) for c, d in both], ["RB_wo_M1_n1_s42_math", "M2_only_b16_n1_s42_math"])

    def test_train_args_identical_to_rb_cross_except_m1_knobs(self):
        for n in (1, 2, 3):
            for domain in ("math", "dolly"):
                ref = screen.train_args(screen.Cell(screen.RB_CROSS, n), domain, "stu", Path("ckpt"))
                wo = ablate_wo_m1.train_args(ablate_wo_m1.Cell(ablate_wo_m1.RB_WO_M1, n), domain, "stu", Path("ckpt"))
                m2 = ablate_wo_m1.train_args(ablate_wo_m1.Cell(ablate_wo_m1.M2_ONLY_B16, n), domain, "stu", Path("ckpt"))

                # Only M1 batching knobs differ for RB_wo_M1; pool_policy must be "overlap" when pool_size==0
                self.assertEqual(wo["match_pool_size"], 0)
                self.assertEqual(wo["match_pool_policy"], "overlap")
                self.assertEqual(wo["pair_dedupe"], "rb_cross")
                self.assertEqual(wo["pair_degree_norm"], "none")

                self.assertEqual(m2["match_pool_size"], 0)
                self.assertEqual(m2["match_pool_policy"], "overlap")
                self.assertEqual(m2["pair_dedupe"], "none")

                for k in ref:
                    if k in ("match_pool_size", "match_pool_policy"):
                        continue
                    self.assertEqual(wo[k], ref[k], f"RB_wo_M1 mismatch on {k} for n={n} {domain}")
                    if k != "pair_dedupe":
                        self.assertEqual(m2[k], ref[k], f"M2_only_b16 mismatch on {k} for n={n} {domain}")

    def test_refresh_and_report_render_empty_and_completed(self):
        refs = controls()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            pending, snap = ablate_wo_m1.refresh(out, refs, write=True)
            self.assertEqual(len(pending), 6)
            report = (out / "WO_M1_REPORT.md").read_text(encoding="utf-8")
            self.assertIn("Module 1 Ablation", report)
            self.assertIn("Table 16 Ready-to-Fill Rows", report)
            self.assertIn("Table 25/23 Stage-1 Rows", report)

            rb_dir = ablate_wo_m1.V1_RB_JOBS
            if rb_dir.is_dir():
                (out / "jobs").mkdir(parents=True, exist_ok=True)
                for n in (1, 2, 3):
                    for d in ("dolly", "math"):
                        src = json.loads((rb_dir / f"RB_cross_n{n}_s42_{d}.json").read_text(encoding="utf-8"))
                        name = ablate_wo_m1.Cell(ablate_wo_m1.RB_WO_M1, n).job(d)
                        src["job"] = name
                        (out / "jobs" / f"{name}.json").write_text(json.dumps(src), encoding="utf-8")
                pending2, _ = ablate_wo_m1.refresh(out, refs, write=True)
                self.assertEqual(pending2, [])
                report2 = (out / "WO_M1_REPORT.md").read_text(encoding="utf-8")
                self.assertIn("`RB_cross - RB_wo_M1`", report2)
                self.assertIn("n=1 `RB_wo_M1`", report2)
                self.assertIn("n=3 `RB_wo_M1`", report2)

    def test_parse_validation(self):
        args = ablate_wo_m1.parse(["--gpu", "3", "--ns", "1", "2", "--train-gb", "16", "--dry-run"])
        self.assertEqual(args.gpu, 3)
        self.assertEqual(args.methods, ["RB_wo_M1"])
        self.assertEqual(args.ns, [1, 2])
        self.assertEqual(args.train_gb, 16.0)
        self.assertTrue(args.dry_run)
        with self.assertRaises(SystemExit):
            ablate_wo_m1.parse(["--methods", "Unknown"])

    def test_table23_filler_tasks_and_commands(self):
        models = fill_wo_m1_table23.build_models("v1", ("RB_wo_M1",), (1, 2, 3))
        self.assertEqual(len(models), 3)
        st = fill_wo_m1_table23.small_tasks(models)
        jt = fill_wo_m1_table23.judge_tasks(models)
        # 3 dolly_gen + 3 mt_bench_gen + 1 ow_legacy (n=1 only) + 3 squad = 10 small tasks
        self.assertEqual(len(st), 10)
        self.assertEqual([t for t in st if t[0] == "ow_legacy"], [("ow_legacy", "RB_wo_M1_n1_s42_dolly")])
        # 3 mt_bench_judge + 3 win_rate = 6 judge tasks
        self.assertEqual(len(jt), 6)

        args = fill_wo_m1_table23.parse(["--role", "small", "--gpus", "3", "--vllm-util", "0.25", "--dry-run"])
        cmd_ow = fill_wo_m1_table23.build_command("ow_legacy", models[0], args)
        self.assertIn("--run-open-weight", cmd_ow)
        self.assertNotIn("--run-all-detectors", cmd_ow)
        cmd_dg = fill_wo_m1_table23.build_command("dolly_gen", models[0], args)
        self.assertIn("0.25", cmd_dg)
        cmd_mt = fill_wo_m1_table23.build_command("mt_bench_judge", models[0], args)
        self.assertTrue(any("run_mt_bench_greedy.py" in part for part in cmd_mt))


if __name__ == "__main__":
    unittest.main()
