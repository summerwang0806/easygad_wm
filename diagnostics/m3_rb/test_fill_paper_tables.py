"""Unit tests for diagnostics/m3_rb/fill_paper_tables.py."""
from __future__ import annotations

import argparse
import unittest

from diagnostics.m3_rb import fill_paper_tables as fpt


class TestFillPaperTables(unittest.TestCase):
    def test_task_lists_cover_all_six_models(self):
        st = fpt.small_tasks()
        jt = fpt.judge_tasks()
        # 4 dolly_gen (n=2,3) + 6 mt_bench_gen + 2 eval_suite (n=1) + 6 squad = 18
        self.assertEqual(len(st), 18)
        # 6 mt_bench_judge + 6 win_rate = 12
        self.assertEqual(len(jt), 12)
        self.assertEqual([k for k, _ in st[:4]], ["dolly_gen"] * 4)
        self.assertEqual([k for k, _ in st[4:10]], ["mt_bench_gen"] * 6)
        self.assertEqual([n for k, n in st if k == "eval_suite"], ["A_gain_n1_s42_dolly", "RB_cross_n1_s42_dolly"])

    def test_build_commands_have_valid_flags(self):
        args = argparse.Namespace(base_model="/m/0.5b", teacher_model="/m/14b", ppl_model="/m/llama8b", judge_model="/m/qwen32b")
        c_ev = fpt.build_command("eval_suite", "RB_cross_n1_s42_dolly", args)
        self.assertIn("--run-all-detectors", c_ev)
        self.assertIn("--run-dolly-quality", c_ev)
        self.assertIn("--run-lmeval", c_ev)
        self.assertIn("/m/llama8b", c_ev)

        c_sq = fpt.build_command("squad", "RB_cross_n2_s42_dolly", args)
        self.assertIn("--num-fewshot", c_sq)
        self.assertIn("RB_cross_n2_s42_dolly", c_sq)

        c_mt = fpt.build_command("mt_bench_judge", "A_gain_n3_s42_dolly", args)
        self.assertIn("--judge-only", c_mt)
        self.assertIn("/m/qwen32b", c_mt)

        c_wr = fpt.build_command("win_rate", "RB_cross_n1_s42_dolly", args)
        self.assertIn("--reference-file", c_wr)
        self.assertIn("sft_u_clean_s42_dolly_test.jsonl", " ".join(c_wr))
        self.assertIn("/m/qwen32b", c_wr)

    def test_summary_renders_cleanly(self):
        snap = fpt.collect_summary()
        md = fpt.render_summary_md(snap)
        self.assertIn("Table 23 Fill Slots", md)
        self.assertIn("Table 14 / 20", md)
        self.assertIn("Table 15 / 21", md)
        self.assertIn("RB_cross_n1_s42_dolly", md)
        self.assertIn("A_gain_n3_s42_dolly", md)


if __name__ == "__main__":
    unittest.main()
