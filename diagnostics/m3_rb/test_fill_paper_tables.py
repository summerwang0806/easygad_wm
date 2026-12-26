"""Unit tests for diagnostics/m3_rb/fill_paper_tables.py."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import unittest

from diagnostics.m3_rb.audit_dolly_stopping import audit_file
from diagnostics.m3_rb import fill_paper_tables as fpt


class TestDollyStopping(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=fpt.ROOT)
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "dolly.jsonl"

    def audit(self, rows):
        self.path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return audit_file(self.path)

    def test_legacy_lengths_are_only_a_proxy(self):
        rows = [{"id": i, "num_tokens": i, "generation": {"max_new_tokens": 250},
                 "num_generated_tokens": 8, "response_tokens": 8} for i in range(500)]
        stats = self.audit(rows)
        self.assertEqual(stats["below_cap_pct"], 50.0)
        self.assertIsNone(stats["stop_pct"])
        self.assertIsNone(fpt._compute_eos_end_pct(self.path))
        del rows[0]["num_tokens"]
        self.assertIsNone(self.audit(rows)["below_cap_pct"])

    def test_stop_is_distinct_from_eos_and_missing(self):
        rows = [{"id": i, "generation": {"finish_reason": "stop" if i < 400 else "length"},
                 "last_token_id": 2 if i < 300 else 3, "eos_token_ids": [1, 2]} for i in range(500)]
        stats = self.audit(rows)
        self.assertEqual((stats["stop_pct"], stats["eos_end_pct"]), (80.0, 60.0))
        self.assertIsNone(stats["below_cap_pct"])
        del rows[0]["last_token_id"]
        stats = self.audit(rows)
        self.assertEqual(stats["stop_pct"], 80.0)
        self.assertIsNone(stats["eos_end_pct"])
        rows[1]["finish_reason"] = "length"  # Contradicts nested value.
        self.assertIsNone(self.audit(rows)["stop_pct"])

    def test_measured_zero_and_unusable_files(self):
        rows = [{"id": i, "finish_reason": "length", "last_token_id": 1,
                 "eos_token_ids": [2]} for i in range(500)]
        self.assertEqual(self.audit(rows)["eos_end_pct"], 0.0)
        for reason in (None, "abort", ""):
            rows[0]["finish_reason"] = reason
            self.assertIsNone(self.audit(rows)["stop_pct"])
        self.assertIsNone(self.audit(rows[1:])["stop_pct"])
        self.assertIsNone(self.audit(rows[1:] + [rows[1]])["stop_pct"])
        self.path.write_text("{", encoding="utf-8")
        self.assertIsNone(fpt._compute_eos_end_pct(self.path))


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
        self.assertIn("Table 14", md)
        self.assertIn("Below cap % | Stop % | EOS end %", md)
        self.assertIn("Table 15 / 21", md)
        self.assertIn("RB_cross_n1_s42_dolly", md)
        self.assertIn("A_gain_n3_s42_dolly", md)

    def test_unverified_legacy_zero_is_not_rendered(self):
        snap = fpt.collect_summary()
        for name in fpt.N1_NAMES:
            row = snap["models"][name]
            row.pop("dolly_stopping")
            row["eos_end_pct"] = 0.0
        self.assertEqual(fpt.render_summary_md(snap).count("| N/A | N/A | N/A |"), 2)

    def test_mt_bench_greedy_wrapper_locks_generation_config(self):
        from diagnostics.m3_rb import run_mt_bench_greedy as greedy

        class DummyGenCfg:
            do_sample = True
            temperature = 0.6
            top_p = 0.95
            top_k = 20
            min_p = 0.05

        class DummyModel:
            generation_config = DummyGenCfg()

        class DummyGen:
            def __init__(self):
                self._model = None

            def _load(self):
                self._model = DummyModel()

        wrapped = greedy.wrap_judge_generator(DummyGen)
        gen = wrapped()
        gen._load()
        cfg = gen._model.generation_config
        self.assertFalse(cfg.do_sample)
        self.assertEqual(cfg.temperature, 1.0)
        self.assertEqual(cfg.top_p, 1.0)
        self.assertEqual(cfg.top_k, 0)
        self.assertIsNone(cfg.min_p)


if __name__ == "__main__":
    unittest.main()
