"""Offline training CLI, parallel claims, stop/resume and failure checks."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from importlib import import_module
from io import StringIO
from pathlib import Path
import sys
import tempfile
import threading
from time import sleep
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from diagnostics.m3_auto.jobs import read
from diagnostics.m3_auto.report import atomic
from diagnostics.m3_ab import search
from diagnostics.m3_ab.gpu import RetryGPU
from diagnostics.m3_ab.jobs import ABJobs, train_args
from diagnostics.m3_ab.plan import Cell, METHODS, JOINT, EMA, CROSS
from diagnostics.m3_ab.test_plan import _metrics


class QueueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refs = search.controls()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.runner = ABJobs("v1", "student", "teacher", 80)
        self.runner.out = Path(tmp.name) / "out"
        self.runner.ckpt = Path(tmp.name) / "ckpt"

    def test_manifest_prevents_mixing(self):
        search.init_run(self.runner, dict(seed=42))
        search.init_run(self.runner, dict(seed=42))
        with self.assertRaises(ValueError):
            search.init_run(self.runner, dict(seed=12))

    def test_four_workers_resume_and_release(self):
        runner = self.runner
        calls = []
        blocked = []
        mutex = threading.Lock()

        def run(c, d, guard):
            name = c.job(d)
            with mutex:
                if not blocked:
                    blocked.append(name)
                    raise RetryGPU("another process started")
                calls.append(name)
            sleep(.006)
            return dict(job=name, metrics=_metrics(c.n, d, 2 if c.method == JOINT else 1),
                        train=dict(overall_duplicate_pairs_removed=12, overall_unm_kl_positions=0))
        runner.execute = run

        def worker(i, rd):
            guard = Mock()
            guard.available_gb.return_value = 39
            args = search.parse(["--gpu", str(i), "--until", str(rd)])
            search.work(args, runner, self.refs, guard)
            guard.release.assert_called()

        with patch.object(search.time, "sleep", side_effect=lambda _: sleep(.005)), redirect_stdout(StringIO()):
            for rd in (1, 5):
                with ThreadPoolExecutor(4) as pool:
                    list(pool.map(lambda i: worker(i, rd), range(4)))
                self.assertEqual(len(calls), 8 if rd == 1 else 28)
            self.assertEqual(len(calls), len(set(calls)))
            self.assertIn(blocked[0], calls)
            runner.execute = Mock(side_effect=AssertionError("unexpected training"))
            worker(1, 5)
            runner.execute.assert_not_called()
        self.assertEqual(read(runner.out / "champion.json")["champion"], JOINT.name)
        self.assertEqual(len(read(runner.out / "history.json")["jobs"]), 28)

    def test_actual_cli_on_cpu(self):
        """Feed every candidate's flags to the real parser and two tiny steps."""
        from warmup_debias.common.data import SFTExample
        package = "warmup_debias.11_matched_distillation."
        tiny = import_module(package + "test_local_u")
        stub = SimpleNamespace(AutoTokenizer=None, AutoModelForCausalLM=None)
        with patch.dict(sys.modules, {"transformers": stub}):
            train = import_module(package + "train")
        dataset = []
        for i in range(16):
            # Exactly two responses per shared bigram plus four singleton bigrams.
            prefix = i // 2 if i < 12 else i - 6
            ids = [1, prefix, i % 2 + 6, 12]
            dataset.append(SFTExample(ids, [-100, -100, *ids[2:]], [], [], 2))
        runner = self.runner
        for m in METHODS:
            c = Cell(m, 2)
            path = runner.ckpt / c.job("math")
            opts = train_args(c, "math", runner.student, path)
            self.assertEqual(opts["seed"], 42)
            self.assertNotIn("unm_pnce_k", opts)
            self.assertEqual(opts["pair_prefix_balance"], "none")
            flags = [x for k, v in opts.items() for x in ("--" + k.replace("_", "-"), str(v))]
            tok = SimpleNamespace(eos_token_id=12, pad_token_id=12)
            with (patch.object(sys, "argv", ["train.py", *flags]), redirect_stdout(StringIO()),
                  patch.object(torch.cuda, "is_available", return_value=False),
                  patch.object(train, "load_model_and_tokenizer", return_value=(tiny.TinyLM(), tok)),
                  patch.object(train, "WarmupSFTDataset", return_value=dataset),
                  patch.object(train, "_load_unm_module", side_effect=AssertionError("bank requested")),
                  patch.object(train, "save_hf_checkpoint") as save):
                train.main()
            meta = save.call_args.args[-1]
            atomic(path / "train_summary.json", meta)
            for file in ("config.json", "tokenizer_config.json", "model.safetensors"):
                atomic(path / "hf_model" / file, {})
            result = runner.validate_training(path, opts)
            self.assertEqual(result["steps"], 2)
            self.assertEqual(result["overall_unm_kl_positions"], 0 if m.local == "none" else 8)
            self.assertEqual(result["overall_duplicate_pairs_removed"], 12 if m.collapse else 0)
            self.assertEqual(runner.admission(c, "math"), 16)
            self.assertEqual(runner.admission(c, "dolly"), 20)

    def test_eval_interrupted_uses_original_checkpoint(self):
        runner = self.runner
        cell = Cell(CROSS[EMA], 1)
        stages = []
        guard = Mock()

        def run(cmd, **kwargs):
            def arg(flag):
                return cmd[cmd.index("--" + flag) + 1]
            if cmd[1].endswith("train.py"):
                stages.append("train")
                ckpt = Path(arg("output-dir"))
                opts = train_args(cell, "math", "student", ckpt)
                for f in ("config.json", "tokenizer_config.json", "model.safetensors"):
                    atomic(ckpt / "hf_model" / f, {})
                atomic(ckpt / "train_summary.json", dict(
                    steps=3, args=opts, mean_grad_norm=1, elapsed_sec=1, grad_clip_rate=1,
                    overall_positions=15, overall_sampled_locations=10, overall_coverage_rate=.6,
                    overall_total_pairs=10, overall_max_node_degree=2, overall_duplicate_pairs_removed=1,
                    overall_unm_kl_positions=5, overall_unm_ent_positions=0, overall_unm_pnce_positions=0,
                    unm_bank_meta={}, local_u=dict(mean_confidence=.3, mean_loss=.001)))
                return
            from diagnostics.m3_auto.scoring import RESULTS
            stage = {"completion": "math_comp", "chat": "math_chat"}[arg("prompt-mode")] if "--prompt-mode" in cmd else "math_wm"
            if stage == "math_wm":
                self.assertNotIn("--overwrite", cmd)
            else:
                self.assertIn("--overwrite", cmd)
            stages.append(stage)
            if stage == "math_chat" and stages.count(stage) == 1:
                raise RetryGPU("VRAM pressure")
            name = "ngram_eval_record.json" if stage == "math_wm" else "math_5shot_metrics.json"
            data = read(RESULTS / "m3u_pnce_base_sweep" / stage / "pb_B_w03" / name)
            data.update(model_name=arg("model-name"), model_path=arg("model-path"))
            atomic(Path(arg("out-dir")) / arg("model-name") / name, data)

        guard.run = run
        with self.assertRaises(RetryGPU):
            runner.execute(cell, "math", guard)
        completed = runner.execute(cell, "math", guard)
        self.assertEqual(stages, ["train", "math_wm", "math_comp", "math_chat", "math_chat"])
        self.assertEqual(completed["metrics"]["math500"], 21.4)


if __name__ == "__main__":
    unittest.main()
