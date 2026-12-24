"""CPU integration tests. All job outputs are confined to temporary directories."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
from time import sleep
import unittest
from unittest.mock import Mock, patch

from diagnostics.m3_auto import scoring, search
from diagnostics.m3_auto.jobs import Jobs, datasets, previous_dolly, read, train_args
from diagnostics.m3_auto.plan import Cell, FIRST, Method, eligible, rank, refine, stages
from diagnostics.m3_auto.report import atomic, controls, final_result


class SearchTests(unittest.TestCase):
    def test_previous_dolly_requires_matching_training(self):
        for n in (2, 3):
            cell = Cell(Method("fixed", .3), n, 42)
            ckpt = Path("checkpoints/m3u_final") / f"pb_B_w03_dolly_n{n}"
            args = train_args(cell, "dolly", "student", ckpt)
            del args["unm_policy"]
            args.update(content_loss_mode="matched")
            with patch("diagnostics.m3_auto.jobs.read", return_value=dict(args=args, steps=10)), redirect_stdout(StringIO()):
                row = previous_dolly(cell, "student")
                self.assertEqual(row["metrics"]["severe_rep_pct"], 4.8 if n == 2 else 3.2)
                args["match_pool_size"] = 256
                self.assertIsNone(previous_dolly(cell, "student"))

    def test_protocol_and_refinement(self):
        self.assertEqual(datasets("dolly", 1)[0], "data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet")
        self.assertEqual(datasets("math", 1)[1], "data/math_distill/gsm8k_qwen2_5_14b_kgw_gamma0.5_delta3.0_test.parquet")
        for n, pool, k in [(1, 256, 4), (2, 1024, 1), (3, 2048, 1)]:
            for d in ("math", "dolly"):
                opts = train_args(Cell(Method("cosine"), n, 43), d, "student", Path("out"))
                self.assertEqual((opts["match_pool_size"], opts["num_partners"]), (pool, k))
                self.assertEqual(opts["pair_prefix_balance"], "ht_clipped")
                self.assertEqual(opts["unm_pnce_scope"], "unmatched_only")
                self.assertNotIn("unm_weight", opts)
                self.assertEqual(opts["seed"], 43)
        self.assertEqual(refine([]), {})
        children = refine([Method("fixed", .3), Method("alternate", .3), Method("cov")])
        self.assertEqual(len(children), 3)
        self.assertIn(Method("cov", k=16), children)
        self.assertIn(Method("fixed", .225), children)
        self.assertFalse(set(children) & set(FIRST))

    def test_incomplete_and_failed(self):
        cells = [Cell(m, 1, 42) for m in FIRST]
        rows = {c.tag: dict(scoring.pg(1), gate=False) for c in cells[:-1]}
        self.assertEqual(len(list(stages(rows, 2, (43,), False))), 1)
        rows[cells[-1].tag] = dict(scoring.pg(1), gate=False)
        self.assertEqual(eligible(rank(cells, rows)), [])
        self.assertFalse(list(stages(rows, 2, (43,), False))[-1][1])
        self.assertEqual(final_result([], {})["status"], "no_eligible_method")
        cross = [Cell(Method("cov"), n, 42) for n in (1, 2, 3)]
        rows = {c.tag: scoring.pg(c.n) for c in cross}
        self.assertIsNone(final_result(rank(cross, rows), rows)["champion"])
        rows[cross[1].tag]["gate"] = False
        self.assertFalse(eligible(rank(cross, rows)))

    def test_seed_42_default_and_legacy_round_flag(self):
        for argv in ([], ["--until", "4"], ["--until", "3"]):
            options = search.parse(argv)
            self.assertEqual((options.until, options.seeds), (3, ()))
            with redirect_stdout(StringIO()) as log:
                search.preview(options, controls(True))
            self.assertIn("(14, 6, 8) = 28", log.getvalue())
            self.assertNotIn("R4", log.getvalue())
        self.assertEqual(search.parse(["--until", "1"]).until, 1)
        self.assertEqual(search.parse(["--seeds", "43,44"]).until, 4)

    def test_two_workers_resume_seed_42_only(self):
        prior = controls(True)
        executed = set()
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            out = Path(tmp) / "v1"
            runner = Jobs("test", "student", "teacher", 80)
            runner.out = out
            opts = search.parse([])
            cfg = search.signature(opts, runner, prior)
            # Simulate an existing v1 run started with the previous defaults.
            old = dict(cfg, seeds=[43, 44])
            search.init_run(out, old, 4)
            atomic(out / "champion.json", dict(champion="old"))
            atomic(out / "jobs/cov_k8_n1_s43_dolly.json", {"job": "ignored"})
            atomic(out / "squad/n1.json", dict(n=1, file="m3auto_v1_other_n1_s42_dolly.hash/runs/summary.json"))
            with self.assertRaises(ValueError):
                search.init_run(out, dict(cfg, finalists=1), 3)
            with search.lock(out.parent / ".locks/gpu_1"):
                with self.assertRaisesRegex(SystemExit, "Stop old workers"):
                    search.init_run(out, cfg, 3)
                self.assertEqual(read(out / "manifest.json")["until"], 4)
                self.assertEqual(read(out / "champion.json")["champion"], "old")
            search.init_run(out, cfg, 3)
            self.assertEqual(read(out / "rounds/previous_champion.json")["champion"], "old")
            self.assertEqual(read(out / "manifest.json")["config"]["seeds"], [])

            def execute(c, domain, guard):
                self.assertNotIn(c.job(domain), executed)
                if c.n > 1:
                    self.assertTrue(read(out / "rounds/r2.json")["complete"])
                self.assertEqual(c.seed, 42)
                executed.add(c.job(domain))
                sleep(.005)
                m = scoring.pg(c.n)[domain].copy()
                # Construct a clear win that remains positive in both domains.
                m["clean_nll"] -= .1 if c.method.policy == "cov" else .05
                train = dict(grad_clip_rate=0, unm_balance=dict(
                    mean_u_weight=.4, u_active_rate=.9, mean_cosine=None, conflict_rate=None,
                    mean_grad_ratio=None, active_content_coverage_rate=.7))
                return dict(job=c.job(domain), metrics=m, train=train, model="fake")

            runner.execute = execute
            with patch.object(search.time, "sleep", lambda secs: sleep(.01)):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    tasks = [pool.submit(search.work, search.parse(["--gpu", str(i)]), runner, prior, Mock())
                             for i in range(2)]
                    for fut in tasks:
                        fut.result(timeout=60)
            self.assertEqual(len(executed), 28)
            self.assertFalse((out / "rounds/r4.json").exists())
            self.assertTrue((out / "jobs/cov_k8_n1_s43_dolly.json").exists())
            self.assertTrue(all(k.endswith("_s42") for k in read(out / "history.json")["cells"]))
            self.assertFalse(any(k.startswith("fixed_w0p3_k8_n1_s42") for k in executed))
            result = read(out / "champion.json")
            self.assertEqual(result["status"], "dual_gain")
            self.assertEqual(result["final_round"], 3)
            self.assertEqual(result["training_seeds"], [42])
            self.assertEqual(result["squad"], [])
            for n in ("1", "2", "3"):
                self.assertEqual(result["metrics_by_n"][n]["seeds"], [42])
                self.assertIsNone(result["metrics_by_n"][n]["dolly"]["avg5"]["std"])
            runner.execute = Mock(side_effect=AssertionError("Unexpected rerun"))
            search.work(opts, runner, prior, Mock())
            runner.execute.assert_not_called()
            self.assertEqual(result, read(out / "champion.json"))
            opts.squad = True
            runner.squad = Mock(side_effect=lambda c, g, reuse: dict(n=c.n, em=3, f1=23))
            search.work(opts, runner, prior, Mock())
            self.assertEqual(runner.squad.call_count, 3)
            self.assertEqual(len(read(out / "champion.json")["squad"]), 3)

    def test_partial_train_and_eval_resume(self):
        # Feed the real parsers existing metrics under one synthetic model name.
        runner = Jobs("test", "student", "teacher", 80)
        c = Cell(Method("pcgrad", .3), 1, 42)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            runner.out, runner.ckpt = Path(tmp) / "out", Path(tmp) / "ckpt"
            ckpt = runner.ckpt / c.job("math")
            hf = ckpt / "hf_model"
            atomic(hf / "config.json", {})
            calls = []
            interrupted = [True]

            def simulate(cmd, **kwargs):
                def get(flag):
                    return cmd[cmd.index("--" + flag) + 1]
                if cmd[1].endswith("train.py"):
                    calls.append("train")
                    opts = train_args(c, "math", "student", ckpt)
                    for key, val in opts.items():
                        self.assertEqual(get(key.replace("_", "-")), str(val))
                    atomic(hf / "tokenizer_config.json", {})
                    atomic(hf / "model.safetensors", "stub")
                    atomic(ckpt / "train_summary.json", dict(
                        args=opts, steps=12, grad_clip_rate=.5, overall_coverage_rate=.7,
                        overall_effective_total_coverage_rate=.99, overall_unm_pnce_positions=150,
                        mean_grad_norm=1, elapsed_sec=1, unm_balance=dict(steps=12)))
                    return
                kind = {"completion": "math_comp", "chat": "math_chat"}[get("prompt-mode")] if "--prompt-mode" in cmd else "math_wm"
                calls.append(kind)
                if kind == "math_chat" and interrupted:
                    interrupted.clear()
                    raise KeyboardInterrupt
                name = "ngram_eval_record.json" if kind == "math_wm" else "math_5shot_metrics.json"
                raw = read(scoring.RESULTS / "m3u_pnce_base_sweep" / kind / "pb_B_w03" / name)
                raw.update(model_name=get("model-name"), model_path=get("model-path"))
                atomic(Path(get("out-dir")) / get("model-name") / name, raw)

            guard = Mock()
            guard.run = simulate
            with self.assertRaises(KeyboardInterrupt):
                runner.execute(c, "math", guard)
            result = runner.execute(c, "math", guard)
            self.assertEqual(calls, ["train", "math_wm", "math_comp", "math_chat", "math_chat"])
            self.assertEqual(result["metrics"]["math500"], 21.4)


if __name__ == "__main__":
    unittest.main()
