"""Unit tests for the focused Route A (Gain + Edge) supplement runner."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import threading
from time import sleep
import unittest
from unittest.mock import Mock, patch

from diagnostics.m3_auto.report import atomic
from diagnostics.m3_ab import supplement
from diagnostics.m3_ab.anchors import controls
from diagnostics.m3_ab.jobs import ABJobs
from diagnostics.m3_ab.plan import Cell, GAIN, JOINT
from diagnostics.m3_ab.test_plan import _metrics


def _job_payload(cell: Cell, domain: str, gain_level: int = 1) -> dict:
    return dict(
        job=cell.job(domain),
        metrics=_metrics(cell.n, domain, gain_level),
        train=dict(
            overall_coverage_rate=0.42,
            overall_duplicate_pairs_removed=100 if cell.method.collapse else 0,
            mean_grad_norm=0.8,
            overall_unm_kl_positions=0,
        ),
    )


class SupplementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refs = controls()

    def test_real_v1_dry_run_reuses_n2_jobs(self):
        out = Path("diagnostics/results/m3_ab/v1")
        todo1, snap1 = supplement.refresh_supplement(out, self.refs, phase=1, write=False)
        self.assertEqual(
            [c.job(d) for c, d in todo1],
            [
                "A_gain_edge_n3_s42_math",
                "A_gain_edge_n1_s42_math",
                "A_gain_edge_n3_s42_dolly",
                "A_gain_edge_n1_s42_dolly",
            ],
        )
        self.assertEqual(len(snap1["required"]), 6)
        todo2, snap2 = supplement.refresh_supplement(out, self.refs, phase=2, write=False)
        self.assertEqual(len(snap2["required"]), 12)
        self.assertEqual(len(todo2), 8)
        report = supplement.render_report(snap1)
        self.assertIn("A_gain_edge_n2_s42", report)
        self.assertIn("ΔCore3 / ΔSVAMP", report)

    def test_two_phases_parallel_workers_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = ABJobs("v1", "student", "teacher", 80)
            runner.out = Path(tmp) / "out"
            runner.ckpt = Path(tmp) / "ckpt"
            # Pre-seed existing v1 n=2 jobs for A_gain and A_gain_edge.
            for m in (JOINT, GAIN):
                for d in ("math", "dolly"):
                    c = Cell(m, 2)
                    atomic(runner.out / "jobs" / f"{c.job(d)}.json", _job_payload(c, d, 2 if m == JOINT else 1))

            calls = []
            mutex = threading.Lock()

            def execute(c, d, guard):
                with mutex:
                    calls.append(c.job(d))
                sleep(0.005)
                return _job_payload(c, d, 2 if c.method == JOINT else 1)

            runner.execute = execute

            def worker(i, phase):
                guard = Mock()
                guard.available_gb.return_value = 39
                args = supplement.parse(["--gpu", str(i), "--phase", str(phase)])
                supplement.work(args, runner, self.refs, guard)
                guard.release.assert_called()

            with redirect_stdout(StringIO()):
                with ThreadPoolExecutor(4) as pool:
                    list(pool.map(lambda i: worker(i, 1), range(4)))
                self.assertEqual(len(calls), 4)
                self.assertTrue(all(name.startswith("A_gain_edge_") for name in calls))
                report1 = (runner.out / "GAIN_EDGE_REPORT.md").read_text(encoding="utf-8")
                self.assertIn("| A_gain_edge | PASS |", report1)

                with ThreadPoolExecutor(4) as pool:
                    list(pool.map(lambda i: worker(i, 2), range(4)))
                self.assertEqual(len(calls), 8)
                self.assertEqual(len(set(calls)), 8)
                report2 = (runner.out / "GAIN_EDGE_REPORT.md").read_text(encoding="utf-8")
                self.assertIn("A_gain_edge vs A_gain (M3 Edge across n)", report2)


if __name__ == "__main__":
    unittest.main()
