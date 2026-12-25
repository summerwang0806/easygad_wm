"""Unit tests for the M3-MTP screening runner."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import threading
from time import sleep
import unittest
from unittest.mock import Mock

from diagnostics.m3_ab.anchors import controls
from diagnostics.m3_ab.test_plan import _metrics
from diagnostics.m3_mtp import screen


def _payload(cell: screen.Cell, domain: str) -> dict:
    return dict(
        job=cell.job(domain),
        metrics=_metrics(cell.n, domain, 2),
        train=dict(
            mean_grad_norm=0.75,
            mtp=dict(
                horizon=cell.method.horizon,
                weight=cell.method.weight,
                lr_mult=cell.method.lr_mult,
                scope=cell.method.scope,
                total_positions=50000,
                total_collisions=120,
                mean_loss=2.85,
            ),
        ),
    )


class MTPScreenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refs = controls()

    def test_phase1_and_phase2_parallel_queue_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = screen.MTPJobs("v1", "student", "teacher", 80)
            runner.out = Path(tmp) / "out"
            runner.ckpt = Path(tmp) / "ckpt"
            calls = []
            mutex = threading.Lock()

            def execute(c, d, guard):
                with mutex:
                    calls.append(c.job(d))
                sleep(0.005)
                return _payload(c, d)

            runner.execute = execute

            def worker(i, phase, winner=None):
                guard = Mock()
                guard.available_gb.return_value = 39
                argv = ["--gpu", str(i), "--phase", str(phase)]
                if winner:
                    argv += ["--winner", winner]
                args = screen.parse(argv)
                screen.work(args, runner, self.refs, guard)
                guard.release.assert_called()

            with redirect_stdout(StringIO()):
                with ThreadPoolExecutor(4) as pool:
                    list(pool.map(lambda i: worker(i, 1), range(4)))
                self.assertEqual(len(calls), 4)
                rep1 = (runner.out / "M3_MTP_REPORT.md").read_text(encoding="utf-8")
                self.assertIn("MTP_k2 n2", rep1)
                self.assertIn("MTP_k3 n2", rep1)
                self.assertIn("A_gain (M1+M2) n2", rep1)

                with ThreadPoolExecutor(4) as pool:
                    list(pool.map(lambda i: worker(i, 2, "MTP_k2"), range(4)))
                self.assertEqual(len(calls), 8)
                rep2 = (runner.out / "M3_MTP_REPORT.md").read_text(encoding="utf-8")
                self.assertIn("## Cross-n summary", rep2)
                self.assertIn("| MTP_k2 | PASS |", rep2)


if __name__ == "__main__":
    unittest.main()
