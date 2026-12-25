"""Exercise the queue-facing GPU API with no CUDA or nvidia-smi."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from diagnostics.m3_ab import gpu


def fake_holder(pipe, index, seconds):
    """Simulate memory before/after handoff, including a competing allocation."""
    held = 0
    with pipe:
        while (target := pipe.recv()) is not None:
            if target >= 0:
                held = target
            free = 9 if target == 0 and index == "3" else 28
            pipe.send((free, 40, held))


class TestWorkerGPU(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "stage.log"
        for p in (
            patch.object(gpu, "GPU_LOCKS", self.root / "locks"),
            patch.object(gpu.legacy, "_holder", fake_holder),
            patch.dict(os.environ, M3_HOLD_SEC="120"),
        ):
            p.start()
            self.addCleanup(p.stop)
        memory = patch.object(gpu.legacy, "_memory", return_value=(27, 40))
        self.memory = memory.start()
        self.addCleanup(memory.stop)

    def test_same_gpu_excluded_across_search_and_supplement(self):
        path = gpu.GPU_LOCKS / "gpu_4"
        with gpu.lock(path, blocking=False) as acquired:
            self.assertTrue(acquired)
            with self.assertRaisesRegex(RuntimeError, "already has"):
                with gpu.WorkerGPU(4):
                    self.fail("second worker admitted")
        with self.assertRaises(KeyboardInterrupt):
            with gpu.WorkerGPU(4) as guard:
                guard.release()
                with gpu.lock(path, blocking=False) as acquired:
                    self.assertFalse(acquired)
                raise KeyboardInterrupt
        with gpu.lock(path, blocking=False) as acquired:
            self.assertTrue(acquired)

    def test_under_pressure_never_launch_or_wait(self):
        self.memory.return_value = (15, 40)
        with gpu.WorkerGPU(2) as g, patch.object(g, "_execute") as launch, \
                patch.object(gpu.legacy.time, "sleep") as sleep:
            self.assertEqual(40, g.total_gb)
            self.assertEqual(15, g.available_gb())
            with self.assertRaises(gpu.RetryGPU):
                g.run(["job"], min_gb=16, wait_timeout_sec=300)
            launch.assert_not_called()
            sleep.assert_not_called()

    def test_oom_yields_in_one_attempt_and_other_errors_propagate(self):
        with gpu.WorkerGPU(2, handoff_gb=0) as g, \
                patch.object(g, "_execute", return_value=(1, True)) as launch:
            with self.assertRaises(gpu.RetryGPU):
                g.run(["job"], 16, wait_timeout_sec=300)
            launch.assert_called_once()
            launch.return_value = (9, False)
            with self.assertRaises(subprocess.CalledProcessError) as err:
                g.run(["job"], 16)
            self.assertEqual(9, err.exception.returncode)
            launch.side_effect = TimeoutError("unexpected IO timeout")
            with self.assertRaisesRegex(TimeoutError, "unexpected IO timeout"):
                g.run(["job"], 16)

    def test_handoff_release_and_next_stage(self):
        cmd = [sys.executable, "-B", "-c", "from diagnostics.m3_auto.gpu import gpu_ready; "
               "gpu_ready(); print('loaded')"]
        with gpu.WorkerGPU(2) as g:
            self.assertEqual(90.0, g.ttl)
            for _ in range(2):
                g.run(cmd, 16, log_path=self.path, cwd=self.root)
                self.assertEqual(28, g.available_gb())
            g.release()
            g.release()
            self.assertEqual(27, g.available_gb())
            self.assertIsNone(g._helper)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("M3_HOLD_SEC", None)
            self.assertEqual(90.0, gpu.WorkerGPU(2).ttl)
        with patch.dict(os.environ, M3_HOLD_SEC="45"):
            self.assertEqual(45.0, gpu.WorkerGPU(2).ttl)
        self.assertEqual(2, self.path.read_text().count("handoff complete"))

    def test_competitor_started_during_imports(self):
        cmd = [sys.executable, "-B", "-c", "from diagnostics.m3_auto.gpu import gpu_ready; "
               "gpu_ready(); open('loaded', 'w').close()"]
        with gpu.WorkerGPU(3) as g:
            with self.assertRaisesRegex(gpu.RetryGPU, "9.0/16"):
                g.run(cmd, 16, log_path=self.path, cwd=self.root)
            self.assertIsNone(g._helper)
            self.assertFalse((self.root / "loaded").exists())

    def test_oom_after_handoff_releases_helper(self):
        cmd = [sys.executable, "-B", "-c", "from diagnostics.m3_auto.gpu import gpu_ready; "
               "gpu_ready(); print('torch.OutOfMemoryError: CUDA out of memory'); raise SystemExit(1)"]
        with gpu.WorkerGPU(1) as g:
            with self.assertRaises(gpu.RetryGPU):
                g.run(cmd, 16, cwd=self.root, log_path=self.path)
            self.assertIsNone(g._helper)
            self.assertIn("returning stage", self.path.read_text())


if __name__ == "__main__":
    unittest.main()
