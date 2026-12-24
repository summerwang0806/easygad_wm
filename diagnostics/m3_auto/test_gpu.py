"""CPU-only tests. No nvidia-smi, torch installation, or physical card needed."""

from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from diagnostics.m3_auto import gpu


def _fake_holder(pipe, index, seconds):
    """Exercise real IPC and command startup without allocating device memory."""
    try:
        while (target := pipe.recv()) is not None:
            pipe.send((24, 40, max(target, 0)))
    finally:
        pipe.close()


class TestGpuGuard(unittest.TestCase):
    def setUp(self):
        settings = patch.dict(os.environ, {
            "M3_HOLD_GB": "12", "M3_HOLD_SEC": "30", "M3_GPU_WAIT_SEC": "0.01",
            "M3_GPU_RETRIES": "1", "M3_GPU_POLL_SEC": "0.01",
        })
        settings.start()
        self.addCleanup(settings.stop)

    def test_handoff(self):
        code = (
            "import os; from diagnostics.m3_auto.gpu import gpu_ready; "
            "assert os.environ['CUDA_VISIBLE_DEVICES']=='3'; "
            "assert os.environ['M3_GPU_HANDOFF']=='1'; "
            "gpu_ready(); gpu_ready(); assert 'M3_GPU_HANDOFF' not in os.environ; print('loaded')"
        )
        old_handler = signal.getsignal(signal.SIGTERM)
        with tempfile.TemporaryDirectory() as tmp, patch.object(gpu, "_holder", _fake_holder), \
                patch.object(gpu, "_memory", return_value=(25, 40)):
            path = Path(tmp) / "logs" / "stages.log"
            with gpu.GpuGuard("3") as guard:
                for _ in range(2):
                    guard.run([sys.executable, "-B", "-c", code], 16, cwd=tmp, log_path=path)
                guard.release()
                self.assertIsNone(guard._helper)
                guard.run([sys.executable, "-B", "-c", code], 4, cwd=tmp, log_path=path)
            self.assertIsNone(guard._helper)
            self.assertIs(signal.getsignal(signal.SIGTERM), old_handler)
            text = path.read_text(encoding="utf-8")
            self.assertEqual(3, text.count("handoff complete"))
            self.assertIn("handoff 4.0 GiB", text)
            self.assertIn("handoff 12.0 GiB", text)

    def test_timeout_releases_only_allocated_blocks(self):
        cuda = SimpleNamespace(
            set_device=Mock(), empty_cache=Mock(), mem_get_info=lambda: (5 * gpu._GIB, 40 * gpu._GIB),
        )
        fake_torch = SimpleNamespace(cuda=cuda, uint8=0, empty=Mock())
        pipe = Mock()
        pipe.recv.side_effect = [12, None]
        pipe.poll.return_value = False  # simulate expiration before next command
        with patch.dict(sys.modules, torch=fake_torch), patch.dict(os.environ), \
                patch.object(signal, "signal"):
            gpu._holder(pipe, "2", 1.0)
        self.assertEqual(6, fake_torch.empty.call_count)  # leave 2 GiB free
        self.assertEqual(3.0, pipe.send.call_args.args[0][-1])
        cuda.empty_cache.assert_called_once()
        pipe.close.assert_called_once()

    def test_oom_only_and_disabled_hold(self):
        os.environ["M3_HOLD_GB"] = "0"
        with tempfile.TemporaryDirectory() as tmp, gpu.GpuGuard(1) as guard, \
                patch.object(gpu, "_memory", return_value=(30, 40)):
            marker = Path(tmp) / "attempt"
            cmd = [
                sys.executable, "-c", "from pathlib import Path; import os; "
                "assert 'M3_GPU_HANDOFF' not in os.environ; "
                "p=Path('attempt'); i=int(p.read_text()) if p.exists() else 0; "
                "p.write_text(str(i+1)); print('CUDA out of memory' if i==0 else 'ok'); "
                "raise SystemExit(int(i==0))",
            ]
            guard.run(cmd, 16, cwd=tmp)
            self.assertEqual("2", marker.read_text())
            with self.assertRaises(subprocess.CalledProcessError):
                guard.run([sys.executable, "-c", "from pathlib import Path; "
                           "Path('attempt').open('a').write('x'); print('KV cache size is 10'); "
                           "raise ValueError('bad input')"], 16, cwd=tmp)
            self.assertEqual("2x", marker.read_text())

    def test_bounded_wait_no_launch(self):
        with patch.object(gpu, "_memory", return_value=(8, 40)), \
                patch.object(gpu.GpuGuard, "_execute") as launch, gpu.GpuGuard("2") as guard:
            with self.assertRaises(TimeoutError):
                guard.run(["never-run"], 16, wait_timeout_sec=0.015)
            launch.assert_not_called()
            self.assertIsNone(guard._helper)
            with self.assertRaises(RuntimeError):
                guard.run(["never-run"], 80)

    def test_oom_retries_capped_and_helper_reclaimed(self):
        with patch.object(gpu, "_memory", return_value=(23, 40)), \
                patch.object(gpu, "_holder", _fake_holder), \
                patch.object(gpu.GpuGuard, "_execute", return_value=(1, True)) as launch, \
                gpu.GpuGuard(0) as guard:
            with self.assertRaises(subprocess.CalledProcessError):
                guard.run(["oom"], 16)
            self.assertEqual(2, launch.call_count)
            self.assertIsNone(guard._helper)

    def test_ctrl_c_cleans_up_helper(self):
        with patch.object(gpu, "_memory", return_value=(23, 40)), \
                patch.object(gpu, "_holder", _fake_holder), \
                patch.object(gpu.GpuGuard, "_execute", side_effect=KeyboardInterrupt), \
                gpu.GpuGuard(0) as guard:
            with self.assertRaises(KeyboardInterrupt):
                guard.run(["interrupted"], 16)
            self.assertIsNone(guard._helper)

    def test_tight_fit_prioritizes_model(self):
        with patch.object(gpu, "_memory", return_value=(24.5, 40)), \
                patch.object(gpu, "_holder", _fake_holder), \
                patch.object(gpu.GpuGuard, "_execute", return_value=(0, False)) as launch, \
                gpu.GpuGuard(0) as guard:
            guard.run(["model"], 24.25, wait_timeout_sec=0)
            self.assertFalse(launch.call_args.args[2])
            self.assertIsNone(guard._helper)

    def test_memory_query_and_constraints(self):
        with patch.object(subprocess, "check_output", return_value="16384, 40960\n"):
            self.assertEqual((16, 40), gpu._memory("2"))
        with self.assertRaises(ValueError):
            gpu.GpuGuard("2,3")
        with patch.dict(os.environ, M3_HOLD_GB="48"), self.assertRaises(ValueError):
            gpu.GpuGuard("0")


if __name__ == "__main__":
    unittest.main()
