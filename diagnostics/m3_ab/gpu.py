"""One admission attempt per stage; scheduling and backoff happen outside the job lock."""
from __future__ import annotations

import math
import os
from contextlib import ExitStack
from pathlib import Path
import subprocess

from diagnostics.m3_auto import gpu as legacy
from diagnostics.m3_auto.search import ROOT, lock


GPU_LOCKS = ROOT / "diagnostics/results/m3_auto/.locks"


class RetryGPU(RuntimeError):
    """Give this stage back to the queue. Its inputs and completed stages are valid."""


class WorkerGPU(legacy.GpuGuard):
    """Share m3_auto's physical-card lock, handoff helper and child cleanup."""

    def __init__(self, index: int, handoff_gb: float = 12.0):
        if type(index) is not int or index < 0:
            raise ValueError("Expected one nonnegative physical GPU index")
        super().__init__(str(index))
        if not 0 <= handoff_gb <= 24:
            raise ValueError("handoff_gb must be in [0, 24]")
        self.hold = handoff_gb
        self.ttl = min(90.0, self.ttl if "M3_HOLD_SEC" in os.environ else 90.0)
        self.total_gb = legacy._memory(self.gpu)[1]
        self._required = 0.0
        self._stack = ExitStack()

    def __enter__(self):
        with ExitStack() as stack:
            acquired = stack.enter_context(lock(GPU_LOCKS / f"gpu_{self.gpu}", blocking=False))
            if not acquired:
                raise RuntimeError(f"GPU {self.gpu} already has an M3 worker in this checkout")
            super().__enter__()
            self._stack = stack.pop_all()
        return self

    def __exit__(self, *args):
        try:
            super().__exit__(*args)
        finally:
            self._stack.close()

    def available_gb(self) -> float:
        # Include only our own releasable buffer. Querying does not extend its TTL.
        if self._helper is not None:
            return self._reserve(-1, print)[0]
        return legacy._memory(self.gpu)[0]

    def _check(self, free: float):
        if free < self._required:
            raise RetryGPU(f"GPU {self.gpu} has {free:.1f}/{self._required:g} GiB free")

    def _reserve(self, target, log):
        free, total, held = super()._reserve(target, log)
        if target == 0:
            # Another process may have started during imports. Abort before the
            # child receives permission to load the model or allocate its KV cache.
            self._check(free)
        return free, total, held

    def run(self, cmd, min_gb: float, log_path=None, cwd=None, wait_timeout_sec=None) -> None:
        # Jobs.execute supplies the old wait budget. Zero in-lock sleeps even
        # when it requests 300 s. No time limit is imposed on legitimate compute.
        if not 0 < min_gb < math.inf:
            raise ValueError("min_gb must be positive and finite")
        if wait_timeout_sec is not None and not float(wait_timeout_sec) >= 0:
            raise ValueError("wait_timeout_sec must be nonnegative")
        self._required = min_gb
        with ExitStack() as stack:
            stream = None
            if log_path is not None:
                path = Path(log_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                stream = stack.enter_context(path.open("a", encoding="utf-8"))

            def output(line):
                print(line, end="", flush=True)
                if stream:
                    stream.write(line)
                    stream.flush()

            def log(message):
                output(f"[GPU {self.gpu}] {message}\n")

            try:
                free, held = self.available_gb(), 0.0
                if free >= min_gb and self.hold:
                    free, _, held = self._reserve(min_gb, log)
                if free < min_gb and self._helper is not None:
                    self.release()  # reclaim the helper context on a tight card
                    free, held = self.available_gb(), 0.0
                self._check(free)
                log(f"running {subprocess.list2cmdline(list(map(str, cmd)))}")
                code, oom = self._execute(cmd, cwd, held, log, output)
                if code:
                    error = subprocess.CalledProcessError(code, cmd)
                    if oom:
                        raise RetryGPU(f"GPU {self.gpu} OOM in {cmd[0]}") from error
                    raise error
                if self._helper is not None:
                    self._reserve(min_gb, log)
            except BaseException as exc:
                self.release()
                if isinstance(exc, RetryGPU):
                    log(f"{exc}, returning stage to queue")
                raise
