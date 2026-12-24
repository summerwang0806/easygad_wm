"""Single-GPU admission, bounded handoff and OOM retry for the M3 worker.

Keep the CUDA context in a dedicated process. It can reserve a small part of
the next command's working set while Python imports start up. gpu_ready()
releases it *before* vLLM profiles available memory or training loads weights.
The helper releases unconditionally on a timer or if its control pipe closes.
This reduces transition gaps on a shared machine, it cannot ensure exclusivity.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

_READY = "[M3-GPU] ready for memory handoff"
_GIB = 1024**3


def gpu_ready() -> None:
    """One-shot handshake via the guarded command's own stdin/stdout pipes."""
    if os.environ.pop("M3_GPU_HANDOFF", None) == "1":
        print("\n" + _READY, flush=True)
        if sys.stdin.readline().strip() != "released":
            raise RuntimeError("M3 GPU worker lost before memory handoff")


def _memory(gpu: str) -> tuple[float, float]:
    raw = subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--query-gpu=memory.free,memory.total",
         "--format=csv,noheader,nounits"],
        text=True, timeout=15,
    )
    free, total = (float(s) / 1024 for s in raw.strip().split(","))
    if not 0 <= free <= total or total <= 0:
        raise ValueError(f"Unexpected GPU memory report {raw!r}")
    return free, total


def _oom(line: str) -> bool:
    # gpu_guard.py's blanket "kv cache"/"engine core initialization failed"
    # also matched ordinary vLLM info lines before unrelated fatal errors.
    s = line.lower()
    return any(x in s for x in (
        "cuda out of memory", "cuda error: out of memory", "outofmemoryerror",
        "cudaerrormemoryallocation", "cublas_status_alloc_failed",
        "no available memory for the cache blocks", "memory footprint increased",
        "memory was not properly cleaned up", "free memory on device",
        "memory pressure", "error in memory profiling",
    ))


def _holder(pipe, gpu: str, seconds: float) -> None:
    """Owned helper. No inference, compute loop, or allocations during a model run."""
    # The foreground worker owns Ctrl+C cleanup. Its pipe closes on parent death.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu)
    import torch

    torch.cuda.set_device(0)
    blocks = []
    until = None
    try:
        while True:
            if until is not None and not pipe.poll(max(0.0, until - time.monotonic())):
                blocks.clear()
                torch.cuda.empty_cache()
                until = None
                print(f"[GPU {gpu}] handoff expired, released temporary VRAM", flush=True)
                continue
            target = pipe.recv()
            if target is None:
                return
            # 512 MiB steps. Always leave a 2 GiB margin for active processes.
            if target == 0:
                blocks.clear()
                torch.cuda.empty_cache()
                until = None
            elif target > 0:
                free = torch.cuda.mem_get_info()[0] / _GIB
                count = min(int(2 * target), len(blocks) + max(0, int(2 * (free - 2))))
                if count < len(blocks):
                    del blocks[count:]
                    torch.cuda.empty_cache()
                while len(blocks) < count:
                    try:
                        blocks.append(torch.empty(_GIB // 2, dtype=torch.uint8, device="cuda"))
                    except torch.cuda.OutOfMemoryError:
                        break
                until = time.monotonic() + seconds if blocks else None
            # target < 0 just queries free memory without changing the deadline.
            free, total = torch.cuda.mem_get_info()
            pipe.send((free / _GIB + len(blocks) / 2, total / _GIB, len(blocks) / 2))
    except (EOFError, BrokenPipeError):
        return
    finally:
        pipe.close()


def _terminate(proc: subprocess.Popen) -> None:
    """Only signal the child and the private process group created by this guard."""
    if proc.poll() is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
    else:
        proc.terminate()
    try:
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            proc.kill()
        proc.wait()


def _on_term(signum, frame):
    raise SystemExit(128 + signum)


class GpuGuard:
    """Use one context per worker. Call release() before a queue/barrier wait."""

    def __init__(self, gpu: str):
        self.gpu = str(gpu)
        if not self.gpu.isdecimal():
            raise ValueError("Specify a single physical GPU index")
        self.hold = float(os.getenv("M3_HOLD_GB", "12"))
        self.ttl = float(os.getenv("M3_HOLD_SEC", "30"))
        self.retries = int(os.getenv("M3_GPU_RETRIES", "60"))
        self.wait = float(os.getenv("M3_GPU_WAIT_SEC", "90"))
        self.poll = float(os.getenv("M3_GPU_POLL_SEC", "30"))
        if not (0 <= self.hold <= 24 and 0 < self.ttl <= 120 and self.retries >= 0
                and 0 < self.wait < math.inf and 0 < self.poll < math.inf):
            raise ValueError("M3_HOLD_GB must be 0..24, M3_HOLD_SEC in (0,120], "
                             "retry count nonnegative and wait intervals positive")
        self._helper = self._pipe = self._old_handler = None

    def __enter__(self):
        if threading.current_thread() is threading.main_thread():
            self._old_handler = signal.signal(signal.SIGTERM, _on_term)
        return self

    def __exit__(self, *args):
        try:
            self.release()
        finally:
            if self._old_handler is not None:
                signal.signal(signal.SIGTERM, self._old_handler)

    def release(self):
        """Release both the handoff buffer and the helper CUDA context."""
        if self._helper is None:
            return
        try:
            self._pipe.send(None)
        except OSError:
            pass
        self._pipe.close()
        self._helper.join(timeout=3)
        if self._helper.is_alive():
            self._helper.kill()
            self._helper.join()
        self._helper.close()
        self._pipe = self._helper = None

    def _reserve(self, target: float, log) -> tuple[float, float, float]:
        if self.hold:
            try:
                starting = self._helper is None
                if starting:
                    # spawn inherits the worker's sys.path, including its repository
                    # root, and avoids sharing a potentially initialized CUDA runtime.
                    ctx = mp.get_context("spawn")
                    parent, child = ctx.Pipe()
                    helper = ctx.Process(target=_holder, args=(child, self.gpu, self.ttl), daemon=True)
                    helper.start()
                    child.close()
                    self._helper, self._pipe = helper, parent
                self._pipe.send(min(self.hold, target))
                if not self._pipe.poll(60 if starting else 10):
                    raise TimeoutError("GPU helper did not reply")
                free, total, held = self._pipe.recv()
                if target > 0 and held:
                    log(f"handoff {held:.1f} GiB, max {self.ttl:g}s")
                return free, total, held
            except (OSError, RuntimeError, EOFError) as exc:
                self.release()
                self.hold = 0
                log(f"temporary hold unavailable ({exc}), keeping VRAM checks and OOM retries")
        free, total = _memory(self.gpu)
        return free, total, 0.0

    def _execute(self, cmd, cwd, held, log, output):
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=self.gpu, CUDA_DEVICE_ORDER="PCI_BUS_ID",
                   PYTHONUNBUFFERED="1", M3_REQUIRE_CUDA="1")
        env.pop("M3_GPU_HANDOFF", None)
        if held:
            env["M3_GPU_HANDOFF"] = "1"
            root = str(Path(__file__).resolve().parents[2])
            env["PYTHONPATH"] = os.pathsep.join(filter(None, (root, env.get("PYTHONPATH"))))
        proc = subprocess.Popen(
            cmd, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, bufsize=1, text=True, errors="replace",
            start_new_session=os.name == "posix",
        )
        oom = False
        try:
            for line in proc.stdout:
                if held and line.strip() == _READY:
                    self._reserve(0, log)
                    proc.stdin.write("released\n")
                    proc.stdin.flush()
                    held = False
                    log("handoff complete")
                else:
                    output(line)
                    oom |= _oom(line)
            return proc.wait(), oom
        finally:
            _terminate(proc)
            proc.stdout.close()
            proc.stdin.close()

    def run(self, cmd, min_gb: float, log_path=None, cwd=None, wait_timeout_sec=None) -> None:
        """Run one stage. Timeout counts only VRAM queue and retry sleeps."""
        if not 0 < min_gb < math.inf:
            raise ValueError("min_gb must be positive")
        left = float(wait_timeout_sec) if wait_timeout_sec is not None else math.inf
        if not left >= 0:
            raise ValueError("wait_timeout_sec must be nonnegative")
        stream = None
        if log_path is not None:
            path = Path(log_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            stream = path.open("a", encoding="utf-8")

        def output(line):
            print(line, end="", flush=True)
            if stream:
                stream.write(line)
                stream.flush()

        def log(message):
            output(f"[GPU {self.gpu}] {message}\n")

        def pause(delay):
            nonlocal left
            self.release()
            time.sleep(min(left, delay))
            left -= delay
            if left <= 0:
                raise TimeoutError(f"GPU {self.gpu} exceeded {wait_timeout_sec}s wait budget")

        try:
            for attempt in range(self.retries + 1):
                while True:
                    if self._helper is None:
                        free, total = _memory(self.gpu)
                    else:
                        free, total, _ = self._reserve(-1, log)
                    if total < min_gb:
                        raise RuntimeError(f"GPU {self.gpu} total {total:.1f} < {min_gb} GiB")
                    if free >= min_gb:
                        if not self.hold:
                            held = 0
                            break
                        free, total, held = self._reserve(min_gb, log)
                        if free >= min_gb:
                            break
                    # The helper CUDA context itself may be the last fraction of
                    # a GiB preventing admission. Give the model first priority.
                    if self._helper is not None:
                        self.release()
                        free, total = _memory(self.gpu)
                        if free >= min_gb:
                            held = 0
                            log("running without handoff to free helper context")
                            break
                    log(f"waiting for VRAM {free:.1f}/{min_gb:g} GiB available")
                    pause(self.poll)
                log(f"running {subprocess.list2cmdline([str(x) for x in cmd])}")
                code, oom = self._execute(cmd, cwd, held, log, output)
                if code == 0:
                    if self._helper is not None:
                        self._reserve(min_gb, log)
                    return
                if not oom or attempt >= self.retries:
                    raise subprocess.CalledProcessError(code, cmd)
                log(f"OOM retry {attempt + 1}/{self.retries} after {self.wait:g}s")
                pause(self.wait)
        except BaseException:
            self.release()
            raise
        finally:
            if stream:
                stream.close()
