#!/usr/bin/env python3
"""Pre-flight VRAM wait + automatic OOM retry wrapper for overnight GPU jobs.

Supports both single-GPU and multi-GPU (e.g. --gpus 0,1 for 32B BF16 judge) commands.
Never modifies checkpoints or caches; on OOM/memory contention it sleeps and retries
so resumable evaluators (MT-Bench, SQuAD, Soft Win Rate, lm_eval) continue cleanly.
"""

from __future__ import annotations

import argparse
from collections import deque
import os
import subprocess
import sys
import time

OOM_PATTERNS = (
    "out of memory",
    "outofmemoryerror",
    "cuda error: out of memory",
    "cudaerrormemoryallocation",
    "cublas_status_alloc_failed",
    "no available memory for the cache blocks",
    "gpu memory utilization",
    "free memory on device",
    "all feasible gpu plans failed from memory pressure",
    "memory pressure",
    "kv cache",
    "error in memory profiling",
    "memory footprint increased",
    "memory was not properly cleaned up",
    "engine core initialization failed",
)


def query_free_vram_gb(gpus: str) -> list[float] | None:
    """Return free VRAM in GiB for each GPU ID in comma-separated `gpus`."""
    ids = [g.strip() for g in gpus.split(",") if g.strip()]
    if not ids:
        return None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
                "-i",
                ",".join(ids),
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=15,
        ).strip()
        vals = [float(line.strip()) / 1024.0 for line in out.splitlines() if line.strip()]
        return vals if len(vals) == len(ids) else None
    except Exception:
        return None


def wait_for_vram(
    gpus: str,
    min_total_gb: float,
    min_per_gpu_gb: float,
    poll_sec: int = 60,
    enabled: bool = True,
) -> None:
    """Wait until assigned GPU(s) satisfy both total and per-GPU free VRAM floors."""
    if not enabled or (min_total_gb <= 0 and min_per_gpu_gb <= 0):
        return
    ids = [g.strip() for g in gpus.split(",") if g.strip()]
    n_gpus = max(1, len(ids))
    eff_per_gpu = max(min_per_gpu_gb, (min_total_gb / n_gpus) * 0.90 if min_total_gb > 0 and n_gpus > 1 else min_total_gb)

    waited = 0
    while True:
        free_list = query_free_vram_gb(gpus)
        if free_list is None:
            return
        total_free = sum(free_list)
        min_free = min(free_list)
        if total_free >= min_total_gb and min_free >= eff_per_gpu:
            if waited > 0:
                detail = "/".join(f"{v:.1f}G" for v in free_list)
                print(
                    f"[VRAM-READY] GPU({gpus}) free={detail} (total {total_free:.1f} GiB >= {min_total_gb:.1f} GiB, "
                    f"waited {waited}s); launching.",
                    flush=True,
                )
            return
        detail = "/".join(f"{v:.1f}G" for v in free_list)
        print(
            f"[VRAM-WAIT] GPU({gpus}) free={detail} (total {total_free:.1f}G < {min_total_gb:.1f}G or "
            f"min {min_free:.1f}G < {eff_per_gpu:.1f}G, waited {waited}s); sleeping {poll_sec}s...",
            flush=True,
        )
        time.sleep(poll_sec)
        waited += poll_sec


def is_oom_output(text: str) -> bool:
    low = text.lower()
    return any(pat in low for pat in OOM_PATTERNS)


def run_guarded(
    cmd: list[str],
    *,
    gpus: str,
    min_total_gb: float,
    min_per_gpu_gb: float = 0.0,
    max_retries: int = 60,
    wait_sec: int = 90,
    poll_sec: int = 60,
    vram_wait_enabled: bool = True,
) -> int:
    env = os.environ.copy()
    if gpus:
        env["CUDA_VISIBLE_DEVICES"] = gpus

    for attempt in range(max_retries + 1):
        wait_for_vram(
            gpus,
            min_total_gb=min_total_gb,
            min_per_gpu_gb=min_per_gpu_gb,
            poll_sec=poll_sec,
            enabled=vram_wait_enabled,
        )
        tail: deque[str] = deque(maxlen=150)
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            tail.append(line)
        ret = proc.wait()
        if ret == 0:
            return 0
        tail_text = "".join(tail)
        if is_oom_output(tail_text) and attempt < max_retries:
            free_list = query_free_vram_gb(gpus)
            free_str = "/".join(f"{v:.1f}G" for v in free_list) if free_list else "unknown"
            print(
                f"[OOM-RETRY {attempt + 1}/{max_retries}] GPU({gpus}) memory contention detected "
                f"(free={free_str}, need~{min_total_gb:.1f} GiB). Sleeping {wait_sec}s before retry...",
                flush=True,
            )
            time.sleep(wait_sec)
            continue
        return ret
    return 1


def _run_self_test() -> None:
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        marker = Path(tmp) / "attempt.txt"
        # Attempt 1 simulates CUDA OOM; attempt 2 succeeds
        flaky_code = (
            "import sys; from pathlib import Path; "
            f"p = Path({str(marker)!r}); "
            "n = int(p.read_text()) if p.exists() else 0; "
            "p.write_text(str(n + 1)); "
            "print('CUDA out of memory' if n == 0 else 'OK_RECOVERED'); "
            "sys.exit(1 if n == 0 else 0)"
        )
        rc = run_guarded(
            [sys.executable, "-c", flaky_code],
            gpus="",
            min_total_gb=0.0,
            max_retries=2,
            wait_sec=0,
            vram_wait_enabled=False,
        )
        assert rc == 0 and marker.read_text() == "2", f"Expected retry recovery, got rc={rc}"

        # Non-OOM error should fail immediately on first attempt without retrying
        marker2 = Path(tmp) / "non_oom.txt"
        fail_code = (
            "import sys; from pathlib import Path; "
            f"p = Path({str(marker2)!r}); "
            "n = int(p.read_text()) if p.exists() else 0; "
            "p.write_text(str(n + 1)); "
            "print('ValueError: bad flag'); sys.exit(2)"
        )
        rc2 = run_guarded(
            [sys.executable, "-c", fail_code],
            gpus="",
            min_total_gb=0.0,
            max_retries=3,
            wait_sec=0,
            vram_wait_enabled=False,
        )
        assert rc2 == 2 and marker2.read_text() == "1", f"Non-OOM should not retry, got rc={rc2}"
    print("[SELF-TEST PASSED] gpu_guard.py verified.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=str, default="", help="CUDA_VISIBLE_DEVICES to monitor and bind")
    parser.add_argument("--min-total-gb", type=float, default=0.0, help="Minimum total free GiB across GPUs")
    parser.add_argument("--min-per-gpu-gb", type=float, default=0.0, help="Minimum free GiB per GPU")
    parser.add_argument("--max-retries", type=int, default=60)
    parser.add_argument("--wait-sec", type=int, default=90, help="Sleep duration after an OOM failure")
    parser.add_argument("--poll-sec", type=int, default=60, help="Poll interval during pre-flight VRAM wait")
    parser.add_argument("--no-vram-wait", action="store_true", help="Disable pre-flight VRAM polling")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to execute (prefix with --)")
    args = parser.parse_args()

    if args.self_test:
        _run_self_test()
        return 0

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("Missing command after --")

    return run_guarded(
        cmd,
        gpus=args.gpus,
        min_total_gb=args.min_total_gb,
        min_per_gpu_gb=args.min_per_gpu_gb,
        max_retries=args.max_retries,
        wait_sec=args.wait_sec,
        poll_sec=args.poll_sec,
        vram_wait_enabled=not args.no_vram_wait,
    )


if __name__ == "__main__":
    sys.exit(main())
