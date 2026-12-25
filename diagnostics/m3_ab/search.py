"""Shared foreground queue for the M3 A/B screen.

Run bash diagnostics/m3_ab/run.sh GPU in each foreground terminal, one per
physical card in this checkout. Add --until 1 to stop at eight n2 jobs.
Run again with the same run ID to finish pending stages. Valid checkpoints
and completed evaluations are reused. An interrupted training step cannot
resume mid-epoch. The handoff buffer reduces short gaps on a shared card
but cannot reserve it against other users. Use --handoff-gb 0 to disable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time
import traceback

from diagnostics.m3_auto.jobs import MATCHED, MATH_EVAL, ROOT, read
from diagnostics.m3_auto.report import atomic
from diagnostics.m3_auto.search import input_files, input_hashes, lock, model_dir, preflight
from .anchors import controls
from .gpu import RetryGPU, WorkerGPU
from .jobs import ABJobs
from .plan import STAGES
from .report import board, refresh


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpu", type=int, default=0, help="One physical GPU per terminal")
    p.add_argument("--run-id", default="v1", help="Keep identical on all workers")
    p.add_argument("--until", type=int, default=5, choices=range(1, 6),
                   help="Last stage to run. Defaults to all eligible stages.")
    p.add_argument("--handoff-gb", type=float, default=12.0)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Preview promotion and reuse, no GPU or writes")
    mode.add_argument("--status", action="store_true", help="Read completed records without a GPU")
    mode.add_argument("--check", action="store_true", help="Check server inputs without starting training")
    args = p.parse_args(argv)
    if args.gpu < 0 or not 0 <= args.handoff_gb <= 24 or not re.fullmatch(r"[\w-]{1,48}", args.run_id):
        p.error("Use a nonnegative GPU id, handoff in [0,24] and a simple run id")
    return args


def manifest(runner, refs, check_args):
    sources = [Path(MATCHED) / (name + ".py") for name in
               ("train", "loss", "local_u", "m3_balance", "unm_supervision", "eval_ngram_radioactivity")]
    sources += [Path(MATH_EVAL), Path("warmup_debias/common/data.py"), Path("warmup_debias/common/train_utils.py")]
    for pkg, names in (("m3_auto", ("scoring", "jobs")), ("m3_ab", ("anchors", "jobs", "plan"))):
        sources.extend(Path("diagnostics") / pkg / (name + ".py") for name in names)
    files = input_files(check_args, runner.student, runner.teacher)
    for root in (Path(runner.student), Path(runner.teacher)):
        files.update(p for name in ("tokenizer.json", "merges.txt", "vocab.json", "generation_config.json")
                     if (p := root / name).is_file())
    files.update(p for p in Path(runner.student).iterdir() if p.suffix in (".bin", ".safetensors"))
    return dict(version=1, code=input_hashes(sources), inputs=input_hashes(files),
                seed=42, references=hashlib.sha256(json.dumps(refs, sort_keys=True).encode()).hexdigest())


def init_run(runner, config):
    out = runner.out
    with lock(out / ".locks" / "state"):
        path = out / "manifest.json"
        if path.is_file():
            if read(path) != config:
                raise ValueError("Different training code, protocol, inputs or controls. Refusing to mix results.")
        elif any((out / "jobs").glob("*.json")) or any(runner.ckpt.glob("*/train_summary.json")):
            raise ValueError("Missing manifest for existing artifacts. Restore it before resuming.")
        else:
            atomic(path, config)


def work(args, runner, refs, guard):
    out = runner.out
    locks = out / ".locks"
    started = time.time_ns()
    previous = None
    cooldown, oom = {}, {}
    last_log = -float("inf")
    while True:
        with lock(locks / "state"):
            # Waiting workers must not continually rewrite the leaderboard.
            marker = tuple(sorted(p.name for p in (out / "jobs").glob("*.json")))
            if marker != previous:
                todo, report = refresh(out, refs, args.until)
                previous = marker
                stage = report["selection"]["stages"][-1]
                print(f"[R{stage['round']}] {stage['name']} · {len(todo)} pending · "
                      f"{len(marker)} domain evaluations complete", flush=True)
        if not todo:
            guard.release()
            print(f"[{report['selection']['status']}] {out / 'M3_LEADERBOARD.md'}", flush=True)
            return

        free = guard.available_gb()
        now = time.monotonic()
        waitable, blocked = False, []
        # Finish any partially evaluated checkpoints first. Never queue for VRAM
        # under a job lock. Another worker can claim the job as soon as we yield.
        order = sorted(((runner.admission(c, d), c, d) for c, d in todo), key=lambda item: item[0])
        for needed, c, d in order:
            name = c.job(d)
            output = out / "jobs" / f"{name}.json"
            error = out / "errors" / f"{name}.log"
            if (error.exists() and error.stat().st_mtime_ns >= started) or oom.get(name, 0) >= 2:
                blocked.append(name)
                continue
            waitable = True
            if now < cooldown.get(name, 0) or free < needed:
                continue
            with lock(locks / name, blocking=False) as acquired:
                if not acquired:
                    continue
                if output.exists() or (error.exists() and error.stat().st_mtime_ns >= started):
                    break
                print(f"[GPU {args.gpu}] {name}", flush=True)
                try:
                    data = runner.execute(c, d, guard)
                    with lock(locks / "state"):
                        atomic(output, data)
                except RetryGPU as exc:
                    guard.release()
                    if exc.__cause__ is not None:
                        oom[name] = oom.get(name, 0) + 1
                    cooldown[name] = time.monotonic() + 60
                    print(f"[release] {name} · {exc}", flush=True)
                except Exception:
                    guard.release()
                    reason = traceback.format_exc()
                    atomic(error, reason)
                    print(reason, flush=True)
                break
        else:
            guard.release()
            if not waitable:
                raise SystemExit("Incomplete. Check logs and relaunch to resume: " + ", ".join(blocked))
            if now - last_log >= 60:
                print(f"[GPU {args.gpu}] waiting outside job locks · {free:.1f} GiB free · "
                      f"{len(todo)} pending · {len(blocked)} blocked here", flush=True)
                last_log = now
            time.sleep(10)


def main():
    os.chdir(ROOT)
    args = parse()
    refs = controls()
    out = Path("diagnostics/results/m3_ab") / args.run_id
    if args.status:
        _, snapshot = refresh(out, refs, args.until, write=False)
        print(board(snapshot))
        return
    print("Read 18 domain results: M1, M1+M2, original PG x n1/2/3 x Dolly/Math. No historical retraining.")
    print("Seed 42. No prefix bank or weight sweep. Existing test sets used for exploratory selection.")
    caps = (8, 4, 2, 6, 8)
    for i in range(args.until):
        print(f"R{i+1} {STAGES[i]} · up to {caps[i]} new single-domain jobs")
    print(f"Maximum new trainings from scratch: {sum(caps[:args.until])}")
    if args.dry_run:
        todo, snapshot = refresh(out, refs, args.until, write=False)
        print(f"Completed jobs here: {len(snapshot['jobs'])}. Next pending:")
        for c, d in todo:
            print(" ", c.job(d))
        return

    student, teacher = model_dir("Qwen2.5-0.5B"), model_dir("Qwen2.5-14B-Instruct")
    check_args = argparse.Namespace(gpu=str(args.gpu), until=3, squad=False)
    total = preflight(check_args, student, teacher)
    runner = ABJobs(args.run_id, student, teacher, total)
    config = manifest(runner, refs, check_args)
    if args.check:
        if (out / "manifest.json").exists() and read(out / "manifest.json") != config:
            raise SystemExit("Existing run has a different manifest")
        print("Preflight passed. No GPU training started.")
        return
    init_run(runner, config)
    with WorkerGPU(args.gpu, args.handoff_gb) as guard:
        work(args, runner, refs, guard)


if __name__ == "__main__":
    main()
