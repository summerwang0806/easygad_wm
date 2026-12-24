"""Run from the repo root with python -m diagnostics.m3_auto.search."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import time
import traceback

from . import scoring
from .gpu import GpuGuard, _memory
from .jobs import Jobs, MATCHED, MATH_DATA, MATH_EVAL, ROOT, datasets, model_present, read
from .plan import Cell, DOMAINS, FIRST, Method
from .report import atomic, controls, refresh, squad_record


@contextmanager
def lock(path: Path, blocking=True):
    """OS advisory locks are released when the owner exits, even after SIGKILL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as f:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK, 1)
            except OSError:
                if blocking:
                    raise
                yield False
                return
        else:
            import fcntl
            try:
                fcntl.flock(f, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
            except BlockingIOError:
                yield False
                return
        yield True


def model_dir(name):
    candidates = [f"/{base}/public_models/{name}" for base in ("app", "shared")]
    return next((p for p in candidates if Path(p).is_dir()), candidates[0])


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0")
    p.add_argument("--run-id", default="v1", help="Shared by parallel workers")
    p.add_argument("--until", type=int, choices=(1, 2, 3, 4),
                   help="Stop after this round (default R3 for seed 42)")
    p.add_argument("--finalists", type=int, choices=range(1, 6), default=2)
    p.add_argument("--seeds", help="Opt in to R4 with a comma-separated list of extra training seeds")
    p.add_argument("--replicate-all", action="store_true", help="Repeat all n in R4 (default n=1 only)")
    p.add_argument("--fresh-controls", action="store_true", help="Retrain B 0.3/0.5 instead of reading n1 history")
    p.add_argument("--squad", action="store_true", help="Add full SQuAD for the final leader only")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Local plan and historical comparisons, no writes")
    mode.add_argument("--check", action="store_true", help="Check server prerequisites, no GPU allocation")
    args = p.parse_args(argv)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}", args.run_id):
        p.error("Use a simple alphanumeric run ID")
    if not re.fullmatch(r"0|[1-9][0-9]*", args.gpu):
        p.error("Give one GPU index per worker")
    try:
        args.seeds = tuple(int(s) for s in args.seeds.split(",")) if args.seeds else ()
    except ValueError:
        p.error("Expected comma separated integer seeds")
    if (len(set(args.seeds)) != len(args.seeds) or 42 in args.seeds
            or not all(0 <= s < 2**32 for s in args.seeds)):
        p.error("Extra seeds must be distinct, exclude 42 and fit in uint32")
    if args.replicate_all and not args.seeds:
        p.error("--replicate-all requires explicit extra --seeds")
    # Even an old launch command with --until 4 must not implicitly add seeds.
    last_round = 4 if args.seeds else 3
    args.until = min(args.until or last_round, last_round)
    return args


def preview(args, prior):
    for m in FIRST:
        r = prior.get(Cell(m, 1, 42).tag)
        label = "train" if not r else f"reuse {r['source']} D={r['dolly_score']:+.4f} M={r['math_score']:+.4f}"
        print(f"R1  {m.name:<25} {label}")
    pg = scoring.aggregate([scoring.pg(n) for n in (1, 2, 3)])
    print(f"PG-only reference n=1..3 D={pg['dolly_score']:+.4f} M={pg['math_score']:+.4f}")
    counts = (2 * (len(FIRST) - len(prior)), 6, 4 * args.finalists,
              2 * args.finalists * len(args.seeds) * (3 if args.replicate_all else 1))
    print(f"Maximum new single-domain trainings per round {counts[:args.until]} = {sum(counts[:args.until])}")
    print("Training seed 42. R1 screen n=1.")
    if args.until >= 2:
        print("R2 refine passed methods.")
    if args.until >= 3:
        print("R3 compare finalists on n=1,2,3.")
    if args.until == 4:
        print(f"R4 add seeds {args.seeds} on {'all n' if args.replicate_all else 'n=1'}.")
    print("Exploratory ranking uses existing benchmark tests, not an independent validation split.")


BENCHMARKS = {"gsm8k": 1319, "svamp": 1000, "math500": 500}


def input_files(args, student, teacher):
    files = {Path(model) / name for model in (student, teacher)
             for name in ("config.json", "tokenizer_config.json")}
    files.update(MATH_DATA / f"{b}_test.jsonl" for b in BENCHMARKS)
    widths = (1, 2, 3) if args.until >= 3 else (1,)
    for n in widths:
        for d in DOMAINS:
            files.update(Path(p) for p in datasets(d, n))
    return files


def preflight(args, student, teacher):
    files = input_files(args, student, teacher)
    if args.squad:
        files.add(Path("down/SQuAD/data/dev-v1.1.json"))
    missing = sorted(str(p) for p in files if not p.is_file() or not p.stat().st_size)
    modules = ("torch", "transformers", "pyarrow", "lm_eval", "vllm")
    missing += [m for m in modules if importlib.util.find_spec(m) is None]
    if missing:
        raise SystemExit("Missing required files or packages:\n" + "\n".join(missing))
    if not model_present(Path(student)):
        raise SystemExit(f"Missing student weights in {student}")
    import pyarrow.parquet as pq
    for path in files:
        if path.suffix == ".parquet":
            f = pq.ParquetFile(path)
            if not {"content", "teacher_response"}.issubset(f.schema_arrow.names):
                raise SystemExit(f"Missing content or teacher_response in {path}")
            size = f.metadata.num_rows
            if (path.name.endswith("_test.parquet") and size != 500) or size < 500:
                raise SystemExit(f"Unexpected dataset size {size} for {path}")
    for name, count in BENCHMARKS.items():
        with (MATH_DATA / f"{name}_test.jsonl").open(encoding="utf-8") as f:
            if sum(1 for line in f if line.strip()) != count:
                raise SystemExit(f"Expected {count} benchmark items for {name}")
    free, total = _memory(args.gpu)
    print(f"GPU {args.gpu}: {free:.1f}/{total:.1f} GiB free. Student {student}. Teacher {teacher}.")
    if total < 20:
        raise SystemExit("Training admission requires >=20 GiB total")
    return total


def input_hashes(files):
    data = {}
    for path in files:
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
        data[str(path)] = digest.hexdigest()
    return data


def signature(args, runner, prior):
    """Prevent mixing checkpoints from different methods, datasets or comparisons."""
    files = [Path(MATCHED) / f"{m}.py" for m in
             ("train", "loss", "m3_balance", "unm_supervision", "eval_ngram_radioactivity")]
    files += [Path(MATH_EVAL), Path("warmup_debias/common/data.py"), Path("warmup_debias/common/train_utils.py")]
    files += [Path(__file__).with_name(f"{m}.py") for m in ("plan", "jobs", "scoring")]
    code = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    return dict(version=1, code=code, student=runner.student, teacher=runner.teacher,
                seeds=list(args.seeds), finalists=args.finalists, replicate_all=args.replicate_all,
                prior=hashlib.sha256(json.dumps(prior, sort_keys=True).encode()).hexdigest())


def init_run(out, config, until, inputs=None):
    manifest = out / "manifest.json"
    inputs = inputs or {}
    with lock(out / ".locks" / "state"):
        if manifest.exists():
            old = read(manifest)
            # R1-R3 use seed 42 regardless of the old R4 plan. Allow dropping
            # that plan in place, without relaxing any training or scoring checks.
            single_seed = (until == 3 and not config["seeds"] and not config["replicate_all"]
                           and old["config"].get("seeds")
                           and dict(old["config"], seeds=[], replicate_all=False) == config)
            if old["config"] != config and not single_seed:
                raise ValueError("This run has different settings or code. Use the original options or a new --run-id.")
            if old["until"] > until and not single_seed:
                raise ValueError(f"Run already targets R{old['until']}. Use the same --until or a later round.")
            if any(inputs.get(k) != v for k, v in old["inputs"].items()):
                raise ValueError("Dataset or model configuration changed. Use a new --run-id.")
            if single_seed:
                # Legacy R4 workers don't detect a shorter plan. They hold a
                # per-GPU lock across jobs, including while waiting at a barrier.
                if old["until"] == 4:
                    for gpu_lock in (out.parent / ".locks").glob("gpu_*"):
                        with lock(gpu_lock, blocking=False) as available:
                            if not available:
                                raise SystemExit(f"{gpu_lock.name} still has an M3 worker. Stop old workers "
                                                 "before switching this run to seed 42.")
                print("[resume] Keeping seed 42 jobs. Excluding all previous extra seeds.")
                if (out / "champion.json").exists():
                    atomic(out / "rounds" / "previous_champion.json", read(out / "champion.json"))
                    atomic(out / "champion.json", dict(status="pending", champion=None, training_seeds=[42]))
        atomic(manifest, dict(config=config, inputs=inputs, until=until))


def work(args, runner, prior, guard):
    out = runner.out
    locks = out / ".locks"
    failed, waits = set(), {}
    # Use the same list for workers on different cards. Claim only one domain,
    # leave the state lock before starting any external process.
    while True:
        with lock(locks / "state"):
            manifest = read(out / "manifest.json")
            if manifest["until"] != args.until or manifest["config"]["seeds"] != list(args.seeds):
                print("The active round or seed plan changed. Stopping this worker.")
                return
            todo, result = refresh(out, args, prior)
            if not todo and args.squad and result and result["best_eligible"]:
                best = Method(**result["config"])
                done = {s["n"] for s in result["squad"]}
                todo = [(Cell(best, n, 42), "squad") for n in (1, 2, 3) if n not in done]
        if not todo:
            print(f"[complete] R{args.until}  {out / 'M3_LEADERBOARD.md'}", flush=True)
            return
        pending = False
        for c, d in todo:
            key = c.job(d)
            if key in failed:
                continue
            output = squad_record(out, c) if d == "squad" else out / "jobs" / f"{key}.json"
            with lock(locks / key, blocking=False) as acquired:
                if not acquired:
                    pending = True
                    continue
                if output.exists():
                    break  # Another worker completed it between snapshot and claim.
                print(f"[GPU {args.gpu}] {key}", flush=True)
                try:
                    if d == "squad":
                        data = runner.squad(c, guard, bool(prior))
                    else:
                        data = runner.execute(c, d, guard)
                    atomic(output, data)
                except TimeoutError:
                    waits[key] = waits.get(key, 0) + 1
                    print(f"[release] {key} VRAM timeout #{waits[key]}", flush=True)
                    if waits[key] >= 6:
                        failed.add(key)
                    pending = True
                    continue
                except Exception:
                    guard.release()
                    failed.add(key)
                    reason = traceback.format_exc()
                    print(reason, flush=True)
                    atomic(out / "errors" / f"{key}.log", reason)
                break
        else:
            guard.release()
            if not pending:
                raise SystemExit("Round incomplete. Check logs, then rerun to resume: " + ", ".join(sorted(failed)))
            time.sleep(10)


def main():
    os.chdir(ROOT)
    args = parse()
    prior = controls(not args.fresh_controls)
    preview(args, prior)
    if args.dry_run:
        return
    student, teacher = model_dir("Qwen2.5-0.5B"), model_dir("Qwen2.5-14B-Instruct")
    total = preflight(args, student, teacher)
    runner = Jobs(args.run_id, student, teacher, total, reuse=bool(prior))
    guard = GpuGuard(args.gpu)
    if args.check:
        return
    # Serialize plan migration before new workers take their per-GPU locks.
    init_run(runner.out, signature(args, runner, prior), args.until,
             input_hashes(input_files(args, student, teacher)))
    with lock(runner.out.parent / ".locks" / f"gpu_{args.gpu}", blocking=False) as acquired:
        if not acquired:
            raise SystemExit(f"An M3 worker is already using GPU {args.gpu} in this checkout")
        with guard:
            work(args, runner, prior, guard)


if __name__ == "__main__":
    main()
