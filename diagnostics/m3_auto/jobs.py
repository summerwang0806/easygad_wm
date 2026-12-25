"""One job = one method, one corpus, one prefix width, one training seed."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

from . import scoring
from .plan import ADAPTIVE, Cell, HISTORY

ROOT = Path(__file__).resolve().parents[2]
MATCHED = "warmup_debias/11_matched_distillation"
MATH_EVAL = "diagnostics/math_distill/eval_math_5shot.py"
SQUAD = "down/SQuAD/run_squad.py"
MATH_DATA = Path("data/math_distill")
SAMPLER = {1: (256, 4), 2: (1024, 1), 3: (2048, 1)}


def datasets(domain: str, n: int) -> tuple[str, str, str]:
    base = ("data/dolly15k" if domain == "dolly" else "data/math_distill/gsm8k") + "_qwen2_5_14b"
    kgw = base + "_kgw" + (f"_concat_n{n}" if n > 1 else "") + "_gamma0.5_delta3"
    train = "_newtrain" if (domain, n) == ("dolly", 1) else ".0_train"
    test = "_test" if (domain, n) == ("dolly", 1) else ".0_test"
    return kgw + train + ".parquet", kgw + test + ".parquet", base + "_clean_test.parquet"


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def model_present(hf: Path) -> bool:
    if not (hf / "config.json").is_file() or not (hf / "tokenizer_config.json").is_file():
        return False
    for stem, suffix in (("model", "safetensors"), ("pytorch_model", "bin")):
        file = hf / f"{stem}.{suffix}"
        index = hf / f"{file.name}.index.json"
        files = set(read(index)["weight_map"].values()) if index.is_file() else {file.name}
        if files and all((hf / name).is_file() and (hf / name).stat().st_size for name in files):
            return True
    return False


def check_train(ckpt: Path, args: dict) -> dict:
    summary = read(ckpt / "train_summary.json")
    if not model_present(ckpt / "hf_model") or not summary["steps"]:
        raise ValueError(f"Incomplete model in {ckpt}")
    for k, v in args.items():
        if summary["args"][k] != v:
            raise ValueError(f"Wrong training argument {k} for {ckpt}")
    balance = summary["unm_balance"]
    if balance["steps"] != summary["steps"] or not math.isfinite(summary["mean_grad_norm"]):
        raise ValueError(f"Inconsistent training summary for {ckpt}")
    keys = ("steps", "elapsed_sec", "overall_coverage_rate", "overall_effective_total_coverage_rate",
            "overall_unm_pnce_positions", "grad_clip_rate", "mean_grad_norm", "unm_balance")
    return {key: summary[key] for key in keys}


def base_train_args(n: int, seed: int, domain: str, student: str, ckpt: Path) -> dict:
    pool, partners = SAMPLER[n]
    return dict(
        model_path=student, train_file=datasets(domain, n)[0], output_dir=str(ckpt),
        epochs=1 if domain == "dolly" else 2, batch_size=16, micro_batch_size=2,
        lr=1.5e-6 if domain == "dolly" else 1e-6, weight_decay=0.01, grad_clip=0.2,
        warmup_ratio=0.03, lr_schedule="constant", stop_weight=1.0, seed=seed,
        match_pool_size=pool, num_partners=partners, prefix_len=n,
    )


def train_args(cell: Cell, domain: str, student: str, ckpt: Path) -> dict:
    m = cell.method
    opts = base_train_args(cell.n, cell.seed, domain, student, ckpt)
    opts.update(
        pair_dedupe="canonical", pair_degree_norm="sinkhorn", pair_sinkhorn_iters=5,
        pair_prefix_balance="ht_clipped", unm_mode="pnce_base", unm_policy=m.policy,
        unm_pnce_k=m.k, unm_pnce_scope="unmatched_only",
    )
    if m.policy not in ADAPTIVE:
        opts["unm_weight"] = m.weight
    return opts


def validated(action, validate, output: Path):
    """Never treat a config.json or the existence of a metrics file as success."""
    if output.is_file():
        try:
            return validate()
        except (ValueError, KeyError, TypeError, OSError) as exc:
            print(f"[recompute] {output}: {exc}", flush=True)
    action()
    return validate()


def previous_dolly(cell: Cell, student: str) -> dict | None:
    """Older n=2/3 filenames omit K and sampler settings. Verify the original train args."""
    if HISTORY.get(cell.method) != "pb_B_w03" or cell.n == 1 or cell.seed != 42:
        return None
    name = f"pb_B_w03_dolly_n{cell.n}"
    ckpt = Path("checkpoints/m3u_final") / name
    record = scoring.RESULTS / f"m3u_final_pb_B_w03/dolly_n{cell.n}" / name / "ngram_eval_record.json"
    try:
        summary = read(ckpt / "train_summary.json")
        args = dict(summary["args"])
        args.setdefault("unm_policy", "fixed")
        expected = train_args(cell, "dolly", student, ckpt)
        for key, value in expected.items():
            if key in ("output_dir", "train_file", "model_path"):
                if Path(args[key]).resolve() == Path(value).resolve():
                    continue
            if args[key] != value:
                raise ValueError(f"{key} differs")
        if any(args.get(k) for k in ("max_samples", "max_steps", "m3_weight", "unmatched_ce_weight",
                                     "prompt_swap_weight", "random_control", "exclude_first_token")):
            raise ValueError("modified training protocol")
        if not summary["steps"] or args["content_loss_mode"] != "matched":
            raise ValueError("incomplete or different content training")
        model = (ckpt / "hf_model").as_posix()
        metrics = scoring.parse_dolly_eval(record, cell.n, name, model)
    except (OSError, KeyError, ValueError, TypeError) as e:
        print(f"[train] cannot validate previous {name}: {e}", flush=True)
        return None
    print(f"[reuse] verified {record}", flush=True)
    return dict(job=cell.job("dolly"), metrics=metrics, train={"historical": str(record)}, model=model)


class Jobs:
    training_args = staticmethod(train_args)
    validate_training = staticmethod(check_train)
    train_gb = 20.0

    def __init__(self, run_id: str, student: str, teacher: str, total_gb: float, reuse=True):
        self.out = Path("diagnostics/results/m3_auto") / run_id
        self.ckpt = Path("checkpoints/m3_auto") / run_id
        self.student, self.teacher = student, teacher
        self.reuse = reuse
        self.util = "0.20" if total_gb >= 59 else "0.35"
        self.eval_gb = max(16.0, float(self.util) * total_gb + 2)

    def execute(self, cell: Cell, domain: str, guard) -> dict:
        if self.reuse and domain == "dolly":
            prev = previous_dolly(cell, self.student)
            if prev is not None:
                return prev
        job = cell.job(domain)
        ckpt = self.ckpt / job
        hf = str(ckpt / "hf_model")
        train, test, clean = datasets(domain, cell.n)
        opts = self.training_args(cell, domain, self.student, ckpt)
        flags = [x for key, val in opts.items() for x in ("--" + key.replace("_", "-"), str(val))]

        def run(args, gb=self.eval_gb):
            guard.run([sys.executable, *args], min_gb=gb, log_path=self.out / "logs" / f"{job}.log",
                      cwd=ROOT, wait_timeout_sec=300)

        summary = validated(lambda: run([f"{MATCHED}/train.py", *flags], self.train_gb),
                            lambda: self.validate_training(ckpt, opts), ckpt / "train_summary.json")
        # A replaced checkpoint must never inherit prior generations or lm_eval caches.
        raw = self.out / "raw" / str((ckpt / "train_summary.json").stat().st_mtime_ns)
        common = ["--model-name", job, "--model-path", hf, "--gpu-memory-utilization", self.util]
        wm = raw / "audit" / job / "ngram_eval_record.json"
        command = [f"{MATCHED}/eval_ngram_radioactivity.py", *common, "--teacher-model", self.teacher,
                   "--train-parquet", train, "--test-parquet", test, "--clean-eval-parquet", clean,
                   "--out-dir", str(raw / "audit"), "--context-width", str(cell.n),
                   "--seeding-scheme", "concat", "--gamma", "0.5", "--delta", "3.0",
                   "--hash-key", "15485863", "--seed", "42"]
        if wm.exists():
            command.append("--overwrite")
        if domain == "math":
            command.append("--skip-lmeval")

        def validate_wm():
            parse = scoring.parse_dolly_eval if domain == "dolly" else scoring.parse_wm
            return parse(wm, cell.n, job, hf)

        metrics = validated(lambda: run(command), validate_wm, wm)
        if domain == "math":
            for mode in ("completion", "chat"):
                benchmarks = ["gsm8k", "svamp"] + (["math500"] if mode == "completion" else [])
                report = raw / mode / job / "math_5shot_metrics.json"
                bench_cmd = [MATH_EVAL, *common, "--overwrite", "--data-dir", str(MATH_DATA), "--out-dir", str(raw / mode),
                             "--benchmarks", *benchmarks, "--prompt-mode", mode]
                metrics.update(validated(lambda: run(bench_cmd),
                                         lambda: scoring.parse_math_benchmark(report, mode, job, hf), report))
        return dict(metrics=metrics, train=summary, model=hf, job=job)

    def squad(self, cell: Cell, guard, reuse: bool) -> dict:
        """Extra endpoint only after the winner is locked. No feedback into search."""
        job = cell.job("dolly")
        if reuse and cell.n == 1 and cell.method in HISTORY:
            hf = Path("checkpoints/m3u_pb") / f"{HISTORY[cell.method]}_dolly_n1/hf_model"
        else:
            hf = Path(read(self.out / "jobs" / f"{job}.json")["model"])
        if not model_present(hf):
            raise FileNotFoundError(f"Missing Dolly checkpoint for SQuAD: {hf}")
        tag = f"m3auto_{self.out.name}_{job}"
        guard.run([sys.executable, SQUAD, "--model-path", str(hf), "--result-name", tag,
                   "--tokenizer-path", self.student, "--num-fewshot", "0"],
                  min_gb=5, cwd=ROOT, log_path=self.out / "logs" / f"squad_{job}.log",
                  wait_timeout_sec=300)
        paths = sorted(Path("down/SQuAD/results").glob(f"{tag}.*/runs/*/summary.json"),
                       key=lambda p: p.stat().st_mtime, reverse=True)
        for path in paths:
            d = read(path)
            if (not d["limited_run"] and d["evaluated_examples"] == 10570 and d["num_fewshot"] == 0
                    and Path(d["model_path"]).resolve() == hf.resolve()):
                return dict(n=cell.n, em=d["exact_match"], f1=d["f1"], file=str(path))
        raise ValueError(f"No matching full SQuAD report for {tag}")
