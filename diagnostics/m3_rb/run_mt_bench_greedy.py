#!/usr/bin/env python3
"""Run down/MT-Bench/run_mt_bench.py with Qwen3-32B greedy-decoding lock.

Applies the same generation_config greedy-lock workaround used in
scripts/eval_table9_mtbench.sh without modifying down/MT-Bench/run_mt_bench.py
or down/generation_utils.py, preserving exact cache/protocol hashes.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
MT_BENCH_SCRIPT = ROOT / "down" / "MT-Bench" / "run_mt_bench.py"


def lock_greedy_generation_config(model) -> None:
    """Prevent transformers 4.51 from overriding do_sample=False with checkpoint defaults."""
    gc_cfg = getattr(model, "generation_config", None)
    if gc_cfg is not None:
        gc_cfg.do_sample = False
        gc_cfg.temperature = 1.0
        gc_cfg.top_p = 1.0
        gc_cfg.top_k = 0
        if hasattr(gc_cfg, "min_p"):
            gc_cfg.min_p = None


def wrap_judge_generator(factory):
    """Wrap mt.judge_generator so _load() locks greedy decoding on the loaded model."""
    def _wrapped():
        gen = factory()
        orig_load = gen._load

        def _patched_load():
            orig_load()
            lock_greedy_generation_config(gen._model)

        gen._load = _patched_load
        return gen

    return _wrapped


def load_mt_bench_module():
    spec = importlib.util.spec_from_file_location("run_mt_bench_mod", MT_BENCH_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv=None) -> int:
    mt = load_mt_bench_module()
    mt.judge_generator = wrap_judge_generator(mt.judge_generator)
    return int(mt.main(argv))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as error:
        print(f"[FAILED] {type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(1)
