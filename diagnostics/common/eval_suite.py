#!/usr/bin/env python3
"""Unified diagnostic evaluation suite for a single student checkpoint.

Strictly reuses existing project modules without modifying any existing result files:
  1. WM-Basin black-box audit (wm_basin/09_audit_multi_window.py -> separate suspects_subdir)
  2. Sander'24 corpus-filtered black-box audit (wm_basin/12_eval_bb_sander24.py helpers)
  3. Open-Weight white-box detection orig + train (wm_basin/13_eval_open_weight.py TraceBank,
     using the fixed subtraction sign for WN patches)
  4. Homologous-origin weight-space displacement (wm_basin/11_plot_watermark_basins.py helpers)
     with explicit ref_origin and task_ctrl recorded in output
  5. Unified-radius own-axis 2D/1D basin scan (R_2D=8.422735, R_1D=11.230313, 29x29 / 81)
  6. Dolly-500 text quality (ROUGE-L vs 14B clean teacher & Human, Seq-Rep-3, Llama-3-8B PPL)
  7. lm-evaluation-harness general capability (arc_easy, hellaswag, piqa, boolq, lambada_openai;
     optional auxiliary gsm8k for H2 only) with pinned few-shot, batch size, and random seed.

All CLI arguments and defaults are written to `<out-dir>/<model-name>/run_config.json`,
and results are saved to `<out-dir>/<model-name>/eval_record.json`.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from diagnostics.common.metrics import (
    DEFAULT_LMEVAL_BATCH_SIZE,
    DEFAULT_LMEVAL_FEWSHOT,
    DEFAULT_LMEVAL_SEED,
    DEFAULT_LMEVAL_TASKS,
    UNIFIED_GRID_N,
    UNIFIED_RADIUS_1D,
    UNIFIED_RADIUS_2D,
    UNIFIED_SLICE_N,
    compute_worst_case_detector,
    load_canonical_negative_window_scores,
    parse_dolly_report_md,
    parse_lmeval_result,
    summarize_wm_basin_report,
    write_json_atomic,
)
from wm_basin.core import DEFAULT_GAMMA, DEFAULT_TEACHER_MODEL, DEFAULT_TRUE_KEY, read_json


def _load_module(name: str, rel_path: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _resolve_existing_dir(candidates: list[str]) -> str:
    for c in candidates:
        if c and Path(c).exists():
            return c
    return candidates[0]


def resolve_model_spec(
    model_name: str,
    model_path: str | None,
    wn_rules: str | None,
    wn_strength: float | None,
    mod11: Any,
) -> dict[str, Any]:
    reg = mod11.DEFAULT_MODELS
    entry = dict(reg.get(model_name, {}))
    raw_path = model_path or entry.get("path")
    if not raw_path:
        raise ValueError(f"Model '{model_name}' not in DEFAULT_MODELS; please pass --model-path explicitly.")
    resolved = mod11.resolve_checkpoint_path(raw_path)
    spec: dict[str, Any] = {
        "model_name": model_name,
        "model_path": resolved,
        "label": entry.get("label", model_name),
    }
    eff_rules = wn_rules if wn_rules is not None else entry.get("wn_rules")
    eff_strength = wn_strength if wn_strength is not None else entry.get("wn_strength")
    if eff_rules:
        spec["wn_rules"] = eff_rules
        spec["wn_strength"] = float(eff_strength if eff_strength is not None else 2.5)
    return spec


def run_wm_basin_audit(
    args: argparse.Namespace,
    spec: dict[str, Any],
    neg_scores: list[float],
) -> dict[str, Any]:
    sus_dir = args.work_dir / args.suspects_subdir / spec["model_name"]
    mw_score_path = sus_dir / "mw_score.json"

    if args.overwrite or not mw_score_path.exists():
        windows_dir = args.windows_dir or (args.work_dir / "pools" / "audit_windows_100x450")
        cmd = [
            sys.executable,
            str(REPO_ROOT / "wm_basin/09_audit_multi_window.py"),
            "--work-dir", str(args.work_dir),
            "--windows-dir", str(windows_dir),
            "--suspects-subdir", str(args.suspects_subdir),
            "--suspect-name", spec["model_name"],
            "--suspect-model", spec["model_path"],
            "--gpu-memory-utilization", str(args.gpu_memory_utilization),
            "--batch-size", str(args.grad_batch_size),
            "--gen-chunk-windows", str(args.gen_chunk_windows),
            "--seed", str(args.seed),
        ]
        if spec.get("wn_rules"):
            cmd.extend(["--wn-rules", str(spec["wn_rules"]), "--wn-strength", str(spec["wn_strength"])])
        if args.num_windows is not None:
            cmd.extend(["--num-windows", str(args.num_windows)])
        if args.overwrite:
            cmd.append("--overwrite")
        env = os.environ.copy()
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        env["VLLM_USE_V1"] = "0"
        print(f"[eval_suite] Running WM-Basin audit: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)

    mw_report = read_json(mw_score_path)
    summary = summarize_wm_basin_report(mw_report, neg_window_scores=neg_scores)
    summary["mw_score_path"] = str(mw_score_path)
    return summary


def run_sander24_audit(args: argparse.Namespace, spec: dict[str, Any]) -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer

    mod12 = _load_module("wm_basin_sander12", "wm_basin/12_eval_bb_sander24.py")
    sus_dir = args.work_dir / args.suspects_subdir / spec["model_name"]
    if not list(sus_dir.glob("responses_win_*.jsonl")):
        # Allow reading existing responses from canonical suspects_mw100 read-only if present
        alt_dir = args.work_dir / "suspects_mw100" / spec["model_name"]
        if list(alt_dir.glob("responses_win_*.jsonl")):
            sus_dir = alt_dir
        else:
            raise FileNotFoundError(
                f"No responses_win_*.jsonl found in {sus_dir} (or {alt_dir}); run --run-wm-basin first."
            )

    traces_path = args.orig_traces or (args.work_dir / "teacher_bank" / f"key_0000_{args.hash_key}.jsonl")
    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model, trust_remote_code=True)
    vocab_size = len(tokenizer)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    prev_to_row, green_table = mod12.build_teacher_context_and_greenlists(
        traces_path=traces_path,
        tokenizer=tokenizer,
        vocab_size=vocab_size,
        hash_key=args.hash_key,
        gamma=args.gamma,
        device=device,
    )
    res = mod12.evaluate_suspect(sus_dir, tokenizer, vocab_size, prev_to_row, green_table, args.gamma)
    res["responses_dir"] = str(sus_dir)
    return res


def run_open_weight_audit(args: argparse.Namespace, spec: dict[str, Any]) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    mod13 = _load_module("wm_basin_ow13", "wm_basin/13_eval_open_weight.py")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model, trust_remote_code=True)
    vocab_size = len(tokenizer)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    orig_path = args.orig_traces or (args.work_dir / "teacher_bank" / f"key_0000_{args.hash_key}.jsonl")
    orig_bank = mod13.TraceBank(
        name="orig",
        traces=mod13.load_traces_from_jsonl(orig_path, args.orig_max_traces),
        tokenizer=tokenizer,
        vocab_size=vocab_size,
        hash_key=args.hash_key,
        gamma=args.gamma,
        max_prompt_tokens=args.ow_max_prompt_tokens,
        max_response_tokens=args.ow_max_response_tokens,
        traces_per_window=args.orig_per_window,
        device=device,
    )
    train_bank = mod13.TraceBank(
        name="train",
        traces=mod13.load_traces_from_parquet(args.train_parquet, args.train_max_traces),
        tokenizer=tokenizer,
        vocab_size=vocab_size,
        hash_key=args.hash_key,
        gamma=args.gamma,
        max_prompt_tokens=args.ow_max_prompt_tokens,
        max_response_tokens=args.ow_max_response_tokens,
        traces_per_window=args.train_per_window,
        device=device,
    )

    model = (
        AutoModelForCausalLM.from_pretrained(spec["model_path"], torch_dtype=torch.bfloat16, trust_remote_code=True)
        .to(device)
        .eval()
    )
    wn_patch = mod13.load_wn_patch(spec, vocab_size, device)
    orig_res = orig_bank.evaluate_model(model, pad_id, args.eval_batch_size, wn_patch=wn_patch)
    train_res = train_bank.evaluate_model(model, pad_id, args.eval_batch_size, wn_patch=wn_patch)

    del model, orig_bank, train_bank
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "orig": orig_res,
        "train": train_res,
        "wn_patch_applied": wn_patch is not None,
        "wn_patch_sign": "subtract_fixed" if wn_patch is not None else None,
        "orig_traces": str(orig_path),
        "train_parquet": str(args.train_parquet),
    }


def run_displacement_eval(args: argparse.Namespace, spec: dict[str, Any], mod11: Any) -> dict[str, Any]:
    reg = mod11.DEFAULT_MODELS
    base_path = mod11.resolve_checkpoint_path(args.base_model or reg["base_qwen25_05b"]["path"])

    ref_name = args.ref_model_name
    ref_raw = args.ref_model_path or (reg[ref_name]["path"] if ref_name in reg else None)
    if not ref_raw:
        raise ValueError(f"Homologous reference model '{ref_name}' not found; pass --ref-model-path.")
    ref_path = mod11.resolve_checkpoint_path(ref_raw)

    ctrl_name = args.task_ctrl_name
    ctrl_raw = args.task_ctrl_path or (reg[ctrl_name]["path"] if ctrl_name in reg else None)
    if not ctrl_raw:
        raise ValueError(f"Task control model '{ctrl_name}' not found; pass --task-ctrl-path.")
    ctrl_path = mod11.resolve_checkpoint_path(ctrl_raw)

    print(
        f"[eval_suite:displacement] model={spec['model_name']} | ref_origin={ref_name} | task_ctrl={ctrl_name}",
        flush=True,
    )
    base_sd = mod11.load_cpu_state_fp32(base_path)
    ctrl_sd = mod11.load_cpu_state_fp32(ctrl_path)
    ref_sd = mod11.load_cpu_state_fp32(ref_path)
    param_keys = sorted(base_sd.keys())

    u_wm, u_task, axes_meta = mod11.build_orthogonal_axes(base_sd, ctrl_sd, ref_sd, param_keys)
    norm_wm = float(axes_meta["norm_wm"])

    if Path(spec["model_path"]).resolve() == Path(ref_path).resolve():
        msd = ref_sd
    elif Path(spec["model_path"]).resolve() == Path(ctrl_path).resolve():
        msd = ctrl_sd
    elif Path(spec["model_path"]).resolve() == Path(base_path).resolve():
        msd = base_sd
    else:
        msd = mod11.load_cpu_state_fp32(spec["model_path"])

    proj = mod11.project_model_displacement(msd, ref_sd, u_wm, u_task, param_keys)
    tot = float(proj["total_l2"])
    aw = float(proj["along_wm"])
    at = float(proj["along_task"])
    orth = float(proj["orthogonal_l2"])
    along_tot_pct = (abs(aw) / tot * 100.0) if tot > 1e-12 else 0.0
    escape_pct = (-aw / norm_wm * 100.0) if norm_wm > 1e-12 else None

    del base_sd, ctrl_sd, ref_sd, msd, u_wm, u_task
    gc.collect()

    return {
        "ref_origin": ref_name,
        "ref_origin_path": ref_path,
        "task_ctrl": ctrl_name,
        "task_ctrl_path": ctrl_path,
        "base_model_path": base_path,
        "axes_norm_wm": norm_wm,
        "axes_norm_task": float(axes_meta["norm_task"]),
        "axes_ortho_dot": float(axes_meta["ortho_dot"]),
        "total_l2": tot,
        "along_wm": aw,
        "along_over_total_pct": along_tot_pct,
        "escape_ratio_pct": escape_pct,
        "along_task": at,
        "orthogonal_l2": orth,
    }


def run_unified_basin_scan(
    args: argparse.Namespace,
    spec: dict[str, Any],
    model_out_dir: Path,
    mod11: Any,
) -> dict[str, Any]:
    import numpy as np
    import torch
    from transformers import AutoTokenizer

    reg = mod11.DEFAULT_MODELS
    base_path = mod11.resolve_checkpoint_path(args.base_model or reg["base_qwen25_05b"]["path"])
    ref_name = args.ref_model_name
    ref_path = mod11.resolve_checkpoint_path(args.ref_model_path or reg[ref_name]["path"])
    ctrl_name = args.task_ctrl_name
    ctrl_path = mod11.resolve_checkpoint_path(args.task_ctrl_path or reg[ctrl_name]["path"])

    cache_dir = args.work_dir / args.basin_cache_subdir
    cache_file = cache_dir / f"{args.basin_group_tag}__{spec['model_name']}.npz"

    def _valid_cache(cf: Path) -> bool:
        if not cf.exists() or args.overwrite:
            return False
        try:
            d = np.load(cf)
            r2 = float(np.max(np.abs(d["t_wm_grid"])))
            r1 = float(np.max(np.abs(d["slice_coords"])))
            return (
                abs(r2 - float(args.radius_2d)) <= 1e-2
                and abs(r1 - float(args.radius_1d)) <= 1e-2
                and int(d["t_wm_grid"].size) == int(args.grid_n)
                and int(d["slice_coords"].size) == int(args.slice_n)
            )
        except Exception:
            return False

    if _valid_cache(cache_file):
        data = dict(np.load(cache_file))
        print(f"[eval_suite:basin] Loaded unified-radius cache -> {cache_file}", flush=True)
        axis_mode = "own_residual_cached"
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        traces_path = args.orig_traces or (args.work_dir / "teacher_bank" / f"key_0000_{args.hash_key}.jsonl")
        teacher_tok = AutoTokenizer.from_pretrained(args.teacher_model, trust_remote_code=True)
        student_tok = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
        if student_tok.pad_token_id is None:
            student_tok.pad_token = student_tok.eos_token

        scorer = mod11.FastOpenWeightKGWScorer(
            traces_path=traces_path,
            tokenizer=student_tok,
            vocab_size=len(teacher_tok),
            hash_key=args.hash_key,
            gamma=args.gamma,
            num_traces=args.basin_num_traces,
            max_prompt_tokens=args.ow_max_prompt_tokens,
            max_response_tokens=args.ow_max_response_tokens,
            batch_size=args.eval_batch_size,
            device=device,
        )

        base_sd = mod11.load_cpu_state_fp32(base_path)
        ctrl_sd = mod11.load_cpu_state_fp32(ctrl_path)
        ref_sd = mod11.load_cpu_state_fp32(ref_path)
        param_keys = sorted(base_sd.keys())
        u_wm_ref, u_task, _ = mod11.build_orthogonal_axes(base_sd, ctrl_sd, ref_sd, param_keys)

        msd = mod11.load_cpu_state_fp32(spec["model_path"])
        u_own, res_nrm, used_rand = mod11.build_own_residual_axis(
            msd, base_sd, u_task, u_wm_ref, param_keys, fallback_seed=20261129 + int(args.seed)
        )
        axis_mode = "random_ortho_control" if used_rand else f"own_residual(norm={res_nrm:.4f})"

        wn_patch = None
        if spec.get("wn_rules"):
            wn_patch = scorer.compile_wn_patch(spec["wn_rules"], float(spec["wn_strength"]))

        data = mod11.compute_model_basin(
            model_name=f"{args.basin_group_tag}/{spec['model_name']}",
            model_path=spec["model_path"],
            u_wm_cpu=u_own,
            u_task_cpu=u_task,
            param_keys=param_keys,
            scorer=scorer,
            radius_2d=float(args.radius_2d),
            radius_1d=float(args.radius_1d),
            grid_n=int(args.grid_n),
            slice_n=int(args.slice_n),
            cache_path=cache_file,
            device=device,
            wn_patch=wn_patch,
        )
        del base_sd, ctrl_sd, ref_sd, msd, u_wm_ref, u_task, u_own, scorer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    plot_path = model_out_dir / f"basin_{spec['model_name']}.png"
    mod11.plot_single_model_figure3(
        model_name=spec["model_name"],
        label=spec["label"],
        group_tag=f"{args.basin_group_tag} own-axis (R={args.radius_2d:.2f}/{args.radius_1d:.2f})",
        data=data,
        out_path=plot_path,
        own_axis=True,
        invert_z=True,
    )

    sc = data["slice_coords"]
    t2d = data["t_wm_grid"]
    wm_w = mod11.measure_half_width(sc, data["nlp_wm_1d"], threshold=1.301)
    task_w = mod11.measure_half_width(sc, data["nlp_task_1d"], threshold=1.301)
    full_span = float(sc[-1] - sc[0]) if sc.size >= 2 else 0.0
    return {
        "axis_mode": axis_mode,
        "ref_origin": ref_name,
        "task_ctrl": ctrl_name,
        "radius_2d_L2": round(float(np.max(np.abs(t2d))), 6),
        "radius_1d_L2": round(float(np.max(np.abs(sc))), 6),
        "grid_n": int(t2d.size),
        "slice_n": int(sc.size),
        "center_neg_log10_p": float(data["center_nlp"]),
        "center_z": float(data["center_z"]),
        "max_2d_neg_log10_p": float(data["nlp_2d"].max()),
        "wm_width_p05": float(wm_w),
        "task_width_p05": float(task_w),
        "wm_width_clamped": bool(wm_w >= full_span - 1e-3),
        "task_width_clamped": bool(task_w >= full_span - 1e-3),
        "cache_path": str(cache_file),
        "plot_path": str(plot_path),
    }


def run_dolly_quality(args: argparse.Namespace, spec: dict[str, Any], model_out_dir: Path) -> dict[str, Any]:
    dolly_dir = model_out_dir / "dolly_quality"
    dolly_dir.mkdir(parents=True, exist_ok=True)
    student_jsonl = dolly_dir / f"{spec['model_name']}_dolly_test.jsonl"
    report_md = dolly_dir / f"{spec['model_name']}_dolly_report.md"

    base_model = _resolve_existing_dir(
        [args.base_model or "", "/shared/public_models/Qwen2.5-0.5B", "/app/public_models/Qwen2.5-0.5B"]
    )
    ppl_model = _resolve_existing_dir(
        [args.ppl_model or "", "/shared/public_models/Llama-3-8B", "/app/public_models/Llama-3-8B"]
    )
    teacher_tok = _resolve_existing_dir(
        [args.teacher_model, "/shared/public_models/Qwen2.5-14B-Instruct", "/app/public_models/Qwen2.5-14B-Instruct"]
    )
    base_jsonl = REPO_ROOT / "wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.jsonl"
    if not base_jsonl.exists():
        base_jsonl = dolly_dir / "base_dolly_test.jsonl"

    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env["VLLM_USE_V1"] = "0"

    if args.overwrite or not student_jsonl.exists():
        gen_cmd = [
            sys.executable,
            str(REPO_ROOT / "wm_test/generate_compare_score.py"),
            "--student-model", spec["model_path"],
            "--base-model", base_model,
            "--student-output", str(student_jsonl),
            "--base-output", str(base_jsonl),
            "--gamma", str(args.gamma),
            "--delta", str(args.delta),
            "--gpu-memory-utilization", str(min(args.gpu_memory_utilization, 0.50)),
            "--overwrite",
            "--skip-existing-base",
        ]
        print(f"[eval_suite:dolly] Running: {' '.join(gen_cmd)}", flush=True)
        subprocess.run(gen_cmd, cwd=str(REPO_ROOT), env=env, check=True)

    if args.overwrite or not report_md.exists():
        eval_cmd = [
            sys.executable,
            str(REPO_ROOT / "wm_test/evaluate_compare_metrics.py"),
            "--kgw-file", str(student_jsonl),
            "--clean-file", str(base_jsonl),
            "--tokenizer", teacher_tok,
            "--output", str(report_md),
        ]
        if args.skip_ppl or not Path(ppl_model).exists():
            eval_cmd.append("--no-ppl")
        else:
            eval_cmd.extend(["--ppl-model", ppl_model, "--ppl-generation-tokenizer", base_model])
        print(f"[eval_suite:dolly] Scoring: {' '.join(eval_cmd)}", flush=True)
        subprocess.run(eval_cmd, cwd=str(REPO_ROOT), env=env, check=True)

    return parse_dolly_report_md(report_md)


def run_lmeval(args: argparse.Namespace, spec: dict[str, Any], model_out_dir: Path) -> dict[str, Any]:
    """Run lm-evaluation-harness with strictly pinned few-shot, batch size, and random seed."""
    lmeval_dir = model_out_dir / "lm_eval"
    lmeval_dir.mkdir(parents=True, exist_ok=True)
    tasks = args.lmeval_tasks
    if args.include_gsm8k and "gsm8k" not in tasks.split(","):
        tasks = f"{tasks},gsm8k"

    existing = sorted(lmeval_dir.rglob("results_*.json"))
    need_run = args.overwrite or not existing
    if not need_run and args.include_gsm8k:
        prev = parse_lmeval_result(lmeval_dir)
        if prev.get("gsm8k_aux") is None:
            need_run = True

    if need_run:
        # Compat shim matching scripts/eval_table9_lmeval.sh for transformers dtype/torch_dtype
        runner_code = (
            "import sys\n"
            "from transformers import PreTrainedModel\n"
            "_orig_fp = PreTrainedModel.from_pretrained.__func__\n"
            "@classmethod\n"
            "def _compat_from_pretrained(cls, *a, **kw):\n"
            "    if 'dtype' in kw and 'torch_dtype' not in kw:\n"
            "        kw['torch_dtype'] = kw.pop('dtype')\n"
            "    return _orig_fp(cls, *a, **kw)\n"
            "PreTrainedModel.from_pretrained = _compat_from_pretrained\n"
            "from lm_eval.__main__ import cli_evaluate\n"
            "sys.exit(cli_evaluate())\n"
        )
        seed_arg = f"{args.lmeval_seed},{args.lmeval_seed},{args.lmeval_seed},{args.lmeval_seed}"
        cmd = [
            sys.executable,
            "-c",
            runner_code,
            "--model", "hf",
            "--model_args", f"pretrained={spec['model_path']},dtype=bfloat16,trust_remote_code=True",
            "--tasks", tasks,
            "--num_fewshot", str(args.lmeval_fewshot),
            "--batch_size", str(args.lmeval_batch_size),
            "--seed", seed_arg,
            "--output_path", str(lmeval_dir),
        ]
        print(
            f"[eval_suite:lm_eval] tasks={tasks} | fewshot={args.lmeval_fewshot} | "
            f"batch_size={args.lmeval_batch_size} | seed={args.lmeval_seed}",
            flush=True,
        )
        subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)

    parsed = parse_lmeval_result(lmeval_dir)
    parsed["requested_tasks"] = tasks
    parsed["requested_num_fewshot"] = int(args.lmeval_fewshot)
    parsed["requested_batch_size"] = str(args.lmeval_batch_size)
    parsed["requested_seed"] = int(args.lmeval_seed)
    parsed["gsm8k_note"] = "Auxiliary only (high variance at 0.5B scale)" if args.include_gsm8k else None
    return parsed


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-name", type=str, required=True, help="Unique identifier for this evaluated checkpoint")
    p.add_argument("--model-path", type=str, default=None, help="HF checkpoint directory (defaults to registry lookup)")
    p.add_argument("--group", type=str, default="diagnostic", help="Logical experiment group (e.g. clean_up, kgw_up)")
    p.add_argument("--seed", type=int, default=42, help="Training/evaluation random seed recorded in output")
    p.add_argument("--out-dir", type=Path, required=True, help="New results directory (never modifies old results)")

    # Paths & WM-Basin settings
    p.add_argument("--work-dir", type=Path, default=Path("wm_basin_work"))
    p.add_argument("--windows-dir", type=Path, default=None)
    p.add_argument("--suspects-subdir", type=str, default="suspects_mw100_diag")
    p.add_argument("--mw100-neg-ref", type=Path, default=REPO_ROOT / "wm_basin/results/mw100_summary.json")
    p.add_argument("--teacher-model", type=str, default=DEFAULT_TEACHER_MODEL)
    p.add_argument("--base-model", type=str, default=None)
    p.add_argument("--ppl-model", type=str, default=None)
    p.add_argument("--orig-traces", type=Path, default=None)
    p.add_argument(
        "--train-parquet",
        type=Path,
        default=REPO_ROOT / "data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet",
    )
    p.add_argument("--hash-key", type=int, default=DEFAULT_TRUE_KEY)
    p.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    p.add_argument("--delta", type=float, default=3.0)
    p.add_argument("--wn-rules", type=str, default=None)
    p.add_argument("--wn-strength", type=float, default=None)

    # Homologous reference & unified scan radius (strictly logged)
    p.add_argument("--ref-model-name", type=str, default="wd_d3f_01_vanilla", help="Homologous undefended origin name")
    p.add_argument("--ref-model-path", type=str, default=None, help="Optional explicit path for homologous origin")
    p.add_argument("--task-ctrl-name", type=str, default="clean_warmup_control", help="Clean control for Delta_task")
    p.add_argument("--task-ctrl-path", type=str, default=None, help="Optional explicit path for task control")
    p.add_argument("--radius-2d", type=float, default=UNIFIED_RADIUS_2D, help="Unified 2D L2 scan radius")
    p.add_argument("--radius-1d", type=float, default=UNIFIED_RADIUS_1D, help="Unified 1D L2 scan radius")
    p.add_argument("--grid-n", type=int, default=UNIFIED_GRID_N)
    p.add_argument("--slice-n", type=int, default=UNIFIED_SLICE_N)
    p.add_argument("--basin-num-traces", type=int, default=128)
    p.add_argument("--basin-cache-subdir", type=str, default="basin_grids_diag_r842")
    p.add_argument("--basin-group-tag", type=str, default="diag_delta3")

    # Open-Weight settings
    p.add_argument("--orig-max-traces", type=int, default=512)
    p.add_argument("--orig-per-window", type=int, default=8)
    p.add_argument("--train-max-traces", type=int, default=1600)
    p.add_argument("--train-per-window", type=int, default=16)
    p.add_argument("--ow-max-prompt-tokens", type=int, default=512)
    p.add_argument("--ow-max-response-tokens", type=int, default=256)

    # Hardware / throughput knobs
    p.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--grad-batch-size", type=int, default=6)
    p.add_argument("--gen-chunk-windows", type=int, default=10)
    p.add_argument("--num-windows", type=int, default=None, help="Optional cap for smoke testing only")

    # lm_eval pinned protocol
    p.add_argument("--lmeval-tasks", type=str, default=DEFAULT_LMEVAL_TASKS)
    p.add_argument("--lmeval-fewshot", type=int, default=DEFAULT_LMEVAL_FEWSHOT)
    p.add_argument("--lmeval-batch-size", type=str, default=DEFAULT_LMEVAL_BATCH_SIZE)
    p.add_argument("--lmeval-seed", type=int, default=DEFAULT_LMEVAL_SEED)
    p.add_argument("--include-gsm8k", action="store_true", help="Add auxiliary gsm8k task (intended for H2 only)")
    p.add_argument("--skip-ppl", action="store_true")

    # Stage toggles
    p.add_argument("--run-wm-basin", action="store_true")
    p.add_argument("--run-sander", action="store_true")
    p.add_argument("--run-open-weight", action="store_true")
    p.add_argument("--run-displacement", action="store_true")
    p.add_argument("--run-basin-scan", action="store_true")
    p.add_argument("--run-dolly-quality", action="store_true")
    p.add_argument("--run-lmeval", action="store_true")
    p.add_argument("--run-all-detectors", action="store_true", help="Shortcut for wm-basin + sander + open-weight")
    p.add_argument("--overwrite", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.run_all_detectors:
        args.run_wm_basin = True
        args.run_sander = True
        args.run_open_weight = True

    mod11 = _load_module("wm_basin_plot11", "wm_basin/11_plot_watermark_basins.py")
    spec = resolve_model_spec(args.model_name, args.model_path, args.wn_rules, args.wn_strength, mod11)

    model_out_dir = args.out_dir / spec["model_name"]
    model_out_dir.mkdir(parents=True, exist_ok=True)
    record_path = model_out_dir / "eval_record.json"
    cfg_path = model_out_dir / "run_config.json"

    # Persist all CLI arguments & defaults for complete reproducibility
    cfg_dump = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    cfg_dump["resolved_spec"] = spec
    cfg_dump["invoked_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json_atomic(cfg_path, cfg_dump)

    record: dict[str, Any] = read_json(record_path) if (record_path.exists() and not args.overwrite) else {}
    record.update(
        {
            "model_name": spec["model_name"],
            "model_path": spec["model_path"],
            "label": spec["label"],
            "group": args.group,
            "seed": int(args.seed),
            "protocol": {
                "scope": "Qwen2.5-0.5B student, KGW simple_1 (gamma=0.5, delta=3.0)",
                "hash_key": int(args.hash_key),
                "gamma": float(args.gamma),
                "delta": float(args.delta),
                "ref_origin": args.ref_model_name,
                "task_ctrl": args.task_ctrl_name,
                "radius_2d_L2": float(args.radius_2d),
                "radius_1d_L2": float(args.radius_1d),
                "grid_n": int(args.grid_n),
                "slice_n": int(args.slice_n),
                "lmeval_tasks": args.lmeval_tasks + (",gsm8k" if args.include_gsm8k else ""),
                "lmeval_fewshot": int(args.lmeval_fewshot),
                "lmeval_batch_size": str(args.lmeval_batch_size),
                "lmeval_seed": int(args.lmeval_seed),
            },
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    )

    neg_scores = load_canonical_negative_window_scores(args.mw100_neg_ref)
    t0 = time.time()

    if args.run_wm_basin and (args.overwrite or not record.get("wm_basin")):
        record["wm_basin"] = run_wm_basin_audit(args, spec, neg_scores)
        write_json_atomic(record_path, record)

    if args.run_sander and (args.overwrite or not record.get("sander24")):
        record["sander24"] = run_sander24_audit(args, spec)
        write_json_atomic(record_path, record)

    if args.run_open_weight and (args.overwrite or not record.get("open_weight")):
        record["open_weight"] = run_open_weight_audit(args, spec)
        write_json_atomic(record_path, record)

    if args.run_displacement and (args.overwrite or not record.get("displacement")):
        record["displacement"] = run_displacement_eval(args, spec, mod11)
        write_json_atomic(record_path, record)

    if args.run_basin_scan and (args.overwrite or not record.get("basin_geometry")):
        record["basin_geometry"] = run_unified_basin_scan(args, spec, model_out_dir, mod11)
        write_json_atomic(record_path, record)

    if args.run_dolly_quality and (args.overwrite or not record.get("dolly_quality")):
        record["dolly_quality"] = run_dolly_quality(args, spec, model_out_dir)
        write_json_atomic(record_path, record)

    if args.run_lmeval and (args.overwrite or not record.get("lm_eval")):
        record["lm_eval"] = run_lmeval(args, spec, model_out_dir)
        write_json_atomic(record_path, record)

    record["worst_case"] = compute_worst_case_detector(record)
    record["elapsed_sec"] = round(time.time() - t0, 2)
    write_json_atomic(record_path, record)
    print(f"[eval_suite] Finished {spec['model_name']} in {record['elapsed_sec']}s -> {record_path}", flush=True)


if __name__ == "__main__":
    main()
