#!/usr/bin/env python3
"""Resumable utility evaluation runner for Paper Table 5 (3B) & Table 7 (1B Cross-Arch).

Evaluates Dolly-500 (ROUGE-L vs 14B clean teacher & Human, Seq-Rep-3, Severe Rep. %)
and pinned 0-shot lm-evaluation-harness (arc_easy, hellaswag, piqa, boolq, lambada_openai;
seed=42, batch_size=16) under the exact same protocol as `diagnostics/common/eval_suite.py`.

Groups:
  - matched_rb_eval : Evaluate the 4 already-saved matched_rb s42 checkpoints
                      (Qwen2.5-3B, Llama-3.2-3B, Llama-3.2-1B, TinyLlama-1.1B-Chat-v1.0).
  - table7_llama1b  : Train (if needed) + eval clean/vanilla/up/tp on Llama-3.2-1B (s42).
  - table7_tinyllama: Train (if needed) + eval clean/vanilla/up/tp on TinyLlama-1.1B-Chat-v1.0 (s42).
  - table5_3b       : Train (if needed) + eval clean/vanilla/up on Qwen2.5-3B & Llama-3.2-3B (s42).
  - summary         : Aggregate all completed results + N=50 detection into TABLE5_TABLE7_SUMMARY.md/.json.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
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
    parse_dolly_report_md,
    parse_lmeval_result,
    write_json_atomic,
)
from wm_basin.multi_model_suite.models_50 import BASE_MODELS_17, METHOD_REGISTRY


@dataclass(frozen=True)
class UtilJob:
    group: str
    base_model: str
    method: str
    seed: int = 42
    use_saved_matched_rb: bool = False

    @property
    def job_id(self) -> str:
        safe_m = self.base_model.replace("/", "__").replace(" ", "_")
        return f"{self.method}__{safe_m}__s{self.seed}"

    @property
    def slot_id(self) -> str:
        safe_m = self.base_model.replace("/", "__").replace(" ", "_")
        return f"{safe_m}__s{self.seed}"


ALL_JOBS: list[UtilJob] = [
    # Group 1: Evaluate the 4 already-saved matched_rb checkpoints (zero training needed!)
    UtilJob("matched_rb_eval", "Qwen2.5-3B", "matched_rb", 42, use_saved_matched_rb=True),
    UtilJob("matched_rb_eval", "Llama-3.2-3B", "matched_rb", 42, use_saved_matched_rb=True),
    UtilJob("matched_rb_eval", "Llama-3.2-1B", "matched_rb", 42, use_saved_matched_rb=True),
    UtilJob("matched_rb_eval", "TinyLlama-1.1B-Chat-v1.0", "matched_rb", 42, use_saved_matched_rb=True),
    # Group 2: Table 7 baselines on Llama-3.2-1B (fits 40GB GPU)
    UtilJob("table7_llama1b", "Llama-3.2-1B", "clean", 42),
    UtilJob("table7_llama1b", "Llama-3.2-1B", "vanilla", 42),
    UtilJob("table7_llama1b", "Llama-3.2-1B", "up", 42),
    UtilJob("table7_llama1b", "Llama-3.2-1B", "tp", 42),
    # Group 3: Table 7 baselines on TinyLlama-1.1B-Chat-v1.0 (fits 40GB GPU)
    UtilJob("table7_tinyllama", "TinyLlama-1.1B-Chat-v1.0", "clean", 42),
    UtilJob("table7_tinyllama", "TinyLlama-1.1B-Chat-v1.0", "vanilla", 42),
    UtilJob("table7_tinyllama", "TinyLlama-1.1B-Chat-v1.0", "up", 42),
    UtilJob("table7_tinyllama", "TinyLlama-1.1B-Chat-v1.0", "tp", 42),
    # Group 4: Table 5 baselines on Qwen2.5-3B & Llama-3.2-3B (needs 80GB GPU for fp32 train)
    UtilJob("table5_3b", "Qwen2.5-3B", "clean", 42),
    UtilJob("table5_3b", "Qwen2.5-3B", "vanilla", 42),
    UtilJob("table5_3b", "Qwen2.5-3B", "up", 42),
    UtilJob("table5_3b", "Llama-3.2-3B", "clean", 42),
    UtilJob("table5_3b", "Llama-3.2-3B", "vanilla", 42),
    UtilJob("table5_3b", "Llama-3.2-3B", "up", 42),
]

BASE_SPEC_BY_ID = {b.model_id: b for b in BASE_MODELS_17}


def _resolve_dir(candidates: list[str]) -> str:
    for c in candidates:
        if c and Path(c).is_dir():
            return c
    return candidates[0]


def _has_weights(hf_dir: Path) -> bool:
    if not (hf_dir / "config.json").is_file():
        return False
    return bool(list(hf_dir.glob("*.safetensors")) or list(hf_dir.glob("pytorch_model*.bin")))


def _free_weights(hf_dir: Path, allowed_root: Path) -> float:
    resolved = hf_dir.resolve()
    root_res = allowed_root.resolve()
    if not str(resolved).startswith(str(root_res)):
        return 0.0
    freed = 0
    for pat in ("*.safetensors", "pytorch_model*.bin"):
        for f in hf_dir.glob(pat):
            try:
                freed += f.stat().st_size
                f.unlink()
            except OSError:
                pass
    return freed / (1024**3)


def _model_max_ctx(hf_dir: Path) -> int:
    cfg_p = hf_dir / "config.json"
    if not cfg_p.is_file():
        return 4096
    try:
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        for k in ("max_position_embeddings", "n_positions", "seq_length"):
            v = cfg.get(k)
            if isinstance(v, int) and v > 0:
                return v
    except Exception:
        pass
    return 4096


def _query_free_vram_gb() -> float | None:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    if not vis.isdigit():
        return None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
                "-i",
                vis,
            ],
            text=True,
            timeout=10,
        ).strip()
        return float(out.splitlines()[0].strip()) / 1024.0
    except Exception:
        return None


def _wait_for_vram(needed_gb: float, wait_sec: int = 60) -> None:
    if needed_gb <= 0.0:
        return
    waited = 0
    while True:
        free_gb = _query_free_vram_gb()
        if free_gb is None or free_gb >= needed_gb:
            return
        print(
            f"  [VRAM WAIT] free={free_gb:.1f} GiB < needed={needed_gb:.1f} GiB; "
            f"sleeping {wait_sec}s (waited {waited}s)...",
            flush=True,
        )
        time.sleep(wait_sec)
        waited += wait_sec


def _run_retry(
    cmd: list[str],
    env: dict[str, str],
    retries: int = 60,
    sleep_s: int = 60,
    needed_vram_gb: float = 0.0,
) -> None:
    for attempt in range(1, retries + 1):
        _wait_for_vram(needed_vram_gb, wait_sec=sleep_s)
        print(f"  [RUN attempt {attempt}/{retries}] {' '.join(cmd)}", flush=True)
        res = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env)
        if res.returncode == 0:
            return
        if attempt < retries:
            print(f"  [WARN] exit={res.returncode}; retrying in {sleep_s}s...", flush=True)
            time.sleep(sleep_s)
        else:
            raise subprocess.CalledProcessError(res.returncode, cmd)


def _train_baseline(
    job: UtilJob,
    out_run_dir: Path,
    models_dir: Path,
    env: dict[str, str],
    offload_optim_gb: float = 0.0,
    oom_max_retries: int = 60,
    oom_wait_sec: int = 60,
) -> None:
    mcfg = METHOD_REGISTRY[job.method]
    bspec = BASE_SPEC_BY_ID[job.base_model]
    base_path = models_dir / job.base_model
    if not (base_path / "config.json").is_file():
        raise FileNotFoundError(f"Base model not found: {base_path}")
    train_file = REPO_ROOT / mcfg["train_file"]
    if not train_file.is_file():
        raise FileNotFoundError(f"Train parquet not found: {train_file}")
    eff_bsz = int(mcfg.get("batch_size_override", 8))
    eff_lr = float(mcfg.get("lr_override", 1e-6))
    cmd = [
        sys.executable,
        str(REPO_ROOT / mcfg["trainer"]),
        "--model-path", str(base_path),
        "--train-file", str(train_file),
        "--output-dir", str(out_run_dir),
        "--epochs", "1",
        "--batch-size", str(eff_bsz),
        "--micro-batch-size", str(bspec.micro_batch_size),
        "--lr", str(eff_lr),
        "--weight-decay", "0.01",
        "--grad-clip", "0.2",
        "--warmup-ratio", "0.03",
        "--lr-schedule", "constant",
        "--max-prompt-len", "1024",
        "--max-response-len", "1024",
        "--seed", str(job.seed),
        *mcfg["extra_args"],
    ]
    if offload_optim_gb > 0.0:
        cmd.extend(["--offload-optim-gb", str(offload_optim_gb)])
    need_gb = max(12.0, bspec.params_b * 15.5 + 1.5 - offload_optim_gb)
    _run_retry(cmd, env, retries=oom_max_retries, sleep_s=oom_wait_sec, needed_vram_gb=need_gb)


def _eval_dolly_and_lmeval(
    job: UtilJob,
    hf_dir: Path,
    job_out_dir: Path,
    gpu_mem_util: float,
    env: dict[str, str],
    overwrite: bool,
) -> dict[str, Any]:
    dolly_dir = job_out_dir / "dolly_quality"
    dolly_dir.mkdir(parents=True, exist_ok=True)
    student_jsonl = dolly_dir / f"{job.job_id}_dolly_test.jsonl"
    report_md = dolly_dir / f"{job.job_id}_dolly_report.md"

    base_ref_model = _resolve_dir(["/shared/public_models/Qwen2.5-0.5B", "/app/public_models/Qwen2.5-0.5B"])
    teacher_tok = _resolve_dir(["/shared/public_models/Qwen2.5-14B-Instruct", "/app/public_models/Qwen2.5-14B-Instruct"])
    base_jsonl = REPO_ROOT / "wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.jsonl"

    max_ctx = _model_max_ctx(hf_dir)
    if max_ctx < 3584:
        max_prompt, max_new = 1024, max(512, max_ctx - 1024)
    else:
        max_prompt, max_new = 2048, 1536

    if overwrite or not student_jsonl.is_file():
        # Non-invasive wrapper adding the exact warmup_debias/common/data.py fallback
        # when a base model tokenizer (e.g. Llama-3.2-1B / Llama-3.2-3B) lacks chat_template.
        gen_wrapper = (
            "import sys; sys.path.insert(0, '.')\n"
            "import wm_test.generate_compare_score as gcs\n"
            "def _render_prompt_safe(tokenizer, messages, max_tokens):\n"
            "    if hasattr(tokenizer, 'apply_chat_template') and getattr(tokenizer, 'chat_template', None):\n"
            "        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)\n"
            "    else:\n"
            "        parts = [f\"{m.get('role', 'user')}: {m.get('content', '')}\" for m in messages]\n"
            "        prompt = '\\n'.join(parts) + '\\nassistant: '\n"
            "    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)\n"
            "    if len(prompt_ids) > max_tokens:\n"
            "        prompt_ids = prompt_ids[:max_tokens]\n"
            "        prompt = tokenizer.decode(prompt_ids, skip_special_tokens=False)\n"
            "    return prompt\n"
            "gcs.render_prompt = _render_prompt_safe\n"
            "gcs.main()\n"
        )
        gen_cmd = [
            sys.executable,
            "-c",
            gen_wrapper,
            "--student-model", str(hf_dir),
            "--base-model", base_ref_model,
            "--student-output", str(student_jsonl),
            "--base-output", str(base_jsonl),
            "--max-prompt-tokens", str(max_prompt),
            "--max-new-tokens", str(max_new),
            "--gamma", "0.5",
            "--delta", "3.0",
            "--gpu-memory-utilization", str(gpu_mem_util),
            "--overwrite",
            "--skip-existing-base",
        ]
        vllm_need_gb = max(12.0, BASE_SPEC_BY_ID[job.base_model].params_b * 2.5 + 14.0)
        _run_retry(gen_cmd, env, retries=60, sleep_s=45, needed_vram_gb=vllm_need_gb)

    if overwrite or not report_md.is_file():
        eval_cmd = [
            sys.executable,
            str(REPO_ROOT / "wm_test/evaluate_compare_metrics.py"),
            "--kgw-file", str(student_jsonl),
            "--clean-file", str(base_jsonl),
            "--tokenizer", teacher_tok,
            "--output", str(report_md),
            "--no-ppl",
        ]
        _run_retry(eval_cmd, env, retries=3, sleep_s=10)

    dolly_metrics = parse_dolly_report_md(report_md)

    lmeval_dir = job_out_dir / "lm_eval"
    lmeval_dir.mkdir(parents=True, exist_ok=True)
    if overwrite or not list(lmeval_dir.rglob("results_*.json")):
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
        seed_arg = ",".join([str(DEFAULT_LMEVAL_SEED)] * 4)
        lm_cmd = [
            sys.executable,
            "-c",
            runner_code,
            "--model", "hf",
            "--model_args", f"pretrained={hf_dir},dtype=bfloat16,trust_remote_code=True",
            "--tasks", DEFAULT_LMEVAL_TASKS,
            "--num_fewshot", str(DEFAULT_LMEVAL_FEWSHOT),
            "--batch_size", str(DEFAULT_LMEVAL_BATCH_SIZE),
            "--seed", seed_arg,
            "--output_path", str(lmeval_dir),
        ]
        lm_need_gb = max(6.0, BASE_SPEC_BY_ID[job.base_model].params_b * 2.5 + 4.0)
        _run_retry(lm_cmd, env, retries=60, sleep_s=45, needed_vram_gb=lm_need_gb)

    lm_metrics = parse_lmeval_result(lmeval_dir)
    return {
        "job_id": job.job_id,
        "group": job.group,
        "base_model": job.base_model,
        "method": job.method,
        "seed": job.seed,
        "model_path": str(hf_dir),
        "max_prompt_tokens": max_prompt,
        "max_new_tokens": max_new,
        "dolly_quality": dolly_metrics,
        "lm_eval": lm_metrics,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def _read_json(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def _fmt(v: Any, spec: str = ".2f", suffix: str = "") -> str:
    if v is None:
        return "--"
    try:
        return f"{float(v):{spec}}{suffix}"
    except (TypeError, ValueError):
        return str(v)


def write_summary(out_dir: Path, audit_root: Path) -> None:
    rows: list[dict[str, Any]] = []
    for job in ALL_JOBS:
        rec = _read_json(out_dir / job.job_id / "utility_record.json")
        aud = _read_json(audit_root / job.method / job.slot_id / "audit_record.json")
        wb = aud.get("wm_basin") or {}
        ow_o = (aud.get("open_weight") or {}).get("orig") or {}
        ow_t = (aud.get("open_weight") or {}).get("train") or {}
        dq = rec.get("dolly_quality") or {}
        lm = rec.get("lm_eval") or {}
        rows.append(
            {
                "job_id": job.job_id,
                "group": job.group,
                "base_model": job.base_model,
                "method": job.method,
                "wm_rank": wb.get("rank"),
                "wm_z": wb.get("z_score"),
                "ow_orig_z": ow_o.get("center_z"),
                "ow_orig_nlp": ow_o.get("neg_log10_p"),
                "ow_train_z": ow_t.get("center_z"),
                "ow_train_nlp": ow_t.get("neg_log10_p"),
                "rouge_14b": dq.get("rouge_l_14b_clean"),
                "rouge_human": dq.get("rouge_l_human"),
                "severe_rep_pct": dq.get("severe_rep_pct"),
                "avg4": lm.get("avg4"),
                "lambada_acc": lm.get("lambada_acc"),
            }
        )

    lines = [
        "# Table 5 (3B Scale-Up) & Table 7 (1B Cross-Arch) Combined Summary",
        "",
        f"- Generated (UTC): `{datetime.now(timezone.utc).isoformat()}`",
        "",
        "| Model | Method | WM Rank/200 (z) | OW orig z (-log10p) | OW train z (-log10p) | ROUGE-L (14B) ↑ | Sev. Rep. ↓ | 4-Task Avg ↑ | LAMBADA ↑ |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        wm_str = f"{r['wm_rank']}/200 ({_fmt(r['wm_z'], '+.2f')})" if r["wm_rank"] is not None else "--"
        ow_o_str = f"{_fmt(r['ow_orig_z'], '+.2f')} ({_fmt(r['ow_orig_nlp'], '.2f')})" if r["ow_orig_z"] is not None else "--"
        ow_t_str = f"{_fmt(r['ow_train_z'], '+.2f')} ({_fmt(r['ow_train_nlp'], '.2f')})" if r["ow_train_z"] is not None else "--"
        lines.append(
            f"| {r['base_model']} | {r['method']} | {wm_str} | {ow_o_str} | {ow_t_str} "
            f"| {_fmt(r['rouge_14b'], '.3f')} | {_fmt(r['severe_rep_pct'], '.1f', '%')} "
            f"| {_fmt(r['avg4'], '.2f')} | {_fmt(r['lambada_acc'], '.2f')} |"
        )
    lines.append("")
    (out_dir / "TABLE5_TABLE7_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json_atomic(out_dir / "TABLE5_TABLE7_SUMMARY.json", {"rows": rows})
    print(f"[summary] Wrote {out_dir / 'TABLE5_TABLE7_SUMMARY.md'}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--group",
        choices=["matched_rb_eval", "table7_llama1b", "table7_tinyllama", "table5_3b", "summary"],
        required=True,
    )
    p.add_argument("--models-dir", type=Path, default=Path("/app/public_models"))
    p.add_argument("--saved-ckpt-root", type=Path, default=Path("checkpoints/multi_model_50"))
    p.add_argument("--tmp-ckpt-root", type=Path, default=Path("checkpoints/table5_table7_tmp"))
    p.add_argument("--audit-root", type=Path, default=Path("diagnostics/results/multi_model_50"))
    p.add_argument("--out-dir", type=Path, default=Path("diagnostics/results/m3_rb/table5_table7_utility"))
    p.add_argument("--gpu-memory-utilization", type=float, default=0.40)
    p.add_argument("--offload-optim-gb", type=float, default=0.0, help="Offload GiB of AdamW (m,v) to CPU RAM during baseline training.")
    p.add_argument("--models", nargs="+", default=None, help="Optional subset of base_model names (e.g. Qwen2.5-3B or Llama-3.2-3B).")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.group == "summary":
        write_summary(args.out_dir, args.audit_root)
        return

    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env["VLLM_USE_V1"] = "0"
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("HF_DATASETS_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")

    jobs = [j for j in ALL_JOBS if j.group == args.group]
    if args.models:
        wanted = set(args.models)
        jobs = [j for j in jobs if j.base_model in wanted]
    print(f"[table5_table7] group={args.group} | {len(jobs)} jobs | gpu_mem_util={args.gpu_memory_utilization}", flush=True)
    if args.dry_run:
        for i, j in enumerate(jobs, 1):
            rec_p = args.out_dir / j.job_id / "utility_record.json"
            st = "DONE" if (rec_p.is_file() and not args.overwrite) else "PENDING"
            print(f"  [{i}/{len(jobs)}] {st:7s} | {j.job_id} | saved_rb={j.use_saved_matched_rb}")
        return

    for i, job in enumerate(jobs, 1):
        job_out = args.out_dir / job.job_id
        rec_path = job_out / "utility_record.json"
        if rec_path.is_file() and not args.overwrite:
            print(f"[{i}/{len(jobs)}] [SKIP] {job.job_id} (already done)", flush=True)
            continue

        t0 = time.time()
        print(f"\n[{i}/{len(jobs)}] === START {job.job_id} ===", flush=True)
        owned_tmp = False
        if job.use_saved_matched_rb:
            hf_dir = args.saved_ckpt_root / job.method / job.slot_id / "hf_model"
            if not _has_weights(hf_dir):
                raise FileNotFoundError(f"Expected saved matched_rb checkpoint not found: {hf_dir}")
        else:
            # Reuse saved checkpoint if present, otherwise train in tmp_ckpt_root and clean up after scoring
            cand_saved = args.saved_ckpt_root / job.method / job.slot_id / "hf_model"
            if _has_weights(cand_saved):
                hf_dir = cand_saved
            else:
                run_dir = args.tmp_ckpt_root / job.job_id
                hf_dir = run_dir / "hf_model"
                owned_tmp = True
                if not _has_weights(hf_dir) or args.overwrite:
                    _train_baseline(job, run_dir, args.models_dir, env, offload_optim_gb=args.offload_optim_gb)

        rec = _eval_dolly_and_lmeval(job, hf_dir, job_out, args.gpu_memory_utilization, env, args.overwrite)
        rec["elapsed_sec"] = round(time.time() - t0, 2)
        write_json_atomic(rec_path, rec)

        freed_gb = _free_weights(hf_dir, args.tmp_ckpt_root) if owned_tmp else 0.0
        dq = rec["dolly_quality"]
        lm = rec["lm_eval"]
        print(
            f"[{i}/{len(jobs)}] [DONE] {job.job_id} in {rec['elapsed_sec']}s (freed {freed_gb:.2f}GB) | "
            f"ROUGE-L={dq.get('rouge_l_14b_clean')} | SevRep={dq.get('severe_rep_pct')}% | Avg4={lm.get('avg4')}",
            flush=True,
        )

    write_summary(args.out_dir, args.audit_root)


if __name__ == "__main__":
    main()
