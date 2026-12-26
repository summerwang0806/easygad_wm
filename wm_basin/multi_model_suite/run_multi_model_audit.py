#!/usr/bin/env python3
"""50-Model Cross-Architecture Full-Parameter SFT Black-Box Audit Orchestrator.

Zero-pseudoreplication protocol aligned with Chang et al. (2026, arXiv:2610.37266):
  - Each independent student model (distinct base checkpoint x seed) is trained under
    the unified pure-PyTorch fp32 global-token-mean SFT stack (bsz=8, lr=1e-6, 1 epoch).
  - Generates 2,000 black-box responses (500 held-out prompts x 4 samples, KGW OFF)
    in an isolated subprocess (prevents vLLM CUDA/IPC leaks across long 50-model runs
    and clamps max_model_len <= model max_position_embeddings for TinyLlama / Pythia).
  - Extracts ONE projected probe gradient and scores it against the existing 200-key
    reference bank + PCA task subspace (zero key-bank reconstruction!).
  - Evaluates Sander et al. (NeurIPS 2024) corpus-filtered deduplicated KGW z-score
    on the EXACT same 2,000 responses (zero extra generation).
  - Atomically writes `audit_record.json` and optionally deletes large `.safetensors`/`.bin`
    weights immediately after both scores succeed (prevents 800 GB+ disk exhaustion).
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wm_basin.multi_model_suite.models_50 import (
    METHOD_REGISTRY,
    StudentSlot,
    filter_roster,
)


def _load_module(name: str, rel_path: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_max_position_embeddings(model_dir: Path, default: int = 2048) -> int:
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        return default
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        for key in ("max_position_embeddings", "n_positions", "seq_length"):
            val = cfg.get(key)
            if isinstance(val, int) and val > 0:
                return val
    except Exception:
        pass
    return default


def resolve_test_pool(work_dir: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(f"Explicit --test-pool not found: {explicit}")
        return explicit
    for cand in (
        work_dir / "pools" / "X_test_ext.jsonl",
        work_dir / "pools" / "X_test.jsonl",
    ):
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"Neither X_test_ext.jsonl nor X_test.jsonl found under {work_dir / 'pools'}"
    )


def _worker_wm_basin_one(args: argparse.Namespace) -> None:
    """Isolated subprocess worker: vLLM sampling + frozen-probe gradient + 200-key score."""
    import numpy as np
    import torch
    from vllm import LLM, SamplingParams
    from wm_basin.core import (
        BlockRademacherProjector,
        DEFAULT_MAX_RESPONSE_TOKENS,
        DEFAULT_MIN_RESPONSE_TOKENS,
        DEFAULT_PROJ_DIM,
        DEFAULT_PROJ_SEED,
        TaskSubspace,
        cosine_similarities,
        rank_test,
        read_json,
        read_jsonl,
        render_prompt_with_fallback,
        write_jsonl,
    )

    model_dir = Path(args.worker_model_path)
    out_dir = Path(args.worker_out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    responses_path = out_dir / "responses.jsonl"
    grad_path = out_dir / "grad.npy"
    score_path = out_dir / "wm_basin_score.json"

    max_pos = read_max_position_embeddings(model_dir, default=2048)
    max_new = int(args.max_new_tokens)
    max_model_len = min(2048, max_pos)
    max_prompt = max(256, min(int(args.max_prompt_tokens), max_model_len - max_new))
    max_model_len = max_prompt + max_new

    # 1. Sample 500 x 4 = 2,000 black-box responses (KGW OFF)
    if args.overwrite or not responses_path.exists():
        rows = read_jsonl(Path(args.worker_test_pool))
        print(
            f"[worker:vllm] model={model_dir} | max_pos={max_pos} -> max_model_len={max_model_len} "
            f"(prompt={max_prompt}, new={max_new}) | gpu_util={args.gpu_memory_utilization}",
            flush=True,
        )
        t0 = time.time()
        llm = LLM(
            model=str(model_dir),
            gpu_memory_utilization=float(args.gpu_memory_utilization),
            max_model_len=max_model_len,
            dtype="bfloat16",
            trust_remote_code=True,
        )
        tokenizer = llm.get_tokenizer()
        base_prompts = [render_prompt_with_fallback(tokenizer, r["messages"], max_prompt) for r in rows]

        all_prompts: list[str] = []
        all_params: list[SamplingParams] = []
        all_meta: list[tuple[dict, int]] = []
        for sample_idx in range(int(args.num_samples_per_prompt)):
            for r, prompt in zip(rows, base_prompts):
                all_prompts.append(prompt)
                all_params.append(
                    SamplingParams(
                        n=1,
                        temperature=float(args.temperature),
                        top_p=float(args.top_p),
                        max_tokens=max_new,
                        repetition_penalty=1.0,
                        seed=int(args.worker_seed) + sample_idx * 100_003 + int(r["prompt_idx"]),
                        skip_special_tokens=True,
                    )
                )
                all_meta.append((r, sample_idx))

        outputs = llm.generate(all_prompts, sampling_params=all_params, use_tqdm=True)
        saved = []
        for (r, sample_idx), req in zip(all_meta, outputs):
            saved.append(
                {
                    "id": f"{r['id']}__s{sample_idx}",
                    "prompt_idx": r["prompt_idx"],
                    "sample_idx": sample_idx,
                    "messages": r["messages"],
                    "response": req.outputs[0].text,
                    "num_tokens": len(req.outputs[0].token_ids),
                    "suspect_name": args.worker_slot_name,
                    "kgw_enabled_during_generation": False,
                }
            )
        write_jsonl(responses_path, saved)
        print(f"[worker:vllm] Sampled {len(saved)} responses in {time.time() - t0:.1f}s", flush=True)

        if hasattr(llm, "llm_engine") and hasattr(llm.llm_engine, "engine_core"):
            try:
                llm.llm_engine.engine_core.shutdown()
            except Exception:
                pass
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 2. Extract ONE projected gradient via frozen probe
    grad_meta_path = out_dir / "grad.meta.json"
    if args.overwrite or not grad_path.exists() or not grad_meta_path.exists():
        extract_mod = _load_module("wm_basin_extract_grads", "wm_basin/04_extract_grads.py")
        proj_meta_path = args.work_dir / "grads" / "projector_meta.json"
        if proj_meta_path.exists():
            pm = read_json(proj_meta_path)
            proj_dim = int(pm["proj_dim"])
            proj_seed = int(pm["proj_seed"])
            block_size = int(pm["block_size"])
            weighting = pm["weighting"]
            max_resp = int(pm["max_response_tokens"])
            min_resp = int(pm["min_response_tokens"])
        else:
            proj_dim, proj_seed, block_size = DEFAULT_PROJ_DIM, DEFAULT_PROJ_SEED, 65536
            weighting = "token"
            max_resp, min_resp = DEFAULT_MAX_RESPONSE_TOKENS, DEFAULT_MIN_RESPONSE_TOKENS

        probe_model, probe_tok, lora_params, _ = extract_mod.load_frozen_probe(args.work_dir)
        projector = BlockRademacherProjector(proj_dim=proj_dim, seed=proj_seed, block_size=block_size)
        rows = read_jsonl(responses_path)

        t0 = time.time()
        collapsed_empty = False
        try:
            vec, stats = extract_mod.extract_projected_gradient(
                model=probe_model,
                tokenizer=probe_tok,
                lora_params=lora_params,
                rows=rows,
                projector=projector,
                max_prompt_tokens=2048,
                max_response_tokens=max_resp,
                min_response_tokens=min_resp,
                max_samples=None,
                batch_size=int(args.grad_batch_size),
                weighting=weighting,
                show_progress=True,
                desc=f"grad:{args.worker_slot_name}",
            )
        except RuntimeError as e:
            if "No valid responses remained" not in str(e):
                raise
            print(
                f"[worker:grad] WARN: 0 responses >= {min_resp} tokens for {args.worker_slot_name}; "
                "retrying with min_response_tokens=1...",
                flush=True,
            )
            try:
                vec, stats = extract_mod.extract_projected_gradient(
                    model=probe_model,
                    tokenizer=probe_tok,
                    lora_params=lora_params,
                    rows=rows,
                    projector=projector,
                    max_prompt_tokens=2048,
                    max_response_tokens=max_resp,
                    min_response_tokens=1,
                    max_samples=None,
                    batch_size=int(args.grad_batch_size),
                    weighting=weighting,
                    show_progress=True,
                    desc=f"grad:{args.worker_slot_name}(min1)",
                )
            except RuntimeError as e2:
                if "No valid responses remained" not in str(e2):
                    raise
                print(
                    f"[worker:grad] WARN: Model {args.worker_slot_name} collapsed to 0 non-empty tokens; "
                    "recording neutral collapsed WM-Basin score.",
                    flush=True,
                )
                collapsed_empty = True
                vec = np.zeros(proj_dim, dtype=np.float32)
                stats = {
                    "num_used_samples": 0,
                    "total_scored_tokens": 0,
                    "collapsed_empty": True,
                }
        np.save(grad_path, vec)
        write_json_atomic(grad_meta_path, stats)
        print(
            f"[worker:grad] used={stats['num_used_samples']} tokens={stats['total_scored_tokens']:,} "
            f"in {time.time() - t0:.1f}s (collapsed_empty={collapsed_empty})",
            flush=True,
        )
        del probe_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 3. Score against existing 200-key bank + PCA task subspace
    subspace = TaskSubspace.load(args.work_dir / "pca" / "task_subspace.npz")
    keys_info = read_json(args.work_dir / "keys.json")
    bank_dir = args.work_dir / "grads" / "bank"

    bank_vecs = []
    bank_keys = []
    for idx, hk in enumerate(keys_info["keys"]):
        fp = bank_dir / f"key_{idx:04d}_{hk}.npy"
        if fp.exists():
            bank_vecs.append(np.load(fp).astype(np.float64))
            bank_keys.append(int(hk))
    if len(bank_vecs) < 2:
        raise RuntimeError(f"Need >= 2 bank gradients in {bank_dir}, found {len(bank_vecs)}")
    if bank_keys[0] != int(keys_info["true_key"]):
        raise RuntimeError("Claimed true key (index 0) gradient is missing from bank!")

    grad_stats = read_json(grad_meta_path) if grad_meta_path.exists() else {}
    is_collapsed_empty = bool(grad_stats.get("collapsed_empty", False)) or int(
        grad_stats.get("total_scored_tokens", 0)
    ) == 0

    if is_collapsed_empty:
        num_keys = len(bank_keys)
        neutral_rank = num_keys // 2
        res = {
            "rank": neutral_rank,
            "num_keys": num_keys,
            "p_rank": float(neutral_rank / num_keys),
            "z_score": 0.0,
            "claimed_score": 0.0,
        }
        raw_res = dict(res)
    else:
        bank_mat = np.stack(bank_vecs, axis=0)
        sus_vec = np.load(grad_path).astype(np.float64)
        raw_res = rank_test(cosine_similarities(sus_vec, bank_mat), claimed_idx=0)
        bank_res = subspace.project_out(bank_mat)
        sus_res = subspace.project_out(sus_vec)
        scores = cosine_similarities(sus_res, bank_res)
        res = rank_test(scores, claimed_idx=0)

    report = {
        "suspect_name": args.worker_slot_name,
        "true_key": bank_keys[0],
        "pca_q": int(subspace.q),
        "rank": int(res["rank"]),
        "num_keys": int(res["num_keys"]),
        "p_rank": float(res["p_rank"]),
        "z_score": float(res["z_score"]),
        "claimed_score": float(res["claimed_score"]),
        "flagged_at_10pct": bool(res["p_rank"] <= 0.10),
        "flagged_at_5pct": bool(res["p_rank"] <= 0.05),
        "flagged_at_1pct": bool(res["p_rank"] <= 0.01),
        "raw_no_pca": raw_res,
        "total_scored_tokens": int(grad_stats.get("total_scored_tokens", 0)),
        "num_used_samples": int(grad_stats.get("num_used_samples", 0)),
        "collapsed_empty": is_collapsed_empty,
    }
    write_json_atomic(score_path, report)
    print(
        f"[worker:wm_basin] {args.worker_slot_name} -> rank={report['rank']}/{report['num_keys']} | "
        f"p={report['p_rank']:.4f} | z={report['z_score']:+.2f} | S(k*)={report['claimed_score']:+.5f}",
        flush=True,
    )


def score_sander24_single_file(
    responses_path: Path,
    tokenizer: Any,
    vocab_size: int,
    prev_to_row: dict[int, int],
    green_table: Any,
    gamma: float,
    mod12: Any,
) -> dict[str, Any]:
    """Exact Sander et al. (NeurIPS 2024) corpus-filtered + deduplicated score on one model."""
    from wm_basin.core import read_jsonl, render_prompt_with_fallback

    rows = read_jsonl(responses_path)
    seen: set[tuple[int, int]] = set()
    green = 0
    total = 0

    for r in rows:
        resp = r.get("response") or ""
        if not resp:
            continue
        msgs = r.get("messages")
        prompt_prevs: set[int] = set()
        if msgs:
            prompt_text = render_prompt_with_fallback(tokenizer, msgs)
            prompt_prevs = set(tokenizer.encode(prompt_text, add_special_tokens=False))

        resp_ids = tokenizer.encode(resp, add_special_tokens=False)
        if len(resp_ids) < 2:
            continue
        for t in range(1, len(resp_ids)):
            prev_tid = resp_ids[t - 1]
            curr_tid = resp_ids[t]
            if curr_tid < 0 or curr_tid >= vocab_size:
                continue
            row_idx = prev_to_row.get(prev_tid)
            if row_idx is None or prev_tid in prompt_prevs:
                continue
            pair = (prev_tid, curr_tid)
            if pair not in seen:
                seen.add(pair)
                total += 1
                if bool(green_table[row_idx, curr_tid]):
                    green += 1

    z = (green - gamma * total) / math.sqrt(gamma * (1.0 - gamma) * total) if total > 0 else 0.0
    return {
        "green": int(green),
        "total": int(total),
        "z_score": round(float(z), 4),
        "neg_log10_p": round(float(mod12.neg_log10_p_from_z(z)), 4),
        "flagged_at_10pct": bool(z >= mod12.Z_THRESHOLDS["10%"]),
        "flagged_at_5pct": bool(z >= mod12.Z_THRESHOLDS["5%"]),
        "flagged_at_1pct": bool(z >= mod12.Z_THRESHOLDS["1%"]),
        "flagged_at_01pct": bool(z >= mod12.Z_THRESHOLDS["0.1%"]),
    }


def cleanup_checkpoint_weights(hf_dir: Path, allowed_root: Path | None = None) -> int:
    """Remove only large weight shards under an owned hf_model directory."""
    if allowed_root is not None:
        resolved_dir = hf_dir.resolve()
        resolved_root = allowed_root.resolve()
        try:
            resolved_dir.relative_to(resolved_root)
        except ValueError as exc:
            raise RuntimeError(
                f"SAFETY ABORT: refusing to delete weights outside {resolved_root}: {resolved_dir}"
            ) from exc
    removed_bytes = 0
    for pattern in ("*.safetensors", "*.bin", "*.pt"):
        for f in hf_dir.glob(pattern):
            try:
                removed_bytes += f.stat().st_size
                f.unlink()
            except OSError:
                pass
    return removed_bytes


def has_model_weights(hf_dir: Path) -> bool:
    return (hf_dir / "config.json").exists() and bool(
        list(hf_dir.glob("*.safetensors")) + list(hf_dir.glob("*.bin"))
    )


def record_is_complete(record_path: Path) -> bool:
    if not record_path.exists():
        return False
    try:
        rec = json.loads(record_path.read_text(encoding="utf-8"))
        ow = rec.get("open_weight")
        return (
            isinstance(rec.get("wm_basin"), dict)
            and isinstance(rec.get("sander24"), dict)
            and isinstance(ow, dict)
            and isinstance(ow.get("orig"), dict)
            and isinstance(ow.get("train"), dict)
        )
    except Exception:
        return False


_OOM_PATTERNS = (
    "cuda out of memory",
    "outofmemoryerror",
    "error in memory profiling",
    "free memory on device",
    "cublas_status_alloc_failed",
    "cuda error: out of memory",
)


def get_free_vram_gb() -> float | None:
    """Query free GPU VRAM (GiB) via nvidia-smi without initializing CUDA in parent."""
    import subprocess

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    gpu_idx = cvd.split(",")[0].strip() if cvd else "0"
    if not gpu_idx.isdigit():
        return None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
                "-i",
                gpu_idx,
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        ).strip()
        if out:
            return float(out.splitlines()[0].strip()) / 1024.0
    except Exception:
        return None
    return None


def wait_for_vram(min_gb: float, poll_sec: int = 60, enabled: bool = True) -> None:
    """Politely wait until the assigned GPU has at least `min_gb` GiB free."""
    if not enabled or min_gb <= 0:
        return
    waited = 0
    while True:
        free_gb = get_free_vram_gb()
        if free_gb is None or free_gb >= min_gb:
            if waited > 0 and free_gb is not None:
                print(
                    f"  [VRAM-READY] Free VRAM recovered to {free_gb:.1f} GiB >= {min_gb:.1f} GiB "
                    f"(waited {waited}s); resuming.",
                    flush=True,
                )
            return
        print(
            f"  [VRAM-WAIT] Need ~{min_gb:.1f} GiB, currently free={free_gb:.1f} GiB "
            f"(waited {waited}s); sleeping {poll_sec}s...",
            flush=True,
        )
        time.sleep(poll_sec)
        waited += poll_sec


def run_with_oom_retry(
    cmd: list[str],
    cwd: str,
    needed_vram_gb: float,
    max_retries: int = 60,
    wait_sec: int = 90,
    vram_wait_enabled: bool = True,
) -> None:
    """Run a GPU subprocess with pre-flight VRAM wait and automatic OOM retry."""
    import subprocess
    from collections import deque

    for attempt in range(max_retries + 1):
        wait_for_vram(needed_vram_gb, poll_sec=min(60, max(15, wait_sec // 2)), enabled=vram_wait_enabled)
        tail: deque[str] = deque(maxlen=120)
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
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
            return
        tail_text = "".join(tail).lower()
        is_oom = any(pat in tail_text for pat in _OOM_PATTERNS)
        if is_oom and attempt < max_retries:
            free_gb = get_free_vram_gb()
            free_str = f"{free_gb:.1f} GiB" if free_gb is not None else "unknown"
            print(
                f"  [OOM-RETRY {attempt + 1}/{max_retries}] Detected GPU memory contention "
                f"(free={free_str}, need~{needed_vram_gb:.1f} GiB). Sleeping {wait_sec}s before retry...",
                flush=True,
            )
            time.sleep(wait_sec)
            continue
        raise subprocess.CalledProcessError(ret, cmd)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--methods",
        nargs="+",
        default=["vanilla", "matched"],
        choices=sorted(METHOD_REGISTRY.keys()),
        help="Methods to run across the selected student slots.",
    )
    p.add_argument(
        "--wave",
        type=str,
        default="wave1",
        help="Wave filter: wave1 (17 models) | wave2 (17) | wave3 (16) | wave1,wave2 | all (50).",
    )
    p.add_argument(
        "--vram-tier",
        choices=["40g", "80g", "all"],
        default="all",
        help="40g (11 bases <=1.7B), 80g (6 bases 2.6B-3.2B), or all (17 bases).",
    )
    p.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional subset of base model_ids (e.g. Qwen3-0.6B Llama-3.2-1B-Instruct) for a fast pilot.",
    )
    p.add_argument("--shard-id", type=int, default=0, help="0-indexed shard ID for multi-GPU splitting.")
    p.add_argument("--num-shards", type=int, default=1, help="Total number of parallel shards.")

    p.add_argument("--models-dir", type=Path, default=Path("/app/public_models"))
    p.add_argument("--work-dir", type=Path, default=Path("wm_basin_work"))
    p.add_argument("--test-pool", type=Path, default=None, help="Defaults to X_test_ext.jsonl (fallback X_test.jsonl).")
    p.add_argument("--ckpt-root", type=Path, default=Path("checkpoints/multi_model_50"))
    p.add_argument("--out-dir", type=Path, default=Path("diagnostics/results/multi_model_50"))
    p.add_argument("--teacher-model", type=str, default="/app/public_models/Qwen2.5-14B-Instruct")
    p.add_argument("--hash-key", type=int, default=15_485_863)
    p.add_argument("--gamma", type=float, default=0.5)

    # Unified training hyperparameters (strictly matched to unified 0.5B SFT)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=0.2)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--lr-schedule", choices=["constant", "cosine"], default="constant")
    p.add_argument("--max-samples", type=int, default=None, help="Optional cap for smoke testing only.")
    p.add_argument("--max-steps", type=int, default=None, help="Optional cap for smoke testing only.")

    # Black-box generation & gradient extraction settings
    p.add_argument("--num-samples-per-prompt", type=int, default=4)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-prompt-tokens", type=int, default=1536)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--gpu-memory-utilization", type=float, default=None, help="Override per-model vLLM GPU util.")
    p.add_argument("--grad-batch-size", type=int, default=4)

    p.add_argument("--keep-ckpt", action="store_true", help="Keep trained .safetensors weights after audit (uses ~4-6GB/model).")
    p.add_argument(
        "--keep-ckpt-models",
        nargs="+",
        default=None,
        help="Keep seed=42 .safetensors weights ONLY for these base model_ids (e.g. Qwen2.5-3B Llama-3.2-3B) while freeing all other checkpoints.",
    )
    p.add_argument("--overwrite", action="store_true", help="Re-train and re-score even if audit_record.json exists.")
    p.add_argument("--dry-run", action="store_true", help="Print exact job plan without executing.")
    p.add_argument("--oom-max-retries", type=int, default=60, help="Auto-retry count on GPU OOM / vLLM memory contention (default: 60).")
    p.add_argument("--oom-wait-sec", type=int, default=90, help="Seconds to sleep before retrying after an OOM (default: 90).")
    p.add_argument("--no-vram-wait", action="store_true", help="Disable pre-flight free-VRAM waiting before launching subprocesses.")

    # Internal isolated-subprocess worker flags
    p.add_argument("--worker-wm-basin", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--worker-model-path", type=str, default=None, help=argparse.SUPPRESS)
    p.add_argument("--worker-out-dir", type=str, default=None, help=argparse.SUPPRESS)
    p.add_argument("--worker-test-pool", type=str, default=None, help=argparse.SUPPRESS)
    p.add_argument("--worker-slot-name", type=str, default=None, help=argparse.SUPPRESS)
    p.add_argument("--worker-seed", type=int, default=42, help=argparse.SUPPRESS)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Enforce offline mode & vLLM V0 stability for all child subprocesses
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ["VLLM_USE_V1"] = "0"
    if os.environ.get("HF_OFFLINE", "1") == "1":
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    if args.worker_wm_basin:
        _worker_wm_basin_one(args)
        return

    import subprocess

    slots = filter_roster(
        wave=args.wave,
        vram_tier=args.vram_tier,
        shard_id=args.shard_id,
        num_shards=args.num_shards,
    )
    if args.models:
        wanted = set(args.models)
        slots = [s for s in slots if s.base.model_id in wanted]

    def _slots_for_method(method_name: str) -> list[StudentSlot]:
        if METHOD_REGISTRY[method_name].get("unique_bases_only"):
            seen_bases: set[str] = set()
            uniq: list[StudentSlot] = []
            for s in slots:
                if s.base.model_id not in seen_bases:
                    seen_bases.add(s.base.model_id)
                    uniq.append(s)
            return uniq
        return slots

    direct_methods = [m for m in args.methods if not METHOD_REGISTRY[m].get("posthoc_of")]
    posthoc_methods = [m for m in args.methods if METHOD_REGISTRY[m].get("posthoc_of")]

    # Build ordered job list: direct methods by (method, slot), then posthoc methods grouped by slot
    # so multiple post-hoc baselines (e.g. prune10/prune20/npo) share ONE temporary vanilla checkpoint per slot!
    jobs: list[tuple[str, StudentSlot]] = []
    for m in direct_methods:
        for s in _slots_for_method(m):
            jobs.append((m, s))
    for s in slots:
        for m in posthoc_methods:
            jobs.append((m, s))

    print("=" * 84, flush=True)
    print(
        f"[50M Audit] methods={args.methods} | wave={args.wave} | tier={args.vram_tier} | "
        f"shard={args.shard_id}/{args.num_shards} | total_jobs={len(jobs)}",
        flush=True,
    )
    if posthoc_methods:
        print(f"  posthoc_shared_vanilla={posthoc_methods} (trains vanilla ONCE per slot)", flush=True)
    print(f"  cleanup_ckpt={not args.keep_ckpt} | out_dir={args.out_dir}", flush=True)
    print("=" * 84, flush=True)

    if args.dry_run:
        for i, (m, s) in enumerate(jobs, 1):
            rec = args.out_dir / m / s.slot_id / "audit_record.json"
            status = "DONE" if (record_is_complete(rec) and not args.overwrite) else "PENDING"
            tag = " [POSTHOC]" if METHOD_REGISTRY[m].get("posthoc_of") else (
                " [NO-TRAIN]" if METHOD_REGISTRY[m].get("no_train") else ""
            )
            print(
                f"  [{i:3d}/{len(jobs)}] {status:7s} | method={m:13s} | {s.wave} | "
                f"{s.base.vram_tier:3s} | mbs={s.base.micro_batch_size} | {s.slot_id}{tag}",
                flush=True,
            )
        return

    test_pool = resolve_test_pool(args.work_dir, args.test_pool)
    print(f"[50M Audit] Using test pool: {test_pool}", flush=True)

    # Lazily initialize Sander '24 greenlist table ONCE only if at least one job is pending
    sander_ctx: dict[str, Any] | None = None

    def get_sander_ctx() -> dict[str, Any]:
        nonlocal sander_ctx
        if sander_ctx is not None:
            return sander_ctx
        import torch
        from transformers import AutoTokenizer

        mod12 = _load_module("wm_basin_sander12", "wm_basin/12_eval_bb_sander24.py")
        traces_path = args.work_dir / "teacher_bank" / f"key_0000_{args.hash_key}.jsonl"
        tok = AutoTokenizer.from_pretrained(args.teacher_model, local_files_only=True, trust_remote_code=True)
        vocab_size = len(tok)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        prev_to_row, green_table = mod12.build_teacher_context_and_greenlists(
            traces_path=traces_path,
            tokenizer=tok,
            vocab_size=vocab_size,
            hash_key=args.hash_key,
            gamma=args.gamma,
            device=device,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        sander_ctx = {
            "mod12": mod12,
            "tokenizer": tok,
            "vocab_size": vocab_size,
            "prev_to_row": prev_to_row,
            "green_table": green_table,
        }
        return sander_ctx

    def run_sft_train(
        mcfg: dict[str, Any],
        base_path: Path,
        slot: StudentSlot,
        out_run_dir: Path,
    ) -> None:
        train_file = REPO_ROOT / mcfg["train_file"]
        if not train_file.exists():
            raise FileNotFoundError(f"Training parquet not found: {train_file}")
        eff_bsz = int(mcfg.get("batch_size_override", args.batch_size))
        eff_lr = float(mcfg.get("lr_override", args.lr))
        train_cmd = [
            sys.executable,
            str(REPO_ROOT / mcfg["trainer"]),
            "--model-path", str(base_path),
            "--train-file", str(train_file),
            "--output-dir", str(out_run_dir),
            "--epochs", str(args.epochs),
            "--batch-size", str(eff_bsz),
            "--micro-batch-size", str(slot.base.micro_batch_size),
            "--lr", str(eff_lr),
            "--weight-decay", str(args.weight_decay),
            "--grad-clip", str(args.grad_clip),
            "--warmup-ratio", str(args.warmup_ratio),
            "--lr-schedule", str(args.lr_schedule),
            "--max-prompt-len", "1024",
            "--max-response-len", "1024",
            "--seed", str(slot.seed),
            *mcfg["extra_args"],
        ]
        if args.max_samples is not None:
            train_cmd.extend(["--max-samples", str(args.max_samples)])
        if args.max_steps is not None:
            train_cmd.extend(["--max-steps", str(args.max_steps)])
        print(f"  [1/4 TRAIN] {' '.join(train_cmd)}", flush=True)
        # With AdamW(foreach=False), full-param fp32 peak is ~15.5 * params_b + 2 GiB
        need_gb = slot.base.params_b * 15.5 + 2.0
        run_with_oom_retry(
            train_cmd,
            cwd=str(REPO_ROOT),
            needed_vram_gb=need_gb,
            max_retries=args.oom_max_retries,
            wait_sec=args.oom_wait_sec,
            vram_wait_enabled=not args.no_vram_wait,
        )

    def run_posthoc_derive(
        mcfg: dict[str, Any],
        vanilla_hf: Path,
        slot: StudentSlot,
        out_run_dir: Path,
    ) -> None:
        kind = mcfg["posthoc_kind"]
        if kind == "prune":
            cmd = [
                sys.executable,
                str(REPO_ROOT / mcfg["trainer"]),
                "--warmup-model", str(vanilla_hf),
                "--output-dir", str(out_run_dir),
                "--prune-ratio", str(mcfg["prune_ratio"]),
                "--scope", "layer",
            ]
            need_gb = 0.0
        elif kind == "npo":
            forget_file = REPO_ROOT / mcfg["train_file"]
            if not forget_file.exists():
                raise FileNotFoundError(f"Forget parquet not found: {forget_file}")
            cmd = [
                sys.executable,
                str(REPO_ROOT / mcfg["trainer"]),
                "--warmup-model", str(vanilla_hf),
                "--forget-file", str(forget_file),
                "--output-dir", str(out_run_dir),
                "--batch-size", str(args.batch_size),
                "--micro-batch-size", str(slot.base.micro_batch_size),
                "--max-prompt-len", "1024",
                "--max-response-len", "1024",
                "--seed", str(slot.seed),
                *mcfg["extra_args"],
            ]
            if args.max_samples is not None:
                cmd.extend(["--max-samples", str(args.max_samples)])
            # NPO holds fp32 model + AdamW(foreach=False) + bf16 ref_model
            need_gb = slot.base.params_b * 17.5 + 2.5
        else:
            raise ValueError(f"Unknown posthoc_kind: {kind}")
        print(f"  [1/4 POSTHOC:{kind}] {' '.join(cmd)}", flush=True)
        run_with_oom_retry(
            cmd,
            cwd=str(REPO_ROOT),
            needed_vram_gb=need_gb,
            max_retries=args.oom_max_retries,
            wait_sec=args.oom_wait_sec,
            vram_wait_enabled=not args.no_vram_wait,
        )

    def run_three_detectors_and_save(
        method: str,
        mcfg: dict[str, Any],
        slot: StudentSlot,
        hf_dir: Path,
        owned_hf_dir: Path,
        reused_external: bool,
        t_job: float,
        j_idx: int,
    ) -> None:
        nonlocal completed_now
        slot_out_dir = args.out_dir / method / slot.slot_id
        record_path = slot_out_dir / "audit_record.json"
        slot_out_dir.mkdir(parents=True, exist_ok=True)
        ts_src = hf_dir.parent / "train_summary.json"
        if ts_src.exists() and not mcfg.get("no_train"):
            (slot_out_dir / "train_summary.json").write_text(ts_src.read_text(encoding="utf-8"), encoding="utf-8")

        # Step 2: Isolated subprocess for vLLM black-box sampling + probe grad + 200-key WM-Basin score
        wm_score_path = slot_out_dir / "wm_basin_score.json"
        if args.overwrite or not wm_score_path.exists():
            eff_gpu_util = (
                float(args.gpu_memory_utilization)
                if args.gpu_memory_utilization is not None
                else float(slot.base.vllm_gpu_mem_util)
            )
            worker_cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker-wm-basin",
                "--worker-model-path", str(hf_dir),
                "--worker-out-dir", str(slot_out_dir),
                "--worker-test-pool", str(test_pool),
                "--worker-slot-name", f"{method}__{slot.slot_id}",
                "--worker-seed", str(slot.seed),
                "--work-dir", str(args.work_dir),
                "--num-samples-per-prompt", str(args.num_samples_per_prompt),
                "--temperature", str(args.temperature),
                "--top-p", str(args.top_p),
                "--max-prompt-tokens", str(args.max_prompt_tokens),
                "--max-new-tokens", str(args.max_new_tokens),
                "--gpu-memory-utilization", str(eff_gpu_util),
                "--grad-batch-size", str(args.grad_batch_size),
            ]
            if args.overwrite:
                worker_cmd.append("--overwrite")
            print(f"  [2/4 WM-BASIN] isolated worker (gpu_util={eff_gpu_util})", flush=True)
            vllm_need_gb = max(12.0, slot.base.params_b * 2.5 + 10.0)
            run_with_oom_retry(
                worker_cmd,
                cwd=str(REPO_ROOT),
                needed_vram_gb=vllm_need_gb,
                max_retries=args.oom_max_retries,
                wait_sec=args.oom_wait_sec,
                vram_wait_enabled=not args.no_vram_wait,
            )
        else:
            print(f"  [2/4 WM-BASIN] reusing cached {wm_score_path.name}", flush=True)

        wm_score = json.loads(wm_score_path.read_text(encoding="utf-8"))

        # Step 3: Isolated subprocess for Open-Weight white-box audit (orig. 512 + train 512)
        ow_score_path = slot_out_dir / "open_weight_score.json"
        if args.overwrite or not ow_score_path.exists():
            ow_cmd = [
                sys.executable,
                str(Path(__file__).resolve().parent / "open_weight_50m.py"),
                "--model-path", str(hf_dir),
                "--out-json", str(ow_score_path),
                "--work-dir", str(args.work_dir),
                "--teacher-model", str(args.teacher_model),
                "--hash-key", str(args.hash_key),
                "--gamma", str(args.gamma),
                "--num-traces", "512",
                "--batch-size", "16",
            ]
            print("  [3/4 OPEN-WEIGHT] isolated worker (orig. 512 + train 512)...", flush=True)
            ow_need_gb = max(6.0, slot.base.params_b * 2.5 + 4.0)
            run_with_oom_retry(
                ow_cmd,
                cwd=str(REPO_ROOT),
                needed_vram_gb=ow_need_gb,
                max_retries=args.oom_max_retries,
                wait_sec=args.oom_wait_sec,
                vram_wait_enabled=not args.no_vram_wait,
            )
        else:
            print(f"  [3/4 OPEN-WEIGHT] reusing cached {ow_score_path.name}", flush=True)

        ow_score = json.loads(ow_score_path.read_text(encoding="utf-8"))

        # Step 4: Exact Sander '24 corpus-filtered score on the exact same responses.jsonl
        sander_score_path = slot_out_dir / "sander24_score.json"
        if args.overwrite or not sander_score_path.exists():
            print("  [4/4 SANDER'24] scoring cached responses.jsonl...", flush=True)
            sctx = get_sander_ctx()
            sander_score = score_sander24_single_file(
                responses_path=slot_out_dir / "responses.jsonl",
                tokenizer=sctx["tokenizer"],
                vocab_size=sctx["vocab_size"],
                prev_to_row=sctx["prev_to_row"],
                green_table=sctx["green_table"],
                gamma=args.gamma,
                mod12=sctx["mod12"],
            )
            write_json_atomic(sander_score_path, sander_score)
        else:
            print(f"  [4/4 SANDER'24] reusing cached {sander_score_path.name}", flush=True)
            sander_score = json.loads(sander_score_path.read_text(encoding="utf-8"))

        elapsed_job = round(time.time() - t_job, 2)
        audit_record = {
            "method": method,
            "method_label": mcfg["label"],
            "is_negative": bool(mcfg["is_negative"]),
            "slot_idx": slot.slot_idx,
            "slot_id": slot.slot_id,
            "wave": slot.wave,
            "base_model": slot.base.model_id,
            "family": slot.base.family,
            "params_b": slot.base.params_b,
            "vram_tier": slot.base.vram_tier,
            "seed": slot.seed,
            "reused_external_ckpt": reused_external,
            "test_pool": str(test_pool),
            "wm_basin": wm_score,
            "open_weight": ow_score,
            "sander24": sander_score,
            "elapsed_sec": elapsed_job,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        write_json_atomic(record_path, audit_record)

        # Safe checkpoint weight cleanup (ONLY owned checkpoints under ckpt_root, NEVER external/base!)
        cleaned_gb = 0.0
        keep_this = bool(args.keep_ckpt) or (
            bool(args.keep_ckpt_models)
            and slot.base.model_id in set(args.keep_ckpt_models)
            and slot.seed == 42
        )
        if not keep_this and not reused_external and not mcfg.get("no_train") and owned_hf_dir.exists():
            cleaned_gb = cleanup_checkpoint_weights(owned_hf_dir, allowed_root=args.ckpt_root) / (1024**3)

        completed_now += 1
        avg_sec = (time.time() - t_all) / max(1, completed_now)
        rem_jobs = len(jobs) - j_idx
        eta_min = (avg_sec * rem_jobs) / 60.0
        print(
            f"  [DONE] {method}/{slot.slot_id} in {elapsed_job:.1f}s (freed {cleaned_gb:.2f}GB) | "
            f"WM-Basin: rank={wm_score['rank']}/{wm_score['num_keys']} p={wm_score['p_rank']:.4f} z={wm_score['z_score']:+.2f} | "
            f"OW(512): orig_z={ow_score['orig']['center_z']:+.2f} train_z={ow_score['train']['center_z']:+.2f} | "
            f"Sander'24: z={sander_score['z_score']:+.2f} | ETA~{eta_min:.1f}m",
            flush=True,
        )

    def maybe_reuse_external(mcfg: dict[str, Any], slot: StudentSlot) -> Path | None:
        reuse_rel = mcfg.get("reuse_05b_s42")
        if (
            reuse_rel
            and slot.base.model_id == "Qwen2.5-0.5B"
            and slot.seed == 42
            and args.max_samples is None
            and args.max_steps is None
            and not args.overwrite
        ):
            ext_hf = REPO_ROOT / reuse_rel
            if has_model_weights(ext_hf):
                return ext_hf
        return None

    t_all = time.time()
    completed_now = 0
    skipped = 0
    j_idx = 0

    # --- Phase A: Direct methods (base / clean / vanilla / up / tp / b4 / sira / ls / matched*) ---
    for method in direct_methods:
        mcfg = METHOD_REGISTRY[method]
        for slot in _slots_for_method(method):
            j_idx += 1
            record_path = args.out_dir / method / slot.slot_id / "audit_record.json"
            if not args.overwrite and record_is_complete(record_path):
                skipped += 1
                print(f"[{j_idx}/{len(jobs)}] [SKIP] {method}/{slot.slot_id} (all 3 detectors done)", flush=True)
                continue

            base_path = args.models_dir / slot.base.model_id
            if not (base_path / "config.json").exists():
                raise FileNotFoundError(f"Base model not found: {base_path}")

            t_job = time.time()
            print("\n" + "-" * 84, flush=True)
            print(
                f"[{j_idx}/{len(jobs)}] START {method}/{slot.slot_id} "
                f"(family={slot.base.family}, {slot.base.params_b}B, tier={slot.base.vram_tier}, mbs={slot.base.micro_batch_size})",
                flush=True,
            )

            owned_run_dir = args.ckpt_root / method / slot.slot_id
            owned_hf_dir = owned_run_dir / "hf_model"
            reused_external = False
            hf_dir = owned_hf_dir

            if mcfg.get("no_train"):
                hf_dir = base_path
                reused_external = True
                print(f"  [1/4 NO-TRAIN] Auditing base checkpoint directly -> {hf_dir}", flush=True)
            else:
                ext_hf = maybe_reuse_external(mcfg, slot)
                if ext_hf is not None:
                    hf_dir = ext_hf
                    reused_external = True
                    print(f"  [REUSE] Existing unified 0.5B s42 checkpoint -> {hf_dir}", flush=True)
                elif args.overwrite or not has_model_weights(owned_hf_dir):
                    run_sft_train(mcfg, base_path, slot, owned_run_dir)

            run_three_detectors_and_save(
                method=method,
                mcfg=mcfg,
                slot=slot,
                hf_dir=hf_dir,
                owned_hf_dir=owned_hf_dir,
                reused_external=reused_external,
                t_job=t_job,
                j_idx=j_idx,
            )

    # --- Phase B: Stage-III Post-hoc methods grouped by slot (shares 1 temp vanilla ckpt!) ---
    if posthoc_methods:
        vanilla_cfg = METHOD_REGISTRY["vanilla"]
        for slot in slots:
            pending: list[tuple[int, str]] = []
            for method in posthoc_methods:
                j_idx += 1
                record_path = args.out_dir / method / slot.slot_id / "audit_record.json"
                if not args.overwrite and record_is_complete(record_path):
                    skipped += 1
                    print(f"[{j_idx}/{len(jobs)}] [SKIP] {method}/{slot.slot_id} (all 3 detectors done)", flush=True)
                else:
                    pending.append((j_idx, method))

            if not pending:
                continue

            base_path = args.models_dir / slot.base.model_id
            if not (base_path / "config.json").exists():
                raise FileNotFoundError(f"Base model not found: {base_path}")

            # Check if ANY pending post-hoc method actually needs a vanilla checkpoint
            need_vanilla = False
            for _, method in pending:
                mcfg = METHOD_REGISTRY[method]
                owned_hf_dir = args.ckpt_root / method / slot.slot_id / "hf_model"
                if maybe_reuse_external(mcfg, slot) is None and (args.overwrite or not has_model_weights(owned_hf_dir)):
                    need_vanilla = True
                    break

            tmp_vanilla_run = args.ckpt_root / "_vanilla_posthoc_tmp" / slot.slot_id
            tmp_vanilla_hf = tmp_vanilla_run / "hf_model"
            vanilla_hf: Path | None = None
            vanilla_reused = False

            if need_vanilla:
                ext_vanilla = maybe_reuse_external(vanilla_cfg, slot)
                if ext_vanilla is not None:
                    vanilla_hf = ext_vanilla
                    vanilla_reused = True
                    print(f"\n[POSTHOC:BASE] Reusing unified 0.5B vanilla -> {vanilla_hf}", flush=True)
                else:
                    vanilla_hf = tmp_vanilla_hf
                    if args.overwrite or not has_model_weights(tmp_vanilla_hf):
                        print("\n" + "=" * 84, flush=True)
                        print(
                            f"[POSTHOC:BASE] Training shared vanilla ONCE for {slot.slot_id} "
                            f"-> methods={[m for _, m in pending]}",
                            flush=True,
                        )
                        run_sft_train(vanilla_cfg, base_path, slot, tmp_vanilla_run)
                    else:
                        print(f"\n[POSTHOC:BASE] Reusing cached shared vanilla -> {tmp_vanilla_hf}", flush=True)

            for cur_j_idx, method in pending:
                mcfg = METHOD_REGISTRY[method]
                t_job = time.time()
                print("\n" + "-" * 84, flush=True)
                print(
                    f"[{cur_j_idx}/{len(jobs)}] START {method}/{slot.slot_id} "
                    f"(family={slot.base.family}, {slot.base.params_b}B, tier={slot.base.vram_tier}, mbs={slot.base.micro_batch_size})",
                    flush=True,
                )

                owned_run_dir = args.ckpt_root / method / slot.slot_id
                owned_hf_dir = owned_run_dir / "hf_model"
                reused_external = False
                hf_dir = owned_hf_dir

                ext_hf = maybe_reuse_external(mcfg, slot)
                if ext_hf is not None:
                    hf_dir = ext_hf
                    reused_external = True
                    print(f"  [REUSE] Existing unified 0.5B s42 checkpoint -> {hf_dir}", flush=True)
                elif args.overwrite or not has_model_weights(owned_hf_dir):
                    assert vanilla_hf is not None
                    run_posthoc_derive(mcfg, vanilla_hf, slot, owned_run_dir)

                run_three_detectors_and_save(
                    method=method,
                    mcfg=mcfg,
                    slot=slot,
                    hf_dir=hf_dir,
                    owned_hf_dir=owned_hf_dir,
                    reused_external=reused_external,
                    t_job=t_job,
                    j_idx=cur_j_idx,
                )

            # Free the shared temporary vanilla weights immediately after all post-hoc methods for this slot succeed
            if not args.keep_ckpt and not vanilla_reused and tmp_vanilla_hf.exists():
                freed_v = cleanup_checkpoint_weights(tmp_vanilla_hf, allowed_root=args.ckpt_root) / (1024**3)
                print(f"[POSTHOC:CLEANUP] Freed shared temp vanilla for {slot.slot_id}: {freed_v:.2f}GB", flush=True)

    # Refresh cross-model summary table at the end
    sum_script = Path(__file__).resolve().parent / "summarize_50m.py"
    if sum_script.exists():
        subprocess.run(
            [sys.executable, str(sum_script), "--input-dir", str(args.out_dir)],
            cwd=str(REPO_ROOT),
            check=True,
        )

    print("=" * 84, flush=True)
    print(
        f"[50M Audit] FINISHED | completed_now={completed_now} | skipped={skipped} | "
        f"total_elapsed={(time.time() - t_all) / 60.0:.1f} min",
        flush=True,
    )
    print("=" * 84, flush=True)


if __name__ == "__main__":
    main()
