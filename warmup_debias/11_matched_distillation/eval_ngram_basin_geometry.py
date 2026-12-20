#!/usr/bin/env python3
"""Matched-Origin Weight-Space Displacement & Unified-Radius Basin Geometry for Higher-Order KGW (n=2, 3).

Strictly aligns with Table 3 & Table 11 of the ICML 2027 manuscript and Chang et al. (2026) Eq. (1):
  1. Constructs exact orthonormal axes (u_wm, u_task) from:
       - theta_base : Qwen2.5-0.5B
       - theta_ctrl : Clean-SFT (sft_u_clean_s42)
       - theta_ref  : Watermark-SFT on KGW n (n2_vanilla_b8_s42 or n3_vanilla_b8_s42)
  2. Computes matched-origin displacement (Total L2, Along w, Along/Total %, Escape %, Orth L2)
     for every available checkpoint in the n=2 / n=3 probe suite.
  3. Runs unified-radius own-axis 2D/1D Open-Weight watermark basin scans
     (R_2D = 8.422735, R_1D = 11.230313, 29x29 / 81 grid, 128 held-out traces) using a
     bit-packed O(U * V / 8) exact n-gram CUDA greenlist table (~0.5 GB VRAM even for n=3!).
  4. Writes per-n JSON records and renders NGRAM_BASIN_GEOMETRY.md.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wm_data.kgw import KGWConfig, kgw_context_seed, kgw_score

UNIFIED_RADIUS_2D = 8.422735
UNIFIED_RADIUS_1D = 11.230313
UNIFIED_GRID_N = 29
UNIFIED_SLICE_N = 81


def _load_mod11() -> Any:
    spec = importlib.util.spec_from_file_location(
        "wm_basin_plot11", REPO_ROOT / "wm_basin/11_plot_watermark_basins.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _render_prompt_ids(tokenizer: Any, messages: list[dict[str, str]], max_prompt_tokens: int) -> list[int]:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages) + "\nassistant: "
    return tokenizer.encode(text, add_special_tokens=False)[:max_prompt_tokens]


def build_bitpacked_green_table(
    unique_contexts: list[tuple[int, ...] | int],
    *,
    vocab_size: int,
    config: KGWConfig,
    device: torch.device,
) -> torch.Tensor:
    """Build exact bit-packed uint8 CUDA greenlist table [U, ceil(V/8)] matching wm_data/kgw.py."""
    num_ctx = len(unique_contexts)
    padded_v = ((vocab_size + 7) // 8) * 8
    n_bytes = padded_v // 8
    packed = torch.zeros((num_ctx, n_bytes), dtype=torch.uint8, device=device)
    mask = torch.zeros(padded_v, dtype=torch.uint8, device=device)
    shifts = torch.arange(8, dtype=torch.uint8, device=device)
    greenlist_size = max(1, int(vocab_size * config.gamma))
    gen = torch.Generator(device=device)

    for row_idx, ctx in enumerate(unique_contexts):
        seed = kgw_context_seed(ctx, config.hash_key, config.seeding_scheme)
        gen.manual_seed(seed)
        green_ids = torch.randperm(vocab_size, device=device, generator=gen)[:greenlist_size]
        mask.zero_()
        mask[green_ids] = 1
        packed[row_idx] = (mask.view(n_bytes, 8) << shifts).sum(dim=1, dtype=torch.uint8)
    return packed


def lookup_bitpacked_green(packed: torch.Tensor, row_idx: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    """O(1) vectorized greenlist membership lookup from bit-packed table."""
    byte_idx = token_ids >> 3
    bit_idx = (token_ids & 7).to(dtype=torch.uint8)
    return ((packed[row_idx, byte_idx] >> bit_idx) & 1).bool()


class FastOpenWeightNgramKGWScorer:
    """Fast teacher-forced open-weight KGW detector supporting n >= 1 with bit-packed greenlist table."""

    def __init__(
        self,
        *,
        traces_parquet: Path,
        tokenizer: Any,
        vocab_size: int,
        config: KGWConfig,
        num_traces: int,
        max_prompt_tokens: int,
        max_response_tokens: int,
        batch_size: int,
        device: torch.device,
    ):
        config.validate()
        tbl = pq.read_table(str(traces_parquet))
        rows = tbl.to_pylist()
        encoded: list[tuple[list[int], int]] = []
        for r in rows:
            resp = r.get("teacher_response") or ""
            msgs = r.get("content")
            if not resp or not msgs:
                continue
            p_ids = _render_prompt_ids(tokenizer, msgs, max_prompt_tokens)
            r_ids = tokenizer.encode(resp, add_special_tokens=False)[:max_response_tokens]
            if len(p_ids) < config.context_width or len(r_ids) < 16:
                continue
            encoded.append((p_ids + r_ids, len(p_ids)))
            if len(encoded) >= num_traces:
                break
        if not encoded:
            raise RuntimeError(f"No valid traces found in {traces_parquet}")

        encoded.sort(key=lambda x: len(x[0]))
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
        self.vocab_size = int(vocab_size)
        self.gamma = float(config.gamma)
        self.config = config
        self.device = device
        self.batches: list[dict[str, Any]] = []

        w = int(config.context_width)
        unique_ctx_set: set[tuple[int, ...] | int] = set()
        raw_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[tuple[int, ...] | int]]] = []
        for start in range(0, len(encoded), batch_size):
            chunk = encoded[start : start + batch_size]
            max_len = max(len(x[0]) for x in chunk)
            bs = len(chunk)
            inp = torch.full((bs, max_len), pad_id, dtype=torch.long)
            attn = torch.zeros((bs, max_len), dtype=torch.long)
            b_list: list[int] = []
            t_list: list[int] = []
            ctx_list: list[tuple[int, ...] | int] = []
            for i, (ids, p_len) in enumerate(chunk):
                L = len(ids)
                inp[i, :L] = torch.tensor(ids, dtype=torch.long)
                attn[i, :L] = 1
                # Position t = pos - 1 predicts ids[pos], whose n-gram context is ids[pos - w : pos]
                for pos in range(p_len, L):
                    if pos < w:
                        continue
                    ctx: tuple[int, ...] | int = int(ids[pos - 1]) if w == 1 else tuple(int(x) for x in ids[pos - w : pos])
                    b_list.append(i)
                    t_list.append(pos - 1)
                    ctx_list.append(ctx)
                    unique_ctx_set.add(ctx)
            raw_batches.append(
                (
                    inp,
                    attn,
                    torch.tensor(b_list, dtype=torch.long),
                    torch.tensor(t_list, dtype=torch.long),
                    ctx_list,
                )
            )

        unique_ctx = sorted(unique_ctx_set)
        ctx_to_row = {c: idx for idx, c in enumerate(unique_ctx)}
        t0 = time.time()
        self.packed_green = build_bitpacked_green_table(
            unique_ctx, vocab_size=self.vocab_size, config=config, device=device
        )

        total_pos = 0
        for inp, attn, b_idx, t_idx, ctx_list in raw_batches:
            row_idx = torch.tensor([ctx_to_row[c] for c in ctx_list], dtype=torch.long, device=device)
            total_pos += int(row_idx.numel())
            self.batches.append(
                {
                    "input_ids": inp.to(device),
                    "attention_mask": attn.to(device),
                    "b_idx": b_idx.to(device),
                    "t_idx": t_idx.to(device),
                    "ctx_row_idx": row_idx,
                }
            )
        self.num_traces = len(encoded)
        self.total_positions = total_pos
        mem_mb = self.packed_green.numel() / (1024 * 1024)
        print(
            f"[ngram_basin] Precomputed bit-packed KGW n={w} table: {len(unique_ctx):,} unique contexts "
            f"across {self.num_traces} traces ({total_pos:,} positions, {mem_mb:.1f} MB) in {time.time() - t0:.1f}s",
            flush=True,
        )

    def score_model(self, model: Any, wn_patch: Any = None) -> tuple[float, float, int, int]:
        """Return (neg_log10_p, z_score, unique_green, unique_total) with exact (ctx, pred) dedup."""
        del wn_patch
        all_pair_keys = []
        all_green_flags = []
        with torch.inference_mode():
            for batch in self.batches:
                out = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    use_cache=False,
                )
                sel_logits = out.logits[batch["b_idx"], batch["t_idx"], : self.vocab_size]
                preds = sel_logits.argmax(dim=-1)
                is_green = lookup_bitpacked_green(self.packed_green, batch["ctx_row_idx"], preds)
                # Unique int64 key: ctx_row_idx * vocab_size + pred_token (bijective since row_idx < 10^6, V < 10^6)
                pair_key = batch["ctx_row_idx"] * self.vocab_size + preds
                all_pair_keys.append(pair_key)
                all_green_flags.append(is_green)

        keys_cat = torch.cat(all_pair_keys, dim=0)
        green_cat = torch.cat(all_green_flags, dim=0)
        order = torch.argsort(keys_cat)
        sorted_keys = keys_cat[order]
        sorted_green = green_cat[order]
        is_first = torch.ones_like(sorted_keys, dtype=torch.bool)
        is_first[1:] = sorted_keys[1:] != sorted_keys[:-1]
        uniq_green = int(sorted_green[is_first].sum().item())
        uniq_total = int(is_first.sum().item())
        if uniq_total == 0:
            return 0.0, 0.0, 0, 0
        z = (uniq_green - self.gamma * uniq_total) / math.sqrt(self.gamma * (1.0 - self.gamma) * uniq_total)
        nlp = _neg_log10_p_from_z(z)
        return float(nlp), float(z), uniq_green, uniq_total


def _neg_log10_p_from_z(z: float) -> float:
    if not math.isfinite(z):
        return 0.0
    if z <= 7.5:
        p = 0.5 * math.erfc(z / math.sqrt(2.0))
        return max(0.0, -math.log10(max(p, 1e-300)))
    inv_z2 = 1.0 / (z * z)
    series = 1.0 - inv_z2 * (1.0 - inv_z2 * (3.0 - 15.0 * inv_z2))
    log_p = -0.5 * z * z - math.log(z * math.sqrt(2.0 * math.pi)) + math.log(max(series, 1e-12))
    return max(0.0, -log_p / math.log(10.0))


def _self_test() -> None:
    """Verify bit-exact agreement between bit-packed lookup and wm_data/kgw.py for n=1, 2, 3."""
    vocab = 513  # non-multiple of 8 to test tail-byte padding!
    prompt = [11, 22, 33, 44, 55]
    resp = [101, 202, 101, 202, 303, 404, 101, 202, 505, 512, 0]
    dev = torch.device("cpu")
    for scheme in ("concat", "minhash"):
        for n in (1, 2, 3):
            cfg = KGWConfig(gamma=0.5, delta=3.0, hash_key=15_485_863, context_width=n, seeding_scheme=scheme)
            ref = kgw_score(prompt, resp, vocab, cfg, device=dev, include_deduplicated=True)
            stream = prompt + resp
            p_len = len(prompt)
            pairs = []
            for idx, tok in enumerate(resp):
                pos = p_len + idx
                if pos < n:
                    continue
                ctx: tuple[int, ...] | int = int(stream[pos - 1]) if n == 1 else tuple(stream[pos - n : pos])
                pairs.append((ctx, tok))
            uniq_ctx = sorted({c for c, _ in pairs})
            ctx_map = {c: i for i, c in enumerate(uniq_ctx)}
            packed = build_bitpacked_green_table(uniq_ctx, vocab_size=vocab, config=cfg, device=dev)
            row_idx = torch.tensor([ctx_map[c] for c, _ in pairs], dtype=torch.long)
            toks = torch.tensor([t for _, t in pairs], dtype=torch.long)
            flags = lookup_bitpacked_green(packed, row_idx, toks)
            pkeys = row_idx * vocab + toks
            order = torch.argsort(pkeys)
            sk = pkeys[order]
            sf = flags[order]
            is_first = torch.ones_like(sk, dtype=torch.bool)
            is_first[1:] = sk[1:] != sk[:-1]
            ug = int(sf[is_first].sum().item())
            ut = int(is_first.sum().item())
            assert ug == ref["dedup_green_tokens"], f"n={n} {scheme}: {ug} != {ref['dedup_green_tokens']}"
            assert ut == ref["dedup_num_tokens"], f"n={n} {scheme}: {ut} != {ref['dedup_num_tokens']}"
    print("[eval_ngram_basin_geometry self-test PASSED] Bit-packed greenlist lookup matches wm_data/kgw.py for n=1,2,3.")


def _model_candidates_for_n(n: int, ckpt_root: Path, clean_ckpt: Path, seed: int) -> list[tuple[str, str, Path]]:
    """Return (model_id, display_label, hf_model_path) in canonical display order."""
    if n == 2:
        specs = [
            (f"clean_ctrl_on_n2_s{seed}", "Clean-SFT (Oracle)", clean_ckpt),
            (f"n2_vanilla_b8_s{seed}", "Watermark-SFT (n=2, Origin)", ckpt_root / f"n2_vanilla_b8_s{seed}/hf_model"),
            (f"n2_ls_eps0.1_b8_s{seed}", "Label Smoothing (eps=0.1)", ckpt_root / f"n2_ls_eps0.1_b8_s{seed}/hf_model"),
            (f"n2_up_dipper_b8_s{seed}", "UP (DIPPER)", ckpt_root / f"n2_up_dipper_b8_s{seed}/hf_model"),
            (f"n2_matched_p1_b8_p0_s{seed}", "Matched p=1 [Mismatch]", ckpt_root / f"n2_matched_p1_b8_p0_s{seed}/hf_model"),
            (f"n2_matched_p2_b8_p0_s{seed}", "Matched p=2 (B8, P0)", ckpt_root / f"n2_matched_p2_b8_p0_s{seed}/hf_model"),
            (f"n2_matched_p2_b16_p1024_s{seed}", "Matched p=2 + M2 (B16, P1024)", ckpt_root / f"n2_matched_p2_b16_p1024_s{seed}/hf_model"),
            (f"n2_matched_p3_b16_p2048_s{seed}", "Matched p=3 [Universal] (B16, P2048)", ckpt_root / f"n2_matched_p3_b16_p2048_s{seed}/hf_model"),
        ]
    else:
        specs = [
            (f"clean_ctrl_on_n3_s{seed}", "Clean-SFT (Oracle)", clean_ckpt),
            (f"n3_vanilla_b8_s{seed}", "Watermark-SFT (n=3, Origin)", ckpt_root / f"n3_vanilla_b8_s{seed}/hf_model"),
            (f"n3_ls_eps0.1_b8_s{seed}", "Label Smoothing (eps=0.1)", ckpt_root / f"n3_ls_eps0.1_b8_s{seed}/hf_model"),
            (f"n3_up_dipper_b8_s{seed}", "UP (DIPPER)", ckpt_root / f"n3_up_dipper_b8_s{seed}/hf_model"),
            (f"n3_matched_p1_b8_p0_s{seed}", "Matched p=1 [Mismatch]", ckpt_root / f"n3_matched_p1_b8_p0_s{seed}/hf_model"),
            (f"n3_matched_p2_b16_p1024_s{seed}", "Matched p=2 [Partial] + M2", ckpt_root / f"n3_matched_p2_b16_p1024_s{seed}/hf_model"),
            (f"n3_matched_p3_b16_p2048_s{seed}", "Matched p=3 [Universal] (B16, P2048)", ckpt_root / f"n3_matched_p3_b16_p2048_s{seed}/hf_model"),
        ]
    return [(mid, lbl, p) for (mid, lbl, p) in specs if (p / "config.json").exists()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--ns", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--base-model", type=str, default="/app/public_models/Qwen2.5-0.5B")
    parser.add_argument("--teacher-model", type=str, default="/app/public_models/Qwen2.5-14B-Instruct")
    parser.add_argument("--clean-ckpt", type=Path, default=REPO_ROOT / "checkpoints/unified_sft/sft_u_clean_s42/hf_model")
    parser.add_argument("--ckpt-root", type=Path, default=REPO_ROOT / "checkpoints/warmup_debias_ngram")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "diagnostics/results/matched_distillation/ngram_probe")
    parser.add_argument("--seeding-scheme", choices=("concat", "minhash"), default="concat")
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--delta", type=float, default=3.0)
    parser.add_argument("--hash-key", type=int, default=15_485_863)
    parser.add_argument("--num-traces", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--grid-n", type=int, default=UNIFIED_GRID_N)
    parser.add_argument("--slice-n", type=int, default=UNIFIED_SLICE_N)
    parser.add_argument("--radius-2d", type=float, default=UNIFIED_RADIUS_2D)
    parser.add_argument("--radius-1d", type=float, default=UNIFIED_RADIUS_1D)
    parser.add_argument("--skip-basin-scan", action="store_true", help="Compute only weight-space displacement Move")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.self_test:
        _self_test()
        return

    from transformers import AutoTokenizer

    mod11 = _load_mod11()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out_dir / "basin_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    teacher_tok = AutoTokenizer.from_pretrained(args.teacher_model, trust_remote_code=True)
    student_tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if student_tok.pad_token_id is None:
        student_tok.pad_token = student_tok.eos_token

    base_sd = mod11.load_cpu_state_fp32(args.base_model)
    ctrl_sd = mod11.load_cpu_state_fp32(str(args.clean_ckpt))
    param_keys = sorted(base_sd.keys())

    all_results: dict[str, Any] = {}
    md_lines = [
        "# Higher-Order $n$-Gram KGW ($n=2, 3$) Weight-Space Displacement & Watermark Basin Geometry",
        "",
        f"- Generated (UTC): `{datetime.now(timezone.utc).isoformat()}`",
        f"- Unified Basin Radius: $R_{{\\text{{2D}}}} = \\pm {args.radius_2d:.2f}$, $R_{{\\text{{1D}}}} = \\pm {args.radius_1d:.2f}$ (`{args.grid_n}x{args.grid_n}` / `{args.slice_n}` grid, own residual axis, `{args.num_traces}` held-out traces)",
        "",
    ]

    for n in args.ns:
        test_pq = REPO_ROOT / f"data/dolly15k_qwen2_5_14b_kgw_{args.seeding_scheme}_n{n}_gamma{args.gamma}_delta{args.delta}_test.parquet"
        ref_ckpt = args.ckpt_root / f"n{n}_vanilla_b8_s{args.seed}/hf_model"
        if not test_pq.exists() or not (ref_ckpt / "config.json").exists():
            print(f"[ngram_basin] Skipping n={n}: missing {test_pq} or {ref_ckpt}", flush=True)
            continue

        ref_sd = mod11.load_cpu_state_fp32(str(ref_ckpt))
        u_wm_ref, u_task, axes_meta = mod11.build_orthogonal_axes(base_sd, ctrl_sd, ref_sd, param_keys)
        norm_wm = float(axes_meta["norm_wm"])
        print(
            f"[ngram_basin] n={n} axes built: ||Delta_wm||={norm_wm:.4f}, "
            f"||Delta_task||={axes_meta['norm_task']:.4f}, ortho_dot={axes_meta['ortho_dot']:.2e}",
            flush=True,
        )

        scorer = None
        if not args.skip_basin_scan:
            cfg = KGWConfig(
                gamma=args.gamma,
                delta=args.delta,
                hash_key=args.hash_key,
                context_width=n,
                seeding_scheme=args.seeding_scheme,
            )
            scorer = FastOpenWeightNgramKGWScorer(
                traces_parquet=test_pq,
                tokenizer=student_tok,
                vocab_size=len(teacher_tok),
                config=cfg,
                num_traces=args.num_traces,
                max_prompt_tokens=512,
                max_response_tokens=256,
                batch_size=args.eval_batch_size,
                device=device,
            )

        candidates = _model_candidates_for_n(n, args.ckpt_root, args.clean_ckpt, args.seed)
        rows_out: list[dict[str, Any]] = []
        for mid, label, mpath in candidates:
            print(f"[ngram_basin] Evaluating n={n} | {mid} ({label})...", flush=True)
            if mpath.resolve() == ref_ckpt.resolve():
                msd = ref_sd
            elif mpath.resolve() == args.clean_ckpt.resolve():
                msd = ctrl_sd
            else:
                msd = mod11.load_cpu_state_fp32(str(mpath))

            proj = mod11.project_model_displacement(msd, ref_sd, u_wm_ref, u_task, param_keys)
            tot = float(proj["total_l2"])
            aw = float(proj["along_wm"])
            along_pct = (abs(aw) / tot * 100.0) if tot > 1e-12 else 0.0
            escape_pct = (-aw / norm_wm * 100.0) if norm_wm > 1e-12 else 0.0

            rec: dict[str, Any] = {
                "model_name": mid,
                "label": label,
                "total_l2": round(tot, 4),
                "along_wm": round(aw, 4),
                "along_over_total_pct": round(along_pct, 2),
                "escape_ratio_pct": round(escape_pct, 2),
                "along_task": round(float(proj["along_task"]), 4),
                "orthogonal_l2": round(float(proj["orthogonal_l2"]), 4),
            }

            if scorer is not None:
                cache_file = cache_dir / f"n{n}_{args.seeding_scheme}__{mid}.npz"
                if cache_file.exists() and not args.overwrite:
                    data = dict(np.load(cache_file))
                else:
                    u_own, _, _ = mod11.build_own_residual_axis(
                        msd, base_sd, u_task, u_wm_ref, param_keys, fallback_seed=20261129 + args.seed + n
                    )
                    data = mod11.compute_model_basin(
                        model_name=f"n{n}/{mid}",
                        model_path=str(mpath),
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
                    )
                    del u_own
                sc = data["slice_coords"]
                wm_w = mod11.measure_half_width(sc, data["nlp_wm_1d"], threshold=1.301)
                task_w = mod11.measure_half_width(sc, data["nlp_task_1d"], threshold=1.301)
                rec.update(
                    {
                        "wm_width_p05": round(float(wm_w), 2),
                        "task_width_p05": round(float(task_w), 2),
                        "max_2d_nlp": round(float(data["nlp_2d"].max()), 2),
                        "center_z": round(float(data["center_z"]), 2),
                        "center_nlp": round(float(data["center_nlp"]), 2),
                    }
                )

            if msd is not ref_sd and msd is not ctrl_sd:
                del msd
                gc.collect()
            rows_out.append(rec)

        del ref_sd, u_wm_ref, u_task, scorer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        all_results[f"n{n}"] = {"axes_meta": axes_meta, "models": rows_out}
        md_lines.append(f"## KGW $n={n}$ (`{args.seeding_scheme}_{n}`, $\\|\\Delta_{{\\text{{wm}}}}\\|={norm_wm:.2f}$)")
        md_lines.append("")
        md_lines.append("| Method | Total $\\|\\Delta\\|_2$ | Along $w$ ↓ | Along/Total ↑ | Escape % ↑ | Orth $\\ell_2$ ↓ | WM Width ($p\\le 0.05$) ↓ | Max 2D ($-\\log_{10}p$) ↓ | Center $z$ ($\\to 0$) |")
        md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows_out:
            wm_w_s = f"{r['wm_width_p05']:.2f}" if "wm_width_p05" in r else "—"
            max2d_s = f"{r['max_2d_nlp']:.2f}" if "max_2d_nlp" in r else "—"
            cz_s = f"{r['center_z']:+.2f}" if "center_z" in r else "—"
            md_lines.append(
                f"| {r['label']} | {r['total_l2']:.2f} | {r['along_wm']:+.2f} | {r['along_over_total_pct']:.1f}% "
                f"| {r['escape_ratio_pct']:.1f}% | {r['orthogonal_l2']:.2f} | {wm_w_s} | {max2d_s} | {cz_s} |"
            )
        md_lines.append("")

    out_md = args.out_dir / "NGRAM_BASIN_GEOMETRY.md"
    out_json = args.out_dir / "ngram_basin_geometry.json"
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    out_json.write_text(json.dumps(all_results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[ngram_basin] Wrote {out_md}", flush=True)


if __name__ == "__main__":
    main()
