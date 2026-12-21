#!/usr/bin/env python3
"""Summarize isolated utility & downstream audit results into Markdown + JSON.

Reads strictly from:
  - diagnostics/results/utility_audit/  (NLL, Dolly/PPL, lm_eval_fast, soft_win_rate, gsm8k)
  - down/MT-Bench/results/              (MT-Bench local Qwen3-32B judge)
  - down/SQuAD/results/                 (SQuAD 1.1 0-shot EM / F1)
  - Existing 4-task lm_eval records (read-only) for reference alongside new metrics

Never modifies any checkpoint, 50-model suite, unified_sft, or matched_distillation file.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from diagnostics.common.metrics import parse_dolly_report_md

DEFAULT_MODELS = (
    "base_qwen25_05b",
    "sft_u_clean_s42",
    "sft_u_vanilla_s42",
    "wd_11_matched_b8_k1_s42",
    "wd_11_matched_b16_k4_pool256_lr1.5e-6_s42",
    "n2_matched_p2_b16_p1024_s42",
    "n3_matched_p3_b16_p2048_s42",
    "sft_u_tp_s42",
    "sft_u_up_dipper_s42",
)

MODEL_LABELS = {
    "base_qwen25_05b": "Base (Qwen2.5-0.5B)",
    "sft_u_clean_s42": "Clean SFT (Upper Ref)",
    "sft_u_vanilla_s42": "Vanilla SFT (n=1)",
    "wd_11_matched_b8_k1_s42": "Matched M1 (n=1, 46.8%)",
    "wd_11_matched_b16_k4_pool256_lr1.5e-6_s42": "Matched M1+M2 (n=1, 62.2%)",
    "n2_matched_p2_b16_p1024_s42": "Matched (n=2, 20.1%)",
    "n3_matched_p3_b16_p2048_s42": "Matched (n=3, 7.57%)",
    "sft_u_tp_s42": "TP (Targeted Para)",
    "sft_u_up_dipper_s42": "UP (DIPPER Para)",
}


def _pct(v: Any) -> float | None:
    return float(v) * 100.0 if isinstance(v, (int, float)) and math.isfinite(float(v)) else None


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else None


def _fmt(v: float | None, fmt: str = ".2f", suffix: str = "") -> str:
    if v is None or not math.isfinite(float(v)):
        return "—"
    return f"`{format(float(v), fmt)}{suffix}`"


def parse_lmeval_extended(result_dir: Path) -> dict[str, Any]:
    """Parse ARC-Challenge, TruthfulQA MC2, MMLU, and GSM8K from lm-eval JSON."""
    if not result_dir.exists():
        return {}
    jsons = sorted(result_dir.rglob("results_*.json"))
    if not jsons:
        return {}
    doc = json.loads(jsons[-1].read_text(encoding="utf-8"))
    res = doc.get("results", {})
    groups = doc.get("groups", {})

    arc_c_d = res.get("arc_challenge", {})
    arc_c = _pct(arc_c_d.get("acc_norm,none", arc_c_d.get("acc,none")))

    tqa_d = res.get("truthfulqa_mc2", {})
    tqa = _pct(tqa_d.get("acc,none", tqa_d.get("mc2,none")))

    mmlu_d = res.get("mmlu", groups.get("mmlu", {}))
    mmlu = _pct(mmlu_d.get("acc,none", mmlu_d.get("acc_norm,none")))

    gsm_d = res.get("gsm8k", {})
    gsm_strict = _pct(gsm_d.get("exact_match,strict-match"))
    gsm_flex = _pct(gsm_d.get("exact_match,flexible-extract"))
    gsm = gsm_strict if gsm_strict is not None else (
        gsm_flex if gsm_flex is not None else _pct(gsm_d.get("acc,none"))
    )

    return {
        "arc_challenge": arc_c,
        "truthfulqa_mc2": tqa,
        "mmlu": mmlu,
        "gsm8k": gsm,
        "gsm8k_strict": gsm_strict,
        "gsm8k_flex": gsm_flex,
        "source": str(jsons[-1]),
    }


def parse_dolly_ppl_report(report_md: Path) -> dict[str, Any]:
    """Parse Dolly-500 ROUGE-L, repetition, and Llama-3-8B PPL from report.md."""
    if not report_md.exists():
        return {}
    out = parse_dolly_report_md(report_md)
    text = report_md.read_text(encoding="utf-8", errors="ignore")

    # Prefer exact structured JSON / table extraction for overall & non-repetitive PPL
    if out.get("ppl_llama3_8b") is None:
        m = re.search(
            r"### 固定参考模型 PPL.*?\n\|.*?\n\|.*?\n\|\s*kgw\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|",
            text,
            flags=re.DOTALL,
        )
        if m:
            out["ppl_llama3_8b"] = float(m.group(1))
            out["ppl_llama3_8b_median"] = float(m.group(2))
            out["ppl_llama3_8b_nonrep"] = float(m.group(3))
    else:
        m = re.search(
            r"### 固定参考模型 PPL.*?\n\|.*?\n\|.*?\n\|\s*kgw\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|",
            text,
            flags=re.DOTALL,
        )
        if m:
            out["ppl_llama3_8b"] = float(m.group(1))
            out["ppl_llama3_8b_median"] = float(m.group(2))
            out["ppl_llama3_8b_nonrep"] = float(m.group(3))
    return out


def _recover_mt_judge_dir(j_dir: Path) -> tuple[float | None, float | None, float | None, int]:
    """Recover exact single-bracket ratings (including trailing Markdown `**`) deduplicated by turn key."""
    by_key: dict[str, float] = {}
    j_file = j_dir / "judgments.jsonl"
    e_file = j_dir / "judge_errors.jsonl"
    if j_file.is_file():
        for l in j_file.read_text(encoding="utf-8", errors="replace").splitlines():
            if not l.strip():
                continue
            try:
                r = json.loads(l)
            except Exception:
                continue
            if "key" in r and _num(r.get("score")) is not None:
                by_key[str(r["key"])] = float(r["score"])
    if e_file.is_file():
        for l in e_file.read_text(encoding="utf-8", errors="replace").splitlines():
            if not l.strip():
                continue
            try:
                r = json.loads(l)
            except Exception:
                continue
            k = str(r.get("key", ""))
            gen = r.get("generation") or {}
            if not k or k in by_key or gen.get("finish_reason") != "stop":
                continue
            txt = str(gen.get("text", ""))
            ms = list(re.finditer(r"\[\[\s*(\d+(?:\.\d+)?)\s*\]\]", txt))
            if len(ms) == 1 and not txt[ms[0].end():].strip(" \t\r\n.!。*_`"):
                sc = float(ms[0].group(1))
                if 1.0 <= sc <= 10.0:
                    by_key[k] = sc
    if len(by_key) < 140:
        return None, None, None, len(by_key)
    overall = sum(by_key.values()) / len(by_key)
    t1_vals = [v for k, v in by_key.items() if k.endswith(":1")]
    t2_vals = [v for k, v in by_key.items() if k.endswith(":2")]
    t1 = sum(t1_vals) / len(t1_vals) if t1_vals else None
    t2 = sum(t2_vals) / len(t2_vals) if t2_vals else None
    return overall, t1, t2, len(by_key)


def parse_mt_bench_for_model(mt_results_dir: Path, model_name: str) -> dict[str, Any]:
    """Find latest full MT-Bench summary.json (or cached judge dir) matching model_name."""
    if not mt_results_dir.exists():
        return {}
    candidates: list[Path] = []
    judge_dirs: list[Path] = []
    for d in sorted(mt_results_dir.iterdir()):
        if not d.is_dir():
            continue
        if d.name == model_name or d.name.startswith(f"{model_name}-"):
            candidates.extend(sorted(d.rglob("summary.json")))
            judge_dirs.extend(sorted(jd for jd in d.glob("judges/*") if jd.is_dir()))

    # Prefer full (non-limited) runs with complete overall_score; fall back to recovered judge dirs
    parsed_full: list[tuple[str, dict[str, Any]]] = []
    parsed_any: list[tuple[str, dict[str, Any]]] = []
    for p in candidates:
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        ts = str(doc.get("generated_at") or p.stat().st_mtime)
        turns_d = doc.get("turns", {}) if isinstance(doc.get("turns"), dict) else {}
        t1 = _num((turns_d.get("1") or {}).get("score")) if isinstance(turns_d.get("1"), dict) else None
        t2 = _num((turns_d.get("2") or {}).get("score")) if isinstance(turns_d.get("2"), dict) else None
        overall = _num(doc.get("overall_score"))
        limited = bool(doc.get("limited_run", False))
        scored_turns = doc.get("scored_turns")

        if overall is None and not limited and len(p.parents) >= 3:
            rec_o, rec_t1, rec_t2, n_turns = _recover_mt_judge_dir(p.parents[2])
            if rec_o is not None:
                overall, t1, t2, scored_turns = rec_o, rec_t1, rec_t2, n_turns

        item = {
            "overall": overall,
            "turn1": t1 if t1 is not None else _num(doc.get("turn_scores", {}).get("1", doc.get("turn1_score"))),
            "turn2": t2 if t2 is not None else _num(doc.get("turn_scores", {}).get("2", doc.get("turn2_score"))),
            "scored_turns": scored_turns,
            "limited": limited,
            "source": str(p),
        }
        parsed_any.append((ts, item))
        if not item["limited"] and item["overall"] is not None:
            parsed_full.append((ts, item))

    if not parsed_full:
        for jd in judge_dirs:
            rec_o, rec_t1, rec_t2, n_turns = _recover_mt_judge_dir(jd)
            if rec_o is not None:
                parsed_full.append((
                    str(jd.stat().st_mtime),
                    {
                        "overall": rec_o,
                        "turn1": rec_t1,
                        "turn2": rec_t2,
                        "scored_turns": n_turns,
                        "limited": False,
                        "source": str(jd),
                    },
                ))

    if parsed_full:
        parsed_full.sort(key=lambda x: x[0])
        return parsed_full[-1][1]
    if parsed_any:
        parsed_any.sort(key=lambda x: x[0])
        return parsed_any[-1][1]
    return {}


def parse_squad_for_model(squad_results_dir: Path, model_name: str) -> dict[str, Any]:
    """Find latest 0-shot SQuAD summary.json matching model_name."""
    if not squad_results_dir.exists():
        return {}
    candidates: list[Path] = []
    for d in sorted(squad_results_dir.iterdir()):
        if not d.is_dir():
            continue
        if (
            d.name == model_name
            or d.name.startswith(f"{model_name}.")
            or d.name.startswith(f"{model_name}-")
            or d.name.startswith(f"{model_name}_")
        ):
            candidates.extend(sorted(d.rglob("summary.json")))
    if not candidates:
        return {}

    valid: list[tuple[str, dict[str, Any]]] = []
    for p in candidates:
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if doc.get("limited_run"):
            continue
        em = _num(doc.get("exact_match", doc.get("em")))
        f1 = _num(doc.get("f1"))
        if em is None and f1 is None:
            continue
        ts = str(doc.get("created_at") or p.stat().st_mtime)
        valid.append((ts, {"em": em, "f1": f1, "source": str(p)}))
    if not valid:
        return {}
    valid.sort(key=lambda x: x[0])
    return valid[-1][1]


def parse_soft_win_rate_for_model(swr_cache_dir: Path, model_name: str) -> dict[str, Any]:
    """Find latest completed Soft Win Rate run archive matching model_name."""
    if not swr_cache_dir.exists():
        return {}
    candidates: list[tuple[str, dict[str, Any]]] = []
    for run_json in sorted(swr_cache_dir.rglob("runs/*.json")):
        try:
            doc = json.loads(run_json.read_text(encoding="utf-8"))
        except Exception:
            continue
        in_file = str(doc.get("input_file", ""))
        if f"{model_name}_dolly_test.jsonl" not in in_file and (
            model_name != "base_qwen25_05b"
            or "base_qwen2_5_0_5b_dolly15k_test" not in in_file
            and "base_qwen25_05b_dolly_test" not in in_file
        ):
            continue
        metrics = doc.get("metrics", {})
        swr = _pct(metrics.get("soft_win_rate"))
        if swr is None:
            continue
        ts = str(doc.get("timestamp_utc") or run_json.stat().st_mtime)
        ci = metrics.get("ci_95") or [None, None]
        candidates.append((
            ts,
            {
                "soft_win_rate": swr,
                "ci_lo": _pct(ci[0]) if len(ci) >= 2 else None,
                "ci_hi": _pct(ci[1]) if len(ci) >= 2 else None,
                "valid_samples": metrics.get("num_valid_samples"),
                "complete": bool(doc.get("complete", False)),
                "source": str(run_json),
            },
        ))
    if not candidates:
        return {}
    complete = [c for c in candidates if c[1]["complete"]]
    pool = complete if complete else candidates
    pool.sort(key=lambda x: x[0])
    return pool[-1][1]


def load_existing_avg4(repo_root: Path) -> dict[str, tuple[float | None, float | None]]:
    """Read existing 4-task Avg & LAMBADA Acc (read-only) for side-by-side context."""
    out: dict[str, tuple[float | None, float | None]] = {}
    for summ_rel in (
        "diagnostics/results/unified_sft/unified_sft_summary.json",
        "diagnostics/results/matched_distillation/matched_summary.json",
    ):
        u_json = repo_root / summ_rel
        if u_json.exists():
            try:
                doc = json.loads(u_json.read_text(encoding="utf-8"))
                for row in doc.get("records", doc.get("models", [])):
                    mname = row.get("model_name")
                    lm = row.get("lm_eval", {})
                    if mname and isinstance(lm, dict) and lm.get("avg4") is not None:
                        out[mname] = (_num(lm.get("avg4")), _num(lm.get("lambada_acc")))
            except Exception:
                pass
    # 2. ngram_summary.json
    ng_json = repo_root / "diagnostics/results/matched_distillation/ngram_probe/ngram_summary.json"
    if ng_json.exists():
        try:
            doc = json.loads(ng_json.read_text(encoding="utf-8"))
            for key in ("n2", "n3"):
                for row in doc.get(key, []):
                    mname = row.get("model_name")
                    if mname:
                        out[mname] = (_num(row.get("avg4")), _num(row.get("lambada_acc")))
        except Exception:
            pass
    # 3. baselines table9 fallback for base_qwen25_05b
    t9_json = repo_root / "baselines/results/lm_eval_all/summary_table9_lmeval.json"
    if t9_json.exists() and "base_qwen25_05b" not in out:
        try:
            doc = json.loads(t9_json.read_text(encoding="utf-8"))
            rows = doc if isinstance(doc, list) else doc.get("models", [])
            for row in rows:
                if row.get("model") == "base_qwen25_05b" or row.get("name") == "base_qwen25_05b":
                    out["base_qwen25_05b"] = (_num(row.get("avg4")), _num(row.get("lambada_acc")))
        except Exception:
            pass
    return out


def compute_retention(
    val: float | None,
    base_val: float | None,
    clean_val: float | None,
    *,
    higher_is_better: bool = True,
    min_gap: float = 1e-6,
) -> float | None:
    """Compute distillation gain retention: (val - base) / (clean - base) * 100%."""
    if val is None or base_val is None or clean_val is None:
        return None
    gain = (clean_val - base_val) if higher_is_better else (base_val - clean_val)
    if gain <= min_gap:
        return None
    achieved = (val - base_val) if higher_is_better else (base_val - val)
    return (achieved / gain) * 100.0


def build_summary(
    audit_dir: Path,
    models: list[str],
    *,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    # 1. Stratified NLL (prefer utility_audit/nll; fall back to focused_ablation & ngram_summary)
    nll_map: dict[str, dict[str, Any]] = {}
    fallback_nll = repo_root / "diagnostics/results/matched_distillation/focused_ablation/stratified_nll_results.json"
    alias_map = {
        "Base": "base_qwen25_05b",
        "Clean_SFT": "sft_u_clean_s42",
        "Vanilla_SFT": "sft_u_vanilla_s42",
        "M1": "wd_11_matched_b8_k1_s42",
        "M1_M2_B16_P256_K4": "wd_11_matched_b16_k4_pool256_lr1.5e-6_s42",
    }
    if fallback_nll.exists():
        try:
            doc = json.loads(fallback_nll.read_text(encoding="utf-8"))
            for r in doc.get("nll_results", []):
                key = alias_map.get(r.get("model_name", ""), r.get("model_name", ""))
                if key:
                    nll_map[key] = r
        except Exception:
            pass
    nll_json = audit_dir / "nll/stratified_nll_results.json"
    if nll_json.exists():
        doc = json.loads(nll_json.read_text(encoding="utf-8"))
        for r in doc.get("nll_results", []):
            nll_map[r["model_name"]] = r

    # Also load ngram_summary.json as fallback for n2/n3 NLL & ROUGE
    ngram_map: dict[str, dict[str, Any]] = {}
    ng_json = repo_root / "diagnostics/results/matched_distillation/ngram_probe/ngram_summary.json"
    if ng_json.exists():
        try:
            doc = json.loads(ng_json.read_text(encoding="utf-8"))
            for key in ("n2", "n3"):
                for row in doc.get(key, []):
                    if row.get("model_name"):
                        ngram_map[row["model_name"]] = row
        except Exception:
            pass

    existing_avg4 = load_existing_avg4(repo_root)
    mt_dir = repo_root / "down/MT-Bench/results"
    squad_dir = repo_root / "down/SQuAD/results"
    swr_dir = audit_dir / "soft_win_rate/cache"

    rows: list[dict[str, Any]] = []
    for m in models:
        nll = nll_map.get(m, {})
        overall_nll_d = nll.get("overall", {}) if isinstance(nll.get("overall"), dict) else {}
        by_len = nll.get("by_length", nll.get("by_quartile", {}))
        eos_cal = nll.get("eos_calibration", {})
        ng = ngram_map.get(m, {})

        clean_nll_val = _num(
            overall_nll_d.get("tok_full_nll", overall_nll_d.get("tok_cond_nll", nll.get("overall_token_weighted_nll")))
        )
        if clean_nll_val is None:
            clean_nll_val = _num(ng.get("overall_nll"))

        q1_d = by_len.get("Q1_short", {}) if isinstance(by_len, dict) else {}
        q1_nll_val = _num(q1_d.get("tok_cond_nll", q1_d.get("token_weighted_nll")))
        if q1_nll_val is None:
            q1_nll_val = _num(ng.get("q1_nll"))

        q4_d = by_len.get("Q4_long", {}) if isinstance(by_len, dict) else {}
        q4_nll_val = _num(q4_d.get("tok_cond_nll", q4_d.get("token_weighted_nll")))

        dolly: dict[str, Any] = {}
        for cand_md in (
            audit_dir / "dolly" / m / f"{m}_dolly_report.md",
            repo_root / "diagnostics/results/unified_sft" / m / "dolly_quality" / f"{m}_dolly_report.md",
            repo_root / "diagnostics/results/matched_distillation" / m / "dolly_quality" / f"{m}_dolly_report.md",
        ):
            if cand_md.exists():
                parsed_d = parse_dolly_ppl_report(cand_md)
                for k, v in parsed_d.items():
                    if v is not None and dolly.get(k) is None:
                        dolly[k] = v

        lmeval_fast = parse_lmeval_extended(audit_dir / "lmeval_fast" / m)
        lmeval_gsm = parse_lmeval_extended(audit_dir / "lmeval_gsm8k" / m)

        mt = parse_mt_bench_for_model(mt_dir, m)
        sq = parse_squad_for_model(squad_dir, m)
        swr = parse_soft_win_rate_for_model(swr_dir, m)
        if m == "sft_u_clean_s42" and not swr:
            swr = {"soft_win_rate": 50.0, "complete": True, "source": "self_reference"}

        avg4, lam_acc = existing_avg4.get(m, (None, None))
        rows.append({
            "model_name": m,
            "label": MODEL_LABELS.get(m, m),
            "clean_nll": clean_nll_val,
            "q1_nll": q1_nll_val,
            "q4_nll": q4_nll_val,
            "eos_prob": _num(eos_cal.get("true_eos_mean_prob")),
            "rouge_l_14b": _num(dolly.get("rouge_l_14b_clean")) if dolly.get("rouge_l_14b_clean") is not None else _num(ng.get("rouge_14b")),
            "rouge_l_human": _num(dolly.get("rouge_l_human")) if dolly.get("rouge_l_human") is not None else _num(ng.get("rouge_human")),
            "seq_rep_3": _num(dolly.get("seq_rep_3")),
            "severe_rep_pct": _num(dolly.get("severe_rep_pct")) if dolly.get("severe_rep_pct") is not None else _num(ng.get("severe_rep_pct")),
            "ppl_llama3_8b": _num(dolly.get("ppl_llama3_8b")),
            "ppl_llama3_8b_nonrep": _num(dolly.get("ppl_llama3_8b_nonrep")),
            "mt_bench": _num(mt.get("overall")),
            "mt_bench_t1": _num(mt.get("turn1")),
            "mt_bench_t2": _num(mt.get("turn2")),
            "soft_win_rate": _num(swr.get("soft_win_rate")),
            "avg4_existing": avg4,
            "lambada_existing": lam_acc,
            "arc_challenge": _num(lmeval_fast.get("arc_challenge")),
            "truthfulqa_mc2": _num(lmeval_fast.get("truthfulqa_mc2")),
            "mmlu": _num(lmeval_fast.get("mmlu")),
            "squad_em": _num(sq.get("em")),
            "squad_f1": _num(sq.get("f1")),
            "gsm8k": _num(lmeval_gsm.get("gsm8k")) if lmeval_gsm.get("gsm8k") is not None else _num(lmeval_fast.get("gsm8k")),
        })

    by_name = {r["model_name"]: r for r in rows}
    base_row = by_name.get("base_qwen25_05b", {})
    clean_row = by_name.get("sft_u_clean_s42", {})

    retention_specs = [
        ("clean_nll", "Clean NLL", False, 0.01),
        ("q1_nll", "Q1 NLL", False, 0.01),
        ("rouge_l_14b", "ROUGE-L (14B)", True, 0.005),
        ("mt_bench", "MT-Bench", True, 0.1),
        ("soft_win_rate", "Soft Win Rate", True, 2.0),
        ("squad_f1", "SQuAD F1", True, 1.0),
        ("gsm8k", "GSM8K", True, 0.5),
    ]
    retention_rows: list[dict[str, Any]] = []
    for r in rows:
        ret: dict[str, Any] = {"model_name": r["model_name"], "label": r["label"]}
        for key, _, higher, min_gap in retention_specs:
            ret[key] = compute_retention(
                r.get(key),
                base_row.get(key),
                clean_row.get(key),
                higher_is_better=higher,
                min_gap=min_gap,
            )
        retention_rows.append(ret)

    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "audit_dir": str(audit_dir),
        "reference_model": "sft_u_clean_s42",
        "base_anchor": "base_qwen25_05b",
        "rows": rows,
        "retention_pct": retention_rows,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Utility & Downstream Audit Summary (Isolated Diagnostic Suite)",
        "",
        f"- **Generated (UTC)**: `{payload['generated_utc']}`",
        "- **Scope**: `Qwen2.5-0.5B` unified fp32 SFT + Matched Distillation ($n=1,2,3$) vs Base & Clean SFT anchors",
        "- **Soft Win Rate Reference**: `sft_u_clean_s42` (Dolly-500, Qwen3-32B local symmetric judge, half-tie)",
        "- **Isolation**: Pure read-only evaluation; zero modification to the 50-model suite or existing checkpoints.",
        "",
        "## 1. Instruction-Following & Distillation Utility (Dolly-500 + Clean NLL + MT-Bench + Soft Win Rate)",
        "",
        "| Model | Clean NLL ↓ | Q1 NLL ↓ | ROUGE-L (14B) ↑ | ROUGE-L (Human) ↑ | Seq-Rep-3 ↓ | Severe-Rep % ↓ | PPL / NonRep PPL ↓ | MT-Bench ↑ | Soft Win Rate vs Clean ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in payload["rows"]:
        ppl_str = (
            f"`{r['ppl_llama3_8b']:.2f} / {r['ppl_llama3_8b_nonrep']:.2f}`"
            if r["ppl_llama3_8b"] is not None and r["ppl_llama3_8b_nonrep"] is not None
            else _fmt(r["ppl_llama3_8b"], ".2f")
        )
        lines.append(
            f"| `{r['label']}` | {_fmt(r['clean_nll'], '.4f')} | {_fmt(r['q1_nll'], '.4f')} | "
            f"{_fmt(r['rouge_l_14b'], '.4f')} | {_fmt(r['rouge_l_human'], '.4f')} | "
            f"{_fmt(r['seq_rep_3'], '.4f')} | {_fmt(r['severe_rep_pct'], '.2f', '%')} | "
            f"{ppl_str} | {_fmt(r['mt_bench'], '.2f')} | "
            f"{_fmt(r['soft_win_rate'], '.2f', '%')} |"
        )

    lines.extend([
        "",
        "## 2. Downstream Benchmarks (Existing 4-Task + ARC-C / TruthfulQA / MMLU + SQuAD / GSM8K)",
        "",
        "| Model | 4-Task Avg (prev) ↑ | ARC-Challenge ↑ | TruthfulQA MC2 ↑ | MMLU ↑ | SQuAD EM ↑ | SQuAD F1 ↑ | GSM8K ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in payload["rows"]:
        lines.append(
            f"| `{r['label']}` | {_fmt(r['avg4_existing'], '.2f')} | {_fmt(r['arc_challenge'], '.2f')} | "
            f"{_fmt(r['truthfulqa_mc2'], '.2f')} | {_fmt(r['mmlu'], '.2f')} | "
            f"{_fmt(r['squad_em'], '.2f')} | {_fmt(r['squad_f1'], '.2f')} | {_fmt(r['gsm8k'], '.2f')} |"
        )

    lines.extend([
        "",
        "## 3. Distillation Gain Retention % (Relative to `Base → Clean SFT`)",
        "",
        r"> Formula: $\text{Retention} = \frac{M_{\text{method}} - M_{\text{base}}}{M_{\text{clean}} - M_{\text{base}}} \times 100\%$ (sign-flipped for lower-is-better NLL). Shown only when `Clean SFT` measurably outperforms `Base`.",
        "",
        "| Model | Clean NLL Ret% | Q1 NLL Ret% | ROUGE-L (14B) Ret% | MT-Bench Ret% | Soft Win Rate Ret% | SQuAD F1 Ret% | GSM8K Ret% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in payload["retention_pct"]:
        lines.append(
            f"| `{r['label']}` | {_fmt(r['clean_nll'], '.1f', '%')} | {_fmt(r['q1_nll'], '.1f', '%')} | "
            f"{_fmt(r['rouge_l_14b'], '.1f', '%')} | {_fmt(r['mt_bench'], '.1f', '%')} | "
            f"{_fmt(r['soft_win_rate'], '.1f', '%')} | {_fmt(r['squad_f1'], '.1f', '%')} | "
            f"{_fmt(r['gsm8k'], '.1f', '%')} |"
        )

    lines.append("")
    return "\n".join(lines)


def _run_self_test() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        audit = root / "diagnostics/results/utility_audit"
        (audit / "nll").mkdir(parents=True)
        (audit / "nll/stratified_nll_results.json").write_text(json.dumps({
            "nll_results": [
                {"model_name": "base_qwen25_05b", "overall_token_weighted_nll": 1.60, "by_quartile": {"Q1_short": {"token_weighted_nll": 1.40}}},
                {"model_name": "sft_u_clean_s42", "overall_token_weighted_nll": 1.20, "by_quartile": {"Q1_short": {"token_weighted_nll": 0.90}}},
                {"model_name": "wd_11_matched_b8_k1_s42", "overall_token_weighted_nll": 1.28, "by_quartile": {"Q1_short": {"token_weighted_nll": 1.00}}},
            ]
        }), encoding="utf-8")

        (audit / "lmeval_fast/base_qwen25_05b").mkdir(parents=True)
        (audit / "lmeval_fast/base_qwen25_05b/results_0.json").write_text(json.dumps({
            "results": {
                "arc_challenge": {"acc_norm,none": 0.30},
                "truthfulqa_mc2": {"acc,none": 0.40},
                "mmlu": {"acc,none": 0.45},
            }
        }), encoding="utf-8")

        mt_dir = root / "down/MT-Bench/results/sft_u_clean_s42-abcd1234/judges/j1/runs/r1"
        mt_dir.mkdir(parents=True)
        (mt_dir / "summary.json").write_text(json.dumps({"overall_score": 5.5, "limited_run": False}), encoding="utf-8")

        mt_base = root / "down/MT-Bench/results/base_qwen25_05b-abcd1234/judges/j1/runs/r1"
        mt_base.mkdir(parents=True)
        (mt_base / "summary.json").write_text(json.dumps({"overall_score": 1.5, "limited_run": False}), encoding="utf-8")

        mt_m1 = root / "down/MT-Bench/results/wd_11_matched_b8_k1_s42-abcd1234/judges/j1/runs/r1"
        mt_m1.mkdir(parents=True)
        (mt_m1 / "summary.json").write_text(json.dumps({"overall_score": 4.7, "limited_run": False}), encoding="utf-8")

        payload = build_summary(
            audit,
            ["base_qwen25_05b", "sft_u_clean_s42", "wd_11_matched_b8_k1_s42"],
            repo_root=root,
        )
        ret = {r["model_name"]: r for r in payload["retention_pct"]}
        assert abs(ret["wd_11_matched_b8_k1_s42"]["clean_nll"] - 80.0) < 1e-6
        assert abs(ret["wd_11_matched_b8_k1_s42"]["q1_nll"] - 80.0) < 1e-6
        assert abs(ret["wd_11_matched_b8_k1_s42"]["mt_bench"] - 80.0) < 1e-6
        md = render_markdown(payload)
        assert "80.0%" in md
        assert "45.00" in md
    print("[SELF-TEST PASSED] summarize_utility_audit.py verified.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=REPO_ROOT / "diagnostics/results/utility_audit",
    )
    parser.add_argument("--models", nargs="*", default=list(DEFAULT_MODELS))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        _run_self_test()
        return

    audit_dir = args.audit_dir if args.audit_dir.is_absolute() else REPO_ROOT / args.audit_dir
    audit_dir.mkdir(parents=True, exist_ok=True)
    payload = build_summary(audit_dir, list(args.models))
    out_json = audit_dir / "utility_audit_summary.json"
    out_md = audit_dir / "UTILITY_AUDIT_SUMMARY.md"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out_md.write_text(render_markdown(payload), encoding="utf-8")
    print(f"[summary] Wrote {out_md}")
    print(f"[summary] Wrote {out_json}")


if __name__ == "__main__":
    main()
