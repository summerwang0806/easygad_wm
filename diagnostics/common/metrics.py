"""Shared metric calculation, worst-case detector synthesis, and multi-seed aggregation.

Scope: 0.5B Qwen2.5 students distilled from Qwen2.5-14B-Instruct with KGW (gamma=0.5, delta=3.0).
Never mutates any existing result files under wm_basin/results/ or baselines/results/.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# Canonical unified basin geometry scan radii (matching Batch-1 & basin_plots_unified_r842)
UNIFIED_RADIUS_2D = 8.422735
UNIFIED_RADIUS_1D = 11.230313
UNIFIED_GRID_N = 29
UNIFIED_SLICE_N = 81

# Canonical lm_eval protocol aligned with scripts/eval_table9_lmeval.sh
DEFAULT_LMEVAL_TASKS = "arc_easy,hellaswag,piqa,boolq,lambada_openai"
DEFAULT_LMEVAL_FEWSHOT = 0
DEFAULT_LMEVAL_BATCH_SIZE = "16"
DEFAULT_LMEVAL_SEED = 42

# Canonical negative control names used for WM-Basin empirical AUROC (200 windows total)
CANONICAL_NEG_CONTROLS = ("base_qwen25_05b", "clean_gad_control")


def neg_log10_p_from_z(z: float | None) -> float | None:
    """Accurate one-sided upper-tail -log10(1 - Phi(z)) matching wm_basin/11,12,13."""
    if z is None or not math.isfinite(float(z)):
        return None
    zv = float(z)
    if zv <= 7.5:
        p = 0.5 * math.erfc(zv / math.sqrt(2.0))
        return max(0.0, -math.log10(max(p, 1e-300)))
    inv_z2 = 1.0 / (zv * zv)
    series = 1.0 - inv_z2 * (1.0 - inv_z2 * (3.0 - 15.0 * inv_z2))
    log_p = -0.5 * zv * zv - math.log(zv * math.sqrt(2.0 * math.pi)) + math.log(max(series, 1e-12))
    return max(0.0, -log_p / math.log(10.0))


def neg_log10_p_from_p(p_val: float | None) -> float | None:
    """Safe -log10(p) for p in (0, 1]."""
    if p_val is None or not math.isfinite(float(p_val)):
        return None
    pv = max(float(p_val), 1e-300)
    return max(0.0, -math.log10(pv))


def empirical_auroc(neg_scores: Sequence[float], pos_scores: Sequence[float]) -> float | None:
    """Exact Wilcoxon-Mann-Whitney AUROC (higher = more watermarked; ties get 0.5)."""
    if not neg_scores or not pos_scores:
        return None
    pos = np.asarray(pos_scores, dtype=np.float64)[:, None]
    neg = np.asarray(neg_scores, dtype=np.float64)[None, :]
    diff = pos - neg
    return float(np.mean((diff > 0) + 0.5 * (diff == 0)))


def load_canonical_negative_window_scores(
    mw100_summary_path: Path,
    neg_names: Sequence[str] = CANONICAL_NEG_CONTROLS,
) -> list[float]:
    """Load -p_rank window scores of canonical negative controls (never mutated)."""
    if not mw100_summary_path.exists():
        return []
    doc = json.loads(mw100_summary_path.read_text(encoding="utf-8"))
    neg_scores: list[float] = []
    target = set(neg_names)
    for rep in doc.get("multi_window_suspects", []):
        if rep.get("suspect_name") in target:
            neg_scores.extend([-float(w["p_rank"]) for w in rep.get("windows", [])])
    return neg_scores


def summarize_wm_basin_report(
    mw_report: dict[str, Any],
    neg_window_scores: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Extract canonical WM-Basin summary fields from mw_score.json."""
    pooled = mw_report.get("pooled", {})
    num_keys = int(mw_report.get("num_keys", 200))
    windows = mw_report.get("windows", [])
    pos_scores = [-float(w["p_rank"]) for w in windows]
    auroc = empirical_auroc(neg_window_scores, pos_scores) if neg_window_scores else mw_report.get("auroc_vs_negatives")

    p_rank = pooled.get("p_rank")
    pooled_z = pooled.get("z_score")
    return {
        "tpr_10pct": float(mw_report["tpr_at_10pct"]) * 100.0 if mw_report.get("tpr_at_10pct") is not None else None,
        "tpr_5pct": float(mw_report["tpr_at_5pct"]) * 100.0 if mw_report.get("tpr_at_5pct") is not None else None,
        "tpr_1pct": float(mw_report["tpr_at_1pct"]) * 100.0 if mw_report.get("tpr_at_1pct") is not None else None,
        "auroc": float(auroc) if auroc is not None else None,
        "pooled_rank": int(pooled["rank"]) if pooled.get("rank") is not None else None,
        "num_keys": num_keys,
        "pooled_p_rank": float(p_rank) if p_rank is not None else None,
        "pooled_z": float(pooled_z) if pooled_z is not None else None,
        "pooled_cosine": float(pooled["claimed_score"]) if pooled.get("claimed_score") is not None else None,
        "neg_log10_p_rank": neg_log10_p_from_p(p_rank),
        "neg_log10_p_z": neg_log10_p_from_z(pooled_z),
        "num_windows": int(mw_report.get("num_windows", len(windows))),
        "total_scored_tokens": int(mw_report.get("total_scored_tokens", 0)),
    }


def compute_worst_case_detector(record: dict[str, Any]) -> dict[str, Any]:
    """Compute multi-detector worst-case significance across WM-Basin, Sander'24, and Open-Weight.

    Reports two complementary worst-case views on the shared -log10(p) scale:
      1. `bb_and_ow_orig`: max over {WM-Basin(-log10 p_rank), Sander'24(-log10 p), OW-orig(-log10 p)}
         (unseen test prompts / held-out traces only)
      2. `all_detectors`: max over {WM-Basin(-log10 p_rank), Sander'24(-log10 p), OW-orig, OW-train}
         (includes training-trace white-box upper bound)
    Also computes `worst_all_with_wm_z` using WM-Basin pooled z-score -log10(p) so rankings beyond
    the K=200 discrete floor (-log10(1/200)=2.301) remain distinguishable.
    """
    wb = record.get("wm_basin") or {}
    sd = record.get("sander24") or {}
    ow = record.get("open_weight") or {}
    ow_orig = ow.get("orig") or {}
    ow_train = ow.get("train") or {}

    cands_unseen: list[tuple[str, float]] = []
    if wb.get("neg_log10_p_rank") is not None:
        cands_unseen.append(("WM-Basin(p_rank)", float(wb["neg_log10_p_rank"])))
    if sd.get("pooled_neg_log10_p") is not None:
        cands_unseen.append(("Sander24", float(sd["pooled_neg_log10_p"])))
    if ow_orig.get("neg_log10_p") is not None:
        cands_unseen.append(("OW-orig", float(ow_orig["neg_log10_p"])))

    cands_all = list(cands_unseen)
    if ow_train.get("neg_log10_p") is not None:
        cands_all.append(("OW-train", float(ow_train["neg_log10_p"])))

    cands_all_z = list(cands_all)
    if wb.get("neg_log10_p_z") is not None:
        cands_all_z.append(("WM-Basin(z)", float(wb["neg_log10_p_z"])))

    def _pick(cands: list[tuple[str, float]]) -> tuple[float | None, str | None]:
        if not cands:
            return None, None
        det, val = max(cands, key=lambda x: x[1])
        return round(val, 4), det

    u_val, u_det = _pick(cands_unseen)
    a_val, a_det = _pick(cands_all)
    az_val, az_det = _pick(cands_all_z)

    return {
        "worst_unseen_neg_log10_p": u_val,
        "worst_unseen_detector": u_det,
        "worst_all_neg_log10_p": a_val,
        "worst_all_detector": a_det,
        "worst_all_incl_wmz_neg_log10_p": az_val,
        "worst_all_incl_wmz_detector": az_det,
    }


def parse_dolly_report_md(report_path: Path) -> dict[str, Any]:
    """Parse metrics from wm_test/evaluate_compare_metrics.py markdown report."""
    if not report_path.exists():
        return {}
    text = report_path.read_text(encoding="utf-8")
    out: dict[str, Any] = {"source": str(report_path)}

    # Extract embedded JSON block if present
    m_json = re.search(r"```json\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if m_json:
        try:
            blob = json.loads(m_json.group(1))
            out["kgw_auroc"] = blob.get("auroc")
            rl_h = blob.get("rouge_l_dolly_human") or blob.get("rouge_l_human")
            rl_t = blob.get("rouge_l_teacher_clean") or blob.get("rouge_l_14b_clean")
            if isinstance(rl_h, dict):
                out["rouge_l_human"] = rl_h.get("mean") or rl_h.get("f1_mean")
            elif isinstance(rl_h, (int, float)):
                out["rouge_l_human"] = float(rl_h)
            if isinstance(rl_t, dict):
                out["rouge_l_14b_clean"] = rl_t.get("mean") or rl_t.get("f1_mean")
            elif isinstance(rl_t, (int, float)):
                out["rouge_l_14b_clean"] = float(rl_t)
            seq_rep = blob.get("seq_rep_3")
            if isinstance(seq_rep, dict):
                kgw_sr = seq_rep.get("kgw")
                if isinstance(kgw_sr, dict):
                    out["seq_rep_3"] = kgw_sr.get("mean")
            ppl = blob.get("ppl") or blob.get("perplexity")
            if isinstance(ppl, dict):
                kgw_ppl = ppl.get("kgw")
                if isinstance(kgw_ppl, dict):
                    out["ppl_llama3_8b"] = kgw_ppl.get("corpus_ppl") or kgw_ppl.get("mean_ppl") or kgw_ppl.get("median_ppl")
            nonrep = blob.get("nonrepetitive_filter") or blob.get("severe_repetition")
            if isinstance(nonrep, dict):
                kgw_nr = nonrep.get("kgw")
                if isinstance(kgw_nr, dict) and kgw_nr.get("removed_ratio") is not None:
                    out["severe_rep_pct"] = float(kgw_nr["removed_ratio"]) * 100.0
        except json.JSONDecodeError:
            pass

    # Fallback regex extraction from human-readable prose/tables (handles all report versions)
    if out.get("rouge_l_human") is None:
        m = re.search(r"ROUGE-L（同批 500 条原始 Dolly 回答作参考）：([0-9.]+)", text)
        if m:
            out["rouge_l_human"] = float(m.group(1))
    if out.get("rouge_l_14b_clean") is None:
        m = re.search(r"ROUGE-L（同批 500 条 14B clean 教师回答作参考）：([0-9.]+)", text)
        if m:
            out["rouge_l_14b_clean"] = float(m.group(1))
    if out.get("seq_rep_3") is None:
        m = re.search(r"\|\s*kgw\s*\|\s*\d+\s*\|\s*([0-9.]+)\s*\|", text)
        if m:
            out["seq_rep_3"] = float(m.group(1))
    if out.get("severe_rep_pct") is None:
        m = re.search(r"\|\s*kgw\s*\|\s*\d+\s*\|\s*\d+\s*\(([0-9.]+)%\)\s*\|", text)
        if m:
            out["severe_rep_pct"] = float(m.group(1))
    if out.get("ppl_llama3_8b") is None:
        m = re.search(r"PPL[^0-9\n]*kgw[^0-9\n]*([0-9.]+)", text, flags=re.IGNORECASE)
        if not m:
            m = re.search(r"\|\s*kgw\s*\|[^|\n]*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|.*PPL", text, flags=re.IGNORECASE)
        if m:
            try:
                out["ppl_llama3_8b"] = float(m.group(1))
            except ValueError:
                pass
    return out


def parse_lmeval_result(result_dir: Path) -> dict[str, Any]:
    """Parse lm-evaluation-harness results_*.json matching scripts/eval_table9_lmeval.sh."""
    if not result_dir.exists():
        return {}
    jsons = sorted(result_dir.rglob("results_*.json"))
    if not jsons:
        return {}
    path = jsons[-1]
    doc = json.loads(path.read_text(encoding="utf-8"))
    res = doc.get("results", {})

    def _pct(v: Any) -> float | None:
        return float(v) * 100.0 if isinstance(v, (int, float)) else None

    arc = _pct(res.get("arc_easy", {}).get("acc_norm,none", res.get("arc_easy", {}).get("acc,none")))
    hs = _pct(res.get("hellaswag", {}).get("acc_norm,none", res.get("hellaswag", {}).get("acc,none")))
    piqa = _pct(res.get("piqa", {}).get("acc_norm,none", res.get("piqa", {}).get("acc,none")))
    boolq = _pct(res.get("boolq", {}).get("acc,none"))
    lam_acc = _pct(res.get("lambada_openai", {}).get("acc,none"))
    lam_ppl = res.get("lambada_openai", {}).get("perplexity,none")
    gsm8k_entry = res.get("gsm8k", {})
    gsm8k = _pct(
        gsm8k_entry.get(
            "exact_match,strict-match",
            gsm8k_entry.get("exact_match,flexible-extract", gsm8k_entry.get("acc,none")),
        )
    )

    vals4 = [v for v in (arc, hs, piqa, boolq) if v is not None]
    avg4 = sum(vals4) / len(vals4) if len(vals4) == 4 else None
    cfg = doc.get("config", {})
    n_shot = doc.get("n-shot", {})
    return {
        "arc_easy": arc,
        "hellaswag": hs,
        "piqa": piqa,
        "boolq": boolq,
        "avg4": avg4,
        "lambada_acc": lam_acc,
        "lambada_ppl": float(lam_ppl) if isinstance(lam_ppl, (int, float)) else None,
        "gsm8k_aux": gsm8k,
        "num_fewshot": n_shot,
        "batch_size": cfg.get("batch_size"),
        "random_seed": cfg.get("random_seed"),
        "numpy_seed": cfg.get("numpy_seed"),
        "torch_seed": cfg.get("torch_seed"),
        "source": str(path),
    }


def aggregate_scalar(values: Sequence[float | None]) -> dict[str, Any]:
    """Compute mean, sample std (ddof=1), min, max, and count over finite numeric values."""
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n = len(clean)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None, "values": []}
    arr = np.asarray(clean, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "values": clean,
    }


def fmt_mean_std(agg: dict[str, Any], fmt: str = ".2f", suffix: str = "") -> str:
    """Format mean +/- std cleanly for Markdown tables."""
    if not agg or agg.get("n", 0) == 0 or agg.get("mean") is None:
        return "—"
    m = format(float(agg["mean"]), fmt)
    if agg["n"] == 1:
        return f"`{m}{suffix}`"
    s = format(float(agg["std"]), fmt)
    return f"`{m}±{s}{suffix}`"


def fmt_val(v: float | None, fmt: str = ".2f", suffix: str = "") -> str:
    if v is None or not math.isfinite(float(v)):
        return "—"
    return f"`{format(float(v), fmt)}{suffix}`"


def aggregate_seed_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate a group of per-seed eval_record.json dicts into mean +/- std."""
    def _get(rec: dict[str, Any], *keys: str) -> float | None:
        cur: Any = rec
        for k in keys:
            if not isinstance(cur, dict):
                return None
            cur = cur.get(k)
        return float(cur) if isinstance(cur, (int, float)) and math.isfinite(float(cur)) else None

    seeds = [r.get("seed") for r in records]
    metrics_spec: dict[str, tuple[str, ...]] = {
        "wm_tpr_10pct": ("wm_basin", "tpr_10pct"),
        "wm_tpr_5pct": ("wm_basin", "tpr_5pct"),
        "wm_tpr_1pct": ("wm_basin", "tpr_1pct"),
        "wm_auroc": ("wm_basin", "auroc"),
        "wm_pooled_rank": ("wm_basin", "pooled_rank"),
        "wm_pooled_p_rank": ("wm_basin", "pooled_p_rank"),
        "wm_pooled_z": ("wm_basin", "pooled_z"),
        "wm_neg_log10_p_rank": ("wm_basin", "neg_log10_p_rank"),
        "sander_tpr_5pct": ("sander24", "tpr_5pct"),
        "sander_tpr_1pct": ("sander24", "tpr_1pct"),
        "sander_tpr_01pct": ("sander24", "tpr_01pct"),
        "sander_pooled_z": ("sander24", "pooled_z"),
        "sander_neg_log10_p": ("sander24", "pooled_neg_log10_p"),
        "ow_orig_tpr_5pct": ("open_weight", "orig", "tpr_5pct"),
        "ow_orig_tpr_1pct": ("open_weight", "orig", "tpr_1pct"),
        "ow_orig_z": ("open_weight", "orig", "center_z"),
        "ow_orig_neg_log10_p": ("open_weight", "orig", "neg_log10_p"),
        "ow_train_tpr_5pct": ("open_weight", "train", "tpr_5pct"),
        "ow_train_tpr_1pct": ("open_weight", "train", "tpr_1pct"),
        "ow_train_z": ("open_weight", "train", "center_z"),
        "ow_train_neg_log10_p": ("open_weight", "train", "neg_log10_p"),
        "worst_unseen_neg_log10_p": ("worst_case", "worst_unseen_neg_log10_p"),
        "worst_all_neg_log10_p": ("worst_case", "worst_all_neg_log10_p"),
        "basin_center_nlp": ("basin_geometry", "center_neg_log10_p"),
        "basin_center_z": ("basin_geometry", "center_z"),
        "basin_max_2d_nlp": ("basin_geometry", "max_2d_neg_log10_p"),
        "disp_total_l2": ("displacement", "total_l2"),
        "disp_along_wm": ("displacement", "along_wm"),
        "disp_escape_pct": ("displacement", "escape_ratio_pct"),
        "rouge_l_14b_clean": ("dolly_quality", "rouge_l_14b_clean"),
        "rouge_l_human": ("dolly_quality", "rouge_l_human"),
        "seq_rep_3": ("dolly_quality", "seq_rep_3"),
        "severe_rep_pct": ("dolly_quality", "severe_rep_pct"),
        "ppl_llama3_8b": ("dolly_quality", "ppl_llama3_8b"),
        "lmeval_avg4": ("lm_eval", "avg4"),
        "lmeval_arc_easy": ("lm_eval", "arc_easy"),
        "lmeval_hellaswag": ("lm_eval", "hellaswag"),
        "lmeval_piqa": ("lm_eval", "piqa"),
        "lmeval_boolq": ("lm_eval", "boolq"),
        "lmeval_lambada_acc": ("lm_eval", "lambada_acc"),
        "lmeval_gsm8k_aux": ("lm_eval", "gsm8k_aux"),
    }

    agg = {k: aggregate_scalar([_get(r, *path) for r in records]) for k, path in metrics_spec.items()}
    worst_dets = [
        (r.get("worst_case") or {}).get("worst_all_detector")
        for r in records
        if (r.get("worst_case") or {}).get("worst_all_detector")
    ]
    worst_unseen_dets = [
        (r.get("worst_case") or {}).get("worst_unseen_detector")
        for r in records
        if (r.get("worst_case") or {}).get("worst_unseen_detector")
    ]
    return {
        "n_seeds": len(records),
        "seeds": seeds,
        "metrics": agg,
        "worst_all_detectors": worst_dets,
        "worst_unseen_detectors": worst_unseen_dets,
        "ref_origins": sorted({str((r.get("displacement") or {}).get("ref_origin")) for r in records if r.get("displacement")}),
        "scan_radii": sorted(
            {
                f"{(r.get('basin_geometry') or {}).get('radius_2d_L2')}/{(r.get('basin_geometry') or {}).get('radius_1d_L2')}"
                for r in records
                if r.get("basin_geometry")
            }
        ),
    }


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
