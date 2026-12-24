"""Strict, read-only screening on the common Table 23 / Table 16 columns.

These are exploratory scores on the existing evaluation sets. No extra LAMBADA
term (already in avg5), no imputation of missing results and no judge/SQuAD
scores in the ranking. All detection gates are those of m3u_search, applied to
each run before averaging. In particular Dolly OW_orig is reported only (n=1
has legacy vs current windows), and Math n=3 M1+M2 itself exceeds the 10% TPR
threshold. Do not interpret passing the gate as matching every control.
"""
from __future__ import annotations

import json
import math as _math
from pathlib import Path
from statistics import fmean

RESULTS = Path(__file__).resolve().parents[1] / "results"
MANUAL = ("pb_A_w05", "pb_B_w05", "pb_B_w03")

# Column: (Table M1+M2 n=1,2,3 anchors, signed scale, displayed decimals, weight).
# Use the previous search's units. Each domain averages its independent metrics.
# Dolly full and first-quartile NLL share one vote.
METRICS = {
    "dolly": {
        "clean_nll": ((1.2642, 1.2752, 1.2853), -0.015, 4, 0.5),
        "q1_nll": ((0.9560, 0.9764, 0.9920), -0.015, 4, 0.5),
        "severe_rep_pct": ((5.6, 10.2, 3.0), -3, 1, 1),
        "rouge_14b": ((0.273, 0.255, 0.267), 0.010, 3, 1),
        "avg5": ((58.80, 58.72, 59.19), 0.50, 2, 1),
    },
    "math": {
        "chat_gsm8k": ((38.59, 40.33, 40.41), 2, 2, 1),
        "chat_svamp": ((51.40, 56.50, 51.50), 2, 2, 1),
        "comp_gsm8k": ((42.46, 40.94, 42.84), 2, 2, 1),
        "comp_svamp": ((58.20, 59.70, 57.30), 2, 2, 1),
        "math500": ((21.00, 20.60, 20.60), 1.5, 2, 1),
        "clean_nll": ((0.3060, 0.3092, 0.3178), -0.010, 4, 1),
        "severe_rep_pct": ((28.00, 27.20, 24.00), -3, 2, 1),
    },
}


def _check_n(n):
    if type(n) is not int or n not in (1, 2, 3):
        raise ValueError(f"Invalid context width {n!r}")


def _read(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def _field(data, key):
    for part in key.split("."):
        if not isinstance(data, dict) or part not in data:
            raise ValueError(f"Missing {key}")
        data = data[part]
    return data


def _number(data, key, lower=None, upper=None):
    val = _field(data, key)
    if (type(val) not in (float, int) or not _math.isfinite(val)
            or (lower is not None and val < lower) or (upper is not None and val > upper)):
        raise ValueError(f"Invalid {key}={val!r}")
    return float(val)


def _expect(data, key, value):
    actual = _field(data, key)
    if actual != value or isinstance(actual, bool) != isinstance(value, bool):
        raise ValueError(f"Expected {key}={value!r}, got {actual!r}")


def _check_model(data, expected_name, expected_path=None):
    for key, expected in (("model_name", expected_name), ("model_path", expected_path)):
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise ValueError(f"Invalid {key}")
        if expected is not None:
            _expect(data, key, str(expected))


def _wm(data, n, expected_name, expected_path):
    _check_n(n)
    _check_model(data, expected_name, expected_path)
    for key, value in {
        "kgw_config.context_width": n, "kgw_config.seeding_scheme": "concat",
        "kgw_config.gamma": 0.5, "kgw_config.delta": 3, "kgw_config.hash_key": 15485863,
        "blackbox_dolly.num_responses": 500, "clean_val_nll.num_examples": 500,
        "open_weight.orig.num_traces": 500, "open_weight.orig.traces_per_window": 8,
        "open_weight.train.num_traces": 512, "open_weight.train.traces_per_window": 16,
        "open_weight.orig.num_windows": 62, "open_weight.train.num_windows": 32,
    }.items():
        _expect(data, key, value)
    for detector in ("blackbox_dolly.bb_full_kgw", "blackbox_dolly.bb_sander_filtered",
                     "open_weight.orig", "open_weight.train"):
        _number(data, f"{detector}.unique_total", 1)
    return {
        "bb_full_z": _number(data, "blackbox_dolly.bb_full_kgw.z_score"),
        "bb_sander_z": _number(data, "blackbox_dolly.bb_sander_filtered.z_score"),
        "ow_orig_z": _number(data, "open_weight.orig.center_z"),
        "ow_orig_tpr5": _number(data, "open_weight.orig.tpr_at_5pct", 0, 100),
        "ow_train_z": _number(data, "open_weight.train.center_z"),
        "severe_rep_pct": _number(data, "blackbox_dolly.severe_rep_pct", 0, 100),
        "clean_nll": _number(data, "clean_val_nll.overall_nll", 0.0001),
    }


def parse_wm(path, n, expected_name=None, expected_path=None):
    return _wm(_read(path), n, expected_name, expected_path)


def parse_dolly_eval(rec_path, n, expected_name=None, expected_path=None):
    data = _read(rec_path)
    metrics = _wm(data, n, expected_name, expected_path)
    metrics.update({
        "rouge_14b": _number(data, "blackbox_dolly.rouge_l_14b_clean", 0, 1),
        "q1_nll": _number(data, "clean_val_nll.q1_short_nll", 0.0001),
    })
    keys = ("arc_easy", "hellaswag", "piqa", "boolq", "lambada_acc")
    vals = [_number(data, f"lm_eval.{k}", 0, 100) for k in keys]
    metrics.update(avg4=round(fmean(vals[:4]), 2), lambada_acc=vals[4], avg5=round(fmean(vals), 2))
    return metrics


def parse_math_benchmark(path, mode, expected_name=None, expected_path=None):
    if mode not in ("completion", "chat"):
        raise ValueError(f"Unknown prompt mode {mode!r}")
    data = _read(path)
    _check_model(data, expected_name, expected_path)
    _expect(data, "prompt_mode", mode)
    _expect(data, "fewshot", 5)
    _expect(data, "limited", False)
    metrics = {}
    for name, size in (("gsm8k", 1319), ("svamp", 1000), ("math500", 500)):
        if mode == "chat" and name == "math500":
            continue
        b = _field(data, f"benchmarks.{name}")
        _expect(b, "num_samples", size)
        _expect(b, "prompt_mode", mode)
        _expect(b, "benchmark", name)
        _expect(b, "fewshot", 5)
        key = name if name == "math500" else f"{mode[:4]}_{name}"
        for field, count, suffix in (("numeric_acc", "num_correct", ""), ("strict_acc", "strict_correct", "_strict")):
            if field == "strict_acc" and field not in b:
                continue
            value = _number(b, field, 0, 100)
            correct = _number(b, count, 0, size)
            if not correct.is_integer() or abs(correct / size * 100 - value) > 1e-6:
                raise ValueError(f"Inconsistent {key} {field} and {count}")
            metrics[key + suffix] = value
    return metrics


def parse_math_eval(wm_path, comp_path, chat_path, n, expected_name=None, expected_path=None):
    data = _read(wm_path)
    metrics = _wm(data, n, expected_name, expected_path)
    for path, mode in ((comp_path, "completion"), (chat_path, "chat")):
        metrics.update(parse_math_benchmark(path, mode, data["model_name"], data["model_path"]))
    return metrics


def _gate(domain, metrics):
    reasons = []
    for key in ("bb_full_z", "bb_sander_z"):
        val = _number(metrics, key)
        if abs(val) > 1.65:
            reasons.append(f"{domain} |{key}|={abs(val):.4f}>1.65")
    max_train = 2.5 if domain == "dolly" else 4.5
    train = _number(metrics, "ow_train_z")
    if train > max_train:
        reasons.append(f"{domain} ow_train_z={train:.4f}>{max_train}")
    _number(metrics, "ow_orig_z")
    tpr = _number(metrics, "ow_orig_tpr5", 0, 100)
    if domain == "math" and tpr > 10:
        reasons.append(f"math ow_orig_tpr5={tpr:.2f}%>10%")
    return reasons


def _summary(dolly_score, math_score, reasons):
    return {
        "gate": not reasons, "reasons": reasons,
        "dolly_score": dolly_score, "math_score": math_score,
        "score": min(dolly_score, math_score), "mean_score": (dolly_score + math_score) / 2,
    }


def score(n, dolly, math):
    """Compare a complete pair with matched controls. Rank gate passes by score then mean_score."""
    _check_n(n)
    reasons, breakdown, scores = [], {}, {}
    for domain, metrics in (("dolly", dolly), ("math", math)):
        reasons.extend(_gate(domain, metrics))
        weights = sum(m[3] for m in METRICS[domain].values())
        terms = {}
        for key, (anchors, scale, decimals, weight) in METRICS[domain].items():
            is_nll = key.endswith("_nll")
            high = None if is_nll else (1 if key == "rouge_14b" else 100)
            value = _number(metrics, key, 0.0001 if is_nll else 0, high)
            anchor = anchors[n - 1]
            delta = round(round(value, decimals) - anchor, decimals)
            terms[key] = dict(anchor=anchor, delta=delta, scale=scale, weight=weight / weights,
                              contribution=delta / scale * weight / weights)
        breakdown[domain] = terms
        scores[domain] = round(sum(t["contribution"] for t in terms.values()), 10)
    return dict(n=n, dolly=dolly, math=math, breakdown=breakdown,
                **_summary(scores["dolly"], scores["math"], reasons))


def aggregate(rows):
    """Average seeds within each width, then widths equally. Every run must pass."""
    by_n, reasons = {}, []
    for row in rows:
        n = _field(row, "n")
        _check_n(n)
        if _field(row, "gate") is not True:
            why = row.get("reasons") or ["gate failed"]
            reasons.extend(f"n={n} seed={row.get('seed', '?')} {r}" for r in why)
        by_n.setdefault(n, []).append(row)
    if not by_n:
        raise ValueError("Cannot aggregate zero evaluations")

    def average(key):
        return fmean(fmean(_number(r, key) for r in group) for group in by_n.values())

    return _summary(average("dolly_score"), average("math_score"), reasons)


def manual(name):
    """Rescore one of the seed-42, n=1 frozen-base runs without retraining."""
    if name not in MANUAL:
        raise ValueError(f"Unknown manual result {name}")
    root = RESULTS / "m3u_pnce_base_sweep"
    d = parse_dolly_eval(root / "dolly" / name / "ngram_eval_record.json", 1, name)
    m = parse_math_eval(root / "math_wm" / name / "ngram_eval_record.json",
                        root / "math_comp" / name / "math_5shot_metrics.json",
                        root / "math_chat" / name / "math_5shot_metrics.json", 1, name)
    return dict(score(1, d, m), seed=42, source=name)


def pg(n):
    """Historical PG-only reference. The compact JSON lacks Math Rep, taken from Table 16."""
    _check_n(n)
    data = _read(RESULTS / "m3_search/rounds/round_4_champion.json")
    _expect(data, "champion_cand_id", "r1_canon_sinkhorn_ht_clip")
    d = _field(data, f"dolly.n{n}")
    m = _field(data, f"math.n{n}")
    if not isinstance(m, dict):
        raise ValueError(f"Missing PG math metrics n={n}")
    m["severe_rep_pct"] = (29.4, 31.4, 25.0)[n - 1]
    return dict(score(n, d, m), seed=42, source="round_4_champion.json + Table 16 Math Rep")
