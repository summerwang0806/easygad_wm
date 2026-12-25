"""Read-only seed 42 controls for the Math and Dolly ablations (Tables 16 and 23).

All scored M1 and M1+M2 columns come from committed measurements. The earlier
Dolly n=1 checkpoints need three sources to match the paper's evaluation protocol.
The PG reference is the original R4 champion, including the Table 16 Math Rep
values supplied by m3_auto.scoring.pg. No paper checkout or checkpoint is needed.
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import fmean

from diagnostics.m3_auto import scoring


def _read(path: Path) -> dict:
    return json.loads((scoring.RESULTS / path).read_text(encoding="utf-8"))


def _named(rows: list[dict], name: str) -> dict:
    matches = [row for row in rows if row["model_name"] == name]
    if len(matches) != 1:
        raise ValueError(f"Expected one historical record for {name}, found {len(matches)}")
    return matches[0]


def _dolly_n1(name: str) -> tuple[dict, str]:
    legacy = Path("matched_distillation") / name / "eval_record.json"
    bb_path = Path("utility_audit/table22_gaps/table22_gaps_summary.json")
    nll_path = Path("utility_audit/nll/stratified_nll_results.json")
    old = _read(legacy)
    bb = _named(_read(bb_path)["n1_dolly"], name)
    nll = _named(_read(nll_path)["nll_results"], name)
    if old["model_name"] != name or old["seed"] != 42:
        raise ValueError(f"Wrong historical checkpoint for {name}")
    if nll["overall"]["num_examples"] != 500 or nll["by_length"]["Q1_short"]["num_examples"] != 125:
        raise ValueError(f"Incomplete Dolly NLL evaluation for {name}")
    # The older dolly_quality field uses another generation protocol. Only
    # the legacy open-weight columns and LM results are used from this file.
    ow, lm = old["open_weight"], old["lm_eval"]
    if ow["orig"]["num_windows"] != 63 or ow["train"]["num_windows"] != 100:
        raise ValueError(f"Unexpected legacy Dolly OW protocol for {name}")
    tasks = [lm[key] for key in ("arc_easy", "hellaswag", "piqa", "boolq", "lambada_acc")]
    metrics = {key: bb[key] for key in ("bb_full_z", "bb_sander_z", "rouge_14b", "severe_rep_pct")}
    metrics.update(
        ow_orig_z=ow["orig"]["center_z"], ow_orig_tpr5=ow["orig"]["tpr_5pct"],
        ow_train_z=ow["train"]["center_z"], clean_nll=nll["overall"]["tok_full_nll"],
        q1_nll=nll["by_length"]["Q1_short"]["tok_full_nll"],
        avg4=round(fmean(tasks[:4]), 2), avg5=round(fmean(tasks), 2), lambada_acc=tasks[4],
    )
    sources = (f"{legacy.as_posix()} (LM and legacy OW, 63/100 windows), "
               f"{bb_path.as_posix()}, {nll_path.as_posix()}")
    return metrics, sources


def _dolly(kind: str, n: int) -> tuple[dict, str]:
    if n == 1:
        return _dolly_n1("wd_11_matched_b8_k1_s42" if kind == "m1"
                         else "wd_11_matched_b16_k4_pool256_lr1.5e-6_s42")
    config = "b8_p0" if kind == "m1" else f"b16_p{1024 if n == 2 else 2048}"
    name = f"n{n}_matched_p{n}_{config}_s42"
    path = Path(f"matched_distillation/ngram_probe/n{n}/{name}/ngram_eval_record.json")
    return scoring.parse_dolly_eval(scoring.RESULTS / path, n, name), path.as_posix()


def _math(kind: str, n: int) -> tuple[dict, str]:
    original = Path("math_distill/gsm8k_05b")
    missing = Path("m3_search/math_missing_controls")
    # Table 16 supersedes the older n=1 M2 label in the math_distill directory.
    if n == 1 and kind == "m1":
        root, name = original, "math_matched_m1_s42"
    elif n == 1:
        root, name = missing, "math_n1_m1m2_b16_p256_k4"
    elif kind == "m1":
        root, name = missing, f"math_n{n}_m1_b8_p0_k1"
    else:
        root, name = original / f"ngram/n{n}", f"math_n{n}_matched_p{n}_s42"
    base = scoring.RESULTS / root
    metrics = scoring.parse_math_eval(
        base / "wm_audit" / name / "ngram_eval_record.json",
        base / "eval_5shot" / name / "math_5shot_metrics.json",
        base / "eval_chat" / name / "math_5shot_metrics.json",
        n, name,
    )
    return metrics, f"{root.as_posix()}/{{wm_audit,eval_5shot,eval_chat}}/{name}"


def controls() -> dict[str, dict[int, dict]]:
    """Return fresh historical rows. Reference status never overrides a failed gate."""
    result = {"m1": {}, "m12": {}, "pg": {}}
    for n in (1, 2, 3):
        for kind in ("m1", "m12"):
            dolly, d_source = _dolly(kind, n)
            math, m_source = _math(kind, n)
            row = scoring.score(n, dolly, math)
            if kind == "m12" and any(t["delta"] for group in row["breakdown"].values()
                                     for t in group.values()):
                raise ValueError(f"M1+M2 n={n} no longer matches the Table 16/23 score anchors")
            result[kind][n] = dict(row, seed=42, source=f"Dolly {d_source} | Math {m_source}")
        result["pg"][n] = scoring.pg(n)
    return result
