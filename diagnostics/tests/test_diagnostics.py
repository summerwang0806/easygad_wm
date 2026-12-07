#!/usr/bin/env python3
"""CPU verification tests for the diagnostics experiment suite."""

from __future__ import annotations

import json
import random
import sys
import tempfile
from pathlib import Path

import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from diagnostics.common.metrics import (
    aggregate_seed_records,
    compute_worst_case_detector,
    empirical_auroc,
    load_canonical_negative_window_scores,
    neg_log10_p_from_z,
    parse_dolly_report_md,
)
from diagnostics.common.summarize import load_existing_reference_record, main as summarize_main
from diagnostics.exp1_h3_clean_paraphrase.summarize_h3 import main as summarize_h3_main
from diagnostics.exp2_h1_ngram_retention.analyze_retention import compute_retention_for_sample
from diagnostics.exp3_h2_local_destruction.destroy_local_structure import main as destroy_main, transform_shuffle


def test_metrics_and_existing_reports() -> None:
    assert abs((neg_log10_p_from_z(0.0) or 0.0) - 0.30103) < 1e-3
    assert (neg_log10_p_from_z(10.0) or 0.0) > 20.0
    assert empirical_auroc([0.1, 0.2], [0.8, 0.9]) == 1.0
    assert empirical_auroc([0.1, 0.9], [0.1, 0.9]) == 0.5

    # Verify read-only parsing of canonical wm_basin results
    mw_path = REPO_ROOT / "wm_basin/results/mw100_summary.json"
    if mw_path.exists():
        neg = load_canonical_negative_window_scores(mw_path)
        assert len(neg) == 200, f"Expected 200 canonical neg windows, got {len(neg)}"
        ref_up = load_existing_reference_record("up_dipper_delta3_warmup", REPO_ROOT / "wm_basin/results")
        assert ref_up is not None
        assert abs(ref_up["wm_basin"]["auroc"] - 1.0) < 1e-6
        wc = ref_up["worst_case"]
        assert wc["worst_all_detector"] == "OW-train"
        assert wc["worst_all_neg_log10_p"] > 5.0

    # Verify Dolly-500 report parser on a real existing report
    rep_path = REPO_ROOT / "warmup_debias/results_delta3_fp32/wd_d3f_01_vanilla_dolly_report.md"
    if rep_path.exists():
        parsed = parse_dolly_report_md(rep_path)
        assert abs(parsed["rouge_l_14b_clean"] - 0.320898) < 1e-4
        assert abs(parsed["rouge_l_human"] - 0.219431) < 1e-4
        assert abs(parsed["seq_rep_3"] - 0.102424) < 1e-4


def test_retention_and_shuffle() -> None:
    orig = [10, 20, 30, 40, 50, 60]
    same = [10, 20, 30, 40, 50, 60]
    rev = [60, 50, 40, 30, 20, 10]
    assert compute_retention_for_sample(orig, same, 1)["raw_rate"] == 1.0
    assert compute_retention_for_sample(orig, same, 2)["raw_rate"] == 1.0
    assert compute_retention_for_sample(orig, same, 3)["raw_rate"] == 1.0
    assert compute_retention_for_sample(orig, rev, 1)["raw_rate"] == 0.0

    text = "The quick brown fox jumps over the lazy sleeping dog in the sunny meadow."
    shuf = transform_shuffle(text, random.Random(42), scope="sentence")
    assert shuf != text
    assert sorted(w.strip(".") for w in shuf.split()) == sorted(w.strip(".") for w in text.split())

    # End-to-end 10-row parquet schema preservation check on real UP-DIPPER parquet
    up_pq = REPO_ROOT / "data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_up_dipper_newtrain.parquet"
    if up_pq.exists():
        with tempfile.TemporaryDirectory() as td:
            out_pq = Path(td) / "smoke_shuffle.parquet"
            destroy_main(["--input", str(up_pq), "--output", str(out_pq), "--mode", "shuffle", "--max-samples", "10", "--seed", "42"])
            t_in = pq.read_table(str(up_pq)).slice(0, 10)
            t_out = pq.read_table(str(out_pq))
            assert t_in.schema.names == t_out.schema.names
            assert t_in["id"].to_pylist() == t_out["id"].to_pylist()
            assert t_in["teacher_response"].to_pylist() != t_out["teacher_response"].to_pylist()


def test_multi_seed_summary_and_h3_table() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for grp, base_auc, base_ow in [("h3_clean_up", 0.50, 0.8), ("h3_kgw_up", 0.99, 5.1)]:
            for i, seed in enumerate((42, 43, 44)):
                mname = f"{grp}_s{seed}"
                mdir = root / mname
                mdir.mkdir(parents=True)
                rec = {
                    "model_name": mname,
                    "group": grp,
                    "seed": seed,
                    "protocol": {
                        "ref_origin": "wd_d3f_01_vanilla",
                        "task_ctrl": "clean_warmup_control",
                        "radius_2d_L2": 8.422735,
                        "radius_1d_L2": 11.230313,
                        "lmeval_tasks": "arc_easy,hellaswag,piqa,boolq,lambada_openai",
                        "lmeval_fewshot": 0,
                        "lmeval_batch_size": "16",
                        "lmeval_seed": 42,
                    },
                    "wm_basin": {
                        "tpr_10pct": 1.0 if grp == "h3_clean_up" else 40.0 + i,
                        "tpr_5pct": 0.0,
                        "tpr_1pct": 0.0,
                        "auroc": base_auc + 0.005 * i,
                        "pooled_rank": 110 + i if grp == "h3_clean_up" else 22 + i,
                        "num_keys": 200,
                        "pooled_p_rank": (110 + i) / 200.0 if grp == "h3_clean_up" else (22 + i) / 200.0,
                        "pooled_z": -0.2 + 0.1 * i if grp == "h3_clean_up" else 1.3 + 0.05 * i,
                        "neg_log10_p_rank": 0.25 if grp == "h3_clean_up" else 0.95,
                        "neg_log10_p_z": 0.25 if grp == "h3_clean_up" else 1.05,
                    },
                    "sander24": {"tpr_5pct": 2.0, "tpr_1pct": 0.0, "tpr_01pct": 0.0, "pooled_z": 0.5, "pooled_neg_log10_p": 0.51},
                    "open_weight": {
                        "orig": {"tpr_5pct": 1.0, "tpr_1pct": 0.0, "center_z": 0.4, "neg_log10_p": 0.45},
                        "train": {"tpr_5pct": 2.0, "tpr_1pct": 0.0, "center_z": 1.0 + base_ow, "neg_log10_p": base_ow + 0.1 * i},
                    },
                    "dolly_quality": {"rouge_l_14b_clean": 0.28, "rouge_l_human": 0.20, "seq_rep_3": 0.09, "severe_rep_pct": 8.0, "ppl_llama3_8b": 2.4},
                    "lm_eval": {"avg4": 54.2, "lambada_acc": 47.5, "gsm8k_aux": 2.1},
                }
                rec["worst_case"] = compute_worst_case_detector(rec)
                (mdir / "eval_record.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")

        out_prefix = root / "h3_out"
        summarize_h3_main(["--input-dir", str(root), "--out-prefix", str(out_prefix), "--seeds", "42,43,44"])
        doc = json.loads(Path(f"{out_prefix}.json").read_text(encoding="utf-8"))
        md = Path(f"{out_prefix}.md").read_text(encoding="utf-8")
        assert "h3_clean_up__vs__h3_kgw_up" in doc["h3_paired_comparisons"]
        assert "Worst All" in md and "Welch" in md

        # Verify H2 gsm8k column rendering via summarize_main
        h2_prefix = root / "h2_out"
        summarize_main(["--input-dir", str(root), "--out-prefix", str(h2_prefix), "--include-gsm8k"])
        h2_md = Path(f"{h2_prefix}.md").read_text(encoding="utf-8")
        assert "GSM8K *(0.5B 噪声大，仅作辅助)*" in h2_md


if __name__ == "__main__":
    test_metrics_and_existing_reports()
    test_retention_and_shuffle()
    test_multi_seed_summary_and_h3_table()
    print("ALL DIAGNOSTICS CPU TESTS PASSED!")
