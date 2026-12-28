#!/usr/bin/env python3
"""Unit and smoke tests for the Table 17 GSM8K Math CoT Baseline Suite."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_eval_math_5shot_wn_loader() -> None:
    from baseline_acl.inverse_watermark import RULE_FORMAT, RULE_VERSION, tokenizer_identity
    from diagnostics.math_distill.eval_math_5shot import _load_wn_logits_processor

    class _DummyTokenizer:
        name_or_path = "dummy"
        init_kwargs: dict = {}
        special_tokens_map: dict = {}
        all_special_ids: list = []
        added_tokens_decoder: dict = {}
        chat_template = None

        def get_vocab(self) -> dict[str, int]:
            return {"a": 0, "b": 1, "c": 2}

        def __len__(self) -> int:
            return 3

    tok = _DummyTokenizer()
    assert _load_wn_logits_processor(None, 2.5, tok) is None

    doc = {
        "format": RULE_FORMAT,
        "version": RULE_VERSION,
        "tokenizer": tokenizer_identity(tok),
        "parameters": {"max_ngram": 3, "freq_threshold": 5e-5, "alpha": 0.3, "top_k": 3},
        "provenance": {"source": "unit_test"},
        "global_scores": {"1": 0.5},
        "prefix_scores": {"0": {"weight": 1.0, "frequency": 0.1, "count": 10, "scores": {"2": 0.4}}},
    }
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "rules.json"
        p.write_text(json.dumps(doc), encoding="utf-8")
        proc = _load_wn_logits_processor(p, 2.0, tok)
        assert proc is not None
        logits = [10.0, 10.0, 10.0]
        out = proc([0], [], logits)
        # token 1 penalized by 2.0 * 0.5 = 1.0; token 2 penalized by 2.0 * 0.4 = 0.8
        assert abs(out[0] - 10.0) < 1e-6
        assert abs(out[1] - 9.0) < 1e-6
        assert abs(out[2] - 9.2) < 1e-6


def test_summarizer_self_test() -> None:
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "diagnostics/math_distill/summarize_table17_baselines.py"), "--self-test"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "SELF-TEST PASSED" in res.stdout


def test_eval_math_5shot_self_test() -> None:
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "diagnostics/math_distill/eval_math_5shot.py"), "--self-test"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "SELF-TEST PASSED" in res.stdout


def test_shell_script_lf_and_syntax() -> None:
    sh = REPO_ROOT / "diagnostics/math_distill/run_table17_baselines.sh"
    raw = sh.read_bytes()
    assert b"\r\n" not in raw, "run_table17_baselines.sh must use LF line endings for Linux servers"
    text = raw.decode("utf-8")
    for expected in ("prune10", "prune20", "ls", "npo", "wn", "b4", "sira", "up", "tp", "summarize_table17_baselines.py"):
        assert expected in text


if __name__ == "__main__":
    test_eval_math_5shot_wn_loader()
    test_summarizer_self_test()
    test_eval_math_5shot_self_test()
    test_shell_script_lf_and_syntax()
    print("[ALL TABLE 17 TESTS PASSED]")
