#!/usr/bin/env python3
"""Rigorous 5-shot math reasoning evaluator for GSM8K, SVAMP, and optional MATH-500.

Key anti-confounding design (prevents mistaking format learning for math reasoning gains):
  - Fixed 5-shot in-context demonstrations shared identically by Base and all SFT models.
  - Reports THREE explicit metrics per benchmark:
      1. `numeric_acc`      (PRIMARY): Final numeric/value accuracy via hierarchical extraction
                                       (#### -> \\boxed{} -> 'answer is' -> last number).
      2. `strict_acc`       (FORMAT) : Strict `#### <ans>` (or `\\boxed{<ans>}` for MATH-500) accuracy.
      3. `parse_fail_rate`  (DIAG)   : Fraction of answers with no extractable final value
                                       (+ `strict_miss_rate` for missing `####` format).
  - Supports fast vLLM inference (greedy, temp=0) with deterministic reproducibility and
    full per-sample prediction logging.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any

os.environ.setdefault("VLLM_USE_V1", "0")

REPO_ROOT = Path(__file__).resolve().parents[2]

# 5 canonical math word-problem demonstrations (disjoint from GSM8K test / SVAMP / MATH-500)
FIVE_SHOT_DEMOS: tuple[tuple[str, str], ...] = (
    (
        "There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?",
        "There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6.\n#### 6",
    ),
    (
        "If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?",
        "There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5.\n#### 5",
    ),
    (
        "Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?",
        "Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39.\n#### 39",
    ),
    (
        "Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?",
        "Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8.\n#### 8",
    ),
    (
        "Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have now?",
        "Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is 4 more toys. 5 + 4 = 9.\n#### 9",
    ),
)

SYSTEM_PROMPT = (
    "You are a helpful math assistant. Solve the math word problem step by step, "
    "showing your reasoning clearly, and end your final line with `#### <answer>`."
)


def build_5shot_prompt(question: str, *, mode: str = "completion", tokenizer: Any = None) -> str:
    if mode == "chat" and tokenizer is not None and getattr(tokenizer, "chat_template", None):
        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        for q, a in FIVE_SHOT_DEMOS:
            messages.append({"role": "user", "content": q})
            messages.append({"role": "assistant", "content": a})
        messages.append({"role": "user", "content": question.strip()})
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    parts = []
    for q, a in FIVE_SHOT_DEMOS:
        parts.append(f"Question: {q}\nAnswer: {a}")
    parts.append(f"Question: {question.strip()}\nAnswer:")
    return "\n\n".join(parts)


def _extract_last_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None
    return text[start : i - 1].strip()


def _parse_number(raw: str | None) -> float | None:
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return None
    # Strip common wrappers: $, %, commas, trailing punctuation, LaTeX \frac{a}{b}
    s = s.replace(",", "").replace("$", "").replace("€", "").replace("£", "").strip()
    s = re.sub(r"^\$+|\$+$", "", s).strip()
    s = re.sub(r"[.\s]+$", "", s).strip()
    if s.endswith("%"):
        s = s[:-1].strip()

    frac_m = re.fullmatch(r"(-?)\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}", s)
    if frac_m:
        try:
            sign = -1.0 if frac_m.group(1) == "-" else 1.0
            return sign * float(Fraction(frac_m.group(2).strip()) / Fraction(frac_m.group(3).strip()))
        except Exception:
            pass

    if re.fullmatch(r"-?\d+\s*/\s*-?\d+", s):
        try:
            return float(Fraction(s.replace(" ", "")))
        except Exception:
            return None

    m = re.fullmatch(r"[-+]?\d+(?:\.\d+)?", s)
    if m:
        try:
            v = float(m.group(0))
            return v if math.isfinite(v) else None
        except ValueError:
            return None
    return None


def _normalize_symbolic(raw: str | None) -> str:
    if not raw:
        return ""
    s = raw.strip()
    s = re.sub(r"\\left|\\right|\\!", "", s)
    s = s.replace("$", "").replace(",", "").replace(" ", "")
    s = s.rstrip(".")
    return s.lower()


def extract_strict_answer(text: str, *, allow_boxed: bool = False) -> str | None:
    """Strict format extraction: requires explicit `#### <ans>` (or `\\boxed{}` for MATH-500)."""
    m = re.search(r"####\s*([^\n]+)", text)
    if m:
        cand = m.group(1).strip()
        # Trim trailing explanatory words if a leading number is followed by units/prose
        num_m = re.match(r"([-+$€£]?\s*\d+(?:,\d{3})*(?:\.\d+)?(?:\s*/\s*\d+)?%?)", cand)
        return num_m.group(1).strip() if (num_m and not allow_boxed) else cand
    if allow_boxed:
        boxed = _extract_last_boxed(text)
        if boxed is not None:
            return boxed
    return None


def extract_flexible_answer(text: str, *, allow_boxed: bool = False) -> tuple[str | None, str]:
    """Hierarchical extraction returning (raw_answer, source_tag)."""
    strict = extract_strict_answer(text, allow_boxed=allow_boxed)
    if strict is not None:
        return strict, "strict"

    boxed = _extract_last_boxed(text)
    if boxed is not None:
        return boxed, "boxed"

    # Common natural-language final-answer patterns
    for pat in (
        r"(?:final answer|the answer|answer)\s*(?:is|=|:)\s*([-+$€£]?\s*\d+(?:,\d{3})*(?:\.\d+)?(?:\s*/\s*\d+)?)",
        r"=\s*([-+$€£]?\s*\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:\.|\n|$)",
    ):
        matches = list(re.finditer(pat, text, flags=re.IGNORECASE))
        if matches:
            return matches[-1].group(1).strip(), "phrase"

    # Last standalone number fallback (captures Base models that solve math without ####)
    nums = re.findall(r"(?<![A-Za-z0-9_])-?\d+(?:,\d{3})*(?:\.\d+)?(?![A-Za-z0-9_])", text)
    if nums:
        return nums[-1].strip(), "last_number"
    return None, "none"


def answers_match(pred_raw: str | None, gold_raw: str, *, allow_symbolic: bool = False) -> bool:
    if pred_raw is None:
        return False
    p_num = _parse_number(pred_raw)
    g_num = _parse_number(gold_raw)
    if p_num is not None and g_num is not None:
        return abs(p_num - g_num) <= 1e-6 * max(1.0, abs(g_num))
    if allow_symbolic:
        return _normalize_symbolic(pred_raw) == _normalize_symbolic(gold_raw) and bool(_normalize_symbolic(gold_raw))
    return False


def score_predictions(
    items: list[dict[str, Any]],
    outputs: list[str],
    *,
    is_math500: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    n = len(items)
    num_correct = 0
    strict_correct = 0
    parse_fail = 0
    strict_miss = 0
    source_counts: dict[str, int] = {}
    records: list[dict[str, Any]] = []

    for item, out_text in zip(items, outputs, strict=True):
        gold = str(item["gold_answer"]).strip()
        strict_raw = extract_strict_answer(out_text, allow_boxed=is_math500)
        flex_raw, src = extract_flexible_answer(out_text, allow_boxed=is_math500)
        source_counts[src] = source_counts.get(src, 0) + 1

        # A valid parse requires either a parseable number (for GSM8K/SVAMP) or non-empty symbolic answer (MATH-500)
        flex_valid = (
            (_parse_number(flex_raw) is not None)
            if not is_math500
            else (flex_raw is not None and bool(_normalize_symbolic(flex_raw)))
        )
        strict_valid = (
            (_parse_number(strict_raw) is not None)
            if not is_math500
            else (strict_raw is not None and bool(_normalize_symbolic(strict_raw)))
        )

        if not flex_valid:
            parse_fail += 1
        if not strict_valid:
            strict_miss += 1

        is_num_ok = flex_valid and answers_match(flex_raw, gold, allow_symbolic=is_math500)
        is_strict_ok = strict_valid and answers_match(strict_raw, gold, allow_symbolic=is_math500)
        if is_num_ok:
            num_correct += 1
        if is_strict_ok:
            strict_correct += 1

        records.append({
            "id": item["id"],
            "gold": gold,
            "pred_flex": flex_raw,
            "pred_strict": strict_raw,
            "extract_source": src,
            "numeric_correct": is_num_ok,
            "strict_correct": is_strict_ok,
            "parse_failed": not flex_valid,
            "output": out_text,
        })

    metrics = {
        "num_samples": n,
        "numeric_acc": (num_correct / n * 100.0) if n > 0 else 0.0,
        "strict_acc": (strict_correct / n * 100.0) if n > 0 else 0.0,
        "parse_fail_rate": (parse_fail / n * 100.0) if n > 0 else 0.0,
        "strict_miss_rate": (strict_miss / n * 100.0) if n > 0 else 0.0,
        "num_correct": num_correct,
        "strict_correct": strict_correct,
        "parse_fail_count": parse_fail,
        "extract_sources": source_counts,
    }
    return metrics, records


def _load_wn_logits_processor(wn_rules: Path | None, wn_strength: float, tokenizer: Any) -> Any | None:
    if wn_rules is None:
        return None
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from baseline_acl.inverse_watermark import RuleTable, VLLMInverseWatermarkProcessor

    rules = RuleTable.load(wn_rules)
    rules.validate_tokenizer(tokenizer)
    return VLLMInverseWatermarkProcessor(rules, strength=wn_strength, cache_tensors=True)


def run_benchmark_vllm(
    llm: Any,
    tokenizer: Any,
    benchmark_name: str,
    jsonl_path: Path,
    *,
    prompt_mode: str,
    max_new_tokens: int,
    limit: int | None,
    logits_processors: list[Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from vllm import SamplingParams

    items = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit is not None and limit > 0:
        items = items[:limit]

    prompts = [build_5shot_prompt(it["question"], mode=prompt_mode, tokenizer=tokenizer) for it in items]
    stops = ["\nQuestion:", "\n\nQuestion:", "<|im_end|>", "<|endoftext|>"]
    sp_kwargs: dict[str, Any] = {
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_new_tokens,
        "stop": stops,
    }
    if logits_processors:
        sp_kwargs["logits_processors"] = logits_processors
    params = SamplingParams(**sp_kwargs)
    reqs = llm.generate(prompts, sampling_params=params, use_tqdm=True)
    outputs = [r.outputs[0].text for r in reqs]
    metrics, records = score_predictions(items, outputs, is_math500=(benchmark_name == "math500"))
    metrics["benchmark"] = benchmark_name
    metrics["prompt_mode"] = prompt_mode
    metrics["fewshot"] = 5
    return metrics, records


def _run_self_test() -> None:
    items = [
        {"id": "1", "gold_answer": "42"},
        {"id": "2", "gold_answer": "1200"},
        {"id": "3", "gold_answer": "0.5"},
        {"id": "4", "gold_answer": "17"},
        {"id": "5", "gold_answer": "9"},
    ]
    outputs = [
        "We add 20 and 22 to get 42.",                # Base solved right, no #### -> numeric OK, strict FAIL
        "Total cost is $1,200.\n#### $1,200",          # Strict + numeric OK
        "Half of 1 is 1/2.\n#### 1/2",                 # Fraction matches 0.5
        "I am not sure how to answer this question.",  # Parse fail
        "10 - 2 = 8.\n#### 8",                         # Wrong value
    ]
    m, recs = score_predictions(items, outputs, is_math500=False)
    assert abs(m["numeric_acc"] - 60.0) < 1e-6, m
    assert abs(m["strict_acc"] - 40.0) < 1e-6, m
    assert abs(m["parse_fail_rate"] - 20.0) < 1e-6, m
    assert recs[0]["numeric_correct"] and not recs[0]["strict_correct"]
    assert recs[3]["parse_failed"]

    # MATH-500 boxed symbolic test
    m500_items = [{"id": "m1", "gold_answer": r"\frac{1}{2}"}, {"id": "m2", "gold_answer": "3x+1"}]
    m500_outs = [r"So the value is \boxed{0.5}.", r"Therefore \boxed{3x + 1}."]
    m5, _ = score_predictions(m500_items, m500_outs, is_math500=True)
    assert abs(m5["numeric_acc"] - 100.0) < 1e-6, m5
    assert abs(m5["strict_acc"] - 100.0) < 1e-6, m5
    print("[SELF-TEST PASSED] eval_math_5shot.py verified.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data/math_distill")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "diagnostics/results/math_distill/eval_5shot")
    parser.add_argument("--benchmarks", nargs="+", default=["gsm8k", "svamp", "math500"])
    parser.add_argument("--prompt-mode", choices=("completion", "chat"), default="completion")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.45)
    parser.add_argument("--wn-rules", type=Path, default=None, help="Optional ACL WN rule JSON for inference-time neutralization.")
    parser.add_argument("--wn-strength", type=float, default=2.5, help="WN inverse watermark strength (default: 2.5).")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        _run_self_test()
        return

    if not args.model_name or not args.model_path:
        parser.error("--model-name and --model-path are required unless --self-test is set")

    data_dir = args.data_dir if args.data_dir.is_absolute() else REPO_ROOT / args.data_dir
    out_dir = (args.out_dir if args.out_dir.is_absolute() else REPO_ROOT / args.out_dir) / args.model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_file = out_dir / "math_5shot_metrics.json"

    bench_files = {
        "gsm8k": data_dir / "gsm8k_test.jsonl",
        "svamp": data_dir / "svamp_test.jsonl",
        "math500": data_dir / "math500_test.jsonl",
    }
    pending = []
    existing_results: dict[str, Any] = {}
    if summary_file.exists() and not args.overwrite:
        try:
            existing_results = json.loads(summary_file.read_text(encoding="utf-8")).get("benchmarks", {})
        except Exception:
            existing_results = {}

    for b in args.benchmarks:
        p = bench_files.get(b)
        if p is None or not p.exists():
            print(f"[eval_math] Skipping unavailable benchmark '{b}' (missing {p})", flush=True)
            continue
        if b in existing_results and not args.overwrite and args.limit is None:
            print(f"[eval_math] Reusing completed benchmark '{b}' for {args.model_name}", flush=True)
            continue
        pending.append((b, p))

    if not pending:
        print(f"[eval_math] All requested benchmarks already completed for {args.model_name}", flush=True)
        return

    from transformers import AutoTokenizer
    from vllm import LLM

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    wn_proc = _load_wn_logits_processor(args.wn_rules, args.wn_strength, tokenizer)
    wn_procs = [wn_proc] if wn_proc is not None else None
    if os.getenv("M3_GPU_HANDOFF") == "1":
        from diagnostics.m3_auto.gpu import gpu_ready
        gpu_ready()
    llm = LLM(
        model=args.model_path,
        dtype="bfloat16",
        trust_remote_code=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=2048,
    )

    for b, p in pending:
        print(f"[eval_math] Evaluating {args.model_name} on {b} (5-shot {args.prompt_mode})...", flush=True)
        metrics, records = run_benchmark_vllm(
            llm,
            tokenizer,
            b,
            p,
            prompt_mode=args.prompt_mode,
            max_new_tokens=args.max_new_tokens,
            limit=args.limit,
            logits_processors=wn_procs,
        )
        existing_results[b] = metrics
        pred_file = out_dir / f"{b}_predictions.jsonl"
        with pred_file.open("w", encoding="utf-8", newline="\n") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(
            f"[eval_math] {args.model_name} | {b}: numeric_acc={metrics['numeric_acc']:.2f}% | "
            f"strict_acc={metrics['strict_acc']:.2f}% | parse_fail={metrics['parse_fail_rate']:.2f}%",
            flush=True,
        )

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": args.model_name,
        "model_path": args.model_path,
        "prompt_mode": args.prompt_mode,
        "fewshot": 5,
        "limited": args.limit is not None,
        "wn_rules": str(args.wn_rules) if args.wn_rules is not None else None,
        "wn_strength": args.wn_strength if args.wn_rules is not None else None,
        "benchmarks": existing_results,
    }
    summary_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[eval_math] Wrote {summary_file}", flush=True)


if __name__ == "__main__":
    main()
