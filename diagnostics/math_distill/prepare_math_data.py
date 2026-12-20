#!/usr/bin/env python3
"""Prepare offline-ready math CoT distillation & evaluation datasets (GSM8K, SVAMP, optional MATH-500).

Downloads from direct GitHub raw URLs (with jsDelivr CDN mirror + HuggingFace datasets fallback)
so preparation works even on servers where huggingface.co is unreachable.

Outputs under `data/math_distill/` (or --out-dir):
  - `gsm8k_source_train.parquet` : 7,473 GSM8K train questions in EasyGAD schema (for 14B teacher generation)
  - `gsm8k_source_test.parquet`  : 500 held-out GSM8K test questions in EasyGAD schema (for OW/BB watermark audit)
  - `gsm8k_test.jsonl`           : 1,319 full GSM8K test problems for 5-shot accuracy eval
  - `svamp_test.jsonl`           : 1,000 SVAMP OOD problems for 5-shot accuracy eval
  - `math500_test.jsonl`         : 500 MATH-500 problems (optional; skipped with warning if unreachable)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import urllib.request
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]

SYSTEM_PROMPT = (
    "You are a helpful math assistant. Solve the math word problem step by step, "
    "showing your reasoning clearly, and end your final line with `#### <answer>`."
)

GSM8K_TRAIN_URLS = (
    "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl",
    "https://cdn.jsdelivr.net/gh/openai/grade-school-math@master/grade_school_math/data/train.jsonl",
)
GSM8K_TEST_URLS = (
    "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
    "https://cdn.jsdelivr.net/gh/openai/grade-school-math@master/grade_school_math/data/test.jsonl",
)
SVAMP_URLS = (
    "https://raw.githubusercontent.com/arkilpatel/SVAMP/main/SVAMP.json",
    "https://cdn.jsdelivr.net/gh/arkilpatel/SVAMP@main/SVAMP.json",
)
MATH500_URLS = (
    "https://raw.githubusercontent.com/openai/prm800k/main/prm800k/math_splits/test.jsonl",
    "https://cdn.jsdelivr.net/gh/openai/prm800k@main/prm800k/math_splits/test.jsonl",
)


def _download_text(urls: tuple[str, ...], timeout: int = 30) -> str:
    last_err: Exception | None = None
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "EasyGAD-MathDistill/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8")
        except Exception as err:
            last_err = err
            print(f"[prepare] download failed ({url}): {err}", flush=True)
    raise RuntimeError(f"All download mirrors failed: {last_err}")


def extract_gsm8k_gold(answer_text: str) -> str:
    m = re.search(r"####\s*([^\n]+)", answer_text)
    if m:
        return m.group(1).strip().replace(",", "")
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", answer_text)
    return nums[-1].replace(",", "") if nums else answer_text.strip()


EXPECTED_EASYGAD_COLUMNS = [
    "id",
    "content",
    "teacher_response",
    "category",
    "grounded",
    "flaw",
    "agreement",
]

EASYGAD_SCHEMA = pa.schema([
    ("id", pa.string()),
    ("content", pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())]))),
    ("teacher_response", pa.string()),
    ("category", pa.string()),
    ("grounded", pa.bool_()),
    ("flaw", pa.string()),
    ("agreement", pa.string()),
])


def write_easygad_parquet(rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    normalized = [
        {
            "id": str(r["id"]),
            "content": r["content"],
            "teacher_response": str(r["teacher_response"]),
            "category": str(r.get("category", "math_gsm8k")),
            "grounded": bool(r.get("grounded", False)),
            "flaw": str(r.get("flaw", "")),
            "agreement": str(r.get("agreement", "")),
        }
        for r in rows
    ]
    table = pa.Table.from_pylist(normalized, schema=EASYGAD_SCHEMA)
    pq.write_table(table, str(out_path))
    print(f"[prepare] Wrote {len(normalized)} rows -> {out_path}", flush=True)


def ensure_easygad_schema(path: Path) -> bool:
    """If an existing parquet lacks the 7-column EasyGAD schema, migrate it in-place."""
    if not path.exists():
        return False
    pf = pq.ParquetFile(str(path))
    if pf.schema_arrow.names == EXPECTED_EASYGAD_COLUMNS:
        return True
    rows = pq.read_table(str(path)).to_pylist()
    write_easygad_parquet(rows, path)
    print(f"[prepare] Migrated {path} to 7-column EasyGAD schema.", flush=True)
    return True


def write_jsonl(rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[prepare] Wrote {len(rows)} rows -> {out_path}", flush=True)


def _load_gsm8k_split(split: str) -> list[dict[str, str]]:
    urls = GSM8K_TRAIN_URLS if split == "train" else GSM8K_TEST_URLS
    try:
        text = _download_text(urls)
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    except Exception:
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main", split=split)
        return [{"question": str(r["question"]), "answer": str(r["answer"])} for r in ds]


def _load_svamp() -> list[dict[str, Any]]:
    try:
        text = _download_text(SVAMP_URLS)
        raw = json.loads(text)
        rows = []
        for i, item in enumerate(raw):
            body = str(item.get("Body", "")).strip()
            q = str(item.get("Question", "")).strip()
            full_q = f"{body} {q}".strip() if body else q
            ans = item.get("Answer")
            ans_str = str(int(ans)) if isinstance(ans, float) and ans.is_integer() else str(ans).strip()
            rows.append({
                "id": str(item.get("ID", f"svamp-{i:04d}")),
                "question": full_q,
                "gold_answer": ans_str,
            })
        return rows
    except Exception:
        from datasets import load_dataset
        ds = load_dataset("ChilleD/SVAMP", split="test")
        rows = []
        for i, item in enumerate(ds):
            body = str(item.get("Body", "")).strip()
            q = str(item.get("Question", "")).strip()
            full_q = str(item.get("question_concat") or f"{body} {q}").strip()
            ans = str(item.get("Answer", "")).strip()
            rows.append({"id": str(item.get("ID", f"svamp-{i:04d}")), "question": full_q, "gold_answer": ans})
        return rows


def _load_math500() -> list[dict[str, Any]]:
    try:
        text = _download_text(MATH500_URLS)
        rows = []
        for i, line in enumerate(text.splitlines()):
            if not line.strip():
                continue
            item = json.loads(line)
            rows.append({
                "id": str(item.get("unique_id", f"math500-{i:04d}")),
                "question": str(item.get("problem", "")).strip(),
                "gold_answer": str(item.get("answer", "")).strip(),
                "subject": str(item.get("subject", "")),
                "level": item.get("level"),
            })
        return rows
    except Exception:
        from datasets import load_dataset
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        return [
            {
                "id": str(item.get("unique_id", f"math500-{i:04d}")),
                "question": str(item["problem"]).strip(),
                "gold_answer": str(item["answer"]).strip(),
                "subject": str(item.get("subject", "")),
                "level": item.get("level"),
            }
            for i, item in enumerate(ds)
        ]


def prepare_all(out_dir: Path, include_math500: bool = True, audit_test_size: int = 500) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. GSM8K train & test
    train_pq = out_dir / "gsm8k_source_train.parquet"
    test_pq = out_dir / "gsm8k_source_test.parquet"
    test_jsonl = out_dir / "gsm8k_test.jsonl"
    if not (train_pq.exists() and test_pq.exists() and test_jsonl.exists()):
        raw_train = _load_gsm8k_split("train")
        raw_test = _load_gsm8k_split("test")

        train_rows = []
        for i, r in enumerate(raw_train):
            q = r["question"].strip()
            ans = r["answer"].strip()
            train_rows.append({
                "id": f"gsm8k-train-{i:05d}",
                "content": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": q},
                ],
                "teacher_response": ans,
                "question": q,
                "gold_answer": extract_gsm8k_gold(ans),
            })
        write_easygad_parquet(train_rows, train_pq)

        test_eval_rows = []
        test_pq_rows = []
        for i, r in enumerate(raw_test):
            q = r["question"].strip()
            ans = r["answer"].strip()
            gold = extract_gsm8k_gold(ans)
            test_eval_rows.append({
                "id": f"gsm8k-test-{i:05d}",
                "question": q,
                "gold_answer": gold,
                "gold_solution": ans,
            })
            if i < audit_test_size:
                test_pq_rows.append({
                    "id": f"gsm8k-test-{i:05d}",
                    "content": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": q},
                    ],
                    "teacher_response": ans,
                    "question": q,
                    "gold_answer": gold,
                })
        write_jsonl(test_eval_rows, test_jsonl)
        write_easygad_parquet(test_pq_rows, test_pq)
    else:
        ensure_easygad_schema(train_pq)
        ensure_easygad_schema(test_pq)
        print(f"[prepare] GSM8K already prepared in {out_dir}", flush=True)

    # 2. SVAMP test (1,000 OOD problems)
    svamp_jsonl = out_dir / "svamp_test.jsonl"
    if not svamp_jsonl.exists():
        svamp_rows = _load_svamp()
        write_jsonl(svamp_rows, svamp_jsonl)
    else:
        print(f"[prepare] SVAMP already prepared: {svamp_jsonl}", flush=True)

    # 3. Optional MATH-500 test
    math500_jsonl = out_dir / "math500_test.jsonl"
    if include_math500 and not math500_jsonl.exists():
        try:
            m500_rows = _load_math500()
            write_jsonl(m500_rows, math500_jsonl)
        except Exception as err:
            print(f"[WARN] Optional MATH-500 download failed (continuing without it): {err}", flush=True)
    elif math500_jsonl.exists():
        print(f"[prepare] MATH-500 already prepared: {math500_jsonl}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data/math_distill")
    parser.add_argument("--skip-math500", action="store_true")
    parser.add_argument("--audit-test-size", type=int, default=500)
    args = parser.parse_args()
    out_dir = args.out_dir if args.out_dir.is_absolute() else REPO_ROOT / args.out_dir
    prepare_all(out_dir, include_math500=not args.skip_math500, audit_test_size=args.audit_test_size)


if __name__ == "__main__":
    main()
