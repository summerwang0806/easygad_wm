#!/usr/bin/env python3
"""Experiment H2: Key-free local-structure destruction operators on paraphrased training data.

Applies one of three local-structure destruction transformations to `teacher_response`
(never uses any watermark key k*, preserves exact 7-column EasyGAD parquet schema):
  1. `shuffle`: Word-order permutation (within sentence / sliding window / full response)
     with adjacent-bigram breaking so n=1,2,3 retention drops near 0 while preserving
     exact unigram bag-of-words vocabulary.
  2. `synonym`: Aggressive lexical synonym substitution via:
       - `wordnet` (CPU, NLTK WordNet POS-aware replacement), OR
       - `vllm` (local unwatermarked LLM, e.g. Qwen2.5-14B-Instruct), OR
       - `openai` (OpenAI-compatible proxy endpoint via OPENAI_API_KEY / --api-base).
  3. `backtranslate`: Two-hop round-trip translation (En -> Pivot Lang -> En, default zh) via:
       - `vllm` (default: local unwatermarked Qwen2.5-14B-Instruct, fast & reproducible), OR
       - `openai` (OpenAI-compatible proxy endpoint).

All LLM backends support atomic `.progress.jsonl` checkpointing & auto-resume.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from diagnostics.common.metrics import write_json_atomic

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
WORD_TOKEN_RE = re.compile(r"([A-Za-z]+(?:'[A-Za-z]+)?)")

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "as", "is", "was", "are", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "shall", "should", "can", "could", "may", "might",
    "must", "not", "no", "nor", "so", "yet", "it", "its", "this", "that", "these", "those",
    "he", "she", "they", "we", "you", "i", "me", "him", "her", "us", "them", "my", "your",
    "his", "our", "their", "which", "who", "whom", "whose", "what", "when", "where", "why", "how",
}


# ---------------------------------------------------------------------------
# Mode 1: Word-order shuffling (pure Python, deterministic, breaks adjacent bigrams)
# ---------------------------------------------------------------------------
def _bigram_breaking_shuffle(words: list[str], rng: random.Random, max_tries: int = 12) -> list[str]:
    if len(words) <= 1:
        return list(words)
    if len(words) == 2:
        return [words[1], words[0]]
    orig_bigrams = {(words[i].lower(), words[i + 1].lower()) for i in range(len(words) - 1)}
    best = list(words)
    best_overlap = len(orig_bigrams) + 1
    for _ in range(max_tries):
        cand = list(words)
        rng.shuffle(cand)
        overlap = sum(1 for i in range(len(cand) - 1) if (cand[i].lower(), cand[i + 1].lower()) in orig_bigrams)
        if overlap == 0:
            return cand
        if overlap < best_overlap:
            best_overlap = overlap
            best = cand
    return best


def transform_shuffle(text: str, rng: random.Random, scope: str = "sentence", window_size: int = 6) -> str:
    if not text.strip():
        return text
    if scope == "full":
        words = text.split()
        return " ".join(_bigram_breaking_shuffle(words, rng))
    if scope == "window":
        words = text.split()
        out: list[str] = []
        w = max(2, int(window_size))
        for start in range(0, len(words), w):
            out.extend(_bigram_breaking_shuffle(words[start : start + w], rng))
        return " ".join(out)
    # Default: sentence-level shuffle (preserves sentence boundaries while breaking local n-grams)
    sents = SENT_SPLIT_RE.split(text.strip())
    out_sents = []
    for sent in sents:
        words = sent.split()
        if len(words) <= 1:
            out_sents.append(sent)
            continue
        # Preserve terminal punctuation on the final word for cleaner readability
        punct = ""
        last = words[-1]
        if len(last) > 1 and last[-1] in ".!?;:":
            punct = last[-1]
            words[-1] = last[:-1]
        shuf = _bigram_breaking_shuffle(words, rng)
        if punct:
            shuf[-1] = shuf[-1] + punct
        out_sents.append(" ".join(shuf))
    return " ".join(out_sents)


# ---------------------------------------------------------------------------
# Mode 2a: WordNet CPU Synonym Replacement (key-free)
# ---------------------------------------------------------------------------
class WordNetSynonymReplacer:
    def __init__(self, replace_prob: float = 0.85, nltk_data_dir: Path | None = None):
        import nltk
        from nltk.corpus import wordnet as wn

        if nltk_data_dir and nltk_data_dir.exists():
            nltk.data.path.insert(0, str(nltk_data_dir))
        try:
            wn.synsets("good")
        except LookupError:
            nltk.download("wordnet", quiet=True)
            nltk.download("omw-1.4", quiet=True)
        self.wn = wn
        self.replace_prob = float(replace_prob)
        self._cache: dict[str, list[str]] = {}

    def _synonyms(self, word_lower: str) -> list[str]:
        if word_lower in self._cache:
            return self._cache[word_lower]
        cands: list[str] = []
        seen = {word_lower}
        for syn in self.wn.synsets(word_lower):
            for lemma in syn.lemmas():
                name = lemma.name().replace("_", " ").strip()
                low = name.lower()
                # Prefer clean single-word alphabetic synonyms to preserve grammar
                if low not in seen and " " not in name and name.isalpha() and len(name) >= 2:
                    seen.add(low)
                    cands.append(name)
        self._cache[word_lower] = cands
        return cands

    def transform(self, text: str, rng: random.Random) -> str:
        def _repl(match: re.Match[str]) -> str:
            tok = match.group(1)
            low = tok.lower()
            if len(low) <= 2 or low in STOPWORDS or rng.random() > self.replace_prob:
                return tok
            cands = self._synonyms(low)
            if not cands:
                return tok
            sub = rng.choice(cands[: min(len(cands), 6)])
            if tok.isupper():
                return sub.upper()
            if tok[0].isupper():
                return sub.capitalize()
            return sub

        return WORD_TOKEN_RE.sub(_repl, text)


# ---------------------------------------------------------------------------
# LLM Backends (local unwatermarked vLLM OR OpenAI-compatible proxy API)
# ---------------------------------------------------------------------------
def _vllm_generate_batch(
    llm: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    system_prompt: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
) -> list[str]:
    from vllm import SamplingParams

    rendered = []
    for p in prompts:
        msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": p}]
        if getattr(tokenizer, "chat_template", None):
            rendered.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        else:
            rendered.append(f"System: {system_prompt}\nUser: {p}\nAssistant:")
    sp = SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=seed)
    outs = llm.generate(rendered, sp)
    return [o.outputs[0].text.strip() if o.outputs else "" for o in outs]


def _openai_chat_single(
    api_base: str,
    api_key: str,
    api_model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    seed: int,
    timeout: int = 120,
    max_retries: int = 4,
) -> str:
    url = api_base.rstrip("/") + "/chat/completions"
    body = json.dumps(
        {
            "model": api_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}

    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return str(data["choices"][0]["message"]["content"]).strip()
        except Exception as exc:
            last_err = exc
            time.sleep(min(2.0 * (2**attempt), 20.0))
    raise RuntimeError(f"OpenAI-compatible request failed after {max_retries} attempts: {last_err}")


def _load_progress(progress_path: Path) -> dict[int, str]:
    done: dict[int, str] = {}
    if not progress_path.exists():
        return done
    with progress_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            done[int(obj["idx"])] = str(obj["text"])
    return done


def _append_progress(progress_path: Path, items: list[tuple[int, str]]) -> None:
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    with progress_path.open("a", encoding="utf-8") as f:
        for idx, text in items:
            f.write(json.dumps({"idx": idx, "text": text}, ensure_ascii=False) + "\n")


def run_llm_transform(
    responses: list[str],
    mode: str,
    backend: str,
    args: argparse.Namespace,
    progress_path: Path,
) -> list[str]:
    done = {} if args.overwrite else _load_progress(progress_path)
    pending_indices = [i for i in range(len(responses)) if i not in done]
    print(f"[h2:{mode}:{backend}] total={len(responses)}, cached={len(done)}, pending={len(pending_indices)}", flush=True)

    pivot = args.pivot_lang
    if mode == "synonym":
        sys_p = (
            "You are a strict lexical editor. Rewrite the given text by replacing nearly every content word "
            "and phrasing with different synonyms and alternative syntax while preserving the exact facts and meaning. "
            "Do NOT reuse exact multi-word phrases from the input. Output ONLY the rewritten text."
        )
    elif mode == "backtranslate":
        sys_p_fwd = (
            f"You are a professional translator. Translate the following English text accurately into {pivot}. "
            "Output ONLY the translation with no commentary."
        )
        sys_p_bwd = (
            f"You are a professional translator. Translate the following {pivot} text into natural, clear English "
            "using fresh, idiomatic phrasing. Output ONLY the English translation with no commentary."
        )
    else:
        raise ValueError(f"Unsupported LLM mode: {mode}")

    if pending_indices and backend == "vllm":
        os.environ.setdefault("VLLM_USE_V1", "0")
        from transformers import AutoTokenizer
        from vllm import LLM

        model_path = args.llm_model
        if not Path(model_path).exists():
            alt = model_path.replace("/app/", "/shared/") if "/app/" in model_path else model_path.replace("/shared/", "/app/")
            if Path(alt).exists():
                model_path = alt
        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        llm = LLM(
            model=model_path,
            dtype="bfloat16",
            gpu_memory_utilization=args.gpu_memory_utilization,
            trust_remote_code=True,
            max_model_len=args.max_model_len,
            seed=args.seed,
        )
        chunk = max(1, int(args.llm_chunk_size))
        for s in range(0, len(pending_indices), chunk):
            batch_idxs = pending_indices[s : s + chunk]
            batch_src = [responses[i] for i in batch_idxs]
            if mode == "synonym":
                outs = _vllm_generate_batch(
                    llm, tok, batch_src, sys_p, args.temperature, args.top_p, args.max_new_tokens, args.seed + s
                )
            else:
                pivots = _vllm_generate_batch(
                    llm, tok, batch_src, sys_p_fwd, args.temperature, args.top_p, args.max_new_tokens, args.seed + s
                )
                outs = _vllm_generate_batch(
                    llm, tok, pivots, sys_p_bwd, args.temperature, args.top_p, args.max_new_tokens, args.seed + s + 100000
                )
            pairs = []
            for idx, txt in zip(batch_idxs, outs):
                final_txt = txt if txt.strip() else responses[idx]
                done[idx] = final_txt
                pairs.append((idx, final_txt))
            _append_progress(progress_path, pairs)
            print(f"[h2:{mode}:vllm] completed {len(done)}/{len(responses)}", flush=True)

    elif pending_indices and backend == "openai":
        api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            raise ValueError("OpenAI backend requires --api-key or OPENAI_API_KEY env var.")
        from concurrent.futures import ThreadPoolExecutor

        def _work(idx: int) -> tuple[int, str]:
            src = responses[idx]
            if mode == "synonym":
                out = _openai_chat_single(
                    args.api_base, api_key, args.api_model, sys_p, src, args.temperature, args.max_new_tokens, args.seed + idx
                )
            else:
                mid = _openai_chat_single(
                    args.api_base, api_key, args.api_model, sys_p_fwd, src, args.temperature, args.max_new_tokens, args.seed + idx
                )
                out = _openai_chat_single(
                    args.api_base, api_key, args.api_model, sys_p_bwd, mid, args.temperature, args.max_new_tokens, args.seed + idx + 100000
                )
            return idx, (out if out.strip() else src)

        chunk = max(1, int(args.api_workers) * 4)
        with ThreadPoolExecutor(max_workers=args.api_workers) as ex:
            for s in range(0, len(pending_indices), chunk):
                batch_idxs = pending_indices[s : s + chunk]
                pairs = list(ex.map(_work, batch_idxs))
                for idx, txt in pairs:
                    done[idx] = txt
                _append_progress(progress_path, pairs)
                print(f"[h2:{mode}:openai] completed {len(done)}/{len(responses)}", flush=True)

    return [done[i] for i in range(len(responses))]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="Input paraphrased training parquet (e.g. UP-DIPPER)")
    p.add_argument("--output", type=Path, required=True, help="Output destroyed training parquet")
    p.add_argument("--mode", choices=["shuffle", "synonym", "backtranslate"], required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-samples", type=int, default=None, help="Optional cap for smoke testing")

    # Shuffle options
    p.add_argument("--shuffle-scope", choices=["sentence", "window", "full"], default="sentence")
    p.add_argument("--window-size", type=int, default=6)

    # Synonym options
    p.add_argument("--synonym-backend", choices=["wordnet", "vllm", "openai"], default="wordnet")
    p.add_argument("--synonym-replace-prob", type=float, default=0.85)
    p.add_argument("--nltk-data", type=Path, default=REPO_ROOT / "baseline_acl/nltk_data")

    # Back-translation options
    p.add_argument("--bt-backend", choices=["vllm", "openai"], default="vllm")
    p.add_argument("--pivot-lang", type=str, default="Chinese")

    # Shared LLM backend options (vLLM / OpenAI-compatible proxy)
    p.add_argument("--llm-model", type=str, default="/app/public_models/Qwen2.5-14B-Instruct")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--llm-chunk-size", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--api-base", type=str, default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    p.add_argument("--api-key", type=str, default=None)
    p.add_argument("--api-model", type=str, default="gpt-4o-mini")
    p.add_argument("--api-workers", type=int, default=8)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)

    t0 = time.time()
    tbl = pq.read_table(str(args.input))
    if args.max_samples is not None:
        tbl = tbl.slice(0, min(args.max_samples, tbl.num_rows))
    responses = tbl["teacher_response"].to_pylist()
    rng = random.Random(args.seed)

    progress_path = args.output.with_suffix(args.output.suffix + ".progress.jsonl")
    if args.mode == "shuffle":
        new_responses = [
            transform_shuffle(r, random.Random(args.seed + i), scope=args.shuffle_scope, window_size=args.window_size)
            if isinstance(r, str)
            else ""
            for i, r in enumerate(responses)
        ]
    elif args.mode == "synonym":
        if args.synonym_backend == "wordnet":
            replacer = WordNetSynonymReplacer(replace_prob=args.synonym_replace_prob, nltk_data_dir=args.nltk_data)
            new_responses = [
                replacer.transform(r, random.Random(args.seed + i)) if isinstance(r, str) else ""
                for i, r in enumerate(responses)
            ]
        else:
            new_responses = run_llm_transform(responses, "synonym", args.synonym_backend, args, progress_path)
    else:
        new_responses = run_llm_transform(responses, "backtranslate", args.bt_backend, args, progress_path)

    # Replace ONLY teacher_response, preserving exact EasyGAD schema & metadata
    col_idx = tbl.schema.get_field_index("teacher_response")
    new_col = pa.array(new_responses, type=tbl.schema.field(col_idx).type)
    out_tbl = tbl.set_column(col_idx, "teacher_response", new_col)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(out_tbl, str(args.output))

    changed = sum(1 for a, b in zip(responses, new_responses) if a != b)
    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input": str(args.input),
        "output": str(args.output),
        "mode": args.mode,
        "rows": out_tbl.num_rows,
        "changed_rows": changed,
        "uses_secret_key": False,
        "elapsed_sec": round(time.time() - t0, 2),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "api_key"},
    }
    write_json_atomic(args.output.with_suffix(args.output.suffix + ".audit.json"), audit)
    print(f"[h2:{args.mode}] Wrote {out_tbl.num_rows} rows ({changed} changed) -> {args.output} ({audit['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
