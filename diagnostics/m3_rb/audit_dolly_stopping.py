"""Read-only CPU audit of Dolly-500 stopping metrics. Run from the EasyGAD root.

    python3 diagnostics/m3_rb/audit_dolly_stopping.py
    python3 diagnostics/m3_rb/audit_dolly_stopping.py path/to/*_dolly_test.jsonl

The default inputs are the two Table 14 manifests and the six paper-table
generations. This file also works over stdin (python3 -) without repo imports.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def _nonnegative_int(value):
    return type(value) is int and value >= 0


def _finish_reason(row, generation):
    top = row.get("finish_reason")
    nested = generation.get("finish_reason")
    if top is not None and nested is not None and top != nested:
        return None
    reason = top if top is not None else nested
    return reason if reason in ("stop", "length") else None


def audit_file(path: Path) -> dict:
    """Only publish a rate if all 500 distinct examples support that metric."""
    stats = dict(samples=0, finish_known=0, eos_known=0, length_known=0,
                 stop_pct=None, eos_end_pct=None, below_cap_pct=None, status="ok")
    ids = set()
    stops = eos = below = 0
    try:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
                stats["samples"] += 1
                key = row.get("id")
                if (isinstance(key, str) and key.strip()) or _nonnegative_int(key):
                    ids.add(key)
                gen = row.get("generation")
                gen = gen if isinstance(gen, dict) else {}
                reason = _finish_reason(row, gen)
                if reason is not None:
                    stats["finish_known"] += 1
                    stops += reason == "stop"

                # A stop string can also produce "stop". Check the original
                # token against the generator's EOS IDs before reporting EOS.
                last = row.get("last_token_id")
                eos_ids = row.get("eos_token_ids")
                if (reason is not None and _nonnegative_int(last) and isinstance(eos_ids, list)
                        and eos_ids and all(_nonnegative_int(i) for i in eos_ids)):
                    stats["eos_known"] += 1
                    eos += reason == "stop" and last in eos_ids

                # Reproduce the historical Table 14 length proxy only where
                # both recorded values exist. Never substitute a word count.
                length, cap = row.get("num_tokens"), gen.get("max_new_tokens")
                if _nonnegative_int(length) and type(cap) is int and cap > 0:
                    stats["length_known"] += 1
                    below += length < cap
    except FileNotFoundError:
        stats["status"] = "missing file"
        return stats
    except (ValueError, OSError) as error:
        stats["status"] = f"read error: {error}"
        return stats

    n = stats["samples"]
    if n != 500 or len(ids) != n:
        stats["status"] = f"expected 500 unique IDs, got {len(ids)}"
        return stats
    for known, count, metric in (("finish_known", stops, "stop_pct"),
                                 ("eos_known", eos, "eos_end_pct"),
                                 ("length_known", below, "below_cap_pct")):
        if stats[known] == n:
            stats[metric] = round(100 * count / n, 2)
    return stats


def paper_inputs():
    results = Path("diagnostics/results")
    for folder in ("nll", "table14_gaps"):
        manifest = results / "utility_audit" / folder / "stratified_nll_results.json"
        if not manifest.is_file():
            print(f"Skipping historical models from missing manifest {manifest}", file=sys.stderr)
            continue
        data = json.loads(manifest.read_text(encoding="utf-8"))
        for record in data["dolly_generation_stats"]:
            # These manifests were produced on the server. Resolve paths
            # against the checkout being audited, including local copies.
            path = record["jsonl_path"].split("/EasyGAD/")[-1]
            yield record["model_name"], Path(path), record["eos_end_pct"]
    for n in (1, 2, 3):
        for method in ("A_gain", "RB_cross"):
            name = f"{method}_n{n}_s42_dolly"
            path = results / "m3_rb/paper_tables/eval_suite" / name / "dolly_quality"
            yield name, path / f"{name}_dolly_test.jsonl", None


def pct(value):
    return "N/A" if value is None else f"{value:.1f}%"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path, help="Audit only these Dolly JSONL files")
    args = parser.parse_args()
    inputs = ((p.stem, p, None) for p in args.files) if args.files else paper_inputs()
    print("| Model | Rows | Length / Finish / EOS known | Below cap | Stop | EOS end | Notes |")
    print("|---|---:|---:|---:|---:|---:|---|")
    for name, path, old in inputs:
        stats = audit_file(path)
        notes = [] if stats["status"] == "ok" else [stats["status"]]
        if old is not None and stats["below_cap_pct"] is not None and pct(old) != pct(stats["below_cap_pct"]):
            notes.append(f"differs from historical {pct(old)}")
        if name == "sft_u_npo_s42":
            notes.append("collapsed NPO, keep -- in paper")
        print(f"| `{name}` | {stats['samples']} | {stats['length_known']} / {stats['finish_known']} / "
              f"{stats['eos_known']} | {pct(stats['below_cap_pct'])} | {pct(stats['stop_pct'])} | "
              f"{pct(stats['eos_end_pct'])} | {', '.join(notes)} |")
    print("\nBelow cap uses re-tokenized answer length < recorded generation limit. "
          "Stop uses finish_reason=stop. EOS end also requires a matching final EOS token. "
          "N/A indicates insufficient evidence.")


if __name__ == "__main__":
    main()
