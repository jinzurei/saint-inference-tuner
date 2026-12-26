"""One offline cache tuning step on matched, caller-recorded greedy turns.

The caller assigns an opaque ID to each workload turn, holding prompts, model,
sampling and timing boundaries fixed. Only IDs, counts and timings enter the
report. This module sends no requests and never changes a cache or setting.
"""

import math
from collections import defaultdict

from . import identity

KINDS = ("cold", "repeat", "append", "edit", "branch", "tool")


def _index(name, rows):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("run names must be nonempty strings")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{name}: expected a nonempty list of turns")
    turns = {}
    for index, row in enumerate(rows):
        where = f"{name} row {index}"
        if not isinstance(row, dict):
            raise ValueError(f"{where}: expected a turn object")
        key = row.get("id")
        if not isinstance(key, str) or not key.strip() or key in turns:
            raise ValueError(f"{where}: expected a unique nonempty string id")
        if row.get("kind") not in KINDS:
            raise ValueError(f"{where}: unknown turn kind")
        prompt, cached = row.get("prompt_tokens"), row.get("cached_tokens")
        if type(prompt) is not int or prompt <= 0:
            raise ValueError(f"{where}: prompt_tokens must be a positive integer")
        if type(cached) is not int or not 0 <= cached <= prompt:
            raise ValueError(f"{where}: cached_tokens must be an integer from 0 to prompt_tokens")
        if row["kind"] == "cold" and cached:
            raise ValueError(f"{where}: cold turns must start with no cached tokens")
        ms = row.get("ttft_ms")
        if type(ms) not in (int, float) or not 0 < ms < math.inf:
            raise ValueError(f"{where}: ttft_ms must be finite and positive")
        tokens = row.get("tokens")
        if not isinstance(tokens, list) or not tokens or any(
                type(t) is not int or t < 0 for t in tokens):
            raise ValueError(f"{where}: tokens must be a nonempty list of nonnegative integer IDs")
        if "tool_ok" in row and not isinstance(row["tool_ok"], bool):
            raise ValueError(f"{where}: tool_ok must be a boolean")
        turns[key] = row
    return turns


def _stats(rows):
    try:
        total = math.fsum(r["ttft_ms"] for r in rows)
    except OverflowError as exc:
        raise ValueError("total ttft_ms exceeds the supported range") from exc
    return {
        "turns": len(rows),
        "total_ttft_ms": total,
        "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "cached_tokens": sum(r["cached_tokens"] for r in rows),
    }


def _traces(turns):
    return {key: {"tokens": row["tokens"]} for key, row in turns.items()}


def _score(name, turns, reference, traces):
    if list(turns) != list(reference):
        raise ValueError(f"{name}: turn IDs or order differ from baseline")
    groups = defaultdict(list)
    failed = []
    for key, base in reference.items():
        row = turns[key]
        if row["kind"] != base["kind"] or row["prompt_tokens"] != base["prompt_tokens"]:
            raise ValueError(f"{name}: {key} has a different kind or prompt_tokens from baseline")
        needs_check = row["kind"] == "tool" or "tool_ok" in base
        if not row.get("tool_ok", not needs_check):
            failed.append(key)
        groups[row["kind"]].append(row)

    check = identity.compare(traces, _traces(turns))
    first = next(({"id": key, "index": check["per_prompt"][key]["first_divergence"]}
                  for key in reference if not check["per_prompt"][key]["identical"]), None)
    return {
        **_stats(turns.values()),
        "by_kind": {kind: _stats(rows) for kind, rows in groups.items()},
        "eligible": check["identical"] and not failed,
        "matched": check["passed"],
        "first_divergence": first,
        "failed_tools": failed,
    }


def evaluate(data):
    """Return the lowest total TTFT among token-identical, tool-safe runs.

    Each run must cover the same ordered sequence of turn IDs. A tool turn needs
    explicit success. Divergence indices are zero-based within a generated
    trace, choosing the first differing turn in baseline order. Ties favor
    the baseline, then the alphabetically first run.
    """
    if not isinstance(data, dict) or not isinstance(data.get("runs"), dict):
        raise ValueError("expected an object containing runs")
    baseline, runs = data.get("baseline"), data["runs"]
    if not isinstance(baseline, str) or baseline not in runs or len(runs) < 2:
        raise ValueError("expected a named baseline and at least one other run")
    reference = _index(baseline, runs[baseline])
    traces = _traces(reference)
    scores = {}
    for name, rows in runs.items():
        turns = reference if name == baseline else _index(name, rows)
        scores[name] = _score(name, turns, reference, traces)
    if not scores[baseline]["eligible"]:
        raise ValueError("baseline must have successful tool results")
    # Seconds-to-ms conversion can shift mathematically equal totals by
    # a few floating-point units. Compare to a single minimum, not pairwise.
    eligible = {name: score["total_ttft_ms"] for name, score in scores.items()
                if score["eligible"]}
    best = min(eligible.values())
    tied = (name for name, ms in eligible.items() if math.isclose(ms, best, rel_tol=1e-15))
    winner = min(tied, key=lambda name: (name != baseline, name))
    return {"baseline": baseline, "winner": winner, "candidates": scores}
