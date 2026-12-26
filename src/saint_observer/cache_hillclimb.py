"""One offline cache tuning step on matched, caller-recorded greedy turns.

The caller assigns an opaque ID to each workload turn, holding prompts, model,
sampling and timing boundaries fixed. Only IDs, counts and timings enter the
report. This module sends no requests and never changes a cache or setting.
"""

import math
from collections import defaultdict

from . import identity


def _finite_positive(value):
    if type(value) not in (int, float) or isinstance(value, bool) or value <= 0:
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _median(values):
    vals = sorted(values)
    n = len(vals)
    mid = n // 2
    if n % 2:
        return float(vals[mid])
    return (vals[mid - 1] + vals[mid]) / 2.0


def _ttft_ms(row, where):
    raw = row.get("ttft_ms")
    if raw is None:
        seconds = row.get("ttft_s", row.get("ttft"))
        if isinstance(seconds, list):
            if not seconds or any(not _finite_positive(v) for v in seconds):
                raise ValueError(f"{where}: repeated ttft seconds must be finite and positive")
            ms_values = [float(v) * 1000.0 for v in seconds]
            return _median(ms_values), max(ms_values) - min(ms_values)
        if not _finite_positive(seconds):
            raise ValueError(f"{where}: ttft_ms, ttft_s, or ttft must be finite and positive")
        return float(seconds) * 1000.0, 0.0
    if isinstance(raw, list):
        if not raw or any(not _finite_positive(v) for v in raw):
            raise ValueError(f"{where}: repeated ttft_ms values must be finite and positive")
        values = [float(v) for v in raw]
        return _median(values), max(values) - min(values)
    if not _finite_positive(raw):
        raise ValueError(f"{where}: ttft_ms must be finite and positive")
    return float(raw), 0.0


def _looks_like_text(value):
    if not isinstance(value, str):
        return False
    if any(ch.isspace() for ch in value):
        return True
    if "/" in value or "\\" in value:
        return True
    return len(value) > 48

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
        ms, spread = _ttft_ms(row, where)
        row = dict(row)
        row["ttft_ms"] = ms
        row["ttft_spread_ms"] = spread
        peak = row.get("peak_gb")
        if peak is not None:
            if type(peak) is bool or type(peak) not in (int, float) or not math.isfinite(peak) or peak < 0:
                raise ValueError(f"{where}: peak_gb must be a finite nonnegative number")
        tokens = row.get("tokens")
        if not isinstance(tokens, list) or not tokens or any(
                type(t) is not int or t < 0 for t in tokens):
            raise ValueError(f"{where}: tokens must be a nonempty list of nonnegative integer IDs")
        if "tool_ok" in row and not isinstance(row["tool_ok"], bool):
            raise ValueError(f"{where}: tool_ok must be a boolean")
        _validate_optional_metrics(row, where)
        _validate_tool_fields(row, where)
        turns[key] = row
    return turns


OPTIONAL_SECONDS = ("cold_ttft_s", "warm_ttft_s")
OPTIONAL_MS = ("cold_ttft_ms", "warm_ttft_ms")
OPTIONAL_TPS = ("decode_tps", "tok_s", "decode_tok_s")
TOOL_DETAIL_FIELDS = ("tool_name", "tool_status", "tool_result")


def _finite_nonnegative(value):
    if type(value) not in (int, float) or isinstance(value, bool) or value < 0:
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _validate_optional_metrics(row, where):
    for key in OPTIONAL_SECONDS + OPTIONAL_MS + OPTIONAL_TPS:
        if key not in row:
            continue
        if not _finite_nonnegative(row[key]):
            raise ValueError(f"{where}: {key} must be a finite nonnegative number")
    if "text" in row and not isinstance(row["text"], str):
        raise ValueError(f"{where}: text must be a string")


def _validate_tool_fields(row, where):
    call = row.get("tool_call")
    if call is not None and not isinstance(call, dict):
        raise ValueError(f"{where}: tool_call must be an object")
    sources = [row]
    if isinstance(call, dict):
        sources.append(call)
    for source in sources:
        for key in TOOL_DETAIL_FIELDS + ("name", "status", "result"):
            if key not in source:
                continue
            value = source[key]
            if isinstance(value, bool) or value is None:
                continue
            if isinstance(value, (str, int, float)):
                if isinstance(value, float) and not math.isfinite(value):
                    raise ValueError(f"{where}: {key} must be finite")
                continue
            raise ValueError(f"{where}: {key} must be a string, number, or boolean")


def _tool_view(row):
    view = {}
    if "tool_ok" in row:
        view["tool_ok"] = row["tool_ok"]
    call = row.get("tool_call") if isinstance(row.get("tool_call"), dict) else {}
    aliases = {
        "tool_name": ("tool_name", "name"),
        "tool_status": ("tool_status", "status"),
        "tool_result": ("tool_result", "result"),
    }
    for dest, keys in aliases.items():
        for source in (row, call):
            found = False
            for key in keys:
                if key in source:
                    view[dest] = source[key]
                    found = True
                    break
            if found:
                break
    return view


def _short(value):
    if isinstance(value, str) and len(value) > 80:
        return value[:80]
    return value


def _tool_differs(base, row):
    expected = _tool_view(base)
    actual = _tool_view(row)
    for key in TOOL_DETAIL_FIELDS:
        if key in expected or key in actual:
            if expected.get(key) != actual.get(key):
                return True
    return False


def _median_or_none(values):
    if not values:
        return None
    return _median(values)


def _tradeoff(turns):
    cold = []
    warm = []
    decode = []
    for row in turns.values():
        if "cold_ttft_s" in row:
            cold.append(float(row["cold_ttft_s"]))
        elif "cold_ttft_ms" in row:
            cold.append(float(row["cold_ttft_ms"]) / 1000.0)
        elif row.get("kind") == "cold":
            cold.append(float(row["ttft_ms"]) / 1000.0)
        if "warm_ttft_s" in row:
            warm.append(float(row["warm_ttft_s"]))
        elif "warm_ttft_ms" in row:
            warm.append(float(row["warm_ttft_ms"]) / 1000.0)
        elif row.get("kind") == "repeat":
            warm.append(float(row["ttft_ms"]) / 1000.0)
        for key in OPTIONAL_TPS:
            if key in row:
                decode.append(float(row[key]))
                break
    if not warm:
        warm = [float(row["ttft_ms"]) / 1000.0 for row in turns.values() if row.get("kind") != "cold"]
    peaks = [row["peak_gb"] for row in turns.values() if "peak_gb" in row and row.get("peak_gb") is not None]
    return {
        "cold_ttft_s": _median_or_none(cold),
        "warm_ttft_s": _median_or_none(warm),
        "decode_tps": _median_or_none(decode),
        "peak_gb": max(peaks) if peaks else None,
    }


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
    traces = {}
    for key, row in turns.items():
        item = {"tokens": row["tokens"]}
        if isinstance(row.get("text"), str):
            item["text"] = row["text"]
        traces[key] = item
    return traces


def _score(name, turns, reference, traces, memory_cap_gb=None):
    if list(turns) != list(reference):
        raise ValueError(f"{name}: turn IDs or order differ from baseline")
    groups = defaultdict(list)
    failed = []
    tool_diffs = []
    for key, base in reference.items():
        row = turns[key]
        if row["kind"] != base["kind"] or row["prompt_tokens"] != base["prompt_tokens"]:
            raise ValueError(f"{name}: {key} has a different kind or prompt_tokens from baseline")
        needs_check = row["kind"] == "tool" or "tool_ok" in base
        tool_failed = not row.get("tool_ok", not needs_check)
        structured = _tool_differs(base, row)
        if tool_failed or structured:
            failed.append(key)
            expected = _tool_view(base)
            actual = _tool_view(row)
            tool_diffs.append({
                "id": key,
                "expected": {k: _short(v) for k, v in expected.items()},
                "actual": {k: _short(v) for k, v in actual.items()},
            })
        groups[row["kind"]].append(row)

    check = identity.compare(traces, _traces(turns))
    first = None
    divergence_diff = None
    for key in reference:
        item = check["per_prompt"][key]
        if item.get("identical"):
            continue
        first = {"id": key, "index": item.get("first_divergence")}
        divergence_diff = {
            "id": key,
            "index": item.get("first_divergence"),
            "baseline_token": item.get("baseline_token"),
            "candidate_token": item.get("candidate_token"),
        }
        if "baseline_text_snippet" in item:
            divergence_diff["baseline_text_snippet"] = item["baseline_text_snippet"]
        if "candidate_text_snippet" in item:
            divergence_diff["candidate_text_snippet"] = item["candidate_text_snippet"]
        break
    peaks = [row["peak_gb"] for row in turns.values() if "peak_gb" in row and row.get("peak_gb") is not None]
    over_cap = False
    missing_peak_gb = False
    if memory_cap_gb is not None:
        if any("peak_gb" not in row or row.get("peak_gb") is None for row in turns.values()):
            missing_peak_gb = True
        elif peaks and max(peaks) > memory_cap_gb:
            over_cap = True
    spread = math.fsum(row.get("ttft_spread_ms", 0.0) for row in turns.values())
    return {
        **_stats(turns.values()),
        "by_kind": {kind: _stats(rows) for kind, rows in groups.items()},
        "eligible": check["identical"] and not failed and not over_cap and not missing_peak_gb,
        "matched": check["passed"],
        "first_divergence": first,
        "divergence_diff": divergence_diff,
        "failed_tools": failed,
        "tool_diffs": tool_diffs,
        "tradeoff": _tradeoff(turns),
        "generated_tokens": sum(len(row["tokens"]) for row in turns.values()),
        "ttft_spread_ms": spread,
        "peak_gb": max(peaks) if peaks else None,
        "over_memory_cap": over_cap,
        "missing_peak_gb": missing_peak_gb,
    }


def evaluate(data, memory_cap_gb=None):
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
        scores[name] = _score(name, turns, reference, traces, memory_cap_gb)
    base_score = scores[baseline]
    if memory_cap_gb is not None and base_score.get("missing_peak_gb"):
        raise ValueError("baseline is missing peak_gb under --memory-cap-gb")
    if memory_cap_gb is not None and base_score.get("over_memory_cap"):
        raise ValueError("baseline exceeded the memory cap")
    if not base_score["eligible"]:
        raise ValueError("baseline must have successful tool results")
    # Seconds-to-ms conversion can shift mathematically equal totals by
    # a few floating-point units. Compare to a single minimum, not pairwise.
    eligible = {name: score["total_ttft_ms"] for name, score in scores.items()
                if score["eligible"]}
    best = min(eligible.values())
    tied = (name for name, ms in eligible.items() if math.isclose(ms, best, rel_tol=1e-15))
    winner = min(tied, key=lambda name: (name != baseline, name))
    warnings = []
    for name, rows in runs.items():
        if _looks_like_text(name):
            warnings.append("run name looks like text or a path and is echoed in the report: %s" % name)
        for row in rows:
            if isinstance(row, dict) and _looks_like_text(row.get("id")):
                warnings.append("turn id looks like text or a path and is echoed in the report: %s" % row.get("id"))
    within_noise = False
    if winner != baseline and winner in scores and baseline in scores:
        gap = abs(scores[winner]["total_ttft_ms"] - scores[baseline]["total_ttft_ms"])
        spread = max(scores[winner].get("ttft_spread_ms", 0.0), scores[baseline].get("ttft_spread_ms", 0.0))
        within_noise = spread > 0 and gap < spread
    return {
        "baseline": baseline,
        "winner": winner,
        "candidates": scores,
        "within_noise": within_noise,
        "greedy_assumed": True,
        "names_and_ids_echoed": True,
        "warnings": warnings,
        "memory_cap_gb": memory_cap_gb,
    }
