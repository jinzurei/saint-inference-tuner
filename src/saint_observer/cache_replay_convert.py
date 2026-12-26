"""Convert recorded MLX cache traces into offline replay input."""
import json

from .cache_hillclimb import evaluate


def unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key in replay input")
    return obj


def _seconds(record):
    if "ttft" in record:
        return record.get("ttft")
    if "ttft_s" in record:
        return record.get("ttft_s")
    return None


def convert(traces, manifest, baseline):
    """Keep only fields needed for local identity checks and latency ranking."""
    if not isinstance(traces, dict) or not isinstance(manifest, dict):
        raise ValueError("traces and manifest must be JSON objects")
    result = {"baseline": baseline, "runs": {}}
    for name, turns in traces.items():
        if not isinstance(turns, dict) or list(turns) != list(manifest):
            raise ValueError("each run must match the manifest turn IDs in order")
        rows = []
        for turn_id, record in turns.items():
            if not isinstance(record, dict):
                raise ValueError("each turn needs numeric ttft in seconds")
            seconds = _seconds(record)
            row = {
                "id": turn_id,
                "kind": manifest[turn_id],
                "tokens": record.get("tokens"),
                "prompt_tokens": record.get("n", record.get("prompt_tokens")),
                "cached_tokens": record.get("cached", record.get("cached_tokens")),
            }
            if isinstance(seconds, list):
                row["ttft_s"] = seconds
            elif type(seconds) in (int, float) and not isinstance(seconds, bool):
                row["ttft_ms"] = seconds * 1000
            elif "ttft_ms" in record:
                row["ttft_ms"] = record["ttft_ms"]
            else:
                raise ValueError("each turn needs numeric ttft in seconds")
            if "tool_ok" in record:
                row["tool_ok"] = record["tool_ok"]
            if "peak_gb" in record:
                row["peak_gb"] = record["peak_gb"]
            elif "peak_mlx_gb" in record:
                row["peak_gb"] = record["peak_mlx_gb"]
            for key in ("cold_ttft_s", "cold_ttft_ms", "warm_ttft_s", "warm_ttft_ms",
                        "decode_tps", "tok_s", "decode_tok_s",
                        "tool_name", "tool_status", "tool_result", "tool_call", "text"):
                if key in record:
                    row[key] = record[key]
            rows.append(row)
        result["runs"][name] = rows
    evaluate(result)
    return result
