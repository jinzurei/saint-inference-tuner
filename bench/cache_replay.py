"""Convert local MLX cache traces to Saint's offline hillclimb input."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from saint_observer.cache_hillclimb import evaluate  # noqa: E402
from saint_observer.cache_replay_convert import unique_keys as _unique_keys  # noqa: E402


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
            if not isinstance(record, dict) or type(record.get("ttft")) not in (int, float):
                raise ValueError("each turn needs numeric ttft in seconds")
            row = {
                "id": turn_id,
                "kind": manifest[turn_id],
                "tokens": record.get("tokens"),
                "prompt_tokens": record.get("n"),
                "cached_tokens": record.get("cached"),
                "ttft_ms": record["ttft"] * 1000,
            }
            if "tool_ok" in record:
                row["tool_ok"] = record["tool_ok"]
            rows.append(row)
        result["runs"][name] = rows
    # Use the same validation as the scorer before emitting any token IDs.
    evaluate(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, help="runs keyed by name, then turn ID")
    parser.add_argument("--manifest", required=True, help="turn ID to kind JSON, or - for stdin")
    parser.add_argument("--baseline", default="cache", help="reference run name (default cache)")
    args = parser.parse_args()
    try:
        source = (sys.stdin.read() if args.manifest == "-"
                  else Path(args.manifest).read_text(encoding="utf-8"))
        manifest = json.loads(source, object_pairs_hook=_unique_keys)
        traces = json.loads(args.traces.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
        result = convert(traces, manifest, args.baseline)
    except (OSError, ValueError, OverflowError) as error:
        parser.error(str(error))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
