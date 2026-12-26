"""Read-only comparison of local cache replay traces."""
import json
import sys

from .cache_hillclimb import evaluate
from .prompt_cache import os_explanation


def _unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key in replay input")
    return obj


def _render(report):
    yield "Lowest eligible total TTFT in this replay: " + report["winner"]
    for name, score in report["candidates"].items():
        state = "eligible" if score["eligible"] else "rejected"
        yield (f"{name} ({state}): {score['total_ttft_ms']:.2f} ms total, "
               f"{score['matched']}/{score['turns']} token traces match")
        if score["first_divergence"]:
            first = score["first_divergence"]
            yield f"  First mismatch on {first['id']}, token index {first['index']} (zero-based)"
        if score["failed_tools"]:
            yield "  Failed or unverified tool turns: " + ", ".join(score["failed_tools"])
        for kind, group in score["by_kind"].items():
            yield (f"  {kind}: {group['turns']} turns, {group['total_ttft_ms']:.2f} ms, "
                   f"{group['cached_tokens']}/{group['prompt_tokens']} prompt tokens cached")
    yield "Recorded workload only. No request was sent or setting changed."


def replay(args, sensor):
    try:
        if args.prompt or args.prompt_file or args.restarts_seen:
            raise ValueError("--replay cannot be combined with prompt analysis options")
        if args.replay == "-":
            data = json.load(sys.stdin, object_pairs_hook=_unique_keys)
        else:
            with open(args.replay, encoding="utf-8") as source:
                data = json.load(source, object_pairs_hook=_unique_keys)
        report = evaluate(data)
    except (ValueError, OSError) as exc:
        print(f"prompt-cache replay: {exc}", file=sys.stderr)
        print(os_explanation(sensor), file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print("\n".join(_render(report)))
        print(os_explanation(sensor))
    return 0
