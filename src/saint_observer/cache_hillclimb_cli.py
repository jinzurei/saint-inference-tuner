"""Read-only comparison of local cache replay traces."""
import json
import math
import sys

from .cache_hillclimb import evaluate
from .cache_replay_convert import convert, unique_keys


REPLAY_NOTE = (
    "Offline replay compares recorded files only. It sends no request and changes no setting. "
    "The same file comparison applies on Linux, macOS, and Windows. "
    "Greedy decoding is assumed. Run names and turn ids are echoed in the report."
)


def _render(report):
    yield "Lowest eligible total TTFT in this replay: " + report["winner"]
    if report.get("within_noise"):
        yield "Winner gap versus baseline is within the recorded measurement spread."
    for name, score in report["candidates"].items():
        state = "eligible" if score["eligible"] else "rejected"
        yield ("%s (%s): %.2f ms total, spread %.2f ms, %d/%d token traces match, %d generated tokens" % (
            name, state, score["total_ttft_ms"], score.get("ttft_spread_ms", 0.0),
            score["matched"], score["turns"], score.get("generated_tokens", 0)))
        if score.get("over_memory_cap"):
            yield "  Rejected for peak memory above the memory cap"
        if score.get("missing_peak_gb"):
            yield "  Rejected for missing peak_gb under --memory-cap-gb"
        trade = score.get("tradeoff") or {}
        bits = []
        if trade.get("cold_ttft_s") is not None:
            bits.append("cold prefill %.6g s" % trade["cold_ttft_s"])
        if trade.get("warm_ttft_s") is not None:
            bits.append("warm TTFT %.6g s" % trade["warm_ttft_s"])
        if trade.get("decode_tps") is not None:
            bits.append("decode %.6g tok/s" % trade["decode_tps"])
        if trade.get("peak_gb") is not None:
            bits.append("peak RAM %.6g GB" % trade["peak_gb"])
        if bits:
            yield "  Trade-off: " + ", ".join(bits)
        if score["first_divergence"]:
            first = score["first_divergence"]
            yield "  First mismatch on %s, token index %d (zero-based)" % (first["id"], first["index"])
            diff = score.get("divergence_diff") or {}
            if diff:
                base_tok = diff.get("baseline_token")
                cand_tok = diff.get("candidate_token")
                yield "  Turn %s token index %s: baseline token %s, candidate token %s" % (
                    diff.get("id"), diff.get("index"),
                    "end of trace" if base_tok is None else base_tok,
                    "end of trace" if cand_tok is None else cand_tok,
                )
                if diff.get("baseline_text_snippet") is not None or diff.get("candidate_text_snippet") is not None:
                    yield "  Baseline text: %s" % diff.get("baseline_text_snippet", "")
                    yield "  Candidate text: %s" % diff.get("candidate_text_snippet", "")
        if score["failed_tools"]:
            yield "  Failed or unverified tool turns: " + ", ".join(score["failed_tools"])
        for diff in score.get("tool_diffs") or []:
            yield "  Tool call differed on turn %s: expected %s, actual %s" % (
                diff.get("id"), json.dumps(diff.get("expected"), sort_keys=True),
                json.dumps(diff.get("actual"), sort_keys=True))
        for kind, group in score["by_kind"].items():
            yield ("  %s: %d turns, %.2f ms, %d/%d prompt tokens cached" % (
                kind, group["turns"], group["total_ttft_ms"],
                group["cached_tokens"], group["prompt_tokens"]))
    for warning in report.get("warnings") or []:
        yield "Warning: " + warning
    yield "Greedy decoding is assumed."
    yield "Run names and turn ids are echoed in this report."
    yield "Recorded workload only. No request was sent or setting changed."


def _load(path):
    if path == "-":
        return json.load(sys.stdin, object_pairs_hook=unique_keys)
    with open(path, encoding="utf-8-sig") as source:
        return json.load(source, object_pairs_hook=unique_keys)


def _write_descriptive_card(path, data, report):
    """Write a descriptive profile JSON and/or PNG from the winning replay run."""
    from . import share_card, share_profile

    winner = report["winner"]
    score = report["candidates"][winner]
    trade = score.get("tradeoff") or {}
    engine = data.get("engine") if isinstance(data, dict) else None
    if engine not in share_profile.ENGINE_ALLOWLIST:
        engine = "mlx-vlm"
    context = data.get("context", data.get("context_length")) if isinstance(data, dict) else None
    if type(context) is not int:
        prompts = []
        for rows in data.get("runs", {}).values():
            if isinstance(rows, list):
                for row in rows:
                    if isinstance(row, dict) and type(row.get("prompt_tokens")) is int:
                        prompts.append(row["prompt_tokens"])
        context = max(prompts) if prompts else 512
        if context < 512:
            context = 512
    profile = {
        "engine": engine,
        "context": int(context),
        "model": str(data.get("model") or winner)[:80],
    }
    if isinstance(data.get("weights"), str):
        profile["weights"] = data["weights"]
    for key in ("architecture", "workload", "prefill_step", "draft", "block", "reuse"):
        if key in data:
            profile[key] = data[key]
    if trade.get("cold_ttft_s") is not None:
        profile["cold_ttft_s"] = trade["cold_ttft_s"]
    if trade.get("warm_ttft_s") is not None:
        profile["warm_ttft_s"] = trade["warm_ttft_s"]
    if trade.get("decode_tps") is not None:
        profile["decode_tps"] = trade["decode_tps"]
    if trade.get("peak_gb") is not None:
        profile["peak_gb"] = trade["peak_gb"]
    profile["agreement"] = "%d of %d token traces match, winner %s" % (
        score.get("matched", 0), score.get("turns", 0), winner)
    clean = share_profile.validate_descriptive_profile(profile)
    lower = str(path).lower()
    targets = []
    if lower.endswith(".png"):
        targets.append(("png", path))
    elif lower.endswith(".json"):
        targets.append(("json", path))
    else:
        targets.append(("json", str(path) + ".json"))
        targets.append(("png", str(path) + ".png"))
    written = []
    for kind, target in targets:
        if kind == "json":
            saved = {k: v for k, v in clean.items() if k not in ("kind", "label")}
            with open(target, "x", encoding="utf-8") as fh:
                json.dump(saved, fh, indent=2, sort_keys=True, allow_nan=False)
                fh.write("\n")
            written.append(target)
        else:
            card_profile = share_profile.descriptive_card_profile(clean)
            png = share_card.render_share_card_png(
                "descriptive, not applied", card_profile, [], False,
                card_title="Descriptive, not applied")
            written.append(share_card.write_share_card(target, png))
    for item in written:
        print("Descriptive card written: %s" % item, file=sys.stderr)



def replay(args, sensor):
    try:
        if args.prompt or args.prompt_file or args.restarts_seen:
            raise ValueError("--replay cannot be combined with prompt analysis options")
        data = _load(args.replay)
        cap = getattr(args, "memory_cap_gb", None)
        if cap is not None and (isinstance(cap, bool) or not isinstance(cap, (int, float)) or not math.isfinite(cap) or cap <= 0):
            raise ValueError("--memory-cap-gb must be a positive finite number")
        report = evaluate(data, memory_cap_gb=cap)
        card_path = getattr(args, "write_card", None)
        if card_path:
            _write_descriptive_card(card_path, data, report)
    except (ValueError, OSError) as exc:
        print("prompt-cache replay: %s" % exc, file=sys.stderr)
        print(REPLAY_NOTE, file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(chr(10).join(_render(report)))
        print(REPLAY_NOTE)
    return 0


def replay_convert(args):
    try:
        traces = _load(args.replay_convert)
        manifest_path = getattr(args, "manifest", None)
        if not manifest_path:
            raise ValueError("--replay-convert needs --manifest PATH")
        manifest = _load(manifest_path)
        baseline = getattr(args, "replay_baseline", None) or "cache"
        result = convert(traces, manifest, baseline)
    except (ValueError, OSError) as exc:
        print("prompt-cache replay-convert: %s" % exc, file=sys.stderr)
        print(REPLAY_NOTE, file=sys.stderr)
        return 2
    print(json.dumps(result, allow_nan=False))
    return 0
