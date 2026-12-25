"""Read-only CLI presentation for caller-supplied cost-model arithmetic."""
import json
import sys

from . import cost_model, oslayer

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE
CONFIRMED_OS = ("linux", "windows", "macos")
NEEDS_INPUTS = (
    "Inputs needed: a caller-supplied JSON object with --inputs PATH. "
    "The file may supply decode roofline inputs, an acceptance list with "
    "step costs for best draft length, and candidate predictions for ranking. "
    "Saint does not benchmark, start a server, or invent numbers."
)

OS_DIFFERENCES = (
    "  Linux: caller-supplied cost-model arithmetic only; no benchmark is run.",
    "  Windows: the same arithmetic; no benchmark is run, and engine builds may differ.",
    "  macOS: the same arithmetic; no benchmark is run, and Metal builds may differ.",
    "  Unknown OS: support cannot be confirmed, so Saint withholds "
    "recommendations and prints the exact unsupported sentence.",
)


def os_explanation(sensor):
    """Explain detected OS and the platform differences for this feature."""
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    os_name = sensor.get("os", "unknown")
    lines = ["Cost model OS notes:"]
    if os_name in CONFIRMED_OS:
        lines.append("  " + oslayer.detected_os_phrase(sensor))
    else:
        lines.append("  Detected OS: unknown.")
        lines.append("  " + UNKNOWN_PHRASE)
    lines.extend(OS_DIFFERENCES)
    return "\n".join(lines)


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("%s must be a number" % name)
    return float(value)


def _decode(section):
    if not isinstance(section, dict):
        raise ValueError("decode must be an object")
    keys = ("dense_bytes", "expert_bytes_active", "gpu_expert_share",
            "ram_hit_rate", "gpu_bw", "ram_bw", "disk_bw")
    values = {key: _number(section.get(key), "decode." + key) for key in keys}
    overlap = section.get("overlap", 0.0)
    values["overlap"] = _number(overlap, "decode.overlap")
    seconds = cost_model.decode_seconds_per_token(**values)
    return seconds


def _draft_length(section):
    if not isinstance(section, dict):
        raise ValueError("draft_length must be an object")
    acceptance = section.get("acceptance")
    step_cost = section.get("step_cost")
    if not isinstance(acceptance, list) or not isinstance(step_cost, list):
        raise ValueError("draft_length needs acceptance and step_cost lists")
    acceptance = [_number(v, "acceptance") for v in acceptance]
    step_cost = [_number(v, "step_cost") for v in step_cost]
    if any(v <= 0 for v in step_cost):
        raise ValueError("step_cost values must be positive")
    k_max = section.get("k_max")
    if k_max is not None:
        if isinstance(k_max, bool) or not isinstance(k_max, int) or k_max < 0:
            raise ValueError("k_max must be a non-negative integer")
    return cost_model.best_draft_length(acceptance, step_cost, k_max=k_max)


def _rank(section):
    if not isinstance(section, dict):
        raise ValueError("rank must be an object")
    candidates = section.get("candidates")
    if not isinstance(candidates, list) or any(not isinstance(c, dict) for c in candidates):
        raise ValueError("rank.candidates must be a list of objects")
    keep = section.get("keep", 3)
    band = section.get("band", 0.10)
    if isinstance(keep, bool) or not isinstance(keep, int) or keep < 1:
        raise ValueError("rank.keep must be a positive integer")
    band = _number(band, "rank.band")

    def predict(candidate):
        if "predicted_tps" not in candidate or candidate["predicted_tps"] is None:
            return None
        return _number(candidate["predicted_tps"], "predicted_tps")

    return cost_model.rank_candidates(candidates, predict, keep=keep, band=band)


def cmd_cost_model(args, sensor=None, out=None, err=None):
    """Print cost-model arithmetic from a caller-supplied JSON file; errors exit 2."""
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    if sensor is None:
        sensor = oslayer.detect(which=lambda _name: None,
                                read_text=lambda _path: None,
                                run=lambda _argv: None)
    notes = os_explanation(sensor)
    path = getattr(args, "inputs", None)
    if not path:
        print(NEEDS_INPUTS, file=err)
        print(notes, file=err)
        return 2
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError("inputs JSON must be an object")
        sections = [name for name in ("decode", "draft_length", "rank") if name in data]
        if not sections:
            raise ValueError("inputs JSON needs decode, draft_length, or rank")
        results = {}
        if "decode" in data:
            results["decode_seconds_per_token"] = _decode(data["decode"])
        if "draft_length" in data:
            k, tps = _draft_length(data["draft_length"])
            results["best_draft_length"] = {"k": k, "expected_tokens_per_second": tps}
            acceptance = [_number(v, "acceptance") for v in data["draft_length"]["acceptance"]]
            results["expected_tokens"] = {
                str(k_i): cost_model.expected_tokens(acceptance, k_i)
                for k_i in range(len(data["draft_length"]["step_cost"]))
            }
        if "rank" in data:
            ranked = _rank(data["rank"])
            results["ranked"] = [
                {"predicted_tps": pred, "candidate": cand} for pred, cand in ranked
            ]
    except (OSError, UnicodeError, ValueError, TypeError, KeyError,
            AttributeError, OverflowError, ZeroDivisionError, RecursionError) as exc:
        print("cost-model: %s" % exc, file=err)
        print(NEEDS_INPUTS, file=err)
        print(notes, file=err)
        return 2

    lines = [
        "Cost model computed from caller-supplied numbers only.",
        "This arithmetic is an estimate, not a measured speedup.",
        "No benchmark was run, no server was started, and no setting was changed.",
        notes,
    ]
    unknown = (not isinstance(sensor, dict)
               or sensor.get("os") not in CONFIRMED_OS)
    if unknown:
        lines.append("Saint will not recommend a cost-model choice because OS support could not be confirmed.")
    if "decode_seconds_per_token" in results:
        lines.append("Estimated decode seconds per token: %.9g" % results["decode_seconds_per_token"])
    if "best_draft_length" in results:
        best = results["best_draft_length"]
        lines.append("Best draft length k: %s" % best["k"])
        lines.append("Estimated expected tokens per second at that k: %.9g"
                     % best["expected_tokens_per_second"])
    if "ranked" in results:
        if not results["ranked"]:
            lines.append("No candidate had a positive predicted decode tok/s.")
        else:
            lines.append("Ranked candidates, best first:")
            for item in results["ranked"]:
                name = item["candidate"].get("name", "unnamed")
                lines.append("  %s: predicted %.9g tok/s" % (name, item["predicted_tps"]))
    if getattr(args, "json", False):
        print(json.dumps({"estimate": True, "measured_speedup": False,
                          "results": results}, sort_keys=True), file=out)
    else:
        print("\n".join(lines), file=out)
    return 0
