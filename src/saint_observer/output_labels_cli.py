"""Read-only CLI presentation for the opt-in output labels (Update 2 item 21).

Reuses output_labels.options: options labeled "changes output" stay hidden
unless the caller passes --include-output-changing. Caller-supplied baseline
and candidate token lists, and optional per-position probability lists, feed
output_labels.quality_delta on each shown output-changing option; Saint never
invents tokens or probabilities. Loop KV sharing is "not in these builds" and
can never be proposed, and put_default() refuses any "changes output" option,
so default proposals stay output-neutral. Pure listing: no engine start, no
GPU probe, no network, no weight edit, and no measured speedup is claimed.
"""
import json
import sys

from . import oslayer, output_labels

LABEL = output_labels.LABEL  # "changes output"
UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE

OS_DIFFERENCES = (
    "Linux: the option list and the label arithmetic are pure Python; "
    "applying a 'changes output' restart flag such as -ctk/--cache-type-k "
    "would use the llama-server builds Jin verified on Linux.",
    "Windows: the option list and the label arithmetic are pure Python too, "
    "but the llama-server builds behind the 'changes output' flags are "
    "Linux-first, so applying one there is not confirmed.",
    "macOS: the option list and the label arithmetic are pure Python too, "
    "but llama.cpp on macOS runs through Metal builds that differ from the "
    "Linux builds, so applying a 'changes output' flag there is not "
    "confirmed either.",
    "Unknown OS: support cannot be confirmed, so no output-changing option "
    "is recommended.",
)


def os_sensor_without_gpu_probe(sensor=None):
    """Return OS details without invoking nvidia-smi or any GPU discovery."""
    if isinstance(sensor, dict):
        return sensor
    return oslayer.detect(which=lambda _name: None,
                          read_text=lambda _path: None,
                          run=lambda _argv: None)


def os_explanation(sensor):
    """Per-feature OS notes: detected OS plus Linux, Windows and macOS differences."""
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    os_name = sensor.get("os", "unknown")
    lines = ["OS support for output labels:"]
    if os_name in ("linux", "windows", "macos"):
        lines.append("  " + oslayer.detected_os_phrase(sensor))
    else:
        lines.append("  " + UNKNOWN_PHRASE)
    lines.extend("  " + text for text in OS_DIFFERENCES)
    return "\n".join(lines)


def _clean_text(value):
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def parse_token_list(value, where):
    """Parse a caller-supplied token list: a JSON list, or comma-separated
    ids. Each item becomes an int when it looks like one, else a stripped
    string. Raises ValueError on anything else."""
    if isinstance(value, (list, tuple)):
        items = list(value)
    else:
        text = _clean_text(value)
        if text is None:
            raise ValueError("%s must be a token list, got an empty value"
                             % where)
        if text.startswith("["):
            try:
                items = json.loads(text)
            except ValueError as error:
                raise ValueError("%s is not valid JSON: %s" % (where, error))
        else:
            items = [item for item in (part.strip() for part in text.split(","))
                     if item]
        if not isinstance(items, list):
            raise ValueError("%s must be a JSON list, got %r" % (where, value))
    parsed = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (int, str)):
            raise ValueError("%s items must be ints or strings, got %r"
                             % (where, item))
        if isinstance(item, str):
            item = item.strip()
            if not item:
                continue
        parsed.append(int(item) if isinstance(item, str) and
                      item.lstrip("-").isdigit() else item)
    return parsed


def parse_prob_list(value, where):
    """Parse a caller-supplied per-position probability list: a JSON list of
    {token: probability} dicts. Raises ValueError on anything else."""
    if isinstance(value, list):
        items = value
    else:
        text = _clean_text(value)
        if text is None:
            raise ValueError("%s must be a JSON list, got an empty value"
                             % where)
        try:
            items = json.loads(text)
        except ValueError as error:
            raise ValueError("%s is not valid JSON: %s" % (where, error))
    if not isinstance(items, list):
        raise ValueError("%s must be a JSON list of {token: probability} "
                         "dicts, got %r" % (where, value))
    for position in items:
        if not isinstance(position, dict) or not position:
            raise ValueError("%s positions must be non-empty "
                             "{token: probability} dicts, got %r"
                             % (where, position))
        for token, prob in position.items():
            if isinstance(prob, bool) or not isinstance(prob, (int, float)):
                raise ValueError("%s probabilities must be numbers, got "
                                 "%r for token %r" % (where, prob, token))
            if prob < 0:
                raise ValueError("%s probabilities must be >= 0, got %r "
                                 "for token %r" % (where, prob, token))
    return items


def build_report(include_output_changing=False, baseline_tokens=None,
                 candidate_tokens=None, baseline_probs=None,
                 candidate_probs=None, sensor=None):
    """Validate caller inputs and build the option list through
    output_labels.options without touching anything."""
    sensor = sensor if isinstance(sensor, dict) else {"os": "unknown",
                                                      "features": {}}
    os_name = sensor.get("os", "unknown")
    confirmed = os_name in ("linux", "windows", "macos")

    base = parse_token_list(baseline_tokens, "--baseline-tokens") \
        if baseline_tokens is not None else None
    cand = parse_token_list(candidate_tokens, "--candidate-tokens") \
        if candidate_tokens is not None else None
    if (base is None) != (cand is None):
        raise ValueError("pass both --baseline-tokens and --candidate-tokens, "
                         "or neither")
    bprobs = parse_prob_list(baseline_probs, "--baseline-probs") \
        if baseline_probs is not None else None
    cprobs = parse_prob_list(candidate_probs, "--candidate-probs") \
        if candidate_probs is not None else None
    if (bprobs is None) != (cprobs is None):
        raise ValueError("pass both --baseline-probs and --candidate-probs, "
                         "or neither")
    if bprobs is not None and base is None:
        raise ValueError("probability lists need --baseline-tokens and "
                         "--candidate-tokens as well")

    options = output_labels.options(
        include_output_changing=include_output_changing,
        baseline_tokens=base, candidate_tokens=cand,
        baseline_probs=bprobs, candidate_probs=cprobs)
    withheld = include_output_changing and not confirmed
    if withheld:
        for entry in options:
            if entry["label"].startswith(LABEL):
                entry["recommended"] = False
                entry["reason"] = UNKNOWN_PHRASE
    report = {
        "read_only": True,
        "stock_weights_only": True,
        "measured_speedup": None,
        "label": LABEL,
        "os": os_name,
        "os_confirmed": confirmed,
        "os_explanation": os_explanation(sensor),
        "include_output_changing": include_output_changing,
        "quality_delta_supplied": base is not None,
        "output_changing_withheld": withheld,
        "inputs": {
            "baseline_tokens": base,
            "candidate_tokens": cand,
            "baseline_probs": bprobs,
            "candidate_probs": cprobs,
        },
        "options": options,
    }
    if base is not None:
        report["quality_delta"] = output_labels.quality_delta(
            base, cand, baseline_probs=bprobs, candidate_probs=cprobs)
    return report


def _render_quality_delta(delta):
    lines = [
        "Measured quality delta (caller-supplied baseline vs candidate):",
        "  prefix agreement: %.3f" % delta["prefix_agreement"],
        "  position-wise agreement: %.3f" % delta["positionwise_agreement"],
    ]
    if delta["mean_kl"] is None:
        lines.append("  mean KL: not supplied (pass --baseline-probs and "
                     "--candidate-probs)")
    else:
        lines.append("  mean KL: %.6f" % delta["mean_kl"])
    return "\n".join(lines)


def render_text(report):
    """Render the read-only output-labels report."""
    lines = [
        "Output labels (read-only)",
        "Stock weights only: nothing is downloaded, converted, quantized, "
        "merged, re-saved or edited; no engine is started and no setting is "
        "applied.",
        "",
        report["os_explanation"],
        "",
    ]
    if not report["include_output_changing"]:
        lines.append("Default view is output-neutral: options labeled "
                     "'changes output' are hidden. Pass "
                     "--include-output-changing to list them.")
    elif report["output_changing_withheld"]:
        lines.append(UNKNOWN_PHRASE)
        lines.append("The 'changes output' options below are listed for "
                     "information but not recommended here.")
    lines.append("")
    if report["quality_delta_supplied"]:
        lines.append(_render_quality_delta(report["quality_delta"]))
        lines.append("")
    lines.append("Options:")
    for entry in report["options"]:
        label = entry["label"]
        changes = label.startswith(LABEL)
        tag = " [%s, opt-in]" % LABEL if changes else " [%s]" % label
        klass = entry.get("klass")
        line = "  %s%s (%s)" % (entry["name"], tag, klass) if klass \
            else "  %s%s" % (entry["name"], tag)
        lines.append(line)
        if "available" in entry:
            lines.append("    available: %s" % entry["available"])
        note = entry.get("note")
        if note:
            if entry["name"] == "loop_kv_sharing":
                lines.append("    " + note + "; it can never be proposed.")
            else:
                lines.append("    " + note)
        if changes and entry.get("recommended") is False:
            lines.append("    not recommended here: " + entry["reason"])
        delta = entry.get("quality_delta")
        if delta:
            lines.append("    measured quality delta: prefix agreement "
                         "%.3f, position-wise agreement %.3f, mean KL %s"
                         % (delta["prefix_agreement"],
                            delta["positionwise_agreement"],
                            "not supplied" if delta["mean_kl"] is None
                            else "%.6f" % delta["mean_kl"]))
    lines.append("")
    lines.append("Default proposals stay output-neutral: put_default refuses "
                 "any option labeled 'changes output'.")
    if not report["os_confirmed"]:
        lines.append(UNKNOWN_PHRASE)
    lines.append("No measured speedup is claimed.")
    return "\n".join(lines)


def cmd_output_labels(args, sensor=None, out=None, err=None):
    """Entry point for `saint-tuner output-labels`; exit 0 ok, 2 bad input."""
    stream = out if out is not None else sys.stdout
    err_stream = err if err is not None else sys.stderr
    sensor = os_sensor_without_gpu_probe(sensor)
    try:
        report = build_report(
            include_output_changing=bool(getattr(args,
                                                 "include_output_changing",
                                                 False)),
            baseline_tokens=getattr(args, "baseline_tokens", None),
            candidate_tokens=getattr(args, "candidate_tokens", None),
            baseline_probs=getattr(args, "baseline_probs", None),
            candidate_probs=getattr(args, "candidate_probs", None),
            sensor=sensor,
        )
    except (TypeError, ValueError) as error:
        print("error: %s" % error, file=err_stream)
        print(os_explanation(sensor), file=err_stream)
        return 2

    if getattr(args, "json", False):
        print(json.dumps(report, indent=2, sort_keys=True), file=stream)
    else:
        print(render_text(report), file=stream)
    return 0
