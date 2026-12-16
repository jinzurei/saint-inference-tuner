"""Read-only CLI for comparing caller-supplied speculative-decoding metrics."""
import math
import sys

from . import metrics_source, oslayer, specdecode


def os_explanation(sensor):
    """Explain local metrics-file handling on each platform."""
    sensor = sensor if isinstance(sensor, dict) else {"os": "unknown"}
    os_name = sensor.get("os", "unknown")
    os_label = {"linux": "Linux", "windows": "Windows",
                "macos": "macOS"}.get(os_name, "unknown")
    lines = ["Speculative-decoding counters (read-only local files):",
             "OS detected: " + os_label + "."]
    if os_name == "unknown":
        lines.append(oslayer.UNKNOWN_PHRASE)
    else:
        lines.append(oslayer.detected_os_phrase(sensor))
    lines.extend((
        "  Linux: reads the two caller-supplied text files using normal file permissions.",
        "  Windows: reads the same text format; drive paths and ACL permissions apply.",
        "  macOS: reads the same text format; POSIX permissions and privacy controls apply.",
    ))
    return "\n".join(lines)


def missing_files_message():
    return ("specdecode needs --previous PATH and --current PATH, each naming a "
            "caller-supplied local Prometheus metrics text file containing "
            "llama.cpp speculative-decoding counters. It does not scrape a "
            "server or invent counters.")


def analyze_files(previous_path, current_path, tokens_per_step=None,
                  cost_ratio=None):
    """Read two local Prometheus files and compute the existing specdecode report."""
    if not previous_path or not current_path:
        raise ValueError(missing_files_message())
    parsed = []
    for path in (previous_path, current_path):
        with open(path, "r", encoding="utf-8") as metrics_file:
            samples = metrics_source.parse_prometheus(metrics_file.read())
        parsed.append(samples)
    for label, samples in zip(("previous", "current"), parsed):
        missing = specdecode.missing_counter_fields(samples)
        if missing:
            raise ValueError("%s metrics file is missing spec-decode counters: %s"
                             % (label, ", ".join(missing)))
    if (tokens_per_step is None) != (cost_ratio is None):
        raise ValueError("--tokens-per-step and --cost-ratio must be supplied together")
    if tokens_per_step is not None:
        if not math.isfinite(tokens_per_step) or tokens_per_step <= 0:
            raise ValueError("--tokens-per-step must be a positive finite number")
        if not math.isfinite(cost_ratio) or cost_ratio <= 0:
            raise ValueError("--cost-ratio must be a positive finite number")
    result = specdecode.scrape_delta(*parsed)
    if tokens_per_step is not None:
        utility = specdecode.cascade_utility(tokens_per_step, cost_ratio)
        result["cascade_utility"] = utility
        result["drafting_net_win_by_arithmetic"] = specdecode.speeds_up(utility)
    return result


def render_text(report):
    def amount(value):
        return "%.6g" % value

    resets = report["resets"]
    lines = [
        "Speculative-decoding counters (read-only comparison of local files)",
        "Deltas:",
        "  draft tokens: %s" % amount(report["draft_tokens"]),
        "  accepted tokens: %s" % amount(report["accepted_tokens"]),
        "  drafts: %s" % amount(report["drafts"]),
        "Counter resets: %s" % (", ".join(resets) if resets else "none"),
        "Acceptance rate: %s" % (
            "not available (no draft-token delta)" if report["acceptance_rate"] is None
            else "%.1f%%" % (100.0 * report["acceptance_rate"])),
        "Mean acceptance length: %s" % (
            "not available (no draft delta)"
            if report["mean_acceptance_length"] is None
            else amount(report["mean_acceptance_length"])),
        "Per-position acceptance:",
    ]
    if report["per_position"]:
        rates = dict(report["per_position_rate"] or ())
        for position, accepted in report["per_position"]:
            lines.append("  position %d: %s accepted (%s per draft)" %
                         (position, amount(accepted), amount(rates[position])))
    else:
        lines.append("  no per-position samples")
    if "cascade_utility" in report:
        result = ("net win by this arithmetic" if report["drafting_net_win_by_arithmetic"]
                  else "not a net win by this arithmetic")
        lines.extend((
            "Cascade utility: %.6g tokens per step / verify-to-plain cost ratio"
            % report["cascade_utility"],
            "At the supplied values, drafting is %s." % result,
            "Arithmetic only; no speedup was measured.",
        ))
    lines.append("No server was contacted and no setting or engine was changed.")
    return "\n".join(lines)


def cmd_specdecode(args, os_sensor=None, out=None, err=None):
    """Run the read-only local-file comparison; errors exit with code 2."""
    sensor = os_sensor if os_sensor is not None else oslayer.detect()
    stream = out if out is not None else sys.stdout
    error_stream = err if err is not None else sys.stderr
    try:
        report = analyze_files(args.previous, args.current,
                               args.tokens_per_step, args.cost_ratio)
    except (OSError, ValueError) as error:
        message = ("could not read local metrics file (%s)" % error
                   if isinstance(error, OSError) else str(error))
        print("specdecode: %s" % message, file=error_stream)
        guidance = missing_files_message()
        if message != guidance:
            print(guidance, file=error_stream)
        print(os_explanation(sensor), file=error_stream)
        return 2
    print(render_text(report), file=stream)
    print(os_explanation(sensor), file=stream)
    return 0
