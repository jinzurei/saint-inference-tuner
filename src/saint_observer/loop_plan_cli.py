"""Read-only CLI presentation for shared-expert dedup awareness (Update 2 item 28).

Reuses loop_plan.loop_report and loop_plan.duplicate_cache_report on a
caller-supplied GGUF path and optional engine log path. Reads GGUF headers
only: no weight edits, no engine patches, no server start and no Saint speed
measurement. The duplicate-cache advice can quote an external speed result;
it stays existing advice and is never presented as a Saint measurement.
"""
import json
import sys

from . import gguf_bytes, loop_plan, oslayer

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE
CONFIRMED_OS = ("linux", "windows", "macos")

NEEDS_INPUTS = (
    "Inputs needed: a GGUF path; optionally an engine log path. Saint never "
    "guesses a model, searches for files, edits weights, patches an engine, "
    "starts a server, or claims a measured speedup."
)

OS_DIFFERENCES = (
    "  Linux: GGUF header parsing and log scanning are pure local reads; "
    "engine builds and loop metadata names can differ, so Saint reports "
    "only what these two files contain.",
    "  Windows: the same header and log reads are pure Python; the external "
    "duplicate-cache fix and any engine flags depend on the Windows build, "
    "which Saint does not patch or start.",
    "  macOS: the same header and log reads are pure Python; Metal or MLX "
    "builds may name loop metadata differently, and Saint does not patch or "
    "start an engine there.",
    "  Unknown OS: support cannot be confirmed, so Saint withholds "
    "recommendations and prints the exact unsupported sentence.",
)


def os_explanation(sensor):
    """Explain detected OS and how Linux, Windows and macOS differ here."""
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    os_name = sensor.get("os", "unknown")
    lines = ["Shared-expert dedup OS notes:"]
    if os_name in CONFIRMED_OS:
        lines.append("  " + oslayer.detected_os_phrase(sensor))
    else:
        lines.append("  " + UNKNOWN_PHRASE)
    lines.extend(OS_DIFFERENCES)
    return "\n".join(lines)


def build_report(gguf_path=None, engine_log_path=None, sensor=None):
    """Build the read-only report; raise ValueError or OSError for bad inputs."""
    from . import osport

    sensor = sensor if isinstance(sensor, dict) else {
        "os": osport.platform_name(), "features": {}}
    os_name = sensor.get("os", "unknown")
    confirmed = os_name in CONFIRMED_OS
    path = str(gguf_path).strip() if gguf_path is not None else ""
    if not path:
        raise ValueError("a caller-supplied GGUF path is required")
    log_path = str(engine_log_path).strip() if engine_log_path is not None else ""

    info = gguf_bytes.parse_gguf(path)
    layers = loop_plan.loop_report(info)
    duplicate = None
    log_text = None
    if log_path:
        with open(log_path, "r", encoding="utf-8", errors="replace") as handle:
            log_text = handle.read()
        duplicate = loop_plan.duplicate_cache_report(log_text)

    return {
        "read_only": True,
        "stock_weights_only": True,
        "headers_only": True,
        "measured_speedup": None,
        "os": os_name,
        "os_confirmed": confirmed,
        "os_explanation": os_explanation(sensor),
        "gguf_path": path,
        "engine_log_path": log_path or None,
        "loop_report": layers,
        "duplicate_cache_report": duplicate,
        "recommendation_withheld": not confirmed,
        "unsupported_notice": None if confirmed else UNKNOWN_PHRASE,
    }


def render_text(report):
    """Render the loop-plan report without changing weights or engines."""
    layers = report["loop_report"]
    loop = layers["loop"]
    lines = [
        "Shared-expert dedup plan (read-only, stock weights only)",
        "GGUF headers only: no weights edited, no engine patched, no server "
        "started, and no Saint speedup measured.",
        "",
        report["os_explanation"],
        "",
        "GGUF: %s" % report["gguf_path"],
        "Architecture: %s (loop source: %s)" % (
            layers["architecture"], layers["source"]),
        "Physical layers: %d; logical layers traversed: %d" % (
            layers["physical_layers"], layers["logical_layers"]),
    ]
    if layers["looped"]:
        lines.append("Looped core: layers %d to %d, %d passes" % (
            loop["start"], loop["end"], loop["count"]))
        repeats = sorted(i for i, p in layers["passes"].items() if p > 1)
        lines.append("Repeated physical layers: %s" % (
            ", ".join(str(i) for i in repeats) if repeats else "none"))
    else:
        lines.append("No looped core was recorded in the GGUF header.")

    duplicate = report["duplicate_cache_report"]
    lines.append("")
    if report["engine_log_path"] is None:
        lines.append("No engine log supplied. Supply one to check for a duplicated host expert cache.")
    elif duplicate is None:
        lines.append("Engine log: no host expert cache line was recognized.")
    else:
        lines.append("Engine log host cache: %.2f MiB, buffer %.2f MiB, ratio %.2f" % (
            duplicate["cache_mib"], duplicate["buffer_mib"], duplicate["ratio"]))
        if duplicate["duplicate_cache"]:
            lines.append("Duplicate host expert cache flagged.")
            if report["recommendation_withheld"]:
                lines.append(UNKNOWN_PHRASE)
                lines.append("Advice withheld because OS support could not be confirmed.")
                lines.append("External report (not a Saint measurement): %s" % duplicate["advice"])
            else:
                lines.append("External report (not a Saint measurement): %s" % duplicate["advice"])
                lines.append("Saint does not patch your engine and starts nothing.")
        else:
            lines.append(duplicate["advice"])
    if report["recommendation_withheld"]:
        lines.append(UNKNOWN_PHRASE)
        lines.append("No recommendation is made on this machine.")
    lines.append("No measured speedup is claimed.")
    return "\n".join(lines)


def cmd_loop_plan(args, sensor=None, out=None, err=None):
    """Entry point for `saint-tuner loop-plan`; exit 0 ok, 2 bad input."""
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    sensor = oslayer.detect() if sensor is None else sensor
    try:
        report = build_report(getattr(args, "gguf", None),
                              getattr(args, "engine_log", None), sensor=sensor)
    except (ValueError, OSError) as exc:
        print("loop-plan: %s" % exc, file=err)
        print(NEEDS_INPUTS, file=err)
        print(os_explanation(sensor), file=err)
        return 2
    if getattr(args, "json", False):
        print(json.dumps(report, indent=2, sort_keys=True), file=out)
    else:
        print(render_text(report), file=out)
    return 0
