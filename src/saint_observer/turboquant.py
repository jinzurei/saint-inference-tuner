"""Read-only TurboQuant KV support report per engine (Update 2).

Reuses the upgrade stacker's applicability data for the turboquant_kv method
across every engine the stacker knows, without inventing support. TurboQuant KV
changes output and stays opt-in. This module never applies the setting, edits
weights, starts an engine or claims a measured speedup.
"""
import json

from . import oslayer, upgrade_stacker

METHOD_ID = "turboquant_kv"
UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE
SIMULATED_OS_NOTE = ("Windows and macOS notes are simulated only, not tested "
                     "on a real machine.")
OS_FEATURES = ("llama_cpp_cuda", "llama_cpp_metal", "cuda_server_engines")

OS_DIFFERENCES = (
    "Linux: llama.cpp and the Atomic Chat llama.cpp fork run natively on CPU "
    "or CUDA; the fork's README lists turbo3 and turbo4 cache types, which "
    "Saint has not verified or measured on this machine.",
    "Windows: the Atomic Chat llama.cpp fork lists Windows builds, but Saint "
    "has not verified or measured TurboQuant KV on Windows; the CUDA server "
    "engines (vLLM, SGLang) are Linux first and unconfirmed on Windows.",
    "macOS: the Atomic Chat llama.cpp fork lists Metal builds on Apple Silicon, "
    "and MLX-VLM also mentions TurboQuant KV, but Saint's stacker only records "
    "README-based support for the fork and has not measured it on a Mac.",
)

TURBOQUANT_LAY = {
    "why": (
        "A smaller KV cache may let a compatible engine reserve less memory "
        "for stored context."
    ),
    "pros": (
        "This report separates known per-engine support from unknown or "
        "unsupported combinations without changing the stock setup."
    ),
    "cons": (
        "TurboQuant changes output, support is engine/version-specific, and "
        "Saint has not measured it on this machine."
    ),
    "technical": (
        "The report reads the upgrade stacker's applicability table for "
        "turboquant_kv. It applies no setting and starts no engine."
    ),
}


def os_explanation(sensor):
    """Explain which OS was detected and how Linux, Windows and macOS differ.

    Prints UNKNOWN_PHRASE when OS support cannot be confirmed.
    """
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    os_name = sensor.get("os", "unknown")
    lines = ["OS support for TurboQuant KV:"]
    if os_name in ("linux", "windows", "macos"):
        lines.append(oslayer.detected_os_phrase(sensor))
    else:
        lines.append(UNKNOWN_PHRASE)
    lines.extend("  " + text for text in OS_DIFFERENCES)
    lines.append("  " + SIMULATED_OS_NOTE)
    return "\n".join(lines)


def build_report(sensor=None):
    """Build the read-only report from upgrade_stacker applicability data."""
    if sensor is None:
        sensor = oslayer.detect()
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    os_name = sensor.get("os", "unknown")
    os_confirmed = os_name in ("linux", "windows", "macos")
    method = upgrade_stacker.method(METHOD_ID)
    changes_output = bool(method["changes_output"])
    engines = []
    for name in upgrade_stacker.engines():
        ap = upgrade_stacker.applicability(name, METHOD_ID)
        verdict = ap["verdict"]
        if verdict not in upgrade_stacker.VERDICTS:
            verdict = upgrade_stacker.VERDICT_UNKNOWN
        engines.append({
            "engine": name,
            "verdict": verdict,
            "reason": ap["reason"],
            "changes_output": changes_output,
            "opt_in": True,
        })
    return {
        "method": METHOD_ID,
        "title": method["title"],
        "changes_output": changes_output,
        "opt_in": True,
        "label": "changes output, opt-in",
        "stock_weights_only": True,
        "advice_only": True,
        "read_only": True,
        "applied": False,
        "started_nothing": True,
        "changed_nothing": True,
        "measured_speedup": None,
        "os": os_name,
        "os_confirmed": os_confirmed,
        "os_explanation": os_explanation(sensor),
        "engine_os_notes": oslayer.engine_notes(sensor, OS_FEATURES),
        "explanation": dict(TURBOQUANT_LAY),
        "engines": engines,
    }


def render_text(report):
    """Render the report as plain ASCII text."""
    lines = [
        "TurboQuant KV support per engine (read-only report)",
        "Method: %s" % report["title"],
        "TurboQuant KV changes output and stays opt-in.",
        "Why it helps: " + TURBOQUANT_LAY["why"],
        "Pros: " + TURBOQUANT_LAY["pros"],
        "Cons: " + TURBOQUANT_LAY["cons"],
        "Technical details: " + TURBOQUANT_LAY["technical"],
        "Stock weights only: no weights are edited, nothing is applied, no "
        "engine is started, and no measured speedup is claimed.",
        "",
        report["os_explanation"],
    ]
    if not report.get("os_confirmed") and UNKNOWN_PHRASE not in lines:
        lines.append(UNKNOWN_PHRASE)
    lines.extend(("", *report.get("engine_os_notes", []), "",
                  "Engines known to the upgrade stacker:"))
    for entry in report.get("engines", []):
        lines.append("  %s: %s" % (entry["engine"], entry["verdict"]))
        lines.append("    reason: %s" % entry["reason"])
    return "\n".join(lines)


def cmd_turboquant(args, sensor=None):
    """Entry point for `saint-tuner turboquant`; exit 0 on success."""
    report = build_report(sensor=sensor)
    if getattr(args, "json", False):
        print(json.dumps(report, indent=2))
    else:
        print(render_text(report))
    return 0
