"""Read-only CLI front end for the upgrade stacker (saint-tuner upgrade-stacker).

Reuses upgrade_stacker with caller-supplied input only: --engine NAME, and
optionally --methods with comma-separated method ids. With only --engine it
prints the applicability matrix and the stackable combinations; with
--methods it prints the stack result. It never measures, installs, starts or
switches anything. An estimate is never presented as verified, and a stacked
combination is never presented as verified unless the caller supplies a
measurement of that exact combination; this command accepts no measurements,
so nothing it prints is ever labeled verified.
"""
import json
import sys

from . import oslayer, upgrade_stacker

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE
CONFIRMED_OS = ("linux", "windows", "macos")

OS_FEATURES = ("llama_cpp_cuda", "llama_cpp_metal", "basalt",
               "cuda_server_engines")

NEEDS_INPUTS = (
    "Inputs needed: --engine NAME, an engine adapter name (for example "
    "llama.cpp, llama.cpp-crossover, qwengine, basalt, vllm or sglang). "
    "Optional: --methods with comma-separated method ids to print a stack "
    "result instead of the applicability matrix. Optional: --json. Saint "
    "does not search for engines and does not invent an engine name."
)

ESTIMATE_NOTE = (
    "Nothing above is labeled verified: this command takes no measurements. "
    "A stacked combination is only verified by a Saint measurement of that "
    "exact combination, and none was supplied here."
)

SIMULATED_OS_NOTE = ("Windows and macOS notes are simulated only, not tested "
                     "on a real machine.")


def os_explanation(sensor):
    """Per-feature OS explanation: detected OS, then Linux/Windows/macOS
    differences for each engine feature, including when support is unknown."""
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    os_name = sensor.get("os", "unknown")
    lines = ["Upgrade stacker OS notes (read-only):"]
    if os_name in CONFIRMED_OS:
        lines.append("  " + oslayer.detected_os_phrase(sensor))
    else:
        lines.append("  " + UNKNOWN_PHRASE)
    lines.extend(oslayer.engine_notes(sensor, OS_FEATURES))
    lines.append("  " + SIMULATED_OS_NOTE)
    return "\n".join(lines)


def _os_fields(sensor):
    os_name = sensor.get("os", "unknown") if isinstance(sensor, dict) \
        else "unknown"
    return os_name, os_name in CONFIRMED_OS


def build_matrix_report(engine, sensor):
    """Applicability matrix plus stackable combinations for one engine."""
    os_name, os_confirmed = _os_fields(sensor)
    matrix = []
    for entry in upgrade_stacker.applicability_matrix(engine):
        method = upgrade_stacker.method(entry["method"])
        matrix.append({
            "id": entry["method"],
            "title": method["title"],
            "verdict": entry["verdict"],
            "reason": entry["reason"],
            "changes_output": bool(method["changes_output"]),
        })
    return {
        "mode": "matrix",
        "engine": engine,
        "engine_known": engine in upgrade_stacker.engines(),
        "advice_only": True,
        "read_only": True,
        "started_nothing": True,
        "changed_nothing": True,
        "stock_weights_only": True,
        "applied_nothing": True,
        "os": os_name,
        "os_confirmed": os_confirmed,
        "os_explanation": os_explanation(sensor),
        "unknown_phrase": None if os_confirmed else UNKNOWN_PHRASE,
        "methods": matrix,
        "combinations": upgrade_stacker.stackable_combinations(engine),
        "safety": ESTIMATE_NOTE + " Stock weights only.",
    }


def render_matrix_text(report):
    lines = [
        "Upgrade stacker applicability for %s (read-only)" % report["engine"],
        report["os_explanation"],
        "",
        "Methods (verdicts from the stacker's adapter registry):",
    ]
    for method in report["methods"]:
        marker = " (changes output, opt-in)" if method["changes_output"] \
            else " (output-neutral)"
        lines.append("  %s: %s%s" % (method["id"], method["verdict"], marker))
        lines.append("    what it is: %s" % method["title"])
        lines.append("    reason: %s" % method["reason"])
    lines.append("")
    lines.append("Stackable combinations:")
    lines.extend(upgrade_stacker.combinations_text([report["combinations"]]))
    lines.append("")
    lines.append("Advice only: nothing was measured, installed, started or "
                 "switched by this command.")
    lines.append(ESTIMATE_NOTE)
    lines.append("Stock weights only.")
    return "\n".join(lines)


def build_stack_report(engine, method_ids, sensor):
    """Stack result for caller-supplied method ids; no factors are passed, so
    no row can be labeled verified."""
    os_name, os_confirmed = _os_fields(sensor)
    result = upgrade_stacker.stack(engine, list(method_ids))
    return {
        "mode": "stack",
        "engine": engine,
        "engine_known": engine in upgrade_stacker.engines(),
        "method_ids": list(method_ids),
        "advice_only": True,
        "read_only": True,
        "started_nothing": True,
        "changed_nothing": True,
        "stock_weights_only": True,
        "applied_nothing": True,
        "os": os_name,
        "os_confirmed": os_confirmed,
        "os_explanation": os_explanation(sensor),
        "unknown_phrase": None if os_confirmed else UNKNOWN_PHRASE,
        "stack": result,
        "safety": ESTIMATE_NOTE + " Stock weights only.",
    }


def render_stack_text(report):
    lines = [
        report["os_explanation"],
        "",
        upgrade_stacker.render_text(report["stack"]),
        "",
        "Advice only: nothing was measured, installed, started or switched "
        "by this command.",
        ESTIMATE_NOTE,
        "Stock weights only.",
    ]
    return "\n".join(lines)


def show_upgrade_stacker(args, sensor=None, out=None, err=None):
    """Entry point for `saint-tuner upgrade-stacker`; exit 0 report, 2 usage."""
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    sensor = oslayer.detect() if sensor is None else sensor
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    explanation = os_explanation(sensor)
    as_json = bool(getattr(args, "json", False))

    engine = str(getattr(args, "engine", None) or "").strip()
    if not engine:
        print("Missing required input: --engine NAME.", file=err)
        print(NEEDS_INPUTS, file=err)
        print(explanation, file=err)
        return 2

    raw_methods = getattr(args, "methods", None)
    method_ids = []
    if raw_methods is not None and str(raw_methods).strip():
        method_ids = [token.strip()
                      for token in str(raw_methods).split(",") if token.strip()]
        try:
            for mid in method_ids:
                upgrade_stacker.method(mid)
        except ValueError as exc:
            print("upgrade-stacker: %s" % exc, file=err)
            print(NEEDS_INPUTS, file=err)
            print(explanation, file=err)
            return 2

    if method_ids:
        report = build_stack_report(engine, method_ids, sensor)
        if as_json:
            print(json.dumps(report, indent=2), file=out)
        else:
            print(render_stack_text(report), file=out)
        return 0

    report = build_matrix_report(engine, sensor)
    if as_json:
        print(json.dumps(report, indent=2), file=out)
    else:
        print(render_matrix_text(report), file=out)
    return 0
