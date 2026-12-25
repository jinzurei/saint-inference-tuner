"""Read-only CLI presentation for n-gram RAM residency and prefix reuse hints."""
import argparse
import sys

from . import hints, oslayer

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE
SUPPORTED_OS = ("linux", "windows", "macos")

EXAMPLES = """examples:
  saint-tuner reuse-hints --spec-type ngram-mod
  saint-tuner reuse-hints --agent-loop --shared-prefix-tokens 1200
  saint-tuner reuse-hints --spec-type ngram-mod --agent-loop --shared-prefix-tokens 1200
"""

OS_DIFFERENCES = {
    "ngram RAM residency": (
        "Linux: residency is an engine-process choice; pass the engine's "
        "option through its command or service launcher. Saint changes nothing.",
        "Windows: residency is still an engine-process choice; pass the "
        "engine's option through its command, service, or PowerShell launcher. "
        "There is no systemd drop-in.",
        "macOS: residency is still an engine-process choice; pass the "
        "engine's option through its command, terminal, or launchd setup. "
        "There is no systemd drop-in.",
    ),
    "prefix reuse": (
        "Linux: cache flags belong to the server process; a systemd unit may "
        "launch it, but Saint does not edit the unit.",
        "Windows: cache flags belong to the server process; use its command "
        "line or the service/PowerShell launcher instead of systemd.",
        "macOS: cache flags belong to the server process; use its command "
        "line, terminal launcher, or launchd setup instead of systemd.",
    ),
}


def os_explanation(sensor):
    """Return each feature's detected OS and the Linux, Windows and macOS notes."""
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    os_name = sensor.get("os", "unknown")
    detected = (oslayer.detected_os_phrase(sensor)
                if os_name in SUPPORTED_OS else UNKNOWN_PHRASE)
    lines = []
    for feature, differences in OS_DIFFERENCES.items():
        lines.append("OS support for %s:" % feature)
        if os_name in SUPPORTED_OS:
            lines.append("  " + detected)
        else:
            lines.append("  Detected OS: %s." % os_name)
            lines.append("  " + detected)
        lines.extend("  " + difference for difference in differences)
    return "\n".join(lines)


def non_negative_int(value):
    """argparse type for caller-supplied token counts."""
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("%r is not an integer" % value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return parsed


def build_report(spec_type=None, agent_loop=False, shared_prefix_tokens=0,
                 min_prefix_tokens=512, sensor=None):
    """Build both hints from caller-supplied workload facts without changing settings."""
    if sensor is None:
        sensor = oslayer.detect()
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    os_name = sensor.get("os", "unknown")
    confirmed = os_name in SUPPORTED_OS
    ngram = hints.ngram_ram_residency_hint(spec_type=spec_type)
    prefix = hints.prefix_reuse_hint(
        agent_loop=agent_loop,
        shared_prefix_tokens=shared_prefix_tokens,
        min_prefix_tokens=min_prefix_tokens)
    return {
        "read_only": True,
        "advice_only": True,
        "stock_weights_only": True,
        "changed_nothing": True,
        "started_nothing": True,
        "measured_speedup": None,
        "os": os_name,
        "os_confirmed": confirmed,
        "recommendation_withheld": not confirmed,
        "os_explanation": os_explanation(sensor),
        "ngram_ram_residency_hint": ngram,
        "prefix_reuse_hint": prefix,
    }


def render_text(report):
    """Render the advice while withholding both recommendations on unknown OSes."""
    lines = [
        "Reuse hints (read-only, advice only; stock weights only)",
        "Nothing is started or changed, and no measured speedup is claimed.",
        "",
        report["os_explanation"],
        "",
    ]
    for name, result in (
            ("N-gram RAM residency", report["ngram_ram_residency_hint"]),
            ("Prefix reuse", report["prefix_reuse_hint"])):
        lines.append("%s:" % name)
        if report["recommendation_withheld"]:
            lines.append("  Recommendation withheld because OS support could not be confirmed.")
            if not result["applies"]:
                lines.append("  Applies: no")
                lines.append("  Reason: " + result["reason"])
            else:
                lines.append("  No hint is recommended on this machine.")
        elif result["applies"]:
            label = result.get("label")
            suffix = " (%s)" % label if label else ""
            lines.append("  Hint%s: %s" % (suffix, result["hint"]))
            lines.append("  Reason: " + result["reason"])
            if result.get("how"):
                lines.append("  How: " + result["how"])
        else:
            lines.append("  Applies: no")
            lines.append("  Reason: " + result["reason"])
        lines.append("")
    return "\n".join(lines).rstrip()


def show_reuse_hints(args, sensor=None, out=None):
    """Command handler for `saint-tuner reuse-hints`."""
    if out is None:
        out = sys.stdout
    report = build_report(
        spec_type=getattr(args, "spec_type", None),
        agent_loop=getattr(args, "agent_loop", False),
        shared_prefix_tokens=getattr(args, "shared_prefix_tokens", 0),
        min_prefix_tokens=getattr(args, "min_prefix_tokens", 512),
        sensor=sensor)
    print(render_text(report), file=out)
    return 0
