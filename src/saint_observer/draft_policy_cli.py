"""Read-only CLI presentation for a policy built from supplied sweep records."""
import json
import math
import sys

from . import draft_policy, oslayer

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE
CONFIRMED_OS = ("linux", "windows", "macos")
NEEDS_INPUTS = (
    "Inputs needed: a caller-supplied JSON array of sweep records with "
    "config, prompt_id, class, tokens_md5, and decode_tps fields for "
    "draft_policy.build_policy. Saint does not run a sweep or invent results."
)

OS_DIFFERENCES = (
    "  Linux: records are read locally and policy arithmetic is unchanged; "
    "speculative-decoding support depends on the installed engine build and backend.",
    "  Windows: records are read locally and policy arithmetic is unchanged; "
    "Windows engine builds may expose different speculative-decoding options.",
    "  macOS: records are read locally and policy arithmetic is unchanged; "
    "Metal and Apple Silicon engine builds may expose different options.",
    "  Unknown OS: support cannot be confirmed, so Saint withholds "
    "recommendations and prints the exact unsupported sentence.",
)


def parse_min_gain_pct(value):
    """Parse a finite, non-negative minimum gain percentage."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("minimum gain percentage must be a non-negative number")
    if not math.isfinite(number) or number < 0:
        raise ValueError("minimum gain percentage must be a finite, non-negative number")
    return number


def os_explanation(sensor):
    """Explain detected OS and the platform differences for this feature."""
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    os_name = sensor.get("os", "unknown")
    lines = ["Draft policy OS notes:"]
    if os_name in CONFIRMED_OS:
        lines.append("  " + oslayer.detected_os_phrase(sensor))
    else:
        lines.append("  Detected OS: unknown.")
        lines.append("  " + UNKNOWN_PHRASE)
    lines.extend(OS_DIFFERENCES)
    return "\n".join(lines)


def cmd_draft_policy(args, sensor=None, out=None, err=None):
    """Print the policy computed from a caller-supplied JSON file; exit 2 on errors."""
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    sensor = oslayer.detect(
        which=lambda _name: None, run=lambda _argv: None) if sensor is None else sensor
    notes = os_explanation(sensor)
    records_path = getattr(args, "records", None)
    if not records_path:
        print(NEEDS_INPUTS, file=out)
        print(notes, file=out)
        return 0

    try:
        with open(records_path, "r", encoding="utf-8") as handle:
            records = json.load(handle)
        if not isinstance(records, list) or any(
                not isinstance(record, dict) for record in records):
            raise ValueError("records JSON must be a list of sweep record objects")
        if not records:
            raise ValueError("records JSON must contain at least one sweep record")
        min_gain_pct = getattr(args, "min_gain_pct", None)
        if min_gain_pct is None:
            policy = draft_policy.build_policy(records)
        else:
            policy = draft_policy.build_policy(
                records, min_gain_pct=parse_min_gain_pct(min_gain_pct))
    except (OSError, UnicodeError, ValueError, TypeError, KeyError,
            AttributeError, OverflowError, RecursionError) as exc:
        print("draft-policy: %s" % exc, file=err)
        print(NEEDS_INPUTS, file=err)
        print(notes, file=err)
        return 2

    lines = [
        "Draft policy computed from caller-supplied sweep records only.",
        "This computed policy is not a new measurement or a platform-specific engine test.",
        "Policy choices are data-derived output, not a platform support recommendation.",
        "No sweep was run, no setting was changed, and no new speedup was measured.",
        notes,
        policy["summary"],
    ]
    print("\n".join(lines), file=out)
    return 0
