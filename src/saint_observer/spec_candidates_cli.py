"""Read-only CLI presentation for speculative decoding candidates."""
import json
import sys

from . import oslayer, spec_candidates

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE
CONFIRMED_OS = ("linux", "windows", "macos")
NEEDS_INPUTS = (
    "Inputs needed: a caller-supplied JSON object with help_text (the build's "
    "llama-server help output), draft_files (a list of {\"path\": ..., "
    "\"size_bytes\": ...} objects), and free_vram_mib (VRAM free in MiB after "
    "the target model and its KV cache). Saint does not run llama-server, "
    "start a server, measure the GPU, or invent candidates."
)

OS_DIFFERENCES = (
    "  Linux: the build's own --spec-type list and caller-supplied draft "
    "files and free VRAM are read locally; which candidates exist depends on "
    "the installed engine build.",
    "  Windows: the same local parsing; Windows engine builds may expose a "
    "different --spec-type list, so the candidate set can differ.",
    "  macOS: the same local parsing; Metal and Apple Silicon engine builds "
    "may expose a different --spec-type list, so the candidate set can differ.",
    "  Unknown OS: support cannot be confirmed, so Saint withholds "
    "recommendations and prints the exact unsupported sentence.",
)


def os_explanation(sensor):
    """Explain detected OS and the platform differences for this feature."""
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    os_name = sensor.get("os", "unknown")
    lines = ["Speculative decoding candidates OS notes:"]
    if os_name in CONFIRMED_OS:
        lines.append("  " + oslayer.detected_os_phrase(sensor))
    else:
        lines.append("  Detected OS: unknown.")
        lines.append("  " + UNKNOWN_PHRASE)
    lines.extend(OS_DIFFERENCES)
    return "\n".join(lines)


def _parse_inputs(data):
    """Validate the caller-supplied inputs object; raise ValueError on bad shape."""
    if not isinstance(data, dict):
        raise ValueError("inputs JSON must be an object with help_text, "
                         "draft_files and free_vram_mib")
    help_text = data.get("help_text")
    if not isinstance(help_text, str):
        raise ValueError("inputs JSON field help_text must be a string")
    draft_files = data.get("draft_files")
    if not isinstance(draft_files, list):
        raise ValueError("inputs JSON field draft_files must be a list")
    for entry in draft_files:
        if not isinstance(entry, dict):
            raise ValueError("each draft file entry must be an object")
        if not isinstance(entry.get("path"), str):
            raise ValueError("each draft file entry needs a string path")
        size = entry.get("size_bytes")
        if not isinstance(size, (int, float)) or isinstance(size, bool):
            raise ValueError("each draft file entry needs a numeric size_bytes")
    free_vram_mib = data.get("free_vram_mib")
    if not isinstance(free_vram_mib, (int, float)) or isinstance(free_vram_mib, bool):
        raise ValueError("inputs JSON field free_vram_mib must be a number")
    return help_text, draft_files, free_vram_mib


def cmd_spec_candidates(args, sensor=None, out=None, err=None):
    """Print candidates built from a caller-supplied JSON file; exit 2 on errors."""
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    sensor = oslayer.detect(
        which=lambda _name: None, run=lambda _argv: None) if sensor is None else sensor
    notes = os_explanation(sensor)
    inputs_path = getattr(args, "inputs", None)
    if not inputs_path:
        print(NEEDS_INPUTS, file=err)
        print(notes, file=err)
        return 2

    try:
        with open(inputs_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        help_text, draft_files, free_vram_mib = _parse_inputs(data)
        result = spec_candidates.build_candidates(help_text, draft_files,
                                                  free_vram_mib)
    except (OSError, UnicodeError, ValueError, TypeError, KeyError,
            AttributeError, OverflowError, RecursionError) as exc:
        print("spec-candidates: %s" % exc, file=err)
        print(NEEDS_INPUTS, file=err)
        print(notes, file=err)
        return 2

    lines = [
        "Speculative decoding candidates computed from caller-supplied inputs only.",
        "This computed list is not a new measurement or a platform-specific engine test.",
        "Candidate choices are derived from the build's own --spec-type list and "
        "caller-supplied draft files and free VRAM, not a platform support recommendation.",
        "No llama-server was run, no server was started, the GPU was not measured, "
        "no setting was changed, and no speedup was measured.",
        "Build --spec-type list: " + (", ".join(result["spec_types"])
                                      or "(no --spec-type line found)"),
    ]
    if result["candidates"]:
        lines.append("Candidates:")
        for candidate in result["candidates"]:
            lines.append("  %s: %s (label: %s)" % (
                candidate["name"], " ".join(candidate["argv"]),
                candidate["label"]))
    else:
        lines.append("Candidates: none.")
    if result["dropped"]:
        lines.append("Dropped drafters:")
        for dropped in result["dropped"]:
            lines.append("  %s" % dropped["reason"])
    if not isinstance(sensor, dict) or sensor.get("os") not in CONFIRMED_OS:
        lines.append("OS support could not be confirmed, so no candidate is "
                     "recommended.")
    lines.append(notes)
    print("\n".join(lines), file=out)
    return 0
