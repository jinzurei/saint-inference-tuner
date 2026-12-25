"""Report-only listing of tensor metadata from a local GGUF header."""
import json

from . import gguf_bytes, oslayer, osport


SAFETY_SENTENCE = (
    "Changes no engine setting without your explicit approval each time; "
    "every change is logged and reversible."
)
WEIGHT_EDIT_POLICY = (
    "Any future weight edit would be opt-in and labeled 'changes output'; "
    "this command does not perform edits."
)
WEIGHT_AUDIT_BOUNDARY = (
    "Report only. This audit does not tune weights and does not edit weights."
)


def os_explanation(platform):
    """Explain file access differences for the detected platform."""
    details = {
        "linux": (
            "Linux uses the supplied path and ordinary file permissions and mount access. "
            "Windows uses drive-letter paths and ACL permissions. macOS uses POSIX "
            "permissions and may also block access through privacy controls. A missing, "
            "unmounted, or permission-protected file can prevent reading on any of them."
        ),
        "windows": (
            "Windows uses drive-letter paths and ACL permissions. Linux uses the supplied "
            "path with ordinary file permissions and mount access. macOS uses POSIX "
            "permissions and may also block access through privacy controls. A missing, "
            "unmounted, or permission-protected file can prevent reading on any of them."
        ),
        "macos": (
            "macOS uses POSIX permissions and may also block access through privacy "
            "controls. Linux uses the supplied path with ordinary file permissions and "
            "mount access. Windows uses drive-letter paths and ACL permissions. A missing, "
            "unmounted, or permission-protected file can prevent reading on any of them."
        ),
    }
    if platform not in details:
        return (
            "OS detected: unknown. " + oslayer.UNKNOWN_PHRASE + " Linux uses ordinary file permissions "
            "and mount access, Windows uses drive-letter paths and ACL permissions, and "
            "macOS uses POSIX permissions and may apply privacy controls. A missing, "
            "unmounted, or permission-protected file can prevent reading."
        )
    detected = {"linux": "Linux", "windows": "Windows", "macos": "macOS"}[platform]
    return "Saint detected %s. %s" % (detected, details[platform])


def build_report(path=None, platform=None):
    """Build a report using only a GGUF header and tensor metadata."""
    platform = platform or osport.platform_name()
    report = {
        "report_only": True,
        "path": path,
        "status": "usage" if path is None else "read",
        "os": platform,
        "os_explanation": os_explanation(platform),
        "tensors": [],
        "weight_edits": False,
        "output_changes": False,
        "statement": "Saint makes zero weight edits.",
        "boundary": WEIGHT_AUDIT_BOUNDARY,
        "future_edit_policy": WEIGHT_EDIT_POLICY,
        "safety": SAFETY_SENTENCE,
    }
    if path is None:
        report["how_to_use"] = "Run saint-tuner weight-audit PATH_TO_MODEL.gguf to list its header tensors."
        return report

    try:
        info = gguf_bytes.parse_gguf(path)
    except (OSError, ValueError, OverflowError) as error:
        report["status"] = "error"
        report["error"] = str(error)
        return report

    sorted_tensors = sorted(info["tensors"], key=lambda tensor: tensor["offset"])
    ranges = gguf_bytes.tensor_ranges(info)
    for tensor, (name, _kind, start, end) in zip(sorted_tensors, ranges):
        tensor_type = tensor["ggml_type"]
        report["tensors"].append({
            "name": name,
            "dimensions": tensor["dims"],
            "type_id": tensor_type,
            "type": gguf_bytes.GGML_TYPE_NAME.get(tensor_type, "UNKNOWN_%d" % tensor_type),
            "size_bytes": end - start,
            "size_method": (
                "GGML type and dimensions" if tensor_type in gguf_bytes.GGML_BLOCK
                else "tensor offsets and file data bounds"
            ),
        })
    report["header"] = {
        "version": info["version"],
        "tensor_count": info["tensor_count"],
        "file_size_bytes": info["file_size"],
    }
    return report


def render_text(report):
    lines = [
        "Weight-level audit (report only)",
        report["statement"],
        report["boundary"],
        "This command does not edit, rewrite, quantize, or save a model.",
        report["future_edit_policy"],
        report["safety"],
        report["os_explanation"],
    ]
    if report["status"] == "usage":
        lines.extend((
            "No file was given, so no model facts are reported.",
            report["how_to_use"],
        ))
    elif report["status"] == "error":
        lines.append("Cannot read GGUF file: %s" % report["error"])
    else:
        header = report["header"]
        lines.append("File: %s" % report["path"])
        lines.append("GGUF version %d; %d tensors; file size %d bytes." %
                     (header["version"], header["tensor_count"], header["file_size_bytes"]))
        for tensor in report["tensors"]:
            dims = "x".join(str(dimension) for dimension in tensor["dimensions"])
            lines.append(
                "%s | %s (type %d) | dimensions %s | %d bytes" %
                (tensor["name"], tensor["type"], tensor["type_id"], dims, tensor["size_bytes"])
            )
    return "\n".join(lines)


def render_json(report):
    return json.dumps(report, indent=2, sort_keys=True)


def cmd_weight_audit(args):
    sensor = oslayer.detect()
    platform = sensor.get("os", "unknown") if isinstance(sensor, dict) else "unknown"
    report = build_report(args.path, platform=platform)
    print(render_json(report) if args.json else render_text(report))
    return 2 if report["status"] == "error" else 0
