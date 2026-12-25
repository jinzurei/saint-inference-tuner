"""Approval-gated, audited replacement of one tensor in a new GGUF file."""
import hashlib
import json
from pathlib import Path

from . import gguf_bytes, oslayer, osport


NO_WRITE = "Stock weights stay unchanged; no file was written."


def os_explanation(platform):
    """Explain how source, replacement and output file access differ by OS."""
    details = {
        "linux": (
            "Linux uses POSIX paths and ordinary file permissions for the source, "
            "replacement and new output. Windows uses drive-letter paths and ACL "
            "permissions. macOS uses POSIX paths and permissions and may restrict file "
            "access through privacy controls."
        ),
        "windows": (
            "Windows uses drive-letter paths and ACL permissions for the source, "
            "replacement and new output. Linux uses POSIX paths and ordinary file "
            "permissions. macOS uses POSIX paths and permissions and may restrict file "
            "access through privacy controls."
        ),
        "macos": (
            "macOS uses POSIX paths and permissions and may restrict file access through "
            "privacy controls for the source, replacement and new output. Linux uses "
            "POSIX paths and ordinary file permissions. Windows uses drive-letter paths "
            "and ACL permissions."
        ),
    }
    if platform not in details:
        return (
            "OS detected: unknown. " + oslayer.UNKNOWN_PHRASE + " Linux uses POSIX "
            "paths and ordinary file permissions, Windows uses drive-letter paths and "
            "ACL permissions, and macOS uses POSIX paths and permissions with possible "
            "privacy controls."
        )
    detected = {"linux": "Linux", "windows": "Windows", "macos": "macOS"}[platform]
    return "Saint detected %s. %s" % (detected, details[platform])


def build_report(path=None, platform=None):
    """Build the no-write default report for a GGUF path, if supplied."""
    platform = platform or osport.platform_name()
    report = {
        "status": "usage" if path is None else "read",
        "path": path,
        "os": platform,
        "os_explanation": os_explanation(platform),
        "tensors": [],
        "statement": NO_WRITE,
        "result": "report only",
        "why": (
            "A tensor report helps you identify a specific candidate before "
            "deciding whether an opt-in, separately audited output edit is "
            "appropriate."
        ),
        "pros": (
            "The report identifies tensor names, shapes, types and byte sizes "
            "without changing stock weights."
        ),
        "cons": (
            "It does not prove a replacement is numerically valid or improves "
            "quality or speed; an edited output copy changes output and stays "
            "opt-in."
        ),
        "technical": (
            "The GGUF header is parsed read-only for the report. An approved "
            "edit writes a new output GGUF plus a SHA-256 audit record next "
            "to it; the source GGUF is never modified."
        ),
    }
    if path is None:
        report["how_to_use"] = (
            "Run saint-tuner weight-tune PATH_TO_MODEL.gguf to inspect tensors. "
            "Supply --tensor, --replacement and --output to prepare an edit."
        )
        return report

    try:
        info = gguf_bytes.parse_gguf(path)
    except (OSError, ValueError, OverflowError) as error:
        report["status"] = "error"
        report["error"] = str(error)
        return report

    tensors = sorted(info["tensors"], key=lambda tensor: tensor["offset"])
    ranges = gguf_bytes.tensor_ranges(info)
    for tensor, (name, _kind, start, end) in zip(tensors, ranges):
        tensor_type = tensor["ggml_type"]
        report["tensors"].append({
            "name": name,
            "dimensions": tensor["dims"],
            "type_id": tensor_type,
            "type": gguf_bytes.GGML_TYPE_NAME.get(
                tensor_type, "UNKNOWN_%d" % tensor_type),
            "size_bytes": end - start,
        })
    report["header"] = {
        "version": info["version"],
        "tensor_count": info["tensor_count"],
        "file_size_bytes": info["file_size"],
    }
    return report


def render_text(report):
    lines = [
        "Weight tune (report only by default)",
        report["statement"],
        "No engine is started and no speedup is claimed.",
        report["os_explanation"],
        "Why it helps: " + report["why"],
        "Pros: " + report["pros"],
        "Cons: " + report["cons"],
        "Technical details: " + report["technical"],
    ]
    if report["status"] == "usage":
        lines.extend(("No file was given, so no model facts are reported.",
                      report["how_to_use"]))
    elif report["status"] == "error":
        lines.append("Cannot read GGUF file: %s" % report["error"])
    else:
        header = report["header"]
        lines.append("File: %s" % report["path"])
        lines.append("GGUF version %d; %d tensors; file size %d bytes." %
                     (header["version"], header["tensor_count"],
                      header["file_size_bytes"]))
        for tensor in report["tensors"]:
            dims = "x".join(str(dimension) for dimension in tensor["dimensions"])
            lines.append(
                "%s | %s (type %d) | dimensions %s | %d bytes" %
                (tensor["name"], tensor["type"], tensor["type_id"], dims,
                 tensor["size_bytes"])
            )
    return "\n".join(lines)


def tune_weights(source_path, tensor_name, replacement_path, output_path):
    """Write a changed copy and audit record, never modifying the source."""
    source = Path(source_path)
    replacement = Path(replacement_path)
    output = Path(output_path)
    audit_path = Path(str(output) + ".audit.json")

    try:
        info = gguf_bytes.parse_gguf(source)
        matches = [tensor for tensor in info["tensors"]
                   if tensor["name"] == tensor_name]
        if len(matches) != 1:
            return {"status": "refused",
                    "message": "Tensor name must match exactly one source tensor."}
        tensor_ranges = {
            name: (start, end)
            for name, _kind, start, end in gguf_bytes.tensor_ranges(info)
        }
        start, end = tensor_ranges[tensor_name]
        expected_length = end - start
        replacement_length = replacement.stat().st_size
        if replacement_length != expected_length:
            return {
                "status": "refused",
                "message": (
                    "Replacement is %d bytes; tensor storage is %d bytes. "
                    "Length mismatch, so nothing was written."
                ) % (replacement_length, expected_length),
            }
        if output.exists() or audit_path.exists():
            return {
                "status": "refused",
                "message": "Output or audit path already exists; nothing was written.",
            }
        source_digest = hashlib.sha256()
        old_tensor_digest = hashlib.sha256()
        new_tensor_digest = hashlib.sha256()
        output_digest = hashlib.sha256()
        with open(source, "rb") as source_file, \
                open(replacement, "rb") as replacement_file, \
                open(output, "xb") as output_file:
            position = 0
            while position < info["file_size"]:
                chunk = source_file.read(min(1024 * 1024,
                                             info["file_size"] - position))
                if not chunk:
                    raise OSError("Source file ended unexpectedly while copying.")
                source_digest.update(chunk)
                chunk_end = position + len(chunk)
                overlap_start = max(position, start)
                overlap_end = min(chunk_end, end)
                if overlap_start < overlap_end:
                    before = chunk[:overlap_start - position]
                    old_tensor_digest.update(
                        chunk[overlap_start - position:overlap_end - position])
                    replacement_file.seek(overlap_start - start)
                    replacement_chunk = replacement_file.read(
                        overlap_end - overlap_start)
                    if len(replacement_chunk) != overlap_end - overlap_start:
                        raise OSError("Replacement file changed while copying.")
                    new_tensor_digest.update(replacement_chunk)
                    after = chunk[overlap_end - position:]
                    chunk = before + replacement_chunk + after
                output_file.write(chunk)
                output_digest.update(chunk)
                position = chunk_end
            if source_file.read(1):
                raise OSError("Source file changed size while copying.")

        audit = {
            "source_sha256": source_digest.hexdigest(),
            "output_sha256": output_digest.hexdigest(),
            "tensor_name": tensor_name,
            "old_tensor_sha256": old_tensor_digest.hexdigest(),
            "new_tensor_sha256": new_tensor_digest.hexdigest(),
            "result": "changes output",
        }
        with open(audit_path, "x", encoding="utf-8") as audit_file:
            json.dump(audit, audit_file, indent=2, sort_keys=True)
            audit_file.write("\n")
    except (OSError, ValueError, OverflowError) as error:
        return {"status": "error", "message": str(error)}

    return {
        "status": "written",
        "message": "Edited model written to %s; audit record: %s." %
                   (output, audit_path),
        "audit": audit,
        "output_path": str(output),
        "audit_path": str(audit_path),
    }


def _write_result(result, out=print):
    out(result["message"])
    if result["status"] == "written":
        out("Result: changes output.")
    elif result["status"] == "refused":
        out(NO_WRITE)
    else:
        out("The source was not modified. Check the output path before retrying.")


def cmd_weight_tune(args, input_fn=None, out=print):
    """CLI entry point. Missing approval or edit parameters stays report-only."""
    sensor = oslayer.detect()
    platform = sensor.get("os", "unknown") if isinstance(sensor, dict) else "unknown"
    report = build_report(args.path, platform=platform)
    out(render_text(report))
    if report["status"] == "error":
        return 2
    fields = (args.tensor, args.replacement, args.output)
    if not any(fields):
        return 0
    if not args.path or not all(fields):
        out("To request an edit, provide a source path, --tensor, --replacement and --output.")
        out(NO_WRITE)
        return 2
    ask = input_fn or input
    try:
        answer = ask("Write this edited output? Type exact y to approve [y/N]: ")
    except EOFError:
        answer = ""
    if answer != "y":
        out(NO_WRITE)
        return 0
    result = tune_weights(args.path, args.tensor, args.replacement, args.output)
    _write_result(result, out)
    return 0 if result["status"] == "written" else 2
