"""Read-only check for Optane placement of cold-expert or model directories."""
import os

from . import optane_snapshot, oslayer

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE

OS_NOTES = (
    "Linux: lsblk identifies Optane drives and findmnt plus lsblk maps a directory to its backing device.",
    "Windows: this check does not query Windows storage or volume APIs, so it cannot confirm Optane placement.",
    "macOS: this check does not query macOS disk or mount APIs, so it cannot confirm Optane placement.",
)


def os_notes(sensor=None):
    if sensor is None:
        sensor = oslayer.detect()
    detected = oslayer.detected_os_phrase(sensor) if isinstance(sensor, dict) else UNKNOWN_PHRASE
    return ["Optane cold-expert placement OS notes (%s)" % detected, *OS_NOTES]


def build_report(optane_disks, sensor, directory=None, path_on_optane=None,
                 directory_exists=None):
    """Build the report from injected probe results without performing I/O."""
    os_name = sensor.get("os", "unknown") if isinstance(sensor, dict) else "unknown"
    supported = (isinstance(sensor, dict) and os_name == "linux"
                 and oslayer.available(sensor.get("features"), "optane_numa"))
    if not supported or optane_disks is None:
        lines = [UNKNOWN_PHRASE]
        lines.extend(os_notes(sensor))
        return {"status": "unknown", "message": "\n".join(lines), "lines": lines}
    if not optane_disks:
        status_line = "No Optane drive was detected."
    else:
        status_line = "Optane drive detected: " + ", ".join(
            "/dev/%s (%s)" % (disk.get("name", "unknown"), disk.get("model", "").strip())
            for disk in optane_disks) + "."

    missing = directory is not None and directory_exists is False
    if directory is not None and not missing and optane_disks \
            and path_on_optane is None:
        lines = [UNKNOWN_PHRASE]
        lines.extend(os_notes(sensor))
        return {"status": "unknown", "message": "\n".join(lines), "lines": lines}

    lines = ["Optane cold-expert placement check (read-only).", status_line]
    if directory is None:
        lines.append("No cold-expert or model directory was supplied; detection only.")
    elif missing:
        lines.append("Directory %s does not exist." % directory)
        if optane_disks:
            lines.append("A detected Optane drive could hold cold expert slices.")
    elif not optane_disks:
        lines.append("Directory %s was not checked against an Optane device, because no Optane drive was detected." % directory)
    elif path_on_optane:
        lines.append("Cold-expert or model directory %s is on a detected Optane device." % directory)
        lines.append("Optane could hold cold expert slices.")
    else:
        lines.append("Cold-expert or model directory %s is not on a detected Optane device." % directory)
        lines.append("A detected Optane drive could hold cold expert slices.")
    lines.extend((
        "what: " + optane_snapshot.OPTANE_LAY["what"],
        optane_snapshot.OPTANE_TECHNICAL,
        "pros: " + optane_snapshot.OPTANE_LAY["pros"],
        "cons: " + optane_snapshot.OPTANE_LAY["cons"],
    ))
    lines.extend(os_notes(sensor))
    lines.append("No speedup is claimed. No engine was started, the GPU was not touched, and no file was written, moved, or deleted.")
    return {
        "status": "detected" if optane_disks else "not_detected",
        "message": "\n".join(lines),
        "lines": lines,
        "directory": directory,
        "directory_exists": directory_exists if directory is not None else None,
        "on_optane": path_on_optane if directory is not None and not missing else None,
        "optane_disks": optane_disks,
        "lay": dict(optane_snapshot.OPTANE_LAY),
        "technical": optane_snapshot.OPTANE_TECHNICAL,
        "advice_only": True,
        "read_only": True,
    }


def report(directory=None, sensor=None, probe_result=None, runner=None,
           isdir=None):
    """Detect Optane and optionally check a directory's backing device, using read-only probes."""
    if sensor is None:
        sensor = oslayer.detect()
    if (not isinstance(sensor, dict) or sensor.get("os") != "linux"
            or not oslayer.available(sensor.get("features"), "optane_numa")):
        return build_report(None, sensor, directory)
    if runner is None:
        from . import silicon_probe
        runner = silicon_probe.default_runner
    optanes = probe_result
    if optanes is None:
        optanes = optane_snapshot._read_optane_disks(runner)
    if isinstance(optanes, dict):
        optanes = [d for d in optanes.get("disks", []) if d.get("class") == "optane"]
    directory_exists = None
    path_on_optane = None
    if directory is not None:
        if isdir is None:
            isdir = os.path.isdir
        directory_exists = bool(isdir(str(directory)))
        if directory_exists and optanes:
            path_on_optane = optane_snapshot._directory_on_optane(
                directory, optanes, runner)
    return build_report(optanes, sensor, directory, path_on_optane,
                        directory_exists)


def render_text(result):
    return result.get("message", UNKNOWN_PHRASE)
