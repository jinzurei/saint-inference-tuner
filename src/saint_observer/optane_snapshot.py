"""Read-only check for Optane placement of llama-server slot-cache snapshots."""
import json

from . import oslayer, silicon_probe

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE

OS_NOTES = (
    "Linux: lsblk identifies Optane drives and findmnt plus lsblk maps a directory to its backing device.",
    "Windows: this check does not query Windows storage or volume APIs, so it cannot confirm Optane placement.",
    "macOS: this check does not query macOS disk or mount APIs, so it cannot confirm Optane placement.",
)

OPTANE_LAY = dict(silicon_probe.TIER_LAY["optane_cold_experts"])

OPTANE_TECHNICAL = (
    "Technical: 3D XPoint Optane storage delivers low queue-depth random read latency "
    "(about 10 microseconds) and high write endurance compared with NAND flash. For "
    "read-mostly data such as MoE cold-expert slices or llama-server slot-cache "
    "snapshots, restoring state stalls the CPU less than a NAND page fault, provided "
    "the directory's backing device really is the Optane drive."
)


def os_notes(sensor=None):
    if sensor is None:
        sensor = oslayer.detect()
    os_name = sensor.get("os", "unknown") if isinstance(sensor, dict) else "unknown"
    detected = oslayer.detected_os_phrase(sensor) if isinstance(sensor, dict) else UNKNOWN_PHRASE
    return ["Optane snapshot placement OS notes (%s)" % detected, *OS_NOTES]


def _read_optane_disks(runner):
    output = runner(["lsblk", "-d", "-b", "-J", "-o", "NAME,MODEL,SIZE,ROTA,TRAN"])
    if output is None:
        return None
    try:
        data = json.loads(output)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("blockdevices"), list) \
            or any(not isinstance(disk, dict)
                   or not isinstance(disk.get("name", ""), str)
                   for disk in data["blockdevices"]):
        return None
    disks = silicon_probe.parse_lsblk_json(output)
    for disk in disks:
        disk["class"] = silicon_probe.classify_disk(disk)
    return [disk for disk in disks if disk.get("class") == "optane"]


def _directory_on_optane(directory, optanes, runner):
    source = runner(["findmnt", "--target", str(directory), "--noheadings", "--output", "SOURCE"])
    if source is None or not source.strip():
        return None
    source = source.strip().split("[", 1)[0]
    backing = runner(["lsblk", "--inverse", "--noheadings", "--output", "NAME", source])
    if backing is None:
        return None
    backing_names = {line.strip().rsplit("/", 1)[-1] for line in backing.splitlines() if line.strip()}
    return any(disk.get("name") in backing_names for disk in optanes)


def build_report(optane_disks, sensor, directory=None, path_on_optane=None):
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

    if directory is not None and optane_disks and path_on_optane is None:
        lines = [UNKNOWN_PHRASE]
        lines.extend(os_notes(sensor))
        return {"status": "unknown", "message": "\n".join(lines), "lines": lines}

    lines = ["Optane snapshot placement check (read-only).", status_line]
    if directory is None:
        lines.append("No snapshot directory was supplied; detection only.")
    elif not optane_disks:
        lines.append("Snapshot directory %s is not on a detected Optane device, because no Optane drive was detected." % directory)
    elif path_on_optane:
        lines.append("Snapshot directory %s is on a detected Optane device." % directory)
    else:
        lines.append("Snapshot directory %s is not on a detected Optane device." % directory)
    lines.extend((
        "what: " + OPTANE_LAY["what"],
        OPTANE_TECHNICAL,
        "pros: " + OPTANE_LAY["pros"],
        "cons: " + OPTANE_LAY["cons"],
    ))
    lines.extend(os_notes(sensor))
    lines.append("No speedup is claimed. No engine was started, the GPU was not touched, and no file was written, moved, or deleted.")
    return {
        "status": "detected" if optane_disks else "not_detected",
        "message": "\n".join(lines),
        "lines": lines,
        "directory": directory,
        "on_optane": path_on_optane if directory is not None else None,
        "optane_disks": optane_disks,
        "lay": dict(OPTANE_LAY),
        "technical": OPTANE_TECHNICAL,
        "advice_only": True,
        "read_only": True,
    }


def report(directory=None, sensor=None, probe_result=None, runner=None):
    """Detect Optane and optionally check a directory's backing device, using read-only probes."""
    if sensor is None:
        sensor = oslayer.detect()
    if (not isinstance(sensor, dict) or sensor.get("os") != "linux"
            or not oslayer.available(sensor.get("features"), "optane_numa")):
        return build_report(None, sensor, directory)
    if runner is None:
        runner = silicon_probe.default_runner
    optanes = probe_result
    if optanes is None:
        optanes = _read_optane_disks(runner)
    if isinstance(optanes, dict):
        optanes = [d for d in optanes.get("disks", []) if d.get("class") == "optane"]
    path_on_optane = None
    if directory is not None and optanes:
        path_on_optane = _directory_on_optane(directory, optanes, runner)
    return build_report(optanes, sensor, directory, path_on_optane)


def render_text(result):
    return result.get("message", UNKNOWN_PHRASE)
