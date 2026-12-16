"""Read-only CLI for looped-model memory truth (Update 2 public promise 1).

Reuses memtruth.MemTruth on a caller-supplied GGUF path and an optional
caller-supplied engine log. Reads the GGUF header only: no weight edits, no
server start, no engine contact and no measured-speedup claim. Memory
pressure is always reported against the unique bytes in the model file
(unique expert bytes when the header holds them), never against the mapped
size the engine reports, because on looped models the mapped size can be
larger than the whole file.
"""
import json
import sys

from . import gguf_bytes, memtruth, oslayer, osport

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE
CONFIRMED_OS = ("linux", "windows", "macos")
GIB = memtruth.GIB

NEEDS_INPUTS = (
    "Inputs needed: --model PATH naming a GGUF file; optional --log-file PATH "
    "naming an engine log. Saint never guesses a model, searches for files, "
    "edits weights, contacts an engine, starts a server, or claims a "
    "measured speedup."
)

OS_DIFFERENCES = (
    "  Linux: the GGUF header and the engine log are pure local reads, and "
    "available memory is read from /proc/meminfo, so pressure against "
    "unique bytes is reported when that read succeeds.",
    "  Windows: the same header and log reads are pure Python; available "
    "memory is read through GlobalMemoryStatusEx, and engine builds can log "
    "the mmap line in a different format, so a missing line is reported as "
    "missing, never invented.",
    "  macOS: the same header and log reads are pure Python; available "
    "memory is read through sysctl and vm_stat, and Metal or MLX builds may "
    "name loop metadata differently, so Saint reports only what the header "
    "holds.",
    "  Unknown OS: support cannot be confirmed, so Saint withholds "
    "recommendations and prints the exact unsupported sentence.",
)


def os_explanation(sensor):
    """Explain detected OS and how Linux, Windows and macOS differ here."""
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    os_name = sensor.get("os", "unknown")
    lines = ["Looped-model memory truth OS notes:"]
    if os_name in CONFIRMED_OS:
        lines.append("  " + oslayer.detected_os_phrase(sensor))
    else:
        lines.append("  " + UNKNOWN_PHRASE)
    lines.extend(OS_DIFFERENCES)
    return "\n".join(lines)


def _memory_available(os_name):
    """Available memory in bytes, or None when it cannot be read here."""
    try:
        info = osport.memory_info(platform=os_name)
    except Exception:
        return None
    available = info.get("available")
    return available if isinstance(available, int) and available > 0 else None


def build_report(model_path=None, log_path=None, sensor=None):
    """Build the read-only report; raise ValueError or OSError for bad inputs."""
    sensor = sensor if isinstance(sensor, dict) else {
        "os": "unknown", "features": {}}
    os_name = sensor.get("os", "unknown")
    confirmed = os_name in CONFIRMED_OS
    path = str(model_path).strip() if model_path is not None else ""
    if not path:
        raise ValueError("a caller-supplied GGUF path is required (--model PATH)")
    log = str(log_path).strip() if log_path is not None else ""

    facts = memtruth.MemTruth().facts(path)
    if "error" in facts:
        raise ValueError(facts["error"])

    basis = facts["unique_expert_b"] or facts["unique_total_b"]
    avail_b = _memory_available(os_name)
    pressure_unique = (round(gguf_bytes.pressure(basis, None, avail_b), 3)
                       if avail_b else None)

    engine = None
    log_text = None
    if log:
        log_text = memtruth.read_log_tail(log)
        if log_text is None:
            raise OSError("engine log unreadable: %s" % log)
        line = memtruth.last_dio_line(log_text)
        if line:
            ratio = line["mapped_b"] / float(basis) if basis else None
            engine = {
                "engine_mapped_b": line["mapped_b"],
                "engine_direct_io": line["direct_io"],
                "mapped_over_unique": round(ratio, 2) if ratio else None,
                "mapped_overstates": bool(ratio and ratio > memtruth.OVERSTATE_RATIO),
            }

    return {
        "read_only": True,
        "stock_weights_only": True,
        "headers_only": True,
        "measured_speedup": None,
        "os": os_name,
        "os_confirmed": confirmed,
        "os_explanation": os_explanation(sensor),
        "model_path": path,
        "engine_log_path": log or None,
        "file_size": facts["file_size"],
        "unique_total_b": facts["unique_total_b"],
        "unique_expert_b": facts["unique_expert_b"],
        "pressure_basis": ("unique expert bytes" if facts["unique_expert_b"]
                           else "unique file bytes"),
        "mem_available_b": avail_b,
        "pressure_unique": pressure_unique,
        "looped": facts["looped"],
        "loop_source": facts["loop_source"],
        "loop_count": facts["loop_count"],
        "architecture": facts["architecture"],
        "engine_report": engine,
        "recommendation_withheld": not confirmed,
        "unsupported_notice": None if confirmed else UNKNOWN_PHRASE,
    }


def _gib(n):
    return "%.2f GiB" % (n / float(GIB))


def render_text(report):
    """Render the memtruth report without touching weights or engines."""
    lines = [
        "Looped-model memory truth (read-only, stock weights only)",
        "GGUF header only: no weights edited, no engine contacted, no server "
        "started, and no Saint speedup measured.",
        "",
        report["os_explanation"],
        "",
        "Model file: %s" % report["model_path"],
        "Architecture: %s (loop source: %s)" % (
            report["architecture"], report["loop_source"]),
        "File size: %s" % _gib(report["file_size"]),
        "Unique file bytes: %s" % _gib(report["unique_total_b"]),
    ]
    if report["unique_expert_b"]:
        lines.append("Unique expert bytes: %s" % _gib(report["unique_expert_b"]))
    else:
        lines.append("Unique expert bytes: none recorded in the header")
    if report["looped"]:
        lines.append("Looped model: yes (loop count: %s)" % report["loop_count"])
    else:
        lines.append("Looped model: no")
    if report["mem_available_b"]:
        lines.append("Available memory: %s" % _gib(report["mem_available_b"]))
        lines.append("Pressure against %s: %.3f of available memory" % (
            report["pressure_basis"], report["pressure_unique"]))
    else:
        lines.append("Available memory: not read on this OS; pressure "
                     "against %s is not reported." % report["pressure_basis"])

    lines.append("")
    engine = report["engine_report"]
    if report["engine_log_path"] is None:
        lines.append("No engine log supplied. Supply one with --log-file PATH "
                     "to compare the mapped host-expert size with unique bytes.")
    elif engine is None:
        lines.append("Engine log: no mmap'd host expert line was recognized.")
    else:
        lines.append("Engine log mapped host-expert size: %s (direct I/O %s)" % (
            _gib(engine["engine_mapped_b"]), engine["engine_direct_io"]))
        if engine["mapped_over_unique"] is not None:
            lines.append("Mapped size / unique %s: %.2f" % (
                report["pressure_basis"], engine["mapped_over_unique"]))
        if engine["mapped_overstates"]:
            lines.append("The mapped size overstates memory pressure compared "
                         "with unique bytes.")
        else:
            lines.append("The mapped size does not overstate memory pressure "
                         "compared with unique bytes.")
    if report["recommendation_withheld"]:
        lines.append(UNKNOWN_PHRASE)
        lines.append("No recommendation is made on this machine.")
    lines.append("No measured speedup is claimed.")
    return "\n".join(lines)


def cmd_memtruth(args, os_sensor=None, out=None, err=None):
    """Entry point for `saint-tuner memtruth`; exit 0 ok, 2 bad input."""
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    sensor = oslayer.detect() if os_sensor is None else os_sensor
    try:
        report = build_report(getattr(args, "model", None),
                              getattr(args, "log_file", None), sensor=sensor)
    except (ValueError, OSError) as exc:
        print("memtruth: %s" % exc, file=err)
        print(NEEDS_INPUTS, file=err)
        print(os_explanation(sensor), file=err)
        return 2
    if getattr(args, "json", False):
        print(json.dumps(report, indent=2, sort_keys=True), file=out)
    else:
        print(render_text(report), file=out)
    return 0
