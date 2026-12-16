"""Read-only CLI for parsing caller-supplied metrics and server log files."""
import sys

from . import metrics_source, oslayer


def os_explanation(sensor):
    """Explain local metrics-file handling on each platform."""
    sensor = sensor if isinstance(sensor, dict) else {"os": "unknown"}
    os_name = sensor.get("os", "unknown")
    os_label = {"linux": "Linux", "windows": "Windows",
                "macos": "macOS"}.get(os_name, "unknown")
    lines = ["Metrics-path fallback (read-only local files):",
             "OS detected: " + os_label + "."]
    lines.append(oslayer.detected_os_phrase(sensor))
    lines.extend((
        "  Linux: reads caller-supplied files with normal POSIX permissions.",
        "  Windows: reads caller-supplied files using drive paths and Windows ACL permissions.",
        "  macOS: reads caller-supplied files with POSIX permissions and macOS privacy controls.",
    ))
    return "\n".join(lines)


def missing_files_message():
    return ("metrics-source needs at least one of --metrics-file PATH or "
            "--log-file PATH, naming caller-supplied local files. It does not "
            "contact a server, scrape the network, start an engine, or invent metrics.")


def fallback_paths_text(environ=None):
    paths = metrics_source.candidate_paths(environ=environ)
    lines = ["Ordered metrics fallback paths (informational only; no requests are made):"]
    lines.extend("  %d. %s" % (index, path)
                 for index, path in enumerate(paths, 1))
    return "\n".join(lines)


def _render_metrics(path, text):
    samples = metrics_source.parse_prometheus(text)
    lines = ["Prometheus metrics file: %s" % path]
    if not samples:
        lines.append("  no parseable metrics")
    for sample in samples:
        labels = sample["labels"]
        label_text = ""
        if labels:
            label_text = "{" + ", ".join(
                '%s="%s"' % (name, value) for name, value in sorted(labels.items())) + "}"
        lines.append("  %s%s %s" % (sample["name"], label_text, sample["value"]))
    return lines


def _render_log(path, text):
    timings = metrics_source.parse_llama_log(text)
    lines = ["llama.cpp timing log: %s" % path,
             "  timing lines: %d" % timings["timing_lines"]]
    for name in ("prompt", "decode"):
        part = timings[name]
        tps = "not available" if part["tps"] is None else "%.6g" % part["tps"]
        lines.append("  %s: %d tokens, %.6g ms, %s tokens/second" %
                     (name, part["tokens"], part["ms"], tps))
    return lines


def cmd_metrics_source(args, os_sensor=None, out=None, err=None):
    """Parse only caller-named local files; errors exit with code 2."""
    sensor = os_sensor if os_sensor is not None else oslayer.detect()
    stream = out if out is not None else sys.stdout
    error_stream = err if err is not None else sys.stderr
    fallback = fallback_paths_text()
    paths = (getattr(args, "metrics_file", None), getattr(args, "log_file", None))
    if not any(paths):
        print("metrics-source: " + missing_files_message(), file=error_stream)
        print(fallback, file=error_stream)
        print(os_explanation(sensor), file=error_stream)
        return 2
    try:
        lines = ["Metrics source (read-only local files)", fallback]
        if paths[0]:
            with open(paths[0], "r", encoding="utf-8") as metrics_file:
                lines.extend(_render_metrics(paths[0], metrics_file.read()))
        if paths[1]:
            with open(paths[1], "r", encoding="utf-8") as log_file:
                lines.extend(_render_log(paths[1], log_file.read()))
    except (OSError, UnicodeError) as error:
        print("metrics-source: could not read caller-supplied file (%s)" % error,
              file=error_stream)
        print(fallback, file=error_stream)
        print(os_explanation(sensor), file=error_stream)
        return 2
    lines.append("No server was contacted, no network was used, and no engine was started.")
    lines.append(os_explanation(sensor))
    print("\n".join(lines), file=stream)
    return 0
