"""Read-only CLI for the restart manager rules (Update 2 item 13).

The restart manager starts and stops only llama-server processes that Saint
started itself in this session, and every start or restart needs explicit
approval. This command explains those rules. It does not start, stop, or
restart a server, and it does not create a run directory. An optional
caller-supplied journal is read and summarized. Nothing is written.
"""
import json
import sys

from . import oslayer

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE
CONFIRMED_OS = ("linux", "windows", "macos")


def os_explanation(sensor):
    """Explain the detected OS and how the restart manager differs by OS."""
    sensor = sensor if isinstance(sensor, dict) else {"os": "unknown"}
    os_name = sensor.get("os", "unknown")
    lines = ["Restart manager (read-only rules, no server is started or stopped):"]
    if os_name in CONFIRMED_OS:
        lines.append(oslayer.detected_os_phrase(sensor))
    else:
        lines.append(UNKNOWN_PHRASE)
    lines.extend((
        "  Linux: ownership is checked with the pid and the kernel start time from /proc/<pid>/stat, so a reused pid is refused.",
        "  Windows: there is no Linux /proc/<pid>/stat start time, so this ownership check is not confirmed on Windows.",
        "  macOS: there is no Linux /proc/<pid>/stat start time, so this ownership check is not confirmed on macOS.",
    ))
    if os_name == "linux":
        lines.append("This command only reports the rules. It does not start, stop, or restart a server.")
    elif os_name in ("windows", "macos"):
        lines.append("Saint will not recommend a restart on this OS, because the Linux pid start-time check is not confirmed here.")
    else:
        lines.append("Saint will not recommend a restart while OS support cannot be confirmed.")
    return "\n".join(lines)


def rules_text():
    return "\n".join((
        "Restart manager rules (read-only)",
        "Saint starts and stops only llama-server processes that Saint started itself in this session.",
        "Every start or restart needs explicit approval.",
        "Saint never touches systemd units, a server the user started, or any process it did not start.",
        "A stop checks both the pid and the kernel start time recorded at launch, so a reused pid is refused.",
        "A restart is skipped when the predicted gain is not greater than the restart cost.",
        "The journal is append-only. Nothing is ever deleted.",
        "This command does not start, stop, or restart a server, and it does not create a run directory.",
    ))


def summarize_journal(path):
    counts = {}
    lines_read = 0
    with open(path, "r", encoding="utf-8") as handle:
        for raw in handle:
            raw = raw.strip()
            if not raw:
                continue
            lines_read += 1
            try:
                row = json.loads(raw)
            except ValueError as error:
                raise ValueError("journal line %d is not JSON: %s" % (lines_read, error))
            if not isinstance(row, dict) or "event" not in row:
                raise ValueError("journal line %d has no event" % lines_read)
            event = str(row["event"])
            counts[event] = counts.get(event, 0) + 1
    return {"path": path, "lines": lines_read, "events": counts}


def render_journal(summary):
    lines = [
        "Journal summary (read-only): " + summary["path"],
        "Lines read: %d" % summary["lines"],
    ]
    if summary["events"]:
        for event in sorted(summary["events"]):
            lines.append("  %s: %d" % (event, summary["events"][event]))
    else:
        lines.append("  no events")
    lines.append("The journal was read only. Nothing was started, stopped, restarted, or written.")
    return "\n".join(lines)


def cmd_restart_manager(args, os_sensor=None, out=None, err=None):
    sensor = os_sensor if os_sensor is not None else oslayer.detect()
    stream = out if out is not None else sys.stdout
    error_stream = err if err is not None else sys.stderr
    journal = getattr(args, "journal", None)
    as_json = bool(getattr(args, "json", False))
    summary = None
    if journal:
        try:
            summary = summarize_journal(journal)
        except (OSError, ValueError) as error:
            print("restart-manager: could not read journal (%s)" % error, file=error_stream)
            print(os_explanation(sensor), file=error_stream)
            return 2
    os_name = sensor.get("os", "unknown") if isinstance(sensor, dict) else "unknown"
    if as_json:
        payload = {
            "read_only": True,
            "started_server": False,
            "stopped_server": False,
            "restarted_server": False,
            "os": os_name,
            "recommendation_withheld": os_name not in CONFIRMED_OS or os_name != "linux",
            "rules": rules_text().splitlines(),
            "journal": summary,
        }
        if os_name not in CONFIRMED_OS:
            payload["unsupported_notice"] = UNKNOWN_PHRASE
        print(json.dumps(payload, indent=2, sort_keys=True), file=stream)
        print(os_explanation(sensor), file=stream)
        return 0
    print(rules_text(), file=stream)
    if summary is not None:
        print(render_journal(summary), file=stream)
    print(os_explanation(sensor), file=stream)
    return 0
