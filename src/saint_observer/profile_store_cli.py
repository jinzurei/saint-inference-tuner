"""Read-only CLI reporting for a caller-supplied profile store."""
import json

from . import oslayer, profile_store


def os_explanation(os_name):
    """Explain file access on the detected OS and the same behavior on each platform."""
    platforms = {
        "linux": ("Linux", "ordinary file permissions and mount access"),
        "windows": ("Windows", "drive-letter paths and ACL permissions"),
        "macos": ("macOS", "POSIX permissions and possible privacy controls"),
    }
    if os_name not in platforms:
        return (
            "OS detected: unknown. " + oslayer.UNKNOWN_PHRASE + "\n"
            "  Linux: reads the supplied path with ordinary file permissions and mount access.\n"
            "  Windows: reads the supplied drive-letter path subject to ACL permissions.\n"
            "  macOS: reads the supplied path with POSIX permissions; privacy controls may block access.\n"
            "  All three read the same JSONL records without changing the store."
        )

    detected, access = platforms[os_name]
    alternatives = {
        "linux": "Windows uses drive-letter paths and ACL permissions; macOS uses POSIX "
                 "permissions and may also apply privacy controls.",
        "windows": "Linux uses ordinary file permissions and mount access; macOS uses POSIX "
                   "permissions and may also apply privacy controls.",
        "macos": "Linux uses ordinary file permissions and mount access; Windows uses "
                 "drive-letter paths and ACL permissions.",
    }[os_name]
    return (
        "Saint detected %s. This command reads the supplied store using %s. %s "
        "All three read the same JSONL records without changing the store."
        % (detected, access, alternatives)
    )


def read_report(path, key_hash=None):
    """Read entries, keys and an optional winner without creating or changing files."""
    store = profile_store.ProfileStore(path)
    entries = store.entries()
    keys = store.keys()
    winner = store.best(key_hash) if key_hash is not None else None
    return {"path": path, "entries": entries, "keys": keys,
            "key_hash": key_hash, "winner": winner}


def render_text(report):
    lines = ["Profile store (read only): %s" % report["path"],
             "Entries (%d):" % len(report["entries"])]
    if report["entries"]:
        lines.extend(json.dumps(entry, sort_keys=True) for entry in report["entries"])
    else:
        lines.append("  none")
    lines.append("Keys (%d):" % len(report["keys"]))
    if report["keys"]:
        lines.extend(json.dumps(key, sort_keys=True) for key in report["keys"])
    else:
        lines.append("  none")
    if report["key_hash"] is not None:
        if report["winner"] is None:
            lines.append("Winning entry for %s: none" % report["key_hash"])
        else:
            lines.append("Winning entry for %s:" % report["key_hash"])
            lines.append(json.dumps(report["winner"], sort_keys=True))
    lines.append("No measurements were created; the supplied store was only read.")
    return "\n".join(lines)


def cmd_profile_store(args, os_sensor=None, out=None, err=None):
    """Print a read-only profile-store report; return 2 for missing or unreadable input."""
    import sys

    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    sensor = oslayer.detect() if os_sensor is None else os_sensor
    explanation = os_explanation(sensor.get("os") if isinstance(sensor, dict) else None)
    path = getattr(args, "store", None)
    if not path:
        print("error: profile-store needs --store PATH for a caller-supplied JSONL profile store.",
              file=err)
        print(explanation, file=err)
        return 2
    try:
        report = read_report(path, getattr(args, "key", None))
    except (OSError, ValueError) as exc:
        print("error: cannot read profile store %s: %s" % (path, exc), file=err)
        print(explanation, file=err)
        return 2
    print(render_text(report), file=out)
    print(explanation, file=out)
    return 0
