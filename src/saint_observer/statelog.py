"""The apply state directory: where it is, reading the apply log, which apply records were approved but never
verified or rolled back (apply, rollback and check all call warning_lines()), and appending one line to
apply-log.jsonl or check-log.jsonl. The only writes are those appends (O_APPEND): nothing here truncates, rewrites
or deletes a file.

The state directory is $SAINT_STATE_DIR, else $XDG_STATE_HOME/saint-inference-tuner/apply (default
~/.local/state/saint-inference-tuner/apply).
"""
import json
import os
from datetime import datetime, timezone

SCHEMA_VERSION = 1
CHECK_LOG_NAME = "check-log.jsonl"


def state_dir():
    # $SAINT_STATE_DIR wins; else $XDG_STATE_HOME/saint-inference-tuner/apply on Linux. On macOS
    # and Windows the per-OS default comes from osport (~/Library/Application Support/saint and
    # %APPDATA%\saint). Linux behaviour is byte-for-byte identical to before.
    p = os.environ.get("SAINT_STATE_DIR")
    if p:
        return p
    base = os.environ.get("XDG_STATE_HOME") or os.path.join(os.path.expanduser("~"), ".local", "state")
    from . import osport
    if osport.platform_name() == "linux":
        return os.path.join(base, "saint-inference-tuner", "apply")
    return osport.state_dir()


def log_path():
    return os.path.join(state_dir(), "apply-log.jsonl")


def check_log_path():
    return os.path.join(state_dir(), CHECK_LOG_NAME)


def append_jsonl(path, rec):
    """Append one JSON line to path. Opened for append only (O_APPEND): an existing file is never truncated or
    rewritten, and nothing is ever removed from it."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def record_check(adapter_name, results, exit_code):
    """Append one line to check-log.jsonl: timestamp, adapter, the per-requirement results and the exit code.
    True when written. A history that cannot be written never changes what check prints or returns."""
    rec = {"schema": SCHEMA_VERSION, "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "adapter": adapter_name, "exit_code": exit_code,
           "results": [{"requirement": r["requirement"], "passed": r["passed"], "detail": r["detail"]}
                       for r in results]}
    try:
        append_jsonl(check_log_path(), rec)
    except OSError:
        return False
    return True


def read_log():
    """The apply log as a list of dicts. A line that is not valid JSON (a write cut short) is skipped."""
    out = []
    try:
        with open(log_path(), encoding="utf-8") as f:
            for x in f:
                if not x.strip():
                    continue
                try:
                    rec = json.loads(x)
                except ValueError:
                    continue
                if isinstance(rec, dict):
                    out.append(rec)
    except FileNotFoundError:
        pass
    return out


def unfinished():
    """[(apply id, [events so far])] for every id that was approved and has neither 'verified' nor 'rolled_back'."""
    events = {}
    for e in read_log():
        events.setdefault(e.get("id"), []).append(e.get("event"))
    return [(i, ev) for i, ev in events.items() if i and "approved" in ev and "verified" not in ev
            and "rolled_back" not in ev]


def warning_lines():
    """One warning per unfinished apply record, or [] (also when the state directory cannot be read)."""
    try:
        recs = unfinished()
    except OSError:
        return []
    return [f"WARNING: saint-tuner apply record {i} was approved ({', '.join(str(x) for x in ev)}) but never verified "
            f"or rolled back. If no apply is running, the engine may still be using the change. Check it, then run: "
            f"saint-tuner rollback --id {i}" for i, ev in recs]
