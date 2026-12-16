"""Never-delete archive rotation for llama-server logs.

Policy (2026-12-07): never delete. Compress rotated logs and archive them to a configured
archive target. Verify the archive copy's checksum before removing the local file, and treat
that as a move, never a delete. If the archive target is not mounted, hold rotated logs locally
and retry at the next rotation; if local logs grow past 512 MiB, alert instead of deleting
anything.

What this rotates: ONLY the `.prev` files that `bin/archive-qwen4-log.sh` renames away from the
live log before each llama-server start. The live log (llama-server opens it with fopen("w"))
is never opened, renamed or removed by this tool.

Per rotated file:
  1. gzip to `<name>.prev.gz` next to it (new file, never overwrites; the `.prev` is kept).
  2. For each configured archive dir, in order: skip it unless it is reachable (exists, and is a
     mount point or inside one, unless the mount check is disabled). Copy the .gz to a
     `<name>.partial` there, fsync, sha256-compare with the local .gz, then rename to the final
     name (never over an existing different file).
  3. Only if the sha256 of the archive copy equals the local .gz: the local .gz and the local
     `.prev` are the "moved" copies. They are removed ONLY with --remove-verified, which is off
     by default. Without it they stay, and the report says "verified, kept locally".
  4. No reachable target: hold everything locally, retry next run.
  5. Local logs (live log + held .prev + held .gz) above the threshold (default 512 MiB):
     print an ALERT line, run the optional alert hook, exit 3. Nothing is deleted.
Manual start only. No timer or service is installed.
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys

from . import oslayer

DEFAULT_THRESHOLD_MIB = 512
PREV_RE = re.compile(r"\.prev$")
GZ_RE = re.compile(r"\.prev\.gz$")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_mounted_target(path):
    """True if `path` exists and is a mount point or lies inside one (an ancestor other than /)."""
    p = os.path.abspath(path)
    if not os.path.isdir(p):
        return False
    while True:
        if os.path.ismount(p) and p != "/":
            return True
        parent = os.path.dirname(p)
        if parent == p:
            return False
        p = parent


def target_reachable(path, require_mount=True):
    if not path or not os.path.isdir(path) or not os.access(path, os.W_OK):
        return False
    return is_mounted_target(path) if require_mount else True


def list_rotated(log_dir):
    try:
        names = sorted(os.listdir(log_dir))
    except OSError:
        return []
    return [os.path.join(log_dir, n) for n in names if PREV_RE.search(n) and os.path.isfile(os.path.join(log_dir, n))]


def gz_for(prev):
    return prev + ".gz"


def make_gz(prev, dry_run, out):
    """Create `<prev>.gz` if missing. Returns path or None on failure. Never overwrites."""
    gz = gz_for(prev)
    if os.path.exists(gz):
        return gz
    if dry_run:
        out.append("would gzip %s -> %s" % (prev, gz)); return None
    tmp = gz + ".partial"
    n = 0
    while os.path.exists(tmp):
        n += 1; tmp = "%s.%d.partial" % (gz, n)
    with open(prev, "rb") as src, gzip.open(tmp, "xb") as dst:      # "xb": never truncates an existing file
        shutil.copyfileobj(src, dst, 1 << 20)
    try:
        os.link(tmp, gz)          # fails if gz appeared meanwhile: never overwrite
    except FileExistsError:
        pass
    return gz if os.path.exists(gz) else None


def copy_verified(local_gz, target_dir, dry_run, out):
    """Copy local_gz into target_dir, sha256-verify. Returns (ok, archive_path, reason)."""
    final = os.path.join(target_dir, os.path.basename(local_gz))
    lsum = sha256(local_gz)
    if os.path.exists(final):
        if sha256(final) == lsum:
            return True, final, "already archived, checksum matches"
        return False, final, "archive name exists with a DIFFERENT checksum; not overwritten"
    if dry_run:
        out.append("would copy %s -> %s" % (local_gz, final))
        return False, final, "dry-run"
    part = final + ".partial"
    n = 0
    while os.path.exists(part):
        n += 1; part = "%s.%d.partial" % (final, n)
    with open(local_gz, "rb") as src, open(part, "xb") as dst:      # "xb": never truncates an existing file
        shutil.copyfileobj(src, dst, 1 << 20); dst.flush(); os.fsync(dst.fileno())
    if sha256(part) != lsum:
        return False, part, "checksum mismatch on archive copy; local file kept"
    try:
        os.link(part, final)      # atomic no-overwrite
    except FileExistsError:
        return (sha256(final) == lsum), final, "archive appeared concurrently"
    return sha256(final) == lsum, final, "copied and verified"


def local_log_bytes(log_dir, live_name):
    total = 0
    try:
        names = os.listdir(log_dir)
    except OSError:
        return 0
    for n in names:
        p = os.path.join(log_dir, n)
        if os.path.isfile(p) and (n == live_name or PREV_RE.search(n) or GZ_RE.search(n)):
            total += os.path.getsize(p)
    return total


def run_rotation(log_dir, live_name="qwen4.llama.log", archive_dirs=(), require_mount=True,
                 remove_verified=False, threshold_mib=DEFAULT_THRESHOLD_MIB, dry_run=False,
                 alert_hook=None):
    out, results = [], []
    reachable = [d for d in archive_dirs if target_reachable(d, require_mount)]
    for d in archive_dirs:
        out.append("archive target %s: %s" % (d, "reachable" if d in reachable else "NOT reachable (held locally)"))
    for prev in list_rotated(log_dir):
        rec = {"prev": prev, "status": "held"}
        gz = make_gz(prev, dry_run, out)
        rec["gz"] = gz
        if gz is None:
            rec["status"] = "dry-run" if dry_run else "gzip-failed"; results.append(rec); continue
        for d in reachable:
            ok, apath, why = copy_verified(gz, d, dry_run, out)
            if ok:
                rec.update(status="verified-kept-locally", archive=apath, reason=why)
                if remove_verified and not dry_run:
                    # the only removals in this tool, and only after the sha256 check above
                    if sha256(apath) == sha256(gz):
                        os.remove(gz)
                        os.remove(prev)
                        rec["status"] = "moved-to-archive"
                break
            rec.update(reason=why)
        results.append(rec)
    held = local_log_bytes(log_dir, live_name)
    alert = held > threshold_mib * 1024 * 1024
    if alert:
        msg = "ALERT: local logs are %.1f MiB, above the %d MiB threshold; holding them, nothing deleted" % (held / 2**20, threshold_mib)
        out.append(msg)
        if alert_hook and not dry_run:
            try:
                subprocess.run(shlex.split(alert_hook), timeout=30, check=False,
                               env=dict(os.environ, SAINT_ALERT_MESSAGE=msg))
            except Exception as e:
                out.append("alert hook failed: %r" % e)
    return {"results": results, "messages": out, "local_log_bytes": held, "alert": alert,
            "reachable_targets": reachable}


def load_local_config(path):
    """Optional local config (INI). Section [rotate-logs]; keys:
      remove_verified = true|false      (default false: keep both copies)
      archive_dirs    = dir[:dir...]    (colon-separated)
      threshold_mib   = number
      alert_hook      = command
      log_dir         = dir
      require_mount   = true|false
    A missing file is an error only if the user named it explicitly (see main)."""
    import configparser
    cp = configparser.ConfigParser()
    cp.read(path)
    sec = cp["rotate-logs"] if cp.has_section("rotate-logs") else {}
    out = {}
    if "remove_verified" in sec: out["remove_verified"] = cp.getboolean("rotate-logs", "remove_verified")
    if "require_mount" in sec: out["require_mount"] = cp.getboolean("rotate-logs", "require_mount")
    if "archive_dirs" in sec: out["archive_dirs"] = [d for d in sec["archive_dirs"].split(":") if d]
    if "threshold_mib" in sec: out["threshold_mib"] = float(sec["threshold_mib"])
    if "alert_hook" in sec: out["alert_hook"] = sec["alert_hook"]
    if "log_dir" in sec: out["log_dir"] = os.path.expanduser(sec["log_dir"])
    return out


ROTATE_EXAMPLES = """examples:
  saint-tuner rotate-logs --dry-run
  saint-tuner rotate-logs --archive-dir /mnt/archive --json
"""


def add_rotate_arguments(ap):
    """Add the rotate-logs options to a parser (used by main and by the top-level CLI)."""
    ap.add_argument("--log-dir", default=os.environ.get("SAINT_LOG_DIR", os.path.join(os.path.expanduser("~"), "models/qwen4/logs")),
                    help="directory holding the live log and the .prev files (default: $SAINT_LOG_DIR or $HOME/models/qwen4/logs)")
    ap.add_argument("--live-name", default="qwen4.llama.log",
                    help="live log filename, counted in the threshold total and never modified (default: %(default)s)")
    ap.add_argument("--archive-dir", action="append", default=None,
                    help="archive directory; repeat for fallbacks, or set SAINT_ARCHIVE_DIRS (colon-separated)")
    ap.add_argument("--no-mount-check", action="store_true", help="treat any existing writable dir as reachable")
    ap.add_argument("--remove-verified", action="store_true",
                    help="after the sha256 check passes, remove the local .gz and .prev (a verified move). Off by default.")
    ap.add_argument("--threshold-mib", type=float, default=float(os.environ.get("SAINT_LOCAL_LOG_ALERT_MIB", DEFAULT_THRESHOLD_MIB)),
                    help="alert threshold for total local log size in MiB (default: $SAINT_LOCAL_LOG_ALERT_MIB or 512)")
    ap.add_argument("--alert-hook", default=os.environ.get("SAINT_ALERT_HOOK"),
                    help="command run when the threshold is exceeded; gets the message in SAINT_ALERT_MESSAGE (default: $SAINT_ALERT_HOOK or none)")
    ap.add_argument("--config", default=os.environ.get("SAINT_ROTATE_CONFIG"),
                    help="optional local INI config (section [rotate-logs]); default $XDG_CONFIG_HOME/saint-inference-tuner/rotate-logs.conf if it exists")
    ap.add_argument("--dry-run", action="store_true", help="print what would happen; changes nothing")
    ap.add_argument("--json", action="store_true", help="print the full result as JSON instead of text lines")


def build_parser(prog="saint-tuner rotate-logs"):
    ap = argparse.ArgumentParser(prog=prog, description=__doc__, epilog=ROTATE_EXAMPLES,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_rotate_arguments(ap)
    return ap


def os_explanation(sensor):
    """Explain how log paths, mount checks and rotation differ across operating systems."""
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown"}
    lines = ["OS notes for rotate-logs: " + oslayer.detected_os_phrase(sensor)]
    if sensor.get("os") == "unknown":
        lines[0] = "OS notes for rotate-logs: OS detected: unknown. " + oslayer.UNKNOWN_PHRASE
    lines.extend((
        "  Linux: The default log path is ~/models/qwen4/logs. Paths use POSIX syntax and normal file permissions. "
        "With mount checks on, an archive target must be on or inside a mounted filesystem.",
        "  Windows: Paths use drive letters and access is controlled by ACL permissions. The archive mount check "
        "still needs an existing writable mounted target. Colon-separated archive lists conflict with drive-letter "
        "colons, so pass --archive-dir separately for each target.",
        "  macOS: Paths use POSIX syntax and permissions, and privacy controls can block access. The archive target "
        "must also exist, be writable, and satisfy the mount check.",
        "  Rotation compresses only .prev files and verifies archive copies by checksum. The live log is untouched "
        "and local copies stay by default. Rotation may hold files or fail if paths are missing or inaccessible, "
        "an archive is not mounted or writable, an archive name has different contents, or compression or copying "
        "fails. --no-mount-check accepts any existing writable archive directory.",
        "  Windows and macOS notes are simulated only, not tested on a real machine.",
    ))
    return "\n".join(lines)


def main(argv=None, parser=None, parsed=None):
    """Run rotate-logs. parser/parsed let the top-level CLI reuse its own subparser."""
    ap = parser or build_parser()
    a = parsed if parsed is not None else ap.parse_args(argv)
    # precedence: command line > environment > local config file > built-in default.
    # Compare with a bare parse of the same parser to learn which options were typed.
    bare = ap.parse_args([])
    typed = {k for k in vars(a) if k in vars(bare) and getattr(a, k) != getattr(bare, k)}
    cfg = {}
    cfg_path = a.config or os.path.join(os.environ.get("XDG_CONFIG_HOME", os.path.join(os.path.expanduser("~"), ".config")), "saint-inference-tuner", "rotate-logs.conf")
    if a.config and not os.path.exists(a.config):
        print(os_explanation(oslayer.detect()), file=sys.stderr)
        sys._saint_usage_notes_printed = True
        ap.error("config file not found: %s" % a.config)
    if os.path.exists(cfg_path):
        cfg = load_local_config(cfg_path)
    env_true = lambda k: os.environ.get(k, "").strip().lower() in ("1", "true", "yes", "on")
    remove_verified = a.remove_verified or (env_true("SAINT_REMOVE_VERIFIED") if "SAINT_REMOVE_VERIFIED" in os.environ else cfg.get("remove_verified", False))
    log_dir = a.log_dir if ("log_dir" in typed or "SAINT_LOG_DIR" in os.environ) else cfg.get("log_dir", a.log_dir)
    if a.archive_dir is not None:
        dirs = a.archive_dir
    elif os.environ.get("SAINT_ARCHIVE_DIRS"):
        dirs = [d for d in os.environ["SAINT_ARCHIVE_DIRS"].split(":") if d]
    else:
        dirs = cfg.get("archive_dirs", [])
    require_mount = (not a.no_mount_check) and cfg.get("require_mount", True)
    threshold = a.threshold_mib if ("threshold_mib" in typed or "SAINT_LOCAL_LOG_ALERT_MIB" in os.environ) else cfg.get("threshold_mib", a.threshold_mib)
    hook = a.alert_hook if ("alert_hook" in typed or "SAINT_ALERT_HOOK" in os.environ) else cfg.get("alert_hook", a.alert_hook)
    os_notes = os_explanation(oslayer.detect())
    res = run_rotation(log_dir, a.live_name, dirs, require_mount, remove_verified,
                       threshold, a.dry_run, hook)
    res["os_explanation"] = os_notes
    if a.json:
        print(json.dumps(res, indent=1))
    else:
        print(os_notes)
        for m in res["messages"]: print(m)
        for r in res["results"]: print("%-24s %s" % (r["status"], r["prev"]))
        print("local logs: %.1f MiB (threshold %g MiB)" % (res["local_log_bytes"] / 2**20, a.threshold_mib))
    return 3 if res["alert"] else 0
