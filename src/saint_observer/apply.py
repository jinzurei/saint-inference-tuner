"""saint-tuner apply and saint-tuner rollback: the one approval-gated change in v0.2.0.

Saint changes no engine setting without your explicit approval each time; every change is logged and reversible.

The change class is exactly one setting: LLAMA_MOE_CACHE_DIRECT_IO=1 in the engine's environment, the setting the
crossover evidence measured (evidence/crossover). Nothing else is applied or recommended. The MoE expert cache size
is never changed: apply requires the expert cache to be configured already (the engine logs its direct I/O line
only when it is).

apply, in order:
  1. Refused (exit 6, nothing written, no request sent) unless the adapter config file says "apply = enabled",
     there is an interactive terminal (/dev/tty), health answers 200, the unit exists (and is active when
     apply_restart = saint) and no slot is busy.
  2. Eligibility, from the engine's own log line "N GiB of mmap'd host experts, M GiB of memory available,
     direct I/O on|off": no such line (expert cache not configured), direct I/O already on, or a ratio N/M under
     1.40 (the lowest logged ratio in figures/data/crossover.csv) prints "no change proposed" and exits 0.
  3. The exact diff, read back on /dev/tty with "Apply? [y/N]". Anything but the single character y exits 2 with
     nothing written and no inference request sent. Input typed before the prompt starts being drawn is discarded.
     Any systemd precedence that could override the setting (an EnvironmentFile, a later-sorting drop-in, the
     variable in ExecStart or Environment=) is warned about in the same prompt.
  4. Baseline, only after y: the fixed greedy prompt twice. The two token hashes must be equal, else refused
     (exit 6, nothing written).
  5. Under a lock on the state directory (a second apply or rollback refuses): first the file system of the
     drop-in directory must prove that it can rename without overwriting (fresh probe files that do not end in
     .conf, so systemd ignores them; libc having renameat2 proves nothing about NFS or CIFS); if it cannot, refuse
     with no setting changed. Then the rollback file, then the apply log line, then the drop-in goes live by a
     rename of the staged file (a prior same-named file is renamed aside first, never over another file).
     Restart: Saint runs daemon-reload and restart (apply_restart = saint), or prints the command and waits for
     you (user, process).
  6. Quality gate: health (the health requirement of saint-tuner check), the log line must read
     "direct I/O on (LLAMA_MOE_CACHE_DIRECT_IO)", the prompt twice, both hashes equal to the baseline.
  7. Any failure, and any interrupt (Ctrl-C, SIGTERM, SIGHUP) after the first write: a loud report, automatic
     rollback, exit 5 (an interrupt exits 128 plus the signal number after the rollback ran).
  Every apply, rollback and check warns about an apply record that was approved but never verified or rolled back.

Nothing is ever deleted. rollback renames the drop-in aside to a dated name, which systemd ignores, and rewrites any
prior same-named drop-in from the rollback file. Only the observer's skip list forbids /completion; apply is the only
code that sends an inference request (the fixed gate prompt, only after an explicit y), and it keeps only hashes.
"""
import contextlib
import ctypes
import difflib
import errno
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

try:
    import fcntl
except ImportError:             # Windows: apply_portable uses osport.FileLock and the console instead
    fcntl = None
try:
    import termios
except ImportError:
    termios = None

from . import adapters, check, observer
from .gate_prompt import GATE_PROMPT
from .statelog import append_jsonl, log_path, read_log, state_dir, warning_lines

CHANGE_VAR = "LLAMA_MOE_CACHE_DIRECT_IO"
CHANGE_VALUE = "1"
DROPIN_NAME = "saint-direct-io.conf"
MIN_RATIO = 1.40              # lowest logged_ratio in figures/data/crossover.csv; no extrapolation below it
MAX_MEASURED_RATIO = 3.86     # highest logged_ratio in the same file (shown in the prompt)
GATE_PATH = "/completion"
# The request settings of the crossover bundle (tool/xover.py): greedy, fixed seed, no prompt cache, token ids back.
GATE_BODY = {"n_predict": 64, "temperature": 0, "top_k": 1, "seed": 1234, "cache_prompt": False,
             "ignore_eos": True, "return_tokens": True}
RESTART_MODES = ("user", "saint", "process")
SYSTEMCTL_VERBS = ("show", "daemon-reload", "restart")
PRECEDENCE_PROPS = "Environment,EnvironmentFiles,UnsetEnvironment,DropInPaths,ExecStart"
SCHEMA_VERSION = 1
EXIT_OK, EXIT_DECLINED, EXIT_FAILED, EXIT_REFUSED = 0, 2, 5, 6
EXIT_INTERRUPTED = 130        # Ctrl-C; a signal exits 128 plus its number
DEFAULT_TIMEOUT = 300.0       # health wait after a restart, seconds (matches the engines' TimeoutStartSec)
LOG_LINE = re.compile(r"([\d.]+) GiB of mmap'd host experts, ([\d.]+) GiB of memory available, direct I/O (on|off)"
                      r"( \(LLAMA_MOE_CACHE_DIRECT_IO\))?")
UNIT_NAME = re.compile(r"^[A-Za-z0-9:_.@\-]+\.service$")
NO_CHANGE = "no change proposed"
LOCK_NAME = "apply.lock"

APPLY_EXAMPLES = """examples:
  saint-tuner apply --adapter-config ~/.config/saint-inference-tuner/adapter.conf
  saint-tuner apply --adapter-config my-server.conf --timeout 600
"""

ROLLBACK_EXAMPLES = """examples:
  saint-tuner rollback --adapter-config ~/.config/saint-inference-tuner/adapter.conf
  saint-tuner rollback --id 20261209T121500Z-qwen4.service
"""


class Refused(Exception):
    """A precondition is not met; no setting was changed. note is the sentence printed after the reason."""
    def __init__(self, message, note="Nothing was written."):
        super().__init__(message)
        self.note = note


STALE_NOTE = "No setting was changed (at most the empty lock file apply.lock was created)."


class GateFailed(Exception):
    """The change did not verify; it is rolled back."""


# ---------------- paths and names ----------------
def utc_stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def utc_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def systemd_user_dir():
    """The systemd user unit directory: $XDG_CONFIG_HOME/systemd/user (default ~/.config/systemd/user)."""
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "systemd", "user")


def dropin_path(unit):
    return os.path.join(systemd_user_dir(), unit + ".d", DROPIN_NAME)


def dropin_text(apply_id):
    return (f"# Written by saint-tuner apply, id {apply_id}. Undo with: saint-tuner rollback\n"
            f"[Service]\nEnvironment={CHANGE_VAR}={CHANGE_VALUE}\n")


def unused_name(path):
    """path, or path-1, path-2, ... : the first name that does not exist. Renames never land on an existing file."""
    if not os.path.lexists(path):
        return path
    n = 1
    while os.path.lexists(f"{path}-{n}"):
        n += 1
    return f"{path}-{n}"


def write_new(path, text, mode=0o644):
    """Create path exclusively (fails if it exists), write, fsync. Never truncates or replaces a file."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


_RENAME_NOREPLACE = 1
_AT_FDCWD = -100


def _load_renameat2():
    if not sys.platform.startswith("linux"):
        return None
    try:
        fn = ctypes.CDLL(None, use_errno=True).renameat2
    except (OSError, AttributeError):
        return None
    fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    fn.restype = ctypes.c_int
    return fn


_RENAMEAT2 = _load_renameat2()


def no_replace_available():
    """True when renameat2 with RENAME_NOREPLACE exists on this system. Probed with two paths that do not exist,
    so nothing is touched: ENOENT means the call is there, ENOSYS means it is not. This says only that libc has the
    call; whether the file system of the drop-in directory honours it is proven by prove_noreplace."""
    if _RENAMEAT2 is None:
        return False
    rc = _RENAMEAT2(_AT_FDCWD, b"/nonexistent-saint-probe-a", _AT_FDCWD, b"/nonexistent-saint-probe-b",
                    _RENAME_NOREPLACE)
    return not (rc != 0 and ctypes.get_errno() == errno.ENOSYS)


def rename_noreplace(src, dst):
    """Rename src to dst, atomically refusing (FileExistsError) when dst exists, however it got there. Never falls
    back to a rename that could overwrite: when renameat2 is unavailable it raises OSError."""
    if _RENAMEAT2 is None:
        raise OSError(errno.ENOSYS, "renameat2 with RENAME_NOREPLACE is unavailable, refusing to rename", src)
    if _RENAMEAT2(_AT_FDCWD, os.fsencode(src), _AT_FDCWD, os.fsencode(dst), _RENAME_NOREPLACE) == 0:
        return
    e = ctypes.get_errno()
    if e == errno.EEXIST:
        raise FileExistsError(e, "refusing to overwrite", dst)
    if e in (errno.ENOSYS, errno.EINVAL):
        raise OSError(e, "this file system cannot rename without overwriting (RENAME_NOREPLACE), refusing to rename",
                      src)
    raise OSError(e, os.strerror(e), src)


def move_aside(path, base):
    """Rename path to base, or base-1, base-2, ...: the first name nobody holds. Never overwrites."""
    for n in range(1000):
        name = base if n == 0 else f"{base}-{n}"
        try:
            rename_noreplace(path, name)
            return name
        except FileExistsError:
            continue
    raise OSError(errno.EEXIST, "no free name to rename aside to", base)


class Unproven(OSError):
    """A directory's file system did not prove that it can rename without overwriting. leftovers: the inert probe
    files that were created (none of them ends in .conf)."""
    def __init__(self, message, leftovers):
        super().__init__(message)
        self.leftovers = leftovers


def _probe_names(directory, tag):
    return [os.path.join(directory, f"{DROPIN_NAME}.{kind}-{tag}") for kind in ("staged", "spare", "ready")]


def prove_noreplace(directory, tag, text=""):
    """Prove, on the file system that holds directory, that a rename without overwriting works, before anything
    live depends on it (libc having renameat2 says nothing about NFS or CIFS, which can answer EINVAL). Three fresh
    files are made with O_EXCL, none ending in .conf, so systemd ignores them: staged (holds text), spare (empty)
    and ready. Renaming staged onto the existing spare must be refused with EEXIST (the flag is honoured), then
    staged must rename to ready (a no-overwrite rename works here). Returns (ready, spare): the caller renames
    ready onto its target; spare stays, empty and inert. Raises Unproven on any other outcome, naming the files
    left behind. Nothing is deleted."""
    n = 0
    names = _probe_names(directory, tag)
    while any(os.path.lexists(p) for p in names):
        n += 1
        names = _probe_names(directory, f"{tag}-{n}")
    staged, spare, ready = names
    try:
        write_new(staged, text)
        write_new(spare, "")
        try:
            rename_noreplace(staged, spare)
        except FileExistsError:
            pass
        else:
            raise OSError("this file system renamed a file over an existing one although RENAME_NOREPLACE was set")
        rename_noreplace(staged, ready)
    except OSError as e:
        raise Unproven(str(e), [p for p in names if os.path.lexists(p)]) from e
    return ready, spare


class StateLock:
    """An exclusive, non-blocking flock on apply.lock in the state directory, held while apply or rollback writes.
    A second run refuses instead of waiting. The lock file stays (it is empty and is never deleted)."""
    def __enter__(self):
        if fcntl is None:
            raise Refused("this platform has no flock, so Saint cannot guard against a second run")
        os.makedirs(state_dir(), exist_ok=True)
        self.fd = os.open(os.path.join(state_dir(), LOCK_NAME), os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(self.fd)
            raise Refused("another saint-tuner apply or rollback is running (lock: "
                          f"{os.path.join(state_dir(), LOCK_NAME)})") from None
        return self

    def __exit__(self, *exc):
        os.close(self.fd)           # closing releases the lock
        return False


class SignalExit(BaseException):
    """SIGHUP or SIGTERM during apply or rollback, raised as an exception so the change is rolled back."""
    def __init__(self, signum):
        super().__init__(signum)
        self.signum = signum
        self.name = signal.Signals(signum).name


def by_hand_aside_name(rec, path):
    """A fresh name for the applied drop-in when a person moves it aside by hand: <path>.rolled-back-by-hand-<UTC>-<apply id>,
    or that name with -1, -2, ... when it is taken. Never a fixed name, so a second by-hand undo does not find the
    name held by the first and stop at mv -n. Nothing is created here."""
    stamp = utc_stamp()
    rid = rec.get("id")
    base = f"{path}.rolled-back-by-hand-{stamp}" + (f"-{rid}" if rid else "")
    return unused_name(base)


def by_hand_steps(rec, path, restart_hint, current_in_place=True):
    """The commands a person runs to undo an applied change when rollback cannot rename files itself. Every mv is
    mv -n, so it never overwrites. When a prior drop-in existed it was renamed to prior.moved_to
    (<path>.replaced-<UTC>) at apply, and putting it back is a second step. current_in_place is False when the
    applied drop-in was already renamed aside, so only the prior drop-in has to come back."""
    prior = rec.get("prior") or {}
    steps = []
    if current_in_place:
        steps.append(f"mv -n {shlex.quote(path)} {shlex.quote(by_hand_aside_name(rec, path))}")
    if prior.get("existed") and prior.get("moved_to"):
        steps.append(f"mv -n {shlex.quote(prior['moved_to'])} {shlex.quote(path)}")
    if len(steps) > 1:
        text = "; ".join(f"({i}) {s}" for i, s in enumerate(steps, 1))
    else:
        text = steps[0] if steps else "no file step is needed"
    return f"To undo it by hand: {text}, then run: {restart_hint}"


def inert_left(paths):
    """The probe files among paths that still exist (none ends in .conf)."""
    return [p for p in paths if p and os.path.lexists(p)]


class Signals:
    """While active, SIGHUP and SIGTERM raise SignalExit and SIGINT raises KeyboardInterrupt; the old handlers come
    back on exit. Inside holding() all three are only remembered, and the first one is raised when it ends."""
    NAMES = ("SIGHUP", "SIGTERM", "SIGINT")

    def __init__(self):
        self.old = {}
        self.hold = False
        self.pending = None

    def _handler(self, signum, frame):
        if self.hold:
            self.pending = self.pending or signum
            return
        self._raise(signum)

    @staticmethod
    def _raise(signum):
        if signum == signal.SIGINT:
            raise KeyboardInterrupt
        raise SignalExit(signum)

    def __enter__(self):
        if threading.current_thread() is threading.main_thread():
            for name in self.NAMES:
                sig = getattr(signal, name, None)
                if sig is not None:
                    self.old[sig] = signal.signal(sig, self._handler)
        return self

    def __exit__(self, *exc):
        for sig, handler in self.old.items():
            signal.signal(sig, handler if handler is not None else signal.SIG_DFL)
        self.old = {}
        return False

    @contextlib.contextmanager
    def holding(self):
        prev, self.hold = self.hold, True
        try:
            yield
        finally:
            self.hold = prev
        if not prev and self.pending is not None:
            n, self.pending = self.pending, None
            self._raise(n)


def append_log(event, apply_id, **fields):
    """One line in apply-log.jsonl, append only."""
    rec = {"schema": SCHEMA_VERSION, "ts": utc_iso(), "id": apply_id, "event": event}
    rec.update(fields)
    append_jsonl(log_path(), rec)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest() if text is not None else None


# ---------------- the terminal ----------------
TERMINAL_ERRORS = (OSError, ValueError) + ((termios.error,) if termios else ())


def flush_pending_input(fd):
    """Discard input typed but not yet read on the terminal fd (tcflush TCIFLUSH)."""
    if termios is None:
        raise OSError(errno.ENOSYS, "no termios, cannot discard typed-ahead input")
    termios.tcflush(fd, termios.TCIFLUSH)


class Tty:
    """The controlling terminal. apply and rollback read their answers only from /dev/tty, never from stdin, a
    flag, an environment variable or a config file: piped input cannot answer; a program driving a terminal could."""
    PATH = "/dev/tty"

    def __init__(self):
        with open(self.PATH, "r", encoding="utf-8"):     # OSError when there is no controlling terminal
            pass

    def ask(self, text):
        # Separate handles: a terminal is not seekable, so one "r+" text handle cannot be opened on it.
        # Order: discard pending input first, then draw the prompt (the whole text, the diff included), then read.
        # Input typed before the prompt starts being drawn is discarded; anything typed after it appears is kept. With
        # the flush after the prompt, a fast answer typed right after the prompt appeared could be thrown away.
        try:
            from . import oslayer, osport
            platform = osport.platform_name()
            supported = platform in ("linux", "windows", "macos")
            sensor = {"os": platform, "features": {
                "systemd_dropin_settings": platform == "linux" if supported else "unknown",
                "typed_ahead_clear": platform in ("linux", "macos") if supported else "unknown"}}
            text = "\n".join(oslayer.engine_notes(
                sensor, ("systemd_dropin_settings", "typed_ahead_clear"))) + "\n" + text
            with open(self.PATH, "r", encoding="utf-8") as inp:
                flush_pending_input(inp.fileno())      # input typed before the prompt starts being drawn is not an answer
                with open(self.PATH, "w", encoding="utf-8") as out:
                    out.write(text)
                    out.flush()
                line = inp.readline()
        except TERMINAL_ERRORS:                        # the terminal is gone or cannot be flushed: not an answer
            return None
        return None if line == "" else line

    def wait(self, text):
        return self.ask(text)


def approved(answer):
    """Only the exact answer y (one trailing newline allowed). Y, ' y', 'yes' and EOF are not approval."""
    if answer is None:
        return False
    answer = answer.removesuffix("\n")
    return answer == "y"


# ---------------- systemctl (allowlisted) ----------------
def _subprocess_run(argv, timeout):
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError) as e:
        return 127, "", str(e)
    return p.returncode, p.stdout, p.stderr


def assert_allowed(argv, unit):
    """The only commands apply and rollback may run: systemctl --user show|daemon-reload|restart, on one unit."""
    ok = (len(argv) >= 3 and argv[0] == "systemctl" and argv[1] == "--user" and argv[2] in SYSTEMCTL_VERBS)
    if ok and argv[2] == "daemon-reload":
        ok = len(argv) == 3
    elif ok and argv[2] == "restart":
        ok = argv[3:] == [unit]
    elif ok and argv[2] == "show":
        ok = argv[-1] == unit and all(a == "-p" or re.match(r"^[A-Za-z]+(,[A-Za-z]+)*$", a) for a in argv[3:-1])
    if not ok:
        raise RuntimeError(f"refusing to run a command outside the allowlist: {argv!r}")


class Systemctl:
    def __init__(self, unit, run=None):
        self.unit = unit
        self._run = run or _subprocess_run
        self.calls = []

    def _call(self, args, timeout):
        argv = ["systemctl", "--user"] + args
        assert_allowed(argv, self.unit)
        self.calls.append(argv)
        return self._run(argv, timeout)

    def show(self):
        rc, out, _ = self._call(["show", "-p", "LoadState", "-p", "ActiveState", self.unit], 10)
        props = dict(x.split("=", 1) for x in (out or "").splitlines() if "=" in x)
        return rc, props

    def show_precedence(self):
        rc, out, _ = self._call(["show", "-p", PRECEDENCE_PROPS, self.unit], 10)
        return rc, dict(x.split("=", 1) for x in (out or "").splitlines() if "=" in x)

    def daemon_reload(self):
        return self._call(["daemon-reload"], 60)[0]

    def restart(self, timeout):
        return self._call(["restart", self.unit], timeout + 30)[0]


# ---------------- engine reads ----------------
def gate_hash(backend, timeout=600.0):
    """POST the fixed gate prompt once and return sha256(json.dumps(token ids)), as the bundle's tok_sha. The
    generated text is never kept or written; only the hash leaves this function."""
    body = dict(GATE_BODY, prompt=GATE_PROMPT)
    req = urllib.request.Request(backend + GATE_PATH, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read().decode("utf-8", "replace"))
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise GateFailed(f"the gate request failed ({e})") from None
    toks = d.get("tokens") if isinstance(d, dict) else None
    if not isinstance(toks, list) or not toks:
        raise GateFailed("the server returned no token ids, so its output cannot be compared")
    return hashlib.sha256(json.dumps(toks).encode()).hexdigest()


def gate_twice(backend):
    a, b = gate_hash(backend), gate_hash(backend)
    return a, b


def health_ok(ad):
    return check.check_health(ad.backend, ad, None)["passed"]


def wait_health(ad, timeout, sleep=time.sleep, clock=time.monotonic):
    end = clock() + timeout
    while True:
        if health_ok(ad):
            return True
        if clock() >= end:
            return False
        sleep(1.0)


def slots_idle(ad):
    code, sl = observer.http_get(ad.backend, ad.slots_path, 3.0, adapter=ad)
    if code != 200 or not isinstance(sl, list):
        return None
    return not any(isinstance(x, dict) and x.get("is_processing") for x in sl)


def parse_log_line(text):
    """The last direct I/O line in text, as {mapped_gib, avail_gib, ratio, direct_io, forced}, or None."""
    last = None
    for line in text.splitlines():
        m = LOG_LINE.search(line)
        if m:
            last = m
    if last is None:
        return None
    mapped, avail = float(last.group(1)), float(last.group(2))
    return {"mapped_gib": mapped, "avail_gib": avail, "ratio": round(mapped / avail, 2) if avail > 0 else None,
            "direct_io": last.group(3), "forced": bool(last.group(4))}


def read_engine_log(ad, unit, since=None):
    """Text of the adapter's log source (read-only): the whole log file, or the unit's journal (since an epoch
    time, else its last 100000 lines). None when unreadable."""
    kind, where = adapters.resolve_log_source(ad, unit=unit, default_file=observer.LOG_FILE)
    if kind == "journal":
        txt = adapters.read_journal(where, lines=100000, since=since)
        if txt is None:
            return None
        return "\n".join(adapters.strip_journal_prefix(x)[1] for x in txt.splitlines())
    try:
        with open(where, encoding="utf-8", errors="replace") as f:
            return "".join(x for x in f if "GiB of mmap'd host experts" in x)
    except OSError:
        return None


# ---------------- records ----------------
def _record_order(rec):
    """Oldest first: creation time, then the -N suffix that apply_id gets when two applies share a second."""
    m = re.search(r"-(\d+)$", rec.get("id") or "")
    return (rec.get("created") or "", int(m.group(1)) if m else 0, rec.get("id") or "")


def rollback_records():
    """Rollback files (newest last) with their state from the apply log."""
    d = state_dir()
    try:
        names = sorted(n for n in os.listdir(d) if n.startswith("rollback-") and n.endswith(".json"))
    except FileNotFoundError:
        return []
    events = {}
    for e in read_log():
        events.setdefault(e.get("id"), []).append(e.get("event"))
    out = []
    for n in names:
        with open(os.path.join(d, n), encoding="utf-8") as f:
            rec = json.load(f)
        rec["_file"] = os.path.join(d, n)
        rec["_events"] = events.get(rec.get("id"), [])
        out.append(rec)
    out.sort(key=_record_order)
    return out


def _diff(before, after, path):
    a = [] if before is None else before.splitlines()
    b = [] if after is None else after.splitlines()
    head = [f"--- {path} ({'absent' if before is None else 'current'})", f"+++ {path} ({'absent' if after is None else 'new'})"]
    body = list(difflib.unified_diff(a, b, lineterm="", n=3))[2:]
    return "\n".join(head + body)


def read_text(path):
    """The text of path, or None when it does not exist."""
    if not os.path.lexists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return f.read()


def describe_exit(e):
    if isinstance(e, KeyboardInterrupt):
        return "interrupted (Ctrl-C)"
    if isinstance(e, SignalExit):
        return f"terminated by {e.name}"
    if isinstance(e, (GateFailed, OSError)):
        return str(e)
    return f"unexpected error: {type(e).__name__}: {e}"


def precedence_warnings(props, ours):
    """Warnings for anything in the unit that could set LLAMA_MOE_CACHE_DIRECT_IO back after the new drop-in:
    the unit's own Environment=, an EnvironmentFile (which overrides Environment=), a drop-in whose file name sorts
    after ours, a variable listed in UnsetEnvironment=, or the variable named in ExecStart (for example through
    env). props: systemctl --user show output
    as a dict. The log-line check after the restart still decides whether the setting took effect."""
    out = []
    env = props.get("Environment", "")
    try:
        items = shlex.split(env)
    except ValueError:
        items = env.split()
    for item in items:
        if item.startswith(CHANGE_VAR + "="):
            out.append(f"WARNING: the unit already sets {item} in Environment=. Which value wins depends on file order.")
    files = props.get("EnvironmentFiles", "").strip()
    if files:
        out.append(f"WARNING: the unit loads EnvironmentFile {files}. Values from an EnvironmentFile override "
                   f"Environment=, so if it sets {CHANGE_VAR} the new line will not take effect.")
    unset = props.get("UnsetEnvironment", "")
    try:
        unset_items = shlex.split(unset)
    except ValueError:
        unset_items = unset.split()
    if any(x == CHANGE_VAR or x.startswith(CHANGE_VAR + "=") for x in unset_items):
        out.append(f"WARNING: the unit lists {CHANGE_VAR} in UnsetEnvironment=, which removes it from the environment "
                   "after Environment= is applied, so the new line will not take effect.")
    mine = os.path.basename(ours)
    later = [p for p in props.get("DropInPaths", "").split() if os.path.basename(p) > mine]
    if later:
        out.append(f"WARNING: these drop-ins sort after {mine} and could override it: {', '.join(later)}.")
    if CHANGE_VAR + "=" in props.get("ExecStart", ""):
        out.append(f"WARNING: ExecStart mentions {CHANGE_VAR}=; a value set there (for example through env) "
                   "overrides the unit environment.")
    if out:
        out.append("If the setting is overridden, the check after the restart fails and Saint reverts the change.")
    return out


# ---------------- apply ----------------
class Run:
    """One apply or rollback: output streams, terminal and systemctl, injectable for fixture tests."""
    def __init__(self, ad, tty, systemctl=None, out=None, err=None, timeout=DEFAULT_TIMEOUT,
                 sleep=time.sleep, clock=time.monotonic):
        self.ad = ad
        self.tty = tty
        self.unit = ad.unit
        self.mode = ad.apply_restart
        self.sc = systemctl if systemctl is not None else Systemctl(ad.unit)
        self.out = out or sys.stdout
        self.err = err or sys.stderr
        self.timeout = timeout
        self.sleep = sleep
        self.clock = clock
        self.signals = Signals()
        self.apply_id = None
        self.probes = []                 # probe files of the go-live proof (ready, spare), for the leftover report

    def say(self, text):
        try:
            print(text, file=self.out)
        except (OSError, ValueError):        # the terminal may be gone (SIGHUP)
            pass

    def loud(self, text):
        bar = "=" * 72
        try:
            print(f"{bar}\nSAINT APPLY: {text}\n{bar}", file=self.err)
        except (OSError, ValueError):
            pass

    def warn_unfinished(self):
        for line in warning_lines():
            try:
                print(line, file=self.err)
            except (OSError, ValueError):
                pass

    def restart_hint(self):
        if self.mode == "process":
            return f"restart your engine without {CHANGE_VAR} in its environment"
        return f"systemctl --user daemon-reload && systemctl --user restart {self.unit}"

    # -- shared steps --
    def check_unit(self):
        if self.mode == "process":
            return
        if not UNIT_NAME.match(self.unit or ""):
            raise Refused(f"unit name {self.unit!r} is not a plain systemd service name")
        rc, props = self.sc.show()
        if rc != 0 or props.get("LoadState") != "loaded":
            raise Refused(f"systemd user unit {self.unit} is not loaded (systemctl --user show {self.unit})")
        if self.mode == "saint" and props.get("ActiveState") != "active":
            raise Refused(f"{self.unit} is not active; Saint restarts only a running engine and never starts one")

    def precedence_notes(self):
        if self.mode == "process":
            return []
        rc, props = self.sc.show_precedence()
        if rc != 0 or not props:
            return [("NOTE: could not read the unit's environment precedence (systemctl --user show); the check "
                     "after the restart still decides whether the setting took effect.")]
        return precedence_warnings(props, dropin_path(self.unit))

    def restart_step(self, wanted):
        """Make the engine pick up the current drop-in state. wanted: 'with' or 'without' the setting."""
        if self.mode == "saint":
            self.say(f"Running: systemctl --user daemon-reload && systemctl --user restart {self.unit}")
            if self.sc.daemon_reload() != 0:
                raise GateFailed("systemctl --user daemon-reload failed")
            if self.sc.restart(self.timeout) != 0:
                raise GateFailed(f"systemctl --user restart {self.unit} failed")
            return
        if self.mode == "user":
            self.say(f"Now run:  systemctl --user daemon-reload && systemctl --user restart {self.unit}")
        else:
            prefix = f"{CHANGE_VAR}={CHANGE_VALUE} " if wanted == "with" else f"env -u {CHANGE_VAR} "
            self.say(f"Now restart your engine {wanted} the setting, for example:  {prefix}<your usual command>")
        ans = self.tty.wait("Press Enter when the engine has restarted (type abort to stop): ")
        if ans is None or ans.strip().lower() == "abort":
            raise GateFailed("the restart was not confirmed")

    def verify(self, baseline, since):
        """The quality gate. Its verdict, pass or fail, is appended to the apply log as a 'gate' event."""
        try:
            line, a, b = self._gate_checks(baseline, since)
        except GateFailed as e:
            append_log("gate", self.apply_id, verdict="fail", phase="apply", reason=str(e), baseline_sha256=baseline)
            raise
        append_log("gate", self.apply_id, verdict="pass", phase="apply", baseline_sha256=baseline,
                   after_sha256=[a, b], evidence=line)
        return line

    def _gate_checks(self, baseline, since):
        if not wait_health(self.ad, self.timeout, self.sleep, self.clock):
            raise GateFailed(f"health did not answer 200 within {self.timeout:g} s after the restart")
        line = parse_log_line(read_engine_log(self.ad, self.unit, since=since) or "")
        if not line or line["direct_io"] != "on" or not line["forced"]:
            raise GateFailed("the engine log does not show 'direct I/O on (LLAMA_MOE_CACHE_DIRECT_IO)' after the "
                             "restart, so the setting did not take effect")
        a, b = gate_twice(self.ad.backend)
        if a != baseline or b != baseline:
            raise GateFailed(f"output changed: baseline {baseline[:12]}, after {a[:12]} and {b[:12]}")
        return line, a, b

    # -- apply --
    def apply(self):
        with self.signals:
            return self._apply()

    def _apply(self):
        ad = self.ad
        if not ad.apply_enabled:
            raise Refused("apply is off. It runs only when the adapter config file has 'apply = enabled' in [adapter]")
        if self.tty is None:
            raise Refused("needs an interactive terminal")
        self.warn_unfinished()
        if not health_ok(ad):
            raise Refused(f"the engine at {ad.backend} does not answer health 200; Saint never starts an engine")
        self.check_unit()
        text = read_engine_log(ad, self.unit)
        if text is None:
            raise Refused("cannot read the engine log source, so eligibility cannot be shown")
        line = parse_log_line(text)
        if line is None:
            self.say(f"{NO_CHANGE}: the engine log has no MoE cache direct I/O line. apply needs the expert cache "
                     "already configured (--moe-cache-mib N with experts kept in host memory) on a build that reads "
                     f"{CHANGE_VAR}; Saint never changes the cache size.")
            return EXIT_OK
        if line["direct_io"] == "on":
            self.say(f"{NO_CHANGE}: direct I/O is already on (ratio {line['ratio']}).")
            return EXIT_OK
        if line["ratio"] is None or line["ratio"] < MIN_RATIO:
            self.say(f"{NO_CHANGE}: ratio {line['ratio']} is below {MIN_RATIO:.2f}, the lowest ratio the measured "
                     "data covers.")
            return EXIT_OK
        idle = slots_idle(ad)
        if idle is not True:
            raise Refused("a slot is busy or the slots path cannot be read; run apply while the engine is idle")
        if self.mode != "process" and not no_replace_available():
            raise Refused("this system cannot rename a file without risking an overwrite (renameat2 with "
                          "RENAME_NOREPLACE is unavailable), and Saint will not take that risk")
        base_id = f"{utc_stamp()}-{self.unit if self.mode != 'process' else 'process'}"
        apply_id, n = base_id, 0
        while os.path.lexists(os.path.join(state_dir(), f"rollback-{apply_id}.json")):
            n += 1
            apply_id = f"{base_id}-{n}"
        rb_path = os.path.join(state_dir(), f"rollback-{apply_id}.json")
        path = dropin_path(self.unit) if self.mode != "process" else None
        prior = read_text(path) if path else None
        new = dropin_text(apply_id)
        restart_text = {"saint": f"daemon-reload, restart {self.unit} (Saint-managed). Interrupts open sessions.",
                        "user": f"you run daemon-reload and restart {self.unit}; Saint waits. Interrupts open sessions.",
                        "process": f"you restart your engine with {CHANGE_VAR}={CHANGE_VALUE}; Saint waits."}[self.mode]
        lines = ["saint-tuner apply: change 1 of 1 (direct I/O)",
                 (f"Evidence: engine logs {line['mapped_gib']:g} GiB mapped vs {line['avail_gib']:g} GiB available "
                  f"(ratio {line['ratio']}), direct I/O off."),
                 (f"          Measured rows at ratio {MIN_RATIO:.2f} to {MAX_MEASURED_RATIO:.2f}: direct I/O faster "
                  "in every pair.")]
        if path:
            if prior is not None:
                lines.append(f"An existing {DROPIN_NAME} will be renamed aside (kept) and replaced:")
            lines.append(_diff(prior, new, path))
        else:
            lines.append(f"No file is changed: set {CHANGE_VAR}={CHANGE_VALUE} in the engine's environment yourself.")
        lines += self.precedence_notes()
        lines += [f"Then: {restart_text}",
                  "After y, Saint sends its fixed test prompt twice before the change and twice after it",
                  "(greedy, 64 tokens; only hashes are kept, never the text).",
                  "If output differs or the setting does not take effect, Saint reverts automatically.",
                  f"Rollback file: {rb_path}",
                  "Apply? [y/N] "]
        if not approved(self.tty.ask("\n".join(lines))):
            self.say("Not applied. Nothing was written.")
            return EXIT_DECLINED
        try:
            h1, h2 = gate_twice(ad.backend)
        except GateFailed as e:
            raise Refused(f"baseline: {e}") from None
        if h1 != h2:
            raise Refused("the engine gave two different outputs for the same greedy prompt, so a quality proof "
                          "is not possible on this backend")
        self.apply_id = apply_id
        with StateLock():                       # from here on Saint writes; a second apply or rollback refuses
            if path and read_text(path) != prior:
                raise Refused("the drop-in changed while the question was open, so the diff you approved is stale",
                              STALE_NOTE)
            os.makedirs(state_dir(), exist_ok=True)
            ready = spare = None
            self.probes = []
            if path:
                # Prove the no-overwrite rename on this very directory before anything goes live. A failure here
                # changes no setting: only inert probe files (no .conf) are left, and they are named in the report.
                os.makedirs(os.path.dirname(path), exist_ok=True)
                try:
                    ready, spare = prove_noreplace(os.path.dirname(path), apply_id, new)
                    self.probes = [ready, spare]
                except Unproven as e:
                    raise Refused(f"the file system of {os.path.dirname(path)} did not prove that it can rename a "
                                  f"file without overwriting it ({e}), so Saint cannot promise that the change is "
                                  "reversible",
                                  "No setting was changed. Inert probe files left in place (none ends in .conf, "
                                  f"systemd ignores them): {', '.join(e.leftovers) or 'none'}.") from None
            moved = unused_name(f"{path}.replaced-{utc_stamp()}") if prior is not None else None
            rec = {"schema": SCHEMA_VERSION, "id": apply_id, "created": utc_iso(), "unit": self.unit,
                   "mode": self.mode, "backend": ad.backend, "change": {"var": CHANGE_VAR, "value": CHANGE_VALUE},
                   "dropin_path": path, "prior": {"existed": prior is not None, "text": prior, "sha256": sha(prior),
                                                  "moved_to": moved},
                   "applied": {"text": new if path else None, "sha256": sha(new) if path else None},
                   "baseline_sha256": h1, "evidence": line}
            # Snapshot first, then the log, then the write. Everything from here on is undone on any exit, an
            # interrupt (Ctrl-C, SIGTERM, SIGHUP) included.
            try:
                write_new(rb_path, json.dumps(rec, indent=2, sort_keys=True) + "\n", 0o600)
                append_log("approved", apply_id, rollback_file=rb_path, baseline_sha256=h1, evidence=line)
                if path:
                    if moved:
                        rename_noreplace(path, moved)
                    rename_noreplace(ready, path)                   # the go-live step
                    append_log("written", apply_id, path=path, sha256=sha(new), moved_prior_to=moved,
                               probe_left=spare)
                since = time.time()
                self.restart_step("with")
                append_log("restarted", apply_id, mode=self.mode)
                after = self.verify(h1, since)
                append_log("verified", apply_id, sha256=h1, evidence=after)
            except BaseException as e:
                code = self.fail(rec, rb_path, describe_exit(e))
                if isinstance(e, (GateFailed, OSError)):
                    return code
                raise
        self.say(f"Applied and verified: {CHANGE_VAR}={CHANGE_VALUE}; output identical to the baseline "
                 f"({h1[:12]}). Undo with: saint-tuner rollback --id {apply_id}")
        self.report_probes(self.say)
        return EXIT_OK

    def say_err(self, text):
        try:
            print(text, file=self.err)
        except (OSError, ValueError):        # the terminal may be gone (SIGHUP)
            pass

    def report_probes(self, out):
        """Name the inert probe files that are still in the drop-in directory (a successful apply leaves the empty
        .spare; a failed go-live also leaves .ready, which holds the staged drop-in text)."""
        left = inert_left(self.probes)
        if left:
            out("Left in place, inert (none ends in .conf): " + ", ".join(left))

    def fail(self, rec, rb_path, why):
        restored = False
        try:
            with self.signals.holding():            # entered first: a second interrupt cannot skip the file work
                self.loud(f"FAILED: {why}\nThe change is being rolled back automatically. Rollback file: {rb_path}")
                append_log("failed", rec["id"], reason=why)
                self.restore(rec)
                restored = True
            self.restart_step("without")
            if wait_health(self.ad, self.timeout, self.sleep, self.clock):
                a = gate_hash(self.ad.backend)
                same = a == rec["baseline_sha256"]
                append_log("gate", rec["id"], verdict="pass" if same else "fail", phase="rollback",
                           baseline_sha256=rec["baseline_sha256"], after_sha256=[a])
                self.loud("rolled back; output " + ("matches the pre-change baseline" if same else
                          "does NOT match the pre-change baseline, check the engine"))
            else:
                self.loud(f"rolled back, but health did not answer 200 within {self.timeout:g} s; check the engine")
        except BaseException as e:
            if restored:
                self.loud(f"the drop-in file was already restored and logged as rolled_back, so no rollback command "
                          f"is needed. The restart without the setting did not finish ({describe_exit(e)}). Restart "
                          f"the engine yourself: {self.restart_hint()}")
            else:
                extra = self._partial_restore_note(rec, e) if hasattr(self, "_partial_restore_note") else ""
                self.loud(f"automatic rollback did not finish ({describe_exit(e)}). Restore by hand: saint-tuner "
                          f"rollback --id {rec['id']}, then {self.restart_hint()}" + (f"\n{extra}" if extra else ""))
            if not isinstance(e, (GateFailed, OSError)):
                raise
        self.report_probes(self.say_err)
        return EXIT_FAILED

    # -- rollback --
    def restore(self, rec):
        """Return the drop-in to the snapshot, whatever state it is in now: if it already holds the prior text (or
        is absent and there was no prior), nothing happens; otherwise the current file is renamed aside (never over
        another file) and the prior text, if there was one, is written back exclusively. Nothing is deleted."""
        path = rec.get("dropin_path")
        prior = rec.get("prior") or {}
        want = prior.get("text") if prior.get("existed") else None
        aside = None
        if path:
            current = read_text(path)
            if current != want:
                if current is not None:
                    aside = move_aside(path, f"{path}.rolled-back-{utc_stamp()}")
                if want is not None:
                    write_new(path, want)
        append_log("rolled_back", rec["id"], moved_to=aside, restored_prior=bool(prior.get("existed")))
        return aside

    def rollback(self, apply_id=None):
        with self.signals:
            return self._rollback(apply_id)

    def _rollback(self, apply_id):
        if self.tty is None:
            raise Refused("needs an interactive terminal")
        self.warn_unfinished()
        recs = [r for r in rollback_records() if "approved" in r["_events"]]
        if apply_id:
            recs = [r for r in recs if r["id"] == apply_id]
            if not recs:
                raise Refused(f"no applied change with id {apply_id}")
        else:
            recs = [r for r in recs if "rolled_back" not in r["_events"]]
            if not recs:
                self.say("Nothing to roll back.")
                return EXIT_OK
        rec = recs[-1]
        if "rolled_back" in rec["_events"]:
            self.say(f"{rec['id']} is already rolled back.")
            return EXIT_OK
        self.mode, self.unit = rec["mode"], rec["unit"]
        if self.sc.unit != self.unit and self.mode != "process":
            self.sc = Systemctl(self.unit)
        path = rec.get("dropin_path")
        current = None
        lines = [f"saint-tuner rollback: {rec['id']}"]
        probes = []
        target = None
        if path:
            current = read_text(path)
            target = rec["prior"]["text"] if rec["prior"]["existed"] else None
            if current is not None and sha(current) != rec["applied"]["sha256"]:
                lines.append("Note: the drop-in was changed after apply; the current text is kept in the renamed copy.")
            lines.append(_diff(current, target, path))
            if current is not None:
                lines.append(f"The current file is renamed to {path}.rolled-back-<UTC> (kept, ignored by systemd).")
            lines.append(f"Then: daemon-reload and restart {self.unit} " +
                         ("(Saint-managed, only if it is running)." if self.mode == "saint" else "(you run them)."))
        else:
            lines.append(f"No file to change: restart your engine without {CHANGE_VAR} in its environment.")
        lines.append("Roll back? [y/N] ")
        if not approved(self.tty.ask("\n".join(lines))):
            self.say("Not rolled back. Nothing was written.")
            return EXIT_DECLINED
        with StateLock():
            if path and read_text(path) != current:
                raise Refused("the drop-in changed while the question was open, so the diff you approved is stale",
                              STALE_NOTE)
            if path and current is not None and current != target:
                folder = os.path.dirname(path)
                try:
                    probes += list(prove_noreplace(folder, f"{rec['id']}-rollback"))
                except Unproven as e:
                    raise Refused(f"the file system of {folder} did not prove that it can rename a file without "
                                  f"overwriting it ({e}), so Saint cannot move {os.path.basename(path)} aside. The "
                                  f"drop-in is still in place and the setting still applies. "
                                  f"{by_hand_steps(rec, path, self.restart_hint())}",
                                  "No file was changed. Inert probe files left in place (none ends in .conf, "
                                  f"systemd ignores them): {', '.join(e.leftovers) or 'none'}.") from None
            try:
                with self.signals.holding():
                    aside = self.restore(rec)
            except OSError as e:
                raise self.rollback_oserror(rec, path, current, target, e, probes) from None
        code = self.rollback_restart()
        self.say("Rolled back." + (f" The applied drop-in is kept as {aside}." if aside else ""))
        left = inert_left(probes)
        if left:
            self.say("Left in place, inert (none ends in .conf): " + ", ".join(left))
        return code

    def rollback_oserror(self, rec, path, current, target, err, probes):
        """rollback could not finish the file work (for example the file system refused the rename aside after the
        proof had passed). Returns the Refused to raise: exit 6. It says what is on disk now and how to undo the
        change by hand with mv -n, and names the inert probe files that were left."""
        now = read_text(path) if path else None
        left = inert_left(probes)
        tail = (" Inert probe files left in place (none ends in .conf, systemd ignores them): "
                f"{', '.join(left) or 'none'}.")
        if path and now == current and current != target:
            return Refused(f"rollback could not rename {os.path.basename(path)} aside ({err}). The drop-in is still "
                           f"in place and the setting still applies. {by_hand_steps(rec, path, self.restart_hint())}",
                           "No setting was changed." + tail)
        if path and now is None and target is not None:
            return Refused(f"rollback renamed the applied drop-in aside but could not write the prior drop-in back "
                           f"({err}). The drop-in is absent now. "
                           f"{by_hand_steps(rec, path, self.restart_hint(), current_in_place=False)}",
                           "The applied drop-in was moved aside." + tail)
        return Refused(f"rollback did not finish ({err}). Check the drop-in and the apply log before you restart "
                       f"the engine.", "See the apply log for what was logged." + tail)

    def rollback_restart(self):
        """After the file is restored: reload and restart as the mode says. Returns the exit code; a failed
        systemctl call is reported as a failure, never as a restart."""
        if self.mode == "saint":
            rc, props = self.sc.show()
            if rc != 0:
                self.loud(f"the drop-in file is restored, but systemctl --user show {self.unit} failed (exit {rc}), "
                          f"so Saint does not know whether the unit runs. Restart it yourself: {self.restart_hint()}")
                return EXIT_FAILED
            rc = self.sc.daemon_reload()
            if rc != 0:
                self.loud(f"the drop-in file is restored, but systemctl --user daemon-reload failed (exit {rc}). "
                          f"Run it and restart the unit yourself: {self.restart_hint()}")
                return EXIT_FAILED
            if props.get("ActiveState") == "active":
                rc = self.sc.restart(self.timeout)
                if rc != 0:
                    self.loud(f"the drop-in file is restored, but systemctl --user restart {self.unit} failed "
                              f"(exit {rc}). Restart it yourself: {self.restart_hint()}")
                    return EXIT_FAILED
                self.say(f"Restarted {self.unit}.")
            else:
                self.say(f"{self.unit} is not running; the restored state applies at its next start.")
        elif self.mode == "user":
            self.say(f"Now run:  {self.restart_hint()}")
        else:
            self.say(f"Now {self.restart_hint()}.")
        return EXIT_OK


# ---------------- command line ----------------
def add_apply_arguments(p):
    p.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT,
                   help="seconds to wait for health 200 after a restart (default: %(default)s)")


def add_rollback_arguments(p):
    p.add_argument("--id", default=None, metavar="ID",
                   help="apply id to roll back (default: the latest applied change not yet rolled back)")
    add_apply_arguments(p)


def _open_tty():
    try:
        return Tty()
    except OSError:
        return None


_EXIT = os._exit


def _say_err(text):
    try:
        print(text, file=sys.stderr)
    except (OSError, ValueError):            # the terminal may be gone (SIGHUP)
        pass


def _hard_exit(code):
    """Leave with exactly code, after the rollback has run. A hung-up terminal makes the ordinary interpreter exit
    fail to flush stdout and turn the code into 120, so flush what can be flushed and exit directly."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except (OSError, ValueError):
            pass
    _EXIT(code)


def platform_route():
    """Which apply path this machine takes, from the OS sensor: ('systemd', sensor) when systemd user drop-ins are
    available (Linux, unchanged), ('setting_file', sensor) on Windows and macOS, else ('unconfirmed', sensor)."""
    from . import oslayer
    sensor = oslayer.detect()
    if oslayer.available(sensor["features"], "systemd_dropin_settings"):
        return "systemd", sensor
    if sensor.get("os") in ("windows", "macos"):
        return "setting_file", sensor
    return "unconfirmed", sensor


def unconfirmed_text(command, sensor):
    from . import oslayer
    details = "\n".join(oslayer.engine_notes(sensor, ("systemd_dropin_settings",)))
    return (f"saint-tuner {command}: {oslayer.UNKNOWN_PHRASE}\n{details}\n"
            "Nothing was written.")


def main(a, command):
    from . import oslayer
    route, sensor = platform_route()
    if route == "unconfirmed":
        _say_err(unconfirmed_text(command, sensor))
        return EXIT_REFUSED
    ad = adapters.load(a)
    if route == "setting_file":
        from . import apply_portable
        tty = apply_portable.open_console(sensor["os"])
        if tty is None:
            where = " and ".join(dict.fromkeys(apply_portable.CONSOLE_PATHS[sensor["os"]]))
            details = "\n".join(oslayer.engine_notes(
                sensor, ("systemd_dropin_settings", "typed_ahead_clear")))
            print(f"saint-tuner {command}: needs an interactive console ({where}); nothing was written.\n{details}",
                  file=sys.stderr)
            return EXIT_DECLINED
        r = apply_portable.PortableRun(ad, tty, sensor["os"], timeout=a.timeout)
    else:
        tty = _open_tty()
        if tty is None:
            details = "\n".join(oslayer.engine_notes(
                sensor, ("systemd_dropin_settings", "typed_ahead_clear")))
            print(f"saint-tuner {command}: needs an interactive terminal (/dev/tty); nothing was written.\n{details}",
                  file=sys.stderr)
            return EXIT_DECLINED
        r = Run(ad, tty, timeout=a.timeout)
    try:
        rc = r.apply() if command == "apply" else r.rollback(a.id)
    except Refused as e:
        details = "\n".join(oslayer.engine_notes(
            sensor, ("systemd_dropin_settings", "typed_ahead_clear")))
        _say_err(f"saint-tuner {command}: refused: {e}. {e.note}\n{details}")
        return EXIT_REFUSED
    except KeyboardInterrupt:
        _say_err(f"saint-tuner {command}: interrupted. See the apply log for what was logged.")
        return EXIT_INTERRUPTED
    except SignalExit as e:
        _say_err(f"saint-tuner {command}: terminated by {e.name}. See the apply log for what was logged.")
        _hard_exit(128 + e.signum)
        return 128 + e.signum                # reached only when _EXIT is replaced (tests)
    except OSError as e:
        details = "\n".join(oslayer.engine_notes(
            sensor, ("systemd_dropin_settings", "typed_ahead_clear")))
        _say_err(f"saint-tuner {command}: failed: {e}. See the apply log for what was logged.\n{details}")
        return EXIT_FAILED
    # Completed paths (applied, declined, no change proposed) get the same OS
    # explanation the refusal paths print, so the normal output always names
    # the detected OS and the Linux, Windows and macOS differences.
    details = "\n".join(oslayer.engine_notes(
        sensor, ("systemd_dropin_settings", "typed_ahead_clear")))
    print(details, file=sys.stderr)
    return rc
