#!/usr/bin/env python3
"""v0.1 observer: manual-start. It watches and reports; it sends no inference and changes no engine setting.

Never: restarts/reconfigures the engine, sends inference requests, sits in the 8080 proxy path,
reads /proc/<pid>/environ, stores prompt/generated text, writes outside ./data,
touches the GPU unless --gpu is given AND the llama-server unit is active. Stdlib only.

  saint_observer.py run   [--interval 5] [--duration SEC] [--gpu]   # poll loop -> data/observer-YYYY-MM-DD.jsonl
  saint_observer.py once                                            # one sample of everything to stdout
  saint_observer.py report [--date YYYY-MM-DD]                      # summary of a day's JSONL (stdout)
Stop with Ctrl-C / SIGTERM (writes a note record). Not a unit, not enabled at boot.
"""
import argparse
import collections
import hashlib
import json
import os
import re
import signal
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime

from . import adapters, memtruth
from .branding import PRODUCT_NAME

VERSION = "0.1.0"; SCHEMA = 1
HOME = os.path.expanduser("~")
# Data dir: ./data under the working directory (override with SAINT_DATA_DIR); never inside the installed package.
DATA = os.environ.get("SAINT_DATA_DIR") or os.path.join(os.getcwd(), "data")
# The engine adapter: flag > environment > local adapter config file > built-in llama-server default
# (see adapters.py). A broken local config falls back to the built-in defaults here; the command line
# reports the error before anything runs.
try:
    ADAPTER = adapters.load()
except ValueError:
    ADAPTER = adapters.default_adapter()
BACKEND = ADAPTER.backend   # direct to the engine, never a proxy on :8080
UNIT = ADAPTER.unit         # engine systemd user unit to watch
UNIT_FILE = os.path.join(HOME, ".config/systemd/user", UNIT)
LOG_FILE = os.environ.get("QWEN4_LOG_FILE", os.path.join(HOME, "models/qwen4/logs/qwen4.llama.log"))
DEFAULT_SESSIONS = os.path.join(HOME, ".local/state/llm-swap/sessions")

def sessions_dir():
    """Directory of per-session marker files (SAINT_SESSIONS_DIR overrides the default)."""
    return os.environ.get("SAINT_SESSIONS_DIR") or DEFAULT_SESSIONS

def lab_lock_file():
    """Path whose existence sets the lab flag (SAINT_LAB_LOCK_FILE). None when unset."""
    return os.environ.get("SAINT_LAB_LOCK_FILE") or None
GAME_RE = re.compile(r"\.minecraft|steamapps/common|gamescope|wine|proton|SteamLaunch|overwatch|lutris|heroic|\.exe( |$)", re.IGNORECASE)
# The Linux-only readings the observer makes, explained per feature on other systems.
OBSERVER_FEATURE_IDS = ("proc_sys_readings", "cgroup_pressure", "zram", "systemd_memory_cap",
                        "systemd_dropin_settings")


def set_adapter(adapter):
    """Use this adapter (an adapters.Adapter) for the observer: backend, unit and request rules."""
    global ADAPTER, BACKEND, UNIT, UNIT_FILE
    ADAPTER, BACKEND, UNIT = adapter, adapter.backend, adapter.unit
    UNIT_FILE = os.path.join(HOME, ".config/systemd/user", UNIT)
    return ADAPTER



def now(): return time.time()
def rd(p, n=None):
    try:
        with open(p, "r") as f: return f.read() if n is None else f.read(n)
    except Exception: return None

def http_get(base, path, timeout=2.0, raw=False, adapter=None, trace=None):
    """The observer's only way to talk to the engine: a read-only GET. Skip-listed paths are refused
    before any request is made. trace (a list) records each path requested."""
    adapters.assert_not_skipped(adapter or ADAPTER, path)
    if trace is not None: trace.append(path)
    try:
        with urllib.request.urlopen(urllib.request.Request(base + path, method="GET"), timeout=timeout) as r:
            b = r.read().decode("utf-8", "replace")
            return (r.status, b if raw else json.loads(b))
    except urllib.error.HTTPError as e:
        e.close()
        return (e.code, None)
    except Exception: return (None, None)

def http_json(path, timeout=2.0, raw=False):
    return http_get(BACKEND, path, timeout, raw)

def sh(args, timeout=3):
    try: return subprocess.run(args, capture_output=True, text=True, timeout=timeout).stdout
    except Exception: return ""

# ---------------- OS sampler (no root, no environ) ----------------
def kv_file(p, keys=None, sep=None):
    d = {}
    for line in (rd(p) or "").splitlines():
        parts = line.replace(":", " ").split() if sep is None else line.split(sep)
        if len(parts) >= 2 and (keys is None or parts[0] in keys):
            try: d[parts[0]] = int(parts[1])
            except ValueError: pass
    return d

def psi(name):
    out = {}
    for line in (rd(f"/proc/pressure/{name}") or "").splitlines():
        p = line.split(); kind = p[0]
        for kv in p[1:]:
            k, v = kv.split("=")
            if k in ("avg10", "avg60"): out[f"{kind}_{k}"] = float(v)
    return out

def srv_pid():
    out = sh(["systemctl", "--user", "show", UNIT, "-p", "MainPID", "-p", "ActiveState"])
    d = dict(l.split("=", 1) for l in out.splitlines() if "=" in l)
    pid = int(d.get("MainPID", "0") or 0)
    return (pid if pid > 0 else None), d.get("ActiveState", "unknown")

def cgroup_dir():
    from . import osport
    if osport.platform_name() != "linux":
        return None
    try:
        uid = os.getuid()
    except AttributeError:
        return None
    return f"/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/{UNIT}"

def temps():
    out = {}
    try:
        for h in os.listdir("/sys/class/hwmon"):
            nm = (rd(f"/sys/class/hwmon/{h}/name") or "").strip()
            if nm in ("k10temp", "nvme", "coretemp"):
                v = rd(f"/sys/class/hwmon/{h}/temp1_input")
                if v: out.setdefault(nm, []).append(int(v) / 1000.0)
    except Exception: pass
    return out

def game_running():
    try:
        names = os.listdir("/proc")
    except OSError:
        return False
    for pid in filter(str.isdigit, names):
        c = rd(f"/proc/{pid}/cmdline", 2048)
        if c and GAME_RE.search(c.replace("\0", " ")): return True
    return False

def os_support_notes(sensor):
    """Plain-language notes for the observer on a non-Linux OS: for each Linux-only reading, how Linux, Windows
    and macOS differ and why it may not work or may only warn. Linux returns [] so its output is unchanged."""
    from . import oslayer
    if not isinstance(sensor, dict) or sensor.get("os") == "linux":
        return []
    notes = oslayer.engine_notes(sensor, OBSERVER_FEATURE_IDS)
    if sensor.get("os") == "unknown":
        notes.insert(0, oslayer.UNKNOWN_PHRASE)
    notes.append(
        "game detection: Linux reads /proc to see whether a game is running. Windows and macOS do not expose "
        "/proc, so Saint cannot detect a game here, reports game_running as false, and does not label gaming. "
        "This is a warning only; nothing is changed.")
    notes.append(
        "systemd journal: journalctl is Linux only. Windows and macOS have no systemd journal, so Saint reads a "
        "log file instead when one is set (--log-source file:PATH or QWEN4_LOG_FILE); otherwise timing lines may "
        "be missing. This is a warning only; nothing is changed.")
    return notes

def os_sample(pid, gpu):
    from . import oslayer
    sensor = oslayer.detect()
    notes = []
    def _note(fid, label):
        if not oslayer.available(sensor.get("features"), fid):
            notes.append(f"{label}: not available on this OS ({oslayer.explain(fid, sensor)})")
    _note("proc_sys_readings", "proc/sys readings")
    _note("cgroup_pressure", "cgroup pressure")
    _note("zram", "zram")
    if sensor.get("os") != "linux":
        notes.extend(os_support_notes(sensor))
    mi = kv_file("/proc/meminfo", {"MemAvailable", "Cached", "SwapFree", "SwapTotal", "Dirty"})
    vm = kv_file("/proc/vmstat", {"pgmajfault", "pgfault", "pswpin", "pswpout", "workingset_refault_file", "workingset_refault_anon", "pgscan_direct", "allocstall_normal", "oom_kill"})
    mm = (rd("/sys/block/zram0/mm_stat") or "").split()
    s = {"memavail_kb": mi.get("MemAvailable"), "cached_kb": mi.get("Cached"), "swapfree_kb": mi.get("SwapFree"), "dirty_kb": mi.get("Dirty"),
         "vm": vm, "psi_mem": psi("memory"), "psi_io": psi("io"), "psi_cpu": psi("cpu"), "temps_c": temps(),
         "os_notes": notes}
    if len(mm) >= 3: s["zram_orig_b"], s["zram_compr_b"], s["zram_used_b"] = int(mm[0]), int(mm[1]), int(mm[2])
    nv = {}
    for l in (rd("/proc/diskstats") or "").splitlines():
        p = l.split()
        if len(p) > 5 and re.fullmatch(r"nvme\dn1", p[2]): nv[p[2]] = int(p[5]) * 512   # sectors read -> bytes
    s["nvme_read_b"] = nv
    if pid:
        st = kv_file(f"/proc/{pid}/status", {"VmSwap", "VmRSS"})
        s["srv_vmswap_kb"], s["srv_vmrss_kb"] = st.get("VmSwap"), st.get("VmRSS")
        stat = (rd(f"/proc/{pid}/stat") or "").rsplit(")", 1)[-1].split()
        if len(stat) > 9: s["srv_majflt"] = int(stat[9])
        cg = cgroup_dir()
        for k, f in (("cg_mem_cur_b", "memory.current"), ("cg_swap_cur_b", "memory.swap.current")):
            v = rd(f"{cg}/{f}") if cg else None
            if v and v.strip().isdigit(): s[k] = int(v)
        if gpu:
            q = sh(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu,clocks.sm", "--format=csv,noheader,nounits"], 4).strip().split(",")
            if len(q) == 4:
                try: s["gpu"] = dict(zip(("util", "mem_mib", "temp_c", "sm_mhz"), (int(x) for x in q)))
                except ValueError: pass
    return s

# ---------------- engine adapter (read-only) ----------------
def identity():
    from . import oslayer, osport
    if osport.platform_name() != "linux":
        note = ("systemd is Linux only, so Saint cannot read the engine's systemd user unit here. Windows uses "
                "services and macOS uses launchd, and Saint does not read either. This is a warning only; "
                "nothing is changed.")
        if osport.platform_name() == "unknown":
            note = oslayer.UNKNOWN_PHRASE + " " + note
        return ({"unit_active": "unknown", "main_pid": None, "unit_md5": None, "unit_enabled": None,
                 "key_flags": {}, "identity_hash": hashlib.sha1(b"non-linux").hexdigest()[:12],
                 "os_note": note}, None, None)
    pid, state = srv_pid()
    md5 = None
    if os.path.exists(UNIT_FILE):
        with open(UNIT_FILE, "rb") as f:
            md5 = hashlib.md5(f.read()).hexdigest()
    argv = None
    if pid:
        c = rd(f"/proc/{pid}/cmdline")
        if c: argv = [a for a in c.split("\0") if a]
    flags = {k: (argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith("-") else True)
             for i, k in enumerate(argv or []) if k.startswith("-")}
    keyf = {k: flags.get(k) for k in ("--spec-draft-n-max", "--n-cpu-moe", "--no-op-offload", "--cache-ram", "--metrics", "--log-file", "-c", "-ngl", "--port") if k in flags}
    ident = {"unit_active": state, "main_pid": pid, "unit_md5": md5, "unit_enabled": (sh(["systemctl", "--user", "is-enabled", UNIT]).strip() or None), "key_flags": keyf}
    ident["identity_hash"] = hashlib.sha1(json.dumps([md5, argv], sort_keys=True).encode()).hexdigest()[:12]
    return ident, argv, pid

def parse_metrics(txt, mapping=None):
    """Prometheus text -> recorded metrics, using the adapter's metric-name map (local override applied)."""
    return adapters.parse_metrics(txt, mapping if mapping is not None else ADAPTER.metric_map)

# Slot fields kept as counters and flags. Everything else in a /slots entry (prompt, generated text,
# params, ...) is dropped in code. n_decoded and n_remain are read from next_token, nothing else is.
SLOT_KEEP = ("id", "n_ctx", "is_processing", "id_task", "n_prompt_tokens", "n_prompt_tokens_processed", "n_prompt_tokens_cache", "speculative")

def reduce_slot(x):
    nt = x.get("next_token")
    nt = nt[0] if isinstance(nt, list) and nt and isinstance(nt[0], dict) else {}
    return {k: x.get(k) for k in SLOT_KEEP} | {"n_decoded": nt.get("n_decoded"), "n_remain": nt.get("n_remain")}

def engine_sample(want_metrics=True, base=None, adapter=None, trace=None):
    ad, base = adapter or ADAPTER, base or BACKEND
    s = {"up": False}
    code, h = http_get(base, ad.health_path, 1.5, adapter=ad, trace=trace)
    s["health_http"] = code
    if code != 200: return s
    s["up"] = True
    code, sl = http_get(base, ad.slots_path, 2.0, adapter=ad, trace=trace)
    if code == 200 and isinstance(sl, list):    # keep counts/state only; drop prompt/generated/params content
        s["slots"] = [reduce_slot(x) for x in sl if isinstance(x, dict)]
        s["busy"] = any(x.get("is_processing") for x in sl if isinstance(x, dict))
    if want_metrics:
        code, txt = http_get(base, ad.metrics_path, 2.0, raw=True, adapter=ad, trace=trace)
        s["metrics_http"] = code
        if code == 200: s["metrics"] = adapters.parse_metrics(txt, ad.metric_map)
    return s

# ---------------- timing tailers (keep timing lines only) ----------------
LOG_CHUNK_BYTES = 4 << 20     # most bytes of the log read per poll
STATE_HEAD_BYTES = 4096       # the saved offset is trusted only if the first bytes of the log still match


def tail_state_file():
    """Where the file tailer saves its offset between runs: SAINT_TAIL_STATE_FILE, else logtail-state.json in the
    data directory."""
    return os.environ.get("SAINT_TAIL_STATE_FILE") or os.path.join(DATA, "logtail-state.json")


def _nonneg_int(v):
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


class LogTail:
    """Tails a log file (survives rename/truncate).

    Only complete lines are consumed: a partial last line is left in the file (the offset stays at the end of the
    last complete line) and is read once its newline arrives. The same holds at a chunk boundary.

    Offset between runs: when state_path is set (the observer's run loop sets it to tail_state_file()), commit()
    saves the offset, the file identity (device, inode) and a fingerprint of the first bytes of the log. On the
    first poll of a new process:
    - no usable saved state (missing, unreadable, not a JSON object, wrong path, or any field invalid): start at
      the END of the file, so old history is not re-read and stamped with the start time;
    - saved state for the same file (same device and inode), the file at least that long, and the same first bytes:
      resume there, so lines written while the observer was stopped are still read;
    - saved state but the file was rotated (new inode), truncated (shorter than the offset) or rewritten (first
      bytes differ): read the current file from the beginning, as before.
    The state is saved by commit(), which the run loop calls after the records of a poll are written, so a crash
    can repeat lines but not lose them. Without state_path the tailer keeps its offset in memory only."""
    def __init__(self, path, adapter=None, state_path=None):
        self.path, self.ino, self.pos, self.adapter = path, None, 0, adapter or ADAPTER
        self.state_path, self.started, self.missing_seen = state_path, False, False
        self._pending, self._saved, self._warned = None, None, False
        self._save_disabled = False       # set after the first failed save; no more save attempts in this run
        self.committed_pos = 0                    # offset of the last poll whose records were written (advanced by commit)

    def _head(self, n):
        """(length, sha256 hex) of the first min(n, STATE_HEAD_BYTES) bytes of the log."""
        with open(self.path, "rb") as f:
            data = f.read(min(n, STATE_HEAD_BYTES))
        return len(data), hashlib.sha256(data).hexdigest()

    def _load_state(self):
        """The saved state as a dict, or None for anything that is not a complete, valid state for this log."""
        if not self.state_path:
            return None
        try:
            with open(self.state_path, "r", encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError, RecursionError):
            return None
        if not isinstance(d, dict) or d.get("path") != os.path.abspath(self.path):
            return None
        if not all(_nonneg_int(d.get(k)) for k in ("dev", "ino", "pos", "head_len")):
            return None
        if not isinstance(d.get("head_sha256"), str):
            return None
        # The saved head length must be exactly the length that was fingerprinted: min(pos, STATE_HEAD_BYTES). When the
        # file is now shorter than the saved offset it was truncated, and the fingerprint covers only the bytes that are
        # left, so the saved head length may be smaller; it must still be positive when the offset is positive.
        try:
            size = os.path.getsize(self.path)
        except OSError:
            size = d["pos"]
        if size < d["pos"]:
            if d["head_len"] > min(d["pos"], STATE_HEAD_BYTES) or (d["pos"] > 0 and d["head_len"] == 0):
                return None
        elif d["head_len"] != min(d["pos"], STATE_HEAD_BYTES):
            return None
        return d

    def _save_state(self, dev, ino, pos):
        """Write the state atomically (one fixed temp name per process, overwritten on each save, then renamed).
        True when it was saved."""
        tmp = f"{self.state_path}.{os.getpid()}.writing"
        try:
            n, digest = self._head(pos)
            os.makedirs(os.path.dirname(os.path.abspath(self.state_path)), exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"path": os.path.abspath(self.path), "dev": dev, "ino": ino, "pos": pos,
                           "head_len": n, "head_sha256": digest}, f)
            os.replace(tmp, self.state_path)
            return True
        except OSError:
            return False

    def _eof_start(self, st):
        """Offset of the end of the last complete line (the end of the file when it ends with a newline)."""
        n = min(st.st_size, 65536)
        if n == 0:
            return 0
        with open(self.path, "rb") as f:
            f.seek(st.st_size - n)
            tail = f.read(n)
        i = tail.rfind(b"\n")
        return st.st_size if i < 0 else st.st_size - n + i + 1

    def _start(self, st, recs):
        saved = self._load_state() if self.state_path else None
        opened = {"type": "note", "msg": "log file (re)opened", "path": self.path, "ino": st.st_ino}
        if not self.state_path or (saved is None and self.missing_seen):
            pos, note = 0, opened            # no state kept, or the file did not exist at start: all of it is new
        elif saved is None:
            pos = self._eof_start(st)
            note = {"type": "note", "msg": "log tail started at end of file (no saved offset)",
                    "path": self.path, "ino": st.st_ino, "pos": pos}
        elif (saved["dev"], saved["ino"]) == (st.st_dev, st.st_ino) and st.st_size >= saved["pos"] and self._head(saved["head_len"]) == (saved["head_len"], saved["head_sha256"]):
            pos = saved["pos"]
            note = {"type": "note", "msg": "log tail resumed from saved offset",
                    "path": self.path, "ino": st.st_ino, "pos": pos}
        else:
            pos, note = 0, opened
        self.ino, self.pos, self.started = st.st_ino, pos, True   # only after everything above worked
        self.committed_pos = pos
        recs.append(note)

    def poll(self):
        recs = []
        try: st = os.stat(self.path)
        except OSError:
            if not self.started:
                self.missing_seen = True   # no log file yet: when it appears it is new, so read it from the start
            return recs
        if not self.started:
            self._start(st, recs)
        elif self.ino != st.st_ino or st.st_size < self.pos:   # rotated by archive script (rename) or truncated
            self.ino, self.pos = st.st_ino, 0
            self.committed_pos = 0
            recs.append({"type": "note", "msg": "log file (re)opened", "path": self.path, "ino": st.st_ino})
        if st.st_size > self.pos:
            with open(self.path, "rb") as f:
                f.seek(self.pos); chunk = f.read(LOG_CHUNK_BYTES)
            end = chunk.rfind(b"\n") + 1                  # consume complete lines only
            if end == 0 and len(chunk) >= LOG_CHUNK_BYTES:
                end = len(chunk)                         # one line longer than a whole chunk: take it as it is
            self.pos += end
            for line in chunk[:end].decode("utf-8", "replace").replace("\0", "").splitlines():
                if not adapters.keep_line(self.adapter, line): continue
                r = {"type": "logline", "line": line[:400]}
                r.update(adapters.parse_timing(self.adapter, line))
                recs.append(r)
        self._pending = (st.st_dev, st.st_ino, self.pos)
        return recs

    def commit(self, delivered=True):
        """Called by the run loop after the records of the last poll were written.

        delivered=True (the records were written): the offset of this poll becomes the committed offset, and it is
        saved to the state file.
        delivered=False (writing the records raised): the read offset goes back to where this poll started reading,
        so the next poll in this process reads the same lines again (repeat, never lose). Nothing is saved.
        Returns a note record the first time the state cannot be saved; after that, saving is disabled for this run
        (no further attempts, so no further temporary files)."""
        if not delivered:
            self.pos = self.committed_pos     # read the same lines again on the next poll
            self._pending = None
            return []
        self.committed_pos = self.pos         # the records of this poll were written: the offset is committed now
        if self._pending is None:
            return []
        self._pending = None if self._save_disabled else self._pending
        if not self.state_path or self._pending is None or self._pending == self._saved:
            self._pending = None
            return []
        pending, self._pending = self._pending, None
        if self._save_state(*pending):
            self._saved = pending
            return []
        self._save_disabled = True
        if self._warned:
            return []
        self._warned = True
        return [{"type": "note", "msg": "log tail state saving disabled for this run (state file not writable)"}]

class JournalTail:
    """Reads timing lines from 'journalctl --user -u UNIT' (read-only), starting at observer start (no backfill).
    Lines that are not timing lines are dropped immediately."""
    def __init__(self, unit, adapter=None, min_gap=5.0):
        self.unit, self.adapter, self.min_gap, self.last_ts, self.last_poll = unit, adapter or ADAPTER, min_gap, None, 0.0
    def poll(self):
        t = now()
        if t - self.last_poll < self.min_gap: return []
        self.last_poll = t
        if self.last_ts is None: self.last_ts = t
        txt = adapters.read_journal(self.unit, since=self.last_ts)
        recs = []
        if txt is None: return recs
        seen = self.last_ts
        for raw in txt.splitlines():
            ts, msg = adapters.strip_journal_prefix(raw)
            if ts is None or ts <= self.last_ts or not adapters.keep_line(self.adapter, msg): continue
            seen = max(seen, ts)
            r = {"type": "logline", "line": msg[:400]}
            r.update(adapters.parse_timing(self.adapter, msg))
            recs.append(r)
        self.last_ts = seen
        return recs

def make_tail(adapter=None):
    """Timing-line tailer for the adapter's configured log source (else the default log file)."""
    ad = adapter or ADAPTER
    kind, where = adapters.resolve_log_source(ad, unit=ad.unit, default_file=LOG_FILE)
    if kind == "journal":
        from . import osport
        if osport.platform_name() != "linux" and LOG_FILE and os.path.exists(LOG_FILE):
            return LogTail(LOG_FILE, ad, state_path=tail_state_file()), "file", LOG_FILE
    return (JournalTail(where, ad) if kind == "journal" else LogTail(where, ad, state_path=tail_state_file())), kind, where

# ---------------- regime (v0.1: coarse; thresholds are ASSUMED starting points, not fitted) ----------------
def zram_level(used_b):
    if used_b is None: return "unknown"
    g = used_b / 2**30
    return "green" if g < 3 else "amber" if g < 6 else "red"

ZRAM_STAT = "/sys/block/zram0/mm_stat"
ZRAM_WARN_PCT = 85.0        # warn above 85% of the memory used in the compressed pool

def zram_used_b():
    """Bytes used in the compressed pool (/sys/block/zram0/mm_stat field 3, same as the
    existing zram sample). None when unreadable."""
    mm = (rd(ZRAM_STAT) or "").split()
    if len(mm) < 3: return None
    try: return int(mm[2])
    except (ValueError, IndexError): return None

def zram_memused_b():
    """Bytes of memory used in the compressed pool (mm_stat field 4). None when unreadable."""
    mm = (rd(ZRAM_STAT) or "").split()
    if len(mm) < 4: return None
    try: return int(mm[3])
    except (ValueError, IndexError): return None

def zram_warn(used_b, memused_b):
    """True when the compressed pool holds over ZRAM_WARN_PCT percent of the memory used,
    i.e. the compressed data is close to fitting the memory spent on it: little is being
    saved. Pure function; the caller reads the file, this only decides."""
    if used_b is None or memused_b is None: return False
    try:
        used_b = float(used_b); memused_b = float(memused_b)
    except (TypeError, ValueError): return False
    if used_b <= 0 or memused_b <= 0: return False
    return 100.0 * used_b / memused_b > ZRAM_WARN_PCT

ZRAM_BUF = collections.deque(maxlen=16)      # (ts, zram_used_b, page_cache_b, ttft_s) for the approach rate
ZRAM_WARNED_AT = {}                           # per-24h ledger of warning episodes, for the false-alarm count

def cliff_finding(samples=None, w=5, zram_rate_min=100 * 1024 ** 2, drain_rate_min=50 * 1024 ** 2):
    """Report-only approach-rate warning for the observer. Returns a finding dict or None.
    Never changes config, never restarts anything, never edits the model."""
    from . import cliff_warning
    res = cliff_warning.warn(samples if samples is not None else
                             [dict(ts=s[0], zram_used_bytes=s[1], page_cache_bytes=s[2], ttft_s=s[3])
                              for s in ZRAM_BUF],
                             w=w, zram_rate_min=zram_rate_min, drain_rate_min=drain_rate_min)
    if not res["warn"]:
        return None
    return {"type": "finding", "id": "zram-cliff", "msg": "zram approach rate rising: the "
            "compressed pool is filling fast and/or the page cache is draining. Warning "
            "only; no action taken. See docs/AGENT_INTERFACE.md for the replay command.",
            "zram_rate_bps": res["zram_rate_bps"], "drain_rate_bps": res["drain_rate_bps"]}

# Generic session-label vocabulary shipped by default. A raw session name (the part of a
# marker file name before the first dot) is recorded as-is only if it is one of these;
# any other raw name is recorded as "direct" unless a local mapping gives it a label.
GENERIC_SESSION_LABELS = ("chat", "batch", "game", "idle")

def session_labels_file():
    """Optional local mapping file: SAINT_SESSION_LABELS, else
    $XDG_CONFIG_HOME/saint-inference-tuner/session-labels.conf (default ~/.config/...)."""
    p = os.environ.get("SAINT_SESSION_LABELS")
    if p: return p
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(HOME, ".config")
    return os.path.join(base, "saint-inference-tuner", "session-labels.conf")

def session_label_map():
    """Ordered raw-name -> label mapping from the [session_labels] section of the local
    mapping file. Raw names are case-sensitive. Missing or unreadable file: empty mapping."""
    import configparser
    cp = configparser.RawConfigParser()
    cp.optionxform = str
    try: cp.read(session_labels_file(), encoding="utf-8")
    except (OSError, ValueError, configparser.Error): return {}   # unreadable or malformed: no mapping
    if not cp.has_section("session_labels"): return {}
    return {k: v.strip() for k, v in cp.items("session_labels") if v.strip()}

def session_source():
    try: names = os.listdir(sessions_dir())
    except OSError: return "none"
    if not names: return "none"
    kinds = {n.split(".")[0] for n in names}
    for raw, label in session_label_map().items():   # file order = priority
        if raw in kinds: return label
    for label in GENERIC_SESSION_LABELS:
        if label in kinds: return label
    return "direct"

def lab_flag():
    p = lab_lock_file()
    return bool(p) and os.path.exists(p)

# ---------------- writer ----------------
def out_path(ts):
    os.makedirs(DATA, exist_ok=True)
    return os.path.join(DATA, "observer-" + datetime.fromtimestamp(ts).strftime("%Y-%m-%d") + ".jsonl")

def emit(rec, fh_cache={}):
    rec.setdefault("t", round(now(), 3)); rec.setdefault("schema", SCHEMA)
    p = out_path(rec["t"])
    if fh_cache.get("p") != p:
        if fh_cache.get("f"): fh_cache["f"].close()
        fh_cache["p"], fh_cache["f"] = p, open(p, "a", buffering=1)   # append only, never truncate
    fh_cache["f"].write(json.dumps(rec, separators=(",", ":")) + "\n")

def run(a):
    stop = {"v": False}
    for sg in (signal.SIGINT, signal.SIGTERM): signal.signal(sg, lambda *_: stop.update(v=True))
    set_adapter(adapters.load(a))
    tail, src_kind, src_where = make_tail()
    emit({"type": "note", "msg": "observer start", "version": VERSION, "interval": a.interval, "backend": BACKEND, "gpu_sampling": a.gpu, "log_file": LOG_FILE,
          "adapter": ADAPTER.name, "adapter_config": bool(ADAPTER.conf_file), "log_source": f"{src_kind}:{src_where}"})
    from . import osport
    if osport.platform_name() != "linux" and ADAPTER.log_source == "journal":
        msg = (f"systemd's journal is Linux only, so Saint read the log file {src_where} instead."
               if src_kind == "file" else adapters.JOURNAL_LINUX_ONLY)
        emit({"type": "note", "msg": msg})
    last_hash, last_os, last_regime, last_idle_eng = None, 0, 0, 0
    t_end = now() + a.duration if a.duration else None
    recent_busy = 0.0
    mtruth = memtruth.MemTruth()      # looped memory pressure vs unique file bytes, header parsed once per file
    while not stop["v"] and (t_end is None or now() < t_end):
        t = now()
        try:
            ident, argv, pid = identity()
            if ident["identity_hash"] != last_hash:
                emit({"type": "ident", **ident, "argv": argv}); last_hash = ident["identity_hash"]
            eng = engine_sample() if ident["unit_active"] == "active" else {"up": False}
            if eng.get("busy"): recent_busy = t
            if t - last_os >= a.interval:
                emit({"type": "os", "pid": pid, **os_sample(pid, a.gpu and ident["unit_active"] == "active")}); last_os = t
                u, mu = zram_used_b(), zram_memused_b()
                ckb = kv_file("/proc/meminfo", {"Cached"}).get("Cached")
                tt = None
                try:
                    tt = float(getattr(a, "ttft_s", None) or 0) or None
                except (TypeError, ValueError):
                    tt = None
                ZRAM_BUF.append((t, u, ckb * 1024.0 if ckb is not None else None, tt))
                f = cliff_finding()
                if f is not None:
                    ZRAM_WARNED_AT[t] = True
                    f["zram_used_b"], f["zram_memused_b"] = u, mu
                    emit(f)
            if eng.get("busy") or t - last_idle_eng >= 15:
                emit({"type": "engine", **eng}); last_idle_eng = t
            delivered = True
            polled = tail.poll()
            try:
                for r in polled:
                    emit(r)
            except Exception:
                delivered = False
                raise
            finally:
                notes = getattr(tail, "commit", None)
                if notes is not None:
                    for r in notes(delivered):
                        emit(r)
            if t - last_regime >= 60:
                mm = (rd("/sys/block/zram0/mm_stat") or "").split()
                gaming, busy = game_running(), (t - recent_busy) < 60
                emit({"type": "regime", "machine_use": ("game-under-load" if busy else "gaming") if gaming else ("inference" if busy else "idle"),
                      "zram": zram_level(int(mm[2]) if len(mm) >= 3 else None), "session_source": session_source(), "lab": int(lab_flag()), "engine_up": eng.get("up", False),
                      "contaminated": False, "profile": "unmeasured", "note": "v0.1 coarse label; load/prompt/drafter axes need request data"})
                last_regime = t
                if argv:
                    mrec = mtruth.sample(argv, kv_file("/proc/meminfo", {"MemAvailable"}).get("MemAvailable"), memtruth.read_log_tail(LOG_FILE))
                    if mrec: emit({"type": "memtruth", **mrec})
        except Exception as e:                                   # never die on a sampling error
            emit({"type": "note", "msg": "sample error", "err": repr(e)[:300]})
        time.sleep(max(0.2, min(1.0 if (t - recent_busy) < 30 else 2.0, a.interval)))
    emit({"type": "note", "msg": "observer stop"})

def once(a):
    set_adapter(adapters.load(a))
    ident, argv, pid = identity()
    ZRAM_BUF.clear()
    u, mu = zram_used_b(), zram_memused_b()
    ckb = kv_file("/proc/meminfo", {"Cached"}).get("Cached")
    ZRAM_BUF.append((now(), u, ckb * 1024.0 if ckb is not None else None, None))
    f = cliff_finding()
    payload = {"ident": ident, "engine": engine_sample() if ident["unit_active"] == "active" else {"up": False},
               "os": os_sample(pid, False), "game_running": game_running(),
               "memtruth": memtruth.MemTruth().sample(argv, kv_file("/proc/meminfo", {"MemAvailable"}).get("MemAvailable"), memtruth.read_log_tail(LOG_FILE)), "session_source": session_source()}
    text = json.dumps(payload, indent=1)
    from . import osport
    print(text[:6000] if osport.platform_name() == "linux" else text)
    if f is not None:
        print(json.dumps(f))

def report(a):
    d = a.date or datetime.now().strftime("%Y-%m-%d"); p = os.path.join(DATA, f"observer-{d}.jsonl")
    if not os.path.exists(p): print("no data for", d); return
    cnt, reg, idh, drafts, dec, pe = {}, {}, set(), [], [], []
    first = last = None
    for l in open(p):
        try: r = json.loads(l)
        except ValueError: continue
        cnt[r["type"]] = cnt.get(r["type"], 0) + 1
        first = first or r["t"]; last = r["t"]
        if r["type"] == "regime": k = (r["machine_use"], r["zram"]); reg[k] = reg.get(k, 0) + 60
        if r["type"] == "ident": idh.add((r["identity_hash"], r["unit_md5"]))
        if r["type"] == "logline":
            if "draft" in r: drafts.append(r["draft"]["mean_len"])
            if "decode" in r: dec.append(r["decode"]["tps"])
            if "prompt" in r: pe.append(r["prompt"]["tps"])
    med = lambda x: sorted(x)[len(x) // 2] if x else None
    print(f"# {PRODUCT_NAME} observer v{VERSION} report {d}\nspan {datetime.fromtimestamp(first):%H:%M:%S}-{datetime.fromtimestamp(last):%H:%M:%S}  records {cnt}")
    print("identities:", sorted(idh)); print("regime minutes:", {f"{a_}/{b}": v // 60 for (a_, b), v in reg.items()})
    print(f"requests from log: decode n={len(dec)} median {med(dec)} tok/s; prompt n={len(pe)} median {med(pe)} tok/s; draft mean_len median {med(drafts)} (n={len(drafts)})")
    print("profile/mismatch table: not implemented in v0.1 build (no profiles file yet). Findings only; no recommendations.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--interval", type=float, default=5.0); r.add_argument("--duration", type=float, default=0); r.add_argument("--gpu", action="store_true"); r.set_defaults(f=run)
    o = sp.add_parser("once"); o.set_defaults(f=once)
    rp = sp.add_parser("report"); rp.add_argument("--date"); rp.set_defaults(f=report)
    a = ap.parse_args(); a.f(a)
