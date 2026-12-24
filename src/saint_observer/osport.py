"""osport: the platform port layer (step 2 of the cross-OS work). Every OS call lives here and is
injectable for tests (module level functions read sys.platform / os.environ at call time, and each
reader takes optional override arguments). Nothing here deletes anything: the only writes are an
exclusive create (O_EXCL), an append, and os.replace of a Saint-owned fresh temp file onto a
Saint-owned path. Linux behaviour is unchanged: on Linux the same values are read from the same
places Saint already reads them (/proc/meminfo, $SAINT_STATE_DIR, renameat2 with RENAME_NOREPLACE).

Windows and macOS paths are unit tested with monkeypatched readers; runnable macOS and Windows
commands are built and unit-tested, and live Mac/Windows GPU benchmarks are post-release.
"""
import errno
import os
import subprocess
import sys

RENAME_NOREPLACE = 1          # linux renameat2 flag value, named so the scan sees the constant
AT_FDCWD = -100

_APP_NAME = "saint"


def platform_name():
    """'linux', 'windows', 'macos' or 'unknown', from sys.platform at call time (tests monkeypatch it)."""
    p = (sys.platform or "").lower()
    if p.startswith("linux"):
        return "linux"
    if p == "win32" or p.startswith("win"):
        return "windows"
    if p == "darwin":
        return "macos"
    return "unknown"


def _read(path):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return None


def _run(argv, timeout=5.0):
    """subprocess.run with a timeout, returning stdout or None. Never raises on a missing binary."""
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    return r.stdout


def _which(name):
    for d in os.environ.get("PATH", os.defpath).split(os.pathsep):
        p = os.path.join(d, name)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def _meminfo_linux_with(rt=None):
    """total, available, swap_total, swap_used in bytes from /proc/meminfo. rt is an injectable
    text reader (defaults to _read); tests pass a fake reader so nothing real is touched."""
    rt = rt or _read
    txt = rt("/proc/meminfo")
    if txt is None:
        return ({"total": None, "available": None, "swap_total": None, "swap_used": None},
                ["total", "available", "swap_total", "swap_used"])
    kb = {}
    for line in txt.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            try:
                kb[parts[0].rstrip(":")] = int(parts[1]) * 1024
            except ValueError:
                pass
    out = {"total": kb.get("MemTotal"), "available": kb.get("MemAvailable"),
           "swap_total": kb.get("SwapTotal")}
    if out["swap_total"] is not None:
        out["swap_used"] = out["swap_total"] - kb.get("SwapFree", 0)
    else:
        out["swap_used"] = None
    missing = [k for k in ("total", "available", "swap_total", "swap_used") if out[k] is None]
    return out, missing


def _meminfo_linux():
    """Convenience wrapper reading the real /proc/meminfo (kept for manual inspection)."""
    return _meminfo_linux_with(_read)


def _meminfo_macos_with(rn=None):
    """total from sysctl hw.memsize, available from vm_stat, swap from vm.swapusage. rn is an
    injectable command runner (defaults to _run, which has a timeout)."""
    rn = rn or _run
    missing = []
    out = {"total": None, "available": None, "swap_total": None, "swap_used": None}
    page_size = 4096
    txt = rn(["sysctl", "-n", "hw.memsize"])
    if txt:
        try:
            out["total"] = int(txt.strip())
        except ValueError:
            missing.append("total")
    ps = rn(["vm_stat"])
    if ps:
        vals = {}
        for line in ps.splitlines():
            if ":" in line:
                k, _, v = line.partition(":")
                digits = "".join(c for c in v if c.isdigit() or c == ".")
                if digits:
                    try:
                        vals[k.strip()] = int(float(digits.strip()))
                    except ValueError:
                        pass
        ptxt = rn(["sysctl", "-n", "hw.pagesize"])
        if ptxt:
            try:
                page_size = int(ptxt.strip())
            except ValueError:
                pass
        free = vals.get("Pages free", 0)
        inactive = vals.get("Pages inactive", 0)
        speculative = vals.get("Pages speculative", 0)
        purgeable = vals.get("Pages purgeable", 0)
        out["available"] = (free + inactive + speculative + purgeable) * page_size
    else:
        missing.append("available")
    sw = rn(["sysctl", "-n", "vm.swapusage"])
    if sw:
        import re as _re
        pairs = _re.findall(r"(total|used)\s*=\s*(\d+(?:\.\d+)?)([KMGT]?)[BM]", sw)
        for name, num, unit in pairs:
            mult = {"": 1, "K": 1024, "M": 1024 ** 2, "G": 1024 ** 3}.get(unit.upper(), 1)
            try:
                b = int(float(num) * mult)
            except ValueError:
                continue
            if name == "total":
                out["swap_total"] = b
            elif name == "used":
                out["swap_used"] = b
    if out["swap_total"] is None:
        missing.append("swap_total")
    if out["available"] is None:
        missing.append("available")
    if out["total"] is None:
        missing.append("total")
    if out["swap_used"] is None:
        missing.append("swap_used")
    return out, missing


def _meminfo_macos():
    """Convenience wrapper reading real macOS sysctl/vm_stat (kept for manual inspection)."""
    return _meminfo_macos_with(_run)


def _meminfo_windows(ctypes=None):
    """GlobalMemoryStatusEx via ctypes (loaded lazily so the module imports anywhere).
    ctypes is injectable for tests; defaults to importing the real ctypes."""
    if ctypes is None:
        import ctypes as _ct
    else:
        _ct = ctypes

    class MEMORYSTATUSEX(_ct.Structure):
        _fields_ = [("dwLength", _ct.c_ulong),
                    ("dwMemoryLoad", _ct.c_ulong),
                    ("ullTotalPhys", _ct.c_ulonglong),
                    ("ullAvailPhys", _ct.c_ulonglong),
                    ("ullTotalPageFile", _ct.c_ulonglong),
                    ("ullAvailPageFile", _ct.c_ulonglong),
                    ("ullTotalVirtual", _ct.c_ulonglong),
                    ("ullAvailVirtual", _ct.c_ulonglong),
                    ("ullAvailExtendedVirtual", _ct.c_ulonglong)]

    missing = []
    try:
        dll = _ct.WinDLL("kernel32", use_last_error=True)
    except (OSError, AttributeError) as e:
        return ({"total": None, "available": None, "swap_total": None, "swap_used": None},
                ["total", "available", "swap_total", "swap_used"] + [repr(e)])
    st = MEMORYSTATUSEX()
    st.dwLength = _ct.sizeof(MEMORYSTATUSEX)
    if not dll.GlobalMemoryStatusEx(_ct.byref(st)):
        return ({"total": None, "available": None, "swap_total": None, "swap_used": None},
                ["total", "available", "swap_total", "swap_used"])
    # commit level: page file accounting, the Windows notion of swap
    swap_total = st.ullTotalPageFile - st.ullTotalPhys if st.ullTotalPageFile >= st.ullTotalPhys else 0
    swap_used = swap_total - (st.ullAvailPageFile - st.ullAvailPhys) if st.ullAvailPageFile <= st.ullAvailPhys else st.ullTotalPageFile - st.ullAvailPageFile - swap_total
    if swap_total <= 0:
        missing.append("swap_total")
    out = {"total": st.ullTotalPhys, "available": st.ullAvailPhys,
           "swap_total": swap_total if swap_total > 0 else None,
           "swap_used": swap_used if swap_total > 0 else None}
    if st.ullAvailPhys == 0:
        missing.append("available")
    if st.ullTotalPhys == 0:
        missing.append("total")
    if out["swap_used"] is None and "swap_used" not in missing:
        missing.append("swap_used")
    return out, missing


def memory_info(read_text=None, run=None, ctypes=None, platform=None):
    """{"total", "available", "swap_total", "swap_used"} in bytes plus "source" and "missing".

    Linux reads /proc/meminfo; macOS runs sysctl/vm_stat with a timeout; Windows calls
    GlobalMemoryStatusEx through ctypes. read_text/run/ctypes are injectable for tests.
    """
    plat = platform or platform_name()
    rt = read_text or _read
    rn = run or _run
    if plat == "linux":
        out, missing = _meminfo_linux_with(rt)
        return {**out, "source": "/proc/meminfo", "missing": missing}
    if plat == "macos":
        out, missing = _meminfo_macos_with(rn)
        return {**out, "source": "sysctl/vm_stat", "missing": missing}
    if plat == "windows":
        if ctypes is not None:
            out, missing = _meminfo_windows(ctypes=ctypes)
            return {**out, "source": "GlobalMemoryStatusEx", "missing": missing}
        out, missing = _meminfo_windows()
        return {**out, "source": "GlobalMemoryStatusEx", "missing": missing}
    return {"total": None, "available": None, "swap_total": None, "swap_used": None,
            "source": None, "missing": ["total", "available", "swap_total", "swap_used"]}


def iogpu_wired_limit_mb(run=None):
    """Read iogpu.wired_limit_mb via `sysctl -n iogpu.wired_limit_mb` (read-only).

    Returns {"limit_mb", "value_mb", "raw", "available", "command", "note"}.
    Never writes a sysctl value and never runs sudo.
    """
    rn = run or _run
    raw = None
    try:
        raw = rn(["sysctl", "-n", "iogpu.wired_limit_mb"])
    except Exception:
        raw = None
    val = None
    if raw:
        token = str(raw).strip().split()[0]
        try:
            iv = int(float(token))
            if iv > 0:
                val = iv
        except (TypeError, ValueError, IndexError):
            val = None
    return {
        "limit_mb": val,
        "value_mb": val,
        "raw": (str(raw).strip() if raw is not None else ""),
        "available": val is not None,
        "command": "sysctl -n iogpu.wired_limit_mb",
        "note": ("iogpu.wired_limit_mb caps how much unified memory the Apple GPU driver may "
                 "keep wired (pinned and non-pageable)."),
    }


def macos_unified_memory_plan(run=None, context_tokens=8192, model_bytes=None):
    """Unified-memory context and KV budget for Apple Silicon so macOS avoids swap pressure.

    Uses memory_info (sysctl hw.memsize, vm_stat, vm.swapusage) and a read-only
    iogpu.wired_limit_mb check. All budget shares are conservative policy budgets,
    never benchmark measurements. Returns JSON-serializable data plus opt-in text
    guidance for raising iogpu.wired_limit_mb (never executed by Saint).
    """
    mem = memory_info(run=run, platform="macos")
    wired = iogpu_wired_limit_mb(run=run)
    total_mb = (mem.get("total") // (1 << 20)) if mem.get("total") else None
    avail_mb = (mem.get("available") // (1 << 20)) if mem.get("available") else None
    swap_total_mb = (mem.get("swap_total") // (1 << 20)) if mem.get("swap_total") is not None else None
    swap_used_mb = (mem.get("swap_used") // (1 << 20)) if mem.get("swap_used") is not None else None

    req_ctx = int(context_tokens or 8192)
    if total_mb is not None and total_mb < 16 * 1024:
        max_ctx_cap = 2048 if total_mb < 10 * 1024 else 4096
    elif total_mb is not None and total_mb < 32 * 1024:
        max_ctx_cap = 8192
    else:
        max_ctx_cap = 32768
    safe_ctx = max(1024, min(req_ctx, max_ctx_cap))

    reserves_mb = 4096
    budgets = []
    if total_mb is not None:
        budgets.append(int(total_mb * 0.65) - reserves_mb)
    if avail_mb is not None:
        budgets.append(int(avail_mb * 0.80) - 1024)
    if wired.get("limit_mb"):
        budgets.append(int(wired["limit_mb"] * 0.90) - 512)
    budget_mb = min(budgets) if budgets else None
    if budget_mb is not None and budget_mb < 512:
        budget_mb = None
    model_mb = (int(model_bytes) // (1 << 20)) if model_bytes else None
    fits_budget = None
    if model_mb is not None and budget_mb is not None:
        fits_budget = model_mb <= budget_mb

    opt_in_raise_mb = None
    if wired.get("limit_mb") and total_mb:
        proposed = min(int(total_mb * 0.78), int(wired["limit_mb"] * 1.15))
        if proposed > wired["limit_mb"]:
            opt_in_raise_mb = proposed
    opt_in_cmd = ("sudo sysctl iogpu.wired_limit_mb=%d" % opt_in_raise_mb
                  if opt_in_raise_mb else None)
    swap_active = bool(swap_used_mb and swap_used_mb > 512)

    guidance = [
        "Unified memory is shared by macOS, apps and the GPU, so oversized weights plus a large KV cache push the system into heavy swapping.",
        "Stock plan keeps f16 KV (-ctk f16 -ctv f16) and -ngl 99, with context capped at %d tokens by conservative unified-memory policy (not a measured benchmark)." % safe_ctx,
        "Read-only check: sysctl -n iogpu.wired_limit_mb reports the maximum GPU wired (pinned) memory in MB; default macOS limits often sit near 75% of RAM.",
        "Opt-in only, never run by Saint and resets at reboot: a higher iogpu.wired_limit_mb lets Metal wire more weights/KV, but setting it too high starves macOS and apps of RAM and can worsen swap or hangs.",
    ]
    if opt_in_cmd:
        guidance.append("Optional manual command (text only, run yourself in Terminal if you accept the risk): " + opt_in_cmd)
    else:
        guidance.append("Optional manual command pattern (text only, replace MB yourself): sudo sysctl iogpu.wired_limit_mb=<MB>")

    return {
        "platform": "macos",
        "total_mb": total_mb,
        "available_mb": avail_mb,
        "swap_total_mb": swap_total_mb,
        "swap_used_mb": swap_used_mb,
        "swap_active": swap_active,
        "wired_limit": wired,
        "wired_limit_mb": wired.get("limit_mb"),
        "model_budget_mb": budget_mb,
        "model_size_mb": model_mb,
        "model_fits_budget": fits_budget,
        "context_tokens": safe_ctx,
        "requested_context_tokens": req_ctx,
        "kv_type": "f16",
        "n_gpu_layers": 99,
        "budget_kind": "conservative policy budget, not measured",
        "opt_in_iogpu_command_text": opt_in_cmd,
        "guidance": guidance,
        "memory_missing": list(mem.get("missing") or ()),
    }


def _state_dir_linux():
    base = os.environ.get("XDG_STATE_HOME") or os.path.join(os.path.expanduser("~"), ".local", "state")
    return os.path.join(base, "saint-inference-tuner", "apply")


def state_dir(platform=None):
    """$SAINT_STATE_DIR when set (same override statelog.py uses), else XDG on Linux,
    ~/Library/Application Support/saint on macOS, %APPDATA%\\saint on Windows."""
    p = os.environ.get("SAINT_STATE_DIR")
    if p:
        return p
    plat = platform or platform_name()
    if plat == "macos":
        return os.path.join(os.path.expanduser("~"), "Library", "Application Support", _APP_NAME, "state")
    if plat == "windows":
        base = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Roaming")
        return os.path.join(base, _APP_NAME, "state")
    if plat == "linux":
        return _state_dir_linux()
    return _state_dir_linux()


def config_dir(platform=None):
    """$XDG_CONFIG_HOME/saint on Linux, ~/Library/Application Support/saint on macOS, %APPDATA%\\saint on Windows."""
    p = os.environ.get("SAINT_CONFIG_DIR")
    if p:
        return p
    plat = platform or platform_name()
    if plat == "macos":
        return os.path.join(os.path.expanduser("~"), "Library", "Application Support", _APP_NAME)
    if plat == "windows":
        base = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Roaming")
        return os.path.join(base, _APP_NAME)
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, _APP_NAME)


def log_dir(platform=None):
    """$SAINT_LOG_DIR when set, else a per-OS logs directory next to the state directory."""
    p = os.environ.get("SAINT_LOG_DIR")
    if p:
        return p
    plat = platform or platform_name()
    if plat == "macos":
        return os.path.join(os.path.expanduser("~"), "Library", "Logs", _APP_NAME)
    if plat == "windows":
        base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
        return os.path.join(base, _APP_NAME, "logs")
    base = os.environ.get("XDG_STATE_HOME") or os.path.join(os.path.expanduser("~"), ".local", "state")
    return os.path.join(base, "saint-inference-tuner", "logs")


class FileLock:
    """Exclusive lock on a lock file. POSIX: fcntl.flock. Windows: msvcrt.locking.

    The lock file itself is opened O_RDWR | O_CREAT and never written to (only flock'ed or locked),
    so it can never truncate or append content. path and the lock/unlock callables are injectable
    for tests (lock_fn/unlock_fn), so a test can simulate Windows without fcntl or a missing
    module without touching the real filesystem lock primitives.
    """

    def __init__(self, path, lock_fn=None, unlock_fn=None):
        self.path = path
        self._fd = None
        self._lock_fn = lock_fn
        self._unlock_fn = unlock_fn

    def _resolve(self):
        if self._lock_fn is not None and self._unlock_fn is not None:
            return self._lock_fn, self._unlock_fn
        try:
            import fcntl
            return (lambda fd: fcntl.flock(fd, fcntl.LOCK_EX),
                    lambda fd: fcntl.flock(fd, fcntl.LOCK_UN))
        except ImportError:
            import msvcrt
            return (lambda fd: msvcrt.locking(fd, msvcrt.LK_LOCK, 1),
                    lambda fd: msvcrt.locking(fd, msvcrt.LK_UNLCK, 1))

    def __enter__(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        self._fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        lock_fn, self._unlock_fn = self._resolve()
        lock_fn(self._fd)
        return self

    def __exit__(self, *exc):
        try:
            lock_fn, unlock_fn = self._resolve()
            unlock_fn(self._fd)
        except (ImportError, OSError):
            pass
        os.close(self._fd)
        self._fd = None
        return False


def atomic_write_new(path, data):
    """Create path with O_CREAT | O_EXCL and write data (bytes or str). Never overwrites: an
    existing destination makes the open fail with FileExistsError before anything is written."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    blob = data.encode("utf-8") if isinstance(data, str) else data
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        while blob:
            n = os.write(fd, blob)
            blob = blob[n:]
        os.fsync(fd)
    finally:
        os.close(fd)
    return path


def atomic_replace(src, dst):
    """os.replace(src, dst): the only way a Saint file changes content in place, and only ever
    from a Saint-owned fresh temp file. dst is overwritten atomically; src ceases to exist
    (it was a temp Saint just wrote)."""
    os.replace(src, dst)
    return dst


def _renameat2_available():
    try:
        import ctypes
    except ImportError:
        return False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
    except OSError:
        return False
    if not hasattr(libc, "renameat2"):
        return False
    return True


def rename_noreplace(src, dst):
    """Move src to dst without ever overwriting an existing dst.

    Linux: renameat2 with RENAME_NOREPLACE. Elsewhere (or when renameat2 is missing): open dst
    with O_CREAT | O_EXCL and copy src into it, keeping src in place, so an existing dst makes the
    open fail instead of being clobbered.
    """
    if os.path.exists(dst):
        raise FileExistsError(errno.EEXIST, "destination exists, refusing to overwrite", dst)
    if platform_name() == "linux" and _renameat2_available():
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        r = libc.renameat2(AT_FDCWD, os.fsencode(src), AT_FDCWD, os.fsencode(dst), RENAME_NOREPLACE)
        if r == 0:
            return dst
        err = ctypes.get_errno()
        if err == errno.EEXIST:
            raise FileExistsError(errno.EEXIST, "destination exists, refusing to overwrite", dst)
        raise OSError(err, os.strerror(err), src)
    # portable fallback: O_EXCL create plus copy, source stays in place
    with open(src, "rb") as f:
        blob = f.read()
    atomic_write_new(dst, blob)
    return dst


RENAME_EXCL = 0x00000004     # macOS renamex_np flag: fail with EEXIST instead of replacing


def move_noreplace(src, dst, platform=None, rename_fn=None):
    """Move src to dst (src no longer exists afterwards) without ever overwriting an existing dst and without
    copying. Linux: renameat2 with RENAME_NOREPLACE. macOS: renamex_np with RENAME_EXCL. Windows: os.rename, which
    refuses an existing destination there. Any other system refuses with ENOSYS. Used by the apply setting file
    path, where a copy that leaves src in place would leave the old setting live. platform and rename_fn are
    injectable so tests can simulate Windows or macOS on another host without silently taking the Linux path."""
    if os.path.lexists(dst):
        raise FileExistsError(errno.EEXIST, "destination exists, refusing to overwrite", dst)
    plat = platform or platform_name()
    if plat == "linux" and _renameat2_available():
        return rename_noreplace(src, dst)
    if plat == "windows":
        (rename_fn or os.rename)(src, dst)  # on Windows os.rename never replaces an existing destination
        return dst
    if plat == "macos":
        if rename_fn is not None:
            rename_fn(src, dst)
            return dst
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        fn = getattr(libc, "renamex_np", None)
        if fn is not None:
            if fn(os.fsencode(src), os.fsencode(dst), RENAME_EXCL) == 0:
                return dst
            err = ctypes.get_errno()
            if err == errno.EEXIST:
                raise FileExistsError(errno.EEXIST, "destination exists, refusing to overwrite", dst)
            raise OSError(err, os.strerror(err), src)
    raise OSError(errno.ENOSYS, "this system has no rename that refuses to overwrite, refusing to rename", src)


def _tty():
    try:
        return open("/dev/tty", "w+")
    except OSError:
        return None


def ask_yes_no(prompt, stream_in=None, stream_out=None):
    """Yes/No question. POSIX keeps the existing /dev/tty behaviour when /dev/tty exists; Windows
    (and any platform without /dev/tty) reads from stdin, needing no termios. Returns True/False.
    stream_in/stream_out are injectable for tests."""
    out = stream_out or sys.stdout
    if platform_name() != "windows":
        tty = _tty()
        if tty is not None:
            try:
                tty.write(prompt)
                tty.flush()
                answer = tty.readline()
            finally:
                tty.close()
            return answer.strip().lower() in ("y", "yes")
    out.write(prompt)
    out.flush()
    sin = stream_in or sys.stdin
    try:
        answer = sin.readline()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer.strip().lower() in ("y", "yes")