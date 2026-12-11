"""Looped-model memory truth for the observer (public commitment 1, reply to Jackie).

Memory pressure is measured against the UNIQUE bytes in the model file (the union of tensor byte ranges, from the
GGUF header), never against the mapped size the engine reports. On looped models the engine can report more mapped
host experts than the file holds (Jackie's case: 27.53 GiB mapped vs a 16.42 GiB file), so a mapped-based ratio
overstates pressure. Read-only: parses the GGUF header once per (path, size, mtime) and reads the tail of the
engine log for the direct I/O line. Its only actions are reads; it never talks to the engine.
"""
import os
import re

from . import gguf_bytes

GIB = 1024 ** 3
LOG_TAIL_BYTES = 4 << 20
DIO_LINE = re.compile(r"([\d.]+) GiB of mmap'd host experts, ([\d.]+) GiB of memory available, direct I/O (on|off)")
OVERSTATE_RATIO = 1.2


def model_path_from_argv(argv):
    """The -m / --model value from an engine argv, or None."""
    argv = list(argv or [])
    for i, a in enumerate(argv):
        if a in ("-m", "--model") and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--model="):
            return a.split("=", 1)[1]
    return None


def last_dio_line(text):
    """The last 'GiB of mmap'd host experts' line in text as {mapped_b, avail_b, direct_io}, or None."""
    last = None
    for m in DIO_LINE.finditer(text or ""):
        last = m
    if last is None:
        return None
    return {"mapped_b": int(float(last.group(1)) * GIB), "avail_b": int(float(last.group(2)) * GIB),
            "direct_io": last.group(3)}


def read_log_tail(path, nbytes=LOG_TAIL_BYTES):
    """Last nbytes of a text log, read-only; None when unreadable."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - nbytes))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return None


class MemTruth:
    """Caches the file facts per model file; sample() combines them with live MemAvailable and the engine log."""

    def __init__(self, parse=None):
        self._key = None
        self._facts = None
        self._parse = parse or self._parse_file

    @staticmethod
    def _parse_file(path):
        info = gguf_bytes.parse_gguf(path)
        ranges = gguf_bytes.tensor_ranges(info)
        total = gguf_bytes._merge_ranges([(s, e) for _, _, s, e in ranges])
        expert = gguf_bytes._merge_ranges([(s, e) for _, k, s, e in ranges if k == "expert"])
        loop = gguf_bytes.detect_looped(info["metadata"])
        return {"file_size": info["file_size"], "unique_total_b": total, "unique_expert_b": expert,
                "looped": loop["looped"], "loop_source": loop["source"], "loop_count": loop["count"],
                "architecture": loop["architecture"]}

    def facts(self, path):
        try:
            st = os.stat(path)
        except OSError as e:
            return {"error": "model file unreadable: %s" % e.__class__.__name__}
        key = (path, st.st_size, int(st.st_mtime))
        if key != self._key:
            try:
                self._facts = self._parse(path)
            except (OSError, ValueError) as e:
                self._facts = {"error": "GGUF header not parsed: %s" % str(e)[:120]}
            self._key = key
        return self._facts

    def sample(self, argv, memavail_kb, log_text=None, runtime_loop=None):
        """One memtruth record, or None when the engine argv names no model file."""
        path = model_path_from_argv(argv)
        if not path:
            return None
        f = self.facts(path)
        rec = {"model_file": os.path.basename(path)}
        if "error" in f:
            rec["error"] = f["error"]
            return rec
        rec.update(f)
        if runtime_loop:
            rec["looped"], rec["loop_source"] = True, "runtime"
            rec["loop_count"] = runtime_loop.get("count", rec.get("loop_count"))
        basis = f["unique_expert_b"] or f["unique_total_b"]
        rec["pressure_basis"] = "unique expert bytes" if f["unique_expert_b"] else "unique file bytes"
        avail_b = memavail_kb * 1024 if memavail_kb else None
        rec["memavail_b"] = avail_b
        rec["pressure_unique"] = round(gguf_bytes.pressure(basis, None, avail_b), 3) if avail_b else None
        line = last_dio_line(log_text) if log_text else None
        if line:
            rec["engine_mapped_b"] = line["mapped_b"]
            rec["engine_direct_io"] = line["direct_io"]
            ratio = line["mapped_b"] / float(basis) if basis else None
            rec["mapped_over_unique"] = round(ratio, 2) if ratio else None
            rec["mapped_overstates"] = bool(ratio and ratio > OVERSTATE_RATIO)
        dup = None
        for l in (log_text or "").splitlines()[-2000:]:
            d = gguf_bytes.parse_duplicate_cache_log_line(l)
            if d:
                dup = d
        if dup:
            rec["duplicate_cache"] = dup
        return rec
