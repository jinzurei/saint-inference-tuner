"""Metrics source with a Prometheus metrics-path fallback chain (build step 3).

Fetch order: "/metrics", then the configured path (adapter metrics_path / SAINT_METRICS_PATH),
then common proxy prefixes ("/v1/metrics", "/api/metrics", "/llama/metrics", "/server/metrics"),
then llama.cpp timing lines parsed from a server log file the user names. The result reports
which source was used. The HTTP fetch is injectable, so tests never touch the network.

Everything here is read-only: GETs of metrics paths and tail reads of a log file.
Skip-listed paths (the adapter's inference/text paths) are never requested.
"""
import os
import re
import urllib.request

from . import adapters

PROXY_PREFIXES = ("/v1/metrics", "/api/metrics", "/llama/metrics", "/server/metrics")
TAIL_BYTES = 1 << 20

_SAMPLE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{([^}]*)\})?\s+(\S+?)(?:\s+[0-9]+)?\s*$")
_LABEL = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)\s*=\s*"((?:[^"\\]|\\.)*)"')
_ESCAPES = {"n": "\n", '"': '"', "\\": "\\"}


def _unescape(text):
    return re.sub(r"\\(.)", lambda m: _ESCAPES.get(m.group(1), m.group(1)), text)


def parse_prometheus(text):
    """Prometheus text exposition -> list of {"name", "labels", "value"} samples.
    Comments and blank lines are skipped; values may be floats, NaN or +-Inf; an optional
    trailing timestamp is ignored. Lines that do not parse are skipped."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = _SAMPLE.match(line)
        if not m:
            continue
        try:
            value = float(m.group(3))
        except ValueError:
            continue
        labels = {}
        if m.group(2):
            for lm in _LABEL.finditer(m.group(2)):
                labels[lm.group(1)] = _unescape(lm.group(2))
        out.append({"name": m.group(1), "labels": labels, "value": value})
    return out


def parse_llama_log(text):
    """Aggregate llama.cpp timing lines (both "prompt eval time" and "eval time" forms).
    tps is token-weighted: total tokens / total ms * 1000."""
    out = {"timing_lines": 0,
           "prompt": {"tokens": 0, "ms": 0.0, "tps": None, "lines": 0},
           "decode": {"tokens": 0, "ms": 0.0, "tps": None, "lines": 0}}
    for line in text.splitlines():
        m = adapters.LLAMA_PE.search(line)
        part = "prompt"
        if not m:
            m = adapters.LLAMA_EV.search(line)
            part = "decode"
        if not m:
            continue
        out["timing_lines"] += 1
        out[part]["lines"] += 1
        out[part]["ms"] += float(m.group(1))
        out[part]["tokens"] += int(m.group(2))
    for part in ("prompt", "decode"):
        p = out[part]
        if p["ms"] > 0:
            p["tps"] = p["tokens"] / p["ms"] * 1000.0
    return out


def read_tail(path, max_bytes=TAIL_BYTES):
    """Last max_bytes of a file, read-only, starting at a line boundary. None on any error."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            start = max(0, size - max_bytes)
            f.seek(start)
            data = f.read()
    except OSError:
        return None
    text = data.decode("utf-8", "replace")
    if start:
        text = text.split("\n", 1)[1] if "\n" in text else ""
    return text


def default_fetch(url, timeout=5):
    """GET url, return the body text on 200 else None. Never raises."""
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="GET"), timeout=timeout) as r:
            if r.status != 200:
                return None
            return r.read().decode("utf-8", "replace")
    except Exception:
        return None


def candidate_paths(adapter=None, environ=None):
    """Ordered unique metrics paths to try: "/metrics", the configured path, proxy prefixes."""
    env = os.environ if environ is None else environ
    out = ["/metrics"]
    conf = adapter.metrics_path if adapter is not None else (env.get("SAINT_METRICS_PATH") or None)
    if conf:
        out.append(conf)
    out += list(PROXY_PREFIXES)
    seen, res = set(), []
    for p in out:
        if p and p not in seen:
            seen.add(p)
            res.append(p)
    return res


def fetch_metrics(backend, adapter=None, fetch=None, log_file=None, environ=None):
    """Try each source in order. Returns a dict with "source" one of "prometheus", "llama_log"
    or None, "tried" (every source attempted, in order), and for prometheus "path" and
    "samples", for llama_log "path" and "timings". fetch(url) -> text or None is injectable."""
    fetch = fetch or default_fetch
    base = backend.rstrip("/")
    tried = []
    for path in candidate_paths(adapter, environ):
        if adapter is not None and adapters.is_skipped(adapter, path):
            continue
        tried.append(path)
        try:
            text = fetch(base + path)
        except Exception:
            text = None
        if text is None:
            continue
        samples = parse_prometheus(text)
        if samples:
            return {"source": "prometheus", "path": path, "samples": samples, "tried": tried}
    if log_file:
        tried.append("file:" + str(log_file))
        text = read_tail(log_file)
        if text:
            timings = parse_llama_log(text)
            if timings["timing_lines"]:
                return {"source": "llama_log", "path": str(log_file),
                        "timings": timings, "tried": tried}
    return {"source": None, "tried": tried}
