"""Append-only JSONL profile store (build step 2).

One JSON object per line, one line per measurement entry. The store file is only ever opened
for writing with mode "a" (or "x" to create): entries are never truncated, rewritten or
removed. A profile key is machine x model x engine x workload class; best(key) returns the
winning entry, and for an unknown key borrows the nearest key's winner (same model and
engine, closest machine), marked "borrowed": true.

Rigor levels, weakest first: estimate < quick < measured < patient. A lower rigor never
overrides a higher one when the current best is picked.
"""
import hashlib
import json
import os
import re
import subprocess
import time

RIGOR = ("estimate", "quick", "measured", "patient")
WORKLOAD_CLASSES = ("struct/code", "conv", "prose")
LONG_CONTEXT = re.compile(r"^long-context:\S+$")

# Read-only GPU query; skipped cleanly when nvidia-smi is missing.
GPU_QUERY = ["nvidia-smi", "--query-gpu=name,memory.total,driver_version,power.limit",
             "--format=csv,noheader"]

MACHINE_FIELDS = ("gpu_name", "vram_mb", "driver", "power_limit_w",
                  "cpu_model", "cpu_cores", "ram_mb")


# ---------------- machine fingerprint (all readers injectable) ----------------
def _nvidia_smi():
    try:
        p = subprocess.run(GPU_QUERY, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return p.stdout if p.returncode == 0 and p.stdout.strip() else None


def _read_file(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def _num(text):
    m = re.search(r"[0-9]+(?:\.[0-9]+)?", text or "")
    return float(m.group(0)) if m else None


def parse_gpu_csv(text):
    """One nvidia-smi CSV line -> gpu dict. None/empty text -> gpu unavailable."""
    if not text or not text.strip():
        return {"available": False, "name": None, "vram_mb": None, "driver": None,
                "power_limit_w": None, "count": 0}
    lines = [l for l in text.splitlines() if l.strip()]
    parts = [p.strip() for p in lines[0].split(",")]
    name = parts[0] if parts and parts[0] else None
    vram = _num(parts[1]) if len(parts) > 1 else None
    driver = parts[2] if len(parts) > 2 and parts[2] else None
    power = _num(parts[3]) if len(parts) > 3 else None
    return {"available": True, "name": name,
            "vram_mb": int(vram) if vram is not None else None,
            "driver": driver, "power_limit_w": power, "count": len(lines)}


def parse_cpuinfo(text):
    """/proc/cpuinfo text -> {"model": str or None, "cores": int or None}."""
    model, cores = None, 0
    for line in (text or "").splitlines():
        if line.startswith("processor"):
            cores += 1
        elif model is None and line.lower().startswith("model name") and ":" in line:
            model = line.split(":", 1)[1].strip() or None
    return {"model": model, "cores": cores or None}


def parse_meminfo(text):
    """/proc/meminfo text -> RAM size in MB, or None."""
    for line in (text or "").splitlines():
        if line.startswith("MemTotal:"):
            kb = _num(line)
            return int(kb / 1024) if kb is not None else None
    return None


def machine_fingerprint(gpu_reader=None, cpu_reader=None, mem_reader=None):
    """Read-only machine fingerprint. Each reader returns text or None; the defaults query
    nvidia-smi once (skipped cleanly if missing) and read /proc/cpuinfo and /proc/meminfo."""
    gpu_reader = gpu_reader or _nvidia_smi
    cpu_reader = cpu_reader or (lambda: _read_file("/proc/cpuinfo"))
    mem_reader = mem_reader or (lambda: _read_file("/proc/meminfo"))
    return {"gpu": parse_gpu_csv(gpu_reader()),
            "cpu": parse_cpuinfo(cpu_reader()),
            "ram_mb": parse_meminfo(mem_reader())}


def fingerprint_id(fp):
    """Stable short hash of a fingerprint dict."""
    return hashlib.sha256(json.dumps(fp, sort_keys=True).encode()).hexdigest()[:16]


def sha256_file(path, chunk=1 << 20):
    """Read-only sha256 of a file (a model file's identity; the file is never modified)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ---------------- keys ----------------
def long_context_bucket(tokens):
    """Long-context workload class for a prompt/context size in tokens."""
    for edge in (4096, 16384, 65536):
        if tokens <= edge:
            return "long-context:%dk" % (edge // 1024)
    return "long-context:64k+"


def _flat_machine(machine):
    """Fingerprint dict (or an already-flat summary) -> the flat summary kept in a key."""
    if "gpu" in machine or "cpu" in machine:
        gpu = machine.get("gpu") or {}
        cpu = machine.get("cpu") or {}
        flat = {"gpu_name": gpu.get("name"), "vram_mb": gpu.get("vram_mb"),
                "driver": gpu.get("driver"), "power_limit_w": gpu.get("power_limit_w"),
                "cpu_model": cpu.get("model"), "cpu_cores": cpu.get("cores"),
                "ram_mb": machine.get("ram_mb")}
        flat["id"] = fingerprint_id(machine)
        return flat
    flat = {k: machine.get(k) for k in MACHINE_FIELDS}
    flat["id"] = machine.get("id") or fingerprint_id(flat)
    return flat


def make_key(machine, model, engine, workload):
    """Build a key: stable hash plus the readable parts. model needs "id" (a file sha256 or
    a caller-given id) and may carry architecture, loops, quant, context. engine is name +
    build commit. workload is a class from WORKLOAD_CLASSES or a long-context bucket."""
    if workload not in WORKLOAD_CLASSES and not LONG_CONTEXT.match(workload or ""):
        raise ValueError("workload must be one of %s or a long-context bucket, got %r"
                         % (WORKLOAD_CLASSES, workload))
    if not isinstance(model, dict) or not model.get("id"):
        raise ValueError("model needs a non-empty 'id' (file sha256 or caller-given id)")
    if not isinstance(engine, dict) or not engine.get("name"):
        raise ValueError("engine needs a non-empty 'name'")
    key = {"machine": _flat_machine(machine),
           "model": {"id": model["id"], "architecture": model.get("architecture"),
                     "loops": model.get("loops"), "quant": model.get("quant"),
                     "context": model.get("context")},
           "engine": {"name": engine["name"], "build": engine.get("build")},
           "workload": workload}
    h = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    key["hash"] = h
    return key


# ---------------- entries ----------------
def _tps(value, where):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return {"value": float(value), "lower": float(value), "upper": float(value)}
    if isinstance(value, dict) and all(k in value for k in ("value", "lower", "upper")):
        v = {k: float(value[k]) for k in ("value", "lower", "upper")}
        if v["lower"] <= v["value"] <= v["upper"]:
            return v
    raise ValueError("%s must be a number or {value, lower, upper} with lower <= value <= upper" % where)


def build_entry(key, knobs, prompt_tps, decode_tps, samples, rigor, identity,
                thermal=None, timestamp=None):
    """Validate and build one entry dict. identity is the identity-check result (bool or
    dict); thermal is an optional snapshot dict."""
    if not isinstance(key, dict) or not key.get("hash"):
        raise ValueError("key must come from make_key")
    if rigor not in RIGOR:
        raise ValueError("rigor must be one of %s, got %r" % (RIGOR, rigor))
    if not isinstance(samples, int) or isinstance(samples, bool) or samples < 1:
        raise ValueError("samples must be a positive int")
    if not isinstance(knobs, dict):
        raise ValueError("knobs must be a dict")
    if not isinstance(identity, (bool, dict)):
        raise ValueError("identity must be a bool or the identity-check result dict")
    return {"key": key, "knobs": dict(knobs),
            "prompt_tps": _tps(prompt_tps, "prompt_tps"),
            "decode_tps": _tps(decode_tps, "decode_tps"),
            "samples": samples, "rigor": rigor, "identity": identity,
            "thermal": dict(thermal or {}),
            "ts": float(time.time() if timestamp is None else timestamp)}


def _rigor_rank(entry):
    r = entry.get("rigor")
    return RIGOR.index(r) if r in RIGOR else -1


def identity_ok(entry):
    """True only when the entry's identity check passed (True, or a result dict with identical True)."""
    i = entry.get("identity")
    if isinstance(i, bool):
        return i
    return isinstance(i, dict) and i.get("identical") is True


def _winner(entries):
    """Winning entry among those that passed the identity check: highest rigor present, then highest
    decode_tps, then newest. None when no entry passed (an output-changing entry never wins)."""
    entries = [e for e in entries if identity_ok(e)]
    if not entries:
        return None
    top = max(_rigor_rank(e) for e in entries)
    pool = [e for e in entries if _rigor_rank(e) == top]
    return max(pool, key=lambda e: (e["decode_tps"]["value"], e.get("ts", 0.0)))


def _machine_distance(a, b):
    """(mismatching field count, vram gap) between two flat machine summaries; lower is closer.
    A missing field counts as unknown, not as a mismatch."""
    mism = 0
    for f in MACHINE_FIELDS:
        x, y = a.get(f), b.get(f)
        if x is not None and y is not None and x != y:
            mism += 1
    va, vb = a.get("vram_mb"), b.get("vram_mb")
    dv = abs(va - vb) if va is not None and vb is not None else 0
    return (mism, dv)


# ---------------- the store ----------------
class ProfileStore:
    """Append-only JSONL store at path. Writes only ever use mode "a"."""

    def __init__(self, path):
        self.path = path

    def append(self, entry):
        line = json.dumps(entry, sort_keys=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def add(self, key, knobs, prompt_tps, decode_tps, samples, rigor, identity,
            thermal=None, timestamp=None):
        """Build and append one entry; returns it."""
        entry = build_entry(key, knobs, prompt_tps, decode_tps, samples, rigor,
                            identity, thermal=thermal, timestamp=timestamp)
        self.append(entry)
        return entry

    def entries(self):
        """All entries in append order. A torn final line (a crashed write) is ignored;
        anything else malformed raises ValueError. Nothing is ever rewritten."""
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                text = f.read()
        except FileNotFoundError:
            return []
        lines = text.splitlines()
        out = []
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                if i == len(lines) - 1 and not text.endswith("\n"):
                    break
                raise ValueError("profile store %s: malformed line %d" % (self.path, i + 1))
        return out

    def keys(self):
        """Distinct keys seen, first-appearance order."""
        seen, out = set(), []
        for e in self.entries():
            k = e.get("key") or {}
            h = k.get("hash")
            if h and h not in seen:
                seen.add(h)
                out.append(k)
        return out

    def best(self, key):
        """The winning entry for key (a make_key dict or a bare hash). Unknown key: borrow
        the nearest key's winner (same model and engine, same workload preferred, closest
        machine), marked "borrowed": true. None when nothing can be borrowed."""
        target = key if isinstance(key, dict) else None
        h = target["hash"] if target else key
        groups = {}
        for e in self.entries():
            k = e.get("key") or {}
            if isinstance(k, dict) and k.get("hash"):
                groups.setdefault(k["hash"], []).append(e)
        if h in groups:
            w = _winner(groups[h])
            if w is None:
                return None
            w = dict(w)
            w["borrowed"] = False
            return w
        if target is None:
            return None
        cands = []
        for gh, es in groups.items():
            k = es[0]["key"]
            if k.get("model", {}).get("id") != target["model"]["id"]:
                continue
            if k.get("engine", {}) != target["engine"]:
                continue
            if _winner(es) is not None:
                cands.append((k, es))
        if not cands:
            return None

        def rank(item):
            k, _ = item
            wl = 0 if k.get("workload") == target.get("workload") else 1
            return (wl, _machine_distance(target.get("machine", {}), k.get("machine", {})))

        k, es = min(cands, key=rank)
        w = dict(_winner(es))
        w["borrowed"] = True
        w["borrowed_from"] = k.get("hash")
        w["machine_distance"] = list(_machine_distance(target.get("machine", {}),
                                                       k.get("machine", {})))
        return w
