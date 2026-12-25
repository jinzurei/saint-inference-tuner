"""Engine adapters (build step 40): detection and launch config only.

One EngineSpec per engine (llama.cpp stock and crossover, qwengine, Basalt,
Buckwell, vLLM, SGLang). An adapter answers four questions:

  detect      is the engine installed (a binary on PATH via shutil.which, or
              a Python package via importlib.util.find_spec)? Detection never
              installs anything and never runs the engine.
  build_argv  the launch command line for this model and port, as data. Saint
              never executes it; it is printed for the user, and installs only
              ever happen via pip into a fresh venv with Jin's approval.
  endpoints   health and metrics URLs (paths on 127.0.0.1:port).
  parse_speed prompt/decode tok/s out of the engine's own log lines, when the
              line format is known.

Engines whose log format Saint does not know return {} from parse_speed with a
note; a caller-supplied regex with the named groups prompt_tps / decode_tps
can be passed instead. Nothing here starts, stops or talks to a process.
"""
import re
from dataclasses import dataclass

# A caller-supplied speed-line pattern may use these named groups.
SPEED_GROUPS = ("prompt_tps", "decode_tps")

# Fit verdicts for memory checks.
FIT_YES = "yes"
FIT_NO = "no"
FIT_TIGHT = "tight"
FIT_UNKNOWN = "unknown"

# A model counts as tight when its weights leave less than this share of the
# VRAM free for the KV cache, the compute buffers and the runtime.
TIGHT_VRAM_SHARE = 0.10

GIB = float(1 << 30)


@dataclass(frozen=True)
class EngineSpec:
    """One engine's static facts. Pure data plus pure functions."""
    name: str                          # short id, e.g. "llama.cpp"
    title: str                         # human name
    kind: str                          # "binary" or "python"
    binaries: tuple = ()               # executable names looked up on PATH
    packages: tuple = ()               # Python module names probed with find_spec
    install_hint: str = ""             # text only, never executed
    health_path: str = "/health"
    metrics_path: str = "/metrics"
    default_port: int = 18080
    speed_pattern: str = ""            # regex with groups from SPEED_GROUPS; "" = built-in parser
    notes: str = ""


def detect(spec, which=None, find_spec=None):
    """Is this engine installed? Read-only lookup, no process is started and
    nothing is installed.

    which / find_spec are injectable (defaults: shutil.which and
    importlib.util.find_spec). Returns a status dict.
    """
    if which is None:
        import shutil
        which = shutil.which
    if find_spec is None:
        import importlib.util
        find_spec = importlib.util.find_spec

    found_binaries = []
    for b in spec.binaries:
        try:
            p = which(b)
        except Exception:
            p = None
        if p:
            found_binaries.append({"name": b, "path": p})
    found_packages = []
    for m in spec.packages:
        try:
            s = find_spec(m)
        except (ImportError, ValueError):
            s = None
        if s is not None:
            found_packages.append(m)

    installed = bool(found_binaries or found_packages)
    return {
        "name": spec.name,
        "engine": spec.name,
        "installed": installed,
        "source": "binary" if found_binaries else ("package" if found_packages else None),
        "binaries": found_binaries,
        "packages": found_packages,
        "install_hint": None if installed else (spec.install_hint or None),
        "note": ("detection only: nothing was installed or started"
                 if not installed else "found installed; nothing was started"),
    }


def endpoints(spec, port=None, host="127.0.0.1"):
    """Health and metrics URLs, or None when this engine is not a server."""
    if not spec.health_path and not spec.metrics_path:
        return {"health": None, "metrics": None}
    port = spec.default_port if port is None else port
    base = "http://%s:%d" % (host, port)
    return {"health": base + spec.health_path, "metrics": base + spec.metrics_path}


def parse_speed(spec, text, pattern=None):
    """Speed numbers from the engine's own output text.

    Uses the caller's pattern when given, else the spec's speed_pattern, else
    the built-in parser registered in PARSERS. Returns {} with a "note" when
    the format is unknown. Numbers are what the engine printed; Saint labels
    them "measured" only when Saint timed the run itself.
    """
    pat = pattern or spec.speed_pattern
    if pat:
        try:
            rx = re.compile(pat)
        except re.error as e:
            return {"note": "bad speed pattern: %s" % e}
        unknown = set(rx.groupindex) - set(SPEED_GROUPS)
        if unknown:
            return {"note": "pattern uses unknown group(s): %s (allowed: %s)"
                            % (", ".join(sorted(unknown)), ", ".join(SPEED_GROUPS))}
        out = {}
        for line in (text or "").splitlines():
            m = rx.search(line)
            if not m:
                continue
            for g in SPEED_GROUPS:
                v = m.groupdict().get(g)
                if v is not None:
                    try:
                        out[g] = float(v)
                    except ValueError:
                        pass
        if out:
            return out
        return {"note": "the pattern matched no line"}
    parser = PARSERS.get(spec.name)
    if parser is None:
        return {"note": "no known speed line format for %s; pass a pattern "
                        "with prompt_tps / decode_tps groups" % spec.name}
    return parser(text)


def vram_fit(model_bytes, vram_mb, kv_bytes=0):
    """Does the model fit the GPU? Returns {"verdict", "detail"}.

    yes: weights plus the KV figure fit with at least TIGHT_VRAM_SHARE spare.
    tight: they fit with less spare than that. no: they do not fit.
    """
    if vram_mb is None:
        return {"verdict": FIT_UNKNOWN, "detail": "VRAM size unknown"}
    if model_bytes is None:
        return {"verdict": FIT_UNKNOWN, "detail": "model size unknown"}
    budget = vram_mb * (1 << 20)
    need = model_bytes + (kv_bytes or 0)
    free_after = budget - need
    mib = lambda b: "%d MiB" % (b // (1 << 20))
    if free_after < 0:
        return {"verdict": FIT_NO,
                "detail": "needs %s, the GPU has %s" % (mib(need), mib(budget))}
    if free_after < budget * TIGHT_VRAM_SHARE:
        return {"verdict": FIT_TIGHT,
                "detail": "needs %s of %s, %s spare" % (mib(need), mib(budget), mib(free_after))}
    return {"verdict": FIT_YES,
            "detail": "needs %s of %s, %s spare" % (mib(need), mib(budget), mib(free_after))}


def ram_offload_fit(model_bytes, vram_mb, ram_mb):
    """Fit verdict for engines that can spill weights to host RAM
    (llama.cpp-style offload): VRAM first, VRAM+RAM as the fallback."""
    v = vram_fit(model_bytes, vram_mb)
    if v["verdict"] in (FIT_YES, FIT_TIGHT) or ram_mb is None or model_bytes is None:
        return v
    total = (vram_mb or 0) + ram_mb
    budget = total * (1 << 20)
    if model_bytes <= budget * (1 - TIGHT_VRAM_SHARE):
        return {"verdict": FIT_YES,
                "detail": ("does not fit the GPU alone; fits with CPU offload "
                           "(model %d MiB, VRAM+RAM %d MiB)"
                           % (model_bytes // (1 << 20), total))}
    if model_bytes <= budget:
        return {"verdict": FIT_TIGHT,
                "detail": ("only fits with CPU offload and little spare "
                           "(model %d MiB, VRAM+RAM %d MiB)"
                           % (model_bytes // (1 << 20), total))}
    return {"verdict": FIT_NO,
            "detail": ("model %d MiB exceeds VRAM+RAM %d MiB"
                       % (model_bytes // (1 << 20), total))}


# Built-in per-engine speed parsers live in each engine module and register
# here: {engine name: function(text) -> dict}.
PARSERS = {}


def register_parser(name):
    def deco(fn):
        PARSERS[name] = fn
        return fn
    return deco
