"""The engine adapter shared by the observer and by saint-tuner check.

There is one adapter: a generalized llama.cpp-compatible one. It is data: the read-only endpoints the
observer requests, the endpoints it must never request (the skip list: anything that can carry
generated text or starts inference), the Prometheus metric-name map, and where per-request timing
lines come from. The observer and the checker both read it, so the checker tests what the observer
actually does.

Every setting has a built-in llama-server default and can be changed without code. Precedence, highest
first: command-line flag, environment variable, local adapter config file, built-in default.

  setting          flag             environment              config file key
  backend URL      --backend        SAINT_BACKEND            backend
  engine unit      --unit           SAINT_UNIT               unit
  log source       --log-source     SAINT_LOG_SOURCE         log_source
  metrics path     --metrics-path   SAINT_METRICS_PATH       metrics_path
  extra skip       --extra-skip-path SAINT_EXTRA_SKIP_PATHS  extra_skip_paths  (additive: the lists are joined)
  health path      none             none                     health_path
  slots path       none             none                     slots_path
  timing pattern   none             none                     timing_pattern
  built-in timing  none             none                     timing_builtin
  required metrics none             none                     required_metrics
  metric map       none             SAINT_METRIC_MAP (file)  [metric_map] section
  apply            none             none                     apply          (enabled | disabled; default disabled)
  apply restart    none             none                     apply_restart  (user | saint | process; default user)

apply and apply_restart are read from the config file only: no flag or environment variable can turn apply on.

The config file is an INI file: --adapter-config, else SAINT_ADAPTER_CONF, else
$XDG_CONFIG_HOME/saint-inference-tuner/adapter.conf (default ~/.config/saint-inference-tuner/adapter.conf).
A missing default file is fine; a missing explicit file, or a malformed file, is an error.

Adapter contract (what a server must provide):
  1. GET the health path answers 200 when the server is up.
  2. GET the slots path parses as a JSON list; only counters and flags are kept, content fields are dropped.
  3. GET the metrics path parses as Prometheus text and the metric-name map finds the expected names.
  4. Per-request timing lines are available from a log file or the journal.
  5. Every endpoint that can carry generated text is on the skip list and is never requested.
"""
import configparser
import functools
import json
import os
import re
import subprocess
from dataclasses import dataclass, field

NUM = r"([0-9.]+)"
LLAMA_PE = re.compile(r"prompt eval time\s*=\s*" + NUM + r" ms /\s*(\d+) tokens.*?" + NUM + r" tokens per second")
LLAMA_EV = re.compile(r"^\S*\s*eval time\s*=\s*" + NUM + r" ms /\s*(\d+) (?:tokens|runs).*?" + NUM + r" tokens per second")
LLAMA_TT = re.compile(r"total time\s*=\s*" + NUM + r" ms /\s*(\d+) tokens")
LLAMA_DR = re.compile(r"draft acceptance\s*=\s*" + NUM + r"\s*\(\s*(\d+) accepted /\s*(\d+) generated\).*?mean len\s*=\s*" + NUM)
LLAMA_KEEP = re.compile(r"prompt eval time|eval time =|total time =|draft acceptance|accepted \d+/\d+ draft|print_timing|slot release|log_server_r:.*(POST|GET) ")

# Named groups a custom timing_pattern may define. Anything else in the pattern is ignored.
TIMING_GROUPS = ("prompt_n", "prompt_ms", "prompt_tps", "decode_n", "decode_ms", "decode_tps", "total_ms", "total_n")

# Paths that can start inference or carry generated text. Never requested by the observer or the checker.
INFERENCE_PATHS = ("/completion", "/completions", "/chat/completions", "/infill", "/embedding", "/embeddings",
                   "/v1/completions", "/v1/chat/completions", "/v1/embeddings", "/tokenize", "/detokenize",
                   "/apply-template")

# The systemd journal is a Linux facility. Windows and macOS read a log file instead.
JOURNAL_LINUX_ONLY = ("systemd's journalctl is Linux only. On Windows and macOS, set log_source = file:PATH "
                      "(or QWEN4_LOG_FILE) so Saint reads the engine log file; the journal cannot be read here.")

EXIT_CHECK_FAILED = 4
ADAPTER_ID = "llama-server-compatible"
DEFAULT_BACKEND = "http://127.0.0.1:18080"
DEFAULT_UNIT = "qwen4.service"
DEFAULT_METRIC_MAP = {"llamacpp:*": "*"}
DEFAULT_REQUIRED_METRICS = ("requests_processing", "prompt_tokens_total", "tokens_predicted_total")
CONF_KEYS = ("unit", "backend", "health_path", "slots_path", "metrics_path", "extra_skip_paths", "log_source",
             "timing_pattern", "timing_builtin", "required_metrics", "apply", "apply_restart")
APPLY_RESTART_MODES = ("user", "saint", "process")
# saint-tuner check passed all five requirements against a running llama.cpp llama-server on this date.
VERIFIED = {"status": "Verified live", "date": "2026-12-09"}


@dataclass(frozen=True)
class Adapter:
    name: str = ADAPTER_ID
    title: str = "llama.cpp-compatible server"
    unit: str = DEFAULT_UNIT
    backend: str = DEFAULT_BACKEND
    health_path: str = "/health"
    slots_path: str = "/slots"
    metrics_path: str = "/metrics"
    metric_map: dict = field(default_factory=lambda: dict(DEFAULT_METRIC_MAP))
    required_metrics: tuple = DEFAULT_REQUIRED_METRICS
    skip_paths: tuple = INFERENCE_PATHS
    log_source: str = ""           # "", "journal" or "file:PATH"; "" means the observer's default log file
    timing_pattern: str = ""       # optional extra regex with named groups from TIMING_GROUPS
    timing_builtin: bool = True    # also use the built-in llama.cpp timing-line formats
    conf_file: object = None       # path of the adapter config file that was read, or None
    apply_enabled: bool = False    # saint-tuner apply runs only with "apply = enabled" in the config file
    apply_restart: str = "user"    # user: print the restart command and wait; saint: run it after y; process: no unit
    verification: dict = field(default_factory=lambda: dict(VERIFIED))

    def request_paths(self):
        """Every path the observer requests, in request order."""
        return (self.health_path, self.slots_path, self.metrics_path)


def default_adapter():
    """The built-in llama-server defaults, ignoring environment and config file."""
    return Adapter()


# ---------------- config file ----------------
def config_dir():
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "saint-inference-tuner")


def default_conf_path():
    return os.path.join(config_dir(), "adapter.conf")


def _split_list(text):
    return tuple(x.strip() for x in re.split(r"[,\n]", text or "") if x.strip())


def _truthy(text, where):
    v = str(text).strip().lower()
    if v in ("1", "true", "yes", "on"): return True
    if v in ("0", "false", "no", "off"): return False
    raise ValueError(f"{where}: expected true or false, got {text!r}")


def read_conf(path):
    """({adapter key: raw string}, {raw metric: recorded}) from an INI file. Raises ValueError when malformed."""
    cp = configparser.RawConfigParser(delimiters=("=",), interpolation=None, strict=False)
    cp.optionxform = str
    try:
        with open(path, "r", encoding="utf-8") as f:
            cp.read_file(f)
    except (configparser.Error, UnicodeDecodeError) as e:
        raise ValueError(f"adapter config {path}: {e}") from None
    section = dict(cp.items("adapter")) if cp.has_section("adapter") else {}
    unknown = sorted(set(section) - set(CONF_KEYS))
    if unknown:
        raise ValueError(f"adapter config {path}: unknown key(s) in [adapter]: {', '.join(unknown)}")
    cmap = dict(cp.items("metric_map")) if cp.has_section("metric_map") else {}
    return section, {k.strip(): v.strip() for k, v in cmap.items()}


def _check_path(value, where):
    if not value.startswith("/") or re.search(r"\s", value):
        raise ValueError(f"{where}: a path must start with / and contain no spaces, got {value!r}")
    return value


def _check_log_source(value, where):
    if value and value != "journal" and not (value.startswith("file:") and value[5:]):
        raise ValueError(f"{where}: use 'journal' or 'file:PATH', got {value!r}")
    return value


def _check_pattern(value, where):
    if not value:
        return value
    try:
        rx = re.compile(value)
    except re.error as e:
        raise ValueError(f"{where}: bad regular expression ({e})") from None
    if not (set(rx.groupindex) & set(TIMING_GROUPS)):
        raise ValueError(f"{where}: the pattern needs at least one named group from {', '.join(TIMING_GROUPS)}")
    return value


def metric_map_file():
    p = os.environ.get("SAINT_METRIC_MAP")
    return p if p else os.path.join(config_dir(), "metric-map.json")


def _read_metric_map_file():
    try:
        with open(metric_map_file(), "r", encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return {}
    return {str(k): str(v) for k, v in doc.items()} if isinstance(doc, dict) else {}


def load(args=None):
    """Build the adapter: flag > environment > config file > built-in default. args is an argparse
    namespace (or anything with the same attribute names); missing attributes count as unset."""
    env = os.environ

    def flag(key):
        v = getattr(args, key, None) if args is not None else None
        return v if v not in (None, "", []) else None

    explicit = flag("adapter_config") or env.get("SAINT_ADAPTER_CONF") or None
    path = explicit or default_conf_path()
    section, cmap, conf_file = {}, {}, None
    if os.path.exists(path):
        section, cmap = read_conf(path)
        conf_file = path
    elif explicit:
        raise ValueError(f"adapter config not found: {path}")
    base = default_adapter()

    def pick(flag_key, env_key, conf_key, default):
        v = flag(flag_key) if flag_key else None
        if v is None and env_key: v = env.get(env_key) or None
        if v is None: v = section.get(conf_key) or None
        return default if v is None else v

    backend = pick("backend", "SAINT_BACKEND", "backend", base.backend)
    if not re.match(r"^https?://\S+$", backend):
        raise ValueError(f"backend must be an http:// or https:// URL, got {backend!r}")
    unit = pick("unit", "SAINT_UNIT", "unit", base.unit)
    log_source = _check_log_source(pick("log_source", "SAINT_LOG_SOURCE", "log_source", ""), "log_source")
    health = _check_path(pick(None, None, "health_path", base.health_path), "health_path")
    slots = _check_path(pick(None, None, "slots_path", base.slots_path), "slots_path")
    metrics = _check_path(pick("metrics_path", "SAINT_METRICS_PATH", "metrics_path", base.metrics_path), "metrics_path")
    extra = list(_split_list(section.get("extra_skip_paths"))) + list(_split_list(env.get("SAINT_EXTRA_SKIP_PATHS")))
    extra += list(flag("extra_skip_path") or [])
    extra = [_check_path(p, "extra skip path") for p in extra]
    skip = base.skip_paths + tuple(p for p in dict.fromkeys(extra) if p not in base.skip_paths)
    if "timing_builtin" in section:
        builtin = _truthy(section["timing_builtin"], "timing_builtin")
    else:
        builtin = base.timing_builtin
    pattern = _check_pattern(section.get("timing_pattern", ""), "timing_pattern")
    if not builtin and not pattern:
        raise ValueError("timing_builtin is false but no timing_pattern is set, so no timing line could ever match")
    required = _split_list(section["required_metrics"]) if "required_metrics" in section else base.required_metrics
    apply_value = section.get("apply", "disabled").strip()
    if apply_value not in ("enabled", "disabled"):
        raise ValueError(f"apply: use 'enabled' or 'disabled', got {apply_value!r}")
    restart = section.get("apply_restart", base.apply_restart).strip()
    if restart not in APPLY_RESTART_MODES:
        raise ValueError(f"apply_restart: use one of {', '.join(APPLY_RESTART_MODES)}, got {restart!r}")
    mapping = dict(DEFAULT_METRIC_MAP)
    mapping.update(cmap)
    mapping.update(_read_metric_map_file())
    return Adapter(unit=unit, backend=backend.rstrip("/"), health_path=health, slots_path=slots, metrics_path=metrics,
                   metric_map=mapping, required_metrics=required, skip_paths=skip, log_source=log_source,
                   timing_pattern=pattern, timing_builtin=builtin, conf_file=conf_file,
                   apply_enabled=apply_value == "enabled", apply_restart=restart)


# ---------------- paths and the skip list ----------------
def path_only(path):
    return path.split("?", 1)[0]


def is_skipped(adapter, path):
    p = path_only(path)
    return any(p == s or p.startswith(s.rstrip("/") + "/") for s in adapter.skip_paths)


def assert_not_skipped(adapter, path):
    """Raise before any request to a skip-listed path is made."""
    if is_skipped(adapter, path):
        raise ValueError(f"refusing to request skip-listed path {path_only(path)}")


# ---------------- metric-name map ----------------
PROM = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(\{[^}]*\})?\s+(-?[0-9][0-9.eE+-]*)$")


def map_name(raw, mapping):
    """Recorded name for a raw metric name, or None when the map does not cover it."""
    if raw in mapping:
        out = mapping[raw]
        return raw if out == "*" else out
    for k, out in mapping.items():
        if k.endswith("*") and raw.startswith(k[:-1]):
            rest = raw[len(k) - 1:]
            return rest if out == "*" else out.replace("*", rest)
    return None


def parse_metrics(txt, mapping):
    """Prometheus text -> {recorded_name{labels}: float}, keeping only names the map covers."""
    out = {}
    for line in txt.splitlines():
        m = PROM.match(line.strip())
        if not m: continue
        name = map_name(m.group(1), mapping)
        if name is None: continue
        out[name + (m.group(2) or "")] = float(m.group(3))
    return out


# ---------------- timing lines ----------------
@functools.lru_cache(maxsize=16)
def _pattern(text):
    return re.compile(text) if text else None


def keep_line(adapter, line):
    """True for lines the observer keeps from the timing source."""
    if adapter.timing_builtin and LLAMA_KEEP.search(line):
        return True
    pat = _pattern(adapter.timing_pattern)
    return bool(pat and pat.search(line))


def _parse_llama(line):
    r = {}
    if (m := LLAMA_PE.search(line)): r["prompt"] = {"ms": float(m[1]), "n": int(m[2]), "tps": float(m[3])}
    elif (m := LLAMA_EV.search(line)): r["decode"] = {"ms": float(m[1]), "n": int(m[2]), "tps": float(m[3])}
    if (m := LLAMA_TT.search(line)): r["total"] = {"ms": float(m[1]), "n": int(m[2])}
    if (m := LLAMA_DR.search(line)): r["draft"] = {"rate": float(m[1]), "accepted": int(m[2]), "generated": int(m[3]), "mean_len": float(m[4])}
    return r


def _parse_custom(groups):
    g = {}
    for k, v in groups.items():
        if k in TIMING_GROUPS and v is not None:
            try:
                g[k] = float(v)
            except ValueError:
                pass
    r = {}
    for part in ("prompt", "decode"):
        n, ms, tps = g.get(part + "_n"), g.get(part + "_ms"), g.get(part + "_tps")
        if n is not None or ms is not None or tps is not None:
            r[part] = {"ms": ms, "n": int(n) if n is not None else None, "tps": tps}
    total_n = g.get("total_n")
    if total_n is None and "prompt_n" in g and "decode_n" in g:
        total_n = g["prompt_n"] + g["decode_n"]
    if "total_ms" in g:
        r["total"] = {"ms": g["total_ms"], "n": int(total_n) if total_n is not None else None}
    return r


def parse_timing(adapter, line):
    """Timing fields found in one kept line: any of prompt, decode, total, draft."""
    r = _parse_llama(line) if adapter.timing_builtin else {}
    pat = _pattern(adapter.timing_pattern)
    if pat and (m := pat.search(line)):
        r.update(_parse_custom(m.groupdict()))
    return r


# ---------------- timing source ----------------
def resolve_log_source(adapter, spec=None, unit=None, default_file=None):
    """('file', path) or ('journal', unit). spec: 'journal' or 'file:PATH'; empty means the adapter's own
    log_source, else the default log file."""
    spec = spec or adapter.log_source or ""
    if spec == "journal":
        return ("journal", unit or adapter.unit)
    if spec.startswith("file:") and spec[5:]:
        return ("file", os.path.expanduser(spec[5:]))
    if spec:
        raise ValueError(f"bad log source {spec!r} (use 'journal' or 'file:PATH')")
    return ("file", default_file)


def read_journal(unit, lines=2000, since=None, timeout=10):
    """Read-only 'journalctl --user -u UNIT'; returns text or None when unavailable."""
    cmd = ["journalctl", "--user", "-u", unit, "--no-pager", "-q", "-o", "short-unix"]
    cmd += ["--since", f"@{since:.3f}"] if since is not None else ["-n", str(lines)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return p.stdout if p.returncode == 0 else None


def strip_journal_prefix(line):
    """short-unix line 'TS host unit[pid]: message' -> (ts or None, message)."""
    head, _, rest = line.partition(" ")
    try:
        ts = float(head)
    except ValueError:
        return None, line
    return ts, (rest.split(": ", 1)[1] if ": " in rest else rest)
