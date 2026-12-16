"""Read-only CLI that replays caller-supplied recorded pairs through speedcheck."""
import json
import math
import os
import sys

from . import oslayer, speedcheck

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE
CONFIRMED_OS = ("linux", "windows", "macos")
METRICS = ("decode_tps", "prompt_tps")
DEFAULT_METRIC = "decode_tps"

NEEDS_INPUTS = (
    "Inputs needed: --inputs PATH naming a caller-supplied JSON file of "
    "recorded pairs. The file may be a JSON list of pairs or an object of "
    "pairs (or an object with a 'pairs' list). Each pair must contain 'A' "
    "and 'B' objects, each with positive finite 'prompt_tps' and "
    "'decode_tps' numbers. Optional --metric is decode_tps (default) or "
    "prompt_tps. Saint never runs a benchmark, starts a server, touches the "
    "GPU, changes a setting, or invents pairs."
)

OS_DIFFERENCES = (
    "Feature: recorded-pair input file (read-only)",
    "  Linux: reads the caller-supplied JSON file with ordinary POSIX file permissions.",
    "  Windows: reads the same JSON format using Windows paths and ACL permissions.",
    "  macOS: reads the same JSON format with POSIX permissions; macOS privacy controls can restrict file access.",
    "Feature: confidence sequence and verdict replay",
    "  Linux: the hedged betting confidence sequence and verdict are pure arithmetic on the supplied pairs; no GPU or engine is used.",
    "  Windows: the same confidence sequence and verdict arithmetic runs unchanged; no GPU or engine is used.",
    "  macOS: the same confidence sequence and verdict arithmetic runs unchanged; no GPU or engine is used.",
    "Feature: live paired A/B measurement (not run by this command)",
    "  Linux: live pairs can use the systemd journal, /proc readings and CUDA; direct I/O is Linux-only.",
    "  Windows: there is no systemd journal or service inspection, so live timing needs a log file; GPU APIs are not queried here.",
    "  macOS: there is no launchd inspection; Metal and unified memory differ, and GPU APIs are not queried here.",
    "Feature: unknown OS support",
    "  Linux, Windows and macOS: support is confirmed only for these three OS names.",
    "  Unknown OS: support cannot be confirmed, so Saint withholds any recommendation here.",
)


def detect_sensor():
    """Detect the OS without probing GPUs or running external commands."""
    return oslayer.detect(which=lambda _name: None,
                          read_text=lambda _path: None,
                          run=lambda _argv: None)


def os_explanation(sensor):
    """Explain the detected OS and per-feature platform differences."""
    sensor = sensor if isinstance(sensor, dict) else {"os": "unknown"}
    os_name = sensor.get("os", "unknown")
    os_label = {"linux": "Linux", "windows": "Windows",
                "macos": "macOS"}.get(os_name, "unknown")
    lines = ["Speed check (paired A/B replay) OS notes:",
             "OS detected: %s (%s)." % (os_label, os_name)]
    if os_name in CONFIRMED_OS:
        lines.append(oslayer.detected_os_phrase(sensor))
    else:
        lines.append(UNKNOWN_PHRASE)
    lines.extend(OS_DIFFERENCES)
    return "\n".join(lines)


def missing_inputs_message():
    return NEEDS_INPUTS


def _positive_tps(value, label):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value <= 0):
        raise ValueError("%s must be a positive finite number" % label)
    return float(value)


def _extract_raw_pairs(data):
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        if "pairs" in data:
            raw = data["pairs"]
            if not isinstance(raw, list):
                raise ValueError("inputs JSON 'pairs' field must be a list of pairs")
            return raw
        if not data:
            return []
        return list(data.values())
    raise ValueError("inputs JSON must be a list of pairs or an object of pairs")


def read_pairs(path):
    """Read and validate caller-supplied recorded pairs; never invents pairs."""
    if not path or not str(path).strip():
        raise ValueError(NEEDS_INPUTS)
    if not os.path.isfile(path):
        raise ValueError("inputs file not found or is not a regular file: %s" % path)
    with open(path, "r", encoding="utf-8") as source:
        data = json.load(source)
    raw_pairs = _extract_raw_pairs(data)
    if not raw_pairs:
        raise ValueError("inputs JSON must contain at least one recorded pair")
    pairs = []
    for index, item in enumerate(raw_pairs, 1):
        if not isinstance(item, dict):
            raise ValueError("pair %d must be an object with 'A' and 'B' arms" % index)
        pair = {}
        for arm in ("A", "B"):
            values = item.get(arm)
            if not isinstance(values, dict):
                raise ValueError("pair %d is missing the '%s' object" % (index, arm))
            pair[arm] = {
                metric: _positive_tps(values.get(metric),
                                      "pair %d %s.%s" % (index, arm, metric))
                for metric in METRICS
            }
        pairs.append(pair)
    return pairs


def replay_pairs(pairs, metric=DEFAULT_METRIC, alpha=0.05):
    """Replay recorded pairs through speedcheck.run_ab without live measurement."""
    if metric not in METRICS:
        raise ValueError("metric must be one of: %s" % ", ".join(METRICS))
    if not pairs:
        raise ValueError("at least one recorded pair is required")
    arm_indices = {"A": 0, "B": 0}

    def measure(arm):
        pair = pairs[arm_indices[arm]]
        arm_indices[arm] += 1
        return pair[arm]

    result = speedcheck.run_ab(
        lambda: measure("A"), lambda: measure("B"),
        max_pairs=len(pairs), warmup=0, alpha=alpha,
        metric=metric, min_pairs=len(pairs))
    result["supplied_pairs"] = len(pairs)
    return result


def _pct(value):
    return "n/a" if value is None else "%+.2f%%" % (100.0 * value)


def render_text(result, sensor=None):
    """Render the replayed intervals and verdict, clearly labeled as replay."""
    metric = result["metric"]
    lines = [
        "Speed check replay of caller-supplied recorded pairs",
        "Source: caller-supplied pairs file (replay only; no new measurement was run).",
        "Metric: %s" % metric,
        "Pairs replayed: %d" % result["supplied_pairs"],
        "Verdict from caller-supplied pairs: %s" % result["verdict"],
    ]
    for name in METRICS:
        interval = result["intervals"][name]
        median = result["median_rel_diff"].get(name)
        lines.append(
            "  %s: median relative difference %s, anytime-valid interval %s to %s (n=%d)"
            % (name, _pct(median), _pct(interval["lower"]),
               _pct(interval["upper"]), interval["n"]))
    os_name = sensor.get("os", "unknown") if isinstance(sensor, dict) else "unknown"
    if os_name not in CONFIRMED_OS:
        lines.append("Recommendation withheld: OS support is unconfirmed.")
    lines.append(
        "No benchmark was run, no server was started, no GPU was touched, "
        "and no setting was changed. Stock weights only.")
    return "\n".join(lines)


def cmd_speedcheck(args, sensor=None, out=None, err=None):
    """Replay caller-supplied recorded pairs; usage or input errors exit 2."""
    stream = out if out is not None else sys.stdout
    error_stream = err if err is not None else sys.stderr
    sensor = detect_sensor() if sensor is None else sensor
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown"}
    notes = os_explanation(sensor)
    path = getattr(args, "inputs", None)
    if not path or not str(path).strip():
        print(NEEDS_INPUTS, file=error_stream)
        print(notes, file=error_stream)
        return 2
    try:
        pairs = read_pairs(str(path).strip())
        result = replay_pairs(
            pairs, metric=getattr(args, "metric", None) or DEFAULT_METRIC)
    except (OSError, UnicodeError, ValueError) as exc:
        print("speedcheck: %s" % exc, file=error_stream)
        print(NEEDS_INPUTS, file=error_stream)
        print(notes, file=error_stream)
        return 2
    print(render_text(result, sensor=sensor), file=stream)
    print(notes, file=stream)
    return 0
