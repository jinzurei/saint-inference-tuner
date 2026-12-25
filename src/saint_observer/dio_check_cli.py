"""Read-only replay of caller-supplied direct I/O paired measurements."""
import json
import math
import sys

from . import dio_check, oslayer


def os_explanation(sensor):
    """Explain direct I/O support on each platform."""
    sensor = sensor if isinstance(sensor, dict) else {"os": "unknown"}
    os_name = sensor.get("os", "unknown")
    os_label = {"linux": "Linux", "windows": "Windows",
                "macos": "macOS"}.get(os_name, "unknown")
    features = sensor.get("features", {})
    support = features.get("direct_io") if isinstance(features, dict) else None
    lines = ["Direct I/O keep-or-revert (recorded measurements only):",
             "OS detected: " + os_label + "."]
    if os_name == "unknown" or support == "unknown" or support is None:
        lines.append(oslayer.UNKNOWN_PHRASE)
    else:
        lines.append(oslayer.detected_os_phrase(sensor))
    if os_name == "linux" and support is True:
        linux_status = "Saint supports direct I/O here; this command only replays saved pairs."
    elif os_name == "linux" and support is False:
        linux_status = "Saint marks direct I/O unsupported on this machine."
    else:
        linux_status = "support is not confirmed here."
    lines.extend((
        "  Linux: " + linux_status,
        "  Windows: Saint does not support this direct I/O feature here.",
        "  macOS: Saint does not support this direct I/O feature here.",
    ))
    return "\n".join(lines)


def missing_measurements_message():
    return ("dio-check needs --measurements PATH naming a JSON object with a "
            "'pairs' array of 3 to 12 recorded pairs. Each pair must contain "
            "'current' and 'direct_io' objects with positive prompt_tps and "
            "decode_tps numbers, plus a boolean identity_ok. It does not run "
            "a benchmark or invent measurements.")


def read_pairs(path):
    if not path:
        raise ValueError(missing_measurements_message())
    with open(path, "r", encoding="utf-8") as measurement_file:
        data = json.load(measurement_file)
    if not isinstance(data, dict) or not isinstance(data.get("pairs"), list):
        raise ValueError(missing_measurements_message())
    pairs = data["pairs"]
    if len(pairs) < 3 or len(pairs) > 12:
        raise ValueError(missing_measurements_message())
    for index, pair in enumerate(pairs, 1):
        if not isinstance(pair, dict) or type(pair.get("identity_ok")) is not bool:
            raise ValueError("pair %d needs current, direct_io and boolean identity_ok fields" % index)
        for arm in ("current", "direct_io"):
            values = pair.get(arm)
            if not isinstance(values, dict):
                raise ValueError("pair %d is missing the %s measurements" % (index, arm))
            for metric in ("prompt_tps", "decode_tps"):
                value = values.get(metric)
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(value) or value <= 0):
                    raise ValueError("pair %d %s.%s must be a positive finite number"
                                     % (index, arm, metric))
    return pairs


def replay(pairs):
    current_index = [0]
    dio_index = [0]

    def measure_current():
        pair = pairs[current_index[0]]
        current_index[0] += 1
        return pair["current"]

    def measure_dio():
        pair = pairs[dio_index[0]]
        dio_index[0] += 1
        return pair["direct_io"]

    result = dio_check.keep_or_revert(
        measure_current, measure_dio,
        all(pair["identity_ok"] for pair in pairs),
        max_pairs=len(pairs), warmup=0)
    return result


def cmd_dio_check(args, os_sensor=None, out=None, err=None):
    """Replay recorded pairs only. Errors exit with code 2."""
    sensor = os_sensor if os_sensor is not None else oslayer.detect()
    stream = out if out is not None else sys.stdout
    error_stream = err if err is not None else sys.stderr
    try:
        pairs = read_pairs(args.measurements)
        result = replay(pairs)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        message = ("could not read measurements file (%s)" % error
                   if isinstance(error, OSError) else str(error))
        print("dio-check: %s" % message, file=error_stream)
        guidance = missing_measurements_message()
        if message != guidance:
            print(guidance, file=error_stream)
        print(os_explanation(sensor), file=error_stream)
        return 2

    os_name = sensor.get("os") if isinstance(sensor, dict) else None
    features = sensor.get("features", {}) if isinstance(sensor, dict) else {}
    support = features.get("direct_io") if isinstance(features, dict) else None
    if result["decision"] == "keep" and not (os_name == "linux" and support is True):
        measured_reason = result["reason"]
        result["decision"] = "ask"
        if os_name in ("windows", "macos") or support is False:
            gate_reason = "Saint does not support direct I/O on this OS"
        else:
            gate_reason = "Saint could not confirm direct I/O support on this OS"
        result["reason"] = ("keep withheld because %s; the recorded measurements otherwise say %s"
                            % (gate_reason, measured_reason))
    print("Direct I/O A/B replay (no benchmark run)", file=stream)
    print(result["summary"], file=stream)
    print("Decision: %s" % result["decision"], file=stream)
    print("Reason: %s" % result["reason"], file=stream)
    print("No setting was applied and no engine was restarted.", file=stream)
    print(os_explanation(sensor), file=stream)
    return 0
