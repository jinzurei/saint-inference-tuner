"""Report time to a finished answer from saved completion response files."""
import json
import math

from . import time_to_answer


def _record(response):
    if not isinstance(response, dict):
        raise ValueError("response JSON must contain an object")

    timings = response.get("timings")
    if timings is not None and not isinstance(timings, dict):
        raise ValueError("timings must be an object")

    wall_s = response.get("wall_s")
    if wall_s is not None:
        if isinstance(wall_s, bool) or not isinstance(wall_s, (int, float)) \
                or not math.isfinite(wall_s) or wall_s < 0:
            raise ValueError("wall_s must be a non-negative number")

    if "choices" in response:
        usage = response.get("usage")
        if usage is not None and not isinstance(usage, dict):
            raise ValueError("usage must be an object")
        return time_to_answer.from_openai_response(response, wall_s=wall_s)

    return time_to_answer.from_llamacpp_completion(response, wall_s=wall_s)


def build_report(paths):
    """Read each saved response independently, retaining file errors."""
    responses = []
    errors = []
    for path in paths:
        try:
            with open(path, encoding="utf-8") as response_file:
                response = json.load(response_file)
            record = _record(response)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError,
                TypeError, AttributeError, OverflowError) as exc:
            errors.append({"file": path, "error": str(exc)})
            continue
        responses.append({
            "file": path,
            "record": record,
            "formatted": time_to_answer.format_record(record),
        })
    return {"responses": responses, "errors": errors}


def os_explanation(sensor):
    """Plain-language OS note for time-to-answer, or the exact unknown sentence.

    Each saved response file is parsed the same way on Linux, Windows and
    macOS; what differs per OS is file access, not the arithmetic.
    """
    from . import oslayer
    os_name = (sensor or {}).get("os", "unknown")
    if os_name == "unknown":
        return "OS notes: " + oslayer.UNKNOWN_PHRASE
    return (
        "OS notes: %s Each saved response file is read and timed "
        "the same way on Linux, Windows and macOS, and the OS does not change the "
        "numbers. What differs is file access: Linux uses ordinary permissions and "
        "mount access, Windows uses drive-letter paths and ACL permissions, and "
        "macOS uses POSIX permissions that privacy controls can also block. A "
        "moved, renamed or permission-protected file cannot be read on any of "
        "them." % oslayer.detected_os_phrase(sensor)
    )


def render_text(report):
    lines = []
    for item in report["responses"]:
        lines.append("%s: %s" % (item["file"], item["formatted"]))
    for item in report["errors"]:
        lines.append("time-to-answer: cannot read %s: %s"
                     % (item["file"], item["error"]))
    return "\n".join(lines)


def cmd_time_to_answer(args, os_sensor=None):
    from . import oslayer
    sensor = os_sensor if os_sensor is not None else oslayer.detect()
    report = build_report(args.responses)
    if args.json:
        out = dict(report)
        out["os"] = sensor.get("os", "unknown")
        out["os_explanation"] = os_explanation(sensor)
        print(json.dumps(out, indent=2))
    else:
        print(render_text(report))
        print(os_explanation(sensor))
    return 2 if report["errors"] else 0
