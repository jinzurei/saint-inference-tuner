"""Read-only saint-tuner entry point for the saved item 33 A/B replay."""
import importlib.util
import json
from pathlib import Path
import sys

from . import oslayer

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE
CONFIRMED_OS = ("linux", "windows", "macos")
NEEDS_INPUTS = (
    "Inputs needed: PATH to a caller-supplied saved ab_result.json. "
    "This command replays the saved records only; it does not run a GPU "
    "benchmark or start an engine or service."
)


def detect_sensor():
    """Detect the OS without probing GPUs or running external commands."""
    return oslayer.detect(which=lambda _name: None,
                          read_text=lambda _path: None,
                          run=lambda _argv: None)


def os_explanation(sensor):
    """Explain that the replay is local file access and arithmetic on each OS."""
    sensor = sensor if isinstance(sensor, dict) else {"os": "unknown"}
    os_name = sensor.get("os", "unknown")
    os_label = {"linux": "Linux", "windows": "Windows",
                "macos": "macOS"}.get(os_name, "unknown")
    lines = ["Looped-model storage A/B replay OS notes:",
             "OS detected: %s (%s)." % (os_label, os_name)]
    if os_name in CONFIRMED_OS:
        lines.append(oslayer.detected_os_phrase(sensor))
    else:
        lines.append(UNKNOWN_PHRASE)
    lines.extend((
        "  Linux: reads the caller-supplied JSON file with ordinary POSIX permissions.",
        "  Windows: reads the same saved JSON using Windows paths and ACL permissions.",
        "  macOS: reads the same saved JSON with POSIX permissions; privacy controls may restrict access.",
        "  All platforms: analysis is local arithmetic; no GPU, engine, or service is used.",
    ))
    return "\n".join(lines)


def _load_replay():
    runner_paths = (
        Path(__file__).resolve().parents[2] /
        "bench" / "ab_step33" / "run_ab.py",
        Path(__file__).resolve().parent /
        "_bench" / "ab_step33" / "run_ab.py",
    )
    runner_path = next((path for path in runner_paths if path.is_file()),
                       runner_paths[0])
    if not runner_path.is_file():
        raise FileNotFoundError(
            "the bundled bench/ab_step33/run_ab.py replay is unavailable")
    spec = importlib.util.spec_from_file_location(
        "saint_ab33_replay", runner_path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load the bundled item 33 replay")
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    return replay


def cmd_ab33_replay(args, out=None, err=None):
    """Replay a saved item 33 result without invoking benchmark code."""
    stream = out if out is not None else sys.stdout
    error_stream = err if err is not None else sys.stderr
    try:
        replay = _load_replay()
        paths = args.inputs if isinstance(args.inputs, (list, tuple)) else [args.inputs]
        recordings = []
        seen = set()
        for path in paths:
            resolved = str(Path(path).resolve())
            if resolved in seen:
                raise ValueError("the same recorded result was supplied more than once")
            seen.add(resolved)
            with open(path, encoding="utf-8") as source:
                recorded = json.load(source)
            recordings.append({
                "source": path, "recorded": recorded,
                "configuration": replay.recorded_configuration(path),
            })
        if len(recordings) == 1:
            result = replay.analyze_recorded_result(recordings[0]["recorded"])
            report = replay.render_report(result, result["runs"])
        else:
            groups = replay.analyze_recorded_collection(recordings)
            report = replay.render_recorded_collection(groups)
    except (OSError, ValueError, ImportError) as exc:
        print("cannot replay saved A/B result: %s" % exc, file=error_stream)
        return 2
    print(report, end="", file=stream)
    return 0
