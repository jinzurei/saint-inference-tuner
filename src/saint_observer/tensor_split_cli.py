"""Read-only CLI presentation for simulated tensor-split advice."""
import json
import sys

from . import oslayer, tensor_split


def os_sensor_without_gpu_probe(sensor=None):
    """Return OS details without invoking GPU discovery."""
    if isinstance(sensor, dict):
        return sensor
    return oslayer.detect(which=lambda _name: None,
                          read_text=lambda _path: None,
                          run=lambda _argv: None)


def os_explanation(sensor):
    sensor = sensor if isinstance(sensor, dict) else {"os": "unknown"}
    os_name = sensor.get("os", "unknown")
    if os_name == "unknown":
        lines = ["Tensor split OS notes: OS detected: unknown.",
                 oslayer.UNKNOWN_PHRASE]
    else:
        lines = ["Tensor split OS notes: " +
                 oslayer.detected_os_phrase(sensor)]
    lines.extend((
        "Linux: this Python arithmetic is supported; llama.cpp CUDA split flags "
        "must still be checked in the chosen build.",
        "Windows: this Python arithmetic is supported; CUDA build options are "
        "not checked by this advisor.",
        "macOS: this Python arithmetic is supported; Metal multi-GPU support "
        "is not confirmed by this advisor.",
    ))
    return lines


def parse_gpu_description(value):
    parts = value.split(",")
    if len(parts) != 3 or not parts[0].strip():
        raise ValueError(
            "GPU description must be NAME,FREE_VRAM_MIB,BANDWIDTH_GBPS")
    try:
        free_vram_mib = float(parts[1])
        bandwidth_gbps = float(parts[2])
    except ValueError:
        raise ValueError(
            "GPU free VRAM and bandwidth must be numbers")
    return {"name": parts[0].strip(), "free_vram_mib": free_vram_mib,
            "bandwidth_gbps": bandwidth_gbps}


def _number_arg(name, value):
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        raise ValueError("%s must be a number in bytes" % name)


def _read_input_file(path):
    with open(path, "r", encoding="utf-8") as source:
        data = json.load(source)
    if not isinstance(data, dict):
        raise ValueError("JSON input must be an object")
    gpus = data.get("gpus")
    if not isinstance(gpus, list):
        raise ValueError("JSON input must contain a gpus list")
    return gpus, data.get("model_bytes"), data.get("kv_bytes")


def render_report(result, sensor, message=None):
    lines = os_explanation(sensor)
    lines.extend((
        "Read-only arithmetic advice from caller-supplied descriptions only.",
        "No GPU inventory or query was performed; no second GPU is assumed.",
        "No engine was started and no split was applied. Stock weights only.",
        "No measured speedup is claimed.",
        "output-neutral; untested on hardware",
    ))
    if message:
        lines.append(message)
    if result is not None:
        lines.append("Tensor split %s: %s" %
                     (result["decision"], result["reason"]))
        if result["offered"]:
            lines.append("Proposed --tensor-split: %s" %
                         result["tensor_split"])
            lines.append("Shares (MiB): %s" %
                         ", ".join("%.1f" % amount
                                   for amount in result["shares_mib"]))
            lines.append("Default candidate: --split-mode layer. "
                         "The row mode is only a candidate to measure.")
    return "\n".join(lines)


def cmd_tensor_split(args, os_sensor=None, out=None):
    """Print an arithmetic proposal without consulting any GPU or engine."""
    stream = out if out is not None else sys.stdout
    sensor = os_sensor_without_gpu_probe(os_sensor)
    gpu_args = getattr(args, "gpu", None) or []
    model_arg = getattr(args, "model_bytes", None)
    kv_arg = getattr(args, "kv_bytes", None)
    input_path = getattr(args, "input_json", None)
    message = None

    try:
        if input_path:
            if gpu_args or model_arg is not None or kv_arg is not None:
                raise ValueError(
                    "--input-json cannot be combined with --gpu, --model-bytes, or --kv-bytes")
            gpus, model_bytes, kv_bytes = _read_input_file(input_path)
        else:
            gpus = [parse_gpu_description(item) for item in gpu_args]
            model_bytes = _number_arg("--model-bytes", model_arg)
            kv_bytes = _number_arg("--kv-bytes", kv_arg)

        if len(gpus) >= 2 and (model_bytes is None or kv_bytes is None):
            raise ValueError(
                "two or more GPU descriptions require both --model-bytes and --kv-bytes")
        if model_bytes is None:
            model_bytes = 0
        if kv_bytes is None:
            kv_bytes = 0
        result = tensor_split.propose(gpus, model_bytes, kv_bytes)
        if not input_path and not gpu_args and model_arg is None and kv_arg is None:
            message = (
                "Inputs needed: provide repeated --gpu NAME,FREE_VRAM_MIB,"
                "BANDWIDTH_GBPS values plus --model-bytes and --kv-bytes, "
                "or use --input-json with gpus, model_bytes, and kv_bytes.")
        print(render_report(result, sensor, message), file=stream)
        return 0
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
        print(render_report(
            None, sensor, "error: %s" % error), file=stream)
        return 2
