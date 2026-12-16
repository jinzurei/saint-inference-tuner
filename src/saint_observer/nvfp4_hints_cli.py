"""Read-only CLI presentation for NVFP4 file hints (Update 2 item 20).

Reuses nvfp4_hints.hint on caller-supplied GPU, compute capability, current
model file, quant, and published NVFP4 file names. Pure name arithmetic: no
network lookup, no GPU probe, no engine start, and no weight download,
conversion, quantization, merge, re-save or edit.
"""
import json
import re
import sys

from . import nvfp4_hints, oslayer

LABEL = nvfp4_hints.LABEL
CAVEAT = nvfp4_hints.CAVEAT
UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE

REQUIRED_FLAGS = ("--gpu-name", "--compute-capability", "--model-file", "--quant")

NEEDS_INPUTS = (
    "Inputs needed: --gpu-name, --compute-capability MAJOR.MINOR, --model-file "
    "and --quant. Optionally repeat --published-nvfp4 FILE for each published "
    "NVFP4 file you already know. Saint never guesses a GPU or searches for files."
)

OS_DIFFERENCES = (
    "Linux: the file-name comparison is pure Python; running a hinted NVFP4 "
    "build uses CUDA server engines such as qwengine, which are built and "
    "tested on Linux with an NVIDIA Blackwell GPU.",
    "Windows: the file-name comparison is pure Python too, but CUDA server "
    "engines such as qwengine are Linux-first and native Windows support is "
    "not confirmed.",
    "macOS: the file-name comparison is pure Python too, but macOS has no "
    "CUDA, so CUDA server engines such as qwengine do not run there.",
    "Unknown OS: support cannot be confirmed, so no engine is recommended.",
)

_CC_RE = re.compile(r"^([0-9]+)\.([0-9]+)$")


def os_sensor_without_gpu_probe(sensor=None):
    """Return OS details without invoking nvidia-smi or any GPU discovery."""
    if isinstance(sensor, dict):
        return sensor
    return oslayer.detect(which=lambda _name: None,
                          read_text=lambda _path: None,
                          run=lambda _argv: None)


def os_explanation(sensor):
    """Per-feature OS notes: detected OS plus Linux, Windows and macOS differences."""
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    os_name = sensor.get("os", "unknown")
    lines = ["OS support for NVFP4 file hints:"]
    if os_name in ("linux", "windows", "macos"):
        lines.append("  " + oslayer.detected_os_phrase(sensor))
    else:
        lines.append("  " + UNKNOWN_PHRASE)
    lines.extend("  " + text for text in OS_DIFFERENCES)
    return "\n".join(lines)


def parse_compute_capability(value):
    """Parse caller-supplied MAJOR.MINOR (for example 12.0) into an int pair."""
    if isinstance(value, (tuple, list)):
        if len(value) != 2 or any(isinstance(v, bool) or not isinstance(v, int) or v < 0
                                  for v in value):
            raise ValueError("compute capability must be a (major, minor) pair "
                             "of non-negative integers, got %r" % (value,))
        return (int(value[0]), int(value[1]))
    if isinstance(value, str):
        match = _CC_RE.match(value.strip())
        if match:
            return (int(match.group(1)), int(match.group(2)))
    raise ValueError("compute capability must be MAJOR.MINOR (for example "
                     "12.0 or 10.0), got %r" % (value,))


def _clean_text(value):
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def build_report(gpu_name=None, compute_capability=None, model_file_name=None,
                 gguf_quant=None, published_nvfp4_files=None, sensor=None):
    """Validate caller inputs and run nvfp4_hints.hint without touching files."""
    gpu = _clean_text(gpu_name)
    model_file = _clean_text(model_file_name)
    quant = _clean_text(gguf_quant)
    published = [f for f in (_clean_text(item) for item in (published_nvfp4_files or ()))
                 if f]

    missing = []
    if gpu is None:
        missing.append("--gpu-name")
    if compute_capability is None:
        missing.append("--compute-capability")
    if model_file is None:
        missing.append("--model-file")
    if quant is None:
        missing.append("--quant")

    cc = parse_compute_capability(compute_capability) if compute_capability is not None else None
    ready = not missing
    result = (nvfp4_hints.hint(gpu, cc, model_file, quant,
                               published_nvfp4_files=published or None)
              if ready else None)
    sensor = sensor if isinstance(sensor, dict) else {"os": "unknown", "features": {}}
    os_name = sensor.get("os", "unknown")
    withheld = os_name not in ("linux", "windows", "macos")
    if withheld and isinstance(result, dict) and result.get("hint"):
        result = dict(result)
        result["hint"] = False
        result["reason"] = (
            "Saint could not confirm support on this machine, so it will not recommend this."
        )
        result.pop("file", None)
        result.pop("matches", None)
    return {
        "read_only": True,
        "stock_weights_only": True,
        "measured_speedup": None,
        "label": LABEL,
        "caveat": CAVEAT,
        "os": os_name,
        "os_confirmed": os_name in ("linux", "windows", "macos"),
        "os_explanation": os_explanation(sensor),
        "inputs_ready": ready,
        "missing_inputs": missing,
        "needs_inputs": None if ready else NEEDS_INPUTS,
        "inputs": {
            "gpu_name": gpu,
            "compute_capability": list(cc) if cc is not None else None,
            "model_file": model_file,
            "quant": quant,
            "published_nvfp4": published,
        },
        "result": result,
    }


def render_text(report):
    """Render the read-only NVFP4 file hint report with the label and caveat."""
    lines = [
        "NVFP4 file hints (read-only, %s)" % report["label"],
        "Stock weights only: nothing is downloaded, converted, quantized, "
        "merged, re-saved or edited; no network search and no GPU query.",
        "",
        report["os_explanation"],
        "",
    ]
    if not report["inputs_ready"]:
        lines.append(report["needs_inputs"])
        lines.append("Missing: %s." % ", ".join(report["missing_inputs"]))
        lines.append("No NVFP4 file hint is offered.")
    else:
        inputs = report["inputs"]
        major, minor = inputs["compute_capability"]
        result = report["result"]
        lines.append("GPU: %s (compute capability %d.%d)" % (inputs["gpu_name"], major, minor))
        lines.append("Current model: %s (quant: %s)" % (inputs["model_file"], inputs["quant"]))
        if report.get("os") not in ("linux", "windows", "macos") and not result.get("hint"):
            lines.append("Recommendation withheld because OS support could not be confirmed.")
            lines.append("No NVFP4 file hint is offered.")
            lines.append("label: %s" % result["label"])
            lines.append("caveat: %s" % CAVEAT)
        elif result["hint"]:
            lines.append("NVFP4 file hint [%s]: %s" % (result["label"], result["file"]))
            lines.append("Base model: %s" % result["base_model"])
            lines.append("Matching published files: %s" % ", ".join(result["matches"]))
            lines.append("caveat: %s" % result["caveat"])
            lines.append(result["never"])
        else:
            lines.append("No NVFP4 file hint: %s" % result["reason"])
            lines.append("label: %s" % result["label"])
            lines.append("caveat: %s" % CAVEAT)
    lines.append("No measured speedup is claimed.")
    return "\n".join(lines)


def cmd_nvfp4_hints(args, sensor=None, out=None, err=None):
    """Entry point for `saint-tuner nvfp4-hints`; exit 0 ok, 2 bad or missing input."""
    stream = out if out is not None else sys.stdout
    err_stream = err if err is not None else sys.stderr
    sensor = os_sensor_without_gpu_probe(sensor)
    raw_cc = getattr(args, "compute_capability", None)
    try:
        cc = parse_compute_capability(raw_cc) if raw_cc is not None else None
        report = build_report(
            gpu_name=getattr(args, "gpu_name", None),
            compute_capability=cc,
            model_file_name=getattr(args, "model_file", None),
            gguf_quant=getattr(args, "quant", None),
            published_nvfp4_files=getattr(args, "published_nvfp4", None),
            sensor=sensor,
        )
    except (TypeError, ValueError) as error:
        print("error: %s" % error, file=err_stream)
        print(os_explanation(sensor), file=err_stream)
        return 2

    if not report["inputs_ready"]:
        print("error: missing required input(s): %s" % ", ".join(report["missing_inputs"]),
              file=err_stream)
        print(NEEDS_INPUTS, file=err_stream)
        print(os_explanation(sensor), file=err_stream)
        return 2

    if getattr(args, "json", False):
        print(json.dumps(report, indent=2, sort_keys=True), file=stream)
    else:
        print(render_text(report), file=stream)
    return 0
