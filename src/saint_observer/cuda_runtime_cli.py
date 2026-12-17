"""Read-only CLI for the CUDA runtime mismatch check (advice only).

Detects whether an engine binary can see the GPU by comparing the libcudart
it resolves via ldd with any bundled libcudart next to the engine, and whether
the engine lists CUDA devices. It never installs a runtime, changes an engine
setting, or runs a benchmark.
"""
import os
import sys

from . import cuda_runtime, oslayer

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE
CONFIRMED_OS = ("linux", "windows", "macos")

OS_DIFFERENCES = (
    "  Linux: engines, bundled libcudart files and ldd resolution use POSIX "
    "paths and local library search; LD_LIBRARY_PATH is honored.",
    "  Windows: bundled CUDA runtime directories and DLLs apply; the ldd "
    "check is not available, so the scan is simulated and the mismatch is "
    "judged from device lists only.",
    "  macOS: bundled CUDA or Metal runtime directories apply; the ldd "
    "check is not available, so the scan is simulated and the mismatch is "
    "judged from device lists only.",
    "  Unknown OS: support cannot be confirmed, so no recommendation is "
    "given.",
)


def os_explanation(sensor):
    """Explain detected OS and platform differences for the CUDA check."""
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    os_name = sensor.get("os", "unknown")
    lines = ["CUDA runtime mismatch check OS notes (read-only advice):"]
    if os_name in CONFIRMED_OS:
        lines.append("  OS detected: " + oslayer.detected_os_phrase(sensor))
    else:
        lines.append("  OS detected: " + UNKNOWN_PHRASE)
    lines.extend(OS_DIFFERENCES)
    return "\n".join(lines)


def _alt_dirs(args):
    bundled = getattr(args, "bundled", None)
    dirs = []
    if bundled:
        dirs.append(os.path.abspath(bundled))
    return dirs


def render_text(result, technical=False):
    """Plain-text rendering of a check result."""
    engine = result.get("engine") or "this engine"
    lines = []
    status = result.get("status")
    total_devices = len(result.get("devices") or [])
    if status == "ok":
        lines.append("CUDA runtime check for %s: the engine lists "
                    "%d CUDA device(s)." % (engine, total_devices))
        for d in result.get("devices") or []:
            lines.append("  %s: %s (%d MiB, %d MiB free)"
                         % (d["id"], d["name"], d["total_mib"], d["free_mib"]))
        lines.append("  No runtime mismatch to fix.")
    elif status == "mismatch":
        system_version = result.get("system_runtime_version")
        bundled_version = result.get("fallback", {}).get("runtime_version")
        lines.append("CUDA runtime check for %s: the engine does not see any "
                    "CUDA device with the system runtime (%s)."
                    % (engine, system_version or "unconfirmed"))
        lines.append("  A bundled CUDA runtime next to the engine works: "
                    "%s (%s)." % (result["fallback"]["lib_dir"],
                                  bundled_version or "unknown"))
        lines.append("  Suggested fix: point LD_LIBRARY_PATH at the bundled "
                    "CUDA runtime directory and re-run the engine, e.g. "
                    "LD_LIBRARY_PATH='%s' %s --list-devices"
                    % (result["fallback"]["lib_dir"], engine))
        for d in result["fallback"].get("devices") or []:
            lines.append("  %s: %s (%d MiB, %d MiB free)"
                         % (d["id"], d["name"], d["total_mib"], d["free_mib"]))
        lines.append("  Advice only: Saint does not change the engine setting, "
                    "install a runtime, or edit the binary.")
    elif status == "no_gpu":
        lines.append("CUDA runtime check for %s: the engine does not list any "
                    "CUDA device." % engine)
        lines.append("  No bundled libcudart directory was supplied, so Saint "
                    "cannot confirm a fix here.")
        lines.append("  Advice: verify the engine build's CUDA support, or "
                    "point LD_LIBRARY_PATH at a working bundled CUDA runtime "
                    "directory and re-run --list-devices.")
    else:
        lines.append("CUDA runtime check for %s could not confirm the "
                    "result." % engine)
        lines.append("  No CUDA devices were listed, and no bundled runtime "
                    "was found.")
    system_cudart = result.get("system_cudart")
    if system_cudart:
        lines.append("  system libcudart: %s %s (resolved via ldd)"
                    % (system_cudart.get("soname"),
                       system_cudart.get("path") or "not found"))
    driver = result.get("driver_version")
    if driver:
        lines.append("  nvidia-smi driver: %s" % driver)
    if technical:
        lines.append("  technical detail, bundled libcudart in the engine "
                    "directory: %s" % (result.get("bundled") or "none"))
        lines.append("  technical detail, ldd resolved libcudart: %s"
                    % (system_cudart or "none"))
    return "\n".join(lines)


def cmd_cuda_runtime_check(args, sensor=None, out=None, err=None):
    """Print an advice-only CUDA runtime mismatch check; exit 0 ok, 2bad input."""
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    sensor = oslayer.detect() if sensor is None else sensor
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    explanation = os_explanation(sensor)

    engine = str(getattr(args, "engine", None) or "").strip()
    if not engine:
        print("Missing required input: --engine PATH.", file=err)
        print("Inputs needed: --engine PATH for a llama.cpp engine binary, "
              "optionally --bundled PATH for a bundled CUDA runtime directory. "
              "Saint does not search for engines or invent missing values.",
              file=err)
        print(explanation, file=err)
        return 2
    if not os.path.isfile(engine):
        print("cuda-runtime-check: engine binary is missing or is not a "
              "regular file: %s" % engine, file=err)
        print(explanation, file=err)
        return 2

    os_name = sensor.get("os", "unknown")
    if os_name not in CONFIRMED_OS:
        print(explanation, file=out)
        print(UNKNOWN_PHRASE, file=out)
        print("CUDA runtime mismatch recommendation withheld.", file=out)
        return 0

    bundled = getattr(args, "bundled", None)
    dirs = _alt_dirs(args)
    engine_dir = os.path.dirname(os.path.abspath(engine))
    if engine_dir not in dirs:
        dirs.append(engine_dir)
    try:
        result = cuda_runtime.check(engine, alt_lib_dirs=dirs, env=None)
    except (OSError, ValueError) as exc:
        print("cuda-runtime-check: %s" % exc, file=err)
        print(explanation, file=err)
        return 2

    print(explanation, file=out)
    print("Advice only: Saint never installs a runtime, changes an engine "
          "setting, or runs a benchmark. Stock engine build only.", file=out)
    print(render_text(result, technical=bool(getattr(args, "technical", False))),
          file=out)
    return 0
