"""Read-only CLI for the Update 2 auto-fit planner.

Reads a caller-supplied GGUF header and tensor-info metadata, then reuses
autofit.plan and autofit.render_plan. It does not launch an engine, run a
measured check, change a setting, or edit model weights.
"""
import math
import os
import struct
import sys

from . import autofit, oslayer

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE
CONFIRMED_OS = ("linux", "windows", "macos")

NEEDS_INPUTS = (
    "Inputs needed: --model PATH for a caller-supplied GGUF file, "
    "--vram-mib MIB for total GPU memory, and --cap-gib GIB for the "
    "memory cap. Optional: --total-ram-mib MIB and --context TOKENS. "
    "Saint does not search for a model or invent missing hardware values."
)

OS_DIFFERENCES = (
    "  Expert-layer split: Linux CUDA and CPU-offload builds may accept the "
    "printed llama.cpp placement flags; Windows support depends on its "
    "llama.cpp build; macOS Metal and unified memory do not map cleanly to "
    "a separate VRAM/CPU split.",
    "  KV type and context: the planner compares the same cache-size "
    "estimates on all systems; Linux and Windows llama.cpp builds may "
    "support the printed cache flags, while macOS Metal or MLX builds may "
    "differ.",
    "  Load mode and batch: the estimates are planner advice on all systems; "
    "Linux direct-I/O availability depends on the filesystem, Windows "
    "direct-I/O behavior depends on its filesystem and build, and macOS "
    "uses different file and memory behavior.",
    "  SSD MoE streaming and context/quant balance: Linux uses mmap page "
    "cache (Windows uses NTFS mapped-file cache and standby list, macOS "
    "shares unified memory with Metal); Q6_K or Q8_0 pushing extra layers "
    "to CPU causes decode slowdown on all three when VRAM runs out.",
    "  Unknown OS: support cannot be confirmed, so the plan is withheld.",
)


def os_explanation(sensor):
    """Explain detected OS and platform differences for each planner feature."""
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    os_name = sensor.get("os", "unknown")
    lines = ["Auto-fit planner OS notes (read-only advice):"]
    if os_name in CONFIRMED_OS:
        lines.append("  OS detected: " + oslayer.detected_os_phrase(sensor))
    else:
        lines.append("  OS detected: " + UNKNOWN_PHRASE)
    lines.extend(OS_DIFFERENCES)
    return "\n".join(lines)


def _positive_number(value, name):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("%s must be a positive number" % name)
    if not math.isfinite(number) or number <= 0:
        raise ValueError("%s must be a positive number" % name)
    return number


def _positive_context(value):
    if isinstance(value, bool):
        raise ValueError("--context must be a positive integer")
    try:
        context = int(value)
    except (TypeError, ValueError):
        raise ValueError("--context must be a positive integer")
    if isinstance(value, float) and not value.is_integer():
        raise ValueError("--context must be a positive integer")
    if context <= 0:
        raise ValueError("--context must be a positive integer")
    return context


def cmd_autofit(args, sensor=None, out=None, err=None):
    """Print an advice-only auto-fit plan; exit 0 ok, 2 bad or missing input."""
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    sensor = oslayer.detect() if sensor is None else sensor
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    explanation = os_explanation(sensor)

    model = str(getattr(args, "model", None) or "").strip()
    vram = getattr(args, "vram_mib", None)
    cap = getattr(args, "cap_gib", None)
    missing = []
    if not model:
        missing.append("--model PATH")
    if vram is None or not str(vram).strip():
        missing.append("--vram-mib MIB")
    if cap is None or not str(cap).strip():
        missing.append("--cap-gib GIB")
    if missing:
        print("Missing required input: %s." % ", ".join(missing), file=err)
        print(NEEDS_INPUTS, file=err)
        print(explanation, file=err)
        return 2

    try:
        vram_mib = _positive_number(vram, "--vram-mib")
        cap_gib = _positive_number(cap, "--cap-gib")
        total_ram = getattr(args, "total_ram_mib", None)
        total_ram_mib = (None if total_ram is None or not str(total_ram).strip() else
                         _positive_number(total_ram, "--total-ram-mib"))
        raw_context = getattr(args, "context", None)
        context = (None if raw_context is None or not str(raw_context).strip() else
                   _positive_context(raw_context))
        goal = getattr(args, "goal", None)
        goal = str(goal).strip().lower() if goal is not None and str(goal).strip() else None
        if goal is not None and goal != "ssd-moe":
            raise ValueError("unsupported --goal %r (supported: ssd-moe)" % goal)
        big_moe = bool(getattr(args, "big_moe", False))
        if not os.path.isfile(model):
            raise ValueError("GGUF model file is missing or is not a regular file: %s"
                             % model)
        facts = autofit.model_facts_from_gguf(model)
        if sensor.get("os", "unknown") not in CONFIRMED_OS:
            print(explanation, file=out)
            print(UNKNOWN_PHRASE, file=out)
            print("Auto-fit recommendation withheld.", file=out)
            return 0
        plan = autofit.plan(
            facts, vram_mib, cap_gib,
            requested_context=context, total_ram_mib=total_ram_mib,
            goal=goal, big_moe=big_moe)
    except (ValueError, OSError, EOFError, struct.error) as exc:
        print("autofit: %s" % exc, file=err)
        print(NEEDS_INPUTS, file=err)
        print(explanation, file=err)
        return 2

    print(explanation, file=out)
    print("Advice only: no engine launched, no measured run, no settings "
          "changed, and no measured speedup claimed. Stock weights only.",
          file=out)
    print("\n".join(autofit.render_plan(
        plan, technical=bool(getattr(args, "technical", False)))),
        file=out)
    return 0
