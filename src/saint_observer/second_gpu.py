"""Read-only inventory of discrete GPUs for second-GPU advice."""

from . import oslayer, silicon_probe

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE

OS_NOTES = (
    "Linux: reads GPU devices through sysfs and NVIDIA names through nvidia-smi; it starts nothing.",
    "Windows: this check does not query Windows GPU APIs, so it cannot confirm support.",
    "macOS: this check does not query macOS GPU APIs, so it cannot confirm support.",
)

SECOND_GPU_LAY = dict(silicon_probe.TIER_LAY["second_gpu_draft_kv"])

SECOND_GPU_TECHNICAL = (
    "Technical: a second discrete GPU adds dedicated VRAM and memory bandwidth that can "
    "host a draft model for speculative decoding or hold KV-cache shards. Tensor or logit "
    "exchanges each step cross the PCIe link between cards, so PCIe generation and lane "
    "width limit the net benefit."
)


def os_notes(sensor=None):
    if sensor is None:
        sensor = oslayer.detect()
    detected = (oslayer.detected_os_phrase(sensor)
                if isinstance(sensor, dict) else UNKNOWN_PHRASE)
    feature = (sensor.get("features") or {}).get("idle_hardware_probe", "unknown") \
        if isinstance(sensor, dict) else "unknown"
    notes = ["Second GPU check OS notes (%s)" % detected]
    if not isinstance(sensor, dict) or sensor.get("os") != "linux" or feature is not True:
        notes.append(UNKNOWN_PHRASE)
    return [*notes, *OS_NOTES]


def _gpu_name(gpu):
    name = gpu.get("name") or gpu.get("vendor") or gpu.get("driver") \
        or "unnamed discrete GPU"
    card = gpu.get("card")
    return "%s (%s)" % (name, card) if card else name


def build_report(probe_result, sensor):
    """Build a report from injected OS sensor and read-only probe results."""
    os_name = sensor.get("os", "unknown") if isinstance(sensor, dict) else "unknown"
    feature = (sensor.get("features") or {}).get("idle_hardware_probe", "unknown") \
        if isinstance(sensor, dict) else "unknown"
    notes = os_notes(sensor)
    unknown = (
        os_name != "linux" or feature is not True
        or not isinstance(probe_result, dict)
        or not str(probe_result.get("platform", "linux")).lower().startswith("linux")
        or not isinstance(probe_result.get("gpus"), list)
    )
    if unknown:
        lines = list(notes)
        if UNKNOWN_PHRASE not in lines:
            lines.insert(0, UNKNOWN_PHRASE)
        status = "unknown"
        gpus = []
    else:
        gpus = [gpu for gpu in probe_result["gpus"]
                if isinstance(gpu, dict) and gpu.get("kind") == "discrete"]
        lines = ["Second GPU check (read-only).", *notes]
        if gpus:
            lines.append("Detected discrete GPUs: %d." % len(gpus))
            lines.append("Main GPU (first detected discrete GPU): %s."
                         % _gpu_name(gpus[0]))
        else:
            lines.append("Detected discrete GPUs: none.")
        if len(gpus) >= 2:
            for index, gpu in enumerate(gpus[1:], 2):
                lines.append("Secondary GPU %d: %s." % (index, _gpu_name(gpu)))
            lines.append(
                "A secondary GPU could hold a drafter or part of the KV cache.")
            status = "detected"
        else:
            lines.append("A second discrete GPU was not detected.")
            status = "not_detected"
    lines.extend((
        "what: " + SECOND_GPU_LAY["what"],
        SECOND_GPU_TECHNICAL,
        "pros: " + SECOND_GPU_LAY["pros"],
        "cons: " + SECOND_GPU_LAY["cons"],
        "No speedup is claimed. Stock weights only.",
        "No engine was started, and no GPU power or clocks were changed.",
    ))
    return {
        "status": status,
        "os": os_name,
        "gpus": gpus,
        "main_gpu": _gpu_name(gpus[0]) if gpus else None,
        "secondary_gpus": [_gpu_name(gpu) for gpu in gpus[1:]],
        "os_notes": notes,
        "lay": dict(SECOND_GPU_LAY),
        "technical": SECOND_GPU_TECHNICAL,
        "lines": lines,
        "advice_only": True,
        "read_only": True,
        "started_nothing": True,
        "changed_nothing": True,
    }


def report(probe_result=None, sensor=None, probe_fn=None):
    """Run the injectable read-only probe only after Linux support is confirmed."""
    if sensor is None:
        sensor = oslayer.detect()
    if not isinstance(sensor, dict) or sensor.get("os") != "linux" \
            or (sensor.get("features") or {}).get("idle_hardware_probe") is not True:
        return build_report(probe_result, sensor)
    if probe_result is None:
        probe_result = (probe_fn or silicon_probe.probe)()
    return build_report(probe_result, sensor)


def render_text(result):
    return "\n".join(result["lines"])
