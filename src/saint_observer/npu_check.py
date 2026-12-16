"""Read-only NPU inventory. This check reads accelerator metadata only."""
from . import idle_hardware, oslayer


def detect_os():
    """Detect the OS without querying GPU utilities."""
    return oslayer.detect(which=lambda _name: None, run=lambda _argv: None)


def build_report(sensor, accel):
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    status = (sensor.get("features") or {}).get("npu_check", "unknown")
    notes = oslayer.engine_notes(sensor, ("npu_check",))
    lines = ["NPU check (read-only; no engine started and no GPU or NPU touched)",
             *notes]
    if status is not True:
        lines.extend(["NPU: could not confirm",
                      oslayer.UNKNOWN_PHRASE])
    elif accel is None:
        lines.extend(["NPU: could not confirm",
                      oslayer.UNKNOWN_PHRASE])
    elif accel:
        for device in accel:
            name = device.get("name") or "unnamed accelerator"
            driver = device.get("driver") or "unknown driver"
            lines.append("NPU detected: %s (driver %s)." % (name, driver))
        lines.append(
            "It could in principle run a small drafter, but Saint has no NPU engine "
            "adapter and did not run one.")
    else:
        lines.append("No NPU was detected.")
    lay = idle_hardware.ITEM_LAY["npu"]
    technical = idle_hardware.TECHNICAL["npu"]
    lines.extend((
        "what: " + lay["what"],
        technical,
        "pros: " + lay["pros"],
        "cons: " + lay["cons"],
        "This check makes no speedup claim.",
    ))
    return {"os": sensor.get("os", "unknown"),
            "status": "detected" if status is True and accel else
                      "not_detected" if status is True and accel == [] else "unknown",
            "accel": accel, "os_notes": notes, "lines": lines,
            "lay": dict(lay), "technical": technical,
            "started_nothing": True, "changed_nothing": True}


def report(sensor=None, accel="read", sys_root="/sys"):
    """Read the accelerator class when supported; all inputs are injectable."""
    if sensor is None:
        sensor = detect_os()
    if accel == "read":
        if (sensor or {}).get("os") == "linux":
            accel = idle_hardware.read_accel(sys_root=sys_root)
        else:
            accel = None
    return build_report(sensor, accel)


def render_text(report):
    return "\n".join(report["lines"])
