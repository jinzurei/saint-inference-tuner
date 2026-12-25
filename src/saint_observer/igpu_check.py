"""Read-only check for an idle integrated GPU."""
from . import idle_hardware, oslayer


UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE


def detect_os():
    """Detect the OS without querying GPU utilities."""
    return oslayer.detect(which=lambda _name: None, run=lambda _argv: None)


def build_report(probe_result, sensor):
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    notes = oslayer.engine_notes(sensor, ("idle_hardware_probe",))
    lines = ["Integrated GPU check (read-only; no engine started and no GPU touched)",
             *notes]
    supported = (sensor.get("os") == "linux"
                 and (sensor.get("features") or {}).get("idle_hardware_probe") is True)
    if not supported:
        status = "unknown"
        lines.append(UNKNOWN_PHRASE)
    elif (not isinstance(probe_result, dict)
          or not str(probe_result.get("platform", "linux")).lower().startswith("linux")
          or not isinstance(probe_result.get("gpus"), list)):
        status = "unknown"
        lines.append(UNKNOWN_PHRASE)
    else:
        item = next(
            item for item in idle_hardware.build_report(
                probe_result, sensor, accel=[])["items"]
            if item["id"] == "igpu"
        )
        status = item["status"]
        if status == idle_hardware.DETECTED:
            lines.extend((
                item["detail"],
                "It could in principle host a small drafter, but this check did not run a drafter on it.",
            ))
        elif status == idle_hardware.NOT_DETECTED:
            lines.append("No idle integrated GPU was detected.")
        else:
            status = "unknown"
            lines.append(UNKNOWN_PHRASE)
    lay = idle_hardware.ITEM_LAY["igpu"]
    technical = idle_hardware.TECHNICAL["igpu"]
    lines.extend((
        "what: " + lay["what"],
        technical,
        "pros: " + lay["pros"],
        "cons: " + lay["cons"],
        "Stock weights only. No speedup is claimed.",
        "No engine was started, no GPU was touched, and no GPU power or clocks were changed.",
    ))
    return {
        "status": status,
        "os": sensor.get("os", "unknown"),
        "os_notes": notes,
        "lay": dict(lay),
        "technical": technical,
        "lines": lines,
        "advice_only": True,
        "read_only": True,
        "started_nothing": True,
        "changed_nothing": True,
    }


def report(probe_result=None, sensor=None, probe_fn=None):
    """Run the existing idle-hardware probe only after Linux support is confirmed."""
    if sensor is None:
        sensor = detect_os()
    if not isinstance(sensor, dict) or sensor.get("os") != "linux" \
            or (sensor.get("features") or {}).get("idle_hardware_probe") is not True:
        return build_report(probe_result, sensor)
    if probe_result is None:
        probe_result = (probe_fn or idle_hardware.silicon_probe.probe)()
    return build_report(probe_result, sensor)


def render_text(result):
    return "\n".join(result["lines"])
