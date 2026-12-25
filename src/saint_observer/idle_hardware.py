"""
saint_observer.idle_hardware

Idle hardware report: ADVICE ONLY. Says whether an idle integrated GPU, an NPU, an Optane
drive or a second discrete GPU was detected, and what each one could be used for. It starts
nothing, changes no setting, opens no file for writing and never runs sudo. Detection goes
through the read-only silicon probe and the OS sensor, and both are injectable so tests
never touch the real machine.

Rules baked in:
  * No speedup is claimed. Every item says the benefit is not measured.
  * Unknown means unavailable: when support could not be confirmed, the item says so and
    is never recommended.
  * Stock weights only. Nothing here edits or swaps a model file.
  * Non-Linux: the probe reads Linux sysfs and lsblk, so on Windows and macOS the report
    explains the OS difference and does not guess.
"""
import os

from . import oslayer, silicon_probe

ITEM_IDS = ("igpu", "npu", "optane", "second_gpu")

NOT_MEASURED = ("Saint has not measured any speedup from this on your machine, so none is "
                "promised. Measure before you keep it.")

DETECTED = "detected"
NOT_DETECTED = "not_detected"
UNKNOWN = "unknown"

TITLES = {
    "igpu": "Idle integrated GPU",
    "npu": "NPU (neural processing unit)",
    "optane": "Optane drive",
    "second_gpu": "Second discrete GPU",
}

USES = {
    "igpu": ("It could host a small drafter model for speculative decoding while the main GPU "
             "runs the big model. This is an idea to test, not a built feature."),
    "npu": ("It could in principle run a small drafter or a background helper, but only with a "
            "vendor runtime that Saint does not ship. Saint has no NPU engine adapter and will "
            "not start anything on it."),
    "optane": ("It could hold cold expert weights or a read-mostly tier of stock weights, which "
               "is low latency storage rather than compute."),
    "second_gpu": ("It could hold a drafter model or part of the KV cache so the main GPU keeps "
                   "its memory for the big model."),
}

CAUTION = {
    "igpu": ("An integrated GPU shares system memory bandwidth with the CPU, so it can compete "
             "with CPU-offloaded experts."),
    "npu": "NPU runtimes differ by vendor and may not accept the model formats Saint works with.",
    "optane": ("If the drive is in use as swap, Saint will not change that; you would have to "
               "free it yourself first."),
    "second_gpu": ("Traffic between the two GPUs crosses PCIe, which can eat the gain; it also "
               "adds power draw and heat."),
}

NPU_LAY = {
    "what": ("A neural processing unit (NPU) is a low-power AI chip built into some CPUs. "
             "It could in principle run a small draft model, but Saint has no NPU engine "
             "adapter and never starts one."),
    "pros": "Already inside many modern laptops and desktops, sips very little power, and leaves both GPUs and the CPU free for other work.",
    "cons": "Needs a vendor-specific runtime and model format that Saint does not ship, and device visibility depends on the kernel and driver.",
    "who": "People with an NPU-equipped machine who want to know whether one is visible before looking into vendor runtimes.",
}

ITEM_LAY = {
    "igpu": dict(silicon_probe.TIER_LAY["igpu_draft"]),
    "npu": NPU_LAY,
    "optane": dict(silicon_probe.TIER_LAY["optane_cold_experts"]),
    "second_gpu": dict(silicon_probe.TIER_LAY["second_gpu_draft_kv"]),
}

TECHNICAL = {
    "igpu": ("Technical: an integrated GPU shares the CPU's DDR memory controller instead of "
             "dedicated GDDR VRAM. A runtime could place a small draft model there to propose "
             "tokens for the discrete GPU to verify, but its reads and writes compete with "
             "CPU-offloaded MoE experts for the same DDR5 bandwidth."),
    "npu": ("Technical: on Linux 6.2 and newer, NPUs appear as /sys/class/accel entries backed "
            "by a vendor driver. Using one for drafting requires a vendor compiler and runtime "
            "to execute the draft network; Saint only reads the device name and driver."),
    "optane": ("Technical: 3D XPoint Optane drives answer small random reads in roughly 10 "
               "microseconds at queue depth 1, far below NAND flash, and tolerate heavy write "
               "wear. That lowers the stall time when an MoE engine fetches cold expert slices "
               "that missed the VRAM and RAM caches."),
    "second_gpu": ("Technical: a second discrete GPU contributes its own VRAM and memory "
                   "bandwidth for a draft model or KV-cache shards, keeping spill traffic off "
                   "the main card. Cross-card logits or KV transfers each step still traverse "
                   "the PCIe link, which can cap the net benefit."),
}

def _os_notes(sensor):
    os_name = (sensor or {}).get("os", "unknown")
    features = dict((sensor or {}).get("features") or {})
    confirmed_sensor = {"os": os_name, "chip": (sensor or {}).get("chip"),
                        "wsl": (sensor or {}).get("wsl", False),
                        "features": features}
    return [oslayer.detected_os_phrase(confirmed_sensor),
            *oslayer.engine_notes(confirmed_sensor, ("idle_hardware_probe",))]


def read_accel(sys_root="/sys", listdir=None, realpath=None, exists=None):
    """Read-only: list accelerator class devices (NPUs show up here on Linux 6.2 and newer).
    Returns None when the accel class does not exist, so the caller can say it could not tell."""
    listdir = listdir or os.listdir
    realpath = realpath or os.path.realpath
    exists = exists or os.path.isdir
    accel_dir = os.path.join(sys_root, "class", "accel")
    if not exists(accel_dir):
        return None
    try:
        names = sorted(n for n in listdir(accel_dir) if n.startswith("accel"))
    except OSError:
        return None
    out = []
    for n in names:
        driver = ""
        try:
            driver = os.path.basename(realpath(os.path.join(accel_dir, n, "device", "driver")))
        except OSError:
            driver = ""
        out.append({"name": n, "driver": driver})
    return out


def _item(item_id, status, detail, sensor, extra_note=""):
    detected = status == DETECTED
    os_name = (sensor or {}).get("os", "unknown")
    item = {
        "id": item_id,
        "title": TITLES[item_id],
        "status": status,
        "detail": detail,
        "recommended": detected,
        "could_be_used_for": USES[item_id] if detected else "",
        "caution": CAUTION[item_id] if detected else "",
        "speedup": NOT_MEASURED if detected else "",
        "lay": dict(ITEM_LAY[item_id]),
        "technical": TECHNICAL[item_id],
        "os_note": "\n".join(_os_notes(sensor or {"os": os_name})),
        "advice_only": True,
    }
    if status == UNKNOWN:
        item["detail"] = detail or oslayer.UNKNOWN_PHRASE
        item["unavailable"] = True
    if extra_note:
        item["note"] = extra_note
    return item


def build_report(probe_result, sensor, accel=None):
    """Pure function: turn a probe result, an OS sensor dict and the accel list into the report."""
    os_name = (sensor or {}).get("os", "unknown")
    if os_name not in ("linux", "windows", "macos"):
        os_name = "unknown"
    items = []
    features = (sensor or {}).get("features")
    if isinstance(features, dict) and "idle_hardware_probe" not in features:
        # A caller-supplied sensor without this feature key keeps the older
        # rule: the probe is supported on Linux only.
        supported = os_name == "linux"
    else:
        supported = oslayer.available(features, "idle_hardware_probe")
    if (os_name != "linux" or not supported or not probe_result
            or not str(probe_result.get("platform", "linux")).startswith("linux")):
        for item_id in ITEM_IDS:
            items.append(_item(item_id, UNKNOWN, oslayer.UNKNOWN_PHRASE, sensor))
    else:
        gpus = probe_result.get("gpus", []) or []
        disks = probe_result.get("disks", []) or []
        notes = probe_result.get("notes", []) or []
        discrete = [g for g in gpus if g.get("kind") == "discrete"]
        integrated = [g for g in gpus if g.get("kind") == "integrated"]
        # iGPU: idle only when a discrete GPU does the main work.
        if integrated and discrete:
            g = integrated[0]
            items.append(_item("igpu", DETECTED, "Integrated GPU %s (%s) next to %d discrete GPU(s); "
                               "it is idle as far as Saint can tell, since Saint does not start work on it."
                               % (g.get("name") or g.get("driver") or g.get("card"), g.get("card", ""), len(discrete)),
                               sensor))
        elif integrated:
            items.append(_item("igpu", NOT_DETECTED, "The integrated GPU is the only GPU, so it is not idle.",
                               sensor))
        elif not gpus and any("nvidia-smi" in n or "drm" in n for n in notes):
            items.append(_item("igpu", UNKNOWN, "", sensor))
        else:
            items.append(_item("igpu", NOT_DETECTED, "No integrated GPU found next to a discrete GPU.", sensor))
        # NPU
        if accel is None:
            items.append(_item("npu", UNKNOWN,
                               oslayer.UNKNOWN_PHRASE + " This kernel does not list /sys/class/accel, "
                               "so Saint cannot tell whether an NPU exists. It will not recommend this.",
                               sensor))
        elif accel:
            a = accel[0]
            items.append(_item("npu", DETECTED, "Accelerator device %s with driver %s."
                               % (a.get("name", ""), a.get("driver") or "unknown"), sensor))
        else:
            items.append(_item("npu", NOT_DETECTED, "No accelerator device listed in /sys/class/accel.", sensor))
        # Optane
        if any("lsblk" in n for n in notes) and not disks:
            items.append(_item("optane", UNKNOWN, "", sensor))
        else:
            optanes = [d for d in disks if d.get("class") == "optane"]
            if optanes:
                d = optanes[0]
                swap = [x for x in optanes if x.get("in_swap")]
                detail = "%d Optane drive(s), for example /dev/%s (%s)." % (
                    len(optanes), d.get("name", ""), d.get("model", "").strip())
                if swap:
                    detail += " %d currently in swap." % len(swap)
                items.append(_item("optane", DETECTED, detail, sensor))
            else:
                items.append(_item("optane", NOT_DETECTED, "No Optane drive found.", sensor))
        # Second GPU
        if len(discrete) >= 2:
            g = discrete[1]
            items.append(_item("second_gpu", DETECTED, "%d discrete GPUs; the second is %s (%s)."
                               % (len(discrete), g.get("name") or g.get("driver"), g.get("card", "")), sensor))
        elif not gpus and any("nvidia-smi" in n or "drm" in n for n in notes):
            items.append(_item("second_gpu", UNKNOWN, "", sensor))
        else:
            items.append(_item("second_gpu", NOT_DETECTED, "Fewer than two discrete GPUs found.", sensor))
    return {
        "advice_only": True,
        "started_nothing": True,
        "changed_nothing": True,
        "os": os_name,
        "os_note": "\n".join(_os_notes(sensor or {"os": "unknown"})),
        "os_notes": _os_notes(sensor or {"os": "unknown"}),
        "items": items,
        "lines": render_lines({"os_note": "\n".join(_os_notes(sensor or {"os": "unknown"})),
                               "os_notes": _os_notes(sensor or {"os": "unknown"}), "items": items}),
    }


def report(probe_result=None, sensor=None, accel="read", sys_root="/sys"):
    """Run the read-only probes (unless injected) and return the advice-only report."""
    if sensor is None:
        sensor = oslayer.detect()
    if (probe_result is None and isinstance(sensor, dict)
            and sensor.get("os") == "linux"
            and oslayer.available(sensor.get("features"), "idle_hardware_probe")):
        probe_result = silicon_probe.probe(sys_root=sys_root)
    if accel == "read":
        accel = (read_accel(sys_root)
                 if isinstance(sensor, dict) and sensor.get("os") == "linux"
                 and oslayer.available(sensor.get("features"), "idle_hardware_probe")
                 else None)
    return build_report(probe_result, sensor, accel)


def render_lines(rep):
    lines = ["Idle hardware (advice only: Saint started nothing and changed nothing)",
             *rep.get("os_notes", [rep.get("os_note", "")])]
    for it in rep.get("items", []):
        label = {DETECTED: "detected", NOT_DETECTED: "not detected",
                 UNKNOWN: "could not confirm"}[it["status"]]
        lines.append("%s: %s" % (it["title"], label))
        if it.get("detail"):
            lines.append("  " + it["detail"])
        if it["status"] == DETECTED:
            lines.append("  could be used for: " + it["could_be_used_for"])
            lines.append("  caution: " + it["caution"])
            lines.append("  speedup: " + it["speedup"])
        elif it["status"] == UNKNOWN:
            lines.append("  Not recommended: unknown means unavailable.")
        lay = it["lay"]
        lines.append("  what: " + lay["what"])
        lines.append("  " + it["technical"])
        lines.append("  pros: " + lay["pros"])
        lines.append("  cons: " + lay["cons"])
    return lines


def render_text(rep):
    return "\n".join(rep["lines"])
