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

OS_NOTES = {
    "linux": ("Saint detected Linux, so it can read /sys/class/drm, /sys/class/accel, lsblk and "
              "nvidia-smi (all read only)."),
    "windows": ("Saint detected Windows. The idle hardware probe reads Linux sysfs and lsblk, so "
                "Saint could not confirm this hardware here and will not recommend it. Windows "
                "exposes it through other tools that Saint does not read yet."),
    "macos": ("Saint detected macOS. The CPU, GPU and Neural Engine on Apple Silicon share one "
              "chip and one pool of unified memory, and the Linux probe does not run here, so "
              "Saint could not confirm an idle separate device and will not recommend one."),
    "unknown": oslayer.UNKNOWN_PHRASE,
}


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


def _item(item_id, status, detail, os_name, extra_note=""):
    detected = status == DETECTED
    item = {
        "id": item_id,
        "title": TITLES[item_id],
        "status": status,
        "detail": detail,
        "recommended": detected,
        "could_be_used_for": USES[item_id] if detected else "",
        "caution": CAUTION[item_id] if detected else "",
        "speedup": NOT_MEASURED if detected else "",
        "os_note": OS_NOTES.get(os_name, OS_NOTES["unknown"]),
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
    if os_name != "linux" or not probe_result or not str(probe_result.get("platform", "linux")).startswith("linux"):
        for item_id in ITEM_IDS:
            items.append(_item(item_id, UNKNOWN, oslayer.UNKNOWN_PHRASE if os_name == "unknown"
                               else "Saint could not confirm support on this OS, so it will not recommend this.",
                               os_name))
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
                               os_name))
        elif integrated:
            items.append(_item("igpu", NOT_DETECTED, "The integrated GPU is the only GPU, so it is not idle.",
                               os_name))
        elif not gpus and any("nvidia-smi" in n or "drm" in n for n in notes):
            items.append(_item("igpu", UNKNOWN, "", os_name))
        else:
            items.append(_item("igpu", NOT_DETECTED, "No integrated GPU found next to a discrete GPU.", os_name))
        # NPU
        if accel is None:
            items.append(_item("npu", UNKNOWN,
                               "Saint could not confirm support: this kernel does not list /sys/class/accel, "
                               "so Saint cannot tell whether an NPU exists. It will not recommend this.",
                               os_name))
        elif accel:
            a = accel[0]
            items.append(_item("npu", DETECTED, "Accelerator device %s with driver %s."
                               % (a.get("name", ""), a.get("driver") or "unknown"), os_name))
        else:
            items.append(_item("npu", NOT_DETECTED, "No accelerator device listed in /sys/class/accel.", os_name))
        # Optane
        if any("lsblk" in n for n in notes) and not disks:
            items.append(_item("optane", UNKNOWN, "", os_name))
        else:
            optanes = [d for d in disks if d.get("class") == "optane"]
            if optanes:
                d = optanes[0]
                swap = [x for x in optanes if x.get("in_swap")]
                detail = "%d Optane drive(s), for example /dev/%s (%s)." % (
                    len(optanes), d.get("name", ""), d.get("model", "").strip())
                if swap:
                    detail += " %d currently in swap." % len(swap)
                items.append(_item("optane", DETECTED, detail, os_name))
            else:
                items.append(_item("optane", NOT_DETECTED, "No Optane drive found.", os_name))
        # Second GPU
        if len(discrete) >= 2:
            g = discrete[1]
            items.append(_item("second_gpu", DETECTED, "%d discrete GPUs; the second is %s (%s)."
                               % (len(discrete), g.get("name") or g.get("driver"), g.get("card", "")), os_name))
        elif not gpus and any("nvidia-smi" in n or "drm" in n for n in notes):
            items.append(_item("second_gpu", UNKNOWN, "", os_name))
        else:
            items.append(_item("second_gpu", NOT_DETECTED, "Fewer than two discrete GPUs found.", os_name))
    return {
        "advice_only": True,
        "started_nothing": True,
        "changed_nothing": True,
        "os": os_name,
        "os_note": OS_NOTES.get(os_name, OS_NOTES["unknown"]),
        "items": items,
        "lines": render_lines({"os_note": OS_NOTES.get(os_name, OS_NOTES["unknown"]), "items": items}),
    }


def report(probe_result=None, sensor=None, accel="read", sys_root="/sys"):
    """Run the read-only probes (unless injected) and return the advice-only report."""
    if sensor is None:
        sensor = oslayer.detect()
    if probe_result is None and sensor.get("os") == "linux":
        probe_result = silicon_probe.probe(sys_root=sys_root)
    if accel == "read":
        accel = read_accel(sys_root) if sensor.get("os") == "linux" else None
    return build_report(probe_result, sensor, accel)


def render_lines(rep):
    lines = ["Idle hardware (advice only: Saint started nothing and changed nothing)",
             rep.get("os_note", "")]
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
    return lines


def render_text(rep):
    return "\n".join(rep["lines"])
