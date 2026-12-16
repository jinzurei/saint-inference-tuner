"""
saint_observer.gpu_unlock

Opt-in GPU power/clock tuning ADVISOR gated by a warning.

The plain `saint-tuner gpu-unlock` command NEVER executes a power or clock
change, NEVER uses sudo, and NEVER tells the user to run a command. After
--i-accept-the-risk it prints a highly detailed report for every detected
GPU and for each component: power limit, core clock, and memory clock.
The interactive CLI UI (`saint-tuner cli-ui`, expert GPU unlock) asks yes
or no for each GPU and each of those parts, and yes or no to undo. Saint
never changes the memory clock and never prints or invents a memory-clock
command.

The listing covers every GPU detected on the machine, NVIDIA or not.
For NVIDIA cards it reports the power limits the card answers with and
the power-limit headroom as a percentage; it never converts that
headroom into a speed percentage. Published power-limit speed results
and published memory/core clock results are listed with their sources
and matched to detected GPUs by name, each labeled with what was
changed. An explicit note is kept when no published result covers the
power-limit unlock being offered. Saint still has no local unlock vs
locked measurement.

Any GPL-2.0 kernel module stays a separate project and is never imported here.

Delete-nothing rule (verbatim): "nothing under the project directories and
nothing derived from measurements is ever deleted, and self-created scratch
is not deleted either. Leave it in place and let /tmp reap itself on reboot.
The rule stays absolute with zero cleanup actions."

Strictly forbidden: any removal of any kind. No file or folder removal commands, unlink,
os.remove, shutil.rmtree, remove-if-exists guards,
list .remove(), or moving files out to empty a folder. Always create a
fresh uniquely named directory instead. Never write to /tmp. No sudo.
No subprocess calls that mutate anything.
"""

import math
import subprocess
import shlex

WARNING_BANNER = (
    "\033[1;31m"
    "WARNING: Changing GPU power limits and clock speeds can crash your system, "
    "cause overheating, void your warranty, and may result in hardware damage. "
    "You must be able to undo changes (rollback) before you proceed. "
    "Proceed only if you fully understand the risks. "
    "You accept full responsibility for any hardware damage, overheating, crashes, "
    "data loss, or a voided warranty from a GPU power or clock change. "
    "Saint never runs power or clock changes in this command, never prints "
    "commands for you to run, and never uses administrator privileges. "
    "The interactive CLI UI asks yes or no for each GPU and each part, and yes or no to undo."
    "\033[0m"
)

GPU_UNLOCK_LAY = {
    "what": (
        "An opt-in advisory layer that reports GPU power limits, core clocks, "
        "memory clocks, and published speed results for every detected GPU. "
        "The plain command prints a detailed per-component report only; the "
        "interactive CLI UI (saint-tuner cli-ui) asks yes or no for each GPU "
        "and each updatable part, and yes or no to undo."
    ),
    "pros": (
        "Shows per-GPU power-limit headroom, core and memory clock limits, "
        "and sourced published results, and provides a yes-or-no undo path "
        "in the CLI UI so changes can be reverted without running sudo commands."
    ),
    "cons": (
        "Overclocking or raising power limits can cause system instability, "
        "thermal throttling, hardware damage, or void the GPU warranty. "
        "Not all GPUs support all tuning parameters, and Saint does not change "
        "the memory clock. The user must accept full responsibility for any "
        "changes they approve."
    ),
    "who": (
        "Local inference users who want to squeeze more performance from "
        "their NVIDIA GPU and understand the risks of modifying power and "
        "clock settings. Not recommended for users who are unfamiliar with "
        "GPU tuning or who rely on their system for critical work."
    ),
}

GPU_UNLOCK_TECHNICAL = (
    "Technical: large-model decode is usually limited by VRAM bandwidth, while prefill "
    "and batched draft verification also use compute. Raising the power limit can stop "
    "power throttling on compute-heavy work, and locking the SM core clock prevents "
    "frequency dips between tokens, but neither adds memory bandwidth. Raising the "
    "memory clock can help bandwidth-bound decode, which is why Saint reports it but "
    "never changes it."
)


def render_lay_lines():
    """Plain lay and technical explanation with pros and cons for gpu-unlock."""
    return [
        "what: " + GPU_UNLOCK_LAY["what"],
        GPU_UNLOCK_TECHNICAL,
        "pros: " + GPU_UNLOCK_LAY["pros"].replace(
            "without running sudo commands",
            "without administrator privileges"),
        "cons: " + GPU_UNLOCK_LAY["cons"],
        "who: " + GPU_UNLOCK_LAY["who"],
    ]


def _default_run(cmd):
    """Default callable that runs a command and returns stdout as a string.

    This is used only for read-only preflight queries. It is injectable
    so tests never touch the real system.
    """
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            return None
        return result.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None


def _default_cards():
    """Read-only listing of DRM GPUs (Linux sysfs) via the silicon probe.

    Returns classify_gpus() rows, or an empty list on any failure or on a
    non-Linux host. This is how an AMD or Intel integrated GPU shows up in
    the gpu-unlock listing next to the NVIDIA cards.
    """
    try:
        from . import silicon_probe
        return silicon_probe.classify_gpus(silicon_probe.read_drm_cards())
    except Exception:
        return []


def power_limit_headroom_pct(current_w, max_w):
    """Power-limit headroom percent: (max - current) / current * 100.

    Returns None when the card does not report a maximum above the current
    limit, or when either value is missing. This is electrical headroom
    only; it is never a speed gain and is never shown as one.
    """
    try:
        current = float(current_w)
        maximum = float(max_w)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(current) or not math.isfinite(maximum) \
            or current <= 0 or maximum <= current:
        return None
    return round((maximum - current) / current * 100.0, 1)


def _reported_number(value):
    """Return a finite reported number, or None when the driver has no value."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def preflight(run=None, cards=None):
    """Query nvidia-smi for GPU info in a read-only fashion.

    Every NVIDIA GPU line is parsed, and non-NVIDIA DRM cards (such as an
    AMD integrated GPU) are added as not tunable entries, so callers can
    list all GPUs on the machine.

    Args:
        run: A callable that accepts a list of strings (the command) and
             returns stdout as a string, or None on failure. Defaults to
             an internal subprocess-based implementation.
        cards: Optional list of classify_gpus() rows for the DRM cards, or
             None to read them from sysfs through the silicon probe.

    Returns:
        A dict with parsed GPU info on success, or {"ok": False, "reason": ...}
        if the tool is missing or output is unparsable. On success the dict
        has a "gpus" list with one entry per detected GPU; the flat first
        NVIDIA GPU keys (name, power_limit_w, ...) are kept for existing
        callers such as plan() and suggest().
    """
    if run is None:
        run = _default_run
    if cards is None:
        cards = _default_cards()

    cmd = [
        "nvidia-smi",
        "--query-gpu=name,driver_version,power.limit,power.default_limit,"
        "power.max_limit,clocks.max.sm,clocks.max.mem",
        "--format=csv,noheader,nounits",
    ]

    def non_nvidia_entries(start_index=0):
        entries = []
        for card in cards or []:
            if (card.get("vendor") or "") == "nvidia":
                continue
            entries.append({
                "index": start_index + len(entries),
                "vendor": card.get("vendor") or "other",
                "tunable": False,
                "name": card.get("name") or card.get("driver") or "GPU",
                "card": card.get("card", ""),
                "kind": card.get("kind", "other"),
            })
        return entries

    output = run(cmd)
    lines = [line.strip() for line in (output or "").strip().splitlines() if line.strip()]
    reason = None
    if output is None:
        reason = "nvidia-smi not found or returned an error"
    elif not lines:
        reason = "nvidia-smi returned empty output"

    nvidia_gpus = []
    for line in lines:
        fields = [f.strip() for f in line.split(",")]
        if len(fields) < 7:
            continue
        if not fields[0]:
            continue
        entry = {
            "index": len(nvidia_gpus),
            "vendor": "nvidia",
            "tunable": True,
            "name": fields[0],
            "driver_version": fields[1] or None,
            "power_limit_w": _reported_number(fields[2]),
            "power_default_limit_w": _reported_number(fields[3]),
            "power_max_limit_w": _reported_number(fields[4]),
            "clocks_max_sm_mhz": _reported_number(fields[5]),
            "clocks_max_mem_mhz": _reported_number(fields[6]),
        }
        entry["power_limit_headroom_pct"] = power_limit_headroom_pct(
            entry["power_limit_w"], entry["power_max_limit_w"])
        nvidia_gpus.append(entry)

    if not nvidia_gpus:
        reason = reason or "Unexpected output format: no parseable GPU lines"
        others = non_nvidia_entries()
        if others:
            return {"ok": True, "gpus": others, "nvidia_count": 0, "reason": reason}
        return {"ok": False, "reason": reason}

    others = non_nvidia_entries(len(nvidia_gpus))

    info = {"ok": True, "gpus": nvidia_gpus + others, "nvidia_count": len(nvidia_gpus)}
    for key, value in nvidia_gpus[0].items():
        if key not in ("index", "vendor", "tunable", "power_limit_headroom_pct"):
            info[key] = value

    return info


def plan(preflight_info, power_limit_w=None, lock_sm_mhz=None):
    """Validate requested tuning parameters and produce advisory commands.

    Args:
        preflight_info: A dict as returned by preflight() with ok=True.
        power_limit_w: Desired power limit in watts (optional).
        lock_sm_mhz: Desired SM clock lock in MHz (optional).

    Returns:
        A dict with:
            "ok": bool
            "reason": str (if not ok)
            "apply": list of command strings to apply changes
            "rollback": list of command strings to revert changes
    """
    if not preflight_info.get("ok", False):
        return {"ok": False, "reason": "Preflight info is not valid"}
    if preflight_info.get("nvidia_count") == 0 or "power_default_limit_w" not in preflight_info:
        return {"ok": False,
                "reason": "No NVIDIA GPU reported by nvidia-smi; non-NVIDIA GPUs cannot be tuned."}

    apply_cmds = []
    rollback_cmds = []

    default_w = preflight_info["power_default_limit_w"]
    max_w = preflight_info["power_max_limit_w"]
    current_w = preflight_info["power_limit_w"]
    max_sm = preflight_info["clocks_max_sm_mhz"]

    # Validate and build power limit command
    if power_limit_w is not None:
        if any(value is None for value in (default_w, max_w, current_w)):
            return {"ok": False,
                    "reason": "Power-limit telemetry is incomplete; no change is recommended"}
        try:
            finite_request = math.isfinite(float(power_limit_w))
        except (TypeError, ValueError):
            finite_request = False
        if not finite_request:
            return {"ok": False,
                    "reason": "Power limit must be a finite number"}
        min_w = default_w * 0.5
        if power_limit_w < min_w:
            return {
                "ok": False,
                "reason": (
                    f"Power limit {power_limit_w}W is below the minimum allowed "
                    f"{min_w}W (50% of default {default_w}W)"
                ),
            }
        if power_limit_w > max_w:
            return {
                "ok": False,
                "reason": (
                    f"Power limit {power_limit_w}W exceeds the maximum allowed {max_w}W"
                ),
            }
        apply_cmds.append(f"sudo nvidia-smi -pl {power_limit_w}")
        rollback_cmds.append(f"sudo nvidia-smi -pl {default_w}")

    # Validate and build clock lock command
    if lock_sm_mhz is not None:
        if max_sm is None:
            return {"ok": False,
                    "reason": "Maximum core-clock telemetry is unavailable; no change is recommended"}
        try:
            finite_request = math.isfinite(float(lock_sm_mhz))
        except (TypeError, ValueError):
            finite_request = False
        if not finite_request:
            return {"ok": False,
                    "reason": "Core clock must be a finite number"}
        if lock_sm_mhz < 0:
            return {"ok": False, "reason": "Clock frequency must be non-negative"}
        if lock_sm_mhz > max_sm:
            return {
                "ok": False,
                "reason": (
                    f"SM clock {lock_sm_mhz} MHz exceeds the maximum {max_sm} MHz"
                ),
            }
        apply_cmds.append(f"sudo nvidia-smi -lgc 0,{lock_sm_mhz}")
        rollback_cmds.append("sudo nvidia-smi -rgc")

    return {
        "ok": True,
        "apply": apply_cmds,
        "rollback": rollback_cmds,
    }


def os_gate(sensor):
    """Decide from an OS sensor dict (oslayer.detect()) whether gpu-unlock is available here.

    Returns {"status": "available" | "unavailable" | "unknown", "lines": [...]}. Only the
    value True means available; unknown means unavailable and is never recommended.
    """
    from . import oslayer
    feats = (sensor or {}).get("features") or {}
    value = feats.get("gpu_unlock", "unknown")
    lines = oslayer.engine_notes(sensor or {"os": "unknown", "features": {}}, ("gpu_unlock",))
    if value is True:
        status = "available"
    elif value is False:
        status = "unavailable"
    else:
        status = "unknown"
    return {"status": status, "lines": lines}


def suggest(info):
    """Read-only suggestion for the web page: raise the power limit to the card's own
    maximum when that is above the current limit. Returns the plan() dict. Nothing is run
    and no speedup is claimed."""
    if not info.get("ok", False):
        return {"ok": False, "reason": "Preflight info is not valid"}
    maximum = info.get("power_max_limit_w")
    current = info.get("power_limit_w")
    if maximum is None or current is None:
        return {"ok": False,
                "reason": "Power-limit telemetry is incomplete; no change is recommended"}
    if maximum > current:
        return plan(info, power_limit_w=info["power_max_limit_w"])
    return {"ok": True, "apply": [], "rollback": []}


NO_MEASURED_SPEEDUP = (
    "Saint has not measured any speedup from these settings on your machine. They may "
    "do nothing for decode speed; they do not change model output."
)

NO_SPEED_MEASUREMENT = (
    "No published speed percentage was found for that case, and Saint has "
    "not measured a speedup on this machine."
)

NOT_TUNABLE_REASON = (
    "gpu-unlock does not apply to this GPU: nvidia-smi cannot tune it. "
    "gpu-unlock only supports NVIDIA GPUs. No speed percentage is given."
)

PUBLISHED_SPEED_RESULTS = (
    {
        "gpu": "RTX 5060 Ti",
        "case": "lower",
        "source": "InventiveHQ",
        "url": "https://www.inventivehq.com/blog/gpu-power-limit-tokens-per-watt",
        "detail": (
            "lowering the cap from the 180 W default to 150 W: generation "
            "81.2 tok/s to 80.4 tok/s, under 1% loss (-1.0%)."
        ),
    },
    {
        "gpu": "RTX 5060 Ti",
        "case": "lower",
        "source": "IVYXON Labo",
        "url": "https://labo.ivyxon.com/rtx5060ti-power-limit",
        "detail": (
            "180 W to 150 W: generation -0.4% to -1.2%, prompt reading "
            "-2.6%. That article says that card's maximum was 198 W."
        ),
    },
    {
        "gpu": "RTX 3090",
        "case": "restore",
        "source": "Caleb Coffie",
        "url": "https://calebcoffie.com/blog/how-much-do-power-limits-affect-llm-benchmark-tok-s",
        "detail": (
            "a card capped at 200 W versus 450 W ran Qwen3.6 27B Q4_K_M at "
            "21.1 versus 38.7 tok/s, +83%. That restores a reduced cap; it "
            "is not a gain from raising a card that is already at its default."
        ),
    },
    {
        "gpu": "RTX 4090",
        "case": "raise",
        "source": "RQLabsAI llama-bench",
        "url": "https://ai.rqlabs.space/blog/benchmark-rtx4090-rtx5090",
        "detail": (
            "raising from the 500 W default toward 600 W left generation "
            "nearly unchanged: +0.03% (Bielik 11B FP16 decode 39.79 tok/s "
            "at 500 W and 39.80 tok/s at 600 W)."
        ),
    },
    {
        "gpu": "RTX 5090",
        "case": "lower",
        "source": "GPUwerk citing llama.cpp discussion",
        "url": "https://gpuwerk.com/blog/rtx-5090-power-limit-llm/",
        "detail": (
            "400 W versus 600 W default: decode -1.4%, prefill -13.8%. "
            "That is lowering from default, not raising above it."
        ),
    },
)

PUBLISHED_CLOCK_RESULTS = (
    {
        "gpu": "RTX 5060 Ti",
        "changed": "memory clock",
        "source": "Basalt 2x RTX 5060 Ti",
        "url": "https://github.com/KimDaeHwan99/basalt-nvfp4-2x5060ti",
        "detail": (
            "memory clock offset +750 MHz (14001 to 14376 MHz) with power "
            "limit left at the 180 W default and small +150/+175 MHz core "
            "clock offsets locked for efficiency: decode +2.1% (118.6 to "
            "121.1 tok/s), Korean text +2.3%, 10K prefill -1.6% (called "
            "noise), one run each; answers stayed 40/40 and tool calls 5/5. "
            "Raising the power limit to 198 W gave only +0.4% prefill, so "
            "that raise was rejected."
        ),
    },
    {
        "gpu": "RTX 5060 Ti",
        "changed": "memory clock",
        "source": "MaciejCwalina home-llm-server",
        "url": "https://github.com/MaciejCwalina/home-llm-server",
        "detail": (
            "4x RTX 5060 Ti VRAM memory clock offset (NVML units, power "
            "limit not changed): offset 0 at 14001 MHz ran 252 tok/s at 1 "
            "session and 554 tok/s at 3 sessions; offset +5000 at "
            "16501 MHz ran 267 and 613 tok/s (about +10% at 3 sessions), "
            "with greedy output identical 6/6; offset +6000 at 17001 MHz "
            "ran 276 and 569 tok/s. Single run per figure (about +/-2-3% "
            "noise)."
        ),
    },
    {
        "gpu": "RTX 5060 Ti",
        "changed": "mixed memory clock, core clock and power limit",
        "source": "thisisspartan NVML overclock gist",
        "url": "https://gist.github.com/thisisspartan/b1d398bd4c3898cc99a96a44d5af1b4c",
        "detail": (
            "memory clock offset +5300 MHz, core (GPC) clock offset "
            "+450 MHz and power limit 182 W: reasoning/thinking 66 to "
            "91.5 tok/s. This mixes memory and core overclocking with a "
            "power limit setting; it is not a power-limit-only percentage."
        ),
    },
    {
        "gpu": "RTX 5060 Ti",
        "changed": "memory clock",
        "source": "Strata community 2x RTX 5060 Ti benchmark",
        "url": "https://git.nkp.pet/okami.mom/strata/ref/main/blob/bench/results/2026-10-02-community-2x5060ti/README.md",
        "detail": (
            "memory clock offset +1500 MHz on both cards (14001 to "
            "15302 MHz) with power limit 90% (162 W) and core clock and "
            "voltage unchanged: decode 8-10% faster (62.9 to 68.2, 56.4 to "
            "61.8 and 56.8 to 61.1 tok/s), prompt reading within about 2%. "
            "Caveat: draft acceptance was also higher and raises decode "
            "speed on its own, so part of the gain may be run-to-run "
            "variation; a +1000 MHz run with the same long-cold acceptance "
            "decoded at 57.0 versus 61.8 tok/s."
        ),
    },
)


def measured_speed_gain_pct(gpu_entry):
    """Local unlock vs locked speed measurement in percent, or None.

    Saint has no local benchmark that records unlock vs locked speed before
    and after a power or clock unlock, so this is always None. Published
    results are cited separately in PUBLISHED_SPEED_RESULTS and
    PUBLISHED_CLOCK_RESULTS. Power-limit headroom is never converted into a
    speed percentage.
    """
    return None


def _normalize_gpu_name(name):
    text = (name or "").strip().lower()
    for prefix in ("nvidia geforce ", "nvidia ", "geforce "):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
    return text


def match_published_results(gpu_name):
    """Published speed entries whose GPU model exactly matches gpu_name."""
    key = _normalize_gpu_name(gpu_name)
    if not key:
        return []
    return [entry for entry in PUBLISHED_SPEED_RESULTS
            if entry["gpu"].lower() == key]


def match_published_clock_results(gpu_name):
    """Published memory/core clock entries whose GPU model matches gpu_name."""
    key = _normalize_gpu_name(gpu_name)
    if not key:
        return []
    return [entry for entry in PUBLISHED_CLOCK_RESULTS
            if entry["gpu"].lower() == key]


def render_published_catalog():
    """Catalog of published power-limit and memory/core clock speed results."""
    lines = ["Published GPU power-limit results (cited, not measured by Saint):"]
    for entry in PUBLISHED_SPEED_RESULTS:
        lines.append("  %s (%s): %s Source: %s"
                     % (entry["gpu"], entry["source"], entry["detail"],
                        entry["url"]))
    lines.append("")
    lines.append(
        "Published GPU memory and core clock results (cited, not measured by "
        "Saint; not power-limit gains):")
    for entry in PUBLISHED_CLOCK_RESULTS:
        lines.append("  published %s (%s, %s): %s Source: %s"
                     % (entry["changed"], entry["gpu"], entry["source"],
                        entry["detail"], entry["url"]))
    return lines


def _published_lines_for_gpu(gpu):
    name = gpu.get("name") or "GPU"
    matches = match_published_results(name)
    clock_matches = match_published_clock_results(name)
    if not matches and not clock_matches:
        return ["  speed: " + NO_SPEED_MEASUREMENT]

    lines = []
    for entry in matches:
        lines.append("  published (%s, %s): %s Source: %s"
                     % (entry["gpu"], entry["source"], entry["detail"],
                        entry["url"]))

    current = gpu.get("power_limit_w")
    default = gpu.get("power_default_limit_w")
    maximum = gpu.get("power_max_limit_w")
    raising_above_default = (
        current is None or default is None or current >= default)
    if not raising_above_default and current is not None and default is not None:
        lines.append(
            "  speed case: raising %.0f W to %.0f W restores a reduced cap "
            "toward the default." % (current, default))
        if not any(entry["case"] == "restore" for entry in matches):
            lines.append("  speed: " + NO_SPEED_MEASUREMENT)
    elif _normalize_gpu_name(name) == "rtx 5060 ti":
        current_txt = "%.0f" % current if current is not None else "unknown"
        max_txt = "%.0f" % maximum if maximum is not None else "unknown"
        lines.append(
            "  speed case: the published RTX 5060 Ti power-limit tests above "
            "lowered the limit. They do not measure raising it from %s W "
            "toward %s W. " % (current_txt, max_txt) + NO_SPEED_MEASUREMENT)
    elif matches and not any(entry["case"] == "raise" for entry in matches):
        lines.append("  speed: " + NO_SPEED_MEASUREMENT)

    for entry in clock_matches:
        lines.append("  published %s (%s, %s): %s Source: %s"
                     % (entry["changed"], entry["gpu"], entry["source"],
                        entry["detail"], entry["url"]))
    return lines


def _fmt_w(value):
    return ("%.0f W" % value) if value is not None else "not reported"


def _render_one_gpu(gpu, number):
    name = gpu.get("name") or "GPU"
    label = "GPU %d: %s" % (number, name)
    extras = []
    if gpu.get("card"):
        extras.append(str(gpu.get("card")))
    if gpu.get("driver_version"):
        extras.append("driver " + str(gpu.get("driver_version")))
    elif not gpu.get("tunable") and gpu.get("kind"):
        extras.append(str(gpu.get("kind")))
    if extras:
        label += " (" + ", ".join(extras) + ")"

    if not gpu.get("tunable"):
        return [label, "  " + NOT_TUNABLE_REASON]

    lines = [label]
    current = gpu.get("power_limit_w")
    default = gpu.get("power_default_limit_w")
    maximum = gpu.get("power_max_limit_w")
    if current is not None or default is not None or maximum is not None:
        lines.append("  power limit: current %s, default %s, maximum %s"
                     % (_fmt_w(current), _fmt_w(default), _fmt_w(maximum)))
    headroom = gpu.get("power_limit_headroom_pct")
    if headroom is not None and current is not None and maximum is not None:
        lines.append(
            "  power-limit headroom: %.1f%% (from %.0f W up to %.0f W). This "
            "is electrical headroom, not a measured speed gain."
            % (headroom, current, maximum))
    else:
        lines.append("  power-limit headroom: none reported above the current limit.")
    lines.extend(_published_lines_for_gpu(gpu))
    return lines


def _gpu_entries(info):
    gpus = (info or {}).get("gpus") or []
    if not gpus and (info or {}).get("ok"):
        # Older flat preflight dict without a "gpus" list: list the one GPU.
        return [{
            "index": 0, "vendor": "nvidia", "tunable": True,
            "name": info.get("name") or "NVIDIA GPU",
            "driver_version": info.get("driver_version"),
            "power_limit_w": info.get("power_limit_w"),
            "power_default_limit_w": info.get("power_default_limit_w"),
            "power_max_limit_w": info.get("power_max_limit_w"),
            "power_limit_headroom_pct": power_limit_headroom_pct(
                info.get("power_limit_w"), info.get("power_max_limit_w")),
            "clocks_max_sm_mhz": info.get("clocks_max_sm_mhz"),
            "clocks_max_mem_mhz": info.get("clocks_max_mem_mhz"),
        }]
    return gpus


def render_gpu_lines(info):
    """Read-only listing lines: every detected GPU, its power facts when the
    card reports them, matched published power-limit and clock results, and
    the catalog of published speed percentages. Power-limit headroom stays
    labeled as headroom, never as a speed gain."""
    gpus = _gpu_entries(info)
    if not gpus:
        return []
    lines = ["GPUs detected on this machine: %d" % len(gpus)]
    for number, gpu in enumerate(gpus, 1):
        lines.extend(_render_one_gpu(gpu, number))
    lines.append("")
    lines.extend(render_published_catalog())
    return lines


def _fmt_plain(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number == int(number):
        return str(int(number))
    return str(number)


def _fmt_mhz(value):
    return ("%.0f MHz" % value) if value is not None else "not reported"


def _indent_published(lines):
    out = []
    for line in lines:
        out.append("     " + line.strip() if line.startswith("  ") else "     " + line)
    return out


def _render_power_component(gpu, number, power_limit_w=None):
    name = gpu.get("name") or "GPU"
    current = gpu.get("power_limit_w")
    default = gpu.get("power_default_limit_w")
    maximum = gpu.get("power_max_limit_w")
    lines = ["  1. Power limit"]
    if current is None or default is None or maximum is None:
        lines.append("     Reported: current %s, default %s, maximum %s."
                     % (_fmt_w(current), _fmt_w(default), _fmt_w(maximum)))
        lines.append(
            "     Some power-limit values were not reported, so Saint will "
            "not recommend a power-limit change.")
    else:
        lines.append("     Reported: current %s, default %s, maximum %s."
                     % (_fmt_w(current), _fmt_w(default), _fmt_w(maximum)))
        lines.append(
            "     Valid range checked by Saint: %.0f W (half of the %.0f W "
            "default) up to %.0f W (card maximum)."
            % (default * 0.5, default, maximum))
        if power_limit_w is not None:
            lines.append(
                "     Command-line request: --power-limit %s W (validated "
                "against the first NVIDIA card)."
                % _fmt_plain(power_limit_w))
        if maximum <= current:
            lines.append(
                "     No power-limit raise is needed: the card is already at "
                "its maximum of %.0f W." % maximum)
        else:
            lines.append(
                "     Available update: raise the power limit from %.0f W to "
                "%.0f W, or keep the current limit." % (current, maximum))
        headroom = gpu.get("power_limit_headroom_pct")
        if headroom is not None:
            lines.append(
                "     Power-limit headroom: %.1f%% (from %.0f W up to %.0f W). "
                "This is electrical headroom, not a measured speed gain."
                % (headroom, current, maximum))
        else:
            lines.append(
                "     Power-limit headroom: none reported above the current "
                "limit. Headroom is never a measured speed gain.")
    power_lines = [line for line in _published_lines_for_gpu(gpu)
                   if "memory clock" not in line and "core clock" not in line]
    lines.extend(_indent_published(power_lines))
    lines.append(
        "     In `saint-tuner cli-ui`: you answer yes or no to the power "
        "limit on GPU %d (%s)." % (number, name))
    lines.append(
        "     Undo: after a yes that changes the power limit, the CLI UI asks "
        "yes or no to undo and restore the reported default (%s)."
        % _fmt_w(default))
    return lines


def _render_core_component(gpu, number, lock_sm_mhz=None):
    name = gpu.get("name") or "GPU"
    max_sm = gpu.get("clocks_max_sm_mhz")
    lines = ["  2. Core clock"]
    if max_sm is None:
        lines.append("     Reported maximum core (SM) clock: not reported.")
        lines.append(
            "     The maximum core clock was not reported, so Saint will not "
            "recommend a core-clock lock.")
    else:
        lines.append("     Reported maximum core (SM) clock: %.0f MHz." % max_sm)
        if lock_sm_mhz is not None:
            lines.append(
                "     Command-line request: --lock-sm %s MHz (validated "
                "against the first NVIDIA card)."
                % _fmt_plain(lock_sm_mhz))
        lines.append(
            "     Available update: lock the core clock at the reported "
            "maximum of %.0f MHz, or keep automatic clocks." % max_sm)
    core_entries = [entry for entry in match_published_clock_results(name)
                    if "core clock" in entry.get("changed", "")]
    if core_entries:
        for entry in core_entries:
            lines.append("     published %s (%s, %s): %s Source: %s"
                         % (entry["changed"], entry["gpu"], entry["source"],
                            entry["detail"], entry["url"]))
        lines.append(
            "     No core-clock-only speed percentage was published for this "
            "GPU; the result above mixes core clock with memory clock or power.")
    else:
        lines.append("     speed: " + NO_SPEED_MEASUREMENT)
    lines.append(
        "     In `saint-tuner cli-ui`: you answer yes or no to the core clock "
        "lock on GPU %d (%s)." % (number, name))
    lines.append(
        "     Undo: after a yes that locks the core clock, the CLI UI asks "
        "yes or no to undo and reset the core clock.")
    return lines


def _render_memory_component(gpu, number):
    name = gpu.get("name") or "GPU"
    max_mem = gpu.get("clocks_max_mem_mhz")
    lines = ["  3. Memory clock"]
    lines.append("     Reported maximum memory clock: %s." % _fmt_mhz(max_mem))
    lines.append(
        "     Saint does not change the memory clock. No memory-clock command "
        "is printed or invented.")
    mem_entries = [entry for entry in match_published_clock_results(name)
                   if "memory clock" in entry.get("changed", "")]
    if mem_entries:
        for entry in mem_entries:
            lines.append("     published %s (%s, %s): %s Source: %s"
                         % (entry["changed"], entry["gpu"], entry["source"],
                            entry["detail"], entry["url"]))
    else:
        lines.append(
            "     No published memory-clock speed result matched this GPU. "
            + NO_SPEED_MEASUREMENT)
    lines.append(
        "     In `saint-tuner cli-ui`: GPU %d (%s) still gets its own yes or "
        "no memory-clock question, and even a yes leaves the memory clock "
        "unchanged because Saint does not change it." % (number, name))
    lines.append(
        "     Undo: there is no memory-clock undo from Saint because Saint "
        "never changes the memory clock. Undo an external memory-clock change "
        "with the same tool that made it.")
    return lines


def render_per_gpu_components(info, power_limit_w=None, lock_sm_mhz=None):
    """Highly detailed per-GPU, per-component report for power limit, core
    clock, and memory clock. Advisory text only: no commands to run."""
    gpus = _gpu_entries(info)
    if not gpus:
        return []
    lines = ["Per-GPU, per-component update details:"]
    for number, gpu in enumerate(gpus, 1):
        name = gpu.get("name") or "GPU"
        label = "GPU %d: %s" % (number, name)
        extras = []
        if gpu.get("card"):
            extras.append(str(gpu.get("card")))
        if gpu.get("driver_version"):
            extras.append("driver " + str(gpu.get("driver_version")))
        elif not gpu.get("tunable") and gpu.get("kind"):
            extras.append(str(gpu.get("kind")))
        if extras:
            label += " (" + ", ".join(extras) + ")"
        lines.append("")
        lines.append(label)
        if not gpu.get("tunable"):
            lines.append("  " + NOT_TUNABLE_REASON)
            lines.append(
                "  None of the three components (power limit, core clock, "
                "memory clock) can be updated by Saint on this GPU.")
            continue
        lines.extend(_render_power_component(gpu, number, power_limit_w))
        lines.extend(_render_core_component(gpu, number, lock_sm_mhz))
        lines.extend(_render_memory_component(gpu, number))
    return lines


def fallback_lines(info):
    """Undo and recovery steps if a GPU hardware change does not work.

    Saint never prints commands to run and never uses sudo. The interactive
    CLI UI asks yes or no to undo each part it changed. If the default power
    limit was not reported, the wattage is not invented.
    """
    lines = [
        "Fallback if a hardware change does not work:",
        "This read-only command does not change GPU power limits, clocks, voltage, or firmware.",
        "In `saint-tuner cli-ui`, a yes for the power limit or the core clock on one GPU can change that part.",
        "Saint tries the change without administrator privileges. If permission is missing, Saint says the GPU was not changed.",
        "Saint never changes the memory clock, voltage, or firmware.",
        "If a power or clock change made in `saint-tuner cli-ui` fails, crashes, overheats, or does not help, put the GPU back:",
        "  1. Stop the workload that is using the GPU.",
        "  2. Open `saint-tuner cli-ui`, choose expert GPU unlock, and answer yes to undo the changed part.",
    ]
    default = None
    if info.get("ok"):
        default = info.get("power_default_limit_w")
    if default is None:
        lines.append("     The default power limit is unknown, so Saint will not invent a rollback wattage.")
    else:
        lines.append("     Power-limit undo restores the reported default of %s W." % _fmt_plain(default))
    lines.append("     Core-clock undo resets the core clock lock so the GPU returns to automatic clocks.")
    lines.append(
        "  3. If the display or driver is unresponsive, reboot the machine so the card returns to its stock power limit and automatic clocks."
    )
    lines.append(
        "  4. Saint does not print a memory-clock change command and does not change the memory clock. If you changed a memory clock with another tool, undo that change with the same tool."
    )
    return lines


def main_flow(argv_accept, info, sensor=None, **kw):
    """Produce the final advisory text based on user acceptance.

    Args:
        argv_accept: bool indicating whether the user passed --i-accept-the-risk.
        info: A dict as returned by preflight().
        **kw: Passed through to plan() (power_limit_w, lock_sm_mhz).

    Returns:
        A string of advisory text. Never tells the user to run a command and
        never reads stdin.
    """
    if sensor is not None:
        from . import oslayer
        gate = os_gate(sensor)
        if gate["status"] != "available":
            head = ("gpu-unlock is not available here." if gate["status"] == "unavailable"
                    else oslayer.UNKNOWN_PHRASE)
            return (
                f"{WARNING_BANNER}\n\n{head}\n" + "\n".join(gate["lines"]) +
                "\nNo commands are shown. Nothing was changed."
            )

    if not argv_accept:
        lines = [WARNING_BANNER, ""]
        if sensor is not None:
            lines.extend(gate["lines"])
            lines.append("")
        lines.extend(render_lay_lines())
        lines.append("")
        lines.append(
            "Open `saint-tuner cli-ui` and choose GPU unlock. It asks yes or no "
            "for each GPU and for each part: power limit, core clock, and memory "
            "clock. Nothing was changed."
        )
        return "\n".join(lines)

    if not info.get("ok", False):
        return (
            f"{WARNING_BANNER}\n\n"
            f"Cannot produce a plan: {info.get('reason', 'unknown error')}"
        )

    has_nvidia = info.get("nvidia_count", 1) != 0
    if has_nvidia:
        result = plan(info, **kw)
        if not result.get("ok", False):
            return (
                f"{WARNING_BANNER}\n\n"
                f"Invalid plan: {result.get('reason', 'unknown error')}"
            )

    lines = [WARNING_BANNER, ""]

    if sensor is not None:
        lines.extend(gate["lines"])
        lines.append("")

    lines.extend(render_lay_lines())
    lines.append("")
    if not has_nvidia:
        lines.append(
            "No NVIDIA GPU was available for tuning (%s). Any non-NVIDIA GPUs "
            "found on this machine are listed below and cannot be updated by "
            "gpu-unlock. Nothing was changed."
            % info.get("reason", "no NVIDIA GPU reported")
        )
        lines.append("")

    lines.append("How GPU hardware changes work in Saint:")
    lines.append(
        "  This command is read-only. It shows the details below and does "
        "not tell you to run any command, does not execute power or clock "
        "changes, and never uses administrator privileges."
    )
    lines.append(
        "  The interactive CLI UI (`saint-tuner cli-ui`, expert GPU unlock) "
        "asks yes or no for each GPU and for each updatable part: power "
        "limit, core clock, and memory clock."
    )
    lines.append(
        "  After a yes that changes the power limit or core clock, the CLI "
        "UI asks yes or no to undo that part. Saint does not change the "
        "memory clock."
    )
    lines.append("")

    lines.extend(render_gpu_lines(info))
    gpus = _gpu_entries(info)
    if gpus:
        lines.append("")
        tunable_nvidia = [g for g in gpus
                          if g.get("tunable") and g.get("vendor") == "nvidia"]
        if len(tunable_nvidia) > 1:
            lines.append(
                "Note: %d NVIDIA GPUs were detected. The interactive CLI UI "
                "prompts for each GPU one at a time; command-line requests "
                "(--power-limit, --lock-sm) are validated against the first "
                "NVIDIA card." % len(tunable_nvidia)
            )
            lines.append("")
        lines.extend(render_per_gpu_components(
            info, power_limit_w=kw.get("power_limit_w"),
            lock_sm_mhz=kw.get("lock_sm_mhz")))
        lines.append("")

    lines.append("Before you proceed, Saint's safety net if the change does not work out:")
    lines.append("  1. Stop using the new power or clock setting.")
    lines.append("  2. In `saint-tuner cli-ui`, answer yes when asked to undo the changed part. Saint then tries to restore the reported default power limit or reset the core clock. If administrator permission is required, Saint says the setting was not restored.")
    lines.append("  3. If the display or driver is unresponsive, reboot the machine so the card returns to its stock power limit and automatic clocks.")
    lines.append("  4. Saint does not change the memory clock, voltage, or firmware. If another tool changed the memory clock, undo that change with the same tool.")
    lines.append("")

    lines.extend(fallback_lines(info))
    lines.append("")

    lines.append(NO_MEASURED_SPEEDUP)
    lines.append(
        "Saint did not run any power or clock change, never uses administrator "
        "privileges, and does not change GPU power limits, clocks, voltage, "
        "or firmware in this command."
    )

    return "\n".join(lines)


def try_power_limit(watts, apply_fn=None, index=None):
    """Try to set the GPU power limit without sudo.

    Returns (ok, detail). Never uses sudo. Never raises.
    """
    if apply_fn is not None:
        try:
            return apply_fn(watts)
        except Exception as exc:
            return False, str(exc)
    cmd = ["nvidia-smi"]
    if index is not None:
        cmd.extend(["-i", str(int(index))])
    cmd.extend(["-pl", str(int(watts))])
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        return False, str(exc)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "nvidia-smi failed").strip()
        return False, detail
    return True, (result.stdout or "").strip()


def try_sm_clock(mhz, apply_fn=None, index=None, reset=False):
    """Try to lock or reset the core clock without sudo.

    Returns (ok, detail). Never uses sudo. Never raises.
    """
    if apply_fn is not None:
        try:
            return apply_fn(mhz, reset=reset)
        except Exception as exc:
            return False, str(exc)
    cmd = ["nvidia-smi"]
    if index is not None:
        cmd.extend(["-i", str(int(index))])
    if reset:
        cmd.append("-rgc")
    else:
        cmd.extend(["-lgc", "0,%d" % int(mhz)])
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        return False, str(exc)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "nvidia-smi failed").strip()
        return False, detail
    return True, (result.stdout or "").strip()
