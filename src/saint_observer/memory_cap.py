"""The Saint memory size setting for engine launch scopes (P31-3).

One small pure model decides the MemoryMax size of the systemd user
scope Saint prints around an engine serve command, and shows the user
how much of the machine's RAM that size is.

The sizes, in GiB with 0.5 GiB steps:

  recommended    total RAM minus a desktop reserve (the larger of
                 1.5 GiB and 10 percent of total), rounded down to a
                 whole GiB, never below 4 GiB. 13 on Laplace.
  safe max       total minus the desktop reserve, rounded down to 0.5.
                 13.0 on Laplace. Up to here the desktop keeps its
                 reserve even if Saint fills the whole cap.
  hard ceiling   total minus 0.5 GiB, rounded down to 0.5. 14.0 on
                 Laplace, the size measured safe on Dec 14 (run
                 p31c-maxcap-20261214-031416: zero OOM kills, zero
                 swap, memory pressure at most 0.75 PSI full avg10).
                 Basalt never used more than about 12.4 GiB even with
                 a 14 GiB cap, because it keeps its own RAM floor.

A chosen size between the safe max and the hard ceiling is allowed but
carries a plain warning ("your desktop may slow down or swap if Saint
fills this"). Above the hard ceiling a size is refused. Sizes move in
0.5 GiB steps and never below 4 GiB.

Override order: an explicit --memory-cap-gib CLI flag wins, then the
SAINT_MEMORY_CAP_GIB environment variable, then the saved setting
(saint-tuner memory --set, kept in the state directory), then the
recommended size.

The bar: system_and_apps = MemTotal minus MemAvailable minus the bytes
held by tmpfs/ramfs mounts (never below 0); tmp_held is that tmpfs
figure; "Saint can use" is the chosen size (clamped to what is left
after system and /tmp); "kept free for your desktop" is the remainder.

The "what fits" estimate places a model's experts across VRAM, RAM and
disk for a chosen size, and for the verified Qwen4-35B-A3B NVFP4 Basalt
pack interpolates a speed from the measured Laplace anchors below
(anchor rows labeled verified with their run folder, interpolated
values labeled "estimated, from Laplace runs"). For other models only
the placement split is shown and the speed is unknown until measured.

Everything here is advice and printed text plus one approval-gated
setting file; nothing is launched from this module.
"""
import math
import os

ENV_OVERRIDE = "SAINT_MEMORY_CAP_GIB"
CLI_FLAG = "--memory-cap-gib"

DESKTOP_RESERVE_MIN_MIB = 1536      # 1.5 GiB
DESKTOP_RESERVE_PCT = 0.10          # or 10 percent of total RAM, if larger
MIN_CAP_GIB = 4                     # never below this
HALF_GIB = 0.5                      # the setting moves in 0.5 GiB steps
CEILING_KEEP_GIB = 0.5              # hard ceiling: total RAM minus this

# The one setting file (append-only JSONL via profile_store) and the
# change log (append-only via statelog), both in the state directory.
SETTING_FILE_NAME = "memory-setting.jsonl"
SETTING_LOG_NAME = "memory-setting-log.jsonl"
SETTING_KIND = "saint-memory-setting"

ABOVE_SAFE_MAX_WARNING = ("your desktop may slow down or swap if Saint "
                          "fills this")
GOING_HIGHER_LINE = (
    "If you go higher than the safe max: the desktop and other apps get "
    "squeezed, the system may swap, and Saint's safety kill stops the "
    "engine before your PC freezes.")

BAR_WIDTH = 50
BAR_SEGMENTS = (("system and apps", "#"),
                ("/tmp", "~"),
                ("Saint can use", "="),
                ("kept free for your desktop", "."))
TMPFS_BAR_MIN_GIB = 0.1             # smaller tmpfs holdings fold into system

# The OS features the memory slider sits on, each explained per feature.
MEMORY_OS_FEATURES = ("hard_memory_cap", "systemd_memory_cap",
                      "job_object_memory_cap", "proc_sys_readings",
                      "cgroup_pressure", "zram")


def _total_gib(total_ram_mib):
    if isinstance(total_ram_mib, bool) or \
            not isinstance(total_ram_mib, (int, float)) or \
            total_ram_mib <= 0:
        raise ValueError("total_ram_mib must be a positive number of MiB, "
                         "got %r" % (total_ram_mib,))
    return float(total_ram_mib) / 1024.0


def _floor_half(gib):
    """Round a GiB figure down to the nearest 0.5 GiB step."""
    return math.floor(float(gib) * 2.0) / 2.0


def desktop_reserve_gib(total_ram_mib):
    """The RAM kept for the desktop: the larger of 1.5 GiB and 10 percent."""
    total_gib = _total_gib(total_ram_mib)
    return max(DESKTOP_RESERVE_MIN_MIB / 1024.0,
               DESKTOP_RESERVE_PCT * total_gib)


def default_cap_gib(total_ram_mib):
    """The recommended cap in whole GiB (no override applied)."""
    total_gib = _total_gib(total_ram_mib)
    reserve_gib = max(DESKTOP_RESERVE_MIN_MIB / 1024.0,
                      DESKTOP_RESERVE_PCT * total_gib)
    cap = int(math.floor(total_gib - reserve_gib))
    cap = min(cap, int(math.floor(total_gib)) - 1)
    return max(MIN_CAP_GIB, cap)


def safe_max_gib(total_ram_mib):
    """The safe max: total minus the desktop reserve, floored to 0.5 GiB."""
    return max(float(MIN_CAP_GIB),
               _floor_half(_total_gib(total_ram_mib) -
                           desktop_reserve_gib(total_ram_mib)))


def hard_ceiling_gib(total_ram_mib):
    """The hard ceiling: total minus 0.5 GiB, floored to 0.5 GiB. The
    most Saint allows; on Laplace (15078 MiB) this is 14.0, the size
    measured safe on Dec 14."""
    return max(float(MIN_CAP_GIB),
               _floor_half(_total_gib(total_ram_mib) - CEILING_KEEP_GIB))


def parse_cap_value(value, origin, total_ram_mib):
    """Validate a chosen size in GiB (0.5 steps, 4 GiB up to the hard
    ceiling) and return it as a float. ValueError carries a plain
    message."""
    total_gib = _total_gib(total_ram_mib)
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError("%s must be a number of GiB, got %r"
                         % (origin, value))
    try:
        cap = float(value)
    except (TypeError, ValueError):
        raise ValueError("%s must be a number of GiB, got %r"
                         % (origin, value)) from None
    if math.isnan(cap) or math.isinf(cap) or cap <= 0:
        raise ValueError("%s must be a positive number of GiB, got %r"
                         % (origin, value))
    if abs(cap * 2.0 - round(cap * 2.0)) > 1e-9:
        raise ValueError(
            "%s moves in 0.5 GiB steps; %g GiB is not on a step, try "
            "%.1f or %.1f" % (origin, cap, _floor_half(cap),
                              _floor_half(cap) + HALF_GIB))
    cap = round(cap * 2.0) / 2.0
    if cap < MIN_CAP_GIB:
        raise ValueError("%s of %g GiB is too small: the smallest size "
                         "Saint offers is %d GiB" % (origin, cap,
                                                     MIN_CAP_GIB))
    ceiling = hard_ceiling_gib(total_ram_mib)
    if cap > ceiling:
        raise ValueError(
            "%s of %g GiB is refused: the most Saint can give is %.1f GiB "
            "(your %.1f GiB of RAM minus 0.5 GiB kept for the system)"
            % (origin, cap, ceiling, total_gib))
    return cap


def cap_warning(cap_gib, total_ram_mib):
    """The plain warning when a size sits between the safe max and the
    hard ceiling, else None."""
    cap = float(cap_gib)
    if safe_max_gib(total_ram_mib) < cap <= hard_ceiling_gib(total_ram_mib):
        return ABOVE_SAFE_MAX_WARNING
    return None


def memory_cap_gib(total_ram_mib, override=None, environ=None, saved=None):
    """The launch memory cap in GiB (0.5 steps), and how it was chosen.

    Returns (cap_gib, reason). override is the explicit --memory-cap-gib
    CLI value (GiB); it wins over SAINT_MEMORY_CAP_GIB, which wins over
    the saved setting (saint-tuner memory --set), which wins over the
    recommended size. A value above the hard ceiling (total RAM minus
    0.5 GiB, floored to 0.5) raises ValueError with a plain message.
    """
    if override is not None:
        cap = parse_cap_value(override, CLI_FLAG, total_ram_mib)
        return cap, "set by you with %s" % CLI_FLAG
    env = os.environ if environ is None else environ
    raw = env.get(ENV_OVERRIDE)
    if raw is not None and str(raw).strip() != "":
        cap = parse_cap_value(str(raw).strip(),
                              "the %s environment variable" % ENV_OVERRIDE,
                              total_ram_mib)
        return cap, ("set by you with the %s environment variable"
                     % ENV_OVERRIDE)
    if saved is not None:
        cap = parse_cap_value(saved, "your saved memory setting",
                              total_ram_mib)
        return cap, ("your saved setting (from saint-tuner memory --set; "
                     "change it with saint-tuner memory)")
    cap = float(default_cap_gib(total_ram_mib))
    total_gib = _total_gib(total_ram_mib)
    kept = total_gib - cap
    reason = ("recommended: your %.1f GiB of RAM minus %.1f GiB kept free "
              "for the desktop (the larger of 1.5 GiB and 10 percent of "
              "RAM), rounded down to a whole GiB; change it with "
              "saint-tuner memory --set or %s" % (total_gib, kept,
                                                  CLI_FLAG))
    return cap, reason


def assess(total_ram_mib, override=None, environ=None, saved=None):
    """Everything the memory views need about the chosen size, as a dict:
    cap, reason, warning (None or the plain above-safe-max warning),
    recommended, safe_max and hard_ceiling in GiB."""
    cap, reason = memory_cap_gib(total_ram_mib, override=override,
                                 environ=environ, saved=saved)
    return {"cap_gib": cap, "reason": reason,
            "warning": cap_warning(cap, total_ram_mib),
            "recommended_gib": float(default_cap_gib(total_ram_mib)),
            "safe_max_gib": safe_max_gib(total_ram_mib),
            "hard_ceiling_gib": hard_ceiling_gib(total_ram_mib),
            "total_gib": _total_gib(total_ram_mib)}


def total_ram_mib_from_meminfo(meminfo_text=None):
    """Total RAM in MiB, read from /proc/meminfo (read-only).

    meminfo_text is injectable so tests never touch the real file.
    Raises ValueError when MemTotal cannot be read.
    """
    if meminfo_text is None:
        try:
            with open("/proc/meminfo", "r", encoding="utf-8",
                      errors="replace") as f:
                meminfo_text = f.read()
        except OSError as e:
            raise ValueError("could not read /proc/meminfo (%s); pass "
                             "total_ram_mib explicitly" % e) from None
    fields = parse_meminfo_fields(meminfo_text)
    if fields.get("mem_total_mib") is None:
        raise ValueError("no MemTotal line found in the meminfo text; pass "
                         "total_ram_mib explicitly")
    return fields["mem_total_mib"]


def parse_meminfo_fields(meminfo_text):
    """The fields the memory model needs from /proc/meminfo text, in MiB:
    mem_total_mib, mem_available_mib, shmem_mib, swap_total_mib,
    swap_free_mib (each None when its line is missing)."""
    wanted = {"MemTotal:": "mem_total_mib",
              "MemAvailable:": "mem_available_mib",
              "Shmem:": "shmem_mib",
              "SwapTotal:": "swap_total_mib",
              "SwapFree:": "swap_free_mib"}
    out = {v: None for v in wanted.values()}
    for line in (meminfo_text or "").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] in wanted:
            try:
                out[wanted[parts[0]]] = float(parts[1]) / 1024.0
            except ValueError:
                pass
    return out


def swaps_have_zram(swaps_text, sys_block_names=None, swap_total_mib=None):
    """True when swap is zram (RAM-backed compressed swap).

    The device names in /proc/swaps decide: a device whose name starts
    with /dev/zram counts. When the swaps list is empty or unreadable
    but meminfo says swap exists, a zramN entry in sys_block_names (an
    injectable listing of /sys/block) is the fallback. Never raises."""
    from saint_observer import silicon_probe
    swaps = silicon_probe.parse_swaps(swaps_text)
    for s in swaps:
        if os.path.basename(str(s.get("name") or "")).startswith("zram"):
            return True
    if swaps:
        return False
    if swap_total_mib and sys_block_names:
        return any(str(n).startswith("zram") for n in sys_block_names)
    return False


def _read_text(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def _probe_vram_mib():
    """(total_mib, used_mib) of the first NVIDIA GPU, read-only, or
    (None, None) when nvidia-smi is missing or does not answer."""
    from saint_observer import silicon_probe
    out = silicon_probe.default_runner(
        ["nvidia-smi", "--query-gpu=memory.total,memory.used",
         "--format=csv,noheader,nounits"])
    if not out or not out.strip():
        return None, None
    parts = [p.strip() for p in out.strip().splitlines()[0].split(",")]
    try:
        total = float(parts[0])
        used = float(parts[1]) if len(parts) > 1 else None
        return total, used
    except (ValueError, TypeError):
        return None, None


def machine_memory(meminfo_text=None, tmpfs_used_bytes=None,
                   swaps_text=None, sys_block_names=None,
                   vram_total_mib=None, vram_used_mib=None):
    """The RAM (and VRAM) snapshot behind the bar, all in GiB.

    Every input is injectable so tests never touch the real machine. The
    defaults read /proc/meminfo and /proc/swaps, probe tmpfs/ramfs usage
    via silicon_probe (findmnt + statvfs, read-only) and ask nvidia-smi
    for VRAM (read-only). Missing pieces come back as None, never as a
    guess."""
    from saint_observer import osport, silicon_probe
    plat = osport.platform_name()
    if meminfo_text is None and plat != "linux":
        mi = osport.memory_info()
        if mi.get("total") is None:
            raise ValueError("could not read total RAM from %s; pass "
                             "total_ram_mib explicitly"
                             % (mi.get("source") or plat))
        swap_total = mi.get("swap_total")
        swap_used = mi.get("swap_used")
        fields = {
            "mem_total_mib": mi["total"] / float(1 << 20),
            "mem_available_mib": (mi["available"] / float(1 << 20)
                                  if mi.get("available") is not None else None),
            "shmem_mib": None,
            "swap_total_mib": (swap_total / float(1 << 20)
                               if swap_total is not None else None),
            "swap_free_mib": ((swap_total - swap_used) / float(1 << 20)
                              if swap_total is not None and swap_used is not None
                              else None),
        }
        if swaps_text is None:
            swaps_text = ""
        if sys_block_names is None:
            sys_block_names = []
    else:
        if meminfo_text is None:
            meminfo_text = _read_text("/proc/meminfo")
        fields = parse_meminfo_fields(meminfo_text)
        if swaps_text is None:
            swaps_text = _read_text("/proc/swaps")
        if sys_block_names is None:
            try:
                sys_block_names = os.listdir("/sys/block")
            except OSError:
                sys_block_names = []
    total_mib = fields["mem_total_mib"]
    if total_mib is None:
        raise ValueError("could not read MemTotal from /proc/meminfo")
    total_gib = total_mib / 1024.0
    available_gib = (fields["mem_available_mib"] / 1024.0
                     if fields["mem_available_mib"] is not None else None)
    if tmpfs_used_bytes is None:
        probe = silicon_probe.tmpfs_probe()
        tmpfs_used_bytes = (probe or {}).get("used_bytes")
    tmpfs_gib = (tmpfs_used_bytes / float(1 << 30)
                 if tmpfs_used_bytes is not None else 0.0)
    if available_gib is None:
        system_gib = None
    else:
        system_gib = max(0.0, total_gib - available_gib - tmpfs_gib)
    if vram_total_mib is None and vram_used_mib is None:
        vram_total_mib, vram_used_mib = _probe_vram_mib()
    return {
        "total_mib": total_mib,
        "total_gib": total_gib,
        "available_gib": available_gib,
        "shmem_gib": (fields["shmem_mib"] / 1024.0
                      if fields["shmem_mib"] is not None else None),
        "tmpfs_held_gib": tmpfs_gib,
        "system_and_apps_gib": system_gib,
        "swap_total_gib": (fields["swap_total_mib"] / 1024.0
                           if fields["swap_total_mib"] is not None else None),
        "swap_free_gib": (fields["swap_free_mib"] / 1024.0
                          if fields["swap_free_mib"] is not None else None),
        "swap_is_zram": swaps_have_zram(swaps_text, sys_block_names,
                                        fields["swap_total_mib"]),
        "vram_total_gib": (vram_total_mib / 1024.0
                           if vram_total_mib is not None else None),
        "vram_used_gib": (vram_used_mib / 1024.0
                          if vram_used_mib is not None else None),
        "recommended_gib": float(default_cap_gib(total_mib)),
        "safe_max_gib": safe_max_gib(total_mib),
        "hard_ceiling_gib": hard_ceiling_gib(total_mib),
    }


def _fmt_gib(gib):
    """13 GiB, 13.5 GiB: no trailing .0."""
    return "%g" % round(float(gib), 2)


def bar_segments(total_gib, system_gib, tmpfs_gib, cap_gib,
                 width=BAR_WIDTH):
    """The four bar segments as dicts {label, char, gib, chars}.

    "Saint can use" is the chosen size clamped to what is left after the
    system and /tmp; "kept free for your desktop" is the remainder, so
    the segments always sum to the bar width. Character counts come from
    cumulative rounding of each segment's share, so hand-computing is
    round(cumulative_gib / total * width) at each boundary. A tmpfs
    holding of 0.1 GiB or less folds into the system segment."""
    system = max(0.0, float(system_gib or 0.0))
    tmp = max(0.0, float(tmpfs_gib or 0.0))
    total = float(total_gib)
    room = max(0.0, total - system - tmp)
    saint = min(max(0.0, float(cap_gib)), room)
    kept = max(0.0, room - saint)
    if tmp <= TMPFS_BAR_MIN_GIB:
        system += tmp
        tmp = 0.0
    parts = [("system and apps", system)]
    if tmp > TMPFS_BAR_MIN_GIB:
        parts.append(("/tmp", tmp))
    parts.append(("Saint can use", saint))
    parts.append(("kept free for your desktop", kept))
    chars = dict(BAR_SEGMENTS)
    seg_total = sum(g for _, g in parts)
    out = []
    prev = 0
    cum = 0.0
    for i, (label, gib) in enumerate(parts):
        cum += gib
        if i == len(parts) - 1:
            boundary = width
        elif seg_total > 0:
            boundary = int(round(cum / seg_total * width))
        else:
            boundary = prev
        out.append({"label": label, "char": chars[label], "gib": gib,
                    "chars": boundary - prev})
        prev = boundary
    return out


def render_bar(segments, width=BAR_WIDTH):
    """The bar and its legend as text lines."""
    lines = ["".join(s["char"] * s["chars"] for s in segments)]
    for s in segments:
        lines.append("  %s  %s: %s GiB" % (s["char"], s["label"],
                                           _fmt_gib(s["gib"])))
    return lines


# ---------------------------------------------------------------------------
# The "what fits" estimate
# ---------------------------------------------------------------------------

# Verified Laplace anchors for the Qwen4-35B-A3B NVFP4 Basalt pack
# (SVG+JS prompt, changes output). Each row was measured on Dec 14 (the
# B1 row pre-reboot on Dec 11/12 with about 5.2 GiB free and 6 GiB held
# in /tmp, not a set cap). Interpolated values between rows are labeled
# "estimated, from Laplace runs"; an exact cap hit is labeled verified
# with its run folder.
LAPLACE_NVFP4_ANCHORS = (
    {"cap_gib": 5.2, "svgjs_tps": 140.2, "experts_ram_gib": 0.0,
     "experts_ssd_gib": 5.7,
     "source": "p30-ceiling-and-models-20261211-232349 (run B1)",
     "note": "pre-reboot, about 5.2 GiB free with 6 GiB held in /tmp"},
    {"cap_gib": 10.0, "svgjs_tps": 211.25, "experts_ram_gib": 2.9,
     "experts_ssd_gib": 2.7,
     "source": "p31-postreboot-20261214-021821 (run N1)", "note": None},
    {"cap_gib": 13.0, "svgjs_tps": 276.05, "experts_ram_gib": 5.7,
     "experts_ssd_gib": 0.1,
     "source": "p31b-cap13g-20261214-025106 (run G1)", "note": None},
    {"cap_gib": 13.5, "svgjs_tps": 240.4, "experts_ram_gib": 4.8,
     "experts_ssd_gib": 0.9,
     "source": "p31c-maxcap-20261214-031416 (run C1)", "note": None},
    {"cap_gib": 14.0, "svgjs_tps": 281.95, "experts_ram_gib": 5.6,
     "experts_ssd_gib": 0.1,
     "source": "p31c-maxcap-20261214-031416 (run C2)", "note": None},
)

ESTIMATED_FROM_LAPLACE = "estimated, from Laplace runs"
SPEED_UNKNOWN = ("speed is unknown until measured on this machine; only "
                 "the placement split is shown")

# The verified best for the NVFP4 pack: --ram-reserve-mib 512 at a
# 14 GiB cap (run p31c-maxcap-20261214-031416 L1). This reserve is the
# launch plan's default at caps at or above the recommended size.
NVFP4_BEST_NOTE = (
    "best verified NVFP4 run: 288.7 tok/s median (best single run 301.8) "
    "at a 14 GiB cap with --ram-reserve-mib 512 (p31c-maxcap-20261214-031416 "
    "run L1); Saint's launch plan uses that reserve at caps at or above "
    "the recommended size")
NVFP4_UNUSED_CAP_NOTE = (
    "above about 12.5 GiB the extra cap is not used by this model: Basalt "
    "keeps its own RAM floor and never used more than about 12.4 GiB even "
    "with a 14 GiB cap")

# Verified speeds for the STQ packs (all experts in VRAM, about 0.5 GiB
# of RAM, so the memory cap barely matters).
STQ_VERIFIED = {
    "qwen4-35b-a3b-stq-2.75": {
        "default_tps": 322.5, "spec12_tps": 325.7, "spec12_best_tps": 326.2,
        "source": "p31-postreboot-20261214-021821 (default) and the Dec 14 "
                  "--spec 12 lever run",
        "note": "adds --spec 12 in Saint's launch plan (verified 325.7, "
                "best 326.2)"},
    "qwen4-35b-a3b-stq-3.0": {
        "default_tps": 273.7, "spec12_tps": None, "spec12_best_tps": None,
        "source": "p29-moecache-basalt-20261211-213800",
        "note": "measured Dec 12 before the reboot"},
}


def _interp_anchor(key, cap_gib):
    """Piecewise-linear interpolation of an anchor key at cap_gib.

    Returns (value, matched_anchor_or_None): the anchor when the cap is
    exactly on one, else None (clamped to the nearest end outside the
    measured range)."""
    pts = sorted(LAPLACE_NVFP4_ANCHORS, key=lambda a: a["cap_gib"])
    for a in pts:
        if abs(cap_gib - a["cap_gib"]) < 1e-9:
            return float(a[key]), a
    if cap_gib <= pts[0]["cap_gib"]:
        return float(pts[0][key]), None
    if cap_gib >= pts[-1]["cap_gib"]:
        return float(pts[-1][key]), None
    for lo, hi in zip(pts, pts[1:]):
        if lo["cap_gib"] < cap_gib < hi["cap_gib"]:
            frac = ((cap_gib - lo["cap_gib"])
                    / (hi["cap_gib"] - lo["cap_gib"]))
            return (float(lo[key]) + frac * (float(hi[key]) - float(lo[key])),
                    None)
    return float(pts[-1][key]), None     # unreachable, anchors bracket it


def what_fits(cap_gib, model_path=None, size_bytes=None,
              vram_free_gib=None):
    """The placement split (experts in VRAM / RAM / disk) and, for the
    verified NVFP4 Basalt pack, an estimated speed at this cap.

    cap_gib is the chosen memory size in GiB. model_path names a .basalt
    pack or a GGUF (the file is only ever stat'ed for its size, never
    opened for writing); size_bytes wins when given. vram_free_gib is
    free VRAM in GiB (None: unknown, said so). Speed is only ever the
    verified anchors or an interpolation labeled "estimated, from
    Laplace runs"; for any other model the speed is unknown until
    measured. Returns a dict of plain-labeled numbers and note lines."""
    from saint_observer.engines import basalt as _basalt
    cap = float(cap_gib)
    notes = []
    name = os.path.basename(str(model_path)) if model_path else None
    pack = _basalt.pack_for_file(model_path) if model_path else None
    fmt = None
    if name:
        lower = name.lower()
        if lower.endswith(".basalt"):
            fmt = "basalt"
        elif lower.endswith(".gguf"):
            fmt = "gguf"
    if size_bytes is None and model_path:
        try:
            size_bytes = os.stat(model_path).st_size
        except OSError:
            size_bytes = None
    size_gib = (size_bytes / float(1 << 30)) if size_bytes else None

    if pack is not None and pack["id"] == "qwen4-35b-a3b-nvfp4":
        ram, m_ram = _interp_anchor("experts_ram_gib", cap)
        ssd, _ = _interp_anchor("experts_ssd_gib", cap)
        tps, m_tps = _interp_anchor("svgjs_tps", cap)
        matched = m_tps if m_tps is not None else m_ram
        basis = ("verified (%s)" % matched["source"]) if matched \
            else ESTIMATED_FROM_LAPLACE
        if matched and matched.get("note"):
            notes.append(matched["note"])
        if not matched and (cap < LAPLACE_NVFP4_ANCHORS[0]["cap_gib"]
                            or cap > LAPLACE_NVFP4_ANCHORS[-1]["cap_gib"]):
            notes.append("outside the measured range, so the nearest "
                         "measured point is shown")
        notes.append(NVFP4_BEST_NOTE)
        if cap > 12.5:
            notes.append(NVFP4_UNUSED_CAP_NOTE)
        return {"model": pack["file"], "format": "basalt",
                "label": _basalt.CHANGES_OUTPUT,
                "size_gib": size_gib,
                "experts_vram_gib": 0.0,
                "experts_ram_gib": round(ram, 2),
                "experts_disk_gib": round(ssd, 2),
                "speed_tps": round(tps, 2),
                "speed_basis": basis,
                "placement_basis": ("verified (%s)" % matched["source"]
                                    if matched else ESTIMATED_FROM_LAPLACE),
                "notes": notes}

    if pack is not None and pack["id"] in STQ_VERIFIED:
        stq = STQ_VERIFIED[pack["id"]]
        speed = stq["spec12_tps"] if stq["spec12_tps"] is not None \
            else stq["default_tps"]
        notes.append("all experts of this pack fit in VRAM and it uses "
                     "about 0.5 GiB of RAM, so the memory cap barely "
                     "matters for it")
        notes.append(stq["note"])
        if stq["spec12_tps"] is not None:
            notes.append("verified default %.1f tok/s; with --spec 12 "
                         "%.1f (best %.1f)" % (stq["default_tps"],
                                               stq["spec12_tps"],
                                               stq["spec12_best_tps"]))
        return {"model": pack["file"], "format": "basalt",
                "label": _basalt.CHANGES_OUTPUT,
                "size_gib": size_gib,
                "experts_vram_gib": size_gib,
                "experts_ram_gib": 0.5,
                "experts_disk_gib": 0.0,
                "speed_tps": speed,
                "speed_basis": "verified (%s)" % stq["source"],
                "placement_basis": "verified (%s)" % stq["source"],
                "notes": notes}

    # A GGUF or an unknown pack: the placement split from sizes only,
    # speed unknown until measured.
    if vram_free_gib is None:
        notes.append("free VRAM is unknown, so the VRAM share could not "
                     "be split out")
    if size_gib is None:
        notes.append("the model file size is unknown, so no placement "
                     "split could be computed")
        return {"model": name, "format": fmt,
                "label": "changes output" if fmt == "basalt" else None,
                "size_gib": None,
                "experts_vram_gib": None, "experts_ram_gib": None,
                "experts_disk_gib": None,
                "speed_tps": None, "speed_basis": None,
                "placement_basis": None,
                "notes": notes + [SPEED_UNKNOWN]}
    vram_part = min(size_gib, max(0.0, vram_free_gib)) \
        if vram_free_gib is not None else None
    rest = size_gib - (vram_part or 0.0)
    ram_part = min(rest, cap)
    disk_part = max(0.0, rest - ram_part)
    if disk_part > 0:
        notes.append("the part on disk is read back during inference, "
                     "which is slow; a bigger memory size moves it into "
                     "RAM")
    notes.append(SPEED_UNKNOWN)
    return {"model": name, "format": fmt,
            "label": "changes output" if fmt == "basalt" else None,
            "size_gib": round(size_gib, 2),
            "experts_vram_gib": (round(vram_part, 2)
                                 if vram_part is not None else None),
            "experts_ram_gib": round(ram_part, 2),
            "experts_disk_gib": round(disk_part, 2),
            "speed_tps": None, "speed_basis": None,
            "placement_basis": "estimated, from file sizes",
            "notes": notes}


def render_what_fits(fit):
    """The what-fits dict as plain text lines."""
    if fit is None:
        return []
    lines = ["what fits: %s" % (fit.get("model") or "the model")]
    if fit.get("label"):
        lines.append("  label: %s" % fit["label"])

    def _seg(name, value):
        if value is None:
            return "%s unknown" % name
        return "%s %s GiB" % (name, _fmt_gib(value))

    lines.append("  " + ", ".join((_seg("in VRAM", fit["experts_vram_gib"]),
                                   _seg("in RAM", fit["experts_ram_gib"]),
                                   _seg("on disk",
                                        fit["experts_disk_gib"]))))
    if fit.get("placement_basis"):
        lines.append("  placement: %s" % fit["placement_basis"])
    if fit.get("speed_tps") is not None:
        lines.append("  speed: %s tok/s (%s)"
                     % (_fmt_gib(fit["speed_tps"]), fit["speed_basis"]))
    for n in fit.get("notes") or ():
        lines.append("  note: %s" % n)
    return lines


# ---------------------------------------------------------------------------
# The saved setting (append-only, approval-gated by the callers)
# ---------------------------------------------------------------------------

def setting_path(state_dir=None):
    """The append-only setting file in the Saint state directory."""
    from saint_observer import statelog
    return os.path.join(state_dir or statelog.state_dir(),
                        SETTING_FILE_NAME)


def setting_log_path(state_dir=None):
    from saint_observer import statelog
    return os.path.join(state_dir or statelog.state_dir(),
                        SETTING_LOG_NAME)


def saved_setting_gib(state_dir=None):
    """The latest saved memory size in GiB, or None when nothing was
    saved. Read-only. A malformed file raises ValueError with a plain
    message; Saint never repairs or rewrites it."""
    from saint_observer import profile_store
    path = setting_path(state_dir)
    try:
        entries = profile_store.ProfileStore(path).entries()
    except ValueError as e:
        raise ValueError("the saved memory setting file %s could not be "
                         "read (%s); Saint never rewrites it, so look at "
                         "it yourself" % (path, e)) from None
    value = None
    for e in entries:
        if isinstance(e, dict) and e.get("kind") == SETTING_KIND:
            value = e.get("cap_gib")
    return value


def save_setting_gib(cap_gib, old_gib, state_dir=None, iso=None,
                     via="set"):
    """Append the new setting and log the change with old and new
    values. Append-only writes only (profile_store append plus a
    statelog JSONL line): nothing is overwritten, nothing is deleted.
    Returns the record of what was written. Callers gate this behind an
    explicit approval."""
    from saint_observer import apply as _apply
    from saint_observer import profile_store, statelog
    iso = iso or _apply.utc_iso()
    sdir = state_dir or statelog.state_dir()
    os.makedirs(sdir, exist_ok=True)
    rec = {"schema": 1, "kind": SETTING_KIND, "ts": iso,
           "cap_gib": float(cap_gib),
           "old_cap_gib": (float(old_gib) if old_gib is not None else None),
           "via": via, "source": "saint-tuner memory"}
    spath = setting_path(sdir)
    profile_store.ProfileStore(spath).append(rec)
    log_rec = {"schema": 1, "ts": iso, "event": "memory-cap-%s" % via,
               "old_cap_gib": rec["old_cap_gib"],
               "new_cap_gib": rec["cap_gib"], "setting_file": spath}
    lpath = setting_log_path(sdir)
    statelog.append_jsonl(lpath, log_rec)
    return {"setting_path": spath, "log_path": lpath, "ts": iso,
            "old_cap_gib": rec["old_cap_gib"],
            "new_cap_gib": rec["cap_gib"], "via": via}


# ---------------------------------------------------------------------------
# The saint-tuner memory command
# ---------------------------------------------------------------------------

class MemoryIo:
    """Injectable seams for the memory command: the hardware snapshot,
    the state directory, the terminal and the clock. Tests replace every
    one of them; the defaults touch the real machine read-only."""

    def __init__(self, snapshot=None, state_dir=None, has_tty=None,
                 ask=None, environ=None, autofit_fn=None):
        self.snapshot = snapshot      # dict from machine_memory, or None
        self.state_dir = state_dir    # None: statelog.state_dir()
        self.has_tty = has_tty        # () -> bool
        self.ask = ask                # (prompt) -> answer str or None
        self.environ = environ        # None: os.environ
        self.autofit_fn = autofit_fn  # (path, cap_gib, snap) -> dict or None

    def snap(self):
        return self.snapshot if self.snapshot is not None \
            else machine_memory()

    def autofit(self, model_path, cap_gib, snap):
        """The auto-fit split line for a GGUF, or None. Never raises."""
        try:
            if self.autofit_fn is not None:
                return self.autofit_fn(model_path, cap_gib, snap)
            from saint_observer import autofit as af
            facts = af.model_facts_from_gguf(model_path)
            vram = snap.get("vram_total_gib")
            if vram is None:
                return None
            plan = af.plan(facts, vram * 1024.0, cap_gib,
                           total_ram_mib=snap["total_mib"])
        except Exception:
            return None
        if plan.get("dense_advice") is not None:
            return {"fits": False,
                    "line": "\n".join(af.render_plan(plan))}
        if not plan.get("fits"):
            return {"fits": False,
                    "line": ("this model does not fit at the current "
                             "size; see saint-tuner findings for what "
                             "was tried")}
        top = plan["top"]
        kv_note = ("; the %s KV cache option changes output"
                   % top["kv"]) if top.get("kv_label") else ""
        return {"fits": True,
                "split": plan["split"],
                "cap_gib": round(plan.get("needed_cap_gib") or cap_gib, 2),
                "line": ("this model fits at %s GiB with this split: "
                         "%s%s (estimated until measured)"
                         % (_fmt_gib(plan.get("needed_cap_gib") or cap_gib),
                            plan["split"], kv_note))}

    def tty_present(self):
        if self.has_tty is not None:
            return bool(self.has_tty())
        import sys
        try:
            return sys.stdin.isatty()
        except (ValueError, OSError):
            return False

    def ask_user(self, prompt):
        if self.ask is not None:
            return self.ask(prompt)
        try:
            return input(prompt)
        except (EOFError, OSError):
            return None


def memory_view(io, model_path=None, os_sensor=None):
    """Everything the memory view shows, as a dict (also the --json and
    the web UI payload).

    os_sensor: an oslayer.detect() dict, or None to skip the OS notes. When
    given, the view explains per feature how Linux, Windows and macOS differ
    and why the memory cap may not work or may only warn."""
    snap = io.snap()
    total_mib = snap["total_mib"]
    saved = saved_setting_gib(io.state_dir)
    env = io.environ if io.environ is not None else os.environ
    a = assess(total_mib, environ=env, saved=saved)
    segments = bar_segments(snap["total_gib"],
                            snap["system_and_apps_gib"] or 0.0,
                            snap["tmpfs_held_gib"], a["cap_gib"])
    fit = None
    auto = None
    if model_path:
        vram_free = None
        if snap.get("vram_total_gib") is not None:
            vram_free = max(0.0, snap["vram_total_gib"]
                            - (snap.get("vram_used_gib") or 0.0))
        fit = what_fits(a["cap_gib"], model_path=model_path,
                        vram_free_gib=vram_free)
        if str(model_path).lower().endswith(".gguf"):
            auto = io.autofit(model_path, a["cap_gib"], snap)
    view = {"snapshot": snap, "cap_gib": a["cap_gib"],
            "reason": a["reason"], "warning": a["warning"],
            "warning_text": ABOVE_SAFE_MAX_WARNING,
            "recommended_gib": a["recommended_gib"],
            "safe_max_gib": a["safe_max_gib"],
            "hard_ceiling_gib": a["hard_ceiling_gib"],
            "saved_gib": saved,
            "segments": segments, "what_fits": fit, "autofit": auto,
            "going_higher": GOING_HIGHER_LINE,
            "slider": {"min_gib": float(MIN_CAP_GIB),
                       "max_gib": a["hard_ceiling_gib"],
                       "step_gib": HALF_GIB}}
    if os_sensor is not None:
        from . import oslayer
        view["os_notes"] = oslayer.engine_notes(os_sensor,
                                                MEMORY_OS_FEATURES)
    return view


def render_memory(view):
    """The memory view as plain text."""
    from saint_observer import hints
    snap = view["snapshot"]
    lines = ["Memory for Saint", ""]
    lines.append("your RAM: %s GiB total%s" % (
        _fmt_gib(snap["total_gib"]),
        (", %s GiB available right now" % _fmt_gib(snap["available_gib"]))
        if snap.get("available_gib") is not None else ""))
    if snap.get("vram_total_gib") is not None:
        lines.append("your GPU: %s GiB VRAM" % _fmt_gib(snap["vram_total_gib"]))
    if snap.get("swap_total_gib"):
        kind = "zram (compressed, lives in RAM)" if snap["swap_is_zram"] \
            else "on disk"
        lines.append("swap: %s GiB total, %s GiB free, %s"
                     % (_fmt_gib(snap["swap_total_gib"]),
                        _fmt_gib(snap.get("swap_free_gib") or 0.0), kind))
    lines.append("")
    lines.extend(render_bar(view["segments"]))
    lines.append("")
    lines.append("recommended: %s GiB   safe max: %.1f GiB   "
                 "hard ceiling: %.1f GiB (the most Saint allows)"
                 % (_fmt_gib(view["recommended_gib"]),
                    view["safe_max_gib"],
                    view["hard_ceiling_gib"]))
    if view.get("saved_gib") is not None:
        lines.append("current saved setting: %s GiB"
                     % _fmt_gib(view["saved_gib"]))
    else:
        lines.append("current saved setting: none (the recommended size "
                     "is used)")
    lines.append("size Saint would use now: %s GiB (%s)"
                 % (_fmt_gib(view["cap_gib"]), view["reason"]))
    if view.get("warning"):
        lines.append("warning: %s" % view["warning"])
    lines.append(view["going_higher"])
    fit = view.get("what_fits")
    if fit:
        lines.append("")
        lines.extend(render_what_fits(fit))
    auto = view.get("autofit")
    if auto:
        lines.append("  auto-fit: %s" % auto["line"])
    lines.append("")
    lines.append("change it: saint-tuner memory --set 13.5 (asks for your "
                 "y first) or saint-tuner memory --reset")
    lay = hints.lay("control:memory")
    if lay:
        for field in ("what", "pros", "cons", "who"):
            lines.append("%s: %s" % (field, lay[field]))
    if view.get("os_notes"):
        lines.append("")
        lines.extend(view["os_notes"])
    return "\n".join(lines)


def _error_with_os_notes(err, msg, os_sensor=None):
    from saint_observer import oslayer
    sensor = os_sensor if os_sensor is not None else oslayer.detect()
    print("error: %s" % msg, file=err)
    print("\n".join(oslayer.engine_notes(sensor, MEMORY_OS_FEATURES)), file=err)


def cmd_memory(args, out=None, err=None, io=None, os_sensor=None):
    """The saint-tuner memory command. Advice only by default; --set and
    --reset write the saved setting only after an explicit y typed on a
    real terminal (there is no skip flag, like apply). Exit 0 ok, 2 on
    bad input or a refusal."""
    import json
    import sys
    from saint_observer import apply as _apply
    out = out if out is not None else sys.stdout
    err = err if err is not None else sys.stderr
    io = io or MemoryIo()
    try:
        snap = io.snap()
    except ValueError as e:
        _error_with_os_notes(err, e, os_sensor)
        return 2
    total_mib = snap["total_mib"]

    set_to = getattr(args, "set_gib", None)
    do_reset = getattr(args, "reset", False)
    if set_to is not None and do_reset:
        _error_with_os_notes(err, "pick one of --set or --reset", os_sensor)
        return 2

    if set_to is None and not do_reset:
        try:
            from saint_observer import oslayer
            sensor = os_sensor if os_sensor is not None \
                else oslayer.detect()
            view = memory_view(io, model_path=getattr(args, "model", None),
                               os_sensor=sensor)
        except ValueError as e:
            _error_with_os_notes(err, e, os_sensor)
            return 2
        if getattr(args, "json", False):
            print(json.dumps(view, indent=2, sort_keys=True), file=out)
        else:
            print(render_memory(view), file=out)
        return 0

    try:
        old = saved_setting_gib(io.state_dir)
        new = (float(default_cap_gib(total_mib)) if do_reset
               else parse_cap_value(set_to, "--set", total_mib))
    except ValueError as e:
        _error_with_os_notes(err, e, os_sensor)
        return 2
    warning = cap_warning(new, total_mib)

    print("memory for Saint: %s -> %s GiB"
          % (("none (recommended %s GiB is used)"
              % _fmt_gib(default_cap_gib(total_mib)))
             if old is None else "%s GiB" % _fmt_gib(old),
             _fmt_gib(new)), file=out)
    if do_reset:
        print("this resets to the recommended size", file=out)
    if warning:
        print("warning: %s" % warning, file=out)
    if not io.tty_present():
        print("refused: saving the memory setting needs an interactive "
              "terminal answer; nothing was written.", file=err)
        return 2
    answer = io.ask_user("Save this memory setting? [y/N] ")
    if not _apply.approved(answer):
        print("Not applied. Nothing was written.", file=out)
        return 2
    try:
        rec = save_setting_gib(new, old, state_dir=io.state_dir,
                               via="reset" if do_reset else "set")
    except OSError as e:
        print("error: could not write the setting (%s); nothing was "
              "deleted" % e, file=err)
        from saint_observer import oslayer
        print("\n".join(oslayer.engine_notes(
            os_sensor if os_sensor is not None else oslayer.detect(),
            MEMORY_OS_FEATURES)), file=err)
        return 2
    print("Saved. New size: %s GiB (was: %s)." % (
        _fmt_gib(rec["new_cap_gib"]),
        "none" if rec["old_cap_gib"] is None
        else "%s GiB" % _fmt_gib(rec["old_cap_gib"])), file=out)
    print("Setting file: %s" % rec["setting_path"], file=out)
    print("Change log: %s" % rec["log_path"], file=out)
    print("Every launch plan Saint prints now uses this size; "
          "--memory-cap-gib and SAINT_MEMORY_CAP_GIB still override it.",
          file=out)
    return 0
