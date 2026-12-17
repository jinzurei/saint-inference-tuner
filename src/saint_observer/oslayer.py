"""OS layer detection (step 1 of the cross-OS work): what Saint can say about this computer's
OS, chip and GPU, and which features work here and why. Every probe goes through injected
callables (platform_system, machine, env, which, read_text, run) so tests can simulate any OS
without touching the real machine. Nothing is deleted, nothing is started, nothing is written."""
import os
import sys

FEATURE_IDS = ("systemd_memory_cap", "job_object_memory_cap", "hard_memory_cap",
               "proc_sys_readings", "cgroup_pressure", "zram", "direct_io", "optane_numa",
               "gpu_unlock", "basalt", "llama_cpp_cuda", "llama_cpp_metal", "mlx",
               "systemd_dropin_settings", "cuda_server_engines", "typed_ahead_clear",
               "game_detection", "systemd_journal", "idle_hardware_probe",
               "engine_unit_detection", "npu_check")

UNKNOWN_PHRASE = "Saint could not confirm support on this machine, so it will not recommend this."

LINUX_ONLY_IDS = ("systemd_memory_cap", "systemd_dropin_settings", "proc_sys_readings",
                  "cgroup_pressure", "zram", "direct_io", "optane_numa",
                  "game_detection", "systemd_journal", "idle_hardware_probe",
                  "engine_unit_detection", "npu_check")


def _default_read_text(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except Exception:
        return None


def _default_run(argv):
    try:
        import subprocess
        return subprocess.run(argv, capture_output=True, text=True, timeout=10)
    except Exception:
        return None


def _default_which(name):
    import shutil
    try:
        return shutil.which(name)
    except Exception:
        return None


def _normalize_arch(machine):
    m = (machine or "").strip().lower()
    if not m:
        return "unknown"
    if m in ("amd64", "x64"):
        return "x86_64"
    if m in ("aarch64", "armv8", "armv8l"):
        return "arm64"
    return m


def _detect_os(platform_system):
    s = (platform_system or "").strip().lower()
    if s == "linux":
        return "linux"
    if s == "windows":
        return "windows"
    if s == "darwin":
        return "macos"
    return "unknown"


def _chip_for(os_name, arch):
    if os_name == "macos":
        if arch == "arm64":
            return "apple_silicon"
        if arch == "x86_64":
            return "intel_mac"
        return "unknown"
    if arch in ("x86_64", "arm64"):
        return arch
    return "unknown"


def _gpu_backend(os_name, chip, which, run):
    try:
        path = which("nvidia-smi")
    except Exception:
        path = None
    if path:
        try:
            res = run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
        except Exception:
            res = None
        if res is None:
            return "unknown"
        rc = getattr(res, "returncode", None)
        out = getattr(res, "stdout", "") or ""
        if rc != 0:
            return "unknown"
        return "cuda" if out.strip() else "none"
    if os_name == "macos" and chip == "apple_silicon":
        return "metal"
    if os_name == "macos":
        return "none"
    if os_name in ("linux", "windows"):
        return "none"
    return "unknown"


def _features_for(os_name, chip, gpu):
    f = {}
    unknown_os = os_name == "unknown"
    for fid in LINUX_ONLY_IDS:
        if unknown_os:
            f[fid] = "unknown"
        elif os_name == "linux":
            f[fid] = True
        else:
            f[fid] = False
    if unknown_os:
        f["job_object_memory_cap"] = "unknown"
    elif os_name == "windows":
        f["job_object_memory_cap"] = True
    else:
        f["job_object_memory_cap"] = False
    if unknown_os:
        f["hard_memory_cap"] = "unknown"
    elif os_name == "macos":
        f["hard_memory_cap"] = False
    else:
        f["hard_memory_cap"] = True
    if unknown_os or gpu == "unknown":
        f["llama_cpp_cuda"] = "unknown"
    elif gpu == "cuda" and os_name in ("linux", "windows"):
        f["llama_cpp_cuda"] = True
    else:
        f["llama_cpp_cuda"] = False
    if unknown_os or gpu == "unknown":
        f["gpu_unlock"] = "unknown"
    elif os_name == "linux" and gpu == "cuda":
        f["gpu_unlock"] = True
    else:
        f["gpu_unlock"] = False
    if unknown_os or gpu == "unknown":
        f["basalt"] = "unknown"
    elif os_name in ("linux", "windows") and gpu == "cuda":
        f["basalt"] = True
    else:
        f["basalt"] = False
    # qwengine, vLLM and SGLang need an NVIDIA CUDA GPU. Linux is where they are built and
    # tested; Windows support is not confirmed, so Saint treats them as not available there.
    if unknown_os or gpu == "unknown":
        f["cuda_server_engines"] = "unknown"
    elif os_name == "linux" and gpu == "cuda":
        f["cuda_server_engines"] = True
    else:
        f["cuda_server_engines"] = False
    for fid in ("llama_cpp_metal", "mlx"):
        if unknown_os:
            f[fid] = "unknown"
        elif os_name == "macos" and chip == "apple_silicon":
            f[fid] = True
        else:
            f[fid] = False
    # Input typed before the approval prompt: the terminal driver discards it on Linux and macOS.
    # Windows has no terminal flush on a file handle, so Saint can only remove the key events it
    # sees at the front of the console buffer it opened, which is best effort and warn only.
    if unknown_os:
        f["typed_ahead_clear"] = "unknown"
    elif os_name == "linux":
        f["typed_ahead_clear"] = True
    elif os_name == "macos":
        f["typed_ahead_clear"] = True
    elif os_name == "windows":
        f["typed_ahead_clear"] = False
    else:
        f["typed_ahead_clear"] = "unknown"
    if unknown_os:
        f["game_detection"] = "unknown"
        f["systemd_journal"] = "unknown"
        f["idle_hardware_probe"] = "unknown"
    else:
        f["game_detection"] = os_name == "linux"
        f["systemd_journal"] = os_name == "linux"
        f["idle_hardware_probe"] = os_name == "linux"
    return f


def detect(platform_system=None, machine=None, env=None, which=None, read_text=None, run=None):
    """Return the sensor dict: os, wsl, arch, chip, gpu_backend, unified_memory and features."""
    import platform
    if platform_system is None:
        try:
            platform_system = {"linux": "Linux", "win32": "Windows", "cygwin": "Windows", "darwin": "Darwin"}.get(
                sys.platform, "Linux" if sys.platform.startswith("linux") else None)
        except Exception:
            platform_system = None
    if machine is None:
        try:
            machine = platform.machine()
        except Exception:
            machine = None
    if env is None:
        env = os.environ
    if which is None:
        which = _default_which
    if read_text is None:
        read_text = _default_read_text
    if run is None:
        run = _default_run

    os_name = _detect_os(platform_system)
    arch = _normalize_arch(machine)
    wsl = False
    if os_name == "linux":
        try:
            version = read_text("/proc/version")
        except Exception:
            version = None
        wsl = bool(version) and "microsoft" in version.lower()
    chip = _chip_for(os_name, arch)
    gpu = _gpu_backend(os_name, chip, which, run)
    unified = os_name == "macos" and chip == "apple_silicon"
    return {"os": os_name, "wsl": wsl, "arch": arch, "chip": chip, "gpu_backend": gpu,
            "unified_memory": unified, "features": _features_for(os_name, chip, gpu)}


def available(features, fid):
    """Fail safe: True ONLY when the feature value is True."""
    if not isinstance(features, dict):
        return False
    return features.get(fid) is True


def explain(fid, sensor):
    """Module level per-feature explanation: the sentences for this sensor, joined by a space.
    Returns the UNKNOWN_PHRASE for an unknown feature id, so callers always get a string."""
    entry = EXPLAIN.get(fid)
    if entry is None:
        return UNKNOWN_PHRASE
    return " ".join(entry["explain"](fid, sensor))


def detected_os_phrase(sensor):
    """Public one-line sentence naming the detected OS, or UNKNOWN_PHRASE when unknown."""
    return _os_phrase(sensor)


def _os_phrase(sensor):
    os_name = sensor.get("os", "unknown")
    if os_name == "unknown":
        return UNKNOWN_PHRASE
    if os_name == "macos":
        if sensor.get("chip") == "apple_silicon":
            return "Saint detected macOS on Apple Silicon."
        if sensor.get("chip") == "intel_mac":
            return "Saint detected macOS on Intel."
        return "Saint detected macOS."
    if os_name == "windows":
        return "Saint detected Windows."
    if sensor.get("wsl"):
        return "Saint detected Linux under WSL."
    return "Saint detected Linux."


def _status_sentence(entry, sensor, value):
    if value is True:
        return "That is why it is available here."
    if value is False:
        if sensor.get("os") in entry.get("warn_on_os", ()):
            return entry.get("warn_text", "Saint can only warn about this here.")
        return "That is why it is not available here."
    return UNKNOWN_PHRASE


def _compose(fid, sensor):
    entry = EXPLAIN.get(fid)
    if entry is None:
        return [UNKNOWN_PHRASE]
    value = (sensor.get("features") or {}).get(fid, "unknown")
    os_name = sensor.get("os", "unknown")
    if os_name == "unknown" or value == "unknown":
        return [UNKNOWN_PHRASE]
    return [_os_phrase(sensor), entry[os_name], _status_sentence(entry, sensor, value)]


def _entry(title, linux, windows, macos, warn_on_os=(), warn_text=None):
    entry = {"title": title, "linux": linux, "windows": windows, "macos": macos,
             "warn_on_os": tuple(warn_on_os)}
    if warn_text is not None:
        entry["warn_text"] = warn_text

    def explain(fid, sensor):
        return _compose(fid, sensor)

    entry["explain"] = explain
    return entry


EXPLAIN = {
    "systemd_memory_cap": _entry(
        "Memory cap through systemd",
        "Linux caps the engine through systemd unit settings, such as MemoryMax in a drop-in.",
        "Windows has no systemd, so there is no systemd cap here.",
        "macOS has no systemd, so there is no systemd cap here."),
    "job_object_memory_cap": _entry(
        "Memory cap through a Windows job object",
        "Job objects are a Windows mechanism, so this path is Windows only.",
        "Windows can cap a process with a job object, but Saint has not run this on Windows yet.",
        "macOS has no job objects."),
    "hard_memory_cap": _entry(
        "Hard memory cap",
        "Linux enforces the cap through systemd, so Saint can set a hard ceiling there.",
        "Windows can cap a process with a job object, but Saint has not run this on Windows yet.",
        "macOS has no equivalent hard cap for a process.",
        warn_on_os=("macos",),
        warn_text=("Saint can only warn here, not cap, and can advise about the GPU wired memory "
                   "limit (iogpu.wired_limit_mb).")),
    "proc_sys_readings": _entry(
        "Readings from /proc and /sys",
        "Linux exposes readings through /proc and /sys.",
        "Windows gives fewer readings through its own memory APIs.",
        "macOS gives fewer readings through its own memory APIs."),
    "cgroup_pressure": _entry(
        "Memory pressure from cgroups",
        "Linux reports memory pressure through cgroup files.",
        "Windows has no cgroup pressure files.",
        "macOS has no cgroup pressure files."),
    "zram": _entry(
        "Compressed swap (zram)",
        "Linux can use zram, a compressed swap device in RAM.",
        "Windows has no zram.",
        "macOS has no zram."),
    "direct_io": _entry(
        "Direct I/O",
        "Linux supports direct I/O that bypasses the page cache.",
        "Windows uses its own caching model, without this direct I/O path.",
        "macOS handles caching through its own system, without this direct I/O path."),
    "optane_numa": _entry(
        "Optane and NUMA placement",
        "Linux exposes Optane and NUMA topology for placement advice.",
        "Windows does not expose this topology the same way.",
        "macOS has no Optane or NUMA placement path here."),
    "gpu_unlock": _entry(
        "GPU unlock",
        "gpu-unlock runs only on Linux with an NVIDIA GPU, where nvidia-smi reports the "
        "power limits and accepts power and clock commands.",
        "gpu-unlock is Linux only, so it is not available here. Saint has not checked "
        "gpu-unlock on a real Windows machine; Windows was simulated only.",
        "gpu-unlock is Linux only, so it is not available here. Saint has not checked "
        "gpu-unlock on a real macOS machine; macOS was simulated only."),
    "basalt": _entry(
        "Basalt",
        "Basalt runs on NVIDIA Blackwell GPUs on Linux.",
        "Basalt runs on NVIDIA Blackwell GPUs on Linux and Windows.",
        "Basalt runs on NVIDIA Blackwell GPUs on Linux and Windows, not on Apple or Metal."),
    "llama_cpp_cuda": _entry(
        "llama.cpp with CUDA",
        "llama.cpp builds with CUDA run on NVIDIA GPUs.",
        "llama.cpp builds with CUDA also run on NVIDIA GPUs on Windows.",
        "macOS has no CUDA; llama.cpp uses Metal there."),
    "llama_cpp_metal": _entry(
        "llama.cpp with Metal",
        "Metal is Apple only, so this path is not available here.",
        "Metal is Apple only, so this path is not available here.",
        "On a Mac, Saint would tune llama.cpp with Metal."),
    "mlx": _entry(
        "MLX",
        "MLX is Apple only, so this path is not available here.",
        "MLX is Apple only, so this path is not available here.",
        "On a Mac, MLX is advice only today, not a tested adapter."),
    "cuda_server_engines": _entry(
        "CUDA server engines (qwengine, vLLM, SGLang)",
        "These engines need an NVIDIA CUDA GPU, and Linux is where they are built and tested.",
        "These engines are Linux first, and Saint could not confirm they run natively on Windows.",
        "macOS has no CUDA, so these engines do not run there."),
    "systemd_dropin_settings": _entry(
        "Settings saved as systemd drop-ins",
        "Linux settings are saved as systemd drop-ins and restored by rename.",
        "There is no systemd here, so Saint stores the approved setting in its own state folder instead of a "
        "systemd drop-in, cannot restart your engine for you, and asks you to restart it with the file loaded. "
        "The setting value is the same; the difference is who restarts. This path was tested on simulated "
        "platforms only, not yet on a real Windows machine.",
        "There is no systemd here, so Saint stores the approved setting in its own state folder instead of a "
        "systemd drop-in, cannot restart your engine for you, and asks you to restart it with the file loaded. "
        "The setting value is the same; the difference is who restarts. This path was tested on simulated "
        "platforms only, not yet on a real macOS machine.",
        warn_on_os=("windows", "macos"),
        warn_text="So apply and rollback use the setting file path here, with your approval each time."),
    "typed_ahead_clear": _entry(
        "Input typed before the approval prompt",
        "Linux discards what is queued on the controlling terminal before the prompt is drawn, through "
        "the terminal driver, and only the exact answer y is read after that.",
        "Windows has no terminal flush on a file handle: Saint removes the key presses queued at the "
        "front of the console input buffer it opened and stops at the first record that is not a key "
        "press, so mouse, focus and window size events are never removed. The C runtime key poll is "
        "only a fallback, and it watches the handle behind stdin rather than the handle the answer is "
        "read from.",
        "macOS discards what is queued on /dev/tty before the prompt is drawn, the same terminal "
        "driver call as Linux. Saint has not run this on a real macOS machine.",
        warn_on_os=("windows",),
        warn_text="So on Windows this is best effort: Saint removes the key presses it can see at "
                  "the front of the buffer and never claims the console buffer is empty, so input "
                  "typed before the prompt may still be read there."),
    "game_detection": _entry(
        "Game detection",
        "Linux can inspect /proc process command lines for known game names, but permissions and "
        "process namespaces can hide a game.",
        "Windows does not provide /proc, and Saint does not inspect Windows process APIs for games.",
        "macOS does not provide /proc, and Saint does not inspect macOS process APIs for games.",
        warn_on_os=("windows", "macos"),
        warn_text="So game detection can only warn here; Saint reports no detected game and does not label gaming."),
    "systemd_journal": _entry(
        "Engine timing from the systemd journal",
        "Linux can read timing lines from a systemd user journal with journalctl.",
        "Windows has no systemd journal; Saint reads a configured engine log file instead.",
        "macOS has no systemd journal; Saint reads a configured engine log file instead.",
        warn_on_os=("windows", "macos"),
        warn_text="So timing may be missing unless an engine log file is configured."),
    "idle_hardware_probe": _entry(
        "Idle hardware probe",
        "Linux can inspect GPU devices through sysfs, accelerator devices through /sys/class/accel, "
        "disks through lsblk, and NVIDIA details through nvidia-smi.",
        "Windows exposes devices through Windows-specific APIs, which this Linux sysfs and lsblk probe "
        "does not read.",
        "macOS exposes Apple hardware through macOS-specific tools; its Apple Silicon GPU and Neural "
        "Engine share unified memory, which this Linux probe does not inspect.",
        warn_on_os=("windows", "macos"),
        warn_text="So the probe can only warn here and will not recommend hardware it could not confirm."),
    "npu_check": _entry(
        "NPU inventory",
        "Linux can read accelerator entries from /sys/class/accel; visibility depends on the kernel and driver.",
        "Windows has device APIs for NPUs, but Saint does not query them, so NPU presence cannot be confirmed.",
        "macOS has Apple Neural Engine hardware APIs, but Saint does not query them, so NPU presence cannot be confirmed.",
        warn_on_os=("windows", "macos"),
        warn_text=UNKNOWN_PHRASE),
    "engine_unit_detection": _entry(
        "Engine service and unit detection",
        "Linux can inspect the engine's systemd user unit and process details.",
        "Windows manages services differently, and Saint does not inspect Windows services for the engine.",
        "macOS uses launchd, and Saint does not inspect launchd jobs for the engine.",
        warn_on_os=("windows", "macos"),
        warn_text="So Saint cannot confirm the engine service state here and only warns."),
}


def _status_label(sensor, fid):
    value = (sensor.get("features") or {}).get(fid, "unknown")
    if value is True:
        return "available"
    if value is False:
        entry = EXPLAIN.get(fid)
        if entry and sensor.get("os") in entry.get("warn_on_os", ()):
            return "warn only"
        return "not available"
    return "could not confirm"


def feature_status(sensor, fid):
    """Public status label for a feature on this sensor: available, not available,
    warn only, or could not confirm. Fails safe to could not confirm."""
    if not isinstance(sensor, dict):
        return "could not confirm"
    return _status_label(sensor, fid)


def _os_label(sensor):
    os_name = sensor.get("os", "unknown")
    if os_name == "macos":
        return "macOS on Apple Silicon" if sensor.get("chip") == "apple_silicon" else "macOS on Intel"
    if os_name == "windows":
        return "Windows"
    if os_name == "linux":
        return "Linux under WSL" if sensor.get("wsl") else "Linux"
    return "unknown"


def render_os_report(sensor):
    """Plain text lines: detected OS, chip, GPU backend, then one block per feature."""
    lines = ["Detected OS: " + _os_label(sensor),
             "Chip: " + (sensor.get("chip") or "unknown"),
             "GPU backend: " + (sensor.get("gpu_backend") or "unknown"),
             ""]
    for fid in FEATURE_IDS:
        lines.append(fid + ": " + _status_label(sensor, fid))
        entry = EXPLAIN[fid]
        lines.append("  Linux: " + entry["linux"])
        lines.append("  Windows: " + entry["windows"])
        lines.append("  macOS: " + entry["macos"])
        for sentence in EXPLAIN[fid]["explain"](fid, sensor):
            lines.append("  " + sentence)
    return "\n".join(lines)


# Engine name to the oslayer feature that gates it. None means the engine runs on the CPU
# anywhere, so only its GPU acceleration is explained, never gated.
ENGINE_FEATURE = {"llama.cpp": None, "llama.cpp-crossover": None, "basalt": "basalt",
                  "buckwell": "basalt", "qwengine": "cuda_server_engines",
                  "vllm": "cuda_server_engines",
                  "sglang": "cuda_server_engines"}

# Features that explain the GPU side of a command that mentions hardware or engines.
ENGINE_NOTE_IDS = ("llama_cpp_cuda", "llama_cpp_metal", "mlx", "basalt", "cuda_server_engines")


def engine_gate(sensor, engine):
    """(state, sentences) for an engine on this OS. state is True, False, "unknown" or None
    (None: the engine is not gated by the OS). Unknown means Saint could not confirm support,
    so callers must not recommend the engine."""
    fid = ENGINE_FEATURE.get(engine)
    if fid is None:
        return None, []
    if not isinstance(sensor, dict):
        return "unknown", [UNKNOWN_PHRASE]
    value = (sensor.get("features") or {}).get(fid, "unknown")
    if value is not True and value is not False:
        value = "unknown"
    return value, EXPLAIN[fid]["explain"](fid, sensor)


def engine_notes(sensor, ids=ENGINE_NOTE_IDS):
    """Plain text lines: the detected OS, then each hardware or engine feature with how Linux,
    Windows and macOS differ and why it may not work here."""
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    lines = ["OS notes (Saint detected: %s)" % _os_label(sensor)]
    for fid in ids:
        entry = EXPLAIN[fid]
        lines.append("  %s: %s" % (entry["title"], _status_label(sensor, fid)))
        lines.append("    Linux: " + entry["linux"])
        lines.append("    Windows: " + entry["windows"])
        lines.append("    macOS: " + entry["macos"])
        for sentence in entry["explain"](fid, sensor):
            lines.append("    here: " + sentence)
    return lines
