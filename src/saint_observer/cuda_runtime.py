"""CUDA runtime mismatch check (advice only).

Some llama.cpp builds work only with a bundled CUDA runtime: when they
load the system libcudart at runtime they can fail to see the GPU.
This module detects that mismatch: the libcudart the engine binary
resolves through ldd, any bundled libcudart found next to the engine,
and whether the engine lists CUDA devices. It never changes an engine
setting, installs a runtime, or runs a benchmark.
"""
import os
import re
import subprocess

# Fallback directories that contain a bundled libcudart.so*: caller-supplied
# or auto-detected next to the engine. Empty by default.
DEFAULT_TIMEOUT_SECONDS = 60


def default_runner(argv, env=None, timeout=DEFAULT_TIMEOUT_SECONDS):
    """Run an external command, returning (returncode or None, text)."""
    try:
        proc = subprocess.run(argv, env=env, capture_output=True, text=True,
                              timeout=timeout)
        return proc.returncode, proc.stdout + proc.stderr
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, str(exc)


def parse_devices(text):
    """Parse the 'Available devices:' section of an engine's --list-devices."""
    devices = []
    in_section = False
    for line in str(text).splitlines():
        if "Available devices:" in line:
            in_section = True
            continue
        if not in_section:
            continue
        stripped = line.strip()
        if not stripped:
            continue
        if stripped == "(none)":
            return []
        m = re.match(r"(CUDA\d+):\s*(.+?)\s*\((\d+)\s*MiB,\s*(\d+)\s*MiB\s*free\)", stripped)
        if m:
            devices.append({
                "id": m.group(1),
                "name": m.group(2).strip(),
                "total_mib": int(m.group(3)),
                "free_mib": int(m.group(4)),
            })
    return devices


def cudart_from_ldd(text):
    """Parse the libcudart the engine resolves via ldd."""
    for line in str(text).splitlines():
        if "libcudart" not in line:
            continue
        m = re.match(r"\s*(libcudart\.so\.\S+)\s*=>\s*(.*)", line)
        if not m:
            continue
        soname = m.group(1)
        rest = m.group(2).strip()
        if rest.startswith("not found"):
            path = None
        else:
            parts = rest.split()
            path = parts[0] if parts else None
        return {"soname": soname, "path": path}
    return None


def runtime_version(path):
    """Version string from a libcudart path, e.g. 13.0."""
    if not path:
        return None
    try:
        real = os.path.realpath(path)
    except OSError:
        real = path
    m = re.search(r"libcudart\.so\.(\d+(?:\.\d+)*)", os.path.basename(real))
    if not m:
        return None
    return m.group(1)


def driver_version(runner):
    """Driver version from nvidia-smi, best-effort."""
    try:
        rc, out = runner(["nvidia-smi", "--query-gpu=driver_version",
                          "--format=csv,noheader"])
    except (OSError, subprocess.TimeoutExpired):
        return None
    if rc is None:
        return None
    for line in str(out).splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return None


def bundled_cudart(dir_path):
    """Bundled libcudart.so* files (if any) in dir_path."""
    if not dir_path or not os.path.isdir(dir_path):
        return []
    try:
        files = [f for f in os.listdir(dir_path) if f.startswith("libcudart.so")]
    except OSError:
        return []
    files = sorted(files)
    if not files:
        return []
    return [{"file": f, "path": os.path.join(dir_path, f),
             "version": runtime_version(os.path.join(dir_path, f))}
            for f in files]


def find_bundled_dirs(engine_path, explicit=None):
    """Candidate bundled-runtime directories: explicit, the engine dir, and
    bundled libcudart directories next to the engine or in the parent opt
    directory (the opt directory itself and its immediate subdirectories)."""
    dirs = []
    if explicit:
        dirs.append(os.path.abspath(explicit))
    engine_dir = os.path.dirname(os.path.abspath(engine_path)) if engine_path else None
    if engine_dir and os.path.isdir(engine_dir) and engine_dir not in dirs:
        dirs.append(engine_dir)
    if engine_dir:
        parent = os.path.dirname(engine_dir)
        if os.path.isdir(parent) and os.path.basename(parent) == "opt":
            if bundled_cudart(parent) and parent not in dirs:
                dirs.append(parent)
            for sub in sorted(os.listdir(parent)):
                sub_dir = os.path.join(parent, sub)
                if os.path.isdir(sub_dir) and bundled_cudart(sub_dir) and sub_dir not in dirs:
                    dirs.append(sub_dir)
    return dirs


def _try_engine(engine_path, env, runner):
    try:
        rc, out = runner([engine_path, "--list-devices"], env=env)
        return parse_devices(out), out
    except (OSError, subprocess.TimeoutExpired):
        return [], ""


def check(engine_path, alt_lib_dirs=(), runner=None, env=None):
    """Check an engine binary against the system CUDA runtime.

    Runs `engine --list-devices` with the default environment, then ldd on
    the engine's libggml-cuda.so, and parses the libcudart that resolves.
    When nothing lists devices, tries each caller-supplied bundled runtime
    directory with LD_LIBRARY_PATH pointed at it (the bundled runtime is a
    known fix for the mismatch). Returns a dict with:
      status: "ok" | "mismatch" | "no_gpu" | "unknown"
      engines, devices, system_cudart, system_runtime_version, driver_version,
      bundled (dirs and libcudart files), fallback (the working bundled dir)
    Advice only: no GPU work beyond list-devices, no engine started.
    """
    runner = runner or default_runner
    base_env = dict(os.environ) if env is None else dict(env)

    if not engine_path or not isinstance(engine_path, str):
        return {"status": "unknown", "engine": engine_path,
                "devices": [], "system_cudart": None,
                "system_runtime_version": None, "driver_version": None,
                "bundled": [], "fallback": None, "error": "missing --engine PATH"}

    devices, list_out = _try_engine(engine_path, base_env, runner)

    system_cudart = None
    system_runtime_version = None
    engine_dir = os.path.dirname(os.path.abspath(engine_path))
    backend = os.path.join(engine_dir, "libggml-cuda.so")
    if os.path.exists(backend):
        try:
            rc, ldd_out = runner(["ldd", backend])
        except (OSError, subprocess.TimeoutExpired):
            rc, ldd_out = None, ""
        system_cudart = cudart_from_ldd(ldd_out)
        if system_cudart and system_cudart.get("path"):
            system_runtime_version = runtime_version(system_cudart["path"])

    bundled = []
    for dir_path in alt_lib_dirs:
        for item in bundled_cudart(dir_path):
            bundled.append({"dir": dir_path, **item})

    driver = driver_version(runner)

    status = "ok"
    fallback = None
    if not devices:
        for dir_path in alt_lib_dirs:
            items = bundled_cudart(dir_path)
            if not items:
                continue
            env_copy = dict(base_env)
            existing = env_copy.get("LD_LIBRARY_PATH")
            env_copy["LD_LIBRARY_PATH"] = dir_path + (":" + existing if existing else "")
            devs, _ = _try_engine(engine_path, env_copy, runner)
            if devs:
                fallback = {
                    "lib_dir": dir_path,
                    "runtime_version": runtime_version(items[-1]["path"]),
                    "devices": devs,
                }
                status = "mismatch"
                break
        if fallback is None:
            status = "no_gpu"
    return {
        "status": status,
        "engine": engine_path,
        "devices": devices,
        "system_cudart": system_cudart,
        "system_runtime_version": system_runtime_version,
        "driver_version": driver,
        "bundled": bundled,
        "fallback": fallback,
        "list_devices_output": list_out,
    }
