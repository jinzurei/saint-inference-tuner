"""
saint_observer.gpu_unlock

Opt-in GPU power/clock tuning ADVISOR gated by a warning.

This module NEVER executes any command itself and never uses sudo.
It only prints advisory text. The user must manually run any suggested
commands at their own risk.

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

import subprocess
import shlex

WARNING_BANNER = (
    "\033[1;31m"
    "WARNING: Changing GPU power limits and clock speeds can crash your system, "
    "cause overheating, void your warranty, and may result in hardware damage. "
    "You must be able to undo changes with the rollback commands listed below. "
    "Proceed only if you fully understand the risks."
    "\033[0m"
)

GPU_UNLOCK_LAY = {
    "what": (
        "An opt-in advisory layer that suggests GPU power limit and clock "
        "speed commands for NVIDIA GPUs via nvidia-smi. It never executes "
        "anything itself; it only prints the commands for the user to run "
        "manually if they accept the risk."
    ),
    "pros": (
        "Can unlock higher power limits for sustained performance, lock "
        "clock speeds for consistency in inference workloads, and provide "
        "a clear rollback path so the user can revert changes easily."
    ),
    "cons": (
        "Overclocking or raising power limits can cause system instability, "
        "thermal throttling, hardware damage, or void the GPU warranty. "
        "Not all GPUs support all tuning parameters. The user must accept "
        "full responsibility for any changes they apply."
    ),
    "who": (
        "Local inference users who want to squeeze more performance from "
        "their NVIDIA GPU and understand the risks of modifying power and "
        "clock settings. Not recommended for users who are unfamiliar with "
        "GPU tuning or who rely on their system for critical work."
    ),
}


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


def preflight(run=None):
    """Query nvidia-smi for GPU info in a read-only fashion.

    Args:
        run: A callable that accepts a list of strings (the command) and
             returns stdout as a string, or None on failure. Defaults to
             an internal subprocess-based implementation.

    Returns:
        A dict with parsed GPU info on success, or {"ok": False, "reason": ...}
        if the tool is missing or output is unparsable.
    """
    if run is None:
        run = _default_run

    cmd = [
        "nvidia-smi",
        "--query-gpu=name,driver_version,power.limit,power.default_limit,"
        "power.max_limit,clocks.max.sm,clocks.max.mem",
        "--format=csv,noheader,nounits",
    ]

    output = run(cmd)

    if output is None:
        return {"ok": False, "reason": "nvidia-smi not found or returned an error"}

    lines = [line.strip() for line in output.strip().splitlines() if line.strip()]
    if not lines:
        return {"ok": False, "reason": "nvidia-smi returned empty output"}

    # Parse the first GPU line
    fields = [f.strip() for f in lines[0].split(",")]
    if len(fields) < 7:
        return {"ok": False, "reason": f"Unexpected output format: expected 7 fields, got {len(fields)}"}

    try:
        info = {
            "ok": True,
            "name": fields[0],
            "driver_version": fields[1],
            "power_limit_w": float(fields[2]),
            "power_default_limit_w": float(fields[3]),
            "power_max_limit_w": float(fields[4]),
            "clocks_max_sm_mhz": float(fields[5]),
            "clocks_max_mem_mhz": float(fields[6]),
        }
    except (ValueError, IndexError) as exc:
        return {"ok": False, "reason": f"Failed to parse nvidia-smi output: {exc}"}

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

    apply_cmds = []
    rollback_cmds = []

    default_w = preflight_info["power_default_limit_w"]
    max_w = preflight_info["power_max_limit_w"]
    current_w = preflight_info["power_limit_w"]
    max_sm = preflight_info["clocks_max_sm_mhz"]

    # Validate and build power limit command
    if power_limit_w is not None:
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
    lines = list(oslayer.EXPLAIN["gpu_unlock"]["explain"]("gpu_unlock", sensor or {}))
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
    if info["power_max_limit_w"] > info["power_limit_w"]:
        return plan(info, power_limit_w=info["power_max_limit_w"])
    return {"ok": True, "apply": [], "rollback": []}


NO_MEASURED_SPEEDUP = (
    "Saint has not measured any speedup from these settings on your machine. They may "
    "do nothing for decode speed; they do not change model output."
)


def main_flow(argv_accept, info, sensor=None, **kw):
    """Produce the final advisory text based on user acceptance.

    Args:
        argv_accept: bool indicating whether the user passed --i-accept-the-risk.
        info: A dict as returned by preflight().
        **kw: Passed through to plan() (power_limit_w, lock_sm_mhz).

    Returns:
        A string of advisory text.
    """
    if sensor is not None:
        gate = os_gate(sensor)
        if gate["status"] != "available":
            head = ("gpu-unlock is not available here." if gate["status"] == "unavailable"
                    else "Saint could not confirm support for gpu-unlock, so it will not recommend it.")
            return (
                f"{WARNING_BANNER}\n\n{head}\n" + "\n".join(gate["lines"]) +
                "\nNo commands are shown. Nothing was changed."
            )

    if not argv_accept:
        return (
            f"{WARNING_BANNER}\n\n"
            "Re-run with --i-accept-the-risk to see the commands. "
            "Nothing was changed."
        )

    if not info.get("ok", False):
        return (
            f"{WARNING_BANNER}\n\n"
            f"Cannot produce a plan: {info.get('reason', 'unknown error')}"
        )

    result = plan(info, **kw)

    if not result.get("ok", False):
        return (
            f"{WARNING_BANNER}\n\n"
            f"Invalid plan: {result.get('reason', 'unknown error')}"
        )

    lines = [WARNING_BANNER, ""]

    if result["apply"]:
        lines.append("To apply changes, run:")
        for cmd in result["apply"]:
            lines.append(f"  {cmd}")
        lines.append("")

    if result["rollback"]:
        lines.append("To rollback changes, run:")
        for cmd in result["rollback"]:
            lines.append(f"  {cmd}")
        lines.append("")

    lines.append(NO_MEASURED_SPEEDUP)
    lines.append(
        "Saint did not run any of these. Run them yourself only if you accept the risk."
    )

    return "\n".join(lines)
