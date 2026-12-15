"""Opt-in, advice-only launch plan for fawn's public Buckwell patch."""
from __future__ import annotations

import os

from saint_observer import oslayer

BUCKWELL_ENGINE_ID = "buckwell"
BUCKWELL_LAUNCH_ENV = "SAINT_BUCKWELL_BIN"
BUCKWELL_STATUS = (
    "public MIT patch on Basalt; built locally; not live GPU tested by Saint"
)
OUTPUT_LABEL = "changes output"
TRUST_TIER = "semi-trusted, built locally; not live GPU tested by Saint"

_ADVICE = (
    "Buckwell is a public MIT patch on Basalt "
    "(https://github.com/fawnster/buckwell-v1), built locally but not live "
    "GPU tested by Saint. "
    "Opt-in, advice only, changes output. Reported by the author on a laptop "
    "RTX 5070 Ti (383 tok/s Full tier vs 238 stock Basalt), not measured by "
    "Saint."
)


def availability(os_sensor=None) -> tuple[bool, str]:
    """Return whether Basalt is confirmed available, and why otherwise."""
    state, sentences = oslayer.engine_gate(os_sensor, "basalt")
    if state is True:
        return True, ""
    os_name = (os_sensor or {}).get("os", "unknown")
    if os_name == "macos":
        explanation = "Basalt does not run on macOS, so Buckwell is not recommended."
    elif os_name == "unknown":
        explanation = (
            "Basalt support could not be confirmed on an unknown OS, so "
            "Buckwell is not recommended."
        )
    else:
        explanation = "Basalt is not available on this OS, so Buckwell is not recommended."
    if sentences:
        explanation += " " + " ".join(sentences)
    return False, explanation


def buckwell_build_present() -> bool:
    """True only when the configured binary path names an existing file."""
    path = os.environ.get(BUCKWELL_LAUNCH_ENV, "")
    return bool(path) and os.path.isfile(path)


def launch_command(binary: str | None = None) -> list[str]:
    """Return command data only; Saint never starts the engine.

    Raises RuntimeError when no binary is configured, so callers cannot
    silently fall back to another engine.
    """
    configured = os.environ.get(BUCKWELL_LAUNCH_ENV, "")
    binary = binary or configured
    if not configured or not binary:
        raise RuntimeError(
            "Buckwell engine has no build configured; set SAINT_BUCKWELL_BIN "
            "to the Buckwell server binary."
        )
    if not os.path.isfile(binary):
        raise RuntimeError(
            "Buckwell binary does not exist at the configured path: %s"
            % binary
        )
    return [binary, "--spec-type", "buckwell"]


def launch_plan(os_sensor=None, binary: str | None = None) -> dict:
    """Build an opt-in command plan, gated by OS support and explicit approval."""
    available, reason = availability(os_sensor)
    if not available:
        raise RuntimeError(reason)
    argv = launch_command(binary)
    return {
        "argv": argv,
        "label": OUTPUT_LABEL,
        "trust_tier": TRUST_TIER,
        "opt_in": True,
        "advice_only": True,
        "approval": (
            "printed for you to run after your explicit y/N approval each "
            "time; Saint never starts it"
        ),
    }


def advice() -> str:
    return _ADVICE