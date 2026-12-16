"""Opt-in, advice-only launch plan for fawn's public Buckwell patch."""
from __future__ import annotations

import os
from collections.abc import Sequence

from saint_observer import oslayer
from saint_observer.engines import basalt
from saint_observer.engines.base import EngineSpec

BUCKWELL_ENGINE_ID = "buckwell"
BUCKWELL_LAUNCH_ENV = "SAINT_BUCKWELL_BIN"
SPEC = EngineSpec(
    name=BUCKWELL_ENGINE_ID,
    title="Buckwell (opt-in Basalt patch)",
    kind="binary",
    binaries=("buckwell",),
    install_hint=("Buckwell is an opt-in Basalt patch; configure its locally "
                  "built binary with SAINT_BUCKWELL_BIN"),
    health_path="",
    metrics_path="",
    default_port=None,
    notes="requires a Basalt-compatible .basalt model and explicit token IDs",
)
BUCKWELL_STATUS = (
    "public MIT patch on Basalt; built locally; live smoke test generated tokens, not a speed or output-identity result"
)
OUTPUT_LABEL = "changes output"
TRUST_TIER = "semi-trusted, built locally; live smoke test generated tokens, not a speed or output-identity result"

_ADVICE = (
    "Buckwell is a public MIT patch on Basalt "
    "(https://github.com/fawnster/buckwell-v1), built locally and live "
    "smoke tested on the GPU by Saint, which generated tokens and is not a speed or output-identity result. "
    "Opt-in, advice only, changes output. Reported by the author on a laptop "
    "RTX 5070 Ti (383 tok/s Full tier vs 238 stock Basalt), not measured by "
    "Saint."
)


def availability(os_sensor=None) -> tuple[bool, str]:
    """Return whether Basalt is confirmed available, and why otherwise."""
    state, _sentences = oslayer.engine_gate(os_sensor, "basalt")
    if state is True:
        return True, ""
    sensor = os_sensor if isinstance(os_sensor, dict) else {"os": "unknown", "features": {}}
    if sensor.get("os") == "unknown":
        explanation = oslayer.UNKNOWN_PHRASE
    else:
        explanation = "Basalt is not available here, so Buckwell is not recommended."
    explanation += "\n" + "\n".join(oslayer.engine_notes(sensor, ("basalt",)))
    return False, explanation


def buckwell_build_present() -> bool:
    """True only when the configured path names an executable file."""
    path = os.environ.get(BUCKWELL_LAUNCH_ENV, "")
    return bool(path) and os.path.isfile(path) and os.access(path, os.X_OK)


def detect(environ=None):
    """Check only the configured local binary path; do not start Buckwell."""
    env = os.environ if environ is None else environ
    path = env.get(BUCKWELL_LAUNCH_ENV, "")
    present = bool(path) and os.path.isfile(path) and os.access(path, os.X_OK)
    return {
        "name": SPEC.name,
        "engine": SPEC.name,
        "installed": present,
        "source": "configured binary" if present else None,
        "binaries": ([{"name": "buckwell", "path": path}] if present else []),
        "packages": [],
        "install_hint": None if present else SPEC.install_hint,
        "note": ("found configured build; nothing was started" if present
                 else "detection only: no configured Buckwell build"),
    }


def supports(model_facts, machine=None):
    """Buckwell needs the same .basalt / Blackwell / Linux path as Basalt."""
    return basalt.supports(model_facts, machine)


def build_argv(model_path, port=None, binary=None, tokens=None, **_kwargs):
    """Return a checked Buckwell command, as data; never execute it."""
    if port is not None:
        raise ValueError("Buckwell launch path does not accept a port")
    return launch_command(binary=binary, model_path=model_path, tokens=tokens)


def launch_command(
    binary: str | None = None,
    model_path: str | None = None,
    tokens: Sequence[int] | None = None,
) -> list[str]:
    """Return command data only; Saint never starts the engine.

    Requires a configured binary and an explicit model path, so callers
    cannot silently fall back to another engine or model.
    """
    configured = os.environ.get(BUCKWELL_LAUNCH_ENV, "")
    binary = binary or configured
    if not configured or not binary:
        raise RuntimeError(
            "Buckwell engine has no build configured; set SAINT_BUCKWELL_BIN "
            "to the Buckwell server binary."
        )
    if not os.path.isfile(binary) or not os.access(binary, os.X_OK):
        raise RuntimeError(
            "Buckwell binary does not exist or is not executable at the "
            "configured path: %s"
            % binary
        )
    if not model_path:
        raise RuntimeError("Buckwell launch plan requires a model path.")
    if tokens is None:
        raise RuntimeError("Buckwell launch plan requires explicit token IDs.")
    if (
        not isinstance(tokens, Sequence)
        or isinstance(tokens, (str, bytes))
        or not tokens
    ):
        raise RuntimeError(
            "Buckwell launch plan requires a non-empty sequence of "
            "non-negative integer token IDs."
        )
    if any(
        not isinstance(token, int)
        or isinstance(token, bool)
        or token < 0
        for token in tokens
    ):
        raise RuntimeError(
            "Buckwell token IDs must be non-negative integers."
        )
    token_string = ",".join(str(token) for token in tokens)
    return [binary, "--model", model_path, "--tokens", token_string]


def launch_plan(
    os_sensor=None,
    binary: str | None = None,
    model_path: str | None = None,
    tokens: Sequence[int] | None = None,
) -> dict:
    """Build an opt-in command plan, gated by OS support and explicit approval."""
    available, reason = availability(os_sensor)
    if not available:
        raise RuntimeError(reason)
    argv = launch_command(binary=binary, model_path=model_path, tokens=tokens)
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