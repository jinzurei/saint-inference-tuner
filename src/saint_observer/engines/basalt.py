"""Basalt adapter (build step 40): detection and config only.

Basalt is credited in Saint's prior-work notes for picking verify width from
measured cost. Saint does not know Basalt's CLI, support matrix or log
format, so this adapter detects an installed binary, sketches nothing it
cannot verify, and needs a caller-supplied pattern for speed lines.
"""
from saint_observer.engines.base import EngineSpec

SPEC = EngineSpec(
    name="basalt",
    title="Basalt",
    kind="binary",
    binaries=("basalt", "basalt-server"),
    packages=("basalt",),
    install_hint=("no verified install command; installs only ever via pip "
                  "into a fresh venv in a fresh directory, and only with "
                  "Jin's approval"),
    default_port=18283,
    notes="detection and config only; CLI, support matrix and log format "
          "are unverified",
)


def build_argv(model_path, port=None, spec=SPEC, extra=()):
    """No verified CLI: returns None with the reason."""
    return None


def supports(model_facts, machine):
    """(verdict, reason); Basalt's support matrix is unknown to Saint."""
    return ("unknown", "Basalt's model and quant support is unverified; "
            "treat as not supported until measured")
