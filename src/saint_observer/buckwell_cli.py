"""Advice-only Saint CLI output for a local Buckwell launch plan."""
from __future__ import annotations

import argparse
import os
import shlex


def parse_token_ids(value):
    parts = value.split(",")
    if not parts or any(not part.strip() for part in parts):
        raise argparse.ArgumentTypeError(
            "token IDs must be a comma-separated list of non-negative integers"
        )
    try:
        tokens = [int(part.strip()) for part in parts]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "token IDs must be a comma-separated list of non-negative integers"
        ) from exc
    if any(token < 0 for token in tokens):
        raise argparse.ArgumentTypeError("token IDs must be non-negative integers")
    return tokens


def render_text(args, sensor=None):
    from . import oslayer
    from .engines import buckwell

    if sensor is None:
        sensor = oslayer.detect()
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}

    available, reason = buckwell.availability(sensor)
    lines = [
        "Buckwell launch plan (advice only; Saint never starts or executes it).",
        "OS detected: " + oslayer.detected_os_phrase(sensor),
        "",
        "OS support details:",
        *oslayer.engine_notes(sensor, ("basalt",)),
        "",
        "In plain words: Buckwell is another way to run a Basalt model. Some "
        "modes do extra packing work or skip experts to try a different "
        "speed/quality tradeoff, and the answer can change.",
        "Technical details: Buckwell is a public MIT patch on Basalt. Full "
        "tier repacks dense weights at load; Balanced and Fast can skip "
        "experts, and Fast relaxes draft verification, so it is not lossless.",
        "Saint checks the OS feature signal and local file paths only; it "
        "cannot verify the driver, runtime or model compatibility, so a "
        "manually run command can still fail.",
        "Pros: a locally built alternative for a supported NVIDIA Blackwell "
        "setup, with a command you can review before choosing to run it.",
        "Cons: output changes; exact output identity and speed are not "
        "established by Saint; use requires a compatible local binary and "
        "model, and support is OS/GPU dependent.",
        "Evidence: " + buckwell.advice(),
        "",
        "Plan inputs:",
    ]

    binary = os.environ.get(buckwell.BUCKWELL_LAUNCH_ENV, "")
    binary_present = bool(binary) and os.path.isfile(binary)
    if not binary:
        lines.append(
            "Buckwell binary is not configured. Set SAINT_BUCKWELL_BIN to "
            "the existing Buckwell server binary; Saint will not guess its path."
        )
    elif not binary_present:
        lines.append("Buckwell binary is missing at the configured path: " + binary)
    else:
        lines.append("Buckwell binary exists at the configured path: " + binary)

    model_path = getattr(args, "model", None)
    model_present = bool(model_path) and os.path.isfile(model_path)
    if not model_path:
        lines.append(
            "No model path was provided. Pass --model PATH for an existing "
            "model file; Saint will not guess one."
        )
    elif not model_present:
        lines.append("Model file is missing at the provided path: " + model_path)
    else:
        lines.append("Model file exists at the provided path: " + model_path)

    tokens = getattr(args, "tokens", None)
    if tokens is None:
        lines.append(
            "No token IDs were provided. Pass --tokens ID,ID,...; Saint will "
            "not invent token IDs."
        )

    if not available:
        lines.append("Buckwell is not recommended here: " + reason)
    elif binary_present and model_present and tokens is not None:
        try:
            plan = buckwell.launch_plan(
                sensor, model_path=model_path, tokens=tokens
            )
        except RuntimeError as exc:
            lines.append("Launch plan unavailable: " + str(exc))
        else:
            lines.extend((
                "",
                "Copy-only command plan:",
                shlex.join(plan["argv"]),
                "Output label: " + plan["label"],
                "Trust: " + plan["trust_tier"],
            ))
    else:
        lines.append(
            "Launch plan unavailable until the required OS support, binary, "
            "model file and token IDs are confirmed."
        )

    lines.extend((
        "",
        "Approval wording: Do you explicitly approve running this exact "
        "command yourself? Answer yes or no. Saint does not collect that "
        "answer and will never execute the command.",
    ))
    return "\n".join(lines)
