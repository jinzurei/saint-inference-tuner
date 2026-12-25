"""Advice-only Saint CLI output and explicit --run path for local Buckwell."""
from __future__ import annotations

import argparse
import json
import os
import shlex

from .engines import buckwell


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
    if any(token < 0 or token > buckwell.MAX_TOKEN_ID for token in tokens):
        raise argparse.ArgumentTypeError(
            "token IDs must be non-negative 32-bit integers"
        )
    return tokens


def parse_int_in_range(lo, hi, label):
    def _parse(value):
        try:
            number = int(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError("%s must be an integer" % label) from exc
        if not (lo <= number <= hi):
            raise argparse.ArgumentTypeError(
                "%s must be between %d and %d" % (label, lo, hi)
            )
        return number

    return _parse


def parse_float_in_range(lo, hi, label, *, lo_open=False):
    def _parse(value):
        try:
            number = float(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError("%s must be a number" % label) from exc
        below = number <= lo if lo_open else number < lo
        if below or number > hi:
            raise argparse.ArgumentTypeError("%s is outside the supported range" % label)
        return number

    return _parse


def _plan_kwargs(args):
    return {
        "max_new": getattr(args, "max_new", None),
        "max_context": getattr(args, "max_context", None),
        "kv": getattr(args, "kv", None),
        "spec": getattr(args, "spec", None),
        "stop_eos": bool(getattr(args, "stop_eos", False)),
        "seed": getattr(args, "seed", None),
        "temperature": getattr(args, "temperature", None),
        "top_k": getattr(args, "top_k", None),
        "top_p": getattr(args, "top_p", None),
        "reproducible": bool(getattr(args, "reproducible", False)),
        "route_tail_skip": getattr(args, "route_tail_skip", None),
        "relaxed_drafting": getattr(args, "relaxed_drafting", None),
        "memory_cap_gib": getattr(args, "memory_cap_gib", None),
    }


def _sensor_dict(sensor):
    from . import oslayer

    if sensor is None:
        sensor = oslayer.detect()
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    return sensor


def build_plan(args, sensor=None):
    sensor = _sensor_dict(sensor)
    available, reason = buckwell.availability(sensor)
    if not available:
        raise RuntimeError(reason)
    binary = os.environ.get(buckwell.BUCKWELL_LAUNCH_ENV, "")
    model_path = getattr(args, "model", None)
    tokens = getattr(args, "tokens", None)
    if not binary or not os.path.isfile(binary):
        raise RuntimeError("Buckwell binary is not configured or does not exist.")
    if not model_path or not os.path.isfile(model_path):
        raise RuntimeError("An existing --model path is required.")
    if tokens is None:
        raise RuntimeError("Explicit --tokens are required.")
    return buckwell.launch_plan(
        sensor,
        model_path=model_path,
        tokens=tokens,
        matched_comparison=bool(getattr(args, "matched_plan", False)),
        **_plan_kwargs(args)
    )


def render_json_with_status(args, sensor=None, runner=None):
    sensor = _sensor_dict(sensor)
    available, reason = buckwell.availability(sensor)
    payload = {
        "engine": buckwell.BUCKWELL_ENGINE_ID,
        "os": sensor.get("os", "unknown"),
        "available": available,
        "reason": reason,
        "label": buckwell.OUTPUT_LABEL,
        "trust_tier": buckwell.TRUST_TIER,
    }
    if not available:
        payload["error"] = reason
        return json.dumps(payload, indent=2), (1 if vars(args).get("run", False) else 0)
    try:
        plan = build_plan(args, sensor=sensor)
    except RuntimeError as exc:
        payload["error"] = str(exc)
        return json.dumps(payload, indent=2), (1 if vars(args).get("run", False) else 0)
    if vars(args).get("run", False):
        try:
            result = buckwell.run_generation(
                plan,
                timeout=getattr(args, "timeout", buckwell.DEFAULT_TIMEOUT_S),
                environ=dict(os.environ),
                runner=runner,
            )
        except buckwell.BuckwellError as exc:
            payload["plan"] = plan
            payload["error"] = str(exc)
            payload["exit_code"] = exc.exit_code
            return json.dumps(payload, indent=2), 1
        result.pop("executed_argv", None)
        payload["plan"] = plan
        payload["result"] = result
    else:
        payload["plan"] = plan
    return json.dumps(payload, indent=2), 0


def render_json(args, sensor=None, runner=None):
    return render_json_with_status(args, sensor=sensor, runner=runner)[0]


def _render_run_lines(args, plan, runner):
    lines = [
        "",
        "Explicit --run requested: executing the planned one-shot command once.",
    ]
    try:
        result = buckwell.run_generation(
            plan,
            timeout=getattr(args, "timeout", buckwell.DEFAULT_TIMEOUT_S),
            environ=dict(os.environ),
            runner=runner,
        )
    except buckwell.BuckwellError as exc:
        lines.append("Buckwell generation failed: %s" % exc)
        return lines, 1
    lines.extend((
        "Generated token IDs: %s" % " ".join(str(t) for t in result["tokens"]),
        "Generated tokens: %d" % result["n_generated"],
        "Tokens MD5: %s" % result["tokens_md5"],
        "Path identity: %s" % result["path_identity"]["status"],
        result["path_identity"]["note"],
        "Decode tok/s: %s (%s)"
        % (result["decode_tps"], result["speed_source"] or "not reported"),
        "Prefill tok/s: %s (%s)"
        % (result["prefill_tps"], result["speed_source"] or "not reported"),
        "Wall seconds (including model load): %.3f" % result["wall_s"],
        "Output label: %s" % result["label"],
        "Saint ran this once at your explicit --run request; these are "
        "engine-reported rates, not a Saint speedup or output-identity result.",
    ))
    return lines, 0


def render_text(args, sensor=None, runner=None):
    return render_with_status(args, sensor=sensor, runner=runner)[0]


def render_with_status(args, sensor=None, runner=None):
    from . import oslayer

    sensor = _sensor_dict(sensor)
    is_run = bool(vars(args).get("run", False))
    available, reason = buckwell.availability(sensor)
    lines = [
        (
            "Buckwell explicit generation run (--run requested by the caller)."
            if is_run
            else "Buckwell launch plan (advice only; Saint never starts or executes it)."
        ),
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

    plan = None
    if not available:
        lines.append("Buckwell is not recommended here: " + reason)
    elif binary_present and model_present and tokens is not None:
        try:
            plan = build_plan(args, sensor=sensor)
        except RuntimeError as exc:
            lines.append("Launch plan unavailable: " + str(exc))
        else:
            lines.extend((
                "",
                "Explicit run command:" if is_run else "Copy-only command plan:",
                shlex.join(plan["argv"]),
                "Output label: " + plan["label"],
                "Path identity: %s" % plan["path_identity"]["status"],
                plan["path_identity"]["note"],
                "Trust: " + plan["trust_tier"],
            ))
            if plan["lossy_flags"]:
                lines.append(
                    "Lossy routing flags active (changes output): "
                    + ", ".join(plan["lossy_flags"])
                )
            comparison = plan.get("matched_comparison")
            if comparison is not None:
                lines.extend((
                    "",
                    "Matched comparison plan (read only; nothing is executed):",
                    "Reproducible mode (changes output): helps comparisons by "
                    "fixing the engine's adaptive expert-placement decisions so "
                    "greedy requests replay the same text.",
                    "Pros: makes the compared requests more repeatable.",
                    "Cons: may be slower because it gives up measured-cost adaptation.",
                    "Technical details: --reproducible is included in both launch "
                    "argvs only when requested; the resident GEN request is unchanged.",
                    "One-shot argv: " + shlex.join(comparison["one_shot_argv"]),
                    "Resident --serve argv: " + shlex.join(comparison["resident_argv"]),
                    "Resident GEN request: " + comparison["resident_gen_request"],
                    "Matched prompt token IDs: "
                    + ",".join(str(token) for token in comparison["prompt_tokens"]),
                    "Matched max_new: %d" % comparison["max_new"],
                    "Reproducible requested for both launches: %s"
                    % ("yes" if comparison["reproducible_requested"] else "no"),
                    "Path identity: " + comparison["path_identity"]["status"],
                ))
    else:
        lines.append(
            "Launch plan unavailable until the required OS support, binary, "
            "model file and token IDs are confirmed."
        )

    if is_run:
        if plan is None:
            lines.extend(("", "Buckwell generation not run: no valid launch plan."))
            return "\n".join(lines), 1
        run_lines, rc = _render_run_lines(args, plan, runner)
        lines.extend(run_lines)
        return "\n".join(lines), rc

    lines.extend((
        "",
        "Approval wording: Do you explicitly approve running this exact "
        "command yourself? Answer yes or no. Saint does not collect that "
        "answer and will never execute the command unless you pass --run.",
    ))
    return "\n".join(lines), 0
