"""Opt-in Buckwell patch adapter for Basalt: launch plans and explicit generation paths."""
from __future__ import annotations

import hashlib
import math
import os
import queue
import re
import shlex
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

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
PATH_IDENTITY_STATUS = "not-claimed-identical"
PATH_IDENTITY_NOTE = (
    "One-shot and resident --serve generations are not claimed output-identical; "
    "their request limits, defaults, and adaptive engine state can differ."
)

KV_TYPES = ("fp16", "int8", "nvfp4", "q4_0", "k8v4", "k8v5")
MAX_NEW_LIMIT = 65536
MAX_CONTEXT_LIMIT = 2147483639
MAX_TOKEN_ID = 2147483647
MAX_SPEC = 64
MAX_ROUTE_TAIL_SKIP = 64
MAX_SEED = (1 << 64) - 1
DEFAULT_TIMEOUT_S = 180.0
DEFAULT_STARTUP_TIMEOUT_S = 180.0

_RESERVED_ARGS = frozenset({
    "--model", "--tokens", "--tokens-file", "--serve", "serve", "generate",
    "--max-new", "--max-context", "--kv", "--spec", "--stop-eos", "--eos-ids",
    "--seed", "--temperature", "--top-k", "--top-p", "--reproducible",
    "--route-tail-skip", "--relaxed-drafting",
})

_ADVICE = (
    "Buckwell is a public MIT patch on Basalt "
    "(https://github.com/fawnster/buckwell-v1), built locally and live "
    "smoke tested on the GPU by Saint, which generated tokens and is not a speed or output-identity result. "
    "Opt-in, advice only, changes output. Reported by the author on a laptop "
    "RTX 5070 Ti (383 tok/s Full tier vs 238 stock Basalt), not measured by "
    "Saint."
)

_DECODE_RE = re.compile(
    r"^decode\s+(\d+)\s+tokens\s+in\s+([0-9.]+)\s+ms\s+->\s+([0-9.]+)\s+tok/s\s*$",
    re.MULTILINE,
)
_PREFILL_RE = re.compile(
    r"^prefill\s+(\d+)\s+tokens\s+in\s+([0-9.]+)\s+ms\s+->\s+([0-9.]+)\s+tok/s"
    r"(?:\s+\(time to first token\s+([0-9.]+)\s+ms\))?\s*$",
    re.MULTILINE,
)
_PROMPT_LINE_RE = re.compile(r"^prompt\s+:\s*(.*)$", re.MULTILINE)
_OUTPUT_LINE_RE = re.compile(r"^output\s+:\s*(.*)$", re.MULTILINE)
_ERROR_LINE_RE = re.compile(
    r"(?:basalt:\s*error:|out of memory|cudaMalloc failed|unknown argument:|"
    r"empty prompt|cannot open|failed to load)",
    re.IGNORECASE,
)


class BuckwellError(RuntimeError):
    """A Buckwell launch or generation failed before a complete response."""

    def __init__(
        self,
        message: str,
        *,
        exit_code: int | None = None,
        stdout: str = "",
        stderr: str = "",
    ) -> None:
        super().__init__(message)
        self.exit_code = exit_code
        self.stdout = stdout
        self.stderr = stderr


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


def _resolve_binary(binary: str | None) -> str:
    configured = os.environ.get(BUCKWELL_LAUNCH_ENV, "")
    exe = binary or configured
    if not configured or not exe:
        raise RuntimeError(
            "Buckwell engine has no build configured; set SAINT_BUCKWELL_BIN "
            "to the Buckwell server binary."
        )
    if not os.path.isfile(exe):
        raise RuntimeError(
            "Buckwell binary does not exist at the configured path: %s" % exe
        )
    if not os.access(exe, os.X_OK):
        raise RuntimeError("Buckwell binary is not executable: %s" % exe)
    return exe


def _resolve_model_path(model_path: str | None) -> str:
    if not model_path or not isinstance(model_path, str):
        raise RuntimeError("Buckwell launch plan requires a model path.")
    resolved = os.path.expanduser(model_path)
    if resolved.lower().endswith(".gguf"):
        raise RuntimeError(
            "Buckwell loads .basalt packs, not .gguf files: %s" % resolved
        )
    if not os.path.isfile(resolved):
        raise RuntimeError(
            "Buckwell model file does not exist at the provided path: %s" % resolved
        )
    if not os.access(resolved, os.R_OK):
        raise RuntimeError("Buckwell model file is not readable: %s" % resolved)
    return resolved


def _validate_int(name: str, value: Any, lo: int, hi: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not (lo <= value <= hi):
        raise RuntimeError("%s must be an integer from %d to %d." % (name, lo, hi))
    return value


def _validate_float(name: str, value: Any, lo: float, hi: float, *, lo_open: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError("%s must be a finite number." % name)
    number = float(value)
    if not math.isfinite(number) or (number <= lo if lo_open else number < lo) or number > hi:
        raise RuntimeError("%s is outside the supported range." % name)
    return number


def _validate_tokens(
    tokens: Sequence[int] | None,
    *,
    name: str = "token IDs",
    allow_empty: bool = False,
) -> list[int]:
    if tokens is None:
        raise RuntimeError("Buckwell launch plan requires explicit token IDs.")
    if not isinstance(tokens, Sequence) or isinstance(tokens, (str, bytes)):
        raise RuntimeError(
            "Buckwell launch plan requires a non-empty sequence of "
            "non-negative integer token IDs."
        )
    if not tokens and not allow_empty:
        raise RuntimeError(
            "Buckwell launch plan requires a non-empty sequence of "
            "non-negative integer token IDs."
        )
    for token in tokens:
        if not isinstance(token, int) or isinstance(token, bool) or token < 0:
            raise RuntimeError("Buckwell token IDs must be non-negative integers.")
        if token > MAX_TOKEN_ID:
            raise RuntimeError("Buckwell token IDs must fit in a signed 32-bit integer.")
    return list(tokens)


def _validate_extra_args(extra_args: Sequence[str]) -> list[str]:
    if not isinstance(extra_args, Sequence) or isinstance(extra_args, (str, bytes)):
        raise RuntimeError("Buckwell extra_args must be a sequence of flag strings.")
    extras = list(extra_args)
    for arg in extras:
        if not isinstance(arg, str) or not arg:
            raise RuntimeError("Buckwell extra_args must be non-empty strings.")
        if arg in _RESERVED_ARGS or arg.startswith("--model=") or arg.startswith("--tokens="):
            raise RuntimeError(
                "Buckwell extra_args cannot override structured argument: %s" % arg
            )
    return extras


def _generation_flags(
    *,
    max_new: int | None,
    max_context: int | None,
    kv: str | None,
    spec: int | None,
    stop_eos: bool,
    eos_ids: Sequence[int] | None,
    seed: int | None,
    temperature: float | None,
    top_k: int | None,
    top_p: float | None,
    reproducible: bool,
    route_tail_skip: int | None,
    relaxed_drafting: float | None,
) -> tuple[list[str], list[str]]:
    flags: list[str] = []
    lossy: list[str] = []
    if max_new is not None:
        _validate_int("Buckwell --max-new", max_new, 1, MAX_NEW_LIMIT)
        flags.extend(("--max-new", str(max_new)))
    if max_context is not None:
        _validate_int("Buckwell --max-context", max_context, 1, MAX_CONTEXT_LIMIT)
        flags.extend(("--max-context", str(max_context)))
    if max_new is not None and max_context is not None and max_new > max_context:
        raise RuntimeError("Buckwell --max-new cannot exceed --max-context.")
    if kv is not None:
        if kv not in KV_TYPES:
            raise RuntimeError(
                "Buckwell --kv must be one of: %s." % ", ".join(KV_TYPES)
            )
        flags.extend(("--kv", kv))
    if spec is not None:
        _validate_int("Buckwell --spec", spec, 0, MAX_SPEC)
        flags.extend(("--spec", str(spec)))
    if stop_eos:
        flags.append("--stop-eos")
    if eos_ids is not None:
        ids = _validate_tokens(eos_ids, name="Buckwell --eos-ids")
        flags.extend(("--eos-ids", ",".join(str(t) for t in ids)))
    if seed is not None:
        _validate_int("Buckwell --seed", seed, 0, MAX_SEED)
        flags.extend(("--seed", str(seed)))
    if temperature is not None:
        temp = _validate_float("Buckwell --temperature", temperature, 0.0, 100.0)
        flags.extend(("--temperature", repr(temp)))
    if top_k is not None:
        _validate_int("Buckwell --top-k", top_k, 0, 1000000)
        flags.extend(("--top-k", str(top_k)))
    if top_p is not None:
        prob = _validate_float("Buckwell --top-p", top_p, 0.0, 1.0, lo_open=True)
        flags.extend(("--top-p", repr(prob)))
    if reproducible:
        flags.append("--reproducible")
    if route_tail_skip is not None:
        _validate_int("Buckwell --route-tail-skip", route_tail_skip, 1, MAX_ROUTE_TAIL_SKIP)
        flags.extend(("--route-tail-skip", str(route_tail_skip)))
        lossy.append("--route-tail-skip")
    if relaxed_drafting is not None:
        prob = _validate_float("Buckwell --relaxed-drafting", relaxed_drafting, 0.0, 1.0, lo_open=True)
        flags.extend(("--relaxed-drafting", repr(prob)))
        lossy.append("--relaxed-drafting")
    return flags, lossy


def _path_identity() -> dict[str, str]:
    return {
        "status": PATH_IDENTITY_STATUS,
        "note": PATH_IDENTITY_NOTE,
    }


def launch_command(
    binary: str | None = None,
    model_path: str | None = None,
    tokens: Sequence[int] | None = None,
    *,
    max_new: int | None = None,
    max_context: int | None = None,
    kv: str | None = None,
    spec: int | None = None,
    stop_eos: bool = False,
    eos_ids: Sequence[int] | None = None,
    seed: int | None = None,
    temperature: float | None = None,
    top_k: int | None = None,
    top_p: float | None = None,
    reproducible: bool = False,
    route_tail_skip: int | None = None,
    relaxed_drafting: float | None = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Return one-shot command data only; Saint never starts the engine here.

    Requires a configured executable binary and an explicit readable .basalt
    model path plus non-empty token IDs, so callers cannot silently fall back
    to another engine or model.
    """
    exe = _resolve_binary(binary)
    model = _resolve_model_path(model_path)
    prompt = _validate_tokens(tokens)
    flags, _lossy = _generation_flags(
        max_new=max_new,
        max_context=max_context,
        kv=kv,
        spec=spec,
        stop_eos=stop_eos,
        eos_ids=eos_ids,
        seed=seed,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        reproducible=reproducible,
        route_tail_skip=route_tail_skip,
        relaxed_drafting=relaxed_drafting,
    )
    extras = _validate_extra_args(extra_args)
    if max_context is not None and len(prompt) >= max_context:
        raise RuntimeError(
            "Buckwell prompt length (%d) must leave room for generation inside "
            "--max-context (%d)." % (len(prompt), max_context)
        )
    if max_new is not None and max_context is not None \
            and len(prompt) + max_new > max_context:
        raise RuntimeError(
            "Buckwell prompt (%d tokens) plus --max-new (%d) exceeds "
            "--max-context (%d)." % (len(prompt), max_new, max_context)
        )
    token_string = ",".join(str(token) for token in prompt)
    return [exe, "--model", model, "--tokens", token_string] + flags + extras


def serve_command(
    binary: str | None = None,
    model_path: str | None = None,
    *,
    max_context: int | None = None,
    kv: str | None = None,
    spec: int | None = None,
    reproducible: bool = False,
    route_tail_skip: int | None = None,
    relaxed_drafting: float | None = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Return the resident `--serve` stdin/stdout command as data only."""
    exe = _resolve_binary(binary)
    model = _resolve_model_path(model_path)
    flags, _lossy = _generation_flags(
        max_new=None,
        max_context=max_context,
        kv=kv,
        spec=spec,
        stop_eos=False,
        eos_ids=None,
        seed=None,
        temperature=None,
        top_k=None,
        top_p=None,
        reproducible=reproducible,
        route_tail_skip=route_tail_skip,
        relaxed_drafting=relaxed_drafting,
    )
    extras = _validate_extra_args(extra_args)
    return [exe, "--model", model, "--serve"] + flags + extras


def _environ_with_tmpdir(environ: dict[str, str] | None = None) -> dict[str, str] | None:
    if environ is None:
        return None
    env = dict(environ)
    tmpdir = env.get("TMPDIR")
    if tmpdir:
        os.makedirs(tmpdir, exist_ok=True)
    return env


def scoped_argv(
    argv: Sequence[str],
    memory_cap_gib: float | None = None,
    environ: dict[str, str] | None = None,
) -> list[str]:
    """Optionally wrap argv in the Basalt systemd user memory-cap scope."""
    if memory_cap_gib is None:
        return list(argv)
    from saint_observer.engines import basalt as basalt_engine

    cap_argv, _cap_gib, _reason = basalt_engine.memory_cap_argv(
        override=memory_cap_gib, environ=environ, saved_cap_gib=None
    )
    env = os.environ if environ is None else environ
    tmpdir = env.get("TMPDIR")
    if tmpdir:
        cap_argv = list(cap_argv) + ["--setenv=TMPDIR=%s" % tmpdir]
    return list(cap_argv) + list(argv)


def launch_plan(
    os_sensor=None,
    binary: str | None = None,
    model_path: str | None = None,
    tokens: Sequence[int] | None = None,
    *,
    max_new: int | None = None,
    max_context: int | None = None,
    kv: str | None = None,
    spec: int | None = None,
    stop_eos: bool = False,
    eos_ids: Sequence[int] | None = None,
    seed: int | None = None,
    temperature: float | None = None,
    top_k: int | None = None,
    top_p: float | None = None,
    reproducible: bool = False,
    route_tail_skip: int | None = None,
    relaxed_drafting: float | None = None,
    extra_args: Sequence[str] = (),
    memory_cap_gib: float | None = None,
    matched_comparison: bool = False,
) -> dict:
    """Build an opt-in command plan, gated by OS support and explicit approval."""
    if matched_comparison:
        if max_new is None:
            raise RuntimeError(
                "A matched Buckwell comparison plan requires an explicit --max-new."
            )
        if stop_eos or eos_ids is not None:
            raise RuntimeError(
                "A matched Buckwell comparison plan cannot include one-shot-only "
                "--stop-eos or --eos-ids settings."
            )
    available, reason = availability(os_sensor)
    if not available:
        raise RuntimeError(reason)
    argv = launch_command(
        binary=binary,
        model_path=model_path,
        tokens=tokens,
        max_new=max_new,
        max_context=max_context,
        kv=kv,
        spec=spec,
        stop_eos=stop_eos,
        eos_ids=eos_ids,
        seed=seed,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        reproducible=reproducible,
        route_tail_skip=route_tail_skip,
        relaxed_drafting=relaxed_drafting,
        extra_args=extra_args,
    )
    _flags, lossy = _generation_flags(
        max_new=max_new,
        max_context=max_context,
        kv=kv,
        spec=spec,
        stop_eos=stop_eos,
        eos_ids=eos_ids,
        seed=seed,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        reproducible=reproducible,
        route_tail_skip=route_tail_skip,
        relaxed_drafting=relaxed_drafting,
    )
    plan = {
        "argv": argv,
        "scoped_argv": scoped_argv(argv, memory_cap_gib=memory_cap_gib),
        "memory_cap_gib": memory_cap_gib,
        "model_path": os.path.expanduser(model_path or ""),
        "max_new": max_new,
        "generation_request": {
            "path": "one-shot",
            "prompt_tokens": _validate_tokens(tokens),
            "max_new": max_new,
            "sampling": {
                "seed": seed,
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
            },
        },
        "path_identity": _path_identity(),
        "lossy_flags": lossy,
        "label": OUTPUT_LABEL,
        "trust_tier": TRUST_TIER,
        "opt_in": True,
        "advice_only": True,
        "approval": (
            "printed for you to run after your explicit y/N approval each "
            "time; Saint never starts it unless you pass --run explicitly"
        ),
    }
    if matched_comparison:
        prompt = _validate_tokens(tokens)
        resident_argv = serve_command(
            binary=binary,
            model_path=model_path,
            max_context=max_context,
            kv=kv,
            spec=spec,
            reproducible=reproducible,
            route_tail_skip=route_tail_skip,
            relaxed_drafting=relaxed_drafting,
            extra_args=extra_args,
        )
        plan["matched_comparison"] = {
            "one_shot_argv": list(argv),
            "resident_argv": resident_argv,
            "resident_gen_request": build_gen_request(
                prompt,
                max_new,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
            ),
            "prompt_tokens": prompt,
            "max_new": max_new,
            "matched_fields": ["prompt_token_ids", "max_new"],
            "reproducible_requested": reproducible,
            "path_identity": _path_identity(),
            "advice_only": True,
        }
    return plan


def _parse_id_list(text: str) -> list[int]:
    ids: list[int] = []
    for part in text.replace(",", " ").split():
        try:
            value = int(part)
        except ValueError:
            continue
        if value >= 0:
            ids.append(value)
    return ids


def tokens_md5(tokens: Sequence[int]) -> str:
    joined = ",".join(str(t) for t in tokens)
    return hashlib.md5(joined.encode("utf-8")).hexdigest()


def parse_generation_output(stdout: str, stderr: str = "") -> dict[str, Any]:
    """Parse token IDs and engine-reported timings from a one-shot run.

    Accepts both the Qwen4 `output  : ...` block and generic `T <id>` lines.
    Speeds are what the engine printed, not a Saint benchmark.
    """
    stream_tokens = [
        int(m.group(1))
        for line in (stdout or "").splitlines()
        for m in [re.match(r"^T\s+(\d+)\s*$", line)]
        if m
    ]
    block_tokens: list[int] | None = None
    out_match = _OUTPUT_LINE_RE.search(stdout or "")
    if out_match:
        block_tokens = _parse_id_list(out_match.group(1))
    if stream_tokens and block_tokens is not None and stream_tokens != block_tokens:
        raise BuckwellError(
            "Buckwell output token lines disagree with the output summary.",
            stdout=stdout,
            stderr=stderr,
        )
    tokens = stream_tokens or block_tokens or []
    prompt_match = _PROMPT_LINE_RE.search(stdout or "")
    prompt_tokens = _parse_id_list(prompt_match.group(1)) if prompt_match else []

    decode_match = _DECODE_RE.search(stdout or "") or _DECODE_RE.search(stderr or "")
    prefill_match = _PREFILL_RE.search(stdout or "") or _PREFILL_RE.search(stderr or "")
    decode_tps = float(decode_match.group(3)) if decode_match else None
    prefill_tps = float(prefill_match.group(3)) if prefill_match else None
    ttft_ms = (
        float(prefill_match.group(4))
        if prefill_match and prefill_match.group(4) is not None
        else None
    )
    reported_count = int(decode_match.group(1)) if decode_match else len(tokens)
    if reported_count != len(tokens) and decode_match:
        raise BuckwellError(
            "Buckwell decode summary reported %d tokens but %d were emitted."
            % (reported_count, len(tokens)),
            stdout=stdout,
            stderr=stderr,
        )
    return {
        "tokens": tokens,
        "n_generated": len(tokens),
        "tokens_md5": tokens_md5(tokens),
        "prompt_tokens": prompt_tokens,
        "decode_tps": decode_tps,
        "prefill_tps": prefill_tps,
        "ttft_ms": ttft_ms,
        "speed_source": "engine-reported" if decode_tps is not None else None,
    }


def build_gen_request(
    tokens: Sequence[int],
    max_new: int,
    *,
    temperature: float | None = None,
    top_k: int | None = None,
    top_p: float | None = None,
    seed: int | None = None,
) -> str:
    """Build one `GEN <max_new> [sampling keys] <id,id,...>` line for --serve."""
    prompt = _validate_tokens(tokens)
    _validate_int("Buckwell max_new", max_new, 1, MAX_NEW_LIMIT)
    parts = ["GEN", str(max_new)]
    if temperature is not None:
        parts.append("temperature=%s" % repr(_validate_float("temperature", temperature, 0.0, 100.0)))
    if top_k is not None:
        parts.append("top_k=%d" % _validate_int("top_k", top_k, 0, 1000000))
    if top_p is not None:
        parts.append("top_p=%s" % repr(_validate_float("top_p", top_p, 0.0, 1.0, lo_open=True)))
    if seed is not None:
        parts.append("seed=%d" % _validate_int("seed", seed, 0, MAX_SEED))
    parts.append(",".join(str(t) for t in prompt))
    return " ".join(parts)


def parse_serve_line(line: str) -> tuple[str, Any]:
    """Classify one resident --serve protocol line from stdout."""
    stripped = line.strip()
    if stripped == "READY" or stripped.startswith("READY "):
        return "ready", stripped
    if stripped.startswith("T "):
        try:
            return "token", int(stripped[2:].strip())
        except ValueError:
            return "unknown", stripped
    if stripped.startswith("DONE "):
        fields = stripped.split()
        if len(fields) < 6:
            raise BuckwellError("Malformed Buckwell DONE line: %s" % stripped)
        try:
            return "done", {
                "generated": int(fields[1]),
                "prompt": int(fields[2]),
                "prompt_ms": float(fields[3]),
                "decode_ms": float(fields[4]),
                "finish": fields[5],
                "drafts_accepted": int(fields[6]) if len(fields) > 6 else 0,
                "drafts_offered": int(fields[7]) if len(fields) > 7 else 0,
            }
        except ValueError as exc:
            raise BuckwellError("Malformed Buckwell DONE line: %s" % stripped) from exc
    if stripped.startswith("ERR "):
        return "error", stripped[4:]
    if stripped.startswith("PP "):
        return "progress", stripped
    return "unknown", stripped


def _stderr_excerpt(stderr: str, limit: int = 400) -> str:
    lines = [ln.strip() for ln in (stderr or "").splitlines() if ln.strip()]
    errors = [ln for ln in lines if _ERROR_LINE_RE.search(ln)]
    chosen = errors[-3:] if errors else lines[-3:]
    text = " | ".join(chosen)
    return text[-limit:]


def run_generation(
    plan_or_argv: dict | Sequence[str],
    *,
    timeout: float = DEFAULT_TIMEOUT_S,
    memory_cap_gib: float | None = None,
    environ: dict[str, str] | None = None,
    runner: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Explicitly run a planned one-shot generation and parse its response.

    Never called by launch_plan or the advice-only CLI path; a caller must
    invoke this function (or `saint-tuner buckwell --run`) on purpose.
    """
    _validate_float("Buckwell timeout", timeout, 0.0, 86400.0, lo_open=True)
    if isinstance(plan_or_argv, dict):
        argv = list(plan_or_argv["argv"])
        if memory_cap_gib is None:
            memory_cap_gib = plan_or_argv.get("memory_cap_gib")
        label = plan_or_argv.get("label", OUTPUT_LABEL)
        generation_request = plan_or_argv.get("generation_request")
    else:
        argv = [str(a) for a in plan_or_argv]
        label = OUTPUT_LABEL
        generation_request = None
    if not argv:
        raise BuckwellError("Buckwell run requires a non-empty argv.")
    run_argv = scoped_argv(argv, memory_cap_gib=memory_cap_gib, environ=environ)
    run_env = _environ_with_tmpdir(environ)
    execute = runner if runner is not None else subprocess.run
    started = time.monotonic()
    try:
        completed = execute(
            run_argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=run_env,
        )
    except subprocess.TimeoutExpired as exc:
        raise BuckwellError(
            "Buckwell generation timed out after %.1f seconds." % timeout
        ) from exc
    except OSError as exc:
        raise BuckwellError("Buckwell failed to start: %s" % exc) from exc
    wall_s = round(time.monotonic() - started, 3)
    stdout = completed.stdout or ""
    stderr = completed.stderr or ""
    if completed.returncode != 0:
        detail = _stderr_excerpt(stderr)
        raise BuckwellError(
            "Buckwell exited with status %d%s"
            % (completed.returncode, (": " + detail) if detail else ""),
            exit_code=completed.returncode,
            stdout=stdout,
            stderr=stderr,
        )
    parsed = parse_generation_output(stdout, stderr)
    if not parsed["tokens"] and _ERROR_LINE_RE.search(stderr):
        raise BuckwellError(
            "Buckwell reported an error: %s" % _stderr_excerpt(stderr),
            exit_code=completed.returncode,
            stdout=stdout,
            stderr=stderr,
        )
    parsed.update({
        "ok": True,
        "argv": argv,
        "executed_argv": run_argv,
        "returncode": completed.returncode,
        "wall_s": wall_s,
        "label": label,
        "path_identity": _path_identity(),
        "stderr_tail": _stderr_excerpt(stderr) if stderr else "",
    })
    if generation_request is not None:
        parsed["generation_request"] = generation_request
    return parsed


class BuckwellSession:
    """Explicit resident `--serve` session over stdin/stdout lines."""

    def __init__(
        self,
        plan_or_argv: dict | Sequence[str],
        *,
        timeout: float = DEFAULT_TIMEOUT_S,
        startup_timeout: float = DEFAULT_STARTUP_TIMEOUT_S,
        memory_cap_gib: float | None = None,
        environ: dict[str, str] | None = None,
        popen: Callable[..., Any] | None = None,
    ) -> None:
        if isinstance(plan_or_argv, dict):
            base_argv = list(plan_or_argv.get("serve_argv") or plan_or_argv["argv"])
        else:
            base_argv = list(plan_or_argv)
        if "--serve" not in base_argv:
            if "--tokens" in base_argv:
                idx = base_argv.index("--tokens")
                del base_argv[idx:idx + 2]
            if "--max-new" in base_argv:
                idx = base_argv.index("--max-new")
                del base_argv[idx:idx + 2]
            insert_at = 3 if len(base_argv) >= 3 else len(base_argv)
            base_argv[insert_at:insert_at] = ["--serve"]
        self.argv = base_argv
        self.timeout = _validate_float("Buckwell timeout", timeout, 0.0, 86400.0, lo_open=True)
        self.startup_timeout = _validate_float(
            "Buckwell startup timeout", startup_timeout, 0.0, 86400.0, lo_open=True
        )
        self.memory_cap_gib = memory_cap_gib
        self.environ = environ
        self._popen = popen if popen is not None else subprocess.Popen
        self._proc: Any = None
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._stderr_chunks: list[str] = []
        self._reader: threading.Thread | None = None
        self._err_reader: threading.Thread | None = None

    def __enter__(self) -> BuckwellSession:
        self.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _start_readers(self) -> None:
        def read_stdout() -> None:
            try:
                for line in self._proc.stdout:
                    self._lines.put(line)
            finally:
                self._lines.put(None)

        def read_stderr() -> None:
            for line in self._proc.stderr:
                self._stderr_chunks.append(line)

        self._reader = threading.Thread(target=read_stdout, daemon=True)
        self._err_reader = threading.Thread(target=read_stderr, daemon=True)
        self._reader.start()
        self._err_reader.start()

    def _next_line(self, deadline: float) -> str:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise queue.Empty
        return self._lines.get(timeout=remaining)

    def start(self) -> None:
        if self._proc is not None:
            raise BuckwellError("Buckwell session is already started.")
        run_argv = scoped_argv(
            self.argv, memory_cap_gib=self.memory_cap_gib, environ=self.environ
        )
        try:
            self._proc = self._popen(
                run_argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                env=_environ_with_tmpdir(self.environ),
            )
        except OSError as exc:
            raise BuckwellError("Buckwell session failed to start: %s" % exc) from exc
        self._start_readers()
        deadline = time.monotonic() + self.startup_timeout
        try:
            while True:
                try:
                    raw = self._next_line(deadline)
                except queue.Empty:
                    raise BuckwellError(
                        "Buckwell session did not become ready within %.1f seconds."
                        % self.startup_timeout,
                        stderr="".join(self._stderr_chunks),
                    )
                if raw is None:
                    raise BuckwellError(
                        "Buckwell session exited before READY (status %s)."
                        % self._proc.poll(),
                        exit_code=self._proc.poll(),
                        stderr="".join(self._stderr_chunks),
                    )
                kind, value = parse_serve_line(raw)
                if kind == "ready":
                    return
                if kind == "error":
                    raise BuckwellError("Buckwell startup error: %s" % value)
        except BaseException:
            self._terminate()
            raise

    def generate(
        self,
        tokens: Sequence[int],
        max_new: int,
        *,
        timeout: float | None = None,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        if self._proc is None:
            raise BuckwellError("Buckwell session is not running.")
        prompt_tokens = _validate_tokens(tokens)
        request = build_gen_request(
            prompt_tokens,
            max_new,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
        )
        limit = self.timeout if timeout is None else _validate_float(
            "Buckwell timeout", timeout, 0.0, 86400.0, lo_open=True
        )
        deadline = time.monotonic() + limit
        try:
            self._proc.stdin.write(request + "\n")
            self._proc.stdin.flush()
        except OSError as exc:
            self._terminate()
            raise BuckwellError("Buckwell session pipe closed: %s" % exc) from exc
        generated: list[int] = []
        while True:
            try:
                raw = self._next_line(deadline)
            except queue.Empty:
                self._terminate()
                raise BuckwellError(
                    "Buckwell request timed out after %.1f seconds." % limit,
                    stderr="".join(self._stderr_chunks),
                )
            if raw is None:
                code = self._proc.poll()
                self._terminate()
                raise BuckwellError(
                    "Buckwell session exited during a request (status %s)." % code,
                    exit_code=code,
                    stderr="".join(self._stderr_chunks),
                )
            kind, value = parse_serve_line(raw)
            if kind == "token":
                generated.append(value)
            elif kind == "error":
                raise BuckwellError(
                    "Buckwell request error: %s" % value,
                    stdout="".join("T %d\n" % t for t in generated),
                    stderr="".join(self._stderr_chunks),
                )
            elif kind == "done":
                if value["generated"] != len(generated):
                    raise BuckwellError(
                        "Buckwell DONE reported %d tokens but %d were emitted."
                        % (value["generated"], len(generated)),
                        stderr="".join(self._stderr_chunks),
                    )
                result = parse_generation_output(
                    "".join("T %d\n" % t for t in generated)
                )
                decode_tps = (
                    1000.0 * value["generated"] / value["decode_ms"]
                    if value["decode_ms"] > 0
                    else None
                )
                prompt_tps = (
                    1000.0 * value["prompt"] / value["prompt_ms"]
                    if value["prompt_ms"] > 0
                    else None
                )
                result.update({
                    "ok": True,
                    "prompt_tokens": prompt_tokens,
                    "generation_request": {
                        "path": "resident --serve",
                        "prompt_tokens": prompt_tokens,
                        "max_new": max_new,
                        "sampling": {
                            "temperature": temperature,
                            "top_k": top_k,
                            "top_p": top_p,
                            "seed": seed,
                        },
                    },
                    "path_identity": _path_identity(),
                    "finish": value["finish"],
                    "drafts_accepted": value["drafts_accepted"],
                    "drafts_offered": value["drafts_offered"],
                    "decode_tps": round(decode_tps, 2) if decode_tps is not None else None,
                    "prefill_tps": round(prompt_tps, 2) if prompt_tps is not None else None,
                    "speed_source": "engine-reported",
                    "label": OUTPUT_LABEL,
                })
                return result

    def _terminate(self) -> None:
        proc = self._proc
        if proc is None:
            return
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self._proc = None

    def close(self) -> None:
        proc = self._proc
        if proc is None:
            return
        if proc.poll() is None:
            try:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                proc.wait(timeout=10)
            except Exception:
                self._terminate()
                return
        self._proc = None


def render_plan_text(plan: dict) -> str:
    return shlex.join(plan["argv"])


def advice() -> str:
    return _ADVICE
