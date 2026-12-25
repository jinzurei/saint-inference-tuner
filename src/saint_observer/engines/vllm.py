"""vLLM adapter (build step 40): detection and config only.

vLLM is a Python engine: detection is importlib.util.find_spec("vllm") plus a
PATH lookup for the vllm entry point. The launch config is the OpenAI server
module invocation, as data; Saint never runs it. vLLM serves HF/safetensors
weights; its GGUF path is experimental, so a GGUF model gets verdict
"unknown" rather than "yes".

Speed lines come from vLLM's own log: "Avg prompt throughput: X tokens/s"
and "Avg generation throughput: Y tokens/s".
"""
import re

from saint_observer.engines.base import EngineSpec, register_parser

SPEC = EngineSpec(
    name="vllm",
    title="vLLM (OpenAI-compatible server)",
    kind="python",
    binaries=("vllm",),
    packages=("vllm",),
    install_hint=("installs only ever via pip into a fresh venv in a fresh "
                  "directory, and only with Jin's approval: "
                  "python3 -m venv VENV && VENV/bin/pip install vllm"),
    health_path="/health",
    metrics_path="/metrics",
    default_port=18284,
    notes="serves HF/safetensors weights; GGUF support is experimental",
)


def build_argv(model_path, port=None, spec=SPEC, extra=()):
    """Launch config for the OpenAI server, as data. Never executed."""
    return [spec.binaries[0], "serve", model_path,
            "--host", "127.0.0.1",
            "--port", str(spec.default_port if port is None else port)] + list(extra)


_PROMPT_RE = re.compile(r"Avg prompt throughput:\s*([0-9.]+)\s*tokens/s")
_DECODE_RE = re.compile(r"Avg generation throughput:\s*([0-9.]+)\s*tokens/s")


@register_parser("vllm")
def parse_speed(text):
    """The last Avg throughput lines in vLLM's log."""
    out = {}
    for line in (text or "").splitlines():
        m = _PROMPT_RE.search(line)
        if m:
            out["prompt_tps"] = float(m.group(1))
        m = _DECODE_RE.search(line)
        if m:
            out["decode_tps"] = float(m.group(1))
    if out:
        return out
    return {"note": "no vLLM throughput lines found"}


def supports(model_facts, machine):
    """(verdict, reason). GGUF gets "unknown": the tested path is HF weights."""
    facts = model_facts or {}
    fmt = (facts.get("format") or "gguf").lower()
    if fmt == "gguf":
        return ("unknown", "vLLM's tested path is HF/safetensors weights; "
                "GGUF support is experimental")
    return ("yes", "HF/safetensors weights are vLLM's tested path")
