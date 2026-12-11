"""SGLang adapter (build step 40): detection and config only.

SGLang is a Python engine: detection is importlib.util.find_spec("sglang")
plus a PATH lookup for the sglang entry point. The launch config is the
launch_server module invocation, as data; Saint never runs it. SGLang serves
HF/safetensors weights; it does not load GGUF files, so a GGUF model gets
verdict "no".

Speed lines come from SGLang's own log: prefill batches report
"extend throughput (token/s): X" and decode batches report
"gen throughput (token/s): Y".
"""
import re

from saint_observer.engines.base import EngineSpec, register_parser

SPEC = EngineSpec(
    name="sglang",
    title="SGLang (launch_server)",
    kind="python",
    binaries=("sglang",),
    packages=("sglang",),
    install_hint=("installs only ever via pip into a fresh venv in a fresh "
                  "directory, and only with Jin's approval: "
                  "python3 -m venv VENV && VENV/bin/pip install sglang"),
    health_path="/health",
    metrics_path="/metrics",
    default_port=18285,
    notes="serves HF/safetensors weights; no GGUF support",
)


def build_argv(model_path, port=None, spec=SPEC, extra=()):
    """Launch config for sglang.launch_server, as data. Never executed."""
    return ["python3", "-m", "sglang.launch_server",
            "--model-path", model_path,
            "--host", "127.0.0.1",
            "--port", str(spec.default_port if port is None else port)] + list(extra)


_PROMPT_RE = re.compile(r"Prefill batch.*?extend throughput \(token/s\):\s*([0-9.]+)")
_DECODE_RE = re.compile(r"Decode batch.*?gen throughput \(token/s\):\s*([0-9.]+)")


@register_parser("sglang")
def parse_speed(text):
    """The last prefill/decode throughput lines in SGLang's log."""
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
    return {"note": "no SGLang throughput lines found"}


def supports(model_facts, machine):
    """(verdict, reason). SGLang does not load GGUF files."""
    facts = model_facts or {}
    fmt = (facts.get("format") or "gguf").lower()
    if fmt == "gguf":
        return ("no", "SGLang serves HF/safetensors weights, not GGUF files")
    return ("yes", "HF/safetensors weights")
