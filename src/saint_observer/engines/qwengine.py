"""qwengine adapter (build step 40): per-model engine for Qwen4-35B-A3B.

qwengine (github.com/satellitedown/qwengine, Apache-2.0) is credited in Saint
for per-step draft-length choice from a cost model (src/engine/speculation.h).
Saint considers it only for Qwen4-35B-A3B on cards with 24 GB or more of VRAM,
and only with stock weights (Integral-Inference/Qwen4-35B-A3B-NVFP4). Its
default abliterated weights are an edited model, so Saint never uses or
recommends them. The NVFP4 file means different numerics than the GGUF the
user runs today: any qwengine row is labeled "changes output".

Saint does not know qwengine's CLI or log format; build_argv returns a config
sketch with a note, and parse_speed needs a caller-supplied pattern.
"""
from saint_observer import nvfp4_hints
from saint_observer.engines.base import EngineSpec

MIN_VRAM_MB = 24000          # "24 GB or more" (a 24 GB card reports ~24500 MiB)
STOCK_WEIGHTS = "Integral-Inference/Qwen4-35B-A3B-NVFP4"
BASE_MODEL = "qwen4-35b-a3b"  # as recovered by nvfp4_hints.base_model_name

SPEC = EngineSpec(
    name="qwengine",
    title="qwengine (per-model engine for Qwen4-35B-A3B, 24 GB+ cards)",
    kind="binary",
    binaries=("qwengine",),
    packages=("qwengine",),
    install_hint=("installs only ever via pip into a fresh venv in a fresh "
                  "directory, and only with Jin's approval, e.g. "
                  "python3 -m venv VENV && VENV/bin/pip install "
                  "git+https://github.com/satellitedown/qwengine"),
    default_port=18282,
    notes=("stock weights only (%s); the default abliterated weights are an "
           "edited model and are never used or recommended; NVFP4 numerics "
           "differ from the current GGUF, so rows are labeled changes output"
           % STOCK_WEIGHTS),
)


def build_argv(model_path, port=None, spec=SPEC, extra=()):
    """Config sketch only; qwengine's real CLI is unknown to Saint."""
    return {
        "argv": [spec.binaries[0], "serve", "--model", STOCK_WEIGHTS,
                 "--port", str(spec.default_port if port is None else port)]
                + list(extra),
        "note": ("config sketch: qwengine's exact CLI was not verified; "
                 "the model argument is the stock NVFP4 weights, never the "
                 "user's GGUF and never the abliterated default"),
    }


def supports(model_facts, machine):
    """(verdict, reason). qwengine is per-model: Qwen4-35B-A3B, 24 GB+ VRAM."""
    facts = model_facts or {}
    name = facts.get("file_name") or facts.get("name") or ""
    base = nvfp4_hints.base_model_name(name) if name else ""
    if base != BASE_MODEL:
        return ("no", "qwengine is per-model and covers %s only; this model "
                "is %r" % (BASE_MODEL, base or "unknown"))
    gpu = (machine or {}).get("gpu_name") or "this GPU"
    vram = (machine or {}).get("vram_mb")
    if vram is None:
        return ("unknown", "VRAM size unknown; qwengine needs 24 GB or more")
    if vram < MIN_VRAM_MB:
        return ("no", "%s has %d MiB VRAM; qwengine needs 24 GB or more"
                % (gpu, vram))
    return ("yes", "%s model on %d MiB VRAM (24 GB+ rule); stock weights %s "
            "only" % (BASE_MODEL, vram, STOCK_WEIGHTS))
