"""NVFP4 file hints, suggestion only (build step 20).

Given the GPU name and compute capability, the current model file name and
GGUF quant type, and an optional caller-supplied list of known published
NVFP4 files, decide whether to hint at an NVFP4 file for the same base
model. Blackwell only: compute capability 10.x (data center) or 12.x
(RTX 50 series is 12.0). On anything else there is no hint, with the
reason.

The hard rules apply in full: nothing is downloaded, converted, quantized,
merged, or re-saved; NVFP4 appears only as a file hint. The caveat is part
of the hint itself, in plain words: the documented win is prompt speed; a
decode win is not established; outputs differ from the current quant, so
the hint is labeled "changes output" and the identity check becomes a
quality comparison.
"""

LABEL = "changes output"

BLACKWELL_MAJORS = (10, 12)

CAVEAT = ("the documented win is prompt speed; a decode win is not "
          "established; outputs differ from the current quant, so this is "
          "labeled \"changes output\" and the identity check becomes a "
          "quality comparison")

# Quant tags stripped when recovering the base model name from a file name.
_QUANT_TAGS = (
    "nvfp4", "fp4", "iq1_s", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq2_m",
    "tq1_0", "tq2_0", "iq3_xxs", "iq3_xs", "iq3_s", "iq3_m", "iq4_xs",
    "iq4_nl", "q2_k", "q2_k_s", "q2_k_l", "q3_k_s", "q3_k_m", "q3_k_l",
    "q4_0", "q4_1", "q4_k_s", "q4_k_m", "q5_0", "q5_1", "q5_k_s", "q5_k_m",
    "q6_k", "q8_0", "bf16", "f16", "f32",
)


def is_blackwell(compute_capability):
    """True for compute capability 10.x or 12.x (RTX 50 series is 12.0)."""
    try:
        major, _minor = compute_capability
    except (TypeError, ValueError):
        raise ValueError("compute_capability must be a (major, minor) pair, "
                         "got %r" % (compute_capability,))
    return major in BLACKWELL_MAJORS


def base_model_name(file_name):
    """The file name lowercased, extension and trailing quant tag stripped,
    so Q4_K_M and NVFP4 builds of one model compare equal."""
    name = file_name.replace("\\", "/").rsplit("/", 1)[-1].lower()
    for ext in (".gguf", ".bin"):
        if name.endswith(ext):
            name = name[: -len(ext)]
    parts = name.split("-")
    while parts and "-".join(parts[-2:]) in _QUANT_TAGS:
        parts = parts[:-2]
    while parts and parts[-1] in _QUANT_TAGS:
        parts = parts[:-1]
    return "-".join(parts)


def _is_nvfp4_name(file_name):
    return "nvfp4" in file_name.lower()


def hint(gpu_name, compute_capability, model_file_name, gguf_quant,
         published_nvfp4_files=None):
    """An NVFP4 file hint, or no hint with the reason.

    published_nvfp4_files is caller-supplied (Saint never downloads or
    searches for files); a hint is made only when one of those files names
    the same base model as the current file.
    """
    if not isinstance(model_file_name, str) or not model_file_name:
        raise ValueError("model_file_name must be a non-empty string, got %r"
                         % (model_file_name,))
    if not isinstance(gguf_quant, str) or not gguf_quant:
        raise ValueError("gguf_quant must be a non-empty string, got %r"
                         % (gguf_quant,))

    if not is_blackwell(compute_capability):
        return {"hint": False, "label": LABEL,
                "reason": ("%s has compute capability %s; NVFP4 needs a "
                           "Blackwell GPU (10.x or 12.x), so there is no hint"
                           % (gpu_name, tuple(compute_capability)))}

    if "nvfp4" in gguf_quant.lower() or _is_nvfp4_name(model_file_name):
        return {"hint": False, "label": LABEL,
                "reason": "the current file already is NVFP4, so there is "
                          "nothing to hint at"}

    base = base_model_name(model_file_name)
    matches = [f for f in (published_nvfp4_files or ())
               if _is_nvfp4_name(f) and base_model_name(f) == base]
    if not matches:
        return {"hint": False, "label": LABEL,
                "reason": ("no published NVFP4 file for base model %r was "
                           "supplied, so there is no hint" % base)}

    return {
        "hint": True,
        "label": LABEL,
        "file": sorted(matches)[0],
        "matches": sorted(matches),
        "base_model": base,
        "current_quant": gguf_quant,
        "gpu": gpu_name,
        "caveat": CAVEAT,
        "reason": ("%s is Blackwell and a published NVFP4 file for %r "
                   "exists; %s" % (gpu_name, base, CAVEAT)),
        "never": ("nothing is downloaded, converted, quantized, merged, or "
                  "re-saved; this is a file name hint only"),
    }
