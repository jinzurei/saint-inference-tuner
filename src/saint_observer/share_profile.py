"""Offline SAINT1-... build sharing, strict anti-nuke import gate, and QR SVG.

Pure Python standard library only: zero external dependencies, zero network
calls, zero file writes, and never auto-applies or auto-launches anything.
Stock weights and f16 KV stay the default; every option that can change model
output is labeled "changes output" and needs explicit extra confirmation.
"""
import base64
import hashlib
import hmac
import json
import math
import os
import re
import sys

from . import gguf_bytes

PREFIX = "SAINT1-"
MAX_CODE_LEN = 4096
MAX_PAYLOAD_BYTES = 2048
CHECKSUM_HEX_LEN = 8

ALLOWED_ENGINES = (
    "llama.cpp", "llama.cpp-crossover", "ik_llama.cpp", "koboldcpp",
    "ollama", "lm-studio", "mistral.rs", "mlx-lm", "mlx-vlm",
)
LOAD_MODES = ("auto", "mmap", "mmap+mlock")
KV_TYPES = ("f16", "q8_0", "q4_0")
DESCRIPTIVE_CONTEXT_MAX = 1048576
CONTEXT_CHOICES = (2048, 4096, 8192, 16384, 32768, 65536)
OS_NAMES = ("linux", "windows", "macos")

ALLOWED_QUANT_LABELS = tuple(sorted(
    set(gguf_bytes.GGUF_FILE_TYPE_NAME.values())
    | set(gguf_bytes.GGML_TYPE_NAME.values())
    | {"NVFP4", "Q4_K_M"}
))

OPT_IN_FLAG_ARGV = {
    "flash_attention_on": ("-fa", "on"),
    "batch_2048": ("-b", "2048", "-ub", "2048"),
    "cache_prompt": ("--cache-prompt",),
    "kv_q8_0": ("-ctk", "q8_0", "-ctv", "q8_0"),
    "kv_q4_0": ("-ctk", "q4_0", "-ctv", "q4_0"),
    "spec_ngram_mod": ("--spec-type", "ngram-mod"),
}
ALLOWED_OPT_IN_FLAG_KEYS = tuple(sorted(OPT_IN_FLAG_ARGV))
CHANGES_OUTPUT_OPT_IN = frozenset({"kv_q8_0", "kv_q4_0", "spec_ngram_mod"})

MOE_PLACEMENT_NOTE = (
    "Stock weights and f16 KV stay unchanged, but placing MoE expert layers "
    "on CPU (--n-cpu-moe) can change greedy output versus stock llama.cpp "
    "defaults because CPU and GPU floating-point accumulation order differs."
)

CORE_KEYS = (
    "engine", "context_length", "gpu_layers", "cpu_layers", "memory_cap_gib",
    "load_mode", "kv_cache_k", "kv_cache_v", "quant_label", "ssd_streaming",
    "stock_only", "opt_in_flags",
)
OPTIONAL_KEYS = ("model_family", "size_gib", "hardware", "model_layers",
                 "nonexpert_gib", "expert_gib")
ALL_KEYS = frozenset(CORE_KEYS + OPTIONAL_KEYS)
HARDWARE_KEYS = frozenset({"gpu_name", "vram_gib", "ram_gib", "os_name"})
ENGINE_ALLOWLIST = frozenset(ALLOWED_ENGINES)
QUANT_ALLOWLIST = frozenset(ALLOWED_QUANT_LABELS)
OPT_IN_ALLOWLIST = frozenset(ALLOWED_OPT_IN_FLAG_KEYS)

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.+=:-]{1,32}$")
_SAFE_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_. -]{0,79}$")
_B64URL_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_CHECKSUM_RE = re.compile(r"^[0-9a-f]{8}$")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")

ENGINE_OS_COMPAT = {
    "llama.cpp": ("linux", "windows", "macos"),
    "llama.cpp-crossover": ("linux", "windows", "macos"),
    "ik_llama.cpp": ("linux", "windows", "macos"),
    "koboldcpp": ("linux", "windows", "macos"),
    "ollama": ("linux", "windows", "macos"),
    "lm-studio": ("linux", "windows", "macos"),
    "mistral.rs": ("linux", "windows", "macos"),
    "mlx-lm": ("macos",),
}


class ShareProfileError(ValueError):
    """A SAINT1 code or profile dict failed strict validation."""


def _reject_duplicate_pairs(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ShareProfileError("duplicate JSON key rejected: %r" % k)
        out[k] = v
    return out


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _check_safe_string(value, field, max_len=80):
    if not isinstance(value, str):
        raise ShareProfileError("%s must be a string" % field)
    if not value or len(value) > max_len:
        raise ShareProfileError("%s length must be 1..%d characters" % (field, max_len))
    for ch in value:
        if ord(ch) < 32 or ord(ch) == 127:
            raise ShareProfileError("%s contains control characters or newlines" % field)
    for bad in (";", "|", "&", "$", "`", ">", "<", '"', "'", "!", "(", ")", "{", "}"):
        if bad in value:
            raise ShareProfileError("%s contains forbidden shell metacharacter %r" % (field, bad))
    if "/" in value or "\\" in value or ".." in value or _DRIVE_RE.match(value):
        raise ShareProfileError("%s must not contain file paths or traversal" % field)
    return value


def _validate_hardware(hw):
    if not isinstance(hw, dict):
        raise ShareProfileError("hardware summary must be an object")
    keys = set(hw.keys())
    if keys != HARDWARE_KEYS:
        raise ShareProfileError(
            "hardware summary keys must be exactly gpu_name, vram_gib, ram_gib, os_name (got %s)"
            % ", ".join(sorted(str(k) for k in keys)))
    gpu_name = _check_safe_string(hw.get("gpu_name"), "hardware.gpu_name", max_len=80)
    if not _SAFE_LABEL_RE.match(gpu_name):
        raise ShareProfileError("hardware.gpu_name contains unsupported characters")
    vram_gib = hw.get("vram_gib")
    ram_gib = hw.get("ram_gib")
    if not _is_num(vram_gib) or vram_gib < 0 or vram_gib > 16384:
        raise ShareProfileError("hardware.vram_gib must be a number between 0 and 16384")
    if ram_gib == "unknown":
        ram_out = "unknown"
    elif not _is_num(ram_gib) or ram_gib <= 0 or ram_gib > 65536:
        raise ShareProfileError("hardware.ram_gib must be a number between 0.01 and 65536")
    else:
        ram_out = round(float(ram_gib), 2)
    os_name = hw.get("os_name")
    if os_name not in OS_NAMES:
        raise ShareProfileError("hardware.os_name must be one of linux, windows, macos")
    return {
        "gpu_name": gpu_name,
        "vram_gib": round(float(vram_gib), 2),
        "ram_gib": ram_out,
        "os_name": os_name,
    }


def profile_changes_output(profile):
    if not profile.get("stock_only", True):
        return True
    if profile.get("kv_cache_k") != "f16" or profile.get("kv_cache_v") != "f16":
        return True
    for key in profile.get("opt_in_flags") or ():
        if key in CHANGES_OUTPUT_OPT_IN:
            return True
    return False


def validate_profile(data):
    """Validate a raw dict against the strict typed allowlist schema.

    Rejects unknown keys, wrong types, shell metacharacters, paths, clock or
    power flags, oversized numbers and non-allowlisted opt-in flags."""
    if not isinstance(data, dict):
        raise ShareProfileError("profile payload must be a JSON object")
    unknown = sorted(str(k) for k in data.keys() if k not in ALL_KEYS)
    if unknown:
        raise ShareProfileError("unknown parameter key(s) rejected: %s" % ", ".join(unknown))
    missing = [k for k in CORE_KEYS if k not in data]
    if missing:
        raise ShareProfileError("missing required parameter(s): %s" % ", ".join(missing))

    engine = data.get("engine")
    if engine not in ENGINE_ALLOWLIST:
        raise ShareProfileError("engine %r is not on the allowlist" % (engine,))

    ctx = data.get("context_length")
    if not _is_int(ctx) or ctx < 512 or ctx > 131072:
        raise ShareProfileError("context_length must be an integer between 512 and 131072")

    gpu_layers = data.get("gpu_layers")
    cpu_layers = data.get("cpu_layers")
    if not _is_int(gpu_layers) or gpu_layers < 0 or gpu_layers > 1000:
        raise ShareProfileError("gpu_layers must be an integer between 0 and 1000")
    if not _is_int(cpu_layers) or cpu_layers < 0 or cpu_layers > 1000:
        raise ShareProfileError("cpu_layers must be an integer between 0 and 1000")

    cap = data.get("memory_cap_gib")
    if not _is_num(cap) or cap < 1.0 or cap > 1024.0:
        raise ShareProfileError("memory_cap_gib must be a number between 1 and 1024 GiB")

    load_mode = data.get("load_mode")
    if load_mode not in LOAD_MODES:
        raise ShareProfileError("load_mode must be one of auto, mmap, mmap+mlock")

    kv_k = data.get("kv_cache_k")
    kv_v = data.get("kv_cache_v")
    if kv_k not in KV_TYPES or kv_v not in KV_TYPES:
        raise ShareProfileError("kv_cache_k and kv_cache_v must be one of f16, q8_0, q4_0")

    quant_label = data.get("quant_label")
    if not isinstance(quant_label, str) or quant_label not in QUANT_ALLOWLIST:
        raise ShareProfileError("quant_label %r is not an allowlisted quant token" % (quant_label,))

    ssd_streaming = data.get("ssd_streaming")
    if not isinstance(ssd_streaming, bool):
        raise ShareProfileError("ssd_streaming must be a boolean (true or false)")
    stock_only = data.get("stock_only")
    if not isinstance(stock_only, bool):
        raise ShareProfileError("stock_only must be a boolean (true or false)")

    opt_in = data.get("opt_in_flags")
    if not isinstance(opt_in, list):
        raise ShareProfileError("opt_in_flags must be a list of allowlisted flag keys")
    if len(opt_in) > 16:
        raise ShareProfileError("opt_in_flags has too many entries (max 16)")
    seen_flags = []
    for item in opt_in:
        if not isinstance(item, str) or item not in OPT_IN_ALLOWLIST:
            raise ShareProfileError(
                "opt_in_flags entry %r is not an allowlisted Saint flag key" % (item,))
        if not _SAFE_TOKEN_RE.match(item):
            raise ShareProfileError("opt_in_flags entry has unsafe characters")
        if item not in seen_flags:
            seen_flags.append(item)

    clean = {
        "engine": engine,
        "context_length": int(ctx),
        "gpu_layers": int(gpu_layers),
        "cpu_layers": int(cpu_layers),
        "memory_cap_gib": round(float(cap), 2),
        "load_mode": load_mode,
        "kv_cache_k": kv_k,
        "kv_cache_v": kv_v,
        "quant_label": quant_label,
        "ssd_streaming": ssd_streaming,
        "stock_only": stock_only,
        "opt_in_flags": seen_flags,
    }
    if "model_family" in data:
        fam = _check_safe_string(data["model_family"], "model_family", max_len=48)
        if not _SAFE_LABEL_RE.match(fam):
            raise ShareProfileError("model_family contains unsupported characters")
        clean["model_family"] = fam
    if "size_gib" in data:
        sz = data["size_gib"]
        if not _is_num(sz) or sz <= 0 or sz > 4096:
            raise ShareProfileError("size_gib must be a number between 0.01 and 4096 GiB")
        clean["size_gib"] = round(float(sz), 2)
    if "model_layers" in data:
        ml = data["model_layers"]
        if not _is_int(ml) or ml < 1 or ml > 1000:
            raise ShareProfileError("model_layers must be an integer between 1 and 1000")
        clean["model_layers"] = int(ml)
    for key in ("nonexpert_gib", "expert_gib"):
        if key in data:
            val = data[key]
            if not _is_num(val) or val < 0 or val > 16384:
                raise ShareProfileError("%s must be a number between 0 and 16384 GiB" % key)
            clean[key] = round(float(val), 3)
    if "hardware" in data:
        clean["hardware"] = _validate_hardware(data["hardware"])
    if clean["stock_only"] and profile_changes_output(clean):
        raise ShareProfileError(
            "stock_only=True conflicts with quantized KV or changes-output opt-in flags; "
            "set stock_only=false and label changes output explicitly")
    return clean


_WIRE_TO_KEY = {
    "e": "engine", "c": "context_length", "g": "gpu_layers",
    "n": "cpu_layers", "m": "memory_cap_gib", "l": "load_mode",
    "k": "kv_cache_k", "v": "kv_cache_v", "q": "quant_label",
    "s": "ssd_streaming", "o": "stock_only", "f": "opt_in_flags",
    "z": "model_family", "w": "size_gib", "h": "hardware",
    "t": "model_layers", "x": "nonexpert_gib", "y": "expert_gib",
}
_KEY_TO_WIRE = {v: k for k, v in _WIRE_TO_KEY.items()}
_WIRE_HW_TO_KEY = {"g": "gpu_name", "v": "vram_gib", "r": "ram_gib", "o": "os_name"}
_KEY_TO_WIRE_HW = {v: k for k, v in _WIRE_HW_TO_KEY.items()}


def _to_wire(clean):
    out = {}
    for k, v in clean.items():
        if k == "hardware":
            out["h"] = {_KEY_TO_WIRE_HW[hk]: hv for hk, hv in v.items()}
        else:
            out[_KEY_TO_WIRE[k]] = v
    return out


def _from_wire(wire):
    if not isinstance(wire, dict):
        raise ShareProfileError("wire payload must be a JSON object")
    unknown = [k for k in wire.keys() if k not in _WIRE_TO_KEY]
    if unknown:
        raise ShareProfileError("unknown wire parameter key(s) rejected: %s" % ", ".join(map(str, unknown)))
    expanded = {_WIRE_TO_KEY[k]: v for k, v in wire.items()}
    if "hardware" in expanded:
        hw = expanded["hardware"]
        if not isinstance(hw, dict) or any(k not in _WIRE_HW_TO_KEY for k in hw.keys()):
            raise ShareProfileError("unknown or malformed hardware key in payload")
        expanded["hardware"] = {_WIRE_HW_TO_KEY[k]: v for k, v in hw.items()}
    return expanded



def _ram_gib_or(hw, default):
    try:
        v = float(hw.get("ram_gib"))
        if v > 0:
            return v
    except (TypeError, ValueError):
        pass
    return default


def local_hardware_summary(hw=None, os_name=None):
    """Best-effort local summary for previews and default inspection."""
    if hw and all(k in hw for k in ("vram_gib", "ram_gib")):
        os_local = os_name or hw.get("os_name") or _detect_os_name()
        ram_raw = hw.get("ram_gib")
        if ram_raw == "unknown":
            ram_out = "unknown"
        else:
            try:
                ram_num = float(ram_raw or 0.0)
            except (TypeError, ValueError):
                ram_num = 0.0
            ram_out = round(ram_num, 2) if ram_num > 0 else "unknown"
        out = {
            "vram_gib": float(hw.get("vram_gib") or 0.0),
            "ram_gib": ram_out,
            "gpu_name": str(hw.get("gpu_name") or "Local GPU"),
            "os_name": os_local if os_local in OS_NAMES else "linux",
        }
        return out
    vram_gib = 0.0
    ram_gib = 0.0
    ram_known = False
    gpu_name = "Local GPU"
    try:
        from . import find_models
        probed = find_models.detect_hardware()
        if isinstance(probed, dict):
            if probed.get("vram_total_mib"):
                vram_gib = float(probed["vram_total_mib"]) / 1024.0
            if probed.get("ram_total_mib"):
                ram_gib = float(probed["ram_total_mib"]) / 1024.0
                ram_known = ram_gib > 0
            gpu_name = str(probed.get("gpu_name") or "Local GPU")
    except Exception:
        pass
    return {
        "gpu_name": gpu_name,
        "vram_gib": round(vram_gib, 2),
        "ram_gib": round(ram_gib, 2) if ram_known else "unknown",
        "os_name": os_name if os_name in OS_NAMES else _detect_os_name(),
    }


def _detect_os_name():
    if sys.platform.startswith("linux"):
        return "linux"
    if sys.platform == "darwin":
        return "macos"
    if sys.platform.startswith("win"):
        return "windows"
    return "linux"


def encode_profile(profile=None, include_hardware_specs=False,
                   hardware=None, **kwargs):
    """Encode allowlisted tuning parameters as SAINT1-<base64url>-<8hex>.

    include_hardware_specs is False by default: hardware specs are omitted
    unless explicitly opted in, and paths, usernames and hostnames are never
    included in either mode."""
    raw = {}
    if isinstance(profile, dict):
        raw.update(profile)
    elif profile is not None:
        raise ShareProfileError("profile must be a dict when supplied")
    raw.update(kwargs)

    hw_source = raw.pop("hardware", None)
    for extra in ("model_path", "path", "command", "argv", "cmd", "shell",
                  "username", "user", "hostname", "host"):
        raw.pop(extra, None)

    clean = validate_profile(raw)
    if include_hardware_specs:
        hw_in = hardware if hardware is not None else hw_source
        clean["hardware"] = _validate_hardware(hw_in or local_hardware_summary())

    body = json.dumps(_to_wire(clean), sort_keys=True, separators=(",", ":")).encode("utf-8")
    if len(body) > MAX_PAYLOAD_BYTES:
        raise ShareProfileError("payload exceeds the %d byte limit" % MAX_PAYLOAD_BYTES)
    b64 = base64.urlsafe_b64encode(body).decode("ascii").rstrip("=")
    checksum = hashlib.sha256(body).hexdigest()[:CHECKSUM_HEX_LEN]
    return "%s%s-%s" % (PREFIX, b64, checksum)


def decode_profile(code):
    """Decode and verify a SAINT1-<base64url>-<8hex> string offline."""
    if isinstance(code, bytes):
        try:
            code = code.decode("ascii")
        except UnicodeDecodeError:
            raise ShareProfileError("code is not valid ASCII text")
    if not isinstance(code, str):
        raise ShareProfileError("code must be a SAINT1 string")
    text = code.strip()
    if "\n" in text or "\r" in text or "\t" in text or " " in text:
        raise ShareProfileError("code must be a single continuous token without whitespace")
    if len(text) > MAX_CODE_LEN:
        raise ShareProfileError("code is oversized (max %d characters)" % MAX_CODE_LEN)
    if not text.startswith(PREFIX):
        raise ShareProfileError("code must start with %s" % PREFIX)
    body_part = text[len(PREFIX):]
    if "-" not in body_part:
        raise ShareProfileError("code is missing its -<8hex> SHA-256 checksum suffix")
    b64_part, checksum = body_part.rsplit("-", 1)
    if not _CHECKSUM_RE.match(checksum):
        raise ShareProfileError("checksum suffix must be exactly 8 lowercase hex characters")
    if not b64_part or not _B64URL_RE.match(b64_part):
        raise ShareProfileError("payload is not valid base64url text")
    pad = b64_part + "=" * ((-len(b64_part)) % 4)
    try:
        raw = base64.b64decode(pad.encode("ascii"), altchars=b"-_", validate=True)
    except Exception:
        raise ShareProfileError("payload base64url decoding failed")
    if not raw or len(raw) > MAX_PAYLOAD_BYTES:
        raise ShareProfileError("decoded payload is empty or oversized")
    digest = hashlib.sha256(raw).hexdigest()[:CHECKSUM_HEX_LEN]
    if not hmac.compare_digest(digest, checksum):
        raise ShareProfileError("checksum mismatch: payload failed SHA-256 integrity check")
    try:
        text_json = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ShareProfileError("payload is not valid UTF-8")
    try:
        parsed = json.loads(text_json, object_pairs_hook=_reject_duplicate_pairs)
    except ShareProfileError:
        raise
    except Exception as exc:
        raise ShareProfileError("payload is not valid JSON: %s" % exc)
    expanded = _from_wire(parsed)
    clean = validate_profile(expanded)
    canonical = json.dumps(_to_wire(clean), sort_keys=True, separators=(",", ":")).encode("utf-8")
    if canonical != raw:
        raise ShareProfileError("payload is not canonical or has non-allowlisted values")
    return clean


def _layer_split(p):
    """Resolve -ngl all-layer sentinels (99+) with --n-cpu-moe expert offload.

    Returns (total_model_layers, effective_gpu_layers, effective_cpu_moe_layers).
    -ngl 99 means all model layers, not 99 extra layers on top of --n-cpu-moe."""
    ml = p.get("model_layers")
    g = int(p["gpu_layers"])
    c = int(p["cpu_layers"])
    all_layers = g >= 99 or (ml is not None and g > ml)
    if ml is not None:
        total = int(ml)
    elif all_layers:
        total = max(40, c)
    else:
        total = max(1, g + c)
    if all_layers:
        eff_cpu = min(c, total)
        eff_gpu = max(0, total - eff_cpu)
    else:
        eff_gpu = min(g, total) if ml is not None else g
        eff_cpu = min(c, max(0, total - eff_gpu)) if ml is not None else c
    return total, eff_gpu, eff_cpu


def _normalized_layers(profile):
    p = dict(profile)
    total, eff_gpu, eff_cpu = _layer_split(p)
    p["gpu_layers"] = eff_gpu
    p["cpu_layers"] = eff_cpu
    return p, total


MOE_EXPERT_FRACTION = 0.55
MOE_COMPUTE_OVERHEAD_GIB = 1.0


def is_moe_profile(profile):
    """True when profile uses MoE expert offload or SSD expert streaming."""
    return (int(profile.get("cpu_layers") or 0) > 0
            or bool(profile.get("ssd_streaming"))
            or float(profile.get("expert_gib") or 0.0) > 0)


def has_cpu_moe_split(profile):
    """True when --n-cpu-moe places one or more expert layers on CPU."""
    return int(profile.get("cpu_layers") or 0) > 0


def _moe_weight_estimates(p, total_layers, cpu_layers):
    """Estimate (nonexpert_gpu, expert_total, gpu_experts, cpu_experts) GiB.

    --n-cpu-moe keeps non-expert weights on the GPU (-ngl 99) and moves the
    experts of the first cpu_layers MoE layers to host RAM. Legacy codes without
    expert_gib use the 54-60% MoE expert weight band (0.55 default); large input
    and host embedding tables stay in host memory rather than VRAM."""
    total = max(1, int(total_layers or 1))
    cpu_n = max(0, min(total, int(cpu_layers or 0)))
    expert_total = float(p.get("expert_gib") or 0.0)
    if expert_total <= 0 and p.get("size_gib"):
        expert_total = float(p["size_gib"]) * MOE_EXPERT_FRACTION
    nonexpert_gpu = float(p.get("nonexpert_gib") or 0.0)
    cpu_frac = min(1.0, cpu_n / float(total))
    cpu_experts = expert_total * cpu_frac
    gpu_experts = expert_total - cpu_experts
    return nonexpert_gpu, expert_total, gpu_experts, cpu_experts


def moe_vram_need_gib(p, total_layers, cpu_layers, kv_gib=None, context_length=None):
    """Estimated MoE VRAM in GiB for -ngl 99 --n-cpu-moe cpu_layers."""
    if kv_gib is None:
        kv_gib = kv_gib_estimate(
            int(context_length or p["context_length"]),
            p["kv_cache_k"], p["kv_cache_v"])
    nonexpert_gpu, _, gpu_experts, _ = _moe_weight_estimates(
        p, total_layers, cpu_layers)
    return round(nonexpert_gpu + gpu_experts + kv_gib + MOE_COMPUTE_OVERHEAD_GIB, 3)


def _dense_ngl_value(p, eff_gpu):
    """Dense -ngl value: 99 for full offload so the output layer also goes on GPU.

    llama.cpp counts the output layer in -ngl, so -ngl block_count on a dense
    model leaves the output layer on CPU. Partial dense offload keeps the
    VRAM-fitted -ngl count."""
    ml = p.get("model_layers")
    if int(p["gpu_layers"]) >= 99:
        return 99
    if ml is not None and eff_gpu >= int(ml):
        return 99
    return eff_gpu


def profile_to_flags(profile):
    """Verified llama-server CLI flags for a validated profile (no model path).

    MoE profiles keep non-expert layers on GPU via -ngl 99 and offload experts
    via --n-cpu-moe N. Dense profiles emit -ngl 99 for full offload (all dense
    blocks plus the output layer) or partial -ngl N, with zero --n-cpu-moe."""
    p = validate_profile(profile)
    _, eff_gpu, eff_cpu = _layer_split(p)
    layer_flags = (["-ngl", "99", "--n-cpu-moe", str(eff_cpu)]
                   if is_moe_profile(p) else
                   ["-ngl", str(_dense_ngl_value(p, eff_gpu))])
    flags = [
        "-c", str(p["context_length"]),
    ] + layer_flags + [
        "-lm", p["load_mode"],
        "-ctk", p["kv_cache_k"],
        "-ctv", p["kv_cache_v"],
    ]
    extra = []
    for key in p["opt_in_flags"]:
        extra.extend(OPT_IN_FLAG_ARGV[key])
    i = 0
    while i < len(extra):
        tok = extra[i]
        val = extra[i + 1] if (tok.startswith("-") and i + 1 < len(extra)
                               and not extra[i + 1].startswith("-")) else None
        i += 2 if val is not None else 1
        if tok in flags:
            idx = flags.index(tok)
            if val is not None and idx + 1 < len(flags):
                flags[idx + 1] = val
            continue
        flags.append(tok)
        if val is not None:
            flags.append(val)
    return flags


def kv_gib_estimate(context_length, kv_k="f16", kv_v="f16"):
    def factor(kv):
        return {"f16": 1.0, "q8_0": 0.53, "q4_0": 0.28}.get(kv, 1.0)
    avg_bytes_scale = 0.5 * (factor(kv_k) + factor(kv_v))
    bytes_per_token = 131072.0 * avg_bytes_scale
    return round(float(context_length) * bytes_per_token / float(1 << 30), 3)


def adapt_to_hardware(profile, local_hw=None):
    """Compute the Safe Auto-Adapted Build for this machine, never launching it."""
    p = validate_profile(profile)
    pn, model_total = _normalized_layers(p)
    hw = local_hardware_summary(local_hw)
    ram_gib = max(1.0, _ram_gib_or(hw, 1.0))
    vram_gib = max(0.0, float(hw["vram_gib"]))
    local_os = hw["os_name"]
    safe = dict(pn)
    adjustments = []

    ceiling = math.floor(min(ram_gib * 0.80, ram_gib - 1.0) * 2.0) / 2.0
    ceiling = max(1.0, ceiling)
    if p["memory_cap_gib"] > ceiling:
        safe["memory_cap_gib"] = round(ceiling, 2)
        adjustments.append(
            "Lowered memory cap from %.2f GiB to %.2f GiB so the engine cannot "
            "consume more than about 80%% of your RAM and starve your desktop."
            % (p["memory_cap_gib"], ceiling))

    total_layers = model_total
    size_gib = p.get("size_gib")
    expert_gib = p.get("expert_gib")
    nonexpert_gib = float(p.get("nonexpert_gib") or 0.0)
    vram_budget = max(0.0, vram_gib * 0.85 - 0.8)
    ctx_ok = []
    kv_cap_budget = max(0.5, vram_budget * 0.25)
    for ctx in CONTEXT_CHOICES:
        kv_need = kv_gib_estimate(ctx, p["kv_cache_k"], p["kv_cache_v"])
        if kv_need <= kv_cap_budget:
            ctx_ok.append(ctx)
    target_ctx = p["context_length"]
    if vram_gib > 0 and ctx_ok:
        allowed = [c for c in ctx_ok if c <= target_ctx]
        chosen = max(allowed) if allowed else min(ctx_ok)
        if chosen != target_ctx:
            safe["context_length"] = chosen
            adjustments.append(
                "Reduced context length from %d to %d tokens so the KV cache "
                "fits inside your available VRAM without spilling."
                % (target_ctx, chosen))
    elif target_ctx > 8192:
        safe["context_length"] = 8192
        adjustments.append(
            "Reduced context length from %d to 8192 tokens because VRAM "
            "could not be confirmed on this machine." % target_ctx)

    ctx_kv = kv_gib_estimate(safe["context_length"], p["kv_cache_k"], p["kv_cache_v"])
    if vram_gib > 0 and total_layers > 0 and is_moe_profile(pn):
        safe_budget = vram_gib * 0.95
        need = moe_vram_need_gib(pn, total_layers, pn["cpu_layers"],
                                 kv_gib=ctx_kv)
        if need > safe_budget:
            chosen_cpu = total_layers
            for cand in range(pn["cpu_layers"] + 1, total_layers + 1):
                if moe_vram_need_gib(pn, total_layers, cand,
                                     kv_gib=ctx_kv) <= safe_budget:
                    chosen_cpu = cand
                    break
            safe_need = moe_vram_need_gib(pn, total_layers, chosen_cpu,
                                         kv_gib=ctx_kv)
            if safe_need > safe_budget and safe["context_length"] > min(CONTEXT_CHOICES):
                min_ctx = min(CONTEXT_CHOICES)
                min_kv = kv_gib_estimate(min_ctx, p["kv_cache_k"], p["kv_cache_v"])
                for cand in range(pn["cpu_layers"], total_layers + 1):
                    if moe_vram_need_gib(pn, total_layers, cand,
                                         kv_gib=min_kv) <= safe_budget:
                        chosen_cpu = cand
                        break
                else:
                    chosen_cpu = total_layers
                safe["context_length"] = min_ctx
                ctx_kv = min_kv
                safe_need = moe_vram_need_gib(pn, total_layers, chosen_cpu,
                                             kv_gib=ctx_kv)
                adjustments.append(
                    "Also lowered context to %d tokens because the smaller context "
                    "was needed alongside expert offload for the VRAM budget." % min_ctx)
            if chosen_cpu != pn["cpu_layers"]:
                old_cpu = pn["cpu_layers"]
                safe["cpu_layers"] = chosen_cpu
                safe["gpu_layers"] = max(0, total_layers - chosen_cpu)
                adjustments.append(
                    "Adjusted MoE expert offload from -ngl 99 --n-cpu-moe %d "
                    "(about %.2f GiB VRAM needed) to -ngl 99 --n-cpu-moe %d "
                    "(about %.2f GiB VRAM needed, within the %.2f GiB safe "
                    "budget, under the %.2f GiB OOM-hazard line) with -ngl 99 "
                    "keeping non-expert layers on GPU so weights plus KV fit "
                    "in your %.2f GiB VRAM."
                    % (old_cpu, need, chosen_cpu, safe_need, safe_budget,
                       vram_gib * 0.95, vram_gib))
            if moe_vram_need_gib(pn, total_layers, safe["cpu_layers"],
                                 kv_gib=ctx_kv) > safe_budget:
                adjustments.append(
                    "Warning: non-expert GPU weights plus compute buffers alone "
                    "still exceed the safe VRAM budget even with every MoE expert "
                    "layer on CPU; review before running this command.")
    elif vram_gib > 0 and total_layers > 0:
        if expert_gib is not None and expert_gib > 0:
            per_layer = expert_gib / float(total_layers)
        elif size_gib:
            per_layer = size_gib / float(total_layers)
        else:
            per_layer = 0.4
        avail_for_layers = max(0.0, vram_budget - ctx_kv - (nonexpert_gib if expert_gib else 0.0))
        max_gpu_layers = min(total_layers, int(avail_for_layers / max(per_layer, 0.05)))
        if pn["gpu_layers"] > max_gpu_layers:
            old_cpu_blocks = max(0, total_layers - pn["gpu_layers"])
            safe["gpu_layers"] = max_gpu_layers
            safe["cpu_layers"] = 0
            adjustments.append(
                "Shifted dense layer placement from %d GPU / %d CPU blocks to "
                "%d GPU blocks on device and %d blocks on CPU via -ngl %d "
                "(no --n-cpu-moe) so weights plus KV fit in your %.1f GiB VRAM."
                % (pn["gpu_layers"], old_cpu_blocks, safe["gpu_layers"],
                   max(0, total_layers - max_gpu_layers), max_gpu_layers,
                   vram_gib))

    if local_os not in ENGINE_OS_COMPAT.get(p["engine"], ("linux",)):
        safe["engine"] = "llama.cpp"
        adjustments.append(
            "Switched engine from %s to llama.cpp because the imported engine "
            "does not support your %s operating system."
            % (p["engine"], local_os))

    return safe, adjustments


def _fmt_kv_pair(k, v):
    return k if k == v else "%s/%s" % (k, v)


def inspect_profile(profile_or_code, local_hw=None):
    """Plain-English Build Inspector + strict hardware safety comparison."""
    raw_p = (decode_profile(profile_or_code) if isinstance(profile_or_code, (str, bytes))
             else validate_profile(profile_or_code))
    p, total_layers = _normalized_layers(raw_p)
    hw = local_hardware_summary(local_hw)
    ram_gib = _ram_gib_or(hw, 0.0)
    vram_gib = float(hw["vram_gib"])
    local_os = hw["os_name"]
    safe, adjustments = adapt_to_hardware(raw_p, hw)

    changes_output = profile_changes_output(p)
    moe = is_moe_profile(p)
    cpu_moe_split = has_cpu_moe_split(p)
    stock_label = (
        "changes output (opt-in levers active)" if changes_output
        else ("stock weights and KV f16 (CPU MoE placement can change greedy output)"
              if cpu_moe_split else "stock weights and KV f16 (stock quant and KV precision)"))
    flags = profile_to_flags(p)
    safe_flags = profile_to_flags(safe)

    kv_gib = kv_gib_estimate(p["context_length"], p["kv_cache_k"], p["kv_cache_v"])
    size_gib = p.get("size_gib")
    if moe and total_layers > 0:
        nonexpert_gpu, _, gpu_exp_gib, cpu_exp_gib = _moe_weight_estimates(
            p, total_layers, p["cpu_layers"])
        weight_gpu_gib = nonexpert_gpu + gpu_exp_gib
        weight_cpu_gib = cpu_exp_gib
    elif size_gib:
        weight_gpu_gib = size_gib * (p["gpu_layers"] / float(max(1, total_layers))) if total_layers else 0.0
        weight_cpu_gib = size_gib - weight_gpu_gib
    else:
        weight_gpu_gib = min(p["gpu_layers"] * 0.4, max(0.0, vram_gib))
        weight_cpu_gib = p["cpu_layers"] * 0.4
    vram_need_gib = round(weight_gpu_gib + kv_gib + 1.0, 2)
    mmap_moe = bool(moe and total_layers > 0 and (
        p["load_mode"] in ("mmap", "auto") or p["ssd_streaming"]))
    mmap_spill_gib = 0.0
    if mmap_moe:
        base_ram = min(p["memory_cap_gib"], 2.0) + 1.5
        page_room = max(0.0, min(p["memory_cap_gib"], ram_gib) - base_ram)
        cached_pages = min(weight_cpu_gib, page_room)
        mmap_spill_gib = max(0.0, weight_cpu_gib - cached_pages)
        ram_need_gib = round(base_ram + cached_pages, 2)
    else:
        ram_need_gib = round(weight_cpu_gib + min(p["memory_cap_gib"], 2.0) + 1.5, 2)

    hazards = []

    def add_hazard(code, severity, message):
        hazards.append({"code": code, "severity": severity, "message": message})

    if p["memory_cap_gib"] > ram_gib * 0.90:
        add_hazard("unsafe_memory_cap", "high",
                   "Unsafe memory cap: %.1f GiB exceeds 90%% of your %.1f GiB RAM and can cause RAM exhaustion or OOM kills."
                   % (p["memory_cap_gib"], ram_gib))
    elif p["memory_cap_gib"] > ram_gib * 0.75:
        add_hazard("ram_pressure", "medium",
                   "High RAM pressure: memory cap %.1f GiB uses a large share of your %.1f GiB RAM."
                   % (p["memory_cap_gib"], ram_gib))
    if ram_need_gib > ram_gib * 0.90:
        add_hazard("ram_exhaustion", "high",
                   "Estimated RAM footprint (%.1f GiB) exceeds safe capacity on your %.1f GiB RAM machine (swap paging stall or OOM risk)."
                   % (ram_need_gib, ram_gib))
    if vram_need_gib > max(0.0, vram_gib * 0.95) and p["gpu_layers"] > 0:
        add_hazard("vram_oom", "high",
                   "VRAM OOM risk: estimated GPU weights, KV cache and compute buffers need about %.1f GiB vs your %.1f GiB VRAM."
                   % (vram_need_gib, vram_gib))
    if size_gib and size_gib > (vram_gib + ram_gib) and p["ssd_streaming"]:
        spill_ratio = size_gib / max(1.0, vram_gib + ram_gib)
        add_hazard("extreme_ssd_spill", "medium",
                   "Extreme SSD spill: model size %.1f GiB exceeds your VRAM plus RAM by %.2fx, so decode streams experts from disk and can be very slow."
                   % (size_gib, spill_ratio))
    imported_os = (p.get("hardware") or {}).get("os_name")
    engine_ok_os = local_os in ENGINE_OS_COMPAT.get(p["engine"], ())
    if imported_os and imported_os != local_os:
        add_hazard("os_mismatch", "medium",
                   "OS mismatch: this profile was built on %s, but this machine runs %s; flags and engine behavior may differ."
                   % (imported_os, local_os))
    if not engine_ok_os:
        add_hazard("engine_os_mismatch", "high",
                   "Engine OS mismatch: %s is not supported on %s (supported on: %s)."
                   % (p["engine"], local_os, ", ".join(ENGINE_OS_COMPAT.get(p["engine"], ()))))
    if changes_output:
        add_hazard("changes_output", "info",
                   "Changes output: this build uses opt-in settings (such as quantized KV cache or non-stock weights) that change model tokens. Extra confirmation is required.")

    comparison_fields = [
        ("engine", "Engine", p["engine"], safe["engine"]),
        ("context_length", "Context length (tokens)", p["context_length"], safe["context_length"]),
        ("gpu_layers", "GPU layers", p["gpu_layers"], safe["gpu_layers"]),
        ("cpu_layers", "CPU layers", p["cpu_layers"], safe["cpu_layers"]),
        ("memory_cap_gib", "Memory cap (GiB)", p["memory_cap_gib"], safe["memory_cap_gib"]),
        ("load_mode", "Load mode (-lm)", p["load_mode"], safe["load_mode"]),
        ("kv_cache", "KV cache K/V", _fmt_kv_pair(p["kv_cache_k"], p["kv_cache_v"]),
         _fmt_kv_pair(safe["kv_cache_k"], safe["kv_cache_v"])),
        ("quant_label", "Weight quant", p["quant_label"], safe["quant_label"]),
        ("ssd_streaming", "SSD streaming", str(p["ssd_streaming"]), str(safe["ssd_streaming"])),
        ("opt_in_flags", "Opt-in flag keys", ", ".join(p["opt_in_flags"]) or "(none)",
         ", ".join(safe["opt_in_flags"]) or "(none)"),
        ("changes_output", "Output status",
         "changes output" if changes_output else "stock weights and f16 KV",
         "changes output" if profile_changes_output(safe) else "stock weights and f16 KV"),
    ]
    comparison = [{"field": k, "label": label, "imported": imp, "safe": saf}
                  for k, label, imp, saf in comparison_fields]
    comp_lines = ["Imported Build vs Safe for Your Machine"]
    for row in comparison:
        comp_lines.append("  %s: imported = %s | safe for your machine = %s"
                          % (row["label"], row["imported"], row["safe"]))
    comparison_text = "\n".join(comp_lines)

    engine_pros = {
        "llama.cpp": "Mature GGUF runtime with verified -lm load-mode and KV flags on this machine.",
        "llama.cpp-crossover": "Build variant of llama.cpp tuned for crossover cache setups.",
        "koboldcpp": "Single-binary local runner with broad model format support.",
        "ollama": "Convenient managed local model runner.",
    }
    pros = [
        engine_pros.get(p["engine"], "Runs a local model without external services."),
        "Context %d tokens with load mode %s and KV %s balances memory against context length."
        % (p["context_length"], p["load_mode"], _fmt_kv_pair(p["kv_cache_k"], p["kv_cache_v"])),
    ]
    if not changes_output:
        pros.append("Keeps stock weights and f16 KV unchanged; CPU MoE expert placement can still shift greedy output."
                    if cpu_moe_split else "Keeps stock weights and f16 KV so model output is not intentionally changed.")
    cons = [
        "Moving layers between GPU and CPU changes speed and can add CPU offload overhead.",
        "Estimates here are planning math, not measured tokens per second on your machine.",
    ]
    if cpu_moe_split:
        cons.append("Placing MoE experts on CPU (--n-cpu-moe) can change greedy output versus stock llama.cpp defaults (GPU vs CPU float order).")
    if p["ssd_streaming"]:
        cons.append("SSD streaming reads cold experts from disk and can drop decode speed sharply.")

    os_lines = [
        "This machine OS: %s. Imported build engine support on %s: %s."
        % (local_os, p["engine"], "yes" if engine_ok_os else "no"),
        "Linux launches are verified live with llama.cpp flags; runnable macOS and Windows commands are built and unit-tested, with live GPU benchmarks post-release.",
    ]

    dense_ngl = flags[flags.index("-ngl") + 1] if "-ngl" in flags else str(p["gpu_layers"])
    dense_what = (
        "What this build is: %s serving a %s model at %d context tokens with -ngl 99 (all %d dense blocks plus the output layer on GPU), load mode -lm %s, KV cache K/V %s, and a RAM memory cap of %.2f GiB."
        if dense_ngl == "99" else
        "What this build is: %s serving a %s model at %d context tokens, using -ngl %s GPU layers, load mode -lm %s, KV cache K/V %s, and a RAM memory cap of %.2f GiB.")
    plain_lines = [
        "Plain-English Build Inspector",
        ("What this build is: %s serving a %s MoE model at %d context tokens with -ngl 99 (all non-expert layers on GPU) and --n-cpu-moe %d CPU MoE expert layers, load mode -lm %s, KV cache K/V %s, and a RAM memory cap of %.2f GiB."
         % (p["engine"], p["quant_label"], p["context_length"], p["cpu_layers"],
            p["load_mode"], _fmt_kv_pair(p["kv_cache_k"], p["kv_cache_v"]),
            p["memory_cap_gib"]) if moe else
         dense_what % ((p["engine"], p["quant_label"], p["context_length"],
                        total_layers, p["load_mode"],
                        _fmt_kv_pair(p["kv_cache_k"], p["kv_cache_v"]),
                        p["memory_cap_gib"]) if dense_ngl == "99" else
                       (p["engine"], p["quant_label"], p["context_length"],
                        dense_ngl, p["load_mode"],
                        _fmt_kv_pair(p["kv_cache_k"], p["kv_cache_v"]),
                        p["memory_cap_gib"]))),
        "Exact flags and parameters: %s" % " ".join(flags),
        "Output status: %s." % stock_label,
        (MOE_PLACEMENT_NOTE if cpu_moe_split else
         "Stock weights and KV f16 stay unchanged; exact token identity is never assumed without a paired check."),
        ("Estimated memory footprint on this machine: about %.2f GiB VRAM (weights plus KV plus compute) and about %.2f GiB RAM working set plus bounded page cache (%.2f GiB of CPU expert file pages stream from SSD through mmap on page-cache misses; mmap pages are reclaimable, so they do not all have to fit in RAM at once)."
         % (vram_need_gib, ram_need_gib, mmap_spill_gib)
         if mmap_moe else
         "Estimated memory footprint on this machine: about %.2f GiB VRAM (weights plus KV plus compute) and %.2f GiB RAM (CPU weights, cache and base overhead)." % (vram_need_gib, ram_need_gib)),
        "OS compatibility: %s" % " ".join(os_lines),
        "What it adds or changes on your computer: only engine launch flags when you explicitly run the printed command. Saint never auto-applies or auto-launches on import, and never edits model weights.",
        "Pros: " + "; ".join(pros),
        "Cons: " + "; ".join(cons),
    ]
    if adjustments:
        plain_lines.append("Safe Auto-Adapted Build for your machine changes: " + " ".join(adjustments))
    else:
        plain_lines.append("Safe Auto-Adapted Build matches the imported settings because they already fit your hardware limits.")
    plain_lines.append("Hazards detected: " + ("; ".join(h["message"] for h in hazards) if hazards else "none."))
    plain_lines.append(comparison_text)
    plain_lines.append("Confirmation required: nothing is applied or launched by inspecting or importing this code. Applying any preview requires explicit confirmation%s."
                       % (" and a separate changes output confirmation" if changes_output else ""))

    return {
        "ok": True,
        "profile": p,
        "safe_profile": safe,
        "flags": flags,
        "safe_flags": safe_flags,
        "inspector": {
            "summary": plain_lines[1],
            "engine": p["engine"],
            "parameters": flags,
            "footprint": {
                "vram_gib_est": vram_need_gib,
                "ram_gib_est": ram_need_gib,
                "kv_gib_est": kv_gib,
            },
            "changes_output": changes_output,
            "is_moe": moe,
            "stock_label": stock_label,
            "os_compatibility": os_lines,
            "pros": pros,
            "cons": cons,
        },
        "plain_text": "\n".join(plain_lines),
        "changes_output": changes_output,
        "is_moe": moe,
        "stock_label": stock_label,
        "hazards": hazards,
        "hazard_messages": [h["message"] for h in hazards],
        "adjustments": adjustments,
        "comparison": comparison,
        "comparison_text": comparison_text,
        "auto_apply": False,
        "auto_launch": False,
        "requires_confirmation": True,
        "requires_output_confirmation": changes_output,
        "local_hardware": hw,
    }


# ---------------------------------------------------------------------------
# Pure-Python QR Code generator (ISO/IEC 18004, byte mode, versions 1..40, L/M)
# ---------------------------------------------------------------------------

def _gf_tables():
    exp = [0] * 512
    log = [0] * 256
    x = 1
    for i in range(255):
        exp[i] = x
        log[x] = i
        x <<= 1
        if x & 0x100:
            x ^= 0x11D
    for i in range(255, 512):
        exp[i] = exp[i - 255]
    return exp, log


_GF_EXP, _GF_LOG = _gf_tables()

# Standard ECC codewords per block and block counts for versions 1..40 (index 0 unused).
_ECC_CODEWORDS_PER_BLOCK = {
    "L": (0, 7, 10, 15, 20, 26, 18, 20, 24, 30, 18, 20, 24, 26, 30, 22, 24, 28, 30, 28,
          28, 28, 28, 30, 30, 26, 28, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30),
    "M": (0, 10, 16, 26, 18, 24, 16, 18, 22, 22, 26, 30, 22, 22, 24, 24, 28, 28, 26, 26,
          26, 26, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28),
}
_NUM_EC_BLOCKS = {
    "L": (0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 4, 6, 6, 6, 6, 7,
          8, 8, 9, 9, 10, 12, 12, 12, 13, 14, 15, 16, 17, 18, 19, 19, 20, 21, 22, 24, 25),
    "M": (0, 1, 1, 1, 2, 2, 4, 4, 4, 5, 5, 5, 8, 9, 9, 10, 10, 11, 13, 14,
          16, 17, 17, 18, 20, 21, 23, 25, 26, 28, 29, 31, 33, 35, 37, 38, 40, 43, 45, 47, 49),
}


def _alignment_positions(version):
    if version <= 1:
        return ()
    num = version // 7 + 2
    step = 26 if version == 32 else ((version * 4 + num * 2 + 1) // (num * 2 - 2)) * 2
    pos = [6]
    cur = 17 + 4 * version - 7
    for _ in range(num - 1):
        pos.insert(1, cur)
        cur -= step
    return tuple(pos)


_ALIGNMENT_POS = {v: _alignment_positions(v) for v in range(1, 41)}
_MASKS = (
    lambda r, c: (r + c) % 2 == 0,
    lambda r, c: r % 2 == 0,
    lambda r, c: c % 3 == 0,
    lambda r, c: (r + c) % 3 == 0,
    lambda r, c: (r // 2 + c // 3) % 2 == 0,
    lambda r, c: (r * c) % 2 + (r * c) % 3 == 0,
    lambda r, c: ((r * c) % 2 + (r * c) % 3) % 2 == 0,
    lambda r, c: ((r + c) % 2 + (r * c) % 3) % 2 == 0,
)


def _gf_mul(a, b):
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _rs_generator(degree):
    poly = [1]
    for i in range(degree):
        root = _GF_EXP[i]
        nxt = [0] * (len(poly) + 1)
        for j, coef in enumerate(poly):
            nxt[j] ^= coef
            nxt[j + 1] ^= _gf_mul(coef, root)
        poly = nxt
    return poly


def _rs_remainder(data, degree):
    gen = _rs_generator(degree)
    rem = [0] * degree
    for byte in data:
        factor = byte ^ rem[0]
        rem = rem[1:] + [0]
        for i in range(degree):
            rem[i] ^= _gf_mul(gen[i + 1], factor)
    return rem


def _total_codewords(version):
    size = 17 + 4 * version
    func = [[False] * size for _ in range(size)]
    _draw_function_patterns(version, size, func)
    modules = sum(1 for r in range(size) for c in range(size) if not func[r][c])
    return modules // 8


def _rs_block_groups(version, level):
    total_cw = _total_codewords(version)
    ec_per_block = _ECC_CODEWORDS_PER_BLOCK[level][version]
    nblocks = _NUM_EC_BLOCKS[level][version]
    data_cw = total_cw - ec_per_block * nblocks
    short_len = data_cw // nblocks
    g1 = nblocks - (data_cw % nblocks)
    groups = [(g1, short_len)]
    if nblocks - g1 > 0:
        groups.append((nblocks - g1, short_len + 1))
    return data_cw, ec_per_block, groups, total_cw


def _draw_function_patterns(version, size, func, modules=None):
    """Mark function modules in func (and optionally draw them in modules)."""
    def set_mod(x, y, dark):
        func[y][x] = True
        if modules is not None:
            modules[y][x] = bool(dark)

    def finder(cx, cy):
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                xx, yy = cx + dx, cy + dy
                if 0 <= xx < size and 0 <= yy < size:
                    d = max(abs(dx), abs(dy))
                    set_mod(xx, yy, d != 2 and d != 4)

    finder(3, 3)
    finder(size - 4, 3)
    finder(3, size - 4)
    for i in range(size):
        if not func[6][i]:
            set_mod(i, 6, i % 2 == 0)
        if not func[i][6]:
            set_mod(6, i, i % 2 == 0)
    pos = _ALIGNMENT_POS[version]
    for cx in pos:
        for cy in pos:
            if (cx <= 8 and cy <= 8) or (cx <= 8 and cy >= size - 9) or (cx >= size - 9 and cy <= 8):
                continue
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    set_mod(cx + dx, cy + dy, max(abs(dx), abs(dy)) != 1)
    _draw_format_into(0, 1, size, func, set_mod)  # reserves format cells + dark module
    if version >= 7:
        rem = version
        for _ in range(12):
            rem = (rem << 1) ^ ((rem >> 11) * 0x1F25)
        bits = (version << 12) | rem
        for i in range(18):
            bit = (bits >> i) & 1
            a = size - 11 + i % 3
            b = i // 3
            set_mod(a, b, bit)
            set_mod(b, a, bit)


def _draw_format_into(bits, level_idx, size, func, set_mod):
    # level bits: L = 01 (1), M = 00 (0)
    level_bits = 1 if level_idx == 1 else 0
    data = (level_bits << 3) | (bits & 7)
    rem = data
    for _ in range(10):
        rem = (rem << 1) ^ ((rem >> 9) * 0x537)
    fmt = ((data << 10) | rem) ^ 0x5412

    def put(x, y, bit):
        if func is not None:
            func[y][x] = True
        set_mod(x, y, bit)

    for i in range(0, 6):
        put(8, i, (fmt >> i) & 1)
    put(8, 7, (fmt >> 6) & 1)
    put(8, 8, (fmt >> 7) & 1)
    put(7, 8, (fmt >> 8) & 1)
    for i in range(9, 15):
        put(14 - i, 8, (fmt >> i) & 1)

    for i in range(0, 8):
        put(size - 1 - i, 8, (fmt >> i) & 1)
    for i in range(8, 15):
        put(8, size - 15 + i, (fmt >> i) & 1)
    put(8, size - 8, 1)


def _penalty(m, size):
    score = 0
    # N1: adjacent runs of 5+ in rows and columns
    for y in range(size):
        row = m[y]
        run_color = row[0]
        run_len = 1
        for x in range(1, size):
            if row[x] == run_color:
                run_len += 1
                if run_len == 5:
                    score += 3
                elif run_len > 5:
                    score += 1
            else:
                run_color = row[x]
                run_len = 1
    for x in range(size):
        run_color = m[0][x]
        run_len = 1
        for y in range(1, size):
            if m[y][x] == run_color:
                run_len += 1
                if run_len == 5:
                    score += 3
                elif run_len > 5:
                    score += 1
            else:
                run_color = m[y][x]
                run_len = 1
    # N2: 2x2 blocks
    for y in range(size - 1):
        for x in range(size - 1):
            c = m[y][x]
            if c == m[y][x + 1] and c == m[y + 1][x] and c == m[y + 1][x + 1]:
                score += 3
    # N3: 1:1:3:1:1 finder-like patterns with 4 light modules before or after
    pat1 = (1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0)
    pat2 = (0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1)
    for y in range(size):
        row = m[y]
        for x in range(size - 10):
            seg = tuple(1 if v else 0 for v in row[x:x + 11])
            if seg == pat1 or seg == pat2:
                score += 40
    for x in range(size):
        col = [m[y][x] for y in range(size)]
        for y in range(size - 10):
            seg = tuple(1 if v else 0 for v in col[y:y + 11])
            if seg == pat1 or seg == pat2:
                score += 40
    # N4: proportion of dark modules
    dark = sum(1 for y in range(size) for x in range(size) if m[y][x])
    total = size * size
    k = abs(dark * 20 - total * 10) // total
    score += k * 10
    return score


def qr_matrix(text, ecc="L", min_version=None, max_version=40):
    """Return a QR matrix (list of lists of bool) for text in byte mode, level L or M."""
    if isinstance(text, str):
        data = text.encode("utf-8")
    elif isinstance(text, (bytes, bytearray)):
        data = bytes(text)
    else:
        raise ValueError("QR input must be text or bytes")
    level = str(ecc or "M").upper()
    if level not in ("L", "M"):
        raise ValueError("QR ECC level must be L or M for SAINT share codes")
    level_idx = 1 if level == "L" else 0

    lo = max(1, min(40, int(min_version or 1)))
    hi = max(lo, min(40, int(max_version if max_version is not None else 40)))
    chosen = None
    for v in range(lo, hi + 1):
        data_cw, ec_per_block, groups, _ = _rs_block_groups(v, level)
        cc_bits = 8 if v <= 9 else 16
        need_bits = 4 + cc_bits + 8 * len(data)
        if need_bits <= data_cw * 8:
            chosen = (v, data_cw, ec_per_block, groups, cc_bits)
            break
    if chosen is None:
        raise ValueError("text is too long for a Version 1-%d QR at ECC level %s" % (hi, level))

    version, data_cw, ec_per_block, groups, cc_bits = chosen
    bits = []

    def append_bits(val, n):
        for i in range(n - 1, -1, -1):
            bits.append((val >> i) & 1)

    append_bits(0b0100, 4)
    append_bits(len(data), cc_bits)
    for b in data:
        append_bits(b, 8)
    cap_bits = data_cw * 8
    append_bits(0, min(4, cap_bits - len(bits)))
    while len(bits) % 8 != 0:
        bits.append(0)
    pad_toggle = True
    while len(bits) < cap_bits:
        append_bits(0xEC if pad_toggle else 0x11, 8)
        pad_toggle = not pad_toggle

    data_bytes = []
    for i in range(0, len(bits), 8):
        val = 0
        for bit in bits[i:i + 8]:
            val = (val << 1) | bit
        data_bytes.append(val)

    blocks = []
    offset = 0
    for count, length in groups:
        for _ in range(count):
            seg = data_bytes[offset:offset + length]
            offset += length
            ec = _rs_remainder(seg, ec_per_block)
            blocks.append((seg, ec))

    interleaved = []
    max_data_len = max(len(b[0]) for b in blocks)
    for i in range(max_data_len):
        for d, _ in blocks:
            if i < len(d):
                interleaved.append(d[i])
    for i in range(ec_per_block):
        for _, e in blocks:
            interleaved.append(e[i])
    codewords = interleaved
    if len(codewords) != _total_codewords(version):
        raise RuntimeError("internal QR interleave length mismatch")

    size = 17 + 4 * version
    func = [[False] * size for _ in range(size)]
    modules = [[False] * size for _ in range(size)]
    _draw_function_patterns(version, size, func, modules)

    bit_idx = 0
    total_bits = len(codewords) * 8
    right = size - 1
    upward = True
    while right >= 1:
        if right == 6:
            right = 5
        for vert in range(size):
            y = (size - 1 - vert) if upward else vert
            for x in (right, right - 1):
                if not func[y][x]:
                    val = 0
                    if bit_idx < total_bits:
                        val = (codewords[bit_idx >> 3] >> (7 - (bit_idx & 7))) & 1
                        bit_idx += 1
                    modules[y][x] = bool(val)
        upward = not upward
        right -= 2

    best_mask = None
    best_score = None
    best_matrix = None
    for mask_id in range(8):
        cand = [row[:] for row in modules]
        cfunc = [row[:] for row in func]
        mask_fn = _MASKS[mask_id]
        for y in range(size):
            for x in range(size):
                if not cfunc[y][x] and mask_fn(y, x):
                    cand[y][x] = not cand[y][x]

        def set_mod(x, y, dark, _c=cand):
            _c[y][x] = bool(dark)

        _draw_format_into(mask_id, level_idx, size, cfunc, set_mod)
        s = _penalty(cand, size)
        if best_score is None or s < best_score:
            best_score = s
            best_mask = mask_id
            best_matrix = cand
    return best_matrix


def qr_svg(text, ecc="L", module_px=6, margin=4, dark="#1e1c1a", light="#ffffff"):
    """Render a scannable inline SVG QR code string."""
    m = qr_matrix(text, ecc=ecc)
    n = len(m)
    dim = (n + 2 * margin) * module_px
    parts = []
    for y, row in enumerate(m):
        x = 0
        while x < n:
            if row[x]:
                run = 1
                while x + run < n and row[x + run]:
                    run += 1
                parts.append("M%d,%dh%dv%dh-%dZ" % (
                    (x + margin) * module_px, (y + margin) * module_px,
                    run * module_px, module_px, run * module_px))
                x += run
            else:
                x += 1
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" '
        'width="%d" height="%d" role="img" aria-label="SAINT1 share QR code" '
        'shape-rendering="crispEdges">'
        '<rect width="%d" height="%d" fill="%s"/>'
        '<path d="%s" fill="%s"/></svg>'
        % (dim, dim, dim, dim, dim, dim, light, "".join(parts), dark)
    )


def qr_terminal(text, ecc="L", margin=2):
    """Render Unicode half-block rows for optional terminal display."""
    m = qr_matrix(text, ecc=ecc)
    n = len(m)
    full_n = n + 2 * margin
    grid = [[False] * full_n for _ in range(full_n)]
    for y in range(n):
        for x in range(n):
            grid[y + margin][x + margin] = m[y][x]
    lines = []
    for y in range(0, full_n, 2):
        row = []
        for x in range(full_n):
            top = grid[y][x]
            bot = grid[y + 1][x] if y + 1 < full_n else False
            row.append("\u2588" if (top and bot) else
                       ("\u2580" if top else ("\u2584" if bot else " ")))
        lines.append("".join(row))
    return "\n".join(lines)


def default_share_profile(local_hw=None):
    hw = local_hardware_summary(local_hw)
    ram_gib = max(4.0, _ram_gib_or(hw, 4.0))
    cap = max(4.0, min(32.0, math.floor(ram_gib * 0.65)))
    return {
        "engine": "llama.cpp",
        "context_length": 8192,
        "gpu_layers": 32,
        "cpu_layers": 8,
        "memory_cap_gib": cap,
        "load_mode": "mmap",
        "kv_cache_k": "f16",
        "kv_cache_v": "f16",
        "quant_label": "Q4_K_M",
        "ssd_streaming": False,
        "stock_only": True,
        "opt_in_flags": [],
    }


def build_profile_from_plan(plan):
    """Extract a strict allowlisted share profile from an Ascend plan dict."""
    plan = plan or {}
    base = default_share_profile({
        "vram_gib": ((plan.get("machine") or {}).get("vram_mb") or 16384) / 1024.0,
        "ram_gib": ((plan.get("machine") or {}).get("ram_mb") or 32768) / 1024.0,
    })
    eng = (plan.get("engine_pick") or {}).get("name")
    if eng in ENGINE_ALLOWLIST:
        base["engine"] = eng
    ssd = plan.get("ssd_moe") or {}
    af_top = (plan.get("autofit_summary") or {}).get("top") or {}
    ctxq = plan.get("context_quant") or {}
    stock = ctxq.get("stock_recommendation") or {}
    sp_split = ssd.get("split") or {}

    ctx = (ssd.get("context") if ssd.get("active") else None) or stock.get("context") \
        or af_top.get("context") or base["context_length"]
    try:
        base["context_length"] = max(512, min(131072, int(ctx)))
    except (TypeError, ValueError):
        pass
    model_info = plan.get("model_selected_info") or {}
    model_layers = None
    if (ssd.get("active") and isinstance(sp_split.get("n_layers"), int)
            and not isinstance(sp_split.get("n_layers"), bool) and sp_split["n_layers"] > 1):
        model_layers = int(sp_split["n_layers"])
    expert_gib = None
    nonexpert_gib = None
    dense_gguf = False
    model_path = model_info.get("path") or ssd.get("model_path")
    if model_path and isinstance(model_path, str) and model_path.lower().endswith(".gguf") and os.path.isfile(model_path):
        try:
            from . import autofit
            facts = autofit.model_facts_from_gguf(model_path)
            if not model_info.get("size_gib") and facts.get("file_bytes"):
                base["size_gib"] = max(0.1, min(4096.0, float(facts["file_bytes"]) / float(1 << 30)))
            layers = facts.get("layers") or []
            exp_bytes = sum(float(l.get("expert_bytes") or 0.0) for l in layers)
            kv_layers = (facts.get("kv") or {}).get("layers")
            real_layers = int(kv_layers) if isinstance(kv_layers, int) and not isinstance(kv_layers, bool) and kv_layers > 0 else None
            if exp_bytes > 0:
                model_layers = real_layers or (len(layers) if layers else model_layers)
                gib = float(1 << 30)
                expert_gib = round(exp_bytes / gib, 3)
                other_gib = float(facts.get("other_bytes") or 0.0) / gib
                host_gib = float(facts.get("host_table_bytes") or 0.0) / gib
                nonexpert_gib = round(max(0.0, other_gib - host_gib), 3)
            else:
                dense_gguf = True
                stock_layers = stock.get("n_layers")
                if real_layers:
                    model_layers = real_layers
                elif isinstance(stock_layers, int) and not isinstance(stock_layers, bool) and stock_layers > 1:
                    model_layers = int(stock_layers)
                elif len(layers) > 1:
                    model_layers = len(layers)
        except Exception:
            pass
    if not model_layers and isinstance(stock.get("n_layers"), int) and not stock.get("moe") and stock["n_layers"] > 1:
        model_layers = int(stock["n_layers"])
        dense_gguf = True

    gpu_n = af_top.get("n_gpu_layers") if af_top.get("n_gpu_layers") is not None else stock.get("gpu_layers")
    cpu_n = af_top.get("n_cpu_layers") if af_top.get("n_cpu_layers") is not None else stock.get("cpu_layers")
    if cpu_n is None and ssd.get("active") and sp_split.get("n_cpu_moe") is not None:
        cpu_n = sp_split["n_cpu_moe"]
    if dense_gguf:
        model_layers = int(model_layers) if model_layers else int(gpu_n or 36)
        base["gpu_layers"] = model_layers
        base["cpu_layers"] = 0
        base["model_layers"] = model_layers
        base["ssd_streaming"] = False
    else:
        cpu_val = max(0, int(cpu_n)) if cpu_n is not None else 0
        if sp_split.get("ngl") is not None and ssd.get("active"):
            ngl = int(sp_split["ngl"])
            if ngl >= 99 and model_layers:
                gpu_moe = sp_split.get("n_gpu_moe_layers")
                gpu_val = int(gpu_moe) if isinstance(gpu_moe, int) and gpu_moe >= 0 else (model_layers - cpu_val)
            else:
                gpu_val = ngl
            base["gpu_layers"] = max(0, min(model_layers or 1000, gpu_val))
        elif gpu_n is not None:
            base["gpu_layers"] = max(0, min(1000, int(gpu_n)))
        if cpu_n is not None:
            base["cpu_layers"] = max(0, min(model_layers or 1000, cpu_val))
        if model_layers:
            base["model_layers"] = int(model_layers)
            if base["gpu_layers"] > model_layers:
                base["gpu_layers"] = max(0, model_layers - min(base["cpu_layers"], model_layers))
            base["cpu_layers"] = min(base["cpu_layers"], int(model_layers))
    if expert_gib is not None and not dense_gguf:
        base["expert_gib"] = expert_gib
        base["nonexpert_gib"] = float(nonexpert_gib or 0.0)

    cap = (plan.get("memory_cap") or {}).get("cap_gib")
    if cap is not None:
        try:
            base["memory_cap_gib"] = max(1.0, min(1024.0, float(cap)))
        except (TypeError, ValueError):
            pass
    lm = af_top.get("load_mode") or ("mmap" if ssd.get("active") else "auto")
    base["load_mode"] = lm if lm in LOAD_MODES else ("mmap" if ssd.get("active") else "auto")
    kv = af_top.get("kv")
    if kv in KV_TYPES and not (ssd.get("active") and kv != "f16"):
        base["kv_cache_k"] = kv
        base["kv_cache_v"] = kv
    quant = ctxq.get("current_quant")
    if quant in QUANT_ALLOWLIST:
        base["quant_label"] = quant
    if not dense_gguf:
        base["ssd_streaming"] = bool(ssd.get("active"))
    if model_info.get("size_gib"):
        try:
            base["size_gib"] = max(0.1, min(4096.0, float(model_info["size_gib"])))
        except (TypeError, ValueError):
            pass
    return validate_profile(base)


def os_share_notes(sensor=None, technical=False):
    from . import oslayer
    if sensor is None:
        try:
            sensor = oslayer.detect()
        except Exception:
            sensor = {"os": "unknown", "features": {}}
    phrase = oslayer.detected_os_phrase(sensor)
    if not technical:
        os_name = sensor.get("os") if isinstance(sensor, dict) else "unknown"
        if os_name in ("linux", "windows", "macos"):
            return [phrase, "OS framing: Linux is live-verified; runnable macOS and Windows commands are built and unit-tested, with live GPU benchmarks post-release."]
        return [phrase]
    return [phrase] + list(oslayer.engine_notes(sensor))



DESCRIPTIVE_KEYS = frozenset({
    "model", "weights", "context", "context_length", "engine",
    "prefill_step", "draft", "block", "reuse",
    "peak_gb", "cold_ttft_s", "warm_ttft_s",
    "architecture", "workload", "decode_tps", "agreement",
})
DESCRIPTIVE_LABEL = "descriptive, not applied"


def _descriptive_text(value, field, max_len=80):
    if not isinstance(value, str) or not value.strip() or len(value) > max_len:
        raise ShareProfileError("%s must be a nonempty string up to %d characters" % (field, max_len))
    if any(ord(ch) < 32 for ch in value):
        raise ShareProfileError("%s contains unsupported characters" % field)
    if "/" in value or "\\" in value or ".." in value:
        raise ShareProfileError("%s must not contain a path" % field)
    return value.strip()


def _descriptive_number(value, field, minimum=0.0):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ShareProfileError("%s must be a number" % field)
    if value < minimum or value != value or value in (float("inf"), float("-inf")):
        raise ShareProfileError("%s must be a finite number >= %s" % (field, minimum))
    return float(value)


def validate_descriptive_profile(data):
    """Validate a descriptive build profile. It is not runnable settings."""
    if not isinstance(data, dict):
        raise ShareProfileError("descriptive profile must be a JSON object")
    unknown = sorted(str(k) for k in data.keys() if k not in DESCRIPTIVE_KEYS)
    if unknown:
        raise ShareProfileError("unknown descriptive key(s) rejected: %s" % ", ".join(unknown))
    engine = data.get("engine")
    if engine not in ENGINE_ALLOWLIST:
        raise ShareProfileError("engine must be one of: %s" % ", ".join(ALLOWED_ENGINES))
    context = data.get("context", data.get("context_length"))
    if not _is_int(context) or context < 512 or context > DESCRIPTIVE_CONTEXT_MAX:
        raise ShareProfileError("context must be an integer between 512 and %d" % DESCRIPTIVE_CONTEXT_MAX)
    clean = {
        "kind": "descriptive",
        "label": DESCRIPTIVE_LABEL,
        "engine": engine,
        "context": int(context),
    }
    if "model" in data:
        clean["model"] = _descriptive_text(data["model"], "model")
    if "weights" in data:
        clean["weights"] = _descriptive_text(data["weights"], "weights", max_len=32)
    for key in ("architecture", "workload"):
        if key in data:
            clean[key] = _descriptive_text(data[key], key, max_len=40)
    if "agreement" in data:
        clean["agreement"] = _descriptive_text(data["agreement"], "agreement", max_len=120)
    if "decode_tps" in data:
        clean["decode_tps"] = _descriptive_number(data["decode_tps"], "decode_tps", minimum=0.0)
    for key in ("prefill_step", "draft", "block", "reuse"):
        if key in data:
            value = data[key]
            if isinstance(value, bool) or not isinstance(value, (str, int, float)):
                raise ShareProfileError("%s must be a string or number" % key)
            if isinstance(value, str):
                clean[key] = _descriptive_text(value, key)
            else:
                clean[key] = value
    for key in ("peak_gb", "cold_ttft_s", "warm_ttft_s"):
        if key in data:
            clean[key] = _descriptive_number(data[key], key, minimum=0.0)
    return clean


def render_descriptive_profile(profile):
    lines = [
        "Descriptive build profile (%s)" % DESCRIPTIVE_LABEL,
        "Engine: %s" % profile["engine"],
        "Context: %d tokens" % profile["context"],
    ]
    if "model" in profile:
        lines.append("Model: %s" % profile["model"])
    if "weights" in profile:
        lines.append("Weights: %s" % profile["weights"])
    if "architecture" in profile:
        lines.append("Architecture: %s" % profile["architecture"])
    if "workload" in profile:
        lines.append("Workload: %s" % profile["workload"])
    for key, label in (
        ("prefill_step", "Prefill step"),
        ("draft", "Draft"),
        ("block", "Block"),
        ("reuse", "Reuse"),
    ):
        if key in profile:
            lines.append("%s: %s" % (label, profile[key]))
    if "cold_ttft_s" in profile:
        lines.append("Cold TTFT: %s s" % profile["cold_ttft_s"])
    if "warm_ttft_s" in profile:
        lines.append("Warm TTFT: %s s" % profile["warm_ttft_s"])
    if "peak_gb" in profile:
        lines.append("Peak memory: %s GB" % profile["peak_gb"])
    if "decode_tps" in profile:
        lines.append("Decode: %s tok/s" % profile["decode_tps"])
    if "agreement" in profile:
        lines.append("Agreement: %s" % profile["agreement"])
    lines.append("This profile is descriptive, not applied. Saint does not import it as runnable settings.")
    return "\n".join(lines)


def descriptive_card_profile(profile):
    """Build the PNG card profile for a validated descriptive profile."""
    card_profile = {
        "engine": profile["engine"],
        "context_length": profile["context"],
        "quant_label": profile.get("weights") or "",
        "gpu_layers": 0,
        "load_mode": "descriptive",
        "kv_cache_k": "f16",
        "kv_cache_v": "f16",
        "stock_only": True,
        "opt_in_flags": [],
        "cpu_layers": 0,
        "descriptive": True,
    }
    for key in ("model", "prefill_step", "draft", "block", "reuse", "peak_gb",
                "cold_ttft_s", "warm_ttft_s", "architecture", "workload",
                "decode_tps", "agreement"):
        if key in profile:
            card_profile[key] = profile[key]
    return card_profile



def cmd_share(args, out=None, err=None, local_hw=None, sensor=None):
    """CLI handler for `saint share`: build a SAINT1 code from Ascend or flags."""
    out = out if out is not None else sys.stdout
    err = err if err is not None else sys.stderr
    technical = bool(getattr(args, "technical", False))
    sensor_os = (sensor or {}).get("os") if isinstance(sensor, dict) else None

    descriptive_path = getattr(args, "descriptive", None)
    if descriptive_path:
        try:
            with open(descriptive_path, encoding="utf-8") as source:
                raw = json.load(source)
            profile = validate_descriptive_profile(raw)
        except (OSError, ValueError, ShareProfileError) as exc:
            print("error: %s" % exc, file=err)
            return 2
        text = render_descriptive_profile(profile)
        if getattr(args, "json", False):
            print(json.dumps(profile, indent=2, sort_keys=True), file=out)
        else:
            print(text, file=out)
        card_requested = (bool(getattr(args, "card", False)) or getattr(args, "card_out", None) is not None
                          or getattr(args, "card_title", None) is not None)
        if card_requested:
            from . import share_card
            card_profile = descriptive_card_profile(profile)
            try:
                png = share_card.render_share_card_png(
                    "descriptive, not applied", card_profile, [], False,
                    card_title=getattr(args, "card_title", None) or "Descriptive, not applied")
                written = share_card.write_share_card(getattr(args, "card_out", None), png)
            except Exception as exc:
                print("error: could not write descriptive card: %s" % exc, file=err)
                return 2
            print("Descriptive card written: %s" % written, file=out)
        return 0

    if not getattr(args, "no_plan", False):
        try:
            from . import ascend
            import types
            ns = types.SimpleNamespace(
                model=getattr(args, "model", None),
                dirs=getattr(args, "dirs", None),
                goal=None, big_moe=False, context=getattr(args, "context", None),
                spec_type="ngram", shared_prefix_tokens=512,
                is_reasoning_model=False, budget_tokens=None, n_cpu_moe=False,
            )
            plan = ascend.run_ascend(ns, progress=False)
            prof = build_profile_from_plan(plan)
        except Exception:
            prof = default_share_profile(local_hw)
    else:
        prof = default_share_profile(local_hw)

    overrides = {}
    for attr, key in (("context", "context_length"), ("gpu_layers", "gpu_layers"),
                      ("cpu_layers", "cpu_layers"), ("engine", "engine"),
                      ("quant_label", "quant_label"), ("load_mode", "load_mode")):
        val = getattr(args, attr, None)
        if val is not None:
            overrides[key] = val
    cap_arg = getattr(args, "memory_cap_gib", None)
    if cap_arg is not None:
        overrides["memory_cap_gib"] = cap_arg
    kv_arg = getattr(args, "kv_type", None)
    if kv_arg is not None:
        overrides["kv_cache_k"] = kv_arg
        overrides["kv_cache_v"] = kv_arg
    opt_ins = list(getattr(args, "opt_in", None) or [])
    if opt_ins:
        overrides["opt_in_flags"] = opt_ins
    prof.update(overrides)
    intrinsic_co = (prof["kv_cache_k"] != "f16" or prof["kv_cache_v"] != "f16"
                    or any(k in CHANGES_OUTPUT_OPT_IN for k in prof["opt_in_flags"]))
    prof["stock_only"] = not intrinsic_co

    include_hw = bool(getattr(args, "include_hardware", False))
    try:
        code = encode_profile(prof, include_hardware_specs=include_hw)
        decoded = decode_profile(code)
    except ShareProfileError as exc:
        print("error: %s" % exc, file=err)
        print("\n".join(os_share_notes(sensor, technical=technical)), file=err)
        return 2

    # card_out existence check
    card_out = getattr(args, "card_out", None)
    if card_out is not None and not os.path.isdir(card_out) and os.path.exists(card_out):
        print("error: share card path already exists, not overwriting: %s" % card_out, file=err)
        return 2

    qr_note = None
    try:
        svg = qr_svg(code, ecc="L")
    except ValueError as exc:
        svg = None
        qr_note = "QR omitted: %s. Copy the SAINT1 code text above or below instead." % exc
    changes_output = profile_changes_output(decoded)
    notes = os_share_notes(sensor, technical=technical)

    card_path = None
    card_requested = (bool(getattr(args, "card", False)) or getattr(args, "card_out", None) is not None
                      or getattr(args, "card_title", None) is not None)
    if card_requested:
        from . import share_card
        try:
            if card_out is not None:
                if os.path.isdir(card_out):
                    card_path = share_card.default_card_path(card_out)
                else:
                    card_path = card_out
            else:
                card_path = share_card.default_card_path(".")
            png_bytes = share_card.render_share_card_png(code, decoded, profile_to_flags(decoded), changes_output, include_hardware=include_hw, card_title=getattr(args, "card_title", None))
            share_card.write_share_card(card_path, png_bytes)
        except OSError as exc:
            print("error: could not write share card PNG: %s" % exc, file=err)
            return 2
        card_path = os.path.abspath(card_path)

    if getattr(args, "json", False):
        payload = {
            "ok": True,
            "code": code,
            "profile": decoded,
            "flags": profile_to_flags(decoded),
            "qr_svg": svg,
            "changes_output": changes_output,
            "include_hardware_specs": include_hw,
            "os_notes": notes,
            "os_phrase": notes[0] if notes else "",
            "privacy_note": ("Hardware summary included by explicit opt-in; no paths, usernames or hostnames."
                             if include_hw else "No hardware specs, file paths, usernames or hostnames included."),
        }
        if qr_note:
            payload["qr_note"] = qr_note
        if card_path:
            payload["card_png"] = card_path
        print(json.dumps(payload, indent=2, sort_keys=True), file=out)
        return 0

    lines = [
        "Saint offline setup share (SAINT1) - zero network, share by copy or QR:",
        code,
        "Stock / output label: %s" % (
            "changes output (opt-in settings present)" if changes_output
            else ("stock weights and f16 KV (CPU MoE placement can change greedy output)"
                  if has_cpu_moe_split(decoded) else "stock weights and f16 KV")),
        "Exact flags (import view): %s" % " ".join(profile_to_flags(decoded)),
        "Privacy: %s" % ("PC hardware summary included by explicit opt-in (never paths, usernames or hostnames)." if include_hw else "Privacy-first: no PC hardware specs, file paths, usernames or hostnames included."),
        "Import on another machine: saint import %s" % code,
        "Why it helps: packs one allowlisted build recipe into a checksummed code you can copy or scan offline.",
        "Pros: zero network, no PC hardware specs by default, and strict allowlisted flags on import.",
        "Cons: recipient hardware can differ, so review the Safe Auto-Adapted flags after import; estimates are not measured speed.",
        "Nothing was applied, launched or written by this command.",
    ]
    if card_path:
        lines = [ln for ln in lines if ln != "Nothing was applied, launched or written by this command."]
        lines.append("Nothing was applied or launched. Only the share card PNG was written.")
    if qr_note:
        lines.append(qr_note)
    elif getattr(args, "qr", False):
        lines.append("Terminal QR (scan with a phone or camera):")
        lines.append(qr_terminal(code, ecc="L"))
    if card_path:
        lines.append("Share card PNG (copy and paste this image to social media): %s" % card_path)
    lines.extend(notes)
    print("\n".join(lines), file=out)
    return 0


def cmd_import(args, out=None, err=None, local_hw=None, sensor=None):
    """CLI handler for `saint import <code_or_file>`: inspect only, never applies."""
    out = out if out is not None else sys.stdout
    err = err if err is not None else sys.stderr
    technical = bool(getattr(args, "technical", False))
    target = getattr(args, "code", None)
    if target is None:
        target = getattr(args, "code_or_file", None)
    if target is None and getattr(args, "file", None):
        target = args.file
    if not target or not isinstance(target, str):
        print("error: provide a SAINT1-... code or a file containing one", file=err)
        print("\n".join(os_share_notes(sensor, technical=technical)), file=err)
        return 2

    text = target.strip()
    code = text
    if not text.startswith(PREFIX):
        if "\n" in text or len(text) > MAX_CODE_LEN:
            code = ""
            m = re.search(r"SAINT1-[A-Za-z0-9_-]+-[0-9a-f]{8}", text)
            if m:
                code = m.group(0)
        elif os.path.isfile(text):
            try:
                with open(text, "r", encoding="utf-8") as fh:
                    content = fh.read(MAX_CODE_LEN * 4)
            except OSError as exc:
                print("error: could not read code file: %s" % exc, file=err)
                return 2
            m = re.search(r"SAINT1-[A-Za-z0-9_-]+-[0-9a-f]{8}", content)
            code = m.group(0) if m else content.strip()
        if not code:
            m = re.search(r"SAINT1-[A-Za-z0-9_-]+-[0-9a-f]{8}", text)
            code = m.group(0) if m else text

    try:
        report = inspect_profile(code, local_hw=local_hw)
    except ShareProfileError as exc:
        msg = "Import rejected (nothing applied or launched): %s" % exc
        if getattr(args, "json", False):
            print(json.dumps({"ok": False, "error": str(exc), "applied": False, "launched": False,
                              "os_notes": os_share_notes(sensor, technical=technical)}, indent=2), file=out)
        else:
            print("error: %s" % msg, file=err)
            print("\n".join(os_share_notes(sensor, technical=technical)), file=err)
        return 2

    report["code"] = code.strip()
    try:
        report["qr_svg"] = qr_svg(code.strip(), ecc="L")
    except ValueError as exc:
        report["qr_svg"] = None
        report["qr_note"] = "QR omitted: %s. Copy the SAINT1 code text instead." % exc
    report["os_notes"] = os_share_notes(sensor, technical=technical)
    if getattr(args, "json", False):
        report["os_phrase"] = report["os_notes"][0] if report["os_notes"] else ""
        print(json.dumps(report, indent=2, sort_keys=True), file=out)
        return 0

    lines = [
        report["plain_text"],
        "Imported Build vs Safe for Your Machine was computed against this machine's detected VRAM (%.1f GiB), RAM (%s) and OS (%s)."
        % (report["local_hardware"]["vram_gib"],
           ("unknown" if report["local_hardware"]["ram_gib"] == "unknown" else "%.1f GiB" % float(report["local_hardware"]["ram_gib"])),
           report["local_hardware"]["os_name"]),
        "Safe Auto-Adapted flags: %s" % " ".join(report["safe_flags"]),
        "Why it helps: inspects the shared flags and adapts them to local VRAM, RAM and OS limits before anything could run.",
        "Never auto-applied or auto-launched: importing only inspects and compares. To run anything, review the safe command and start it yourself with explicit confirmation%s."
        % (" plus separate confirmation for changes output" if report["changes_output"] else ""),
    ]
    if getattr(args, "qr", False) and report.get("qr_svg"):
        lines.append(qr_terminal(code.strip(), ecc="L"))
    lines.extend(report["os_notes"])
    print("\n".join(lines), file=out)
    return 0


encode = encode_profile
decode = decode_profile
generate_qr_matrix = qr_matrix
generate_qr_svg = qr_svg
