"""Auto-fit planner (P31-4): make a model bigger than VRAM fit and run it fast.

Jin's words: "our tool needs to find ways to make it work and maximize."
When a MoE GGUF is bigger than the GPU (and maybe bigger than the RAM Saint
may use), this module plans the expert-layer split instead of giving up:
which expert layers sit on the GPU (--n-cpu-moe N, or -ot patterns naming
the CPU layers), the KV cache type, the context size, the load mode and the
batch size. It estimates the VRAM and RAM each candidate needs, drops what
does not fit, ranks the rest with cost_model.py, and (through an injectable
runner) confirms the top few with a short measured check. Plain words
throughout; every speed is labeled verified (measured) or estimated (with
its basis).

Calibration is from the verified Laplace run folder
p31d-inkling-fit-20261214-033040 (Dec 14, Inkling-2-Mini IQ4_NL, a looped
MoE, llama.cpp b12977, MemoryMax=14G): the compute-buffer and slack figures
below are the values that make every placement row in that folder come out
fit / does-not-fit correctly, including the "-c 4096 -ot 22-23 q8_0" row,
which failed to create its context over the VRAM limit. They are labeled
estimated wherever they are used.

Pure and injectable: nothing here starts an engine, opens a model file for
writing, or changes a setting. The measured check runs only through the
injectable runner, and callers gate it behind an explicit approval.

Delete-nothing rule (verbatim): "nothing under the project directories
and nothing derived from measurements is ever deleted, and self-created
scratch is not deleted either. Leave it in place and let /tmp reap itself
on reboot. The rule stays absolute with zero cleanup actions."
"""
import os
import re

from saint_observer import cost_model, loop_plan, memory_cap
from saint_observer import context_quant as _context_quant

MIB = float(1 << 20)
GIB = float(1 << 30)

CHANGES_OUTPUT = "changes output"

# KV cache types and their size factor versus f16 (34 bytes per 32 values
# for q8_0, about 18 for q4_0, versus 64 for f16). q8_0 and q4_0 quantize
# the cache, so they change output and are labeled.
KV_TYPES = ("f16", "q8_0", "q4_0")
KV_FACTOR = {"f16": 1.0, "q8_0": 0.53, "q4_0": 0.35}
KV_LABEL = {"f16": None, "q8_0": CHANGES_OUTPUT, "q4_0": CHANGES_OUTPUT}

LOAD_MODES = ("mmap", "dio", "none")

# Calibrated on the p31d-inkling-fit-20261214-033040 rows (labeled
# estimated wherever used): the compute buffer at the default batch, the
# extra at -b/-ub 2048 (the measured row ran about 550 MiB hotter), and
# the slack llama.cpp needs under the VRAM total for the context to
# create. With these values every measured placement classifies right.
COMPUTE_BUFFER_MIB = 1300.0
BATCH2048_EXTRA_MIB = 550.0
VRAM_SLACK_MIB = 330.0

# qwen4-class models (architecture qwen4exp), calibrated on the measured
# RTX 5060 Ti loads (16 GB card, llama.cpp b12977): --n-cpu-moe 22 at -c
# 8192 used 11946 MiB of VRAM and --n-cpu-moe 32 at -c 8192 used 7362
# MiB. After the GPU expert weights, KV cache and the compute buffer,
# those measurements imply a per-token context overhead of about 0.31
# MiB (the loaded buffers and context allocations that scale with context;
# both rows imply about 2570 MiB at 8192 tokens), which is labeled
# estimated. It applies to qwen4-class models only; the p31d
# calibration for other architectures is unchanged.
QWEN4_CONTEXT_OVERHEAD_MIB_PER_TOKEN = 0.31
# A safety margin for VRAM already used by the display or other processes.
# It is an estimate, labeled wherever used, and is added to the corrected
# VRAM estimate for qwen4-class placements.
SAFETY_MARGIN_MIB = 1024.0
# Measured on the RTX 5060 Ti (16 GB, llama.cpp b12977): --n-cpu-moe 9-13
# at -c 8192 all failed to load (GPU out of memory) and 14 loaded. This is
# a sanity check, not a deciding rule: it scales with the supplied VRAM
# (14 on a 16 GB card) and the corrected VRAM estimate decides the
# recommendation.
QWEN4_MEASURED_SAFE_MIN_CPU_MOE_16GB = 14
QWEN4_MEASURED_CARD_MIB = 16384.0

def _qwen4_measured_safe_min(vram_total_mib):
    try:
        vram = float(vram_total_mib)
    except (TypeError, ValueError):
        return QWEN4_MEASURED_SAFE_MIN_CPU_MOE_16GB
    if not vram > 0:
        return QWEN4_MEASURED_SAFE_MIN_CPU_MOE_16GB
    return max(1, int(round(QWEN4_MEASURED_SAFE_MIN_CPU_MOE_16GB
                           * QWEN4_MEASURED_CARD_MIB / vram)))

def _context_overhead_mib(facts, context):
    arch = str(facts.get("architecture") or "").lower()
    if arch.startswith("qwen4") or "qwen4" in arch:
        return QWEN4_CONTEXT_OVERHEAD_MIB_PER_TOKEN * float(context)
    return 0.0

# RAM estimates, calibrated the same way: mmap and none cost the CPU
# expert bytes plus a base (page cache and the loader's working set);
# dio measured about half the RAM of mmap at the same speed.
RAM_BASE_MMAP_GIB = 8.0
RAM_BASE_DIO_GIB = 4.5
DIO_CPU_FACTOR = 0.5

# mmap streaming: qwen4-class MoE models keep CPU expert weights in host
# RAM and read them through mmap (--n-cpu-moe / expert offload). llama.cpp
# maps the file, so CPU experts that do not fit the page cache are read
# back from disk when a token needs them; the layout still runs, only
# slower. Saint counts such a layout as a streamed fit when the memory
# setting still covers the calibrated mmap base. Input embedding tables
# (token_embd only when it is not the output head, and per_layer_token_embd)
# stay in host memory in llama.cpp and only the rows of the current tokens
# are read, so the streamed check keeps them out of the VRAM and per-token
# estimates.
STREAM_MIN_CAP_GIB = RAM_BASE_MMAP_GIB
# The smallest page-cache share of the CPU experts a streamed fit may have:
# the measured qwen4 layout ran with about 2 of its 10 GiB of CPU experts
# cached (10 GiB cap minus the 8 GiB base), so 0.2 is backed by a real run;
# smaller shares are not claimed.
STREAM_MIN_CACHE_SHARE = 0.2
HOST_TABLE_NAMES = ("per_layer_token_embd.weight", "token_embd.weight")
STREAM_NOTE = ("streamed fit: the CPU experts are read from disk through "
               "mmap and the page cache, so speed depends on the disk and "
               "drops while the cache is cold or memory is tight; same "
               "weights either way, but identity is not assumed and must be "
               "measured with the output md5 check")

# Fallback bandwidths in bytes per second when the caller has none
# (spec-sheet class figures, labeled as such). Callers should pass
# measured values when they have them.
DEFAULT_GPU_BW = 448.0 * 1e9        # GDDR7 spec class (RTX 5060 Ti)
DEFAULT_RAM_BW = 55.3 * 1e9         # measured on Laplace (p30 run H-hardware)
DEFAULT_DISK_BW = 7.0 * 1e9         # NVMe class

DEFAULT_CONTEXT = 8192
CONTEXT_CHOICES = (4096, 8192)

CALIBRATION_NOTE = ("estimated (calibrated from the verified p31d run "
                    "p31d-inkling-fit-20261214-033040)")
SPEED_BASIS_ESTIMATED = ("estimated (cost model, not measured on this "
                         "machine)")
SPEED_BASIS_MEASURED = "verified (short measured check)"

# Measured records: speed-bar results carry a measured decode speed for
# the qwen4 model. A record is used only when the model being planned
# matches the recorded model file and the machine is the recorded machine
# (or cannot be told apart, in which case the machine is named). The
# lookup reads a robust place (a package data directory, an explicit path
# via SAINT_SPEED_BAR_RESULT, and the repo root). No record means no
# measured figure is printed; a cost-model estimate is never shown for a
# MoE offload plan with no record.
SPEED_BAR_RESULT_GLOB = "SPEED-BAR-RESULT-*.md"
NO_MEASURED_SPEED = "no measured speed for this machine yet"
SSD_MOE_SPEED_LABEL = (
    "SSD-bound (unmeasured; warm-cache upper bound only, real SSD spill "
    "decode is much lower until benchmarked)")


def _repo_root():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "..", "..")


def _record_dirs(repo_root=None):
    dirs = []
    explicit = os.environ.get("SAINT_SPEED_BAR_RESULT")
    if explicit:
        explicit = os.path.expanduser(explicit)
        if os.path.isfile(explicit):
            dirs.append(os.path.dirname(explicit))
        elif os.path.isdir(explicit):
            dirs.append(explicit)
    package_data = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "data")
    dirs.append(package_data)
    dirs.append(repo_root or _repo_root())
    return dirs


def _parse_record(path):
    """The measured record at path, as a dict or None. Reads the record
    for a bar flags row; the machine is not named in speed-bar records,
    so machine is None (cannot be told apart)."""
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return None
    match = re.search(
        r"\|\s*bar flags.*?\|\s*\d+\s*\|\s*([0-9]+(?:\.[0-9]+)?)",
        text)
    if not match:
        return None
    setup = re.search(r"\|\s*bar flags[^|]*\|", text)
    setup_detail = None
    if setup:
        m = re.search(r"bar flags\s*([^|]+)", setup.group(0))
        setup_detail = m.group(1).strip() if m else None
    model_match = re.search(r"(Qwen4[\w.-]*\s*Q4_K_M)", text, re.IGNORECASE)
    return {
        "decode_tps": float(match.group(1)),
        "source": path,
        "model": (model_match.group(1).strip().lower() if model_match
                  else None),
        "setup": setup_detail,
        "detail": ("bar flags (%s), median of 5 runs" % (setup_detail or "bar flags")),
        "machine": None,
    }


def measured_decode_speed(repo_root=None, model=None, machine=None):
    """The measured decode speed from the SPEED-BAR-RESULT records, as a
    dict {decode_tps, source, detail, model, setup, machine} or None when
    no record exists.

    The record is only used when the model being planned matches the
    recorded model file, and the machine is the recorded machine (or
    cannot be told apart, in which case the record's machine is named).
    """
    name = str((model.get("name") if isinstance(model, dict) else model) or "")
    base = os.path.basename(name).lower()
    dirs = _record_dirs(repo_root)
    for d in dirs:
        try:
            names = os.listdir(d)
        except OSError:
            continue
        for name_f in sorted(names):
            if not (name_f.startswith("SPEED-BAR-RESULT-")
                    and name_f.endswith(".md")):
                continue
            path = os.path.join(d, name_f)
            parsed = _parse_record(path)
            if not parsed:
                continue
            recorded = parsed["model"]
            if recorded:
                if "qwen4" not in recorded.lower() or "q4_k_m" not in recorded.lower():
                    continue
                if "qwen4" not in base or "q4_k_m" not in base:
                    continue
            else:
                if "qwen4" not in base:
                    continue
            if machine is not None and parsed["machine"] is not None:
                if machine.lower() not in parsed["machine"].lower():
                    continue
            return parsed
    return None



LAY_AUTOFIT = {
    "what": ("A planner for models too big for the GPU: it splits the "
             "expert layers between the GPU and the CPU, picks the KV "
             "cache type, context, load mode and batch size, and says "
             "what fits and how fast it should be."),
    "pros": ("A model that got a flat 'too big' before now gets a "
             "launch plan: on Laplace the looped Inkling-2-Mini went "
             "from about 6 to about 50 tok/s on a 16 GB card (verified "
             "Dec 14)."),
    "cons": ("The speed is a cost-model estimate until Saint measures "
             "it on your machine; the q8_0 and q4_0 KV options change "
             "output and are labeled."),
    "who": ("Anyone whose model is bigger than the graphics card, or "
            "bigger than the RAM Saint may use, and wants it to run "
            "anyway."),
}

LAY_DENSE_AUTOFIT = {
    "what": ("Advice for an oversized dense model: try a smaller quant, "
             "CPU layers with llama.cpp -ngl, or a smaller context."),
    "pros": ("Uses dense-model options without applying MoE placement "
             "or speed estimates."),
    "cons": ("Advice only; Saint does not check whether a smaller quant "
             "file exists or estimate fit or speed."),
    "who": ("Anyone considering a dense model that is too large for the "
            "current fit check."),
}


# ---------------------------------------------------------------------------
# Model facts
# ---------------------------------------------------------------------------

def _kv_facts(metadata):
    """KV shape from GGUF metadata: layers, kv heads, head dim. Any
    missing piece comes back as None (the caller says it is unknown)."""
    layers = loop_plan.block_count(metadata)
    kv_heads = head_dim = None
    for key, value in metadata.items():
        low = str(key).lower()
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        if low.endswith(".attention.head_count_kv"):
            kv_heads = int(value)
        elif low.endswith(".attention.head_count") and kv_heads is None:
            kv_heads = int(value)
        elif low.endswith(".attention.key_length"):
            head_dim = int(value)
        elif low.endswith(".attention.head_dim") and head_dim is None:
            head_dim = int(value)
    if kv_heads is None:
        kv_heads = 4            # a plain GQA default, labeled a guess
    if head_dim is None:
        head_dim = 128
    return {"layers": layers, "kv_heads": kv_heads, "head_dim": head_dim,
            "guessed": layers is None}


def _active_share(meta):
    """The routed-expert share read per token, expert_used_count /
    expert_count from the GGUF header (qwen4: 8 of 256), or None when the
    header does not say."""
    used = count = None
    for key, value in (meta or {}).items():
        if not isinstance(key, str):
            continue
        if key.endswith(".expert_used_count"):
            used = value
        elif key.endswith(".expert_count"):
            count = value
    try:
        used, count = int(used), int(count)
    except (TypeError, ValueError):
        return None
    if used <= 0 or count <= 0 or used > count:
        return None
    return float(used) / float(count)


def model_facts_from_gguf(path, parse=None):
    """The facts the planner needs from a GGUF file, read-only.

    Only the header and the tensor-info block are read (gguf_bytes,
    injectable via parse). Returns a facts dict: name, file_bytes,
    other_bytes (non-expert weights), layers (per physical layer expert
    bytes and loop passes), loop info, and the KV shape. Dense models get
    a marker layer so callers can provide advice without using the MoE
    placement planner.
    """
    from saint_observer import gguf_bytes
    parse = parse or gguf_bytes.parse_gguf
    info = parse(path)
    meta = info["metadata"]
    loop = gguf_bytes.detect_looped(meta)
    ranges = gguf_bytes.tensor_ranges(info)
    per_layer = {}
    other_ranges = []
    host_tables = []
    names = set(r[0] for r in ranges)
    for name, kind, start, end in ranges:
        idx = loop_plan.layer_index(name)
        if kind == "expert" and idx is not None:
            per_layer.setdefault(idx, []).append((start, end))
            continue
        if name in HOST_TABLE_NAMES:
            # token_embd doubles as the output head when there is no
            # output.weight, and then it sits on the GPU.
            if name == "token_embd.weight" and "output.weight" not in names:
                other_ranges.append((start, end))
                continue
            host_tables.append((start, end))
            continue
        other_ranges.append((start, end))
    if not per_layer:
        # Dense model: no expert tensors. The marker lets plan() select
        # dense-specific advice rather than applying MoE placements.
        return {
            "name": os.path.basename(str(path)),
            "path": str(path),
            "architecture": str(meta.get("general.architecture") or ""),
            "file_bytes": info["file_size"],
            "other_bytes": gguf_bytes._merge_ranges(other_ranges),
            "host_table_bytes": gguf_bytes._merge_ranges(host_tables),
            "active_share": _active_share(meta),
            "layers": [{"index": 0, "expert_bytes": 0, "passes": 1}],
            "looped": bool(loop["looped"]),
            "loop": {"start": loop["start"], "end": loop["end"],
                     "count": loop["count"]},
            "kv": _kv_facts(meta),
            "file_type": meta.get("general.file_type"),
            "quant_label": gguf_bytes.quant_for_file(str(path), parse=parse),
        }
    expert_layers = dict((idx, gguf_bytes._merge_ranges(rs))
                         for idx, rs in per_layer.items())
    n_phys = max(expert_layers) + 1
    passes = dict((i, 1) for i in range(n_phys))
    if loop["looped"] and isinstance(loop["start"], int) and \
            isinstance(loop["end"], int) and isinstance(loop["count"], int):
        for i in range(loop["start"], min(loop["end"], n_phys)):
            passes[i] = loop["count"]
    layers = [{"index": i,
               "expert_bytes": expert_layers.get(i, 0),
               "passes": passes[i]} for i in range(n_phys)]
    return {
        "name": os.path.basename(str(path)),
        "path": str(path),
        "architecture": str(meta.get("general.architecture") or ""),
        "file_bytes": info["file_size"],
        "other_bytes": gguf_bytes._merge_ranges(other_ranges),
        "host_table_bytes": gguf_bytes._merge_ranges(host_tables),
        "active_share": _active_share(meta),
        "layers": layers,
        "looped": bool(loop["looped"]),
        "loop": {"start": loop["start"], "end": loop["end"],
                 "count": loop["count"]},
        "kv": _kv_facts(meta),
        "file_type": meta.get("general.file_type"),
        "quant_label": gguf_bytes.quant_for_file(str(path), parse=parse),
    }


def _check_facts(facts):
    if not isinstance(facts, dict):
        raise ValueError("facts must be a dict, got %r" % (facts,))
    layers = facts.get("layers")
    if not isinstance(layers, list) or not layers:
        raise ValueError("facts need a non-empty 'layers' list")
    seen = set()
    for l in layers:
        idx = l.get("index")
        b = l.get("expert_bytes")
        p = l.get("passes", 1)
        if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0:
            raise ValueError("layer index must be a non-negative int, "
                             "got %r" % (idx,))
        if idx in seen:
            raise ValueError("duplicate layer index %r" % (idx,))
        seen.add(idx)
        if not isinstance(b, (int, float)) or isinstance(b, bool) or b < 0:
            raise ValueError("layer expert_bytes must be a non-negative "
                             "number, got %r" % (b,))
        if not isinstance(p, int) or isinstance(p, bool) or p < 1:
            raise ValueError("layer passes must be a positive int, got "
                             "%r" % (p,))
    other = facts.get("other_bytes")
    if not isinstance(other, (int, float)) or isinstance(other, bool) \
            or other < 0:
        raise ValueError("facts need other_bytes as a non-negative "
                         "number, got %r" % (other,))
    host = facts.get("host_table_bytes")
    if host is not None:
        if not isinstance(host, (int, float)) or isinstance(host, bool) \
            or host < 0:
            raise ValueError("facts need host_table_bytes as a "
                             "non-negative number, got %r" % (host,))
    share = facts.get("active_share")
    if share is not None:
        if not isinstance(share, (int, float)) or isinstance(share, bool) \
            or not 0.0 < float(share) <= 1.0:
            raise ValueError("facts need active_share in (0, 1], got %r"
                             % (share,))


# ---------------------------------------------------------------------------
# Size estimates (calibrated, labeled estimated)
# ---------------------------------------------------------------------------

def kv_mib(facts, kv_type, context):
    """The KV cache estimate in MiB for a context and type.

    2 (K and V) x layers x kv heads x head dim x context x bytes, with the
    f16 figure at 2 bytes per value and the type factor on top. The KV is
    per physical layer (the loop multiplier does not multiply cache
    slots)."""
    kv = facts.get("kv") or {}
    layers = kv.get("layers")
    if layers is None:
        layers = len(facts["layers"])
    heads = kv.get("kv_heads") or 4
    dim = kv.get("head_dim") or 128
    if kv_type not in KV_FACTOR:
        raise ValueError("unknown KV cache type %r (known: %s)"
                         % (kv_type, ", ".join(KV_TYPES)))
    if not isinstance(context, int) or isinstance(context, bool) \
            or context < 1:
        raise ValueError("context must be a positive int, got %r"
                         % (context,))
    f16_bytes = 2.0 * layers * heads * dim * context * 2.0
    return f16_bytes * KV_FACTOR[kv_type] / MIB


def vram_need_mib(facts, gpu_expert_bytes, kv_type, context, batch=None):
    """The estimated VRAM a candidate needs in MiB: the non-expert
    weights (always on the GPU), the GPU expert layers, the KV cache and
    the calibrated compute buffer (extra at batch 2048)."""
    base = (float(facts["other_bytes"]) + float(gpu_expert_bytes)) / MIB
    buf = COMPUTE_BUFFER_MIB + _context_overhead_mib(facts, context)
    if batch == 2048:
        buf += BATCH2048_EXTRA_MIB
    if _context_overhead_mib(facts, context) > 0:
        # qwen4-class models: a safety margin for the VRAM already used by
        # the display or other processes.
        buf += SAFETY_MARGIN_MIB
    return base + kv_mib(facts, kv_type, context) + buf


def ram_need_gib(facts, cpu_expert_bytes, load_mode):
    """The estimated RAM a candidate needs in GiB: the CPU expert bytes
    plus the calibrated base for the load mode (dio halves the CPU
    share)."""
    cpu_gib = float(cpu_expert_bytes) / GIB
    if load_mode == "dio":
        return RAM_BASE_DIO_GIB + DIO_CPU_FACTOR * cpu_gib
    return RAM_BASE_MMAP_GIB + cpu_gib


# ---------------------------------------------------------------------------
# Candidates and the fit check
# ---------------------------------------------------------------------------

def _layer_bytes(facts):
    return dict((l["index"], float(l["expert_bytes"]))
                for l in facts["layers"])


def _passes(facts):
    return dict((l["index"], int(l.get("passes", 1)))
                for l in facts["layers"])


def _is_dense_facts(facts):
    layers = facts.get("layers") or []
    return (len(layers) == 1
            and layers[0].get("expert_bytes", 0) == 0)


def _dense_advice():
    return [
        "Try a smaller quant for this model. This is advice only; Saint "
        "has not checked whether a matching file exists.",
        "For llama.cpp, use -ngl N to choose how many layers go on the "
        "GPU; the remaining dense layers run on the CPU. For full dense "
        "offload use -ngl 99: llama.cpp counts the output layer in -ngl, "
        "so -ngl equal to block_count leaves the output layer on CPU. "
        "--n-cpu-moe is for MoE models, not dense offload.",
        "Reduce context with -c N to reduce KV-cache memory.",
    ]


def _ncmoe_specs(facts):
    """One placement spec per --n-cpu-moe value (the first N layers on
    the CPU)."""
    n = len(facts["layers"])
    for cpu_n in range(0, n + 1):
        yield {"style": "--n-cpu-moe",
               "cpu_layers": list(range(cpu_n)),
               "n_cpu_moe": cpu_n}


def _ot_specs(facts, budgets_bytes):
    """Whole-layer -ot placements from loop_plan.residency_plan at the
    given expert-byte budgets, when the resident set is not a contiguous
    suffix (those are already covered by --n-cpu-moe)."""
    layers = [{"index": l["index"], "bytes": float(l["expert_bytes"]),
               "passes": int(l.get("passes", 1))} for l in facts["layers"]]
    seen = set()
    for budget in budgets_bytes:
        if budget <= 0:
            continue
        try:
            plan = loop_plan.residency_plan(layers, budget)
        except ValueError:
            continue
        cpu = tuple(plan["cpu_indices"])
        if not cpu or cpu in seen:
            continue
        seen.add(cpu)
        n_phys = len(facts["layers"])
        if list(range(n_phys - len(cpu), n_phys)) == list(cpu):
            continue            # a contiguous suffix: --n-cpu-moe covers it
        yield {"style": "-ot", "cpu_layers": list(cpu), "n_cpu_moe": None}


def candidate_argv(spec):
    """The placement flags of a candidate spec, as a list."""
    kv = spec["kv"]
    out = []
    if spec.get("style") == "--n-cpu-moe":
        out += ["--n-cpu-moe", str(spec["n_cpu_moe"])]
    else:
        pats = ",".join(r"blk\.%d\.ffn_.*_exps=CPU" % i
                        for i in spec["cpu_layers"])
        out += ["-ot", pats]
    if kv != "f16":
        out += ["-ctk", kv, "-ctv", kv]
    out += ["-c", str(spec["context"])]
    out += ["-lm", spec["load_mode"]]
    if spec.get("batch") == 2048:
        out += ["-b", "2048", "-ub", "2048"]
    return out


def evaluate(facts, spec, vram_total_mib, cap_gib, bandwidths=None,
             active_share=1.0, vram_slack_mib=VRAM_SLACK_MIB,
             streaming=False):
    """Score one candidate: the VRAM and RAM estimates, whether it fits,
    and the cost-model tok/s estimate.

    spec: {"style", "cpu_layers", "kv", "context", "load_mode", "batch"
    (None or 2048)}. Fits means: the VRAM estimate stays under the total
    minus the calibrated slack, and the RAM estimate stays under the
    memory cap. The tok/s estimate comes from
    cost_model.decode_seconds_per_token with the loop pass counts
    weighting the CPU expert reads (looped layers run again per token, so
    their bytes are read again).

    streaming=True is the mmap-aware check: input embedding tables
    (facts["host_table_bytes"]) stay in host memory and out of the VRAM
    and per-token estimates, and an mmap candidate whose RAM estimate is
    over the memory setting still fits as a streamed fit when the
    setting covers STREAM_MIN_CAP_GIB; the page cache then holds only
    part of the CPU experts and the estimate reads the rest from disk.
    streaming=False is the strict check, unchanged."""
    _check_facts(facts)
    if _is_dense_facts(facts):
        raise ValueError(
            "dense model facts do not use MoE candidate evaluation")
    host_tables = (float(facts.get("host_table_bytes") or 0)
                   if streaming else 0.0)
    gpu_other = max(0.0, float(facts["other_bytes"]) - host_tables)
    by_bytes = _layer_bytes(facts)
    passes = _passes(facts)
    for key in ("kv", "context", "load_mode"):
        if key not in spec:
            raise ValueError("candidate spec needs %r" % key)
    cpu_layers = list(spec.get("cpu_layers") or [])
    for idx in cpu_layers:
        if idx not in by_bytes:
            raise ValueError("cpu layer %r is not a layer of this model"
                             % (idx,))
    all_idx = sorted(by_bytes)
    cpu_set = set(cpu_layers)
    gpu_layers = [i for i in all_idx if i not in cpu_set]
    cpu_expert = sum(by_bytes[i] for i in cpu_layers)
    gpu_expert = sum(by_bytes[i] for i in gpu_layers)

    bw = dict(bandwidths or {})
    gpu_bw = float(bw.get("gpu_bw", DEFAULT_GPU_BW))
    ram_bw = float(bw.get("ram_bw", DEFAULT_RAM_BW))
    disk_bw = float(bw.get("disk_bw", DEFAULT_DISK_BW))

    vram_mib = vram_need_mib(dict(facts, other_bytes=gpu_other),
                             gpu_expert, spec["kv"],
                             spec["context"], batch=spec.get("batch"))
    ram_gib = ram_need_gib(facts, cpu_expert, spec["load_mode"])
    fits_vram = vram_mib <= float(vram_total_mib) - float(vram_slack_mib)
    fits_ram = ram_gib <= float(cap_gib)
    streamed = False
    cached_share = 1.0
    if (streaming and not fits_ram and spec["load_mode"] == "mmap"
            and float(cap_gib) >= STREAM_MIN_CAP_GIB and cpu_expert > 0):
        room = (float(cap_gib) - STREAM_MIN_CAP_GIB) * GIB
        share = max(0.0, min(1.0, room / cpu_expert))
        if share >= STREAM_MIN_CACHE_SHARE - 1e-9:
            streamed = True
            fits_ram = True
            cached_share = share

    active_cpu = sum(by_bytes[i] * passes[i] for i in cpu_layers)
    active_gpu = sum(by_bytes[i] * passes[i] for i in gpu_layers)
    active = (active_cpu + active_gpu) * float(active_share)
    gpu_share = (active_gpu / (active_cpu + active_gpu)) \
        if (active_cpu + active_gpu) else 1.0
    # mmap pages come from the page cache while it can hold them; dio
    # reads from disk by design.
    ram_hit = 0.0 if spec["load_mode"] == "dio" else cached_share
    seconds = cost_model.decode_seconds_per_token(
        gpu_other, active, gpu_share, ram_hit,
        gpu_bw, ram_bw, disk_bw)
    tps = (1.0 / seconds) if seconds > 0 else None

    reasons = []
    if not fits_vram:
        reasons.append("over the VRAM limit (needs about %.1f GiB, the "
                       "card has %.1f GiB)"
                       % (vram_mib / 1024.0, float(vram_total_mib) / 1024.0))
    if not fits_ram and not streamed:
        reasons.append("over the memory setting (needs about %.1f GiB, "
                       "the setting is %.1f GiB)" % (ram_gib,
                                                     float(cap_gib)))
    return {
        "spec": dict(spec, cpu_layers=cpu_layers),
        "style": spec.get("style", "--n-cpu-moe"),
        "cpu_layers": cpu_layers,
        "gpu_layers": gpu_layers,
        "cpu_expert_gib": round(cpu_expert / GIB, 2),
        "gpu_expert_gib": round(gpu_expert / GIB, 2),
        "kv": spec["kv"],
        "kv_label": KV_LABEL.get(spec["kv"]),
        "context": spec["context"],
        "load_mode": spec["load_mode"],
        "batch": spec.get("batch"),
        "argv": candidate_argv(dict(spec, cpu_layers=cpu_layers)),
        "vram_mib": round(vram_mib, 1),
        "ram_gib": round(ram_gib, 2),
        "fits": fits_vram and fits_ram,
        "streamed": streamed,
        "page_cache_share": round(cached_share, 2) if streamed else None,
        "stream_note": STREAM_NOTE if streamed else None,
        "reasons": reasons,
        "est_tps": (round(tps, 2) if tps else None),
        "speed_basis": SPEED_BASIS_ESTIMATED,
        "estimates_basis": CALIBRATION_NOTE,
    }


def candidates(facts, vram_total_mib, cap_gib, bandwidths=None,
               requested_context=None, active_share=1.0,
               vram_slack_mib=VRAM_SLACK_MIB, streaming=False):
    """Every candidate, evaluated: --n-cpu-moe placements plus the
    loop-aware -ot placements, across the KV types, contexts, load modes
    and batch sizes. Returns (fitting, rejected)."""
    _check_facts(facts)
    if _is_dense_facts(facts):
        return [], []
    contexts = []
    for c in ((requested_context or DEFAULT_CONTEXT),) + CONTEXT_CHOICES:
        if c not in contexts:
            contexts.append(c)
    placements = list(_ncmoe_specs(facts))
    # The -ot placements are budget-driven, so they are computed per
    # context and KV type (the budget is what is left after weights, KV
    # and the buffer).
    budget_bytes = set()
    total_expert = sum(_layer_bytes(facts).values())
    for ctx in contexts:
        for kv in KV_TYPES:
            host = (float(facts.get("host_table_bytes") or 0)
                    if streaming else 0.0)
            overhead = _context_overhead_mib(facts, ctx)
            slack_after = float(vram_total_mib) - float(vram_slack_mib)
            slack_after -= (float(facts["other_bytes"]) - host) / MIB
            slack_after -= kv_mib(facts, kv, ctx) + COMPUTE_BUFFER_MIB
            slack_after -= overhead
            if overhead > 0:
                slack_after -= SAFETY_MARGIN_MIB
            budget_bytes.add(int(max(0.0,
                                     min(slack_after * MIB,
                                          total_expert))))
    ot = list(_ot_specs(facts, sorted(budget_bytes, reverse=True)))
    fitting, rejected = [], []
    for place in placements + ot:
        for kv in KV_TYPES:
            for ctx in contexts:
                for lm in LOAD_MODES:
                    for batch in (None, 2048):
                        spec = dict(place, kv=kv, context=ctx,
                                    load_mode=lm, batch=batch)
                        ev = evaluate(facts, spec, vram_total_mib,
                                      cap_gib, bandwidths=bandwidths,
                                      active_share=active_share,
                                      vram_slack_mib=vram_slack_mib,
                                      streaming=streaming)
                        (fitting if ev["fits"] else rejected).append(ev)
    kv_rank = dict((k, i) for i, k in enumerate(KV_TYPES))
    lm_rank = dict((m, i) for i, m in enumerate(LOAD_MODES))
    requested = contexts[0]
    fitting.sort(key=lambda c: (-(c["est_tps"] or 0.0),
                                0 if c["context"] == requested else 1,
                                kv_rank.get(c["kv"], 9),
                                lm_rank.get(c["load_mode"], 9),
                                c["vram_mib"]))
    return fitting, rejected


def _split_text(candidate, facts=None):
    gpu_n = len(candidate["gpu_layers"])
    cpu_n = len(candidate["cpu_layers"])
    # If this is a dense model (single dummy layer with 0 expert bytes),
    # do not describe as "expert layers".
    if facts and facts.get("layers") and len(facts["layers"]) == 1 \
            and facts["layers"][0].get("expert_bytes", 0) == 0:
        return "%d layer%s on the GPU, %d on the CPU" % \
            (gpu_n, "" if gpu_n == 1 else "s", cpu_n)
    return ("%d expert layers on the GPU, %d on the CPU"
            % (gpu_n, cpu_n))


SSD_MOE_LAY = {
    "what": (
        "Big-MoE SSD streaming mode: keeps non-expert weights and the KV "
        "cache on the GPU, caches as many CPU expert bytes in RAM page "
        "cache as fit, and streams the remaining cold experts from the "
        "model file on SSD through mmap."
    ),
    "pros": (
        "Can run a MoE model larger than VRAM plus RAM at all, keeps stock "
        "weights and an f16 KV cache by default, and needs no weight edits "
        "or conversion."
    ),
    "cons": (
        "SSD read speed and random-read latency bottleneck decode, so "
        "extreme spills can drop to very low tok/s (not measured by Saint "
        "here); the model file and swap/pagefile need a large SSD storage "
        "footprint, and sustained CPU, GPU and SSD load heats up laptops "
        "and drains batteries."
    ),
    "who": (
        "Laptop and desktop users trying oversized MoE models that exceed "
        "VRAM plus RAM and have a fast NVMe SSD plus patience for slow "
        "decode."
    ),
}

SSD_MOE_OS_NOTES = (
    "Linux: mmap uses the kernel page cache and evicts cold pages under "
    "memory pressure; cgroup MemoryMax or systemd scope limits can force "
    "eviction sooner, and -lm mmap avoids O_DIRECT alignment constraints.",
    "Windows: llama.cpp maps the file with memory-mapped I/O through the "
    "NTFS cache manager and standby list; Windows memory compression and "
    "the pagefile (C:\\pagefile.sys) can add stalls or grow the storage "
    "footprint under RAM pressure.",
    "macOS: on Apple silicon unified memory there is no hard VRAM vs RAM "
    "wall, but Metal has a recommendedMaxWorkingSetSize limit and mmap "
    "pages compete with Metal buffers for physical RAM, so heavy spills "
    "trigger compressed memory or swap on the SSD.",
)


def model_exceeds_vram_ram(facts, vram_total_mib, ram_total_mib):
    """True when the model file (or weight sum) exceeds VRAM + RAM bytes."""
    model_bytes = float(facts.get("file_bytes") or 0)
    if model_bytes <= 0:
        model_bytes = (float(facts.get("other_bytes") or 0)
                       + sum(float(l.get("expert_bytes") or 0)
                             for l in facts.get("layers") or ()))
    budget_bytes = (max(0.0, float(vram_total_mib or 0))
                    + max(0.0, float(ram_total_mib or 0))) * MIB
    return model_bytes > budget_bytes


def _ssd_command_text(argv):
    return " ".join(('"%s"' % a) if " " in str(a) else str(a) for a in argv)


def ssd_moe_plan(facts, vram_total_mib=None, cap_gib=None,
                 total_ram_mib=None, context=None, model_path=None,
                 goal=None, big_moe=False, bandwidths=None,
                 requested_context=None, **kwargs):
    """Compute an oversized-MoE SSD streaming split (mmap, cold experts, KV).

    Triggered by the caller or reported active when the model exceeds
    VRAM + RAM (auto_triggered), or when goal='ssd-moe' or big_moe=True.
    Stock weights and f16 KV are the default; quantized KV alternatives
    are labeled 'changes output'. Pure arithmetic: never launches a server.
    """
    if isinstance(facts, (str, bytes, os.PathLike)):
        model_path = str(facts)
        facts = model_facts_from_gguf(model_path)
    if vram_total_mib is None:
        vram_total_mib = kwargs.get("vram_mib")
    vram_total_mib = float(vram_total_mib or 0)
    if vram_total_mib <= 0:
        raise ValueError("vram_total_mib must be positive for SSD MoE planning")
    ram_mib = total_ram_mib if total_ram_mib is not None else kwargs.get("ram_mib")
    if ram_mib is None:
        ram_mib = float(cap_gib) * 1024.0 if cap_gib is not None else vram_total_mib * 2.0
    ram_total_gib = float(ram_mib) / 1024.0
    if cap_gib is None:
        cap_gib = max(1.0, ram_total_gib * 0.65)
    cap_gib = float(cap_gib)

    model_bytes = float(facts.get("file_bytes") or 0)
    if model_bytes <= 0:
        model_bytes = (float(facts.get("other_bytes") or 0)
                       + sum(float(l.get("expert_bytes") or 0)
                             for l in facts.get("layers") or ()))
    moe_facts = sum(float(l.get("expert_bytes") or 0)
                    for l in facts.get("layers") or ()) > 0
    auto_triggered = bool(moe_facts and model_exceeds_vram_ram(
        facts, vram_total_mib, ram_mib))
    goal_norm = str(goal or "").strip().lower()
    explicit_goal = goal_norm == "ssd-moe"
    explicit_flag = bool(big_moe)
    triggered_by = []
    if auto_triggered:
        triggered_by.append("model exceeds VRAM plus RAM")
    if explicit_goal:
        triggered_by.append("--goal ssd-moe")
    if explicit_flag:
        triggered_by.append("--big-moe")

    ctx_raw = context if context is not None else requested_context
    ctx = int(ctx_raw) if ctx_raw is not None else 4096
    if isinstance(ctx_raw, bool) or ctx <= 0:
        raise ValueError("context must be a positive integer")

    layers = facts.get("layers") or []
    by_bytes = [float(l.get("expert_bytes") or 0) for l in layers]
    total_expert_gib = sum(by_bytes) / GIB
    moe = total_expert_gib > 0
    n_layers = len(layers)
    kv_type = "f16"
    kv_gib_val = kv_mib(facts, kv_type, ctx)
    kv_gib = kv_gib_val / 1024.0
    compute_mib = COMPUTE_BUFFER_MIB + _context_overhead_mib(facts, ctx)
    if _context_overhead_mib(facts, ctx) > 0:
        compute_mib += SAFETY_MARGIN_MIB
    compute_gib = compute_mib / 1024.0

    host_gib = float(facts.get("host_table_bytes") or 0) / GIB
    other_gib = float(facts["other_bytes"]) / GIB
    gpu_other_gib = max(0.0, other_gib - host_gib)
    vram_gib = vram_total_mib / 1024.0
    vram_budget_gib = max(0.0, vram_gib - VRAM_SLACK_MIB / 1024.0
                          - compute_gib - kv_gib)
    expert_layer_gib = [b / GIB for b in by_bytes]

    n_cpu_moe = 0
    ngl = 99
    kv_layers_n = (facts.get("kv") or {}).get("layers")
    dense_blocks = (int(kv_layers_n) if isinstance(kv_layers_n, int)
                    and not isinstance(kv_layers_n, bool) and kv_layers_n > 0
                    else max(1, n_layers))
    if moe:
        for cand_cpu in range(n_layers + 1):
            gpu_exp_gib = sum(expert_layer_gib[cand_cpu:])
            if gpu_other_gib + gpu_exp_gib <= vram_budget_gib:
                n_cpu_moe = cand_cpu
                break
        else:
            n_cpu_moe = n_layers
        gpu_exp_gib = sum(expert_layer_gib[n_cpu_moe:])
        cpu_weight_gib = sum(expert_layer_gib[:n_cpu_moe])
        fits_nonexpert_vram = (gpu_other_gib + compute_gib + kv_gib
                               <= vram_gib - VRAM_SLACK_MIB / 1024.0)
        if not fits_nonexpert_vram and gpu_other_gib > 0:
            avail_for_dense = max(0.0, vram_budget_gib - gpu_exp_gib)
            frac = min(1.0, avail_for_dense / gpu_other_gib)
            ngl = max(0, min(99, int(n_layers * frac)))
            nonexp_gpu_gib = gpu_other_gib * (ngl / max(1, n_layers))
        else:
            nonexp_gpu_gib = gpu_other_gib
        fits_vram = (nonexp_gpu_gib + gpu_exp_gib + compute_gib + kv_gib
                     <= vram_gib - VRAM_SLACK_MIB / 1024.0 + 1e-6)
        n_gpu_moe_layers = n_layers - n_cpu_moe
    else:
        dense_cpu_gib = max(0.0, (gpu_other_gib - vram_budget_gib)
                            * (vram_gib / max(gpu_other_gib, 1e-6)))
        avail_dense_gib = max(0.0, vram_budget_gib)
        frac = min(1.0, avail_dense_gib / max(gpu_other_gib, 1e-6))
        if frac >= 1.0:
            ngl = 99
        else:
            ngl = max(0, min(max(0, dense_blocks - 1),
                             int(round(dense_blocks * frac))))
        nonexp_gpu_gib = gpu_other_gib * frac
        cpu_weight_gib = max(0.0, gpu_other_gib - nonexp_gpu_gib)
        fits_vram = (nonexp_gpu_gib + compute_gib + kv_gib
                     <= vram_gib - VRAM_SLACK_MIB / 1024.0 + 1e-6)
        n_gpu_moe_layers = 0

    usable_ram_gib = min(cap_gib, ram_total_gib * 0.75)
    page_cache_budget_gib = max(0.0, usable_ram_gib - RAM_BASE_MMAP_GIB)
    ram_cached_expert_gib = min(cpu_weight_gib, page_cache_budget_gib)
    ssd_spill_gib = max(0.0, cpu_weight_gib - ram_cached_expert_gib)
    page_cache_share = (ram_cached_expert_gib / cpu_weight_gib
                        if cpu_weight_gib > 0 else 1.0)

    active_share = facts.get("active_share")
    share = (float(active_share) if isinstance(active_share, (int, float))
             and 0 < float(active_share) <= 1 else 1.0)
    active_cpu_gib_per_tok = cpu_weight_gib * (share if moe else 1.0)
    ssd_read_gib_per_tok = (active_cpu_gib_per_tok * (1.0 - page_cache_share))
    bw = dict(bandwidths or {})
    sata_bw_gbs = float(bw.get("sata_bw_gbs", 0.55))
    nvme_bw_gbs = float(bw.get("nvme_bw_gbs", 3.5))
    sata_bound_tps = ((sata_bw_gbs * 1e9) / (ssd_read_gib_per_tok * GIB)
                      if ssd_read_gib_per_tok > 0 else None)
    nvme_bound_tps = ((nvme_bw_gbs * 1e9) / (ssd_read_gib_per_tok * GIB)
                      if ssd_read_gib_per_tok > 0 else None)

    flags = ["-lm", "mmap"]
    if moe:
        flags += ["--n-cpu-moe", str(n_cpu_moe)]
    flags += ["-ngl", str(ngl), "-c", str(ctx), "-ctk", "f16", "-ctv", "f16"]
    path_label = str(model_path or facts.get("path") or "<model.gguf>")
    launch_argv = ["llama-server", "-m", path_label] + flags

    kv_q8_mib = kv_mib(facts, "q8_0", ctx)
    kv_q8_gib = kv_q8_mib / 1024.0
    why = (
        "It helps because a model bigger than VRAM plus RAM can still run "
        "without editing weights: hot non-expert weights and KV stay in "
        "VRAM, mmap keeps the expert file mapped on disk, and the OS page "
        "cache holds the experts that fit in RAM while cold experts fault "
        "in from SSD only when routed.")
    pros = SSD_MOE_LAY["pros"]
    cons = SSD_MOE_LAY["cons"]
    technical = (
        "VRAM budget for non-expert weights + KV = %.2f GiB (%.2f GiB total "
        "- %.2f GiB compute/context buffer - %.2f GiB f16 KV at context %d, "
        "less %.1f MiB driver slack). Placement picks the smallest "
        "--n-cpu-moe count whose remaining expert layers fit VRAM (%d of %d "
        "expert layers on CPU). RAM side: usable RAM budget %.2f GiB (min "
        "of cap %.2f GiB and 75%% of total RAM %.2f GiB) minus %.1f GiB "
        "calibrated mmap base leaves %.2f GiB for page cache of %.2f GiB "
        "CPU-resident weights, so %.2f GiB streams from SSD. Active-share "
        "%.4f gives %.3f GiB expected SSD reads per token under uniform "
        "routing; sequential-bandwidth upper bounds are arithmetic only "
        "and random expert reads are usually slower." % (
            vram_budget_gib, vram_gib, compute_gib, kv_gib, ctx,
            VRAM_SLACK_MIB, n_cpu_moe, n_layers, usable_ram_gib, cap_gib,
            ram_total_gib, RAM_BASE_MMAP_GIB, page_cache_budget_gib,
            cpu_weight_gib, ssd_spill_gib, share, ssd_read_gib_per_tok))

    return {
        "model": facts.get("name"),
        "model_path": path_label,
        "expected_speed_label": SSD_MOE_SPEED_LABEL,
        "active": bool(auto_triggered or explicit_goal or explicit_flag),
        "auto_triggered": auto_triggered,
        "explicit": bool(explicit_goal or explicit_flag),
        "triggered_by": triggered_by,
        "is_moe": moe,
        "goal": "ssd-moe" if (explicit_goal or auto_triggered) else goal,
        "model_gib": round(model_bytes / GIB, 2),
        "vram_gib": round(vram_gib, 2),
        "ram_total_gib": round(ram_total_gib, 2),
        "context": ctx,
        "kv": {
            "type": kv_type,
            "gib": round(kv_gib, 3),
            "mib": round(kv_gib_val, 1),
            "changes_output": False,
            "label": None,
            "opt_in_q8_0": {
                "gib": round(kv_q8_gib, 3),
                "flags": ["-ctk", "q8_0", "-ctv", "q8_0"],
                "changes_output": True,
                "label": CHANGES_OUTPUT,
            },
        },
        "split": {
            "n_layers": (n_layers if moe else dense_blocks),
            "n_gpu_moe_layers": n_gpu_moe_layers if moe else None,
            "n_cpu_moe": n_cpu_moe if moe else None,
            "cpu_moe_layers": n_cpu_moe if moe else 0,
            "ngl": ngl,
            "nonexpert_gpu_gib": round(nonexp_gpu_gib, 2),
            "compute_buffer_gib": round(compute_gib, 2),
            "kv_gib": round(kv_gib, 3),
            "cpu_weight_gib": round(cpu_weight_gib, 2),
        },
        "mmap": {
            "enabled": True,
            "flag": "-lm mmap",
            "load_mode": "mmap",
            "page_cache_budget_gib": round(page_cache_budget_gib, 2),
            "ram_cached_expert_gib": round(ram_cached_expert_gib, 2),
            "ssd_spill_gib": round(ssd_spill_gib, 2),
            "page_cache_share": round(page_cache_share, 3),
        },
        "cold_expert": {
            "hot_ram_gib": round(ram_cached_expert_gib, 2),
            "cold_ssd_gib": round(ssd_spill_gib, 2),
            "active_share": share,
            "active_cpu_gib_per_token": round(active_cpu_gib_per_tok, 4),
            "ssd_read_gib_per_token": round(ssd_read_gib_per_tok, 4),
            "policy": "keep early/hot and shared experts in VRAM or RAM page "
                      "cache first; stream only cold expert slices from SSD",
        },
        "disk_bounds": {
            "basis": "optimistic sequential-bandwidth arithmetic bounds, not measured",
            "sata_bw_gbs": sata_bw_gbs,
            "nvme_bw_gbs": nvme_bw_gbs,
            "sata_upper_tps": (round(sata_bound_tps, 2)
                               if sata_bound_tps is not None else None),
            "nvme_upper_tps": (round(nvme_bound_tps, 2)
                               if nvme_bound_tps is not None else None),
        },
        "fits_vram": bool(fits_vram),
        "flags": flags,
        "launch_flags": flags,
        "launch_argv": launch_argv,
        "command": _ssd_command_text(launch_argv),
        "kv_flags": ["-ctk", "f16", "-ctv", "f16"],
        "changes_output": False,
        "stock_weights": True,
        "never_launches": ("Saint never silently launches your server: these "
                           "are printed flags for you to review and run yourself."),
        "lay": dict(SSD_MOE_LAY),
        "why": why,
        "pros": pros,
        "cons": cons,
        "technical": technical,
        "os_notes": list(SSD_MOE_OS_NOTES),
        "laptop_notes": [
            "SSD read bottleneck: random expert reads per token are limited "
            "by SSD latency and throughput, so a SATA SSD or DRAM-less SSD "
            "is much slower than NVMe and worst-case cold cache is slower still.",
            "Storage footprint: keep the full model file on an SSD with "
            "extra free space for filesystem slack, context slots and "
            "OS swap/pagefile growth during spills.",
            "Laptop thermals and battery: sustained GPU + CPU + SSD activity "
            "raises chassis temperatures, fan noise and battery drain and "
            "can trigger thermal throttling that cuts speed further.",
            "Expected low tok/s on extreme spills: when most active expert "
            "bytes miss RAM every token, expect low tok/s (and on very "
            "large spills or SATA SSDs, around one token per second or "
            "worse, not measured by Saint here).",
        ],
        "notes": [
            "Weights stay stock and KV stays f16 by default (changes_output False). "
            "Moving work between CPU and GPU can still change floating-point "
            "reduction order on some builds, so verify with the output md5 check.",
            "KV quant option q8_0 (flags -ctk q8_0 -ctv q8_0) saves %.2f GiB "
            "KV memory but changes output; opt-in only, never default."
            % (kv_gib - kv_q8_gib),
            "Load mode uses the verified -lm mmap (--load-mode mmap) flag "
            "accepted by installed llama-server, never the legacy bare mmap "
            "switch; Saint never launches it for you.",
        ],
    }


SSD_USABLE_NVME_TPS_MIN = 2.0

_QUANT_APPROX_BPW = {
    "IQ1_S": 1.56, "IQ1_M": 1.75, "IQ2_XXS": 2.06, "IQ2_XS": 2.31,
    "Q2_K_S": 2.4, "Q2_K": 2.63, "IQ2_S": 2.5, "IQ3_XXS": 3.06,
    "IQ3_S": 3.4, "Q3_K_S": 3.5, "IQ3_XS": 3.5, "Q3_K_M": 3.9,
    "Q3_K_L": 4.3, "IQ4_XS": 4.25, "Q4_0": 4.5, "Q4_K_S": 4.6,
    "IQ4_NL": 4.8, "Q4_K": 4.8, "Q4_K_M": 4.85, "Q5_0": 5.5,
    "Q5_K_S": 5.5, "Q5_K": 5.5, "Q5_K_M": 5.7, "Q6_K": 6.6,
    "Q8_0": 8.5, "Q8_K": 8.5, "F16": 16.0, "BF16": 16.0, "F32": 32.0,
}


def _family_stem_key(file_name, quant_tok):
    stem = str(file_name)
    if stem.lower().endswith(".gguf"):
        stem = stem[:-5]
    if quant_tok:
        idx = stem.upper().rfind(quant_tok.upper())
        if idx >= 0:
            stem = stem[:idx] + stem[idx + len(quant_tok):]
    return re.sub(r"[-_.\s]+", "-", stem).strip("-").lower()


def smaller_quant_files_on_disk(model_path):
    """Read-only list of smaller-quant GGUF files of the same model on disk.

    Compares filename quant tokens (and file sizes) because header file_type
    can be shared across mixed-quant packs. Never raises and never writes.
    """
    out = []
    try:
        if not model_path or not os.path.isfile(str(model_path)):
            return out
        model_path = os.path.abspath(str(model_path))
        folder = os.path.dirname(model_path)
        base_name = os.path.basename(model_path)
        cur_q = _quant_from_name_safe(base_name)
        cur_bits = _QUANT_APPROX_BPW.get(cur_q)
        cur_size = os.path.getsize(model_path)
        family = _family_stem_key(base_name, cur_q)
        for name in sorted(os.listdir(folder)):
            if not name.lower().endswith(".gguf"):
                continue
            full = os.path.join(folder, name)
            if full == model_path or not os.path.isfile(full):
                continue
            cand_q = _quant_from_name_safe(name)
            if not cand_q or cand_q == cur_q:
                continue
            if _family_stem_key(name, cand_q) != family:
                continue
            cand_bits = _QUANT_APPROX_BPW.get(cand_q)
            size = os.path.getsize(full)
            smaller = (cur_bits is not None and cand_bits is not None
                       and cand_bits < cur_bits)
            if not smaller and cur_bits is None and cand_bits is None and size < cur_size:
                smaller = True
            if smaller:
                out.append({
                    "path": full, "file_name": name, "quant": cand_q,
                    "size_gib": round(size / GIB, 2),
                    "approx_bpw": cand_bits,
                })
    except OSError:
        return out
    out.sort(key=lambda d: (d.get("approx_bpw") or 0.0, d["size_gib"]))
    return out


def _quant_from_name_safe(file_name):
    try:
        from saint_observer import gguf_bytes
        return gguf_bytes.quant_from_name(file_name)
    except Exception:
        return None


def smaller_quant_suggestion_line(model_path, current_quant=None,
                                  nvme_upper_tps=None):
    """Plain opt-in suggestion when SSD streaming is below usable speed."""
    if nvme_upper_tps is None:
        return None
    try:
        nvme_tps = float(nvme_upper_tps)
    except (TypeError, ValueError):
        return None
    if nvme_tps >= SSD_USABLE_NVME_TPS_MIN:
        return None
    cands = smaller_quant_files_on_disk(model_path)
    if not cands:
        return None
    best = cands[0]
    return (
        "Smaller quant on disk (opt-in, changes output): %s (filename quant %s, "
        "%.2f GiB) is a smaller quant file of this model on disk. The SSD "
        "streaming NVMe upper bound for this quant is about %.2f tok/s "
        "(estimate, unmeasured; below the %.1f tok/s usability planning floor). "
        "Switching quant files changes output relative to this file; Saint "
        "never switches files without your opt-in."
        % (best["file_name"], best["quant"], best["size_gib"],
           nvme_tps, SSD_USABLE_NVME_TPS_MIN))


def render_ssd_moe(plan_dict, technical=False):
    """Plain-text lines for an ssd_moe_plan dict."""
    lines = []
    active = plan_dict.get("active")
    header = "big-MoE SSD streaming mode (@shimbalak)"
    if not active:
        lines.append("%s: not triggered (model fits VRAM + RAM or no model; pass --goal ssd-moe or --big-moe to force it)" % header)
        return lines
    trigger = ", ".join(plan_dict.get("triggered_by") or ())
    lines.append("%s: ACTIVE (%s)" % (header, trigger or "explicit"))
    lines.append("  model size %.1f GiB vs VRAM %.1f GiB + RAM %.1f GiB" % (
        plan_dict["model_gib"], plan_dict["vram_gib"], plan_dict["ram_total_gib"]))
    sp = plan_dict["split"]
    mp = plan_dict["mmap"]
    kv = plan_dict["kv"]
    if plan_dict.get("is_moe"):
        lines.append("  expert split: %s MoE layers on GPU, --n-cpu-moe %s keeps %d on CPU; -ngl %s for non-expert layers" % (
            sp["n_gpu_moe_layers"], sp["n_cpu_moe"], sp["cpu_moe_layers"], sp["ngl"]))
    elif int(sp.get("ngl") or 0) == 99:
        lines.append("  non-MoE note: this layout uses -ngl 99 so all %s dense blocks plus the output layer go on GPU (CPU MoE flags are for MoE models only)" % sp["n_layers"])
    else:
        lines.append("  non-MoE note: this layout uses -ngl %s dense GPU layers (CPU MoE flags are for MoE models only)" % sp["ngl"])
    lines.append("  mmap / cold-expert split: -lm mmap on; RAM page cache can hold about %.2f GiB of %.2f GiB CPU-resident weights (%d%%), leaving about %.2f GiB streamed cold from SSD" % (
        mp["ram_cached_expert_gib"], mp["ram_cached_expert_gib"] + mp["ssd_spill_gib"],
        int(round(100.0 * mp["page_cache_share"])), mp["ssd_spill_gib"]))
    lines.append("  KV cache: %s, %.2f GiB at context %d (stock default, changes_output False); opt-in q8_0 KV saves memory but %s" % (
        kv["type"], kv["gib"], plan_dict["context"], kv["opt_in_q8_0"]["label"]))
    lines.append("  ready-to-run launch flags: %s" % " ".join(plan_dict["launch_flags"]))
    lines.append("  ready-to-run command (you run it, never Saint): %s" % plan_dict["command"])
    lines.append("  %s" % plan_dict["never_launches"])
    ce = plan_dict["cold_expert"]
    lines.append("  cold-expert traffic estimate: %.4f GiB active CPU weight reads per token, about %.4f GiB expected from SSD on cache miss path (routing varies)" % (
        ce["active_cpu_gib_per_token"], ce["ssd_read_gib_per_token"]))
    db = plan_dict["disk_bounds"]
    if db.get("sata_upper_tps") is not None and db.get("nvme_upper_tps") is not None:
        lines.append("  SSD sequential-bandwidth upper bounds (optimistic ceiling, not measured): %.2f tok/s at %.2f GB/s SATA and %.2f tok/s at %.2f GB/s NVMe; random reads are often lower" % (
            db["sata_upper_tps"], db["sata_bw_gbs"], db["nvme_upper_tps"], db["nvme_bw_gbs"]))
    lines.append("  why it helps: %s" % plan_dict["why"])
    lines.append("  pros: %s" % plan_dict["pros"])
    lines.append("  cons: %s" % plan_dict["cons"])
    for note in plan_dict.get("laptop_notes", []):
        lines.append("  laptop trade-off: %s" % note)
    for note in plan_dict.get("notes", []):
        lines.append("  note: %s" % note)
    for note in plan_dict.get("os_notes", []):
        lines.append("  OS difference: %s" % note)
    sq_line = smaller_quant_suggestion_line(
        plan_dict.get("model_path"),
        current_quant=plan_dict.get("current_quant"),
        nvme_upper_tps=(plan_dict.get("disk_bounds") or {}).get("nvme_upper_tps"))
    if sq_line:
        lines.append("  " + sq_line)
    if technical:
        lines.append("  technical: %s" % plan_dict["technical"])
    return lines


def balance_context_quant(*args, **kwargs):
    return _context_quant.balance_context_quant(*args, **kwargs)


def render_context_quant(*args, **kwargs):
    return _context_quant.render_context_quant(*args, **kwargs)


def plan(facts, vram_total_mib, cap_gib, bandwidths=None,
         requested_context=None, active_share=None, total_ram_mib=None,
         keep=3, streaming=True, goal=None, big_moe=False):
    """The auto-fit plan: the ranked fitting candidates, the plain
    over-the-limit warning when nothing fits, and the fixes for that case.

    Returns a dict with fits, top, candidates (up to keep), rejected
    count, the split text, notes and lay text. Advice only: nothing is
    launched and nothing is written.

    streaming=True (the default) adds mmap-streamed fits (see evaluate);
    the strict answer without streaming is kept under "strict" so it
    stays visible as a technical detail. active_share None takes the
    header's expert_used_count / expert_count when the facts carry it,
    else 1.0 (every expert byte read per token, the old default)."""
    _check_facts(facts)
    ssd_block = ssd_moe_plan(
        facts, vram_total_mib, cap_gib=cap_gib, total_ram_mib=total_ram_mib,
        context=requested_context, goal=goal, big_moe=big_moe)
    ctxq_block = balance_context_quant(
        facts, vram_mib=vram_total_mib, cap_gib=cap_gib,
        ram_mib=total_ram_mib, context=requested_context,
        current_quant=facts.get("quant_label"))
    if active_share is None:
        active_share = facts.get("active_share") or 1.0
    if _is_dense_facts(facts):
        return {
            "model": facts.get("name"),
            "fits": None,
            "top": None,
            "candidates": [],
            "n_fitting": 0,
            "rejected": [],
            "split": None,
            "cap_gib": float(cap_gib),
            "vram_total_mib": float(vram_total_mib),
            "lay": dict(LAY_DENSE_AUTOFIT),
            "approval": ("advice only; no engine setting is changed and "
                         "no speedup is estimated or claimed"),
            "notes": [],
            "dense_advice": _dense_advice(),
            "ssd_moe": ssd_block,
            "context_quant": ctxq_block,
        }
    fitting, rejected = candidates(
        facts, vram_total_mib, cap_gib, bandwidths=bandwidths,
        requested_context=requested_context, active_share=active_share,
        streaming=streaming)
    # When a measured record exists for this model on this machine, it is
    # printed on its own line; it is not overwritten into the plan's own
    # speed, because the record was measured for a different setup. The
    # machine is not named in speed-bar records, so the record's machine
    # is named as the machine that produced that record. Models with no
    # record keep the estimate.
    measured = measured_decode_speed(model=facts)
    name = str(facts.get("name") or "")
    if measured:
        tps = round(float(measured["decode_tps"]), 2)
        source = os.path.basename(measured["source"])
        out_measured = {"tps": tps, "source": measured["source"],
                        "detail": measured["detail"],
                        "setup": measured.get("setup") or "bar flags",
                        "machine": "the machine that produced " + source}
    else:
        out_measured = None
    top = fitting[0] if fitting else None
    strict = None
    if streaming:
        s_fit, s_rej = candidates(
            facts, vram_total_mib, cap_gib, bandwidths=bandwidths,
            requested_context=requested_context,
            active_share=active_share, streaming=False)
        s_min = min((c["vram_mib"] for c in s_rej), default=None)
        strict = {
            "fits": bool(s_fit),
            "n_fitting": len(s_fit),
            "closest_vram_mib": (round(s_min, 1) if s_min is not None
                                 else None),
            "basis": ("strict check: every non-expert tensor counted in "
                      "VRAM and every CPU expert byte counted as resident "
                      "RAM under the memory setting"),
        }
    lossless = [c for c in fitting if not c.get("kv_label")]
    _target_ctx = (requested_context if requested_context is not None
                   else (lossless[0] if lossless else top or {}).get("context"))
    _budget_cand = next(
        (c for c in (lossless or fitting)
         if c["context"] == _target_ctx and c.get("kv") == "f16"),
        None) or (lossless[0] if lossless else top)
    if _budget_cand is not None:
        _context_quant.apply_layer_budget(ctxq_block, {
            "gpu_layers": len(_budget_cand["gpu_layers"]),
            "cpu_layers": len(_budget_cand["cpu_layers"]),
            "context": _budget_cand["context"],
            "quant": ctxq_block.get("current_quant"),
        })
    arch = str(facts.get("architecture") or "").lower()
    notes = []
    if top is not None and _context_overhead_mib(facts, top["context"]) > 0:
        ctx = top["context"]
        notes.append(
            "context %d tokens accounted for qwen4-class models "
            "with the calibrated context overhead (%.0f MiB); "
            "calibrated from the measured loads on this card "
            "(--n-cpu-moe 22 -> 11946 MiB, --n-cpu-moe 32 -> 7362 MiB, "
            "at 8192-context probe runs)" % (ctx, _context_overhead_mib(facts, ctx)))
    if (arch.startswith("qwen4") or "qwen4" in arch) and top is not None:
        measured_min = _qwen4_measured_safe_min(vram_total_mib)
        notes.append(
            "measured sanity check, measured on a 16 GB RTX 5060 Ti: "
            "--n-cpu-moe 9-13 at -c 8192 failed to load and 14 loaded; "
            "scaled with the supplied VRAM this card floor is %d expert "
            "layers on the CPU. The corrected VRAM estimate, not this "
            "floor, decides the recommendation" % measured_min)
    out = {
        "model": facts.get("name"),
        "fits": bool(fitting),
        "top": top,
        "candidates": fitting[:keep],
        "n_fitting": len(fitting),
        "rejected": rejected,
        "split": _split_text(top, facts) if top else None,
        "cap_gib": float(cap_gib),
        "vram_total_mib": float(vram_total_mib),
        "lay": dict(LAY_AUTOFIT),
        "approval": ("printed for you to approve; the measured check and "
                     "any launch happen only after your explicit y each "
                     "time, and Saint never starts anything by itself"),
        "notes": notes,
        "strict": strict,
        "lossless_top": lossless[0] if lossless else None,
        "active_budget_candidate": _budget_cand,
        "measured_speed": out_measured,
        "ssd_moe": ssd_block,
        "context_quant": ctxq_block,
    }
    if top is not None:
        out["needed_cap_gib"] = top["ram_gib"]
    if fitting:
        return out
    # Nothing fits: say so plainly and name the ways out.
    fixes = ["a smaller quant of this model, or a smaller pack, reads "
             "fewer bytes per token and needs less room",
             "a lower context size shrinks the KV cache"]
    if total_ram_mib is not None:
        ceiling = memory_cap.hard_ceiling_gib(total_ram_mib)
        if float(cap_gib) < ceiling:
            fixes.append("raise the memory setting up to the hard "
                         "ceiling of %.1f GiB with saint-tuner memory "
                         "--set (asks for your y first)" % ceiling)
    min_vram = min((c["vram_mib"] for c in rejected), default=None)
    out["over_limit"] = {
        "message": ("over the limit: %s does not fit this card and "
                    "memory setting in any layout Saint tried"
                    % (facts.get("name") or "this model")),
        "closest_vram_mib": (round(min_vram, 1)
                             if min_vram is not None else None),
        "fixes": fixes,
    }
    return out


# ---------------------------------------------------------------------------
# The short measured check (injectable)
# ---------------------------------------------------------------------------

def confirm(plan_dict, runner=None, keep=3):
    """Confirm the top candidates with a short measured check and keep
    the fastest. runner(candidate) -> {"decode_tps": float, ...}; it is
    injectable, so tests use fakes. With runner None nothing is measured
    and the plan keeps its estimates. Measured rows are labeled verified
    (short measured check); the plan records which candidate was kept.

    The real runner (wired by the CLI, never by tests) starts
    llama-server under a systemd-run --user --scope with the memory
    setting as MemoryMax and runs 2 prompts x 128 tokens, like the p31d
    short_bench.py. Saint runs it only after an explicit y/N approval.
    """
    if runner is None or not plan_dict.get("candidates"):
        return plan_dict
    best = None
    for cand in plan_dict["candidates"][:keep]:
        try:
            got = runner(cand)
        except Exception as e:                # a failed run never wins
            cand["measured"] = {"ok": False, "error": str(e)}
            continue
        tps = None
        if isinstance(got, dict):
            tps = got.get("decode_tps")
        cand["measured"] = {"ok": isinstance(tps, (int, float))
                            and not isinstance(tps, bool) and tps > 0,
                            "decode_tps": tps}
        if cand["measured"]["ok"]:
            cand["est_tps"] = round(float(tps), 2)
            cand["speed_basis"] = SPEED_BASIS_MEASURED
            if best is None or tps > best[0]:
                best = (tps, cand)
    if best is not None:
        plan_dict["top"] = best[1]
        plan_dict["split"] = _split_text(best[1])
        plan_dict["measured_check"] = ("the top %d candidates were "
                                       "measured; the fastest was kept"
                                       % min(keep,
                                             len(plan_dict["candidates"])))
    return plan_dict


# ---------------------------------------------------------------------------
# The launch line (printed, never started)
# ---------------------------------------------------------------------------

def launch_argv(candidate, model_path, total_ram_mib, override=None,
                environ=None, saved_cap_gib=None):
    """The full launch command for a candidate, as data for the user to
    approve: a systemd user scope with the memory setting as MemoryMax,
    then llama-server with the placement flags. Never executed by Saint.
    The scope argv and its exact MemoryMax unit come from the one helper
    in the Basalt adapter (13.5 stays 13.5, never truncated)."""
    from saint_observer.engines import basalt
    scope, cap_gib, reason = basalt.memory_cap_argv(
        total_ram_mib=total_ram_mib, override=override, environ=environ,
        saved_cap_gib=saved_cap_gib)
    serve = ["llama-server", "-m", str(model_path),
             "-ngl", "99", "-fa", "on", "--cache-ram", "0",
             "-np", "1"] + list(candidate["argv"])
    return {"argv": list(scope) + serve, "serve_argv": serve,
            "cap_gib": cap_gib, "cap_reason": reason,
            "approval": ("printed for you to run after your explicit y/N "
                         "approval each time; Saint never starts it")}


# ---------------------------------------------------------------------------
# Plain-words rendering
# ---------------------------------------------------------------------------

def _strict_lines(plan_dict):
    strict = plan_dict.get("strict")
    if not strict:
        return []
    out = ["  technical detail, strict answer (%s): %s"
           % (strict["basis"], "fits" if strict["fits"] else
              "does not fit in any layout Saint tried")]
    if not strict["fits"] and strict.get("closest_vram_mib") is not None:
        out.append("    the strict closest layout would need about %.1f "
                   "GiB of VRAM" % (strict["closest_vram_mib"] / 1024.0))
    return out


def _render_upgrade_tail(plan_dict, technical=False):
    out = []
    ssd = plan_dict.get("ssd_moe")
    if ssd and ssd.get("active"):
        out.append("")
        out.extend(render_ssd_moe(ssd, technical=technical))
    ctxq = plan_dict.get("context_quant")
    if ctxq:
        out.append("")
        out.extend(render_context_quant(ctxq, technical=technical))
    return out


def render_plan(plan_dict, technical=False):
    """The plan as plain text: what it did, the split, the expected
    speed (labeled), and the RAM and VRAM it will use. technical=True
    adds the strict (no streaming) answer."""
    lines = []
    name = plan_dict.get("model") or "this model"
    if plan_dict.get("dense_advice") is not None:
        lines.append("dense model advice only for %s" % name)
        lines.append("  fit is not assessed with the MoE planner; no "
                     "speedup is estimated or claimed")
        for fix in plan_dict["dense_advice"]:
            lines.append("  - " + fix)
        lines.extend(_render_upgrade_tail(plan_dict, technical=technical))
        return lines
    if not plan_dict.get("fits"):
        over = plan_dict.get("over_limit") or {}
        lines.append(over.get("message") or ("over the limit: %s does "
                                             "not fit" % name))
        if over.get("closest_vram_mib") is not None:
            lines.append("  the closest layout would need about %.1f "
                         "GiB of VRAM"
                         % (over["closest_vram_mib"] / 1024.0))
        lines.append("  ways to make it fit:")
        for fix in over.get("fixes") or ():
            lines.append("  - " + fix)
        if technical:
            lines.extend(_strict_lines(plan_dict))
        lines.extend(_render_upgrade_tail(plan_dict, technical=technical))
        return lines
    top = plan_dict["top"]
    # Lossless by default: when the fastest fit changes output, the
    # plan leads with the best lossless fit and lists the other as opt-in.
    lossless = plan_dict.get("lossless_top")
    opt_in = None
    if top.get("kv_label") and lossless is not None:
        opt_in, top = top, lossless
    lines.append("auto-fit plan for %s" % name)
    lines.append("  what it does: splits the expert work so the model "
                 "runs anyway, instead of giving up with 'too big'")
    lines.append("  the split: %s" % (plan_dict["split"] if opt_in is None
                                      else _split_text(top)))
    if top.get("kv_label"):
        lines.append("  KV cache: %s (%s)" % (top["kv"], top["kv_label"]))
    else:
        lines.append("  KV cache: %s" % top["kv"])
    lines.append("  context: %d tokens, load mode: %s%s"
                 % (top["context"], top["load_mode"],
                    ", batch 2048" if top.get("batch") == 2048 else ""))
    # CPU-offload MoE plans: the plan's own speed is not measured, and a
    # cost-model estimate is never printed when no record exists. A record
    # for a different setup (measured on this machine for the bar layout)
    # is printed on its own line, never used as the plan's own speed.
    ssd_active = bool((plan_dict.get("ssd_moe") or {}).get("active"))
    offload = bool(top.get("cpu_layers")) or bool(top.get("streamed"))
    measured = plan_dict.get("measured_speed")
    if ssd_active:
        lines.append("  expected speed: %s" % SSD_MOE_SPEED_LABEL)
    elif offload:
        lines.append("  expected speed: %s" % NO_MEASURED_SPEED)
    elif top.get("est_tps") is not None:
        lines.append("  expected speed: about %s tok/s (%s)"
                     % (top["est_tps"], top["speed_basis"]))
    if measured:
        ms = measured
        lines.append("  measured decode speed on this machine for a "
                     "different setup (%s): %.2f tok/s decode, from %s. "
                     "The record came from %s; it is measured, not "
                     "estimated, and is not the plan's own speed."
                     % (ms["setup"], ms["tps"], os.path.basename(ms["source"]),
                        ms["machine"]))
    if top.get("streamed"):
        lines.append("  it will use about %.1f GiB of VRAM (%s); the CPU "
                     "experts need about %.1f GiB of RAM to stay cached, "
                     "more than the %.1f GiB memory setting, so about %d%% "
                     "of them stay in the page cache and the rest is read "
                     "from disk"
                     % (top["vram_mib"] / 1024.0, top["estimates_basis"],
                        top["ram_gib"], plan_dict["cap_gib"],
                        int(round(100 * (top["page_cache_share"] or 0)))))
        lines.append("  " + top["stream_note"])
    else:
        lines.append("  it will use about %.1f GiB of VRAM and %.1f GiB of "
                     "RAM (%s)"
                     % (top["vram_mib"] / 1024.0, top["ram_gib"],
                        top["estimates_basis"]))
    for note in plan_dict.get("notes") or ():
        lines.append("  " + note)
    if plan_dict.get("measured_check"):
        lines.append("  " + plan_dict["measured_check"])
    lines.append("  launch line (you run it, Saint never does): %s"
                 % " ".join(top["argv"]))
    if opt_in is not None:
        opt_offload = bool(opt_in.get("cpu_layers")) or bool(opt_in.get("streamed"))
        if opt_offload:
            lines.append("  opt-in, %s: %s, %s"
                         % (opt_in["kv_label"], " ".join(opt_in["argv"]),
                            NO_MEASURED_SPEED))
        else:
            lines.append("  opt-in, %s: %s, about %s tok/s (%s)"
                         % (opt_in["kv_label"], " ".join(opt_in["argv"]),
                             opt_in["est_tps"], opt_in["speed_basis"]))
    others = plan_dict.get("candidates") or []
    if len(others) > 1:
        lines.append("  also fits:")
        for c in others[1:]:
            c_offload = bool(c.get("cpu_layers")) or bool(c.get("streamed"))
            if c_offload:
                lines.append("  - %s, %s, %s, %s%s%s"
                             % (" ".join(c["argv"]), c["load_mode"],
                                _split_text(c), NO_MEASURED_SPEED,
                                ", " + c["kv_label"] if c.get("kv_label")
                                else "",
                                ", streamed fit" if c.get("streamed")
                                else ""))
            else:
                lines.append("  - %s, %s, %s, about %s tok/s (%s)%s%s"
                             % (" ".join(c["argv"]), c["load_mode"],
                                _split_text(c), c["est_tps"],
                                c["speed_basis"],
                                ", " + c["kv_label"] if c.get("kv_label")
                                else "",
                                ", streamed fit" if c.get("streamed") else ""))
    if technical:
        lines.extend(_strict_lines(plan_dict))
    lines.extend(_render_upgrade_tail(plan_dict, technical=technical))
    return lines
