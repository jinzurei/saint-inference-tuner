"""Read-only GGUF v3 byte accounting and loop detection.

This module only reads file headers (no mmap, no weight modification) and
reports how many unique bytes a GGUF file occupies, how those bytes split
between expert and non-expert tensors, and whether the model architecture
looks looped.
"""
import os
import re
import struct

GGUF_MAGIC = b"GGUF"

# GGUF v3 value types.
GGUF_VALUE_TYPE = {
    0: "UINT8", 1: "INT8", 2: "UINT16", 3: "INT16",
    4: "UINT32", 5: "INT32", 6: "FLOAT32", 7: "BOOL",
    8: "STRING", 9: "ARRAY", 10: "UINT64", 11: "INT64", 12: "FLOAT64",
}

# struct format characters for simple scalar value types (little-endian).
GGUF_VALUE_FMT = {
    0: "B", 1: "b", 2: "H", 3: "h",
    4: "I", 5: "i", 6: "f", 7: "?",
    10: "Q", 11: "q", 12: "d",
}

# GGML types: (block_size, bytes_per_block), checked against ggml/include/ggml.h and ggml-common.h
# (llama.cpp 59b71652) and against real GGUF offset gaps. Types not listed are sized from offset gaps.
GGML_BLOCK = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 36),
    10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
    16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110),
    22: (256, 82), 23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
    29: (256, 56), 30: (1, 2), 34: (256, 54), 35: (256, 66), 39: (32, 17), 40: (64, 36), 43: (1, 1),
}

GGML_TYPE_NAME = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
    10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS",
    18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16",
    26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4",
    40: "NVFP4", 41: "Q1_0", 42: "Q2_0", 43: "F8_E4M3",
}

# GGUF general.file_type values (llama.cpp llama_ftype): the quant class of
# the whole file. This is a different enum from the per-tensor GGML types in
# GGML_TYPE_NAME above; file_type 15 is MOSTLY_Q4_K_M, not Q8_K.
GGUF_FILE_TYPE_NAME = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1",
    7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
    10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L",
    14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K",
    19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS",
    24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ2_S", 28: "IQ4_XS",
    29: "IQ1_M", 30: "BF16", 36: "TQ1_0", 37: "TQ2_0", 40: "MXFP4",
}

_QUANT_TOKENS = sorted(set(GGUF_FILE_TYPE_NAME.values()) | set(GGML_TYPE_NAME.values()),
                       key=len, reverse=True)
_QUANT_TOKEN_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")


def quant_from_name(file_name):
    """The quant token (Q4_K_M, Q8_0, ...) in a model file name, or None.

    Matches whole tokens only: a token must be bounded by characters that are
    not letters, digits or underscores, and longer tokens win so Q4_K_M never
    reads as Q4_K.
    """
    if not file_name:
        return None
    stem = str(file_name).replace("\\", "/").rsplit("/", 1)[-1]
    if stem.lower().endswith(".gguf"):
        stem = stem[:-5]
    upper = stem.upper()
    for tok in _QUANT_TOKENS:
        i = upper.find(tok)
        while i != -1:
            before = upper[i - 1] if i else "-"
            j = i + len(tok)
            after = upper[j] if j < len(upper) else "-"
            if before not in _QUANT_TOKEN_CHARS and after not in _QUANT_TOKEN_CHARS:
                return tok
            i = upper.find(tok, i + 1)
    return None


def quant_label(file_type, file_name=None):
    """The quant label for a GGUF file: the header file_type first (mapped
    through GGUF_FILE_TYPE_NAME, never the GGML tensor enum), then the file
    name. None when neither says anything."""
    if isinstance(file_type, int) and not isinstance(file_type, bool) \
            and file_type in GGUF_FILE_TYPE_NAME:
        return GGUF_FILE_TYPE_NAME[file_type]
    q = quant_from_name(file_name)
    if q:
        return q
    return None if file_type is None else str(file_type)

DEFAULT_ALIGNMENT = 32

_CACHE_LOG_PATTERN = re.compile(
    r"([0-9]+(?:\.[0-9]+)?)\s*MiB\s+for\s+([0-9]+(?:\.[0-9]+)?)\s*MiB"
)


def _read_u8(f):
    return struct.unpack("<B", f.read(1))[0]


def _read_u32(f):
    return struct.unpack("<I", f.read(4))[0]


def _read_u64(f):
    return struct.unpack("<Q", f.read(8))[0]


def _read_string(f):
    n = _read_u64(f)  # GGUF v3 string length is uint64
    raw = f.read(n)
    return raw.decode("utf-8", errors="replace")


def _read_value(f, vt):
    """Read one GGUF metadata value of the given value type."""
    if vt in GGUF_VALUE_FMT:
        fmt = "<" + GGUF_VALUE_FMT[vt]
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, f.read(size))[0]
    if vt == 7:  # BOOL
        return struct.unpack("<?", f.read(1))[0]
    if vt == 8:  # STRING
        return _read_string(f)
    if vt == 9:  # ARRAY
        elem_type = _read_u32(f)
        n = _read_u64(f)
        return [_read_value(f, elem_type) for _ in range(n)]
    raise ValueError("unsupported GGUF value type: %d" % vt)


def _tensor_size(t, table, next_offset, max_offset):
    """Return the byte size of a tensor's data.

    Known GGML types use the block-size table.  Unknown or variable-size
    types fall back to the gap between this tensor's offset and the next
    tensor's offset (or the end of the data section).
    """
    gt = t["ggml_type"]
    if gt in table:
        block_size, bytes_per_block = table[gt]
        n_el = 1
        for d in t["dims"]:
            n_el *= d
        n_blocks = (n_el + block_size - 1) // block_size if block_size else n_el
        size = n_blocks * bytes_per_block
    elif next_offset is not None:
        size = next_offset - t["offset"]
    elif max_offset is not None:
        size = max_offset - t["offset"]
    else:
        size = 0

    # Do not claim bytes past the end of the data section.
    if max_offset is not None:
        limit = max_offset - t["offset"]
        if size > limit:
            size = limit
    return size


def parse_gguf(path):
    """Parse a GGUF v3 header and tensor-info block.

    Returns a dict with:
      version, tensor_count, metadata (dict), tensors (list),
      alignment (int), data_offset (int), file_size (int).

    Only the header bytes are read; tensor data is never touched.
    """
    file_size = os.path.getsize(path)
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError("not a GGUF file (magic=%r)" % magic)
        version = _read_u32(f)
        if version != 3:
            raise ValueError("expected GGUF v3, got version %d" % version)
        tensor_count = _read_u64(f)
        kv_count = _read_u64(f)

        metadata = {}
        for _ in range(kv_count):
            key = _read_string(f)
            vt = _read_u32(f)
            metadata[key] = _read_value(f, vt)

        tensors = []
        for _ in range(tensor_count):
            name = _read_string(f)
            n_dims = _read_u32(f)
            dims = [_read_u64(f) for _ in range(n_dims)]
            ggml_type = _read_u32(f)
            offset = _read_u64(f)
            tensors.append({
                "name": name,
                "dims": dims,
                "ggml_type": ggml_type,
                "offset": offset,
            })

        header_end = f.tell()

    alignment = metadata.get("general.alignment", DEFAULT_ALIGNMENT)
    try:
        alignment = int(alignment)
    except (TypeError, ValueError):
        alignment = DEFAULT_ALIGNMENT
    if alignment < 1:
        alignment = DEFAULT_ALIGNMENT

    pad = (alignment - (header_end % alignment)) % alignment
    data_offset = header_end + pad

    return {
        "version": version,
        "tensor_count": tensor_count,
        "metadata": metadata,
        "tensors": tensors,
        "alignment": alignment,
        "data_offset": data_offset,
        "file_size": file_size,
    }


def quant_for_file(path, parse=None):
    """Read the model's quant label from GGUF header metadata first.

    Uses general.file_type (mapped through GGUF_FILE_TYPE_NAME), falling
    back to the dominant tensor ggml quant type, and finally the filename
    substring only when header metadata is unavailable. Returns None when
    nothing can be determined or the file cannot be read."""
    name = os.path.basename(str(path or ""))
    ft = None
    info = None
    try:
        if path and os.path.isfile(str(path)):
            parse = parse or parse_gguf
            info = parse(str(path))
            meta = info.get("metadata") or {}
            ft = meta.get("general.file_type")
            if isinstance(ft, int) and not isinstance(ft, bool) and ft in GGUF_FILE_TYPE_NAME:
                return GGUF_FILE_TYPE_NAME[ft]
    except Exception:
        info = None
    if isinstance(info, dict) and info.get("tensors"):
        counts = {}
        for t in info["tensors"]:
            gt = t.get("ggml_type")
            tname = GGML_TYPE_NAME.get(gt)
            if tname and tname not in ("F32", "F16", "BF16"):
                counts[tname] = counts.get(tname, 0) + 1
        if counts:
            return max(sorted(counts), key=lambda k: counts[k])
    q = quant_from_name(name)
    return q


def tensor_ranges(info, block_table=None):
    """Return a list of (name, kind, start, end) absolute byte ranges.

    kind is "expert" when the tensor name contains "_exps" or matches the
    ffn_*_exps wildcard, otherwise "other".
    """
    block_table = block_table or GGML_BLOCK
    data_offset = info["data_offset"]
    file_size = info["file_size"]
    max_offset = file_size - data_offset if file_size > data_offset else None

    tensors = sorted(info["tensors"], key=lambda t: t["offset"])
    ranges = []
    for i, t in enumerate(tensors):
        next_offset = tensors[i + 1]["offset"] if i + 1 < len(tensors) else None
        size = _tensor_size(t, block_table, next_offset, max_offset)
        start = data_offset + t["offset"]
        end = start + size
        name = t["name"]
        kind = "expert" if ("_exps" in name or _ffn_exps_match(name)) else "other"
        ranges.append((name, kind, start, end))
    return ranges


def _ffn_exps_match(name):
    """True for names like ffn_gate_exps, ffn_up_exps, ffn_down_exps."""
    return name.startswith("ffn_") and name.endswith("_exps")


def _merge_ranges(ranges):
    """Sum the lengths of the union of half-open [start, end) ranges."""
    if not ranges:
        return 0
    ranges = sorted(ranges, key=lambda r: r[0])
    total = 0
    cur_start, cur_end = ranges[0]
    for s, e in ranges[1:]:
        if s < cur_end:  # overlap (including identical start/end)
            if e > cur_end:
                cur_end = e
        else:
            total += cur_end - cur_start
            cur_start, cur_end = s, e
    total += cur_end - cur_start
    return total


def unique_bytes(path):
    """Sum the union of tensor byte ranges, split by kind.

    Returns a dict with:
      file_size, total, expert, other.
    """
    info = parse_gguf(path)
    ranges = tensor_ranges(info)
    total = _merge_ranges([(s, e) for _, _, s, e in ranges])
    expert = _merge_ranges([(s, e) for _, k, s, e in ranges if k == "expert"])
    other = _merge_ranges([(s, e) for _, k, s, e in ranges if k == "other"])
    return {
        "file_size": info["file_size"],
        "total": total,
        "expert": expert,
        "other": other,
    }


def detect_looped(metadata, runtime_loop=None):
    """Return loop metadata for a GGUF model.

    Looped architectures end with "_loop" in general.architecture, or the
    metadata contains <arch>.loop.start/end/count keys (plus loop_count
    style variants).  A caller-supplied runtime_loop hint overrides and is
    reported with source "runtime".
    """
    arch = metadata.get("general.architecture", "")
    if not isinstance(arch, str):
        arch = str(arch)

    result = {
        "looped": False,
        "architecture": arch,
        "source": None,
        "start": None,
        "end": None,
        "count": None,
    }

    if runtime_loop:
        # Runtime hints are plain dicts like {"start": 0, "end": 27, "count": 4}
        for k in ("start", "end", "count"):
            if k in runtime_loop:
                result[k] = runtime_loop[k]
        result["looped"] = True
        result["source"] = "runtime"
        return result

    if arch.endswith("_loop"):
        result["looped"] = True
        result["source"] = "architecture"

    # Look for loop keys: arch.loop.*, arch.loop_*, loop.*, loop_*.
    prefix_patterns = []
    if arch:
        prefix_patterns.append(arch + ".")
        prefix_patterns.append(arch + "_")
    prefix_patterns.extend(["", "general."])

    found_any = False
    for key in metadata:
        low = key.lower()
        if "loop" not in low:
            continue
        prefix = None
        for p in prefix_patterns:
            if low.startswith(p.lower()):
                prefix = p.lower()
                break
        if prefix is None:
            continue
        # The remainder after the arch prefix must name the loop field
        # itself (loop.start / loop_count / ...). This keeps keys like
        # inkling_loop.attention.head_count_kv from clobbering the loop
        # count when the architecture name contains "loop".
        rest = low[len(prefix):]
        m = re.fullmatch(r"loop[._](start|end|count)", rest)
        if not m:
            continue
        found_any = True
        val = metadata[key]
        result[m.group(1)] = val

    if found_any:
        result["looped"] = True
        if result["source"] is None:
            result["source"] = "metadata"

    return result


def pressure(unique_bytes, mapped_bytes, mem_available):
    """Memory-pressure ratio: unique bytes vs available memory.

    mapped_bytes is accepted for callers that already have it, but the
    ratio is always computed against unique_bytes, never mapped.
    """
    if not mem_available:
        return float("inf") if unique_bytes else 0.0
    return unique_bytes / mem_available


def parse_duplicate_cache_log_line(line):
    """Detect a llama.cpp log line showing a huge host expert cache.

    Example flagged text: "8182.27 MiB for 28188.00 MiB" (cache is the
    second value and at least twice the buffer value).
    """
    if line is None:
        return None
    m = _CACHE_LOG_PATTERN.search(line)
    if not m:
        return None
    first = float(m.group(1))
    second = float(m.group(2))

    # If the line names the quantities explicitly, trust the labels.
    lower = line.lower()
    if "cache" in lower and "buffer" in lower:
        cache = second if lower.find("cache") > lower.find("buffer") else first
        buf = first if cache == second else second
    else:
        # Default: second value is the cache size.
        cache = second
        buf = first

    ratio = cache / buf if buf else float("inf")
    return {
        "buffer_mib": buf,
        "cache_mib": cache,
        "ratio": ratio,
        "duplicate_cache": ratio >= 2.0,
    }
