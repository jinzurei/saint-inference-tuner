"""Known-GPU memory bandwidth table (update 2, P14): spec-sheet ceilings.

Data only. Each entry maps an nvidia-smi GPU name (for example "NVIDIA
GeForce RTX 5060 Ti") to the card's spec-sheet memory bandwidth, the input
the speed ladder's roofline ceiling (speed_ladder.roofline_ceiling) divides
by the active bytes read per token.

Every value is labeled "spec-sheet ceiling": it is the marketing-sheet
figure, not something Saint measured, and a real run reaches only a
fraction of it. When the caller supplies a measured bandwidth that value
wins and is labeled "measured".

The GB/s figures are decimal (1 GB = 1e9 bytes), the unit spec sheets use.
This module never queries a GPU; the caller passes the name string.
"""
import json
import re

SPEC_SHEET = "spec-sheet ceiling"
MEASURED = "measured"
MEASURED_SUPPLIED = "measured (supplied by you)"

# Keys a measured-hardware JSON file may carry, all in decimal GB/s.
MEASURED_HARDWARE_KEYS = ("bandwidth_gbs", "ram_gbs", "pcie_gbs",
                          "vram_gbs", "nvme_gbs")


def read_measured_hardware(path):
    """Read a small measured-hardware JSON file into a validated dict.

    The file is a plain JSON object with any of MEASURED_HARDWARE_KEYS as
    positive numbers (decimal GB/s), for example the numbers a benchmark
    printed. Anything else is a ValueError; the file is only read.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        raise ValueError("could not read measured-hardware file %s: %s"
                         % (path, e))
    if not isinstance(data, dict):
        raise ValueError("measured-hardware file %s must hold a JSON "
                         "object, got %s" % (path, type(data).__name__))
    out = {}
    for key, value in data.items():
        if key not in MEASURED_HARDWARE_KEYS:
            raise ValueError("measured-hardware file %s: unknown key %r "
                             "(known: %s)" % (path, key,
                                              ", ".join(MEASURED_HARDWARE_KEYS)))
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or value != value or value <= 0:
            raise ValueError("measured-hardware file %s: %s must be a "
                             "positive number, got %r" % (path, key, value))
        out[key] = float(value)
    return out

# (model number, is Ti, is laptop, display name, spec-sheet GB/s decimal).
# Laptop and desktop variants of one model differ, so they are separate
# entries; an unknown variant returns None rather than a guess.
_ENTRIES = (
    ("5090", False, False, "RTX 5090", 1792.0),
    ("5080", False, False, "RTX 5080", 960.0),
    ("5070", True, False, "RTX 5070 Ti", 896.0),
    ("5070", True, True, "RTX 5070 Ti Laptop GPU", 672.0),
    ("5060", True, False, "RTX 5060 Ti 16GB", 448.0),
    ("4090", False, False, "RTX 4090", 1008.0),
    ("4080", False, False, "RTX 4080", 716.8),
    ("3090", False, False, "RTX 3090", 936.0),
    ("3060", False, False, "RTX 3060 12GB", 360.0),
)

_NAME_RE = re.compile(r"rtx\s*(\d{4})(\s*ti)?", re.IGNORECASE)


def _parse_name(gpu_name):
    """(number, is_ti, is_laptop) from an nvidia-smi name, or None."""
    if not isinstance(gpu_name, str) or not gpu_name:
        raise ValueError("gpu_name must be a non-empty string, got %r"
                         % (gpu_name,))
    m = _NAME_RE.search(gpu_name)
    if m is None:
        return None
    return (m.group(1), bool(m.group(2)), "laptop" in gpu_name.lower())


def lookup(gpu_name):
    """The spec-sheet row for an nvidia-smi GPU name string, or None when
    the card (or that variant of it) is not in the table.

    Returns {"gpu", "bandwidth_gbs", "bandwidth_bytes_per_s",
    "basis": "spec-sheet ceiling"}.
    """
    key = _parse_name(gpu_name)
    if key is None:
        return None
    for number, ti, laptop, display, gbs in _ENTRIES:
        if (number, ti, laptop) == key:
            return {"gpu": display, "bandwidth_gbs": gbs,
                    "bandwidth_bytes_per_s": gbs * 1e9, "basis": SPEC_SHEET}
    return None


def bandwidth_for(gpu_name, measured_bytes_per_s=None):
    """The bandwidth the roofline should use for this GPU.

    A caller-supplied measured bandwidth wins and is labeled "measured";
    otherwise the spec-sheet ceiling from the table, labeled
    "spec-sheet ceiling"; None when the GPU is unknown and nothing was
    measured.
    """
    if measured_bytes_per_s is not None:
        v = measured_bytes_per_s
        if isinstance(v, bool) or not isinstance(v, (int, float)) or \
                not v == v or v <= 0:
            raise ValueError("measured_bytes_per_s must be a positive "
                             "number, got %r" % (v,))
        row = lookup(gpu_name)
        return {"gpu": row["gpu"] if row else gpu_name,
                "bandwidth_gbs": float(v) / 1e9,
                "bandwidth_bytes_per_s": float(v), "basis": MEASURED}
    return lookup(gpu_name)


def roofline_for(gpu_name, bytes_per_token, measured_bytes_per_s=None):
    """The roofline input dict for speed_ladder.build_ladder
    ({"bandwidth_bytes_per_s", "bytes_per_token", "bandwidth_basis", "gpu"}),
    or None when no bandwidth is known for this GPU. build_ladder validates
    bytes_per_token."""
    bw = bandwidth_for(gpu_name, measured_bytes_per_s=measured_bytes_per_s)
    if bw is None:
        return None
    return {"bandwidth_bytes_per_s": bw["bandwidth_bytes_per_s"],
            "bytes_per_token": bytes_per_token,
            "bandwidth_basis": bw["basis"],
            "gpu": bw["gpu"]}


def known_gpus():
    """The whole spec-sheet table as a list of {"gpu", "bandwidth_gbs",
    "basis"} dicts, so a caller can show the user what to pick from."""
    return [{"gpu": display, "bandwidth_gbs": gbs, "basis": SPEC_SHEET}
            for _n, _ti, _laptop, display, gbs in _ENTRIES]
