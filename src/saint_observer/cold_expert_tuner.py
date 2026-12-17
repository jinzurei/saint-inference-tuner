"""Zero-edit MoE/SSD cold-expert tuner (advice only).

Reads a GGUF file's header and tensor-info block (never the weight data,
never a write), finds the MoE expert tensors (names containing
ffn_*_exps), and reports per-layer expert tensor bytes, per-expert slice
bytes, and whether tensor data offsets and per-expert slices are aligned
to 4096-byte pages. From free VRAM, free RAM and the model's
n_expert_used it sizes an LRU hot-expert cache (VRAM tier plus RAM tier)
and estimates the hit-rate-free worst case: the expert bytes streamed
per token when every lookup misses. It also prints the cold-expert pread
(O_DIRECT-style aligned reads) versus mmap page-fault trade-off and hot
bucket pinning hints (Layer-1 hot bucket and shared experts first).

Advice only: this module prints a plan and never changes any engine
setting, never edits a model file and never starts or stops anything.

Delete-nothing rule (verbatim): "nothing under the project directories
and nothing derived from measurements is ever deleted, and self-created
scratch is not deleted either. Leave it in place and let /tmp reap itself
on reboot. The rule stays absolute with zero cleanup actions."
"""
import json
import os
import re
from dataclasses import dataclass, field

from . import gguf_bytes

PAGE_BYTES = 4096
MIB = 1024.0 * 1024.0

# Fraction of the reported free memory a cache tier may use; the rest is
# headroom for the engine and the OS.
VRAM_USE_FRACTION = 0.80
RAM_USE_FRACTION = 0.50

COLD_EXPERT_LAY = {
    "what": (
        "A read-only planner for Mixture-of-Experts models kept on SSD: "
        "it measures how the expert weights are laid out in the file, "
        "checks whether the reads an engine would make line up with disk "
        "pages, and sizes a hot-expert cache for your free VRAM and RAM."
    ),
    "pros": (
        "Tells you before you change anything whether direct aligned "
        "reads can work on your file, how many experts fit in each memory "
        "tier, and the worst-case bytes per token you would stream on "
        "cache misses."
    ),
    "cons": (
        "It only reads the file header, so it cannot know your real "
        "expert hit rates, and its cache sizes are estimates that assume "
        "experts are used uniformly rather than measured on your prompts."
    ),
    "who": (
        "Operators running MoE models with expert weights offloaded to "
        "CPU RAM or SSD on llama.cpp-style engines who want to tune "
        "caching without editing the model or the engine."
    ),
}

COLD_EXPERT_TECHNICAL = (
    "The planner reads GGUF tensor metadata and calculates expert slice "
    "sizes and 4096-byte alignment. Cache sizes use caller-supplied free "
    "memory and assume a zero hit rate for worst-case streamed bytes."
    "Technical: MoE gate, up and down expert tensors (ffn_*_exps) are sliced "
    "along the last dimension into n_expert pieces. If a tensor's data offset "
    "and each slice stride are multiples of 4096 bytes, an engine can issue "
    "O_DIRECT pread calls for only the top-k active expert slices per layer "
    "without double caching in the OS page cache. VRAM and RAM LRU cache "
    "capacities are sized from free memory (80% of free VRAM, 50% of free RAM) "
    "divided by the per-layer slice sum, and the worst-case token traffic "
    "multiplies that sum by n_expert_used across all MoE layers."
)

_LAYER_RE = re.compile(r"blk\.(\d+)\.")
_SHARED_RE = re.compile(r"(shexp|shared_expert)")


def is_expert_tensor(name):
    """True for MoE expert tensors: names containing ffn_*_exps."""
    return isinstance(name, str) and "ffn_" in name and "_exps" in name


def is_shared_expert(name):
    """True for shared (always-on) expert tensors such as ffn_*_shexp."""
    return isinstance(name, str) and "ffn_" in name and \
        bool(_SHARED_RE.search(name))


def layer_of(name):
    """The block layer index from a tensor name like blk.7.*, or None."""
    m = _LAYER_RE.search(name or "")
    return int(m.group(1)) if m else None


def _meta_int(metadata, arch, key):
    """metadata["<arch>.<key>"] as a non-negative int, or None."""
    v = metadata.get("%s.%s" % (arch, key)) if arch else None
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        return None
    return v


def _tensor_sizes(info):
    """(name, size, abs_start) for every tensor, reusing the GGUF reader."""
    ranges = gguf_bytes.tensor_ranges(info)
    return [(name, end - start, start) for name, _kind, start, end in ranges]


def find_expert_tensors(info):
    """Expert tensor facts from a parsed GGUF header.

    Returns a list of dicts with name, layer, bytes, abs_start, n_experts
    (last dimension of the tensor shape) and per_expert_bytes.
    """
    by_name = {t["name"]: t for t in info["tensors"]}
    out = []
    for name, size, abs_start in _tensor_sizes(info):
        if not is_expert_tensor(name):
            continue
        t = by_name[name]
        dims = t.get("dims") or []
        n_experts = int(dims[-1]) if len(dims) >= 2 else 1
        if n_experts < 1:
            n_experts = 1
        out.append({
            "name": name,
            "layer": layer_of(name),
            "bytes": size,
            "abs_start": abs_start,
            "n_experts": n_experts,
            "per_expert_bytes": size // n_experts,
        })
    return out


def check_alignment(abs_start, slice_bytes, page=PAGE_BYTES):
    """Page alignment of one tensor and of every per-expert slice in it.

    slice_bytes is the per-expert slice size (0 or None when the tensor
    is not sliced). Every slice start is aligned exactly when the tensor
    start and the slice stride are both aligned.
    """
    if not isinstance(page, int) or page < 1:
        raise ValueError("page must be a positive integer, got %r" % (page,))
    tensor_aligned = abs_start % page == 0
    result = {
        "page_bytes": page,
        "tensor_start_aligned": tensor_aligned,
        "slice_bytes": slice_bytes,
        "slices_aligned": None,
    }
    if slice_bytes:
        result["slices_aligned"] = tensor_aligned and slice_bytes % page == 0
    return result


def size_lru_cache(vram_free_mib, ram_free_mib, per_expert_bytes_per_token,
                   worst_case_bytes_per_token):
    """Size the two LRU hot-expert cache tiers.

    per_expert_bytes_per_token is the bytes one expert slice contributes
    to one token (summed over the gate/up/down tensors of one layer);
    the VRAM and RAM capacities are counted in such slices. The worst
    case assumes a zero hit rate: every active expert of every layer is
    streamed from disk for every token.
    """
    for name, v in (("vram_free_mib", vram_free_mib),
                    ("ram_free_mib", ram_free_mib)):
        if not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0:
            raise ValueError("%s must be a non-negative number, got %r"
                             % (name, v))
    if per_expert_bytes_per_token <= 0:
        raise ValueError("per_expert_bytes_per_token must be positive")
    vram_bytes = vram_free_mib * MIB * VRAM_USE_FRACTION
    ram_bytes = ram_free_mib * MIB * RAM_USE_FRACTION
    return {
        "vram_tier": {
            "budget_mib": round(vram_bytes / MIB, 1),
            "expert_slices": int(vram_bytes // per_expert_bytes_per_token),
        },
        "ram_tier": {
            "budget_mib": round(ram_bytes / MIB, 1),
            "expert_slices": int(ram_bytes // per_expert_bytes_per_token),
        },
        "worst_case_bytes_per_token": worst_case_bytes_per_token,
        "worst_case_mib_per_token": round(worst_case_bytes_per_token / MIB, 3),
        "assumption": "zero hit rate: every active expert slice of every "
                      "layer is read from disk for every token",
    }


def tradeoff_summary(all_slices_aligned):
    """The cold-expert pread vs mmap trade-off, in plain English."""
    return {
        "pread_direct": {
            "how": "O_DIRECT-style aligned pread of exactly the cold "
                   "expert slices, bypassing the page cache",
            "pros": "no double caching of expert bytes in the page cache, "
                    "predictable read sizes, and the cache you size is the "
                    "cache you get",
            "cons": "needs 4096-byte aligned offsets and lengths and "
                    "engine support; unaligned slices fall back to buffered "
                    "reads",
        },
        "mmap_page_faults": {
            "how": "mmap the whole file and let page faults pull cold "
                   "experts in on demand",
            "pros": "no engine changes and works on any file layout",
            "cons": "expert bytes sit in the page cache as well as in any "
                    "engine cache (double caching), and fault latency is "
                    "jittery under memory pressure",
        },
        "verdict": (
            "all expert slices are %d-byte aligned, so direct aligned "
            "preads are possible on this file" % PAGE_BYTES
            if all_slices_aligned else
            "some expert slices are not %d-byte aligned, so mmap page "
            "faults (or buffered reads) are the practical path on this "
            "file" % PAGE_BYTES
        ),
    }


@dataclass
class ColdExpertPlan:
    """The full cold-expert plan for one GGUF file (advice only)."""
    model_path: str
    architecture: str = ""
    n_expert_used: int = None
    n_moe_layers: int = 0
    n_expert_tensors: int = 0
    shared_expert_bytes: int = 0
    expert_bytes_total: int = 0
    per_layer: list = field(default_factory=list)
    alignment: dict = field(default_factory=dict)
    cache: dict = field(default_factory=dict)
    pinning_hints: list = field(default_factory=list)
    tradeoff: dict = field(default_factory=dict)
    lay: dict = field(default_factory=lambda: dict(COLD_EXPERT_LAY))
    technical: str = COLD_EXPERT_TECHNICAL
    advice_only: bool = True

    def to_dict(self):
        return {
            "model_path": self.model_path,
            "architecture": self.architecture,
            "n_expert_used": self.n_expert_used,
            "n_moe_layers": self.n_moe_layers,
            "n_expert_tensors": self.n_expert_tensors,
            "shared_expert_bytes": self.shared_expert_bytes,
            "expert_bytes_total": self.expert_bytes_total,
            "per_layer": list(self.per_layer),
            "alignment": dict(self.alignment),
            "cache": dict(self.cache),
            "pinning_hints": list(self.pinning_hints),
            "tradeoff": dict(self.tradeoff),
            "lay": dict(self.lay),
            "technical": self.technical,
            "advice_only": self.advice_only,
        }


def _pinning_hints(layers, shared_expert_bytes):
    hints = []
    if layers:
        first = layers[0]["layer"]
        hints.append(
            "Layer-1 hot bucket pinning: keep layer %d's expert slices "
            "pinned in the VRAM tier; the earliest layer's experts are "
            "touched on every token and are the coldest to re-fetch from "
            "SSD." % first)
        if len(layers) > 1:
            hints.append(
                "Pin the early layers' experts (layers %d to %d) before "
                "any later layer: early-layer misses stall every "
                "subsequent layer." % (layers[0]["layer"],
                                       layers[min(3, len(layers)) - 1]["layer"]))
    if shared_expert_bytes:
        hints.append(
            "Pin the shared experts (%.1f MiB): they fire on every token, "
            "so evicting them guarantees a miss per token." %
            (shared_expert_bytes / MIB))
    hints.append("Advice only: no engine setting was changed.")
    return hints


def analyze(path, vram_free_mib=0, ram_free_mib=0):
    """Build the cold-expert plan for a GGUF file (read-only).

    Only the header and tensor-info block are read. vram_free_mib and
    ram_free_mib size the two cache tiers; both default to 0 (no cache).
    """
    if not isinstance(path, str) or not path:
        raise ValueError("model path must be a non-empty string")
    if not os.path.isfile(path):
        raise ValueError("no such file: %s" % path)
    info = gguf_bytes.parse_gguf(path)
    metadata = info["metadata"]
    arch = metadata.get("general.architecture", "")
    if not isinstance(arch, str):
        arch = str(arch)
    n_expert_used = _meta_int(metadata, arch, "expert_used_count")
    if n_expert_used is not None and n_expert_used < 1:
        n_expert_used = None

    experts = find_expert_tensors(info)
    layers = {}
    for e in experts:
        lay = e["layer"] if e["layer"] is not None else -1
        row = layers.setdefault(lay, {"layer": lay, "expert_bytes": 0,
                                      "tensors": 0, "per_expert_bytes": 0,
                                      "n_experts": 0})
        row["expert_bytes"] += e["bytes"]
        row["tensors"] += 1
        row["per_expert_bytes"] += e["per_expert_bytes"]
        row["n_experts"] = max(row["n_experts"], e["n_experts"])
    per_layer = [layers[k] for k in sorted(layers)]

    shared_bytes = sum(size for name, size, _ in _tensor_sizes(info)
                       if is_shared_expert(name))

    checks = [check_alignment(e["abs_start"], e["per_expert_bytes"])
              for e in experts]
    alignment = {
        "page_bytes": PAGE_BYTES,
        "tensors_checked": len(checks),
        "tensor_starts_aligned": sum(1 for c in checks
                                     if c["tensor_start_aligned"]),
        "all_slices_aligned": bool(checks) and
                              all(c["slices_aligned"] for c in checks),
    }

    # One expert slice's contribution to one token across one layer, and
    # the hit-rate-free worst case over every MoE layer.
    per_expert_per_layer = sum(r["per_expert_bytes"] for r in per_layer)
    used = n_expert_used if n_expert_used else 1
    worst_case = per_expert_per_layer * used
    cache = size_lru_cache(vram_free_mib, ram_free_mib,
                           max(1, per_expert_per_layer), worst_case)
    cache["n_expert_used"] = n_expert_used
    cache["per_expert_bytes_per_token_all_layers"] = per_expert_per_layer

    return ColdExpertPlan(
        model_path=path,
        architecture=arch,
        n_expert_used=n_expert_used,
        n_moe_layers=len([r for r in per_layer if r["layer"] >= 0]),
        n_expert_tensors=len(experts),
        shared_expert_bytes=shared_bytes,
        expert_bytes_total=sum(e["bytes"] for e in experts),
        per_layer=per_layer,
        alignment=alignment,
        cache=cache,
        pinning_hints=_pinning_hints(per_layer, shared_bytes),
        tradeoff=tradeoff_summary(alignment["all_slices_aligned"]),
    )


def render_text(plan):
    """Plain multi-line text version of a cold-expert plan."""
    d = plan.to_dict() if hasattr(plan, "to_dict") else plan
    lay = d["lay"]
    lines = [
        "model: %s" % d["model_path"],
        "architecture: %s" % (d["architecture"] or "unknown"),
        "MoE layers with expert tensors: %d" % d["n_moe_layers"],
        "expert tensors: %d (%.1f MiB total)" % (
            d["n_expert_tensors"], d["expert_bytes_total"] / MIB),
        "experts used per token (n_expert_used): %s" % (
            d["n_expert_used"] if d["n_expert_used"] is not None else "unknown"),
        "shared expert bytes: %.1f MiB" % (d["shared_expert_bytes"] / MIB),
        "alignment: %d/%d expert tensor starts are %d-byte aligned; "
        "per-expert slices aligned: %s" % (
            d["alignment"]["tensor_starts_aligned"],
            d["alignment"]["tensors_checked"],
            d["alignment"]["page_bytes"],
            "yes" if d["alignment"]["all_slices_aligned"] else "no"),
    ]
    for row in d["per_layer"]:
        lines.append("  layer %s: %.2f MiB in %d tensors, "
                     "%d bytes per expert slice (x%d experts)" % (
                         row["layer"] if row["layer"] >= 0 else "?",
                         row["expert_bytes"] / MIB, row["tensors"],
                         row["per_expert_bytes"], row["n_experts"]))
    cache = d["cache"]
    lines += [
        "cache: VRAM tier %.0f MiB (%d expert slices), RAM tier %.0f MiB "
        "(%d expert slices)" % (
            cache["vram_tier"]["budget_mib"],
            cache["vram_tier"]["expert_slices"],
            cache["ram_tier"]["budget_mib"],
            cache["ram_tier"]["expert_slices"]),
        "worst case (zero hit rate): %.3f MiB streamed per token" % (
            cache["worst_case_mib_per_token"]),
        "pread vs mmap: %s" % d["tradeoff"]["verdict"],
        "pinning hints:",
    ]
    lines += ["  - " + h for h in d["pinning_hints"]]
    lines += [
        "what: %s" % lay["what"],
        "Why it helps: it surfaces alignment and cache-size constraints "
        "before an engine or model path is changed.",
        d["technical"],
        "pros: %s" % lay["pros"],
        "cons: %s" % lay["cons"],
        "who: %s" % lay["who"],
        "Technical details: %s" % COLD_EXPERT_TECHNICAL,
        "advice only: this never changes an engine setting or edits the model",
    ]
    return "\n".join(lines)


def render_json(plan):
    """Stable JSON text version of a cold-expert plan."""
    d = plan.to_dict() if hasattr(plan, "to_dict") else plan
    return json.dumps(d, indent=2, sort_keys=True)


def os_notes(sensor):
    """Per-feature OS lines for cold-experts: direct I/O plus reading the GGUF file."""
    from . import oslayer
    notes = oslayer.engine_notes(sensor, ("direct_io",))
    notes.append(
        "The model file itself is read with ordinary file permissions on Linux, "
        "drive-letter paths and ACLs on Windows, and POSIX permissions on macOS; "
        "a missing or permission-protected file cannot be read on any of them.")
    return notes

