"""Multi-GPU tensor split advice, simulated only (build step 19).

Pure arithmetic on caller-measured numbers: a list of GPUs with free VRAM
and measured memory bandwidth, the model size, and the KV cache size. The
proposal is -ts/--tensor-split proportions weighted by bandwidth, capped so
each GPU's share fits its free VRAM minus a 512 MiB margin, plus
--split-mode layer as the default and row only as a labeled candidate to
measure. Both flag strings are in bench/kimi-prompts/ref/ (the two ref help
files are byte-identical, so neither flag is single-build).

Nothing here queries a GPU; every result carries "untested on hardware".
With fewer than 2 GPUs the answer is "not offered". Saint only proposes;
the restart manager applies behind approval.
"""
import math

MIB = 1 << 20

MARGIN_MIB = 512

LABEL = "output-neutral"
CAVEAT = "untested on hardware"


def _check_gpus(gpus):
    out = []
    for g in gpus:
        if not isinstance(g, dict):
            raise ValueError("each GPU description must be an object")
        name = g.get("name", "gpu%d" % len(out))
        numbers = {}
        for key in ("free_vram_mib", "bandwidth_gbps"):
            v = g.get(key)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError("gpu %r: %s must be a number, got %r"
                                 % (name, key, v))
            try:
                numbers[key] = float(v)
            except OverflowError:
                raise ValueError("gpu %r: %s must be finite" % (name, key))
            if not math.isfinite(numbers[key]):
                raise ValueError("gpu %r: %s must be finite" % (name, key))
        if numbers["free_vram_mib"] < 0:
            raise ValueError("gpu %r: free_vram_mib must be >= 0" % (name,))
        if numbers["bandwidth_gbps"] <= 0:
            raise ValueError("gpu %r: bandwidth_gbps must be > 0" % (name,))
        out.append({"name": name,
                    "free_vram_mib": numbers["free_vram_mib"],
                    "bandwidth_gbps": numbers["bandwidth_gbps"]})
    return out


def _check_bytes(name, v):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
        raise ValueError("%s must be a number >= 0, got %r" % (name, v))
    try:
        value = float(v)
    except OverflowError:
        raise ValueError("%s must be finite" % name)
    if not math.isfinite(value):
        raise ValueError("%s must be finite" % name)
    return value


def split_shares(total_bytes, capacities_bytes, bandwidths):
    """Water-filling: shares proportional to bandwidth, capped at each
    GPU's capacity; freed bytes redistribute among the uncapped GPUs.
    Returns the share per GPU in bytes, or None when the caps cannot hold
    total_bytes."""
    n = len(capacities_bytes)
    caps = [max(0.0, c) for c in capacities_bytes]
    if sum(caps) < total_bytes:
        return None
    shares = [0.0] * n
    open_idx = list(range(n))
    remaining = total_bytes
    while open_idx:
        w = sum(bandwidths[i] for i in open_idx)
        overflow = None
        for i in open_idx:
            s = remaining * bandwidths[i] / w
            if s > caps[i]:
                overflow = i
                break
        if overflow is None:
            for i in open_idx:
                shares[i] = remaining * bandwidths[i] / w
            remaining = 0.0
            break
        shares[overflow] = caps[overflow]
        remaining -= caps[overflow]
        open_idx = [i for i in open_idx if i != overflow]
    if remaining > 1e-6:
        return None
    return shares


def _proportions_text(shares):
    lo = min(s for s in shares if s > 0)
    return ",".join("%g" % round(s / lo, 2) for s in shares)


def propose(gpus, model_bytes, kv_bytes, margin_mib=MARGIN_MIB):
    """A -ts/--split-mode proposal, or "not offered" with the reason."""
    gpus = _check_gpus(gpus)
    model_bytes = _check_bytes("model_bytes", model_bytes)
    kv_bytes = _check_bytes("kv_bytes", kv_bytes)
    margin_mib = _check_bytes("margin_mib", margin_mib)

    if len(gpus) < 2:
        return {"offered": False, "decision": "not offered", "label": LABEL,
                "caveat": CAVEAT,
                "reason": "tensor split needs 2 or more GPUs; %d given"
                          % len(gpus)}

    total = model_bytes + kv_bytes
    if total == 0:
        return {"offered": False, "decision": "not offered", "label": LABEL,
                "caveat": CAVEAT,
                "reason": "model plus KV size must be greater than zero"}
    caps = [(g["free_vram_mib"] - margin_mib) * MIB for g in gpus]
    bws = [g["bandwidth_gbps"] for g in gpus]
    shares = split_shares(total, caps, bws)
    if shares is None:
        return {"offered": False, "decision": "not offered", "label": LABEL,
                "caveat": CAVEAT,
                "reason": ("the GPUs' free VRAM minus a %d MiB margin each "
                           "cannot hold the model plus KV (%d MiB)"
                           % (margin_mib, int(total // MIB)))}

    ts = _proportions_text(shares)
    base = {
        "offered": True,
        "decision": "offered",
        "label": LABEL,
        "caveat": CAVEAT,
        "tensor_split": ts,
        "shares_mib": [round(s / MIB, 1) for s in shares],
        "gpus": [g["name"] for g in gpus],
        "argv": ["--tensor-split", ts, "--split-mode", "layer"],
        "candidates": [
            {"split_mode": "layer", "label": LABEL,
             "argv": ["--tensor-split", ts, "--split-mode", "layer"],
             "note": "the default"},
            {"split_mode": "row", "label": LABEL,
             "argv": ["--tensor-split", ts, "--split-mode", "row"],
             "note": "a candidate to measure, not the default"},
        ],
        "reason": ("shares weighted by measured bandwidth, capped so each "
                   "GPU keeps a %d MiB margin; measure before adopting"
                   % margin_mib),
    }
    return base
