"""Memory headroom check before any speculation suggestion (build step 12).

Pure arithmetic on caller-measured numbers; this module never queries a GPU
or touches a model file. The question it answers: after the model weights
and the KV cache at the target context are placed, does the free VRAM still
cover the draft weights, the draft KV/compute buffer, and the verify batch
buffer for the maximum verify width K, plus a safety margin (512 MiB by
default)? If not, speculation is "not offered".

Known trap, cited so nobody relearns it the hard way: on a 16 GB card the
combination "9792 MiB + MTP hard-OOM'd" -- a draft that looks small on
paper can still kill the server once its KV and compute buffers land on top
of a big target KV. Always count all three pieces, never just the draft
weights.

In memory-starved regimes (the caller flags direct I/O active or page-cache
churn) the answer is always "not offered" with the regime as the reason:
the machine is already short on memory, so adding speculative buffers is
not a safe suggestion.
"""

MIB = 1 << 20

DEFAULT_SAFETY_MARGIN_BYTES = 512 * MIB

# Known draft sizes. The Q8_0 file is Jin's own file, measured in bytes;
# the FP4 figures are a file-size hint range only (no conversion is done).
QWEN4_DFLASH2_Q8_0_BYTES = 431124160
QWEN4_DFLASH2_FP4_MIB_RANGE = (211, 223)

# Bytes per scalar element for the KV cache types whose size is an exact
# whole number of bytes. Anything else must be passed as a number.
KV_TYPE_BYTES = {"f32": 4, "f16": 2, "bf16": 2, "f8_e4m3": 1, "q8_0": 34 / 32.0, "q4_0": 18 / 32.0, "q4_1": 20 / 32.0,
                 "q5_0": 22 / 32.0, "q5_1": 24 / 32.0, "iq4_nl": 18 / 32.0}  # block bytes / 32 elements (ggml-common.h)


def kv_type_bytes(kv_type):
    """Bytes per KV element. Accepts a known type name or a positive number."""
    if isinstance(kv_type, str):
        try:
            return KV_TYPE_BYTES[kv_type]
        except KeyError:
            raise ValueError(
                "unknown KV type %r; pass bytes per element as a number instead"
                % (kv_type,))
    if isinstance(kv_type, bool) or not isinstance(kv_type, (int, float)):
        raise ValueError("kv_type must be a name or a number, got %r" % (kv_type,))
    if kv_type <= 0:
        raise ValueError("kv element bytes must be positive, got %r" % (kv_type,))
    return kv_type


def kv_bytes_per_token(n_layers, n_kv_heads, head_dim, kv_type):
    """KV cache bytes per token: K and V, per layer, per KV head."""
    for name, v in (("n_layers", n_layers), ("n_kv_heads", n_kv_heads),
                    ("head_dim", head_dim)):
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            raise ValueError("%s must be a positive int, got %r" % (name, v))
    return 2 * n_layers * n_kv_heads * head_dim * kv_type_bytes(kv_type)


def _non_negative(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("%s must be a number, got %r" % (name, value))
    if value < 0:
        raise ValueError("%s must be >= 0, got %r" % (name, value))
    return value


def check(free_vram_bytes, draft_weights_bytes, draft_kv_bytes,
          verify_buffer_bytes, safety_margin_bytes=DEFAULT_SAFETY_MARGIN_BYTES,
          direct_io=False, page_cache_churn=False):
    """Decide whether speculation can be offered.

    free_vram_bytes is the VRAM still free AFTER the model weights and the
    KV cache at the target context are placed (the caller measures it). The
    three draft numbers are the draft weights, the draft KV/compute buffer,
    and the verify batch buffer for the maximum K.

    Returns a dict with:
      decision   "offered" or "not offered"
      reason     one plain sentence
      numbers    every input plus needed and surplus, in bytes
    """
    numbers = {
        "free_vram": _non_negative("free_vram_bytes", free_vram_bytes),
        "draft_weights": _non_negative("draft_weights_bytes", draft_weights_bytes),
        "draft_kv": _non_negative("draft_kv_bytes", draft_kv_bytes),
        "verify_buffer": _non_negative("verify_buffer_bytes", verify_buffer_bytes),
        "safety_margin": _non_negative("safety_margin_bytes", safety_margin_bytes),
    }
    needed = (numbers["draft_weights"] + numbers["draft_kv"]
              + numbers["verify_buffer"] + numbers["safety_margin"])
    numbers["needed"] = needed
    numbers["surplus"] = numbers["free_vram"] - needed

    if direct_io:
        return {"offered": False, "decision": "not offered",
                "reason": ("direct I/O is active, a memory-starved regime; "
                           "adding draft and verify buffers is not a safe suggestion"),
                "numbers": numbers}
    if page_cache_churn:
        return {"offered": False, "decision": "not offered",
                "reason": ("the page cache is churning, a memory-starved regime; "
                           "adding draft and verify buffers is not a safe suggestion"),
                "numbers": numbers}
    if numbers["free_vram"] < needed:
        return {"offered": False, "decision": "not offered",
                "reason": ("free VRAM after model and KV is %d MiB short of the "
                           "draft weights + draft buffer + verify buffer + safety margin"
                           % ((-numbers["surplus"]) // MIB)),
                "numbers": numbers}
    return {"offered": True, "decision": "offered",
            "reason": ("free VRAM after model and KV covers draft weights, draft "
                       "buffer, verify buffer, and the safety margin with %d MiB to spare"
                       % (numbers["surplus"] // MIB)),
            "numbers": numbers}
