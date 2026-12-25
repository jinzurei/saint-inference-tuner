"""Looped-model planning helpers (build steps 28, 29, 30, 32).

Pure functions, standard library only. Everything here is advice or measurement
accounting; nothing applies engine flags by itself, nothing touches a model
file, and every flag name used was checked against the two reference help
files in bench/kimi-prompts/ref/ (Jin's b12977 build and the
crossover-0c602eb6 build). The two files are byte-identical, so no flag used
here is single-build: -ot/--override-tensor, -ncmoe/--n-cpu-moe and
-lm/--load-mode all appear in both.

Steps:
  28 (dedup awareness): loop_report() reports physical vs logical layers from
      the GGUF header and loop metadata; duplicate_cache_report() flags engine
      logs that show a duplicated host expert cache.
  29 (whole-layer residency): residency_plan() fills a VRAM budget with whole
      physical layers ranked by score = passes per token x bytes read per
      pass / layer bytes, looped core first. Output is a --n-cpu-moe / -ot
      argv suggestion plus the predicted resident fraction. Whole physical
      layers only, never individual experts (Jin measured individual-expert
      residency 2-3x slower).
  30 (pass-p agreement probe): agreement() computes per-position and prefix
      agreement between pass-p token lists and full-depth token lists (caller
      supplies both); recommend_draft_passes() recommends a draft pass count
      only when agreement clears a threshold, labeled "draft only, every kept
      token verified at full depth".
  32 (shorter drafts on looped models): looped_k_set() gives the K set for
      spec_policy.KPolicy when the model is looped, with the reason.
"""
import re

from . import gguf_bytes
from . import spec_policy

_LAYER_RE = re.compile(r"^blk\.(\d+)\.")

DEFAULT_AGREEMENT_THRESHOLD = 0.90
LOOPED_MAX_K = 3


def layer_index(name):
    """The physical layer index from a tensor name like blk.7.ffn_up_exps.weight, or None."""
    m = _LAYER_RE.match(name)
    return int(m.group(1)) if m else None


def physical_layers(info):
    """Bytes per physical layer from a parsed GGUF (gguf_bytes.parse_gguf result).

    Returns {"layers": {index: bytes}, "global_bytes": bytes of tensors that
    belong to no block (embeddings, output head, norms)}. Layer tensors are
    summed by unique byte ranges per layer so duplicate mappings never count
    twice.
    """
    ranges = gguf_bytes.tensor_ranges(info)
    per_layer = {}
    global_ranges = []
    for name, _kind, start, end in ranges:
        idx = layer_index(name)
        if idx is None:
            global_ranges.append((start, end))
        else:
            per_layer.setdefault(idx, []).append((start, end))
    layers = dict((idx, gguf_bytes._merge_ranges(rs)) for idx, rs in per_layer.items())
    return {"layers": layers, "global_bytes": gguf_bytes._merge_ranges(global_ranges)}


def block_count(metadata):
    """Layer count from the GGUF metadata (<arch>.block_count), or None."""
    for key, value in metadata.items():
        if key.endswith(".block_count") and isinstance(value, int):
            return value
    return None


def loop_report(info, runtime_loop=None):
    """Physical vs logical layer report for a parsed GGUF (step 28).

    Physical layers are the tensors in the file; logical layers are what a
    token traverses when the looped core [start, end) runs count passes.
    Each pass re-traverses the core, so logical = physical + (count-1) x core
    width. Returns a dict with looped, architecture, source, physical_layers,
    logical_layers, loop {start, end, count}, passes per physical layer and
    bytes per physical layer.
    """
    loop = gguf_bytes.detect_looped(info["metadata"], runtime_loop)
    phys = physical_layers(info)
    n_phys = block_count(info["metadata"])
    if n_phys is None:
        n_phys = max(phys["layers"]) + 1 if phys["layers"] else 0

    report = {
        "looped": loop["looped"],
        "architecture": loop["architecture"],
        "source": loop["source"],
        "physical_layers": n_phys,
        "logical_layers": n_phys,
        "loop": {"start": loop["start"], "end": loop["end"], "count": loop["count"]},
        "bytes_per_layer": phys["layers"],
        "global_bytes": phys["global_bytes"],
        "passes": dict((i, 1) for i in range(n_phys)),
    }
    if loop["looped"]:
        start, end, count = loop["start"], loop["end"], loop["count"]
        if isinstance(start, int) and isinstance(end, int) and isinstance(count, int):
            width = end - start
            report["logical_layers"] = n_phys + (count - 1) * width
            for i in range(start, min(end, n_phys)):
                report["passes"][i] = count
    return report


def duplicate_cache_report(log_text):
    """Flag an engine log that shows a duplicated host expert cache (step 28).

    Scans lines with gguf_bytes.parse_duplicate_cache_log_line and keeps the
    last hit, like memtruth does. Returns None when nothing suspicious, else
    the parsed record plus advice. Advice only: Saint never patches the user's
    engine; its own saint-spec build carries the fix.
    """
    hit = None
    for line in (log_text or "").splitlines():
        d = gguf_bytes.parse_duplicate_cache_log_line(line)
        if d:
            hit = d
    if hit is None:
        return None
    out = dict(hit)
    if hit["duplicate_cache"]:
        out["advice"] = (
            "your build caches each looped expert up to 3 times; PR #33130 fixes it "
            "(15.6 to 25.8 tok/s, identical output, on an L4). Saint never patches "
            "your engine; its own saint-spec build carries the fix.")
    else:
        out["advice"] = "host expert cache looks sane; no duplicate cache symptom."
    return out


def _check_layers(layers):
    seen = set()
    for l in layers:
        idx = l.get("index")
        if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0:
            raise ValueError("layer index must be a non-negative int, got %r" % (idx,))
        if idx in seen:
            raise ValueError("duplicate layer index %r" % (idx,))
        seen.add(idx)
        b = l.get("bytes")
        if not isinstance(b, (int, float)) or isinstance(b, bool) or b <= 0:
            raise ValueError("layer bytes must be a positive number, got %r" % (b,))
        p = l.get("passes", 1)
        if not isinstance(p, int) or isinstance(p, bool) or p < 1:
            raise ValueError("layer passes must be a positive int, got %r" % (p,))


def residency_plan(layers, vram_budget_bytes, bytes_read_per_pass=None):
    """Whole-layer residency planner (step 29).

    layers: one dict per physical layer, {"index": int, "bytes": int,
    "passes": int}; passes is how many times a token traverses that physical
    layer (looped core layers get the pass count, prelude and coda get 1).
    bytes_read_per_pass overrides the bytes read per pass (defaults to the
    layer's own bytes, so the score reduces to the pass count).

    score = passes x bytes read per pass / layer bytes. The VRAM budget is
    filled with whole physical layers, highest score first; ties go to the
    lower layer index. Looped core layers outrank prelude/coda, so they land
    in VRAM first. Never individual experts: Jin measured individual-expert
    residency 2-3x slower on Laplace (Dec 5).

    Returns a dict with resident and cpu layer indices, scores, the predicted
    resident fraction, and an argv suggestion: --n-cpu-moe N when the resident
    set is a contiguous suffix of the physical layers (first N layers then
    sit on CPU), otherwise -ot overrides naming the CPU layers' expert
    tensors. Advice only; applying needs a restart and approval.
    """
    layers = [dict(l) for l in layers]
    _check_layers(layers)
    if not isinstance(vram_budget_bytes, (int, float)) or isinstance(vram_budget_bytes, bool) \
            or vram_budget_bytes < 0:
        raise ValueError("vram_budget_bytes must be a non-negative number, got %r"
                         % (vram_budget_bytes,))
    for l in layers:
        read = bytes_read_per_pass if bytes_read_per_pass is not None else l["bytes"]
        if not isinstance(read, (int, float)) or isinstance(read, bool) or read <= 0:
            raise ValueError("bytes read per pass must be a positive number, got %r" % (read,))
        l["score"] = l["passes"] * read / float(l["bytes"])

    total = sum(l["bytes"] for l in layers)
    ranked = sorted(layers, key=lambda l: (-l["score"], l["index"]))
    resident, left = [], vram_budget_bytes
    for l in ranked:
        if l["bytes"] <= left:
            resident.append(l["index"])
            left -= l["bytes"]
    resident = sorted(resident)
    cpu = sorted(l["index"] for l in layers if l["index"] not in set(resident))
    resident_bytes = sum(l["bytes"] for l in layers if l["index"] in set(resident))

    n_phys = max((l["index"] for l in layers), default=-1) + 1
    if resident and resident == list(range(resident[0], n_phys)):
        argv = ["--n-cpu-moe", str(resident[0])]
        style = "--n-cpu-moe"
    elif resident:
        # llama.cpp parses -ot as <pattern>=<buffer type>,... so every
        # pattern carries its own =CPU (P27 live check: one trailing =CPU
        # after a comma list was rejected as an invalid -ot value).
        pats = ",".join(r"blk\.%d\.ffn_.*_exps=CPU" % i for i in cpu)
        argv = ["-ot", pats]
        style = "-ot"
    else:
        argv = ["--cpu-moe"]
        style = "--cpu-moe"
    return {
        "resident_indices": resident,
        "cpu_indices": cpu,
        "scores": dict((l["index"], l["score"]) for l in layers),
        "resident_bytes": resident_bytes,
        "resident_fraction": (resident_bytes / float(total)) if total else 0.0,
        "argv": argv,
        "argv_style": style,
        "note": ("whole physical layers only, never individual experts; "
                 "applying needs an engine restart and your approval"),
    }


def agreement(draft_runs, full_runs):
    """Pass-p vs full-depth token agreement probe (step 30).

    draft_runs[i] and full_runs[i] are token id lists from the same prompt:
    the first from a run at p loop passes, the second at full depth. Returns
    per-position agreement (mean indicator over runs), mean prefix-match
    length, prefix ratio, and the overall mean. Both inputs are supplied by
    the caller; this function only measures.
    """
    draft_runs, full_runs = list(draft_runs), list(full_runs)
    if len(draft_runs) != len(full_runs):
        raise ValueError("draft_runs and full_runs must have the same length")
    if not draft_runs:
        raise ValueError("need at least one paired run")
    n_pos = max((len(r) for r in draft_runs + full_runs), default=0)
    if n_pos == 0:
        raise ValueError("token lists must not be empty")

    per_position = []
    prefix_lens = []
    for j in range(n_pos):
        hits, total = 0, 0
        for d, f in zip(draft_runs, full_runs):
            if j < len(d) and j < len(f):
                total += 1
                hits += 1 if d[j] == f[j] else 0
        per_position.append(hits / float(total) if total else 0.0)
    for d, f in zip(draft_runs, full_runs):
        n = 0
        for a, b in zip(d, f):
            if a != b:
                break
            n += 1
        prefix_lens.append(n)
    overall = sum(per_position) / float(len(per_position))
    prefix_mean = sum(prefix_lens) / float(len(prefix_lens))
    return {
        "per_position": per_position,
        "overall": overall,
        "prefix_len_mean": prefix_mean,
        "prefix_ratio": prefix_mean / float(n_pos),
        "n_runs": len(draft_runs),
    }


def recommend_draft_passes(agreement_result, threshold=DEFAULT_AGREEMENT_THRESHOLD, proposed_p=None):
    """Recommend a loop-pass draft count only when agreement clears the threshold (step 30).

    agreement_result comes from agreement(); proposed_p is the candidate draft
    pass count. Labeled "draft only, every kept token verified at full depth":
    no committed token ever comes from fewer passes. When agreement is below
    the threshold the recommendation is to fall back to DFlash2/DSpark or
    n-gram drafting instead.
    """
    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool) \
            or not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1], got %r" % (threshold,))
    overall = agreement_result["overall"]
    label = "draft only, every kept token verified at full depth"
    if proposed_p is not None:
        if not isinstance(proposed_p, int) or isinstance(proposed_p, bool) or proposed_p < 1:
            raise ValueError("proposed_p must be a positive int, got %r" % (proposed_p,))
    if overall >= threshold:
        return {
            "recommend": True,
            "p": proposed_p,
            "agreement": overall,
            "threshold": threshold,
            "label": label,
            "reason": ("top-1 agreement %.3f clears the threshold %.3f; usable as a "
                       "pass-%s drafter" % (overall, threshold, proposed_p)),
        }
    return {
        "recommend": False,
        "p": None,
        "agreement": overall,
        "threshold": threshold,
        "label": label,
        "reason": ("top-1 agreement %.3f is below the threshold %.3f; fall back to "
                   "DFlash2/DSpark or n-gram drafting" % (overall, threshold)),
    }


def looped_k_set(looped, k_set=spec_policy.K_SET_DEFAULT, max_k=LOOPED_MAX_K):
    """K set for spec_policy.KPolicy when the model is looped (step 32).

    Verify cost per extra token multiplies with the pass count, so the K range
    starts lower on looped models: K in (0, 1, 2, 3), a max verify width of 4
    instead of the default 8-wide set. The R4/R5 policy finds the rest from
    the measured T(K) table. Returns (k_set, reason).
    """
    k_set = tuple(sorted(set(int(k) for k in k_set)))
    if not looped:
        return k_set, "model is not looped; default K set kept"
    trimmed = tuple(k for k in k_set if k <= max_k)
    if not trimmed or trimmed[0] != 0:
        trimmed = (0,)
    return trimmed, ("looped model: verify cost per extra token multiplies with the "
                     "pass count, so K stays short (0..%d, verify width %d); the "
                     "policy finds the rest from the measured T(K) table"
                     % (max_k, max_k + 1))
