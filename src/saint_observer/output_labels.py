"""Opt-in labels for output-changing options (build step 21).

Built on knobs.knobs_for(include_output_changing=...): anything labeled
"changes output" stays hidden unless the caller explicitly opts in. The
output-changing set is:

  KV cache quantization   -ctk/--cache-type-k and -ctv/--cache-type-v with
                          anything other than f16 (knobs.py entries).
  loop KV sharing         NOT in either ref help file in
                          bench/kimi-prompts/ref/ (the two files are
                          byte-identical), so it is listed as
                          "not in these builds" and can never be proposed.
  a different quant file  the step 20 NVFP4 hint is the only path, and it
                          never downloads, converts, or edits anything.

When the caller supplies baseline and candidate token lists, each shown
output-changing option also carries a measured quality delta: prefix
agreement, position-wise agreement, and mean KL when per-position
probability lists are given. put_default() raises rather than let any
"changes output" option into a default proposal.
"""

import math

from saint_observer import knobs

LABEL = knobs.LABEL_CHANGES  # "changes output"

# Checked against both ref help files: no loop KV sharing flag exists in
# either build Jin provided.
LOOP_KV_SHARING = {
    "name": "loop_kv_sharing",
    "label": LABEL,
    "available": False,
    "note": "not in these builds",
}

QUANT_FILE = {
    "name": "quant_file",
    "label": LABEL,
    "available": True,
    "note": ("a different quant file of the same base model; the step 20 "
             "NVFP4 hint is the only path, and it never downloads, "
             "converts, or edits anything"),
}


class OutputChangingRefused(ValueError):
    """Raised when a "changes output" option is put in a default proposal."""


def prefix_agreement(baseline_tokens, candidate_tokens):
    """Common prefix length over the longer list; 1.0 when both are empty."""
    a, b = list(baseline_tokens), list(candidate_tokens)
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    denom = max(len(a), len(b))
    return 1.0 if denom == 0 else n / float(denom)


def positionwise_agreement(baseline_tokens, candidate_tokens):
    """Fraction of equal positions over the overlap; 1.0 when both are
    empty."""
    a, b = list(baseline_tokens), list(candidate_tokens)
    n = min(len(a), len(b))
    if n == 0:
        return 1.0 if len(a) == len(b) else 0.0
    same = sum(1 for i in range(n) if a[i] == b[i])
    return same / float(n)


def _kl(p, q):
    """KL(p || q) over the union of keys; +inf when q is 0 where p is not."""
    total = 0.0
    for tok, pv in p.items():
        if pv <= 0:
            continue
        qv = q.get(tok, 0.0)
        if qv <= 0:
            return math.inf
        total += pv * math.log(pv / qv)
    return total


def mean_kl(baseline_probs, candidate_probs):
    """Mean per-position KL(baseline || candidate). Each position is a
    {token: probability} dict. Positions pair up to the shorter list."""
    n = min(len(baseline_probs), len(candidate_probs))
    if n == 0:
        return None
    vals = [_kl(baseline_probs[i], candidate_probs[i]) for i in range(n)]
    if any(math.isinf(v) for v in vals):
        return math.inf
    return sum(vals) / n


def quality_delta(baseline_tokens, candidate_tokens,
                  baseline_probs=None, candidate_probs=None):
    """The measured quality delta of a candidate against a baseline."""
    delta = {
        "prefix_agreement": prefix_agreement(baseline_tokens,
                                             candidate_tokens),
        "positionwise_agreement": positionwise_agreement(baseline_tokens,
                                                         candidate_tokens),
        "mean_kl": None,
    }
    if baseline_probs is not None and candidate_probs is not None:
        delta["mean_kl"] = mean_kl(baseline_probs, candidate_probs)
    return delta


def options(include_output_changing=False, baseline_tokens=None,
            candidate_tokens=None, baseline_probs=None,
            candidate_probs=None):
    """The option list. "changes output" entries appear only when
    include_output_changing is True, each carrying its label and, when
    token lists are supplied, the measured quality delta."""
    out = []
    for k in knobs.knobs_for(include_output_changing=include_output_changing):
        entry = dict(k)
        if not knobs.changes_output(k):
            out.append(entry)
            continue
        entry["label"] = LABEL
        if k["name"] in ("cache_type_k", "cache_type_v"):
            entry["note"] = ("any value other than f16 quantizes the KV "
                             "cache; f16 is the neutral default")
        if baseline_tokens is not None and candidate_tokens is not None:
            entry["quality_delta"] = quality_delta(
                baseline_tokens, candidate_tokens,
                baseline_probs=baseline_probs,
                candidate_probs=candidate_probs)
        out.append(entry)
    if include_output_changing:
        for extra in (LOOP_KV_SHARING, QUANT_FILE):
            entry = dict(extra)
            if entry["available"] and (baseline_tokens is not None
                                       and candidate_tokens is not None):
                entry["quality_delta"] = quality_delta(
                    baseline_tokens, candidate_tokens,
                    baseline_probs=baseline_probs,
                    candidate_probs=candidate_probs)
            out.append(entry)
    return out


def put_default(proposal, option):
    """Append option to a default proposal. Raises OutputChangingRefused
    for anything labeled "changes output"; defaults stay output-neutral."""
    if str(option.get("label", "")).startswith(LABEL):
        raise OutputChangingRefused(
            "%r changes output and can never join a default proposal; it "
            "stays opt-in" % (option.get("name"),))
    proposal.append(option)
    return proposal
