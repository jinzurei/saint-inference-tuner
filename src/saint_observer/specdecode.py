"""Read-only speculative-decoding counters (build step 4).

Reads the llama.cpp spec-decode counters from parsed Prometheus samples (both the
"llamacpp:spec_decode_*" spellings and the "llamacpp_spec_decode_*" spellings a proxy may
rewrite them to), computes deltas between two scrapes (counter resets are flagged, not
hidden), and derives acceptance rate, mean acceptance length, the per-position acceptance
curve and the cascade-utility ratio. This module only reads; it never changes any setting.
"""
_COUNTERS = {
    "draft_tokens": ("llamacpp:spec_decode_num_draft_tokens",
                     "llamacpp_spec_decode_num_draft_tokens",
                     "llamacpp:spec_decode_num_draft_tokens_total",
                     "llamacpp_spec_decode_num_draft_tokens_total"),
    "accepted_tokens": ("llamacpp:spec_decode_num_accepted_tokens",
                        "llamacpp_spec_decode_num_accepted_tokens",
                        "llamacpp:spec_decode_num_accepted_tokens_total",
                        "llamacpp_spec_decode_num_accepted_tokens_total"),
    "drafts": ("llamacpp:spec_decode_num_drafts",
               "llamacpp_spec_decode_num_drafts",
               "llamacpp:spec_decode_num_drafts_total",
               "llamacpp_spec_decode_num_drafts_total"),
}
_PER_POS = ("llamacpp:spec_decode_num_accepted_tokens_per_pos",
            "llamacpp_spec_decode_num_accepted_tokens_per_pos")
_NAME_TO_FIELD = {name: field for field, names in _COUNTERS.items() for name in names}
_FIELDS = ("draft_tokens", "accepted_tokens", "drafts")


def missing_counter_fields(samples):
    """Names of required aggregate counters absent from parsed Prometheus samples."""
    names = {sample.get("name") for sample in samples}
    return [field for field, spellings in _COUNTERS.items()
            if not names.intersection(spellings)]


def extract(samples):
    """Spec-decode counters out of parse_prometheus samples -> {"draft_tokens",
    "accepted_tokens", "drafts", "accepted_per_pos": {position: accepted}}."""
    out = {"draft_tokens": 0.0, "accepted_tokens": 0.0, "drafts": 0.0,
           "accepted_per_pos": {}}
    for s in samples:
        name, value = s.get("name"), s.get("value")
        field = _NAME_TO_FIELD.get(name)
        if field is not None:
            out[field] += float(value)
        elif name in _PER_POS:
            labels = s.get("labels") or {}
            pos = labels.get("position", labels.get("pos"))
            try:
                pos = int(pos)
            except (TypeError, ValueError):
                continue
            out["accepted_per_pos"][pos] = out["accepted_per_pos"].get(pos, 0.0) + float(value)
    return out


def deltas(prev, cur):
    """Counter deltas between two extract() dicts. A counter that went down is a reset
    (server restart): the later value counts as a fresh start and the counter is flagged
    in "resets"."""
    out, resets = {}, []
    for f in _FIELDS:
        p, c = float(prev.get(f, 0.0)), float(cur.get(f, 0.0))
        if c < p:
            resets.append(f)
            out[f] = c
        else:
            out[f] = c - p
    per = {}
    prev_per = prev.get("accepted_per_pos", {})
    for pos, c in cur.get("accepted_per_pos", {}).items():
        p = prev_per.get(pos, 0.0)
        if c < p:
            resets.append("accepted_per_pos[%s]" % pos)
            per[pos] = c
        else:
            per[pos] = c - p
    out["accepted_per_pos"] = per
    out["resets"] = resets
    return out


def rates(d):
    """Rates from a deltas() dict: acceptance rate (accepted / draft tokens), mean
    acceptance length (1 + accepted / drafts) and the per-position acceptance curve.
    None when the denominator is zero (no drafting happened)."""
    drafts = d.get("drafts", 0.0)
    accepted = d.get("accepted_tokens", 0.0)
    drafted = d.get("draft_tokens", 0.0)
    per = d.get("accepted_per_pos", {})
    return {"acceptance_rate": accepted / drafted if drafted else None,
            "mean_acceptance_length": 1.0 + accepted / drafts if drafts else None,
            "per_position": [(p, per[p]) for p in sorted(per)],
            "per_position_rate": [(p, per[p] / drafts) for p in sorted(per)] if drafts else None}


def cascade_utility(tokens_per_step, cost_ratio):
    """Cascade utility: tokens per step with drafting divided by the step cost ratio
    (verify step cost / plain step cost). Below 1.0, drafting slows things down."""
    if cost_ratio <= 0:
        raise ValueError("cost_ratio must be positive")
    return tokens_per_step / cost_ratio


def speeds_up(utility):
    """True when the cascade utility says drafting is a net win."""
    return utility > 1.0


def scrape_delta(prev_samples, cur_samples):
    """Two Prometheus scrapes -> deltas plus rates in one dict."""
    d = deltas(extract(prev_samples), extract(cur_samples))
    out = dict(d)
    out.update(rates(d))
    return out
