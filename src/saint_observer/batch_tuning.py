"""Batch and thread candidate grid (build step 17).

Builds a small grid of -b/--batch-size, -ub/--ubatch-size, -t/--threads,
-tb/--threads-batch and -fa/--flash-attn candidates from the machine's core
counts and the GPU offload state, prunes it with simple rules, and returns
the top 3 for a paired A/B. Saint only proposes; the restart manager applies
behind approval.

Pruning rules:
  -ub <= -b, and -ub only from {256, 512, 1024, 2048}.
  CPU experts (--n-cpu-moe/-cmoe active): threads are the P-core count and
      the P-core count minus 1; batch threads match.
  Partial offload: threads are the P-core count and P + E, two options.
  Everything on the GPU: threads matter little, so the grid keeps 2
      candidates and leaves threads at the current value.
  -fa is offered as a single toggle candidate when it is not already "on",
      labeled "output-neutral, identity-checked" (numerics can differ, so
      the identity check decides; see knobs.py).

Ranking: a caller-supplied predict(candidate) -> tok/s drives
cost_model.rank_candidates when given; with no predictor the grid order is
kept (cost_model has no batch predictor of its own). All flag strings were
checked against bench/kimi-prompts/ref/ (both ref help files are
byte-identical, so no flag is single-build).
"""

from saint_observer import cost_model, knobs

OFFLOAD_STATES = ("gpu", "partial", "cpu_experts")

UBATCH_CHOICES = (256, 512, 1024, 2048)
BATCH_CHOICES = (1024, 2048, 4096)
MAX_CANDIDATES = 12
TOP_K = 3

LABEL = "output-neutral"
FA_LABEL = "output-neutral, identity-checked"


def _check_inputs(p_cores, e_cores, offload):
    for name, v in (("p_cores", p_cores), ("e_cores", e_cores)):
        if not isinstance(v, int) or isinstance(v, bool):
            raise ValueError("%s must be an int, got %r" % (name, v))
    if p_cores < 1:
        raise ValueError("p_cores must be >= 1, got %r" % (p_cores,))
    if e_cores < 0:
        raise ValueError("e_cores must be >= 0, got %r" % (e_cores,))
    if offload not in OFFLOAD_STATES:
        raise ValueError("offload must be one of %s, got %r"
                         % (", ".join(OFFLOAD_STATES), offload))


def _thread_options(p_cores, e_cores, offload):
    if offload == "cpu_experts":
        opts = [p_cores]
        if p_cores > 1:
            opts.append(p_cores - 1)
        return opts
    if offload == "partial":
        return sorted(set((p_cores, p_cores + e_cores)))
    return []  # all on the GPU: threads matter little, leave them alone


def _batch_pairs(offload):
    if offload == "gpu":
        return [(2048, 512), (4096, 2048)]
    # 5 batch pairs times 2 thread options leaves room for the -fa toggle
    # inside MAX_CANDIDATES.
    return [(b, ub) for b in BATCH_CHOICES for ub in UBATCH_CHOICES
            if ub <= b][:5]


def grid(p_cores, e_cores, offload, current=None):
    """The pruned candidate grid, at most MAX_CANDIDATES long.

    current: {"batch_size":..., "ubatch_size":..., "threads":...,
    "threads_batch":..., "flash_attn":...} with the server's present values;
    knobs already at the candidate value are left out of that candidate's
    delta. Candidates identical to the current config are dropped.
    """
    _check_inputs(p_cores, e_cores, offload)
    current = dict(current or {})

    def delta(kvs):
        d = dict((k, v) for k, v in kvs.items() if current.get(k) != v)
        return d or None

    candidates = []
    seen = set()
    threads = _thread_options(p_cores, e_cores, offload)
    for b, ub in _batch_pairs(offload):
        for t in (threads or [None]):
            kvs = {"batch_size": b, "ubatch_size": ub}
            if t is not None:
                kvs["threads"] = t
                kvs["threads_batch"] = t
            d = delta(kvs)
            if d is None:
                continue
            key = tuple(sorted(d.items()))
            if key in seen:
                continue
            seen.add(key)
            candidates.append({
                "knobs": d,
                "argv": knobs.render_flags(d),
                "label": LABEL,
                "reason": ("-ub %d with -b %d%s" %
                           (ub, b, ", threads pinned to %d" % t
                            if t is not None else "")),
            })

    if current.get("flash_attn") != "on":
        candidates.append({
            "knobs": {"flash_attn": "on"},
            "argv": knobs.render_flags({"flash_attn": "on"}),
            "label": FA_LABEL,
            "reason": ("flash attention on; numerics can differ, so the "
                       "identity check decides"),
        })
    return candidates[:MAX_CANDIDATES]


def rank(candidates, predict=None, keep=TOP_K):
    """Top candidates for a paired A/B. predict(candidate) -> predicted
    tok/s (or None when it does not fit); without a predictor the grid
    order is kept."""
    if predict is None or not hasattr(cost_model, "rank_candidates"):
        return list(candidates)[:keep]
    return [c for _, c in cost_model.rank_candidates(candidates, predict,
                                                     keep=keep)]


def suggest(p_cores, e_cores, offload, current=None, predict=None):
    """Grid plus the top 3 picks, ready for a paired A/B."""
    g = grid(p_cores, e_cores, offload, current=current)
    top = rank(g, predict=predict)
    return {
        "offered": bool(g),
        "grid_size": len(g),
        "candidates": top,
        "label": LABEL,
        "reason": ("%d candidates after pruning (at most %d); top %d kept for "
                   "a paired A/B" % (len(g), MAX_CANDIDATES, len(top))),
    }
