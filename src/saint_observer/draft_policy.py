"""Pick a speculative decoding config per workload class from sweep results (build step 14).

Input is a list of sweep records, one per (config, prompt, rep):

  {"config": {"spec_type": ..., "n_max": ..., "draft_file": ...},
   "prompt_id": ..., "class": ..., "decode_tps": ..., "prompt_tps": ...,
   "tokens_md5": ..., "draft_n": ..., "draft_accepted": ...}

The baseline is the config with spec_type "none". Identity comes first: a
config whose tokens_md5 differs from the baseline's md5 for any prompt of the
class is excluded with reason "output differs" (a missing prompt is excluded
too; it cannot be identity-checked). Among the remaining configs the winner
for a class is the one with the best median decode_tps, and only when it beats
the baseline median by at least min_gain_pct (3 percent by default); otherwise
the class gets "off" (spec_type none). Acceptance rate (draft_accepted /
draft_n, summed over the config's records) is reported per config.

MoE note: on a mixture-of-experts target, every extra drafted token the target
verifies pulls more experts through memory, so a speculative verify step costs
more than a plain step. Long drafts can lose even at good acceptance; short
drafts or "off" often win on MoE models.

Pure arithmetic on caller-supplied numbers; this module never measures
anything and never touches a model file.
"""

MIN_GAIN_PCT = 3.0


def _tokens_per_round(acceptance, k):
    """Expected tokens per drafting round at flat acceptance: 1 + a + a^2 +
    ... + a^K (the first token always lands; each further token needs every
    earlier draft accepted)."""
    return sum(acceptance ** i for i in range(k + 1))


def break_even_acceptance(draft_cost_ratio, k):
    """The acceptance rate below which drafting K tokens stops paying.

    Model (research report Dec 11 2026, section 4 item 2): drafting pays only
    when tokens per round grow more than time per round. One round costs
    1 + K * draft_cost_ratio plain-decode steps: the verify pass reads the
    weights once (a wide verify window is almost free), and each drafted
    token costs draft_cost_ratio of a step. Break-even is the acceptance a
    where tokens per round equal that cost, solved by bisection. Returns
    None when drafting cannot pay at this cost ratio even at 100 percent
    acceptance (draft cost ratio above 1).

    The report's anchor: about 28 percent acceptance was exactly break-even
    at 1.31 tokens per round on Chinese prose; this model puts K=1 at a
    draft cost ratio of 0.31 at break-even acceptance 0.31, the same regime.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer, got %r" % (k,))
    if isinstance(draft_cost_ratio, bool) or \
            not isinstance(draft_cost_ratio, (int, float)) or \
            not draft_cost_ratio == draft_cost_ratio or draft_cost_ratio < 0:
        raise ValueError("draft_cost_ratio must be a non-negative number, "
                         "got %r" % (draft_cost_ratio,))
    r = float(draft_cost_ratio)
    if r == 0.0:
        return 0.0
    if _tokens_per_round(1.0, k) < 1.0 + k * r:
        return None  # drafting loses even at perfect acceptance
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if _tokens_per_round(mid, k) < 1.0 + k * r:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def break_even_guard(measured_acceptance, draft_cost_ratio, k):
    """Policy decision (advice, logged as returned text): should drafting
    run at the measured acceptance rate?

    Returns {"drafting": "on"/"off", "measured_acceptance",
    "break_even_acceptance" (None when drafting never pays), "k",
    "draft_cost_ratio", "reason", "log"}. The "log" line is the text the
    caller appends to its log; this module only returns it.
    """
    if isinstance(measured_acceptance, bool) or \
            not isinstance(measured_acceptance, (int, float)) or \
            not measured_acceptance == measured_acceptance or \
            not 0.0 <= measured_acceptance <= 1.0:
        raise ValueError("measured_acceptance must be in [0, 1], got %r"
                         % (measured_acceptance,))
    be = break_even_acceptance(draft_cost_ratio, k)
    off = be is None or measured_acceptance < be
    if be is None:
        reason = ("drafting cannot pay at K=%d with a draft cost ratio of "
                  "%.3f even at 100%% acceptance (ratio above 1)"
                  % (k, draft_cost_ratio))
    elif off:
        reason = ("measured acceptance %.3f is below the break-even %.3f "
                  "for K=%d at a draft cost ratio of %.3f"
                  % (measured_acceptance, be, k, draft_cost_ratio))
    else:
        reason = ("measured acceptance %.3f is at or above the break-even "
                  "%.3f for K=%d at a draft cost ratio of %.3f"
                  % (measured_acceptance, be, k, draft_cost_ratio))
    decision = "off" if off else "on"
    return {"drafting": decision,
            "measured_acceptance": float(measured_acceptance),
            "break_even_acceptance": be,
            "draft_cost_ratio": float(draft_cost_ratio),
            "k": k,
            "reason": reason,
            "log": "draft policy: drafting %s (%s)" % (decision, reason)}


def median(xs):
    """Median of the numeric values in xs; None when there are none."""
    xs = sorted(x for x in xs
                if isinstance(x, (int, float)) and not isinstance(x, bool))
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def config_key(config):
    """A short stable label for a config dict, e.g. "draft-mtp n_max=2 mtp.gguf"."""
    parts = [str(config.get("spec_type"))]
    n_max = config.get("n_max")
    if n_max:
        parts.append("n_max=%s" % (n_max,))
    draft = config.get("draft_file")
    if draft:
        parts.append(str(draft).rstrip("/").rsplit("/", 1)[-1])
    return " ".join(parts)


def _require(record, *keys):
    for k in keys:
        if k not in record:
            raise ValueError("sweep record is missing %r: %r" % (k, record))


def _acceptance(records):
    """draft_accepted / draft_n summed over the records; None when no drafting."""
    drafted = sum(r.get("draft_n") or 0 for r in records)
    accepted = sum(r.get("draft_accepted") or 0 for r in records)
    return accepted / drafted if drafted else None


def _class_policy(cls_records, min_gain_pct):
    """One class -> (table entry, {config key: acceptance}, [exclusions])."""
    prompts = sorted(set(r["prompt_id"] for r in cls_records))
    base = [r for r in cls_records if r["config"].get("spec_type") == "none"]

    def off(reason, decode_tps=None, gain_pct=0.0, acc=None, exc=None):
        return ({"choice": {"spec_type": "none"}, "decode_tps": decode_tps,
                 "gain_pct": round(gain_pct, 2), "reason": reason},
                acc or {}, exc or [])

    if not base:
        return off("no baseline (spec_type none) records for this class")
    base_md5 = {}
    for p in prompts:
        md5s = set(r["tokens_md5"] for r in base if r["prompt_id"] == p)
        if len(md5s) != 1:
            return off("baseline output for prompt %s is not stable across "
                       "reps, so identity cannot be checked" % p)
        base_md5[p] = md5s.pop()
    base_tps = median([r["decode_tps"] for r in base])
    if base_tps is None or base_tps <= 0:
        return off("no usable baseline decode numbers for this class")

    cand = {}
    for r in cls_records:
        if r["config"].get("spec_type") == "none":
            continue
        cand.setdefault(config_key(r["config"]), {"config": r["config"],
                                                  "records": []})["records"].append(r)

    acceptance = {}
    excluded = []
    eligible = []
    for key in sorted(cand):
        records = cand[key]["records"]
        acceptance[key] = _acceptance(records)
        bad = None
        for p in prompts:
            md5s = set(r["tokens_md5"] for r in records if r["prompt_id"] == p)
            if not md5s:
                bad = "no records for prompt %s" % p
                break
            if md5s != set([base_md5[p]]):
                bad = "output differs"
                break
        if bad:
            excluded.append({"config": key, "reason": bad})
            continue
        tps = median([r["decode_tps"] for r in records])
        if tps is not None:
            eligible.append((tps, key))

    if not cand:
        return off("no speculative configs were swept for this class",
                   decode_tps=base_tps)
    if not eligible:
        return off("every swept candidate was excluded (identity check or "
                   "missing data)", decode_tps=base_tps,
                   acc=acceptance, exc=excluded)

    best_tps, best_key = max(eligible)
    gain = 100.0 * (best_tps - base_tps) / base_tps
    if gain < min_gain_pct:
        return off("best candidate %s gained %.1f%%, below the %.1f%% floor"
                   % (best_key, gain, min_gain_pct),
                   decode_tps=base_tps, gain_pct=gain,
                   acc=acceptance, exc=excluded)
    entry = {"choice": dict(cand[best_key]["config"]), "decode_tps": best_tps,
             "gain_pct": round(gain, 2),
             "reason": ("beats the baseline by %.1f%% with identical output"
                        % gain)}
    return entry, acceptance, excluded


def build_policy(records, min_gain_pct=MIN_GAIN_PCT):
    """Sweep records -> policy.

    Returns {"min_gain_pct": ..., "table": {class: {"choice", "decode_tps",
    "gain_pct", "reason"}}, "acceptance": {class: {config key: rate}},
    "excluded": {class: [{"config", "reason"}]}, "summary": plain text}.
    """
    for r in records:
        _require(r, "config", "prompt_id", "class", "tokens_md5")
    table, acceptance, excluded = {}, {}, {}
    for cls in sorted(set(r["class"] for r in records)):
        cls_records = [r for r in records if r["class"] == cls]
        entry, acc, exc = _class_policy(cls_records, min_gain_pct)
        table[cls] = entry
        acceptance[cls] = acc
        excluded[cls] = exc

    lines = ["Draft policy per workload class (identity-checked, minimum "
             "gain %.1f%%):" % min_gain_pct]
    for cls in sorted(table):
        e = table[cls]
        choice = config_key(e["choice"])
        tps = e["decode_tps"]
        line = "%s: %s (%s)" % (cls, choice, e["reason"])
        if tps is not None:
            line += "; median decode %.2f tok/s" % tps
        if e["choice"].get("spec_type") != "none":
            acc = acceptance[cls].get(config_key(e["choice"]))
            if acc is not None:
                line += "; acceptance %.3f" % acc
        lines.append(line)
        for x in excluded[cls]:
            lines.append("  excluded in %s: %s (%s)" % (cls, x["config"],
                                                        x["reason"]))
    return {"min_gain_pct": min_gain_pct, "table": table,
            "acceptance": acceptance, "excluded": excluded,
            "summary": "\n".join(lines)}
