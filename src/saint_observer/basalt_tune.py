"""Basalt knob auto-tune and manual controls (t867u): the live expert
cache and the other untuned Basalt flags, tuned by Saint and settable by
hand.

The KNOBS table is the one source of truth: every tunable Basalt flag
with its name, flag, plain explanation (what / pros / cons / who, like
the hints.py LAY entries), the engine default, the safe range, the
candidate values for the bounded sweep, and a label. A knob is labeled
"lossless" only when a measured paired run showed identical output
tokens/md5 versus the same-window baseline; anything not measured that
way counts as "changes output" until measured. On NVFP4, Basalt's
adaptive expert placement can make even the baseline differ between
reps, so label_from_paired compares against the baseline rep-to-rep
variation and says so honestly.

Three uses share this table:

  auto-tune    "saint-tuner tune basalt" runs a bounded sweep
               (coordinate descent, one knob at a time from the current
               best, a paired same-window baseline before and after,
               the median over reps, gains under the noise band ignored)
               and writes a proposal. Default is advice only. --apply
               asks for an explicit approval every time, writes through
               the append-only setting file plus change log, re-measures
               and reverts by itself (logged) when there is no gain.
  manual       "saint-tuner basalt show / set / reset" validates a value
               against the safe range and saves it in the same kind of
               append-only setting store the memory setting uses; the
               Basalt launch plan honors the saved knobs.
  web UI       the same table drives the controls panel; a save goes
               through the same confirm step and the same store.

The routing flags --route-prior and --route-tail-skip alter routing:
they are always labeled "changes output" and the sweep never picks them
unless the user opts in to output-changing options.

The real sweep runner launches basalt serve under the existing memory
cap scope and benchmark paths (engines/basalt.py launch plan plus
time_to_answer.py). It needs the GPU, so the unit tests use a fake
runner; the runner interface is one callable.

Delete-nothing rule (verbatim): "nothing under the project directories
and nothing derived from measurements is ever deleted, and self-created
scratch is not deleted either. Leave it in place and let /tmp reap itself
on reboot. The rule stays absolute with zero cleanup actions."
"""
import hashlib
import json
import os
import statistics

from saint_observer import hints

ADVICE_ONLY = hints.ADVICE_ONLY
CHANGES_OUTPUT = "changes output"
LOSSLESS = "lossless"
AUTO = "auto"

# Every knob ships labeled "changes output": none has a measured paired
# identical-output run yet, and unknown counts as "changes output" until
# measured. The basis strings say exactly that (or, for the routing
# flags, that they alter routing and can never be lossless).
_UNMEASURED_BASIS = ("not measured in a paired identical-output run yet; "
                     "unknown counts as changes output until measured")
_ROUTING_BASIS = ("alters routing: always changes output; never "
                  "auto-picked unless you opt in to output-changing "
                  "options")
_NVFP4_NOTE = ("on NVFP4 the adaptive expert placement can make even the "
               "baseline differ between reps, so identity against the "
               "baseline cannot be proven there; the honest label stays "
               "changes output")


def _explain(what, pros, cons, who):
    return {"what": what, "pros": pros, "cons": cons, "who": who}


def _knob(name, flag, kind, engine_default, explain, safe_range=None,
          choices=None, candidates=(), saint_default=None,
          auto_tune=True, label=CHANGES_OUTPUT, label_basis=_UNMEASURED_BASIS,
          lo_exclusive=False):
    return {"name": name, "flag": flag, "kind": kind,
            "engine_default": engine_default,
            "saint_default": saint_default,
            "explain": explain,
            "safe_range": safe_range,
            "choices": choices,
            "candidates": tuple(candidates),
            "auto_tune": bool(auto_tune),
            "label": label, "label_basis": label_basis,
            "lo_exclusive": bool(lo_exclusive)}


KNOBS = (
    _knob(
        "adapt-every", "--adapt-every", "int", 1,
        _explain(
            "How often the adaptive expert cache re-picks which experts stay in VRAM: one round every N decode windows (1 on a server, 0 freezes the placement as loaded).",
            "A round more often follows changing routing sooner; a round less often spends less swap bandwidth.",
            "Every round costs expert-copy traffic, and 0 stops the cache from learning at all.",
            "Anyone whose experts stream from RAM or SSD; let the auto-tuner measure it on this machine."),
        safe_range=(0, 64), candidates=(0, 1, 2, 4, 8)),
    _knob(
        "adapt-swaps", "--adapt-swaps", "int", 96,
        _explain(
            "The most experts one adaptation round swaps into the main GPU (0 turns the adaptive tier off).",
            "More swaps per round lets a hot expert reach the GPU in fewer rounds.",
            "Each swap is expert bytes over the bus, so very high values can stall a decode window.",
            "Machines where the same experts stay hot for a while; the sweep finds the point where more stops paying."),
        safe_range=(0, 512), candidates=(0, 32, 96, 192, 256)),
    _knob(
        "adapt-decay", "--adapt-decay", "float", 0.85,
        _explain(
            "How fast the routing counts forget old tokens: they are multiplied by this after each adaptation round (lower forgets sooner).",
            "A lower value tracks a workload that changes topic quickly; a higher value keeps a stable placement steadier.",
            "Forget too fast and the cache churns; forget too slow and yesterday's hot experts squat in VRAM.",
            "Mixed workloads where the routing shifts over a session."),
        safe_range=(0.5, 0.99), candidates=(0.7, 0.8, 0.85, 0.9, 0.95)),
    _knob(
        "suffix-draft", "--suffix-draft", "int", 3,
        _explain(
            "Prompt lookup drafting: draft from an earlier repeat of the last N+ tokens of context when it pays (0 leaves MTP drafting only).",
            "Repetitive text (logs, code, JSON) gets extra accepted tokens for free.",
            "On text without repeats it adds lookups that do not pay.",
            "Repetitive workloads; low draft acceptance is the sign to tune it."),
        safe_range=(0, 16), candidates=(0, 3, 6, 9)),
    _knob(
        "spec", "--spec", "int", "pack drafter decides (8 with MTP)",
        _explain(
            "The speculative decoding verify window: at most N tokens verified per step (0 or 1 turns speculation off; the default lets the pack's drafter decide, 8 with MTP).",
            "A wider window accepts more tokens per step when the drafts are good; the STQ 2.75-bit pack measured faster with 12.",
            "A wider window wastes compute when acceptance is low.",
            "Anyone with measured draft acceptance; tune it together with the drafter."),
        safe_range=(0, 16), candidates=(0, 4, 8, 12, 16)),
    _knob(
        "drafter", "--drafter", "choice", "dmtp (pack dependent)",
        _explain(
            "Which drafter the pack uses: dmtp (the MTP's first token plus a DFlash 2 block), dflash2 (the plain block drafter) or mtp (the default with a layer split).",
            "Each drafter has its own acceptance pattern, so the fastest one depends on the workload.",
            "Not every drafter fits every layout (dflash2 is not available with a layer split).",
            "Anyone whose draft acceptance is low; diagnose points here."),
        choices=("dmtp", "dflash2", "mtp"),
        candidates=("dmtp", "dflash2", "mtp")),
    _knob(
        "ple-row-cache", "--ple-row-cache", "int", 1048576,
        _explain(
            "A bounded cache of fetched n-gram table rows, 90 bytes each (0 turns it off).",
            "A bigger cache turns repeated table reads into RAM hits instead of SSD reads.",
            "It costs RAM (about 90 B per row) and helps only when prompts repeat table rows.",
            "Long repeated prompts on a machine with RAM to spare."),
        safe_range=(0, 16777216),
        candidates=(0, 262144, 1048576, 4194304)),
    _knob(
        "checkpoint-pool-mib", "--checkpoint-pool-mib", "int", 4096,
        _explain(
            "The page-locked RAM every slot's conversation checkpoints share on a server, held from the start.",
            "A bigger pool keeps more conversation checkpoints, so returning to a chat skips prefill.",
            "It is held from the start, so it directly competes with the experts for the memory cap.",
            "Server use with many conversations; a single quiet chat can go lower."),
        safe_range=(0, 32768), candidates=(1024, 4096, 8192)),
    _knob(
        "pool-workers", "--pool-workers", "int", "auto",
        _explain(
            "The CPU expert pool worker count (auto: every physical core except the one the host loop spins on, adjusted for hybrid CPUs and cgroup quotas).",
            "A hand-picked count can beat auto on a CPU the auto probe reads badly.",
            "Too many workers fight the host thread and the desktop; too few leave the CPU experts slow.",
            "Unusual CPUs (hybrid, cgroup-limited) where the auto count measures badly."),
        safe_range=(1, 64), candidates=(AUTO, 4, 8, 16)),
    _knob(
        "prefill-cpu-share", "--prefill-cpu-share", "float", 0.6,
        _explain(
            "The share of the streamed prompt experts the CPU computes during prefill, 0 to 1 (0: the GPU streams them all). The engine docs say it is fixed, so the output is the same from run to run.",
            "A good split shortens long prompts: the CPU and the GPU work on the prompt at the same time.",
            "A weak CPU prefers a lower value; a wrong split makes prefill slower, and Saint has not measured a paired identical-output run yet, so it stays labeled changes output until measured.",
            "Long-prompt workloads; time to a finished answer shows the win."),
        safe_range=(0.0, 1.0), candidates=(0.0, 0.4, 0.6, 0.8, 1.0)),
    _knob(
        "kv", "--kv", "choice", "fp16 (engine); int8 (Saint, measured best)",
        _explain(
            "The KV cache storage type: fp16 (exact, most VRAM), int8 (half the VRAM; Saint's launch default and the measured best on Laplace), nvfp4 or q4_0 (about half of int8), the k8v4 and k8v5 hybrids, or fp8.",
            "Smaller KV leaves more VRAM for resident experts; int8 measured 288.7 tok/s where nvfp4 measured 268.1 on Laplace (Dec 14).",
            "Quantized KV is less exact than fp16, and k8v5 is experimental; every non-fp16 type changes output.",
            "Anyone short on VRAM; keep int8 unless a paired run on this machine says otherwise."),
        choices=("fp16", "int8", "nvfp4", "q4_0", "k8v4", "k8v5", "fp8"),
        candidates=("int8", "nvfp4", "q4_0", "k8v4"),
        saint_default="int8"),
    _knob(
        "vram-reserve-mib", "--vram-reserve-mib", "int",
        "unset (each model leaves its own spare; floor 128)",
        _explain(
            "VRAM left free on the primary GPU for graphs, scratch and the head when the expert cache auto-sizes its tier (Saint's launch default is 256).",
            "A smaller reserve leaves more VRAM for resident experts; a larger one is headroom for spikes and other programs.",
            "Below the model's floor (128 MiB) the model raises it and says so; too small can spill at the wrong moment.",
            "Experts streaming from RAM or SSD: a few hundred MiB either way moves how many experts fit on the card."),
        safe_range=(128, 4096), candidates=(128, 256, 512, 768),
        saint_default=256),
    _knob(
        "ram-reserve-mib", "--ram-reserve-mib", "int", 2048,
        _explain(
            "RAM left free for the rest of the system (0 keeps nothing and turns the RAM guard off). Saint uses 512 at caps at or above the recommended size (measured best) and 1024 below it.",
            "A smaller reserve leaves more RAM for the expert copy; 512 measured 288.7 vs 281.95 tok/s for 1024 at the 14 GiB cap (Dec 14).",
            "Too small starves the desktop when the engine fills the cap.",
            "Machines running near the memory cap; diagnose points here when experts sit on SSD."),
        safe_range=(0, 4096), candidates=(256, 512, 1024, 2048),
        saint_default="512 at or above the recommended cap, else 1024"),
    _knob(
        "max-running", "--max-running", "int", 1,
        _explain(
            "The most requests that run at once on a server (vLLM's max_num_seqs); the rest queue.",
            "Above 1 several chats or agent loops share one model without waiting in line.",
            "The slots and batch windows are sized for N at start, so more costs more memory before the first request.",
            "Multi-user or agent-loop serving; a single chat should stay at 1."),
        safe_range=(1, 64), candidates=(1, 2, 4)),
    _knob(
        "route-prior", "--route-prior", "float", "off",
        _explain(
            "Routing change: a decode window picks its k experts as if each one a GPU holds had this much added to its router logit (the weights stay the router's; the flag alone means 0.5).",
            "Fewer expert copies over the bus, so it can be faster when experts stream.",
            "It is less accurate than the model by construction: routing differs from the router's own choice.",
            "Only people who explicitly opt in to output-changing options; Saint never auto-picks it."),
        safe_range=(0.0, 16.0), candidates=(0.5, 1.0, 2.0),
        auto_tune=False, label_basis=_ROUTING_BASIS, lo_exclusive=True),
    _knob(
        "route-tail-skip", "--route-tail-skip", "int", "off",
        _explain(
            "Routing change: a decode window drops a routed expert no GPU holds when every entry naming it ranks R or lower by router weight (the flag alone means k-1; lower R drops more).",
            "Dropped experts are neither copied nor computed, so it can be faster when experts stream.",
            "It is less accurate than the model by construction: some routed experts are simply not computed.",
            "Only people who explicitly opt in to output-changing options; Saint never auto-picks it."),
        safe_range=(1, 8), candidates=(1, 2, 3),
        auto_tune=False, label_basis=_ROUTING_BASIS),
)


def knob_names():
    """Every knob name in table order."""
    return [k["name"] for k in KNOBS]


def get_knob(name):
    """The knob entry for name (dashes or underscores), or a plain
    ValueError listing the valid names."""
    key = str(name or "").strip().lower().replace("_", "-")
    for knob in KNOBS:
        if knob["name"] == key:
            return knob
    raise ValueError("unknown Basalt knob %r; the knobs are: %s"
                     % (name, ", ".join(knob_names())))


def safe_range_text(knob):
    """The safe range as plain text for show and the web UI."""
    if knob.get("choices"):
        return "one of: " + ", ".join(knob["choices"])
    lo, hi = knob["safe_range"]
    left = "above %g" % lo if knob.get("lo_exclusive") else "%g" % lo
    return "%s to %g" % (left, hi)


def validate_value(knob, raw):
    """Validate a user or sweep value against the knob's safe range.

    Returns the normalized value (int, float, or a choice string; AUTO
    for the knobs that take it). Raises ValueError with a plain message
    naming the safe range."""
    if isinstance(raw, str):
        text = raw.strip()
        if text.lower() == AUTO:
            if knob["name"] in ("pool-workers",) or \
                    knob["engine_default"] in ("auto", "off"):
                return AUTO
            raise ValueError("%s has no auto value; the safe range is %s"
                             % (knob["name"], safe_range_text(knob)))
        if knob.get("choices"):
            for choice in knob["choices"]:
                if text.lower() == choice:
                    return choice
            raise ValueError("%s must be %s; got %r"
                             % (knob["name"], safe_range_text(knob), raw))
        try:
            number = float(text)
        except ValueError:
            raise ValueError("%s must be a number in the safe range %s; "
                             "got %r" % (knob["name"],
                                         safe_range_text(knob), raw)
                             ) from None
    elif isinstance(raw, bool):
        raise ValueError("%s must be a number in the safe range %s; got "
                         "%r" % (knob["name"], safe_range_text(knob), raw))
    elif isinstance(raw, (int, float)):
        number = float(raw)
    else:
        raise ValueError("%s must be a number in the safe range %s; got "
                         "%r" % (knob["name"], safe_range_text(knob), raw))
    if knob.get("choices"):
        raise ValueError("%s must be %s; got %r"
                         % (knob["name"], safe_range_text(knob), raw))
    lo, hi = knob["safe_range"]
    under = number <= lo if knob.get("lo_exclusive") else number < lo
    if under or number > hi:
        raise ValueError("%s must be in the safe range %s; got %g"
                         % (knob["name"], safe_range_text(knob), number))
    if knob["kind"] == "int":
        if not float(number).is_integer():
            raise ValueError("%s takes whole numbers; got %g"
                             % (knob["name"], number))
        return int(number)
    return float(number)


def format_value(value):
    """A knob value for display and argv (ints without a point)."""
    if value is None:
        return AUTO
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    return "%g" % value if isinstance(value, float) else str(value)


# ---------------------------------------------------------------------------
# Output labels: lossless only on a measured paired identical run
# ---------------------------------------------------------------------------

def label_from_paired(baseline_md5s, candidate_md5s):
    """The output label for a candidate, from paired run hashes.

    baseline_md5s and candidate_md5s are the output tokens/md5 of each
    rep (None entries allowed: unmeasured). "lossless" only when every
    baseline rep and every candidate rep produced the same hash. When
    the baseline reps disagree (NVFP4's adaptive placement can do that),
    identity cannot be proven and the honest label is "changes output"
    with the note saying why. Returns (label, basis)."""
    base = [m for m in (baseline_md5s or []) if m]
    cand = [m for m in (candidate_md5s or []) if m]
    if not base or not cand:
        return CHANGES_OUTPUT, _UNMEASURED_BASIS
    if len(set(base)) > 1:
        return CHANGES_OUTPUT, _NVFP4_NOTE
    if len(set(cand)) == 1 and cand[0] == base[0]:
        return LOSSLESS, ("verified identical output tokens/md5 versus "
                          "the same-window baseline in a paired run")
    return CHANGES_OUTPUT, ("the candidate output differed from the "
                            "same-window baseline in a paired run")


def with_labels(measurements):
    """The knob table with labels upgraded from measured paired runs.

    measurements maps a knob name to {"baseline_md5s": [...],
    "candidate_md5s": [...]}; a knob with no entry keeps its shipped
    label (unknown counts as changes output)."""
    measurements = measurements or {}
    out = []
    for knob in KNOBS:
        k = dict(knob)
        m = measurements.get(k["name"])
        if m:
            label, basis = label_from_paired(m.get("baseline_md5s"),
                                             m.get("candidate_md5s"))
            # the routing flags can never be lossless
            if not k["auto_tune"] and label == LOSSLESS:
                label, basis = CHANGES_OUTPUT, _ROUTING_BASIS
            k["label"] = label
            k["label_basis"] = basis
        out.append(k)
    return out


# ---------------------------------------------------------------------------
# The settings store (append-only, like the memory setting)
# ---------------------------------------------------------------------------

KNOB_SETTING_FILE = "basalt-knobs.jsonl"
KNOB_LOG_FILE = "basalt-knobs-log.jsonl"
SETTING_KIND = "saint-basalt-knob"


def knob_setting_path(state_dir=None):
    """The append-only Basalt knob setting file in the state directory."""
    from saint_observer import statelog
    return os.path.join(state_dir or statelog.state_dir(),
                        KNOB_SETTING_FILE)


def knob_log_path(state_dir=None):
    from saint_observer import statelog
    return os.path.join(state_dir or statelog.state_dir(), KNOB_LOG_FILE)


def saved_knobs(state_dir=None):
    """The latest saved value per knob, {name: value}; a value of None
    means back to auto. Unknown names in the file are skipped. Read-only;
    a malformed file raises ValueError with a plain message."""
    from saint_observer import profile_store
    path = knob_setting_path(state_dir)
    try:
        entries = profile_store.ProfileStore(path).entries()
    except ValueError as e:
        raise ValueError("the saved Basalt knob file %s could not be "
                         "read (%s); Saint never rewrites it, so look "
                         "at it yourself" % (path, e)) from None
    out = {}
    for e in entries:
        if not isinstance(e, dict) or e.get("kind") != SETTING_KIND:
            continue
        name = e.get("knob")
        try:
            knob = get_knob(name)
        except ValueError:
            continue
        value = e.get("value")
        out[knob["name"]] = None if value is None \
            else validate_value(knob, value)
    return out


def save_knob(name, value, old_value, state_dir=None, iso=None, via="set"):
    """Append a knob setting and log the change with old and new values.

    value None means back to auto (reset). Append-only writes only
    (profile_store append plus a statelog JSONL line): nothing is
    overwritten, nothing is deleted. Callers gate this behind an
    explicit approval."""
    from saint_observer import apply as _apply
    from saint_observer import profile_store, statelog
    knob = get_knob(name)
    if value is not None:
        value = validate_value(knob, value)
        if value == AUTO:
            value = None                # auto means: no flag, like reset
    if old_value is not None:
        old_value = validate_value(knob, old_value)
        if old_value == AUTO:
            old_value = None
    iso = iso or _apply.utc_iso()
    sdir = state_dir or statelog.state_dir()
    os.makedirs(sdir, exist_ok=True)
    rec = {"schema": 1, "kind": SETTING_KIND, "ts": iso,
           "knob": knob["name"], "value": value,
           "old_value": old_value, "via": via,
           "source": "saint-tuner basalt"}
    spath = knob_setting_path(sdir)
    profile_store.ProfileStore(spath).append(rec)
    log_rec = {"schema": 1, "ts": iso, "event": "basalt-knob-%s" % via,
               "knob": knob["name"], "old_value": old_value,
               "new_value": value, "setting_file": spath}
    lpath = knob_log_path(sdir)
    statelog.append_jsonl(lpath, log_rec)
    return {"setting_path": spath, "log_path": lpath, "ts": iso,
            "knob": knob["name"], "old_value": old_value,
            "new_value": value, "via": via}


# ---------------------------------------------------------------------------
# The launch argv
# ---------------------------------------------------------------------------

def knob_flags(saved):
    """The argv tokens for the saved knobs ({name: value}); a value of
    None (auto) adds no flag. Sorted by knob name for a stable argv."""
    flags = []
    for name in sorted((saved or {}).keys()):
        value = saved[name]
        if value is None or value == AUTO:
            continue
        knob = get_knob(name)
        flags += [knob["flag"], format_value(value)]
    return flags


def apply_knobs_to_argv(serve_argv, saved):
    """The serve argv with the saved knobs honored.

    A flag already present (--kv, --vram-reserve-mib, --ram-reserve-mib,
    the pack's --spec extra) gets its value replaced at its last
    occurrence; any other knob flag is appended. Returns a new list."""
    argv = list(serve_argv)
    for name in sorted((saved or {}).keys()):
        value = saved[name]
        if value is None or value == AUTO:
            continue
        knob = get_knob(name)
        flag = knob["flag"]
        text = format_value(value)
        idx = None
        for i, token in enumerate(argv):
            if token == flag:
                idx = i
        if idx is not None and idx + 1 < len(argv):
            argv[idx + 1] = text
        else:
            argv += [flag, text]
    return argv


# ---------------------------------------------------------------------------
# The bounded sweep (coordinate descent)
# ---------------------------------------------------------------------------

DEFAULT_REPS = 3
DEFAULT_NOISE_FRAC = 0.02
RANK_TTA = "time to answer (measured)"
RANK_TPS = "tok/s; time to answer not measured"


def _median(values):
    vals = [float(v) for v in values
            if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return statistics.median(vals) if vals else None


def summarize_reps(recs):
    """One summary over a knob setting's reps: median time to answer,
    median tok/s, and the output hashes (for the label)."""
    recs = [r for r in recs if isinstance(r, dict)]
    md5s = [r.get("output_md5") for r in recs]
    known = [m for m in md5s if m]
    return {"reps": len(recs),
            "tta_seconds": _median([r.get("tta_seconds") for r in recs]),
            "tok_per_s": _median([r.get("tok_per_s") for r in recs]),
            "output_md5s": md5s,
            "identical_across_reps": (len(set(known)) <= 1
                                      if known else None)}


def _better(candidate, best, use_tta, noise_frac):
    """True when candidate beats best by more than the noise band."""
    if use_tta:
        a, b = candidate.get("tta_seconds"), best.get("tta_seconds")
        if a is None or b is None:
            return False
        return a < b * (1.0 - noise_frac)
    a, b = candidate.get("tok_per_s"), best.get("tok_per_s")
    if a is None or b is None:
        return False
    return a > b * (1.0 + noise_frac)


def _gain_frac(candidate, best, use_tta):
    if use_tta:
        a, b = candidate.get("tta_seconds"), best.get("tta_seconds")
        if a is None or b in (None, 0):
            return None
        return (b - a) / b
    a, b = candidate.get("tok_per_s"), best.get("tok_per_s")
    if a is None or b in (None, 0):
        return None
    return (a - b) / b


def coordinate_descent(runner, knobs=None, reps=DEFAULT_REPS,
                       noise_frac=DEFAULT_NOISE_FRAC, start=None,
                       include_output_changing=False):
    """The bounded sweep: one knob at a time from the current best.

    runner(overrides, rep_index) -> one measurement dict with
    tta_seconds (or None), tok_per_s (or None) and output_md5 (or
    None). The baseline (empty overrides) is measured before and after
    the sweep as the paired same-window reference, medians are over
    reps, and a candidate counts only when it beats the current best by
    more than noise_frac. The best is picked by time to answer when the
    baseline was measured that way, else tok/s. The routing knobs
    (auto_tune False) are swept only with include_output_changing=True.

    Returns the proposal dict; nothing is written or applied here.
    """
    if not callable(runner):
        raise ValueError("the sweep needs a runner callable")
    if isinstance(reps, bool) or not isinstance(reps, int) or reps < 1:
        raise ValueError("reps must be a whole number of at least 1")
    if knobs is not None:
        sweep = [get_knob(k) for k in knobs]
    else:
        sweep = [k for k in KNOBS
                 if k["auto_tune"] or include_output_changing]
    current = dict(start or {})

    def measure(overrides):
        return summarize_reps([runner(dict(overrides), r)
                               for r in range(reps)])

    baseline = measure(current if start else {})
    use_tta = baseline.get("tta_seconds") is not None
    best = baseline
    tried = []
    for knob in sweep:
        name = knob["name"]
        cur_value = current.get(name)
        adopted = None
        for cand in knob["candidates"]:
            if cur_value is not None and cand == cur_value:
                continue
            if cand == AUTO:
                if cur_value is None:
                    continue
                trial = {k: v for k, v in current.items() if k != name}
            else:
                trial = dict(current)
                trial[name] = cand
            res = measure(trial)
            gain = _gain_frac(res, best, use_tta)
            tried.append({"knob": name, "value": cand,
                          "tta_seconds": res.get("tta_seconds"),
                          "tok_per_s": res.get("tok_per_s"),
                          "gain_frac": (round(gain, 4)
                                        if gain is not None else None)})
            if _better(res, best, use_tta, noise_frac) and \
                    (adopted is None or
                     _better(res, adopted[1], use_tta, 0.0)):
                adopted = (cand, res, trial)
        if adopted is not None:
            current = adopted[2]
            best = adopted[1]
    baseline_after = measure(current if start else {})
    drift = _gain_frac(baseline_after, baseline, use_tta)
    label, label_basis = label_from_paired(
        baseline.get("output_md5s"), best.get("output_md5s"))
    winner = dict(best)
    winner["overrides"] = dict(current)
    return {"schema": 1, "kind": "saint-basalt-tune-proposal",
            "engine": "basalt",
            "overrides": dict(current),
            "baseline": baseline, "baseline_after": baseline_after,
            "baseline_drift_frac": (round(drift, 4)
                                    if drift is not None else None),
            "winner": winner,
            "tried": tried,
            "ranked_by": RANK_TTA if use_tta else RANK_TPS,
            "reps": reps, "noise_frac": noise_frac,
            "near_optimal": not current,
            "label": label, "label_basis": label_basis,
            "include_output_changing": bool(include_output_changing),
            "advice": ADVICE_ONLY}


def write_proposal(proposal, state_dir=None, iso=None):
    """Write the proposal as a fresh, uniquely named JSON file in the
    state directory (created exclusively, never overwritten). Returns
    the path."""
    from saint_observer import apply as _apply
    from saint_observer import statelog
    iso = iso or _apply.utc_iso()
    sdir = state_dir or statelog.state_dir()
    os.makedirs(sdir, exist_ok=True)
    stamp = "".join(c for c in iso if c.isdigit()) or "nodate"
    rec = dict(proposal)
    rec["ts"] = iso
    n = 0
    while True:
        suffix = "" if n == 0 else "-%d" % n
        path = os.path.join(sdir, "basalt-tune-proposal-%s%s.json"
                            % (stamp, suffix))
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                         0o644)
        except FileExistsError:
            n += 1
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=2, sort_keys=True)
            f.write("\n")
        return path


def render_proposal(proposal, path=None):
    """The proposal as plain text (advice only)."""
    lines = ["Saint Basalt auto-tune proposal", ""]
    base = proposal.get("baseline") or {}
    win = proposal.get("winner") or {}
    use_tta = proposal.get("ranked_by") == RANK_TTA

    def fmt(rec):
        if use_tta:
            return "%.2f s to a finished answer" % rec["tta_seconds"] \
                if rec.get("tta_seconds") is not None else "not measured"
        return "%.2f tok/s" % rec["tok_per_s"] \
            if rec.get("tok_per_s") is not None else "not measured"

    lines.append("ranked by: %s (median over %d reps, noise band %.0f%%)"
                 % (proposal.get("ranked_by"), proposal.get("reps", 0),
                    proposal.get("noise_frac", 0) * 100.0))
    lines.append("same-window baseline: %s" % fmt(base))
    after = proposal.get("baseline_after") or {}
    drift = proposal.get("baseline_drift_frac")
    lines.append("baseline re-measured after the sweep: %s%s"
                 % (fmt(after),
                    (" (drift %+.1f%%)" % (drift * 100.0))
                    if drift is not None else ""))
    overrides = proposal.get("overrides") or {}
    if not overrides:
        lines.append("")
        lines.append("already near optimal: no knob beat the baseline "
                     "by more than the noise band, so nothing is "
                     "proposed")
    else:
        lines.append("")
        lines.append("proposed settings (best: %s):" % fmt(win))
        for name in sorted(overrides):
            lines.append("  %s = %s" % (name, format_value(overrides[name])))
    lines.append("label: %s (%s)" % (proposal.get("label"),
                                     proposal.get("label_basis")))
    if path:
        lines.append("proposal written to %s" % path)
    lines.append("")
    lines.append(ADVICE_ONLY)
    lines.append("apply it: saint-tuner tune basalt --apply (shows the "
                 "exact change and asks for your y first; it is logged "
                 "and reversible, re-measured after the apply, and "
                 "reverted by itself when there is no gain)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Applying a proposal (approval-gated, logged, reversible, re-measured)
# ---------------------------------------------------------------------------

class TuneIo:
    """Injectable seams for tune --apply: the terminal, the state
    directory and the re-measure callable. Tests replace every one of
    them; the defaults touch the real machine read-only except the
    gated write."""

    def __init__(self, state_dir=None, has_tty=None, ask=None,
                 measure=None, environ=None):
        self.state_dir = state_dir      # None: statelog.state_dir()
        self.has_tty = has_tty          # () -> bool
        self.ask = ask                  # (prompt) -> answer str or None
        self.environ = environ          # None: os.environ
        # measure(overrides) -> {"tta_seconds": ..., "tok_per_s": ...};
        # injectable. None: no re-measure.
        self.measure = measure

    def tty_present(self):
        if self.has_tty is not None:
            return bool(self.has_tty())
        import sys
        try:
            return sys.stdin.isatty()
        except (ValueError, OSError):
            return False

    def ask_user(self, prompt):
        if self.ask is not None:
            return self.ask(prompt)
        try:
            return input(prompt)
        except (EOFError, OSError):
            return None


def apply_proposal(proposal, io, out_lines, approved_already=False):
    """Apply a proposal's winning overrides behind an explicit approval.

    Every knob is written through save_knob (append-only setting file
    plus change log, old and new values recorded). After the write the
    change is re-measured through io.measure when the caller supplied
    one: kept when it measured better than the baseline, reverted (and
    logged, both directions) when it did not. Returns the outcome dict.
    out_lines collects the plain-words report lines."""
    from saint_observer import apply as _apply
    overrides = dict((proposal or {}).get("overrides") or {})
    if not overrides:
        out_lines.append("nothing to apply: the sweep found no knob "
                         "that beat the baseline by more than the "
                         "noise band")
        return {"applied": False, "reason": "already near optimal"}
    old = saved_knobs(io.state_dir)
    out_lines.append("the exact change:")
    for name in sorted(overrides):
        out_lines.append("  %s: %s -> %s"
                         % (name,
                            AUTO if old.get(name) is None
                            else format_value(old.get(name)),
                            format_value(overrides[name])))
    if not approved_already:
        if not io.tty_present():
            out_lines.append("refused: applying needs an interactive "
                             "terminal answer; nothing was written.")
            return {"applied": False, "reason": "no terminal"}
        answer = io.ask_user("Apply these Basalt settings? [y/N] ")
        if not _apply.approved(answer):
            out_lines.append("Not applied. Nothing was written.")
            return {"applied": False, "reason": "not approved"}
    records = []
    for name in sorted(overrides):
        records.append(save_knob(name, overrides[name], old.get(name),
                                 state_dir=io.state_dir, via="tune-apply"))
    out_lines.append("Applied and logged (old and new values in %s)."
                     % records[-1]["log_path"])
    outcome = {"applied": True, "records": records, "kept": None,
               "reverted": False}
    if io.measure is None:
        out_lines.append("re-measure it yourself (saint-tuner tune "
                         "basalt again); Saint keeps the change until a "
                         "measurement says otherwise")
        return outcome
    try:
        measured = io.measure(dict(overrides))
    except Exception as e:
        out_lines.append("the re-measure failed (%s); the change stays "
                         "and is logged; measure it yourself" % e)
        return outcome
    use_tta = proposal.get("ranked_by") == RANK_TTA
    baseline = proposal.get("baseline") or {}
    key = "tta_seconds" if use_tta else "tok_per_s"
    new_val = (measured or {}).get(key)
    old_val = baseline.get(key)
    better = isinstance(new_val, (int, float)) and \
        not isinstance(new_val, bool) and \
        isinstance(old_val, (int, float)) and \
        not isinstance(old_val, bool) and \
        (new_val < old_val if use_tta else new_val > old_val)
    outcome["measured"] = measured
    if better:
        outcome["kept"] = True
        out_lines.append("Re-measured: %s, better than the baseline %s; "
                         "the change is kept (and was logged, and can "
                         "be rolled back)."
                         % (format_value(new_val), format_value(old_val)))
        return outcome
    for name in sorted(overrides):
        save_knob(name, old.get(name), overrides[name],
                  state_dir=io.state_dir, via="tune-revert")
    outcome["kept"] = False
    outcome["reverted"] = True
    out_lines.append("Re-measured: %s, not better than the baseline %s, "
                     "so the change was reverted by itself and both "
                     "directions are logged."
                     % (format_value(new_val), format_value(old_val)))
    return outcome


# ---------------------------------------------------------------------------
# The real runner (needs the GPU; the unit tests use a fake runner)
# ---------------------------------------------------------------------------

class RealRunner:
    """The sweep runner for a real machine: launches basalt serve under
    the existing memory cap scope with the trial knobs on the launch
    argv (engines/basalt.py launch plan), waits for health, benchmarks
    with the same-window prompts and time_to_answer.py, and stops the
    scope again.

    This path needs the GPU and the user's Basalt build, so no unit
    test starts it; the tests inject a fake runner. Nothing here is
    enabled on boot, and the scope is stopped after each measurement.
    """

    def __init__(self, pack_path, port=None, basalt_dir=None, python=None,
                 log_dir=None, prompts=None, max_new=64, popen=None,
                 post_json=None, sleep=None, environ=None):
        self.pack_path = pack_path
        self.port = port
        self.basalt_dir = basalt_dir
        self.python = python
        self.log_dir = log_dir
        self.prompts = list(prompts or
                            ["Write a small SVG of a circle, then the "
                             "same as JavaScript canvas code."])
        self.max_new = int(max_new)
        self.popen = popen            # injectable; default subprocess.Popen
        self.post_json = post_json    # injectable; default urllib POST
        self.sleep = sleep            # injectable; default time.sleep
        self.environ = environ

    def __call__(self, overrides, rep):
        import subprocess
        import time
        from saint_observer import time_to_answer
        from saint_observer.engines import basalt as basalt_engine
        popen = self.popen or subprocess.Popen
        sleep = self.sleep or time.sleep
        plan = basalt_engine.launch_plan(
            self.pack_path, port=self.port, basalt_dir=self.basalt_dir,
            python=self.python, log_dir=self.log_dir,
            environ=self.environ, knobs=overrides)
        if not plan.get("ok"):
            raise RuntimeError("the launch plan refused: %s"
                               % plan.get("reason"))
        port = plan.get("port") or basalt_engine.SPEC.default_port
        logf = open(plan["stdout_log"], "ab")
        proc = popen(plan["argv"], stdout=logf,
                     stderr=subprocess.STDOUT)
        logf.close()                        # the child keeps its own handle
        try:
            self._wait_health(port, sleep)
            recs = []
            md5 = hashlib.md5()
            for prompt in self.prompts:
                resp, wall_s = self._one_prompt(port, prompt)
                recs.append(time_to_answer.from_openai_response(
                    resp, wall_s=wall_s))
                text = ""
                choices = (resp or {}).get("choices") or []
                if choices and isinstance(choices[0], dict):
                    msg = choices[0].get("message") or {}
                    text = msg.get("content") or choices[0].get("text") \
                        or ""
                md5.update(text.encode("utf-8", "replace"))
            med = time_to_answer.median_records(recs)
            return {"tta_seconds": med.get("total_s"),
                    "tok_per_s": med.get("decode_tps"),
                    "output_md5": md5.hexdigest()}
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except Exception:
                proc.kill()

    def _wait_health(self, port, sleep, tries=240):
        import urllib.request
        url = "http://127.0.0.1:%d/health" % port
        for _ in range(tries):
            try:
                with urllib.request.urlopen(url, timeout=2) as r:
                    data = json.loads(r.read().decode("utf-8", "replace"))
                if data.get("loaded"):
                    return
            except Exception:
                pass
            sleep(0.5)
        raise RuntimeError("basalt serve did not become healthy")

    def _one_prompt(self, port, prompt):
        import time
        import urllib.request
        body = json.dumps({"prompt": prompt, "max_tokens": self.max_new,
                           "temperature": 0}).encode("utf-8")
        req = urllib.request.Request(
            "http://127.0.0.1:%d/v1/completions" % port, data=body,
            headers={"Content-Type": "application/json"}, method="POST")
        if self.post_json is not None:
            return self.post_json(req)
        start = time.monotonic()
        with urllib.request.urlopen(req, timeout=600) as r:
            resp = json.loads(r.read().decode("utf-8", "replace"))
        return resp, time.monotonic() - start


# ---------------------------------------------------------------------------
# The saint-tuner tune and saint-tuner basalt commands
# ---------------------------------------------------------------------------


def _basalt_error_os_notes(err, os_sensor=None):
    """Print the existing Basalt OS explanation after a bad-input error."""
    from saint_observer import oslayer
    sensor = os_sensor if os_sensor is not None else oslayer.detect()
    print("\n".join(oslayer.engine_notes(sensor, ("basalt",))), file=err)


def cmd_tune(args, out=None, err=None, io=None, runner=None,
             os_sensor=None):
    """The saint-tuner tune command. "tune basalt" runs the bounded
    sweep and writes a proposal (advice only); --apply applies the
    winning settings after an explicit y (or --yes), logged and
    reversible, re-measured and reverted by itself when there is no
    gain. Exit 0 ok, 2 bad input or a refusal."""
    import sys
    out = out if out is not None else sys.stdout
    err = err if err is not None else sys.stderr
    target = getattr(args, "target", None)
    if target != "basalt":
        print("error: the only tuning target so far is 'basalt'",
              file=err)
        _basalt_error_os_notes(err, os_sensor)
        return 2
    os_notes = None
    os_name = None
    if os_sensor is not None:
        from saint_observer import oslayer
        os_name = os_sensor.get("os", "unknown") \
            if isinstance(os_sensor, dict) else "unknown"
        os_notes = oslayer.engine_notes(os_sensor, ("basalt",))
        features = os_sensor.get("features", {}) \
            if isinstance(os_sensor, dict) else {}
        support = features.get("basalt", "unknown") \
            if isinstance(features, dict) else "unknown"
        if os_name == "unknown" or support is not True:
            if os_name == "unknown" or support not in (False, True):
                reason = oslayer.UNKNOWN_PHRASE
            else:
                reason = "Basalt support is not available on this machine."
            if getattr(args, "json", False):
                print(json.dumps({"os": os_name, "os_notes": os_notes,
                                  "status": "not_run", "reason": reason},
                                 indent=2, sort_keys=True), file=out)
            else:
                print("\n".join(os_notes), file=out)
                print("Basalt tuning was not started: %s" % reason, file=out)
            return 2
    io = io or TuneIo()
    reps = int(getattr(args, "reps", DEFAULT_REPS) or DEFAULT_REPS)
    noise = float(getattr(args, "noise", DEFAULT_NOISE_FRAC)
                  or DEFAULT_NOISE_FRAC)
    include_oc = bool(getattr(args, "include_output_changing", False))
    knobs = getattr(args, "knobs", None)
    if knobs:
        knobs = [k.strip() for k in str(knobs).split(",") if k.strip()]
    if runner is None:
        pack = getattr(args, "pack", None)
        if not pack:
            print("error: a real sweep needs --pack PATH to the .basalt "
                  "pack to serve (it launches basalt serve under the "
                  "memory cap scope, one trial at a time)", file=err)
            _basalt_error_os_notes(err, os_sensor)
            return 2
        runner = RealRunner(pack, port=getattr(args, "port", None),
                            log_dir=getattr(args, "log_dir", None),
                            environ=io.environ)
    try:
        proposal = coordinate_descent(
            runner, knobs=knobs, reps=reps, noise_frac=noise,
            include_output_changing=include_oc)
    except ValueError as e:
        print("error: %s" % e, file=err)
        _basalt_error_os_notes(err, os_sensor)
        return 2
    path = write_proposal(proposal, state_dir=io.state_dir)
    if getattr(args, "json", False):
        result = dict(proposal)
        if os_notes is not None:
            result["os"] = os_name
            result["os_notes"] = os_notes
        print(json.dumps(result, indent=2, sort_keys=True), file=out)
    else:
        text = render_proposal(proposal, path=path)
        if os_notes is not None:
            text += "\n\n" + "\n".join(os_notes)
        print(text, file=out)
    if not getattr(args, "apply", False):
        return 0
    lines = []
    if io.measure is None:
        io.measure = lambda ov: summarize_reps(
            [runner(dict(ov), r) for r in range(reps)])
    result = apply_proposal(
        proposal, io, lines,
        approved_already=bool(getattr(args, "yes", False)))
    for line in lines:
        print(line, file=err if getattr(args, "json", False) else out)
    return 0 if result.get("applied") else 2


def show_rows(state_dir=None):
    """One display row per knob: current value, auto value, engine
    default, safe range and label."""
    saved = saved_knobs(state_dir)
    rows = []
    for knob in KNOBS:
        current = saved.get(knob["name"])
        auto = knob["saint_default"] \
            if knob["saint_default"] is not None else knob["engine_default"]
        rows.append({"name": knob["name"], "flag": knob["flag"],
                     "current": (format_value(current)
                                 if current is not None else AUTO),
                     "current_is_auto": current is None,
                     "auto": (format_value(auto)
                              if not isinstance(auto, str) else auto),
                     "engine_default": (format_value(knob["engine_default"])
                                        if not isinstance(
                                            knob["engine_default"], str)
                                        else knob["engine_default"]),
                     "safe_range": safe_range_text(knob),
                     "label": knob["label"],
                     "label_basis": knob["label_basis"],
                     "explain": knob["explain"],
                     "auto_tune": knob["auto_tune"]})
    return rows


def render_show(rows):
    lines = ["Basalt knobs (saint-tuner basalt set NAME VALUE, "
             "reset NAME back to auto)", ""]
    for r in rows:
        cur = r["current"] + ("" if not r["current_is_auto"] else "")
        lines.append("%s (%s)" % (r["name"], r["flag"]))
        lines.append("  current: %s%s | auto: %s | engine default: %s"
                     % (cur, "" if not r["current_is_auto"] else " (auto)",
                        r["auto"], r["engine_default"]))
        lines.append("  safe range: %s | label: %s"
                     % (r["safe_range"], r["label"]))
        lines.append("  %s" % r["explain"]["what"])
    lines.append("")
    lines.append(ADVICE_ONLY + "; set and reset ask for your y, log the "
                 "old and new values, and every Basalt launch plan Saint "
                 "prints honors the saved knobs")
    return "\n".join(lines)


def cmd_basalt(args, out=None, err=None, io=None, os_sensor=None,
               include_os_notes=True):
    """The saint-tuner basalt command: manual knob controls.

    show lists every knob (current value, auto value, engine default,
    safe range, label). set NAME VALUE and reset NAME validate against
    the safe range, show the exact change, ask y/N on a real terminal
    every time (or --yes), and write through the append-only setting
    file plus change log. Exit 0 ok, 2 bad input or a refusal."""
    import sys
    out = out if out is not None else sys.stdout
    err = err if err is not None else sys.stderr
    io = io or TuneIo()
    action = getattr(args, "basalt_action", None) or "show"
    if action == "show":
        try:
            rows = show_rows(io.state_dir)
        except ValueError as e:
            print("error: %s" % e, file=err)
            _basalt_error_os_notes(err, os_sensor)
            return 2
        if getattr(args, "json", False):
            print(json.dumps({"knobs": rows, "advice": ADVICE_ONLY},
                             indent=2, sort_keys=True), file=out)
        else:
            text = render_show(rows)
            if include_os_notes:
                from saint_observer import oslayer
                sensor = os_sensor if os_sensor is not None else oslayer.detect()
                text += "\n\n" + "\n".join(
                    oslayer.engine_notes(sensor, ("basalt",)))
            print(text, file=out)
        return 0
    name = getattr(args, "name", None)
    try:
        knob = get_knob(name)
    except ValueError as e:
        print("error: %s" % e, file=err)
        _basalt_error_os_notes(err, os_sensor)
        return 2
    if action == "set":
        raw = getattr(args, "value", None)
        if raw is None:
            print("error: set needs a value, for example: saint-tuner "
                  "basalt set %s %s" % (knob["name"],
                                        format_value(knob["candidates"][1])
                                        if len(knob["candidates"]) > 1
                                        else "VALUE"), file=err)
            _basalt_error_os_notes(err, os_sensor)
            return 2
        try:
            value = validate_value(knob, raw)
        except ValueError as e:
            print("error: %s" % e, file=err)
            _basalt_error_os_notes(err, os_sensor)
            return 2
        if value == AUTO:
            value = None
    else:                                   # reset
        value = None
    try:
        old = saved_knobs(io.state_dir).get(knob["name"])
    except ValueError as e:
        print("error: %s" % e, file=err)
        _basalt_error_os_notes(err, os_sensor)
        return 2
    new_text = AUTO if value is None else format_value(value)
    print("the exact change: %s %s -> %s"
          % (knob["name"],
             format_value(old) if old is not None else AUTO + " (auto)",
             new_text), file=out)
    print("safe range: %s | label: %s (%s)"
          % (safe_range_text(knob), knob["label"], knob["label_basis"]),
          file=out)
    from saint_observer import apply as _apply
    if not getattr(args, "yes", False):
        if not io.tty_present():
            print("refused: saving a knob needs an interactive terminal "
                  "answer (or --yes); nothing was written.", file=err)
            return 2
        answer = io.ask_user("Save this Basalt knob? [y/N] ")
        if not _apply.approved(answer):
            print("Not saved. Nothing was written.", file=out)
            return 2
    via = "reset" if action == "reset" else "set"
    rec = save_knob(knob["name"], value, old, state_dir=io.state_dir,
                    via=via)
    print("Saved and logged (old and new values in %s). Every Basalt "
          "launch plan Saint prints now uses this." % rec["log_path"],
          file=out)
    return 0
