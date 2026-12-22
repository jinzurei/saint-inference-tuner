"""llama.cpp knob auto-tune (gap 2): the llama.cpp launch flags tuned by Saint.

The KNOBS table is the one source of truth: every tunable llama.cpp flag
with its name, flag, plain explanation (what / why / pros / cons / who,
with a --technical option for the mechanism), the engine default, the
safe range, the candidate values for the bounded sweep, and a label.

Knobs that keep the model math identical (GPU layer placement, threads,
batch size, ubatch size) ship labeled "lossless" with a documented
placement basis: they are swept by default. MoE CPU placement ships labeled
"changes output" until a measured paired run holds identity, because the
weights are identical but CPU and GPU kernels accumulate floating point in
a different order: the output must be measured with the output md5 check,
never assumed. Knobs that
change the output (KV cache quantization types, flash attention) ship
labeled "changes output" and are swept only when the user opts in with
--include-output-changing.

Labels upgrade from measured paired runs through the same label_from_paired
mechanism the Basalt tuner uses, so an unmeasured knob stays exactly what
Saint honestly knows.

The real sweep runner launches llama-server under the same temporary-server
pattern as the Basalt sweep (one trial at a time, stopped after each
measurement). It needs a real model and the llama.cpp build, so the unit
tests use a fake runner; the tests never launch a real engine.

Delete-nothing rule (verbatim): "nothing under the project directories
and nothing derived from measurements is ever deleted, and self-created
scratch is not deleted either. Leave it in place and let /tmp reap itself
on reboot. The rule stays absolute with zero cleanup actions."
"""
import datetime
import hashlib
import re
import json
import os
import statistics

from saint_observer import hints
from saint_observer import basalt_tune as bt

def _llama_spec():
    from saint_observer.engines import llama_cpp as llama_engine
    return llama_engine.SPEC


def _read_log_tail(path, lines=200):
    """Read the trial log tail for crash-reason matching.

    The scan window is the last 200 lines, or the whole log when it is
    smaller, so an out of memory line above the final abort stack is still
    seen."""
    tail = ""
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except Exception:
        return ""
    text = raw.decode("utf-8", "replace")
    all_lines = text.splitlines()
    if not all_lines:
        return ""
    if len(all_lines) <= lines:
        return "\n".join(all_lines)
    return "\n".join(all_lines[-lines:])


ADVICE_ONLY = hints.ADVICE_ONLY
CHANGES_OUTPUT = "changes output"
LOSSLESS = "lossless"
AUTO = "auto"

_UNMEASURED_BASIS = ("not measured in a paired identical-output run yet; "
                    "unknown counts as changes output until measured")
_MOE_PLACEMENT_BASIS = ("the weights are identical, but moving expert "
                        "layers between CPU and GPU can change greedy output "
                        "because CPU and GPU kernels accumulate floating point "
                        "in a different order; changes output until a measured "
                        "paired run holds identity")
_PLACEMENT_BASIS = ("documented as placement and scheduling, not math: "
                    "moving layers between VRAM and CPU does not change the "
                    "weights, so the same math is applied; how much work is "
                    "batched does not change the model's tokens; not measured "
                    "in a paired run on this machine yet")
_KV_BASIS = ("quantizes the KV cache; different values are stored, so the "
             "output can differ; changes output; not measured in a paired run "
             "on this machine yet")
_FA_BASIS = ("flash attention changes the attention kernel; numerics can differ "
             "from the default path; changes output; not measured in a paired run "
             "on this machine yet")


def _explain(what, pros, cons, who, technical=None):
    return {"what": what, "pros": pros, "cons": cons, "who": who,
            "technical": technical or ""}


def _knob(name, flag, kind, engine_default, explain, safe_range=None,
          choices=None, candidates=(), auto_tune=True,
          label=LOSSLESS, label_basis=_PLACEMENT_BASIS, lo_exclusive=False):
    return {"name": name, "flag": flag, "kind": kind,
            "engine_default": engine_default,
            "saint_default": None,
            "explain": explain,
            "safe_range": safe_range,
            "choices": choices,
            "candidates": tuple(candidates),
            "auto_tune": bool(auto_tune),
            "label": label, "label_basis": label_basis,
            "lo_exclusive": bool(lo_exclusive)}


KNOBS = (
    _knob(
        "gpu-layers", "-ngl", "int", 99,
        _explain(
            "The number of model layers stored in VRAM (0 runs everything on the CPU).",
            "More layers in VRAM usually helps on a card with enough free VRAM; 0 forces a pure-CPU run and uses the system RAM.",
            "Too many layers can spill into a second device or starve the prompt cache; too few leaves the GPU idle.",
            "Anyone with a model that fits in VRAM; sweep it against this machine.",
            "llama.cpp splits the model by layer count and counts the output layer in -ngl: full dense offload uses -ngl 99 (or block_count + 1, since -ngl equal to block_count leaves the output layer on CPU); KV cache placement follows the model split."),
        safe_range=(0, 200), candidates=(0, 24, 48, 99)),
    _knob(
        "n-cpu-moe", "--n-cpu-moe", "int", 0,
        _explain(
            "The number of MoE layers whose expert weights stay in CPU RAM (0 keeps everything in VRAM).",
            "Keeping fewer experts on CPU reduces copies over the bus; keeping more leaves VRAM for the other layers.",
            "It changes expert placement, so the CPU needs room for the experts; too high leaves VRAM short.",
            "MoE models with a thin VRAM budget; the sweep finds the best split.",
            "llama.cpp keeps the first N MoE layers' expert weights in CPU RAM, the rest in VRAM, which trades bus traffic for VRAM. The weights are identical either way, but CPU and GPU kernels accumulate floating point in a different order, so greedy output must be measured with the output md5 check, never assumed."),
        safe_range=(0, 64), candidates=(0, 8, 16, 32),
        auto_tune=False, label=CHANGES_OUTPUT, label_basis=_MOE_PLACEMENT_BASIS),
    _knob(
        "threads", "-t", "int", AUTO,
        _explain(
            "The number of CPU threads used during generation (auto keeps the build's default).",
            "A hand-picked count can beat auto on a CPU the auto probe reads badly.",
            "Too many workers fight the host and the desktop; too few leave the CPU slow.",
            "Unusual CPUs (hybrid, cgroup-limited) where the auto count measures badly.",
            "llama.cpp runs the CPU matmuls across threads; too many or too few threads change scheduling and not the model math."),
        safe_range=(1, 64), candidates=(AUTO, 4, 8, 16, 32)),
    _knob(
        "batch-size", "-b", "int", 2048,
        _explain(
            "The logical maximum batch size for prompt and decode work.",
            "A larger batch improves throughput on long prompts; a smaller batch leaves more VRAM headroom.",
            "A wrong size strands the GPU or overflows the input buffer; too small can slow long prompts.",
            "Long-prompt workloads; time to a finished answer shows the win.",
            "llama.cpp batches up to -b tokens in one forward pass; a larger number packs more tokens per pass but uses more memory."),
        safe_range=(512, 8192), candidates=(512, 1024, 2048, 4096)),
    _knob(
        "ubatch-size", "-ub", "int", 512,
        _explain(
            "The physical maximum batch size in VRAM (the working buffer).",
            "A bigger ubatch is used for long prompts; a smaller one keeps VRAM free.",
            "A too-large ubatch uses VRAM that could hold model layers or KV cache.",
            "Long-prompt workloads; the sweep finds the point where more stops paying.",
            "llama.cpp splits large batches into ubatch-size chunks so the working buffer stays bounded; 512 is the typical default."),
        safe_range=(64, 4096), candidates=(128, 512, 1024, 2048)),
    _knob(
        "cache-type-k", "-ctk", "choice", "f16",
        _explain(
            "The KV cache data type for K (f16, f8_e4m3, q8_0, q4_0 and others).",
            "A smaller KV cache type leaves more VRAM for the model and the prompt.",
            "Quantized K stores less exact values, so output can differ.",
            "Anyone short on VRAM; keep f16 unless a paired run on this machine says otherwise.",
            "llama.cpp stores K in f16 by default; q8_0 halves it and q4_0 leaves the rest for the model, which changes output."),
        choices=("f16", "f8_e4m3", "q8_0", "q4_0"),
        candidates=("q8_0", "f8_e4m3", "q4_0"),
        auto_tune=False, label=CHANGES_OUTPUT, label_basis=_KV_BASIS),
    _knob(
        "cache-type-v", "-ctv", "choice", "f16",
        _explain(
            "The KV cache data type for V (f16, f8_e4m3, q8_0, q4_0 and others).",
            "A smaller KV cache type leaves more VRAM for the model and the prompt.",
            "Quantized V stores less exact values, so output can differ.",
            "Anyone short on VRAM; keep f16 unless a paired run on this machine says otherwise.",
            "llama.cpp stores V in f16 by default; q8_0 halves it and q4_0 leaves the rest for the model, which changes output."),
        choices=("f16", "f8_e4m3", "q8_0", "q4_0"),
        candidates=("q8_0", "f8_e4m3", "q4_0"),
        auto_tune=False, label=CHANGES_OUTPUT, label_basis=_KV_BASIS),
    _knob(
        "flash-attn", "-fa", "choice", "auto",
        _explain(
            "The flash attention setting: on, off, or auto (default).",
            "Flash attention is a cheaper kernel on long prompts; auto picks it at launch.",
            "Flash attention changes the attention kernel, which can change numerics, so this option is labeled changes output.",
            "Long-prompt workloads; keep auto unless a paired run on this machine says on or off is better.",
            "llama.cpp selects between its own flash-attention kernel and the reference kernel; auto chooses the right one at launch."),
        choices=("on", "off", "auto"),
        candidates=("on", "auto"),
        auto_tune=False, label=CHANGES_OUTPUT, label_basis=_FA_BASIS),
)


def knob_names():
    return [k["name"] for k in KNOBS]


def get_knob(name):
    key = str(name or "").strip().lower().replace("_", "-")
    for knob in KNOBS:
        if knob["name"] == key:
            return knob
    raise ValueError("unknown llama.cpp knob %r; the knobs are: %s"
                     % (name, ", ".join(knob_names())))


def safe_range_text(knob):
    if knob.get("choices"):
        return "one of: " + ", ".join(knob["choices"])
    lo, hi = knob["safe_range"]
    left = "above %g" % lo if knob.get("lo_exclusive") else "%g" % lo
    if knob["name"] == "threads":
        return "auto (default) or " + "%s to %g" % (left, hi)
    return "%s to %g" % (left, hi)


def validate_value(knob, raw):
    if isinstance(raw, str):
        text = raw.strip()
        if text.lower() == AUTO:
            if knob["name"] in ("threads",) or knob["engine_default"] == AUTO:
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
                             "got %r" % (knob["name"], safe_range_text(knob), raw)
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
    if value is None:
        return AUTO
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return "%g" % value if isinstance(value, float) else str(value)


def label_from_paired(baseline_md5s, candidate_md5s):
    base = [m for m in (baseline_md5s or []) if m]
    cand = [m for m in (candidate_md5s or []) if m]
    if not base or not cand:
        return CHANGES_OUTPUT, _UNMEASURED_BASIS
    if len(set(base)) > 1:
        return CHANGES_OUTPUT, ("the baseline output differed between reps, so "
                                "identity cannot be proven")
    if len(set(cand)) == 1 and cand[0] == base[0]:
        return LOSSLESS, ("verified identical output tokens/md5 versus "
                          "the same-window baseline in a paired run")
    return CHANGES_OUTPUT, ("the candidate output differed from the "
                            "same-window baseline in a paired run")


def with_labels(measurements):
    measurements = measurements or {}
    out = []
    for knob in KNOBS:
        k = dict(knob)
        m = measurements.get(k["name"])
        if m:
            label, basis = label_from_paired(m.get("baseline_md5s"),
                                             m.get("candidate_md5s"))
            k["label"] = label
            k["label_basis"] = basis
        out.append(k)
    return out


# ---------------------------------------------------------------------------
# The bounded sweep (coordinate descent)
# ---------------------------------------------------------------------------

DEFAULT_REPS = 3
DEFAULT_NOISE_FRAC = 0.02
DEFAULT_MAX_NEW = 256
# The same kind of code prompt the speed-bar harness uses (one prompt,
# greedy, 256 tokens), so the baseline measurement is comparable to it.
DEFAULT_PROMPT = (
    "Write a Python function that parses an ISO 8601 date string and "
    "returns a datetime object, with error handling and three unit "
    "tests.\n\n```python\n"
)
WARMUP_REPS = 1
CLIENT_TIMEOUT_S = 1200
RETRY_ATTEMPTS = 2
RANK_TTA = "time to answer (measured)"
RANK_TPS = "tok/s; time to answer not measured"


def summarize_reps(recs):
    recs = [r for r in recs if isinstance(r, dict)]
    md5s = [r.get("output_md5") for r in recs]
    known = [m for m in md5s if m]
    tta = [r.get("tta_seconds") for r in recs]
    tps = [r.get("tok_per_s") for r in recs]
    tta_vals = [v for v in tta if isinstance(v, (int, float)) and not isinstance(v, bool)]
    tps_vals = [v for v in tps if isinstance(v, (int, float)) and not isinstance(v, bool)]
    def spread(vals):
        if not vals:
            return {"min": None, "max": None, "median_abs_deviation": None}
        med = statistics.median(vals)
        mad = statistics.median([abs(v - med) for v in vals])
        return {"min": min(vals), "max": max(vals),
                "median_abs_deviation": mad}

    return {"reps": len(recs),
            "tta_seconds": statistics.median(tta_vals) if tta_vals else None,
            "tok_per_s": statistics.median(tps_vals) if tps_vals else None,
            "output_md5s": md5s,
            "identical_across_reps": (len(set(known)) <= 1 if known else None),
            "tta_spread": spread(tta_vals),
            "tps_spread": spread(tps_vals)}


def _better(candidate, best, use_tta, noise_frac):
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


def _derive_n_cpu_moe(candidate, plan=None):
    """The --n-cpu-moe value from a placement-only --n-cpu-moe autofit candidate.

    Reads the spec sub-dict, cpu_layers, then the split text, and the
    plan-level split, so a realistic candidate dict (no n_cpu_moe key)
    still resolves. The weights are identical either way; output identity
    is not assumed and must be measured with the output md5 check."""
    if not isinstance(candidate, dict):
        return None
    spec = candidate.get("spec") or {}
    n = spec.get("n_cpu_moe")
    if isinstance(n, (int, float)) and not isinstance(n, bool):
        return int(n)
    n = candidate.get("n_cpu_moe")
    if isinstance(n, (int, float)) and not isinstance(n, bool):
        return int(n)
    cpu = spec.get("cpu_layers") or candidate.get("cpu_layers")
    if isinstance(cpu, list):
        return len(cpu)
    split = candidate.get("split") or ""
    if split:
        m = re.search(r"(\d+)(?: expert layers)? on the CPU", split)
        if m:
            return int(m.group(1))
    if plan and plan.get("split"):
        m = re.search(r"(\d+)(?: expert layers)? on the CPU", plan["split"])
        if m:
            return int(m.group(1))
    return None


def plan_baseline_placement(model_path, vram_mib, cap_gib):
    """Read-only --n-cpu-moe placement for a model that does not
    fit the GPU: the same read-only planning autofit uses. Returns a dict
    {"n_cpu_moe": int, "why": str, "total_layers": int} or None when no
    fitting plan exists (or the facts could not be read). The weights are
    identical either way; output identity is not assumed and must be
    measured with the output md5 check."""
    from saint_observer import autofit
    try:
        facts = autofit.model_facts_from_gguf(str(model_path))
    except Exception:
        return None
    try:
        plan = autofit.plan(facts, float(vram_mib), float(cap_gib))
    except Exception:
        return None
    if not isinstance(plan, dict):
        return None
    total_layers = len(facts.get("layers") or [])
    candidates = []
    lossless_top = plan.get("lossless_top")
    if isinstance(lossless_top, dict) and lossless_top.get("style") == "--n-cpu-moe"             and lossless_top.get("kv") == "f16" and lossless_top.get("fits"):
        candidates.append(lossless_top)
    for cand in (plan.get("candidates") or []):
        if cand.get("style") == "--n-cpu-moe" and cand.get("kv") == "f16"                 and cand.get("fits") and cand not in candidates:
            candidates.append(cand)
    for cand in candidates:
        n = _derive_n_cpu_moe(cand, plan)
        if n is not None and isinstance(n, int) and n >= 0:
            why = "auto-fit plan (%s)" % (cand.get("split") or plan.get("split") or "n-cpu-moe placement")
            return {"n_cpu_moe": n, "why": why, "total_layers": total_layers or None}
    return None


_SIGNAL_NAMES = {}


def _signal_name(code):
    try:
        import signal
        for signum in range(1, 65):
            try:
                _SIGNAL_NAMES[signum] = signal.Signals(signum).name
            except Exception:
                pass
    except Exception:
        pass
    if isinstance(code, int) and code < 0:
        return _SIGNAL_NAMES.get(-code, "signal %d" % (-code))
    return None


def _crash_reason(code, tail):
    """Identify the likely server crash from the exit code and the log tail."""
    tail_l = str(tail or "").lower()
    sig = _signal_name(code)
    code_txt = ("exit %d / %s" % (code, sig) if isinstance(code, int) else None)
    if code is None:
        code_txt = None
    if "out of memory" in tail_l or "cudaerror" in tail_l or "oom" in tail_l:
        reason = "CUDA out of memory"
    elif "abort" in tail_l:
        reason = "abort"
    elif "terminate" in tail_l or "terminated" in tail_l:
        reason = "terminated"
    elif "failed to load model" in tail_l:
        reason = "model load failure"
    elif "cuda" in tail_l:
        reason = "CUDA error"
    else:
        reason = None
    if reason:
        return "server crashed: %s" % reason + (
            (" (%s)" % code_txt) if code_txt else "")
    if code_txt:
        return "server crashed (%s)" % code_txt
    return None


def _oom_hint(err):
    text = str(err or "")
    if "out of memory" in text or "cudaMalloc" in text or "OOM" in text:
        return "GPU out of memory"
    return None


def coordinate_descent(runner, knobs=None, reps=DEFAULT_REPS,
                       noise_frac=DEFAULT_NOISE_FRAC, start=None,
                       include_output_changing=False, engine="llama.cpp",
                       max_new=DEFAULT_MAX_NEW):
    """The bounded sweep: one knob at a time from the current best.

    runner(overrides, rep_index) -> one measurement dict with
    tta_seconds (or None), tok_per_s (or None) and output_md5 (or
    None). The baseline (empty overrides) is measured before and after
    the sweep as the paired same-window reference, medians are over
    reps, and a candidate counts only when it beats the current best by
    more than noise_frac. The best is picked by time to answer when the
    baseline was measured that way, else tok/s. Knobs labeled changes
    output (auto_tune False) are swept only with include_output_changing=True.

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
        recs = []
        errors = []
        for r in range(reps):
            try:
                recs.append(runner(dict(overrides), r))
            except Exception as e:
                errors.append(str(e))
        if errors:
            return None, errors[0]
        return summarize_reps(recs), None

    baseline, baseline_err = measure(current if start else {})
    baseline_md5s = baseline.get("output_md5s") if baseline else None
    if baseline is None:
        raise RuntimeError(
            "the baseline (%s) failed to load: %s"
            % ("the stock (empty-override) placement"
               if not (current if start else {}) else
               "the baseline placement %s" % current, baseline_err))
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
            res, err = measure(trial)
            if res is None:
                tried.append({"knob": name, "value": cand,
                              "failed": True, "error": err,
                              "tta_seconds": None, "tok_per_s": None,
                              "gain_frac": None})
                continue
            gain = _gain_frac(res, best, use_tta)
            ident_label = "not measured"
            candidate_md5s = res.get("output_md5s") or []
            divergence = None
            if baseline_md5s is not None and candidate_md5s:
                try:
                    ident_label = label_from_paired(
                        baseline_md5s, candidate_md5s)[0]
                    if ident_label == CHANGES_OUTPUT:
                        base = [m for m in baseline_md5s if m]
                        cand = [m for m in candidate_md5s if m]
                        if len(set(base)) > 1:
                            divergence = "baseline differs between its own reps"
                        elif len(set(cand)) > 1:
                            divergence = "candidate differs between its own reps"
                        else:
                            divergence = "candidate differs from the baseline"
                except Exception:
                    ident_label = "not measured"
            tried.append({"knob": name, "value": cand,
                          "tta_seconds": res.get("tta_seconds"),
                          "tok_per_s": res.get("tok_per_s"),
                          "gain_frac": (round(gain, 4)
                                        if gain is not None else None),
                          "identity": ident_label,
                          "output_md5s": candidate_md5s,
                          "divergence": divergence,
                          "tta_spread": res.get("tta_spread"),
                          "tps_spread": res.get("tps_spread")})
            if _better(res, best, use_tta, noise_frac) and \
                    (adopted is None or
                     _better(res, adopted[1], use_tta, 0.0)):
                adopted = (cand, res, trial)
        if adopted is not None:
            current = adopted[2]
            best = adopted[1]
    baseline_after, baseline_after_err = measure(current if start else {})
    drift = _gain_frac(baseline_after, baseline, use_tta)
    label, label_basis = label_from_paired(
        baseline.get("output_md5s"), best.get("output_md5s"))
    winner = dict(best)
    winner["overrides"] = dict(current)
    winner["identity"] = label
    winner["tta_spread"] = winner.get("tta_spread")
    winner["tps_spread"] = winner.get("tps_spread")
    baseline["identity"] = "identical" if baseline_md5s is not None else "not measured"
    baseline["tta_spread"] = baseline.get("tta_spread")
    baseline["tps_spread"] = baseline.get("tps_spread")
    if baseline_after is not None:
        try:
            baseline_after["identity"] = label_from_paired(
                baseline_md5s, baseline_after.get("output_md5s"))[0]
        except Exception:
            baseline_after["identity"] = "not measured"
        baseline_after["tta_spread"] = baseline_after.get("tta_spread")
        baseline_after["tps_spread"] = baseline_after.get("tps_spread")
    prompt_text = None
    try:
        prompt_text = getattr(runner, "prompts", None)
        if isinstance(prompt_text, list) and prompt_text:
            prompt_text = prompt_text[0]
    except Exception:
        prompt_text = None
    measurement = {
        "prompt": prompt_text or "the speed-bar code prompt (ISO 8601 date parser, greedy, top_k=1)",
        "max_new": int(max_new),
        "reps": reps,
        "warmup": "one discarded warmup request before measuring (best effort)",
        "decode_tps": "median of server timings decode tok/s over reps",
        "identity": "output md5 vs baseline, identical or changes output",
        "spread": "min/max and median absolute deviation over reps",
    }
    return {"schema": 1, "kind": "saint-llama-cpp-tune-proposal",
            "engine": "llama.cpp",
            "overrides": dict(current),
            "baseline": baseline, "baseline_after": baseline_after,
            "baseline_after_failed": (baseline_after_err if baseline_after_err else None),
            "baseline_drift_frac": (round(drift, 4)
                                    if drift is not None else None),
            "winner": winner,
            "baseline_after_identity": (baseline_after.get("identity") if baseline_after is not None else None),
            "measurement": measurement,
            "tried": tried,
            "ranked_by": RANK_TTA if use_tta else RANK_TPS,
            "reps": reps, "noise_frac": noise_frac,
            "near_optimal": not current,
            "label": label, "label_basis": label_basis,
            "include_output_changing": bool(include_output_changing),
            "advice": ADVICE_ONLY}


def write_proposal(proposal, state_dir=None, iso=None):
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
        path = os.path.join(sdir, "llama-cpp-tune-proposal-%s%s.json"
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


def render_proposal(proposal, path=None, technical=False):
    lines = ["Saint llama.cpp auto-tune proposal", ""]
    base = proposal.get("baseline") or {}
    win = proposal.get("winner") or {}
    use_tta = proposal.get("ranked_by") == RANK_TTA

    def fmt(rec):
        if use_tta:
            return "%.2f s to a finished answer" % rec["tta_seconds"] \
                if rec.get("tta_seconds") is not None else "not measured"
        return "%.2f tok/s" % rec["tok_per_s"] \
            if rec.get("tok_per_s") is not None else "not measured"

    placement = proposal.get("baseline_placement")
    if placement:
        lines.append("baseline placement: --n-cpu-moe %d (%s)"
                     % (placement.get("n_cpu_moe"),
                        placement.get("why") or "placement"))
    else:
        lines.append("baseline placement: stock (no MoE offload)")
    meas = proposal.get("measurement") or {}
    if meas:
        lines.append("measurement: %s (max_new %d, reps %d, greedy temp 0)"
                     % (meas.get("prompt"), meas.get("max_new", 0),
                        meas.get("reps", 0)))
        lines.append("measurement: %s; decode tps from server timings, median over reps"
                     % meas.get("warmup"))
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
    base_spread = base.get("tta_spread") or {}
    base_tps_spread = base.get("tps_spread") or {}
    if base_spread.get("min") is not None:
        lines.append("baseline spread: %s s (min %s, max %s, MAD %s); %s tok/s (min %s, max %s, MAD %s)"
                     % (fmt(base), base_spread.get("min"), base_spread.get("max"),
                        base_spread.get("median_abs_deviation"),
                        fmt(base), base_tps_spread.get("min"),
                        base_tps_spread.get("max"),
                        base_tps_spread.get("median_abs_deviation")))
    base_identity = base.get("identity")
    if base_identity:
        lines.append("baseline identity: %s" % base_identity)
    base_md5s = base.get("output_md5s") or []
    if base_md5s and technical:
        lines.append("baseline output md5s: %s" % ", ".join(str(m) for m in base_md5s))
    if after:
        win_identity = after.get("identity")
        if win_identity:
            lines.append("baseline re-measurement identity: %s" % win_identity)
        win_spread = after.get("tta_spread") or {}
        if win_spread.get("min") is not None:
            lines.append("baseline re-measurement spread: min %s, max %s, MAD %s (tta)"
                         % (win_spread.get("min"), win_spread.get("max"),
                            win_spread.get("median_abs_deviation")))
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
        win_identity = win.get("identity")
        if win_identity:
            lines.append("  winner identity: %s" % win_identity)
        win_spread = win.get("tta_spread") or {}
        win_tps_spread = win.get("tps_spread") or {}
        if win_spread.get("min") is not None:
            lines.append("  winner spread: min %s, max %s, MAD %s (tta)"
                         % (win_spread.get("min"), win_spread.get("max"),
                            win_spread.get("median_abs_deviation")))
        if win_tps_spread.get("min") is not None:
            lines.append("  winner spread: min %s, max %s, MAD %s (tok/s)"
                         % (win_tps_spread.get("min"), win_tps_spread.get("max"),
                            win_tps_spread.get("median_abs_deviation")))
    failed = [t for t in (proposal.get("tried") or []) if t.get("failed")]
    if failed:
        lines.append("")
        lines.append("failed trials (skipped, recorded):")
        for t in failed:
            lines.append("  %s = %s: %s (identity: %s)" % (t.get("knob"),
                                           format_value(t.get("value")),
                                           t.get("error") or "load failed",
                                           t.get("identity") or "not measured"))
    tried = proposal.get("tried") or []
    passed = [t for t in tried if not t.get("failed")]
    if passed:
        lines.append("tried trials:")
        for t in passed:
            identity = t.get("identity") or "not measured"
            lines.append("  %s = %s: %s (identity: %s)" % (t.get("knob"),
                                          format_value(t.get("value")),
                                          fmt(t) if use_tta else
                                          ("%.2f tok/s" % t.get("tok_per_s") if t.get("tok_per_s") is not None else "not measured"),
                                          identity))
            t_md5s = t.get("output_md5s") or []
            if technical and t_md5s:
                lines.append("    output md5s: %s" % ", ".join(str(m) for m in t_md5s))
            div = t.get("divergence")
            if div:
                lines.append("    divergence: %s" % div)
    after = proposal.get("baseline_after_failed")
    if after:
        lines.append("")
        lines.append("baseline re-measurement failed: %s" % after)
    lines.append("label: %s (%s)" % (proposal.get("label"),
                                     proposal.get("label_basis")))
    eng = proposal.get("engine_bin")
    if eng:
        ver = proposal.get("engine_version")
        lines.append("engine binary: %s%s" % (eng,
                                              (" (%s)" % ver) if ver else ""))
    if technical:
        lines.append("")
        for knob in KNOBS:
            if knob["name"] in overrides:
                lines.append("  technical: %s (%s): %s"
                             % (knob["name"], knob["flag"],
                                knob["explain"].get("technical")))
        labels = ", ".join(
            "%s: %s" % (k["name"], k["label"]) for k in KNOBS)
        lines.append("  all knob labels: %s" % labels)
    if path:
        lines.append("proposal written to %s" % path)
    lines.append("")
    lines.append(ADVICE_ONLY)
    lines.append("apply it: llama.cpp launch plans with these flags ("
                 "saint-tuner tune llamacpp does not apply anything by default)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The real runner (launches llama-server; needs a real model and the build)
# ---------------------------------------------------------------------------

class RealRunner:
    """The sweep runner for a real machine: launches llama-server under
    the temporary server pattern with the trial knobs on the launch
    argv, waits for health, benchmarks the same-window prompt with
    temperature 0, and stops the server again.

    This path needs a real model and the llama.cpp build, so no unit
    test starts it; the tests inject a fake runner. Nothing is enabled
    on boot, and the server is stopped after each measurement.
    """

    def __init__(self, model_path, port=None, spec=None,
                 ctx_size=8192, prompts=None, max_new=DEFAULT_MAX_NEW, popen=None,
                 post_json=None, sleep=None, environ=None,
                 engine_bin=None, log_dir=None, version_fn=None,
                 health_probe=None, client_timeout=CLIENT_TIMEOUT_S,
                 retry_attempts=RETRY_ATTEMPTS):
        self.model_path = model_path
        self.port = port
        self.spec = spec
        self.ctx_size = int(ctx_size)
        self.prompts = list(prompts or [DEFAULT_PROMPT])
        self.max_new = int(max_new)
        self.client_timeout = int(client_timeout)
        self.retry_attempts = int(retry_attempts)
        self.popen = popen
        self.post_json = post_json
        self.sleep = sleep
        self.environ = environ
        self.engine_bin = engine_bin
        self.log_dir = log_dir
        self.version_fn = version_fn
        self.health_probe = health_probe
        self._trial_count = 0
        self._version = None
        self._warmup_failed = False

    def engine_binary(self):
        """The llama-server binary used for these launches. With no
        explicit --engine-bin it is the PATH lookup the default uses,
        unchanged."""
        spec = self.spec or _llama_spec()
        if self.engine_bin:
            return str(self.engine_bin)
        return spec.binaries[0]

    def engine_version(self):
        if self._version is not None:
            return self._version
        binary = self.engine_binary()
        fn = self.version_fn
        if fn is not None:
            version = fn(binary)
            self._version = version if isinstance(version, str) else None
            return self._version
        import subprocess
        import shutil
        resolved = binary if os.path.sep in binary else shutil.which(binary)
        try:
            out = subprocess.check_output(
                [resolved or binary, "--version"],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                timeout=30)
            text = out.decode("utf-8", "replace").strip()
            self._version = text.splitlines()[0].strip() if text else None
        except Exception:
            self._version = None
        if not self._version:
            m = re.search(r"b(\d+)", binary)
            if m:
                self._version = "b" + m.group(1)
        return self._version

    def __call__(self, overrides, rep):
        import subprocess
        import time
        import uuid
        from saint_observer.engines import llama_cpp as llama_engine
        from saint_observer import time_to_answer
        popen = self.popen or subprocess.Popen
        sleep = self.sleep or time.sleep
        spec = self.spec or llama_engine.SPEC
        binary = self.engine_binary()
        argv = llama_engine.build_argv(
            self.model_path, port=self.port, spec=spec,
            ctx_size=self.ctx_size)
        argv[0] = binary
        argv = _apply_knobs_to_argv(argv, overrides)
        port = self.port or spec.default_port
        if not self.log_dir:
            raise RuntimeError(
                "a log directory is required for the real sweep; give "
                "--log-dir (trial server stdout/stderr go there)")
        os.makedirs(self.log_dir, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        unique = "%s-%d-%s-%s" % (
            stamp, self._trial_count, uuid.uuid4().hex[:8], rep)
        logpath = os.path.join(self.log_dir, "llamacpp-trial-%s.log" % unique)
        self._trial_count += 1
        logf = open(logpath, "ab")
        proc = popen(argv, stdout=logf, stderr=subprocess.STDOUT)
        logf.close()                        # the child keeps its handle
        try:
            self._wait_health(port, sleep, proc)
            warmup_ok = True
            try:
                for prompt in self.prompts:
                    self._one_prompt(port, prompt)
            except Exception:
                warmup_ok = False
            self._warmup_failed = not warmup_ok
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
                    "output_md5": md5.hexdigest(),
                    "engine_bin": binary,
                    "engine_log": logpath,
                    "warmup_failed": self._warmup_failed}
        except Exception as e:
            tail = _read_log_tail(logpath)
            if isinstance(e, RuntimeError):
                message = str(e)
                code = proc.returncode
                if code is None:
                    try:
                        proc.wait(timeout=15)
                        code = proc.returncode
                    except Exception:
                        code = None
                crash = _crash_reason(code, tail)
                if crash:
                    message = "%s (%s)" % (message, crash)
                raise RuntimeError(
                    "%s (exit code %s; log %s)\n%s" % (
                        message, code, logpath,
                        ("last lines of the trial log:\n" + tail)
                        if tail else "trial log was empty"))
            raise
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except Exception:
                proc.kill()

    def _wait_health(self, port, sleep, proc, tries=240):
        import urllib.request
        url = "http://127.0.0.1:%d/health" % port
        for _ in range(tries):
            code = proc.poll()
            if code is not None:
                raise RuntimeError(
                    "llama-server exited with code %s during health wait" % code)
            if self.health_probe is not None:
                try:
                    if self.health_probe(port):
                        return
                except Exception:
                    pass
            else:
                try:
                    with urllib.request.urlopen(url, timeout=2) as r:
                        status = getattr(r, "status", None)
                        body = r.read().decode("utf-8", "replace")
                    if status is not None and status != 200:
                        pass
                    else:
                        try:
                            data = json.loads(body)
                        except Exception:
                            data = {}
                        if data.get("loaded") or data.get("status") == "ok":
                            return
                except Exception:
                    pass
            sleep(0.5)
        code = proc.poll()
        if code is not None:
            raise RuntimeError(
                "llama-server exited with code %s during health wait" % code)
        raise RuntimeError("llama-server did not become healthy")

    def _one_prompt(self, port, prompt):
        import time
        import urllib.request
        body = json.dumps({"prompt": prompt, "max_tokens": self.max_new,
                           "temperature": 0, "cache_prompt": False}).encode("utf-8")
        req = urllib.request.Request(
            "http://127.0.0.1:%d/v1/completions" % port, data=body,
            headers={"Content-Type": "application/json"}, method="POST")
        attempts = 1 + self.retry_attempts
        last_err = None
        for attempt in range(attempts):
            try:
                if self.post_json is not None:
                    return self.post_json(req)
                start = time.monotonic()
                with urllib.request.urlopen(req, timeout=self.client_timeout) as r:
                    resp = json.loads(r.read().decode("utf-8", "replace"))
                return resp, time.monotonic() - start
            except Exception as e:
                last_err = e
                continue
        reason = str(last_err) if last_err else "unknown request failure"
        raise RuntimeError(
            "generation request failed after %d attempts: %s "
            "(the server finished but the connection closed, or the client "
            "timed out; the trial log still shows the server completed)"
            % (attempts, reason))


def knob_flags(saved):
    flags = []
    for name in sorted((saved or {}).keys()):
        value = saved[name]
        if value is None or value == AUTO:
            continue
        knob = get_knob(name)
        flags += [knob["flag"], format_value(value)]
    return flags


def _apply_knobs_to_argv(argv, saved):
    argv = list(argv)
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
# The saint-tuner tune command (llama.cpp target)
# ---------------------------------------------------------------------------

def _llama_error_os_notes(err, os_sensor=None):
    from saint_observer import oslayer
    sensor = os_sensor if os_sensor is not None else oslayer.detect()
    print("\n".join(oslayer.engine_notes(sensor, ("llama_cpp_cuda", "llama_cpp_metal"))),
          file=err)


def _support_state(sensor):
    if not isinstance(sensor, dict):
        return "unknown", False
    features = sensor.get("features", {}) if isinstance(sensor, dict) else {}
    cuda = features.get("llama_cpp_cuda") is True
    metal = features.get("llama_cpp_metal") is True
    if cuda or metal:
        return "available", True
    if features.get("llama_cpp_cuda") is False and features.get("llama_cpp_metal") is False:
        return "not_available", False
    return "unknown", False


def render_plan(knobs=None, include_output_changing=False, technical=False):
    lines = ["Saint llama.cpp auto-tune sweep plan", ""]
    sweep = [k for k in KNOBS
             if k["auto_tune"] or include_output_changing]
    if knobs:
        sweep = [get_knob(k) for k in knobs]
    lines.append("knobs to sweep:")
    for knob in sweep:
        cands = ", ".join(format_value(c) for c in knob["candidates"])
        lines.append("  %s (%s) [%s]: %s" % (knob["name"],
                                          knob["flag"],
                                          knob["label"], cands))
        lines.append("    %s" % knob["explain"]["what"])
        if technical:
            lines.append("    why: %s" % knob["explain"]["pros"])
            lines.append("    cons: %s" % knob["explain"]["cons"])
            lines.append("    who: %s" % knob["explain"]["who"])
            if knob["explain"].get("technical"):
                lines.append("    technical: %s" % knob["explain"]["technical"])
    lines.append("")
    lines.append("one knob at a time, from the current best, a paired "
                 "same-window baseline before and after, the median over "
                 "reps, gains under the noise band ignored")
    if not include_output_changing:
        lines.append("knobs that change output (KV cache types, flash "
                     "attention) are not swept by default; opt in with "
                     "--include-output-changing")
    lines.append("")
    lines.append(ADVICE_ONLY)
    return "\n".join(lines)


def cmd_tune(args, out=None, err=None, io=None, runner=None,
             os_sensor=None):
    """The saint-tuner tune command (llama.cpp target). "tune llamacpp"
    runs the bounded sweep and writes a proposal (advice only);
    --dry-run prints the sweep plan without launching anything. Exit 0 ok,
    2 bad input or a refusal."""
    import sys
    out = out if out is not None else sys.stdout
    err = err if err is not None else sys.stderr
    target = getattr(args, "target", None)
    if target not in ("llamacpp", "llama.cpp", "llama_cpp"):
        print("error: the only tuning targets so far are 'basalt' and "
              "'llamacpp'", file=err)
        _llama_error_os_notes(err, os_sensor)
        return 2

    # OS detection and the exact unknown-OS sentence
    os_name = None
    os_notes = None
    support = None
    if os_sensor is not None:
        from saint_observer import oslayer
        os_name = os_sensor.get("os", "unknown") if isinstance(os_sensor, dict) else "unknown"
        os_notes = oslayer.engine_notes(os_sensor, ("llama_cpp_cuda", "llama_cpp_metal"))
        support, supported = _support_state(os_sensor)
        if os_name == "unknown":
            reason = oslayer.UNKNOWN_PHRASE
        elif not supported:
            reason = ("llama.cpp support is not available on this machine.")
        else:
            reason = None
        if reason is not None:
            if getattr(args, "json", False):
                print(json.dumps({"os": os_name, "os_notes": os_notes,
                                  "status": "not_run", "reason": reason},
                                 indent=2, sort_keys=True), file=out)
            else:
                print("\n".join(os_notes), file=out)
                print("llama.cpp tuning was not started: %s" % reason, file=out)
            return 2

    dry_run = bool(getattr(args, "dry_run", False))
    reps = int(getattr(args, "reps", DEFAULT_REPS) or DEFAULT_REPS)
    noise = float(getattr(args, "noise", DEFAULT_NOISE_FRAC)
                  or DEFAULT_NOISE_FRAC)
    include_oc = bool(getattr(args, "include_output_changing", False))
    knobs = getattr(args, "knobs", None)
    technical = bool(getattr(args, "technical", False))
    if knobs:
        knobs = [k.strip() for k in str(knobs).split(",") if k.strip()]

    if dry_run:
        text = render_plan(knobs=knobs, include_output_changing=include_oc,
                           technical=technical)
        engine_bin = getattr(args, "engine_bin", None)
        if engine_bin:
            text += "\n\nengine binary: %s" % engine_bin
        else:
            text += "\n\nengine binary: default (llama-server on PATH)"
        if os_notes is not None:
            text += "\n\n" + "\n".join(os_notes)
        print(text, file=out)
        return 0

    max_new = int(getattr(args, "max_new", DEFAULT_MAX_NEW) or DEFAULT_MAX_NEW)
    prompt_arg = getattr(args, "prompt", None)
    if prompt_arg:
        prompts = [prompt_arg.strip()] if prompt_arg.strip() else [DEFAULT_PROMPT]
    else:
        prompts = [DEFAULT_PROMPT]

    model = getattr(args, "model", None)
    if runner is None:
        if not model:
            print("error: a real sweep needs --model PATH to the .gguf model "
                  "to serve (it launches llama-server, one trial at a time); "
                  "use --dry-run to print the sweep plan", file=err)
            _llama_error_os_notes(err, os_sensor)
            return 2
        log_dir = getattr(args, "log_dir", None)
        if not log_dir:
            print("error: a real sweep needs --log-dir DIR for the trial "
                  "server logs (never a RAM-backed folder); the trial logs "
                  "are written there; use --dry-run to print the sweep plan",
                  file=err)
            _llama_error_os_notes(err, os_sensor)
            return 2
        runner = RealRunner(model, port=getattr(args, "port", None),
                            ctx_size=getattr(args, "ctx_size", 8192),
                            prompts=prompts, max_new=max_new,
                            engine_bin=getattr(args, "engine_bin", None),
                            log_dir=log_dir)
    baseline_placement = None
    baseline_start = None
    # Probe the stock baseline once (one rep). If it fails to load, fall
    # back to a fitting placement so the sweep can start.
    try:
        runner({}, 0)
    except Exception as e:
        hint = _oom_hint(e)
        manual = getattr(args, "baseline_n_cpu_moe", None)
        vram = getattr(args, "vram_mib", None)
        cap = getattr(args, "cap_gib", None)
        placement = None
        if manual is not None and str(manual).strip():
            n = int(manual)
            if n < 1:
                print("error: --baseline-n-cpu-moe must be a positive "
                      "number, got %r" % manual, file=err)
                _llama_error_os_notes(err, os_sensor)
                return 2
            placement = {"n_cpu_moe": n, "why": "manual --baseline-n-cpu-moe"}
        elif vram not in (None, "") and cap not in (None, ""):
            try:
                vram_val = float(vram)
                cap_val = float(cap)
            except ValueError:
                print("error: --vram-mib and --cap-gib must be numbers, "
                      "got %r and %r" % (vram, cap), file=err)
                _llama_error_os_notes(err, os_sensor)
                return 2
            placement = plan_baseline_placement(model, vram_val, cap_val)
        if placement is None:
            why_txt = "no fitting plan found for this card and memory setting"
            print("error: the stock baseline (empty overrides) failed to "
                  "load (%s). Saint could not plan a fitting placement "
                  "(%s). Give --baseline-n-cpu-moe N or --vram-mib and "
                  "--cap-gib (the read-only auto-fit planner) to choose a "
                  "placement, or serve a smaller model."
                  % (_oom_hint(e) or str(e), why_txt),
                  file=err)
            _llama_error_os_notes(err, os_sensor)
            return 2
        n_start = int(placement["n_cpu_moe"])
        total = placement.get("total_layers")
        try:
            total = int(total) if total else None
        except Exception:
            total = None
        max_n = total if total else 64
        failed_tries = []
        probed = False
        probed_n = n_start
        n = n_start
        while n <= max_n:
            try:
                runner({"n-cpu-moe": n}, 0)
                probed = True
                probed_n = n
                break
            except Exception as e2:
                msg = _oom_hint(e2) or str(e2)
                failed_tries.append({"n_cpu_moe": n, "error": msg})
                if _oom_hint(e2) is None:
                    print("error: the fallback placement --n-cpu-moe %d failed "
                          "to load (%s). The fallback is a load-and-identity "
                          "check, not a retry loop, so Saint stops here "
                          "instead of sweeping. Give --baseline-n-cpu-moe N "
                          "or a smaller model."
                          % (n, msg),
                          file=err)
                    _llama_error_os_notes(err, os_sensor)
                    return 2
                n += 1
        if not probed:
            tried_txt = ", ".join("--n-cpu-moe %d (%s)" % (t["n_cpu_moe"], t["error"])
                                  for t in failed_tries)
            print("error: the fallback placement could not load after "
                  "trying --n-cpu-moe %d through %d (%s): all of those "
                  "tried values failed with GPU out of memory. Saint could "
                  "not find a fitting placement. Give --baseline-n-cpu-moe N "
                  "or serve a smaller model."
                  % (n_start, max_n, tried_txt),
                  file=err)
            _llama_error_os_notes(err, os_sensor)
            return 2
        for t in failed_tries:
            print("note: tried --n-cpu-moe %d (%s); trying --n-cpu-moe %d "
                  "instead."
                  % (t["n_cpu_moe"], t["error"], t["n_cpu_moe"] + 1),
                  file=err)
        placement = {"n_cpu_moe": probed_n,
                     "why": placement.get("why") or "placement",
                     "total_layers": total}
        if failed_tries:
            placement["failed_tries"] = failed_tries
        baseline_placement = placement
        baseline_start = {"n-cpu-moe": probed_n}
        print("note: baseline fallback used: the stock (empty-override) "
              "placement failed to load (%s), so the sweep starts from "
              "--n-cpu-moe %d (%s); the weights are identical either way, "
              "but moving expert layers between CPU and GPU can change "
              "greedy output, so identity checks stay against that "
              "baseline output and must be measured with the output md5 "
              "check, never assumed."
              % (_oom_hint(e) or str(e),
                 probed_n,
                 placement.get("why") or "placement"),
              file=err)
    try:
        proposal = coordinate_descent(
            runner, knobs=knobs, reps=reps, noise_frac=noise,
            start=baseline_start,
            include_output_changing=include_oc, max_new=max_new)
    except ValueError as e:
        print("error: %s" % e, file=err)
        _llama_error_os_notes(err, os_sensor)
        return 2
    except RuntimeError as e:
        print("error: %s" % e, file=err)
        _llama_error_os_notes(err, os_sensor)
        return 2
    if baseline_placement is not None:
        proposal["baseline_placement"] = baseline_placement
    if isinstance(runner, RealRunner):
        proposal["engine_bin"] = runner.engine_binary()
        proposal["engine_version"] = runner.engine_version()
    path = write_proposal(proposal, state_dir=io.state_dir if io is not None else None)
    if getattr(args, "json", False):
        result = dict(proposal)
        if os_notes is not None:
            result["os"] = os_name
            result["os_notes"] = os_notes
        print(json.dumps(result, indent=2, sort_keys=True), file=out)
    else:
        text = render_proposal(proposal, path=path, technical=technical)
        if os_notes is not None:
            text += "\n\n" + "\n".join(os_notes)
        print(text, file=out)
    return 0
