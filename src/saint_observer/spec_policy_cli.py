"""Read-only CLI replay of the per-step draft length policy and live early stop.

Reuses spec_policy.KPolicy and spec_policy.SessionSwitch on caller-supplied
observations from a JSON file. It starts no engine, runs no measurement,
changes no setting, edits no weights, and claims no speedup. Items 23 and 24
remain open for Jin: this command reports the policy calculation only and does
not accept the bounded identity claims. Live K>0 drafting is off by default in
the engine (which defaults to lossless fixed K=0), opt-in, and labeled "changes
output" relative to no-draft greedy decoding.
"""
import json
import math
import sys

from . import oslayer, spec_policy

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE
CONFIRMED_OS = ("linux", "windows", "macos")

NEEDS_INPUTS = (
    "Inputs needed: --inputs PATH, a caller-supplied JSON file holding an "
    "observations list (or a JSON object with an observations list and optional "
    "policy and switch config objects). Each observation needs integer k, "
    "integer n_accepted (0 to k), and numeric seconds (0 or null when not "
    "measured); optional tokens, t_k and t_0 override the session-switch "
    "defaults (n_accepted + 1, policy.switch_t_k(k), policy.step_time(0)). "
    "Saint does not start an engine, measure, or invent observations."
)

FEATURE_OS_DIFFERENCES = (
    ("Per-step draft length policy (KPolicy)", (
        "replaying supplied observations is local Python arithmetic; "
        "live per-step K choice in generation needs an engine build that "
        "implements it (such as saint-spec), stays off by default (lossless "
        "fixed K=0), and is labeled changes output when K>0 is opted in.",
        "the same replay arithmetic applies, but Saint has no "
        "confirmed Windows engine build with live per-step K choice, so live "
        "use is not recommended here and stays off by default.",
        "the same replay arithmetic applies, but Saint has no confirmed "
        "macOS engine build with live per-step K choice (Metal builds are "
        "separate), so live use is not recommended here and stays off by default.",
    )),
    ("Live early stop (SessionSwitch)", (
        "replaying supplied window observations is local Python "
        "arithmetic; the live off-switch depends on the engine runtime, "
        "only runs when K>0 drafting is opted in (changes output), and "
        "stays off by default.",
        "the same replay arithmetic applies, but Saint has no "
        "confirmed Windows engine runtime for the live off-switch, so live use "
        "is not recommended here and stays off by default.",
        "the same replay arithmetic applies, but Saint has no confirmed "
        "macOS engine runtime for the live off-switch, so live use is not "
        "recommended here and stays off by default.",
    )),
)

_POLICY_KEYS = ("k_set", "prior_accept", "ema", "prior_cost_per_k",
                "calib_steps", "explore_every")
_SWITCH_KEYS = ("window", "n_bad", "hysteresis", "backoff0", "backoff_max")


def os_explanation(sensor):
    """Explain the detected OS and Linux, Windows and macOS differences per feature."""
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    os_name = sensor.get("os", "unknown")
    lines = ["Spec policy OS notes (read-only replay, off by default):"]
    if os_name in CONFIRMED_OS:
        lines.append("  OS detected: " + oslayer.detected_os_phrase(sensor))
    else:
        lines.append("  OS detected: unknown.")
        lines.append("  " + UNKNOWN_PHRASE)
    for feature, differences in FEATURE_OS_DIFFERENCES:
        lines.append("  " + feature + ":")
        for label, text in zip(("Linux", "Windows", "macOS"), differences):
            lines.append("    %s: %s" % (label, text))
    lines.append("  Unknown OS: support cannot be confirmed, so Saint will "
                 "not recommend either feature.")
    return "\n".join(lines)


def _integer(value, name, minimum=None):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("%s must be an integer" % name)
    if minimum is not None and value < minimum:
        raise ValueError("%s must be at least %d" % (name, minimum))
    return value


def _number(value, name, minimum=None, allow_none=False):
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("%s must be a number" % name)
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("%s must be finite" % name)
    if minimum is not None and number < minimum:
        raise ValueError("%s must be at least %s" % (name, minimum))
    return number


def _config(data):
    if isinstance(data, list):
        return {}, {}, data
    if not isinstance(data, dict):
        raise ValueError("inputs JSON must be an object or a list of observations")
    policy_cfg = data.get("policy", {})
    switch_cfg = data.get("switch", {})
    if not isinstance(policy_cfg, dict) or not isinstance(switch_cfg, dict):
        raise ValueError("policy and switch config must be JSON objects")
    unknown_policy = set(policy_cfg) - set(_POLICY_KEYS)
    unknown_switch = set(switch_cfg) - set(_SWITCH_KEYS)
    if unknown_policy:
        raise ValueError("unknown policy config keys: %s"
                         % ", ".join(sorted(unknown_policy)))
    if unknown_switch:
        raise ValueError("unknown switch config keys: %s"
                         % ", ".join(sorted(unknown_switch)))
    if "observations" not in data or not isinstance(data["observations"], list):
        raise ValueError("inputs JSON needs an observations list")
    return policy_cfg, switch_cfg, data["observations"]


def replay(data):
    """Replay caller-supplied observations through KPolicy and SessionSwitch."""
    policy_cfg, switch_cfg, observations = _config(data)
    policy_kwargs = {}
    if "k_set" in policy_cfg:
        k_set = policy_cfg["k_set"]
        if not isinstance(k_set, list) or not k_set:
            raise ValueError("policy.k_set must be a non-empty list of integers")
        policy_kwargs["k_set"] = tuple(
            _integer(k, "policy.k_set entry", 0) for k in k_set)
    for key in ("prior_accept", "ema", "prior_cost_per_k"):
        if key in policy_cfg:
            policy_kwargs[key] = _number(policy_cfg[key], "policy." + key, 0.0)
    if "prior_accept" in policy_kwargs and policy_kwargs["prior_accept"] > 1.0:
        raise ValueError("policy.prior_accept must be at most 1")
    if "ema" in policy_kwargs and policy_kwargs["ema"] <= 0.0:
        raise ValueError("policy.ema must be greater than 0 and at most 1")
    if "ema" in policy_kwargs and policy_kwargs["ema"] > 1.0:
        raise ValueError("policy.ema must be greater than 0 and at most 1")
    for key in ("calib_steps", "explore_every"):
        if key in policy_cfg:
            policy_kwargs[key] = _integer(policy_cfg[key], "policy." + key, 0)
    pol = spec_policy.KPolicy(**policy_kwargs)

    switch_kwargs = {}
    for key in ("window", "n_bad", "backoff0", "backoff_max"):
        if key in switch_cfg:
            switch_kwargs[key] = _integer(switch_cfg[key], "switch." + key, 1)
    if "hysteresis" in switch_cfg:
        switch_kwargs["hysteresis"] = _number(switch_cfg["hysteresis"],
                                              "switch.hysteresis", 0.0)
    sw = spec_policy.SessionSwitch(**switch_kwargs)
    if sw.backoff_max < sw.backoff0:
        raise ValueError("switch.backoff_max must be at least switch.backoff0")

    steps = []
    for index, obs in enumerate(observations):
        if not isinstance(obs, dict):
            raise ValueError("observations[%d] must be an object" % index)
        unknown_fields = set(obs) - {"k", "n_accepted", "seconds",
                                     "tokens", "t_k", "t_0"}
        if unknown_fields:
            raise ValueError("observations[%d] has unknown fields: %s"
                             % (index, ", ".join(sorted(unknown_fields))))
        for required in ("k", "n_accepted", "seconds"):
            if required not in obs:
                raise ValueError("observations[%d] needs %s" % (index, required))
        k = _integer(obs.get("k"), "observations[%d].k" % index, 0)
        if k not in pol.k_set:
            raise ValueError("observations[%d].k (%d) is not in policy k_set"
                             % (index, k))
        n_accepted = _integer(obs.get("n_accepted"),
                              "observations[%d].n_accepted" % index, 0)
        if n_accepted > k:
            raise ValueError("observations[%d].n_accepted must not exceed k"
                             % index)
        seconds = _number(obs.get("seconds"),
                          "observations[%d].seconds" % index, 0.0,
                          allow_none=True)
        tokens = _number(obs.get("tokens", n_accepted + 1),
                         "observations[%d].tokens" % index, 0.0)

        pol.observe(k, n_accepted, seconds)
        raw_t_k, raw_t_0 = obs.get("t_k"), obs.get("t_0")
        t_k = (pol.switch_t_k(k) if raw_t_k is None else
               _number(raw_t_k, "observations[%d].t_k" % index, 0.0))
        t_0 = (pol.step_time(0) if raw_t_0 is None else
               _number(raw_t_0, "observations[%d].t_0" % index, 0.0))
        if t_k <= 0 or t_0 <= 0:
            raise ValueError("observations[%d] t_k and t_0 must be positive"
                             % index)
        drafting = sw.observe(tokens, k, t_k, t_0)
        steps.append({
            "index": index,
            "k": k,
            "n_accepted": n_accepted,
            "seconds": seconds,
            "drafting_after_step": bool(drafting),
        })

    drafting = sw.drafting()
    chosen_k = pol.choose() if drafting else 0
    return {
        "steps_replayed": len(observations),
        "chosen_k": chosen_k,
        "best_k": pol.best(),
        "drafting": drafting,
        "probing": sw.probing,
        "calibration_steps_observed": pol.steps,
        "calib_steps": pol.calib_steps,
        "k_set": list(pol.k_set),
        "expected_tokens": {str(k): pol.expected_tokens(k) for k in pol.k_set},
        "step_time_seconds": {str(k): pol.step_time(k) for k in pol.k_set},
        "acceptance": list(pol.acc),
        "switch_events": list(sw.events),
        "switch_backoff": sw.backoff,
        "last_utility": sw.last_u,
        "changes_output_vs_no_draft": True,
        "steps": steps,
    }


def render_text(report):
    """Render the replay report with the report-only and open-claim notices."""
    lines = [
        "Spec policy replay (caller-supplied observations only, read-only):",
        "  Observations replayed: %d" % report["steps_replayed"],
        "  Chosen K for next step: %d" % report["chosen_k"],
        "  Best K by expected tokens per second (before exploration): %d"
        % report["best_k"],
        "  Drafting stays on: %s (probing: %s)"
        % ("yes" if report["drafting"] else "no",
           "yes" if report["probing"] else "no"),
        "  Calibration steps observed: %d of %d"
        % (report["calibration_steps_observed"], report["calib_steps"]),
    ]
    if report["switch_events"]:
        lines.append("  Session switch events: %s"
                     % ", ".join(report["switch_events"]))
    if report["last_utility"] is not None:
        lines.append("  Last completed window utility: %.4f"
                     % report["last_utility"])
    for k in report["k_set"]:
        key = str(k)
        lines.append("  K=%d: expected tokens %.4f, step time %.6f s"
                     % (k, report["expected_tokens"][key],
                        report["step_time_seconds"][key]))
    lines.extend((
        "Items 23 and 24 stay open for Jin: this command reports the policy "
        "calculation only and does not accept the bounded identity claims.",
        "Changes output: live K>0 drafting is opt-in and can change tokens "
        "relative to no-draft greedy decoding (upstream llama.cpp multi-token "
        "verify numerics). Saint's engine defaults to lossless fixed K=0; "
        "adaptive K and fixed K>0 must be requested explicitly.",
        "Off by default: this is a report of the policy calculation, not a "
        "change to generation. No engine was started, nothing was measured, "
        "no setting was changed, and no weights were edited. Stock weights "
        "only, and no speedup was measured or is claimed.",
    ))
    return "\n".join(lines)


def show_spec_policy(args, sensor=None, out=None, err=None):
    """Print the policy replay from --inputs PATH; exit 0 ok, 2 bad or missing input."""
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    if sensor is None:
        sensor = oslayer.detect(which=lambda _name: None,
                                read_text=lambda _path: None,
                                run=lambda _argv: None)
    notes = os_explanation(sensor)
    path = getattr(args, "inputs", None)
    if not path or not str(path).strip():
        print(NEEDS_INPUTS, file=err)
        print(notes, file=err)
        return 2
    try:
        with open(str(path).strip(), "r", encoding="utf-8") as handle:
            data = json.load(handle)
        report = replay(data)
    except (OSError, UnicodeError, ValueError, TypeError, KeyError,
            IndexError, OverflowError, ZeroDivisionError, RecursionError) as exc:
        print("spec-policy: %s" % exc, file=err)
        print(NEEDS_INPUTS, file=err)
        print(notes, file=err)
        return 2

    if getattr(args, "json", False):
        payload = dict(report)
        payload["os"] = sensor.get("os", "unknown") if isinstance(sensor, dict) else "unknown"
        payload["os_explanation"] = notes
        payload["measured_speedup"] = False
        payload["accepted_bounded_identity_claims"] = False
        payload["report_only"] = render_text(report)
        print(json.dumps(payload, indent=2, sort_keys=True), file=out)
    else:
        print(render_text(report), file=out)
        print(notes, file=out)
    return 0


cmd_spec_policy = show_spec_policy
