"""Read-only CLI for looped-model drafting helpers (Update 2 items 30 and 32).

Reuses loop_plan.agreement, loop_plan.recommend_draft_passes and
loop_plan.looped_k_set on caller-supplied token runs or a caller-supplied GGUF
header. Starts no engine, runs no measurement, patches no runtime, changes no
setting, edits no weights, and claims no speedup. Every kept token is verified
at full depth; live self-drafting from fewer passes (item 31) stays deferred
to Update 3. Items 22 to 24 stay open for Jin: this report does not accept the
bounded identity claims.
"""
import json
import math
import sys

from . import gguf_bytes, loop_plan, oslayer

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE
CONFIRMED_OS = ("linux", "windows", "macos")

NEEDS_INPUTS = (
    "Inputs needed: one of --inputs PATH (a caller-supplied JSON file with "
    "pass_agreement and/or shorter_drafts sections), --gguf PATH (a "
    "caller-supplied GGUF header checked for loop metadata), --looped or "
    "--not-looped (to print the draft K set directly). Optional: --json. "
    "Saint does not collect token runs, search for models, start an engine, "
    "or invent token ids."
)

ESTIMATE_NOTE = (
    "Draft only, every kept token verified at full depth. No engine was "
    "started or patched, no token runs were collected, no setting was "
    "changed, and no weights were edited. Stock weights only, and no "
    "speedup was measured or is claimed. Live self-drafting from fewer "
    "passes (item 31) stays deferred to Update 3."
)

OPEN_CLAIMS_NOTE = (
    "Items 22, 23 and 24 stay open for Jin: this report runs the planner "
    "arithmetic only and does not accept the bounded identity claims."
)

FEATURE_OS_DIFFERENCES = (
    ("Pass-p agreement probe (Update 2 item 30)", (
        "comparing caller-supplied token id lists is local Python "
        "arithmetic with ordinary file permissions; Saint confirmed "
        "looped-model runs only on Linux, and any draft-pass choice is "
        "draft only with every kept token verified at full depth.",
        "the same token-list arithmetic and JSON file reads apply with "
        "drive paths and ACL permissions, but Saint has no confirmed "
        "Windows looped-model engine run, so live drafting is not "
        "recommended there.",
        "the same token-list arithmetic and JSON file reads apply with "
        "POSIX permissions (macOS privacy controls may restrict file "
        "access), but Saint has no confirmed macOS looped-model engine "
        "run (Metal builds are separate), so live drafting is not "
        "recommended there.",
    )),
    ("Shorter-draft defaults for looped models (Update 2 item 32)", (
        "reading a caller-supplied GGUF header and computing the K set "
        "are local reads and integer arithmetic; loop metadata names "
        "depend on the engine build, and live drafting stays off by "
        "default.",
        "the same GGUF header read and K-set arithmetic apply, but "
        "Windows looped-model engine builds are not confirmed by Saint, "
        "so live drafting is not recommended there.",
        "the same GGUF header read and K-set arithmetic apply, but macOS "
        "loop metadata and Metal builds are not confirmed by Saint, so "
        "live drafting is not recommended there.",
    )),
)


def os_explanation(sensor):
    """Explain the detected OS and Linux, Windows and macOS differences per feature."""
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    os_name = sensor.get("os", "unknown")
    lines = ["Looped-model drafting OS notes (read-only planner, off by default):"]
    if os_name in CONFIRMED_OS:
        lines.append("  " + oslayer.detected_os_phrase(sensor))
    else:
        lines.append("  Detected OS: unknown.")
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


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("%s must be a number" % name)
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("%s must be finite" % name)
    return number


def _token_runs(value, name):
    if not isinstance(value, list) or not value:
        raise ValueError("%s must be a non-empty list of token id lists" % name)
    runs = []
    for i, run in enumerate(value):
        if not isinstance(run, list) or not run:
            raise ValueError("%s[%d] must be a non-empty list of token ids" % (name, i))
        if any(type(token_id) is not int or token_id < 0 for token_id in run):
            raise ValueError("%s[%d] token ids must be non-negative integers" % (name, i))
        runs.append(list(run))
    return runs


def _pass_agreement(section):
    if not isinstance(section, dict):
        raise ValueError("pass_agreement must be an object")
    unknown = set(section) - {"draft_runs", "full_runs", "proposed_p", "threshold"}
    if unknown:
        raise ValueError("pass_agreement has unknown fields: %s"
                         % ", ".join(sorted(unknown)))
    draft_runs = _token_runs(section.get("draft_runs"), "pass_agreement.draft_runs")
    full_runs = _token_runs(section.get("full_runs"), "pass_agreement.full_runs")
    threshold = _number(section.get("threshold", loop_plan.DEFAULT_AGREEMENT_THRESHOLD),
                        "pass_agreement.threshold")
    proposed_p = None
    if section.get("proposed_p") is not None:
        proposed_p = _integer(section["proposed_p"], "pass_agreement.proposed_p", 1)
    agreement = loop_plan.agreement(draft_runs, full_runs)
    verdict = loop_plan.recommend_draft_passes(
        agreement, threshold=threshold, proposed_p=proposed_p)
    return {
        "draft_runs": len(draft_runs),
        "positions_compared": len(agreement["per_position"]),
        "overall_agreement": agreement["overall"],
        "prefix_len_mean": agreement["prefix_len_mean"],
        "prefix_ratio": agreement["prefix_ratio"],
        "threshold": threshold,
        "proposed_p": proposed_p,
        "planner_recommend": bool(verdict["recommend"]),
        "draft_passes": verdict["p"],
        "label": verdict["label"],
        "reason": verdict["reason"],
    }


def _shorter_drafts(section, source=None):
    if not isinstance(section, dict):
        raise ValueError("shorter_drafts must be an object")
    unknown = set(section) - {"looped", "gguf", "k_set", "max_k"}
    if unknown:
        raise ValueError("shorter_drafts has unknown fields: %s"
                         % ", ".join(sorted(unknown)))
    looped = None
    if "gguf" in section and section["gguf"] is not None:
        path = section["gguf"]
        if not isinstance(path, str) or not path.strip():
            raise ValueError("shorter_drafts.gguf must be a non-empty path string")
        looped, detected_source = _loop_from_gguf(path.strip())
        source = "gguf:%s (%s)" % (path.strip(), detected_source)
    if "looped" in section and section["looped"] is not None:
        if "gguf" in section and section["gguf"] is not None:
            raise ValueError("shorter_drafts takes either looped or gguf, not both")
        if not isinstance(section["looped"], bool):
            raise ValueError("shorter_drafts.looped must be true or false")
        looped = section["looped"]
        source = "caller-supplied flag"
    if looped is None:
        raise ValueError("shorter_drafts needs looped (true or false) or a gguf path")
    k_set = loop_plan.spec_policy.K_SET_DEFAULT
    if "k_set" in section and section["k_set"] is not None:
        if not isinstance(section["k_set"], list) or not section["k_set"]:
            raise ValueError("shorter_drafts.k_set must be a non-empty list of integers")
        k_set = tuple(_integer(k, "shorter_drafts.k_set entry", 0)
                      for k in section["k_set"])
    max_k = loop_plan.LOOPED_MAX_K
    if "max_k" in section and section["max_k"] is not None:
        max_k = _integer(section["max_k"], "shorter_drafts.max_k", 1)
    trimmed, reason = loop_plan.looped_k_set(looped, k_set=k_set, max_k=max_k)
    return {
        "looped": looped,
        "source": source,
        "default_k_set": list(loop_plan.spec_policy.K_SET_DEFAULT),
        "k_set": list(trimmed),
        "max_verify_width": trimmed[-1] + 1,
        "reason": reason,
    }


def _loop_from_gguf(path):
    info = gguf_bytes.parse_gguf(path)
    loop = gguf_bytes.detect_looped(info["metadata"])
    return bool(loop["looped"]), str(loop["source"])


def build_report(args, sensor=None):
    """Compute the read-only loop-drafting report from parsed CLI arguments."""
    sensor = oslayer.detect(which=lambda _name: None,
                            read_text=lambda _path: None,
                            run=lambda _argv: None) if sensor is None else sensor
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    os_name = sensor.get("os", "unknown")
    confirmed = os_name in CONFIRMED_OS

    inputs = getattr(args, "inputs", None)
    gguf = getattr(args, "gguf", None)
    looped_flag = getattr(args, "looped", False)
    not_looped_flag = getattr(args, "not_looped", False)
    if sum(1 for flag in (bool(gguf), bool(looped_flag), bool(not_looped_flag)) if flag) > 1:
        raise ValueError("use only one of --gguf, --looped, or --not-looped")
    if inputs and (gguf or looped_flag or not_looped_flag):
        raise ValueError("--inputs cannot be combined with --gguf, --looped, or --not-looped")
    if not (inputs or gguf or looped_flag or not_looped_flag):
        raise ValueError(NEEDS_INPUTS)

    report = {
        "read_only": True,
        "stock_weights_only": True,
        "measured_speedup": False,
        "accepted_bounded_identity_claims": False,
        "os": os_name,
        "os_confirmed": confirmed,
        "recommendation_withheld": not confirmed,
        "unsupported_notice": None if confirmed else UNKNOWN_PHRASE,
        "os_explanation": os_explanation(sensor),
        "pass_agreement": None,
        "shorter_drafts": None,
    }
    if inputs:
        with open(str(inputs).strip(), "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError("inputs JSON must be an object")
        unknown = set(data) - {"pass_agreement", "shorter_drafts"}
        if unknown:
            raise ValueError("inputs JSON has unknown sections: %s"
                             % ", ".join(sorted(unknown)))
        if "pass_agreement" not in data and "shorter_drafts" not in data:
            raise ValueError("inputs JSON needs pass_agreement or shorter_drafts")
        if "pass_agreement" in data:
            report["pass_agreement"] = _pass_agreement(data["pass_agreement"])
        if "shorter_drafts" in data:
            report["shorter_drafts"] = _shorter_drafts(data["shorter_drafts"])
    if gguf:
        looped, source = _loop_from_gguf(str(gguf).strip())
        report["shorter_drafts"] = _shorter_drafts(
            {"looped": looped},
            source="gguf:%s (%s)" % (str(gguf).strip(), source))
    elif looped_flag or not_looped_flag:
        report["shorter_drafts"] = _shorter_drafts({"looped": bool(looped_flag)})
    return report


def render_text(report):
    lines = [
        "Looped-model drafting planner (caller-supplied inputs only, read-only):",
        "",
        report["os_explanation"],
        "",
    ]
    agreement = report["pass_agreement"]
    if agreement is not None:
        lines.extend((
            "Pass-p agreement probe (Update 2 item 30):",
            "  Paired runs compared: %d (%d token positions)"
            % (agreement["draft_runs"], agreement["positions_compared"]),
            "  Overall token agreement: %.4f (threshold %.4f)"
            % (agreement["overall_agreement"], agreement["threshold"]),
            "  Mean matching prefix length: %.4f tokens (%.4f of positions)"
            % (agreement["prefix_len_mean"], agreement["prefix_ratio"]),
            "  Label: %s" % agreement["label"],
        ))
        if report["recommendation_withheld"]:
            lines.append("  Planner arithmetic result: %s" % agreement["reason"])
            lines.append("  " + UNKNOWN_PHRASE)
        else:
            lines.append("  Planner result: %s" % agreement["reason"])
            if agreement["proposed_p"] is None:
                lines.append("  No proposed_p was supplied, so no draft pass count was recommended.")
        lines.append("")

    shorter = report["shorter_drafts"]
    if shorter is not None:
        lines.extend((
            "Shorter-draft defaults for looped models (Update 2 item 32):",
            "  Looped model: %s (%s)" % ("yes" if shorter["looped"] else "no",
                                          shorter["source"]),
            "  Default K set: %s" % ", ".join(str(k) for k in shorter["default_k_set"]),
            "  Draft K set: %s" % ", ".join(str(k) for k in shorter["k_set"]),
            "  Max verify width: %d" % shorter["max_verify_width"],
            "  Reason: %s" % shorter["reason"],
            "",
        ))

    lines.append(ESTIMATE_NOTE)
    lines.append(OPEN_CLAIMS_NOTE)
    if report["recommendation_withheld"]:
        lines.append("No recommendation is made on this machine.")
    return "\n".join(lines)


def cmd_loop_drafting(args, sensor=None, out=None, err=None):
    """Entry point for `saint-tuner loop-drafting`; exit 0 ok, 2 bad or missing input."""
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    sensor = oslayer.detect(which=lambda _name: None,
                            read_text=lambda _path: None,
                            run=lambda _argv: None) if sensor is None else sensor
    notes = os_explanation(sensor)
    try:
        report = build_report(args, sensor=sensor)
    except (OSError, UnicodeError, ValueError, TypeError, KeyError,
            IndexError, OverflowError, ZeroDivisionError, RecursionError) as exc:
        message = str(exc)
        print("loop-drafting: %s" % message, file=err)
        if message != NEEDS_INPUTS:
            print(NEEDS_INPUTS, file=err)
        print(notes, file=err)
        return 2

    if getattr(args, "json", False):
        print(json.dumps(report, indent=2, sort_keys=True), file=out)
    else:
        print(render_text(report), file=out)
    return 0
