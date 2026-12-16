"""Read-only CLI presentation for the opt-in thinking-budget hint."""

import sys

from . import hints, oslayer, reasoning_guard


def os_explanation(sensor):
    """Explain detected OS and the platform differences for this feature."""
    os_name = (sensor or {}).get("os", "unknown")
    lines = ["Thinking-budget hint OS notes:"]
    if os_name == "unknown":
        lines.extend(("Detected OS: unknown.", oslayer.UNKNOWN_PHRASE))
    else:
        lines.append(oslayer.detected_os_phrase(sensor))
    lines.extend((
        "  Linux: the arithmetic and display are local; engine options may "
        "depend on the installed server or launcher.",
        "  Windows: the arithmetic and display are the same; Windows engine "
        "builds and launchers may expose different options.",
        "  macOS: the arithmetic and display are the same; Metal, MLX and "
        "other engine builds may expose different options.",
        "  Saint never applies an option. Support is engine-build-specific, "
        "not established by detecting the OS.",
        "  Stock weights only: no weights, engine settings or processes are "
        "changed.",
    ))
    return "\n".join(lines)


def build_report(args, sensor):
    """Validate inputs and build the read-only advice report."""
    context_values = (args.n_ctx, args.prompt_tokens, args.answer_reserve)
    has_context = [value is not None for value in context_values]
    if any(has_context) and not all(has_context):
        raise ValueError(
            "--n-ctx, --prompt-tokens, and --answer-reserve must be supplied together")

    available = None
    if all(has_context):
        available = reasoning_guard.suggest_thinking_budget(*context_values)

    budget = args.budget_tokens
    if budget is None and available is not None:
        budget = available
    result = hints.thinking_budget_hint(
        is_reasoning_model=args.reasoning_model,
        budget_tokens=budget,
        think_end_token_id=args.think_end_token_id,
        bias=args.bias)
    return {
        "os": (sensor or {}).get("os", "unknown"),
        "os_explanation": os_explanation(sensor),
        "context_budget": available,
        "hint": result,
    }


def render_text(report, include_os=True):
    """Render a report without executing any suggested engine options."""
    lines = []
    hint = report["hint"]
    if not hint["applies"]:
        lines.append("Thinking-budget hint does not apply: the model is not "
                     "marked as a reasoning model.")
    elif report["os"] == "unknown":
        lines.append("Recommendation withheld because OS support could not "
                     "be confirmed.")
    else:
        lines.extend((
            "Label: changes output; opt-in.",
            "Thinking-budget hint: %s." % hint["label"],
            "Opt-in advice only; the hint changes output and may reduce "
            "answer quality on hard problems.",
            "Hint: %s." % hint["hint"],
            "Measure wall-clock time to a finished answer, not tokens per "
            "second. No measured speedup is claimed.",
        ))
        if report["context_budget"] is not None:
            lines.append("Remaining reasoning-token budget: %d."
                         % report["context_budget"])
        if hint["suggested_flags"]:
            lines.append("Suggested flags for you to review and apply "
                         "yourself (Saint does not apply them):")
            lines.extend("  " + flag for flag in hint["suggested_flags"])
    if include_os:
        lines.append(report["os_explanation"])
    return "\n".join(lines)


def cmd_thinking_budget(args, sensor=None, out=None, err=None):
    """Print the hint; return 0 on success and 2 for invalid input."""
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    sensor = oslayer.detect() if sensor is None else sensor
    try:
        report = build_report(args, sensor)
    except ValueError as exc:
        print("thinking-budget: %s" % exc, file=err)
        print(os_explanation(sensor), file=err)
        return 2
    print(render_text(report), file=out)
    return 0
