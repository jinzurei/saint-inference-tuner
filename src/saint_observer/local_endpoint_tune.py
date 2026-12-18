"""Advice-only OpenAI-compatible local endpoint tuning.

This target is advice only and never starts any server: it prints a
sweep-plan-style summary for OpenAI-compatible local endpoint engines
(llama.cpp / ik_llama.cpp / vllm / sglang style servers) using the same
knob table as llama.cpp. The knobs are llama.cpp launch flags; the label
for every knob is the same: "advice only, not measured by Saint yet".
No knob support is claimed for the wrapper engines (ollama, lm-studio)
because they carry no per-engine knobs.
"""
import sys

from . import llama_cpp_tune
from . import oslayer

ADVICE_ONLY = ("advice only: this tuning target never starts, installs, downloads, "
               "or switches an engine; every change needs your explicit approval each time")

ENDPOINT_TARGETS = ("local-endpoint", "local_endpoint", "openai-compatible")


def render_plan(knobs=None, include_output_changing=False, technical=False):
    lines = ["Saint local-endpoint endpoint tuning plan (advice only)", ""]
    sweep = [k for k in llama_cpp_tune.KNOBS
             if k["auto_tune"] or include_output_changing]
    if knobs:
        sweep = [llama_cpp_tune.get_knob(k) for k in knobs]
    lines.append("knobs to sweep:")
    for knob in sweep:
        cands = ", ".join(llama_cpp_tune.format_value(c) for c in knob["candidates"])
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
    lines.append("same llama.cpp launch-flag shape; the target never launches a server")
    if not include_output_changing:
        lines.append("knobs that change output (KV cache types, flash attention, "
                     "--n-cpu-moe opt-in) are not swept by default; opt in with "
                     "--include-output-changing")
    lines.append("")
    lines.append(ADVICE_ONLY)
    lines.append("")
    lines.append("NOTE: these knobs are llama.cpp-class launch flags; for wrapper "
                 "engines (ollama, lm-studio) Saint has no per-engine knobs.")
    return "\n".join(lines)


def cmd_tune(args, out=None, err=None, io=None, runner=None,
             os_sensor=None):
    """The saint-tuner tune command, local-endpoint target (advice only).

    Dry-run by default: prints the sweep plan without starting anything.
    Exit 0 ok, 2 bad input or refused.
    """
    import json
    out = out if out is not None else sys.stdout
    err = err if err is not None else sys.stderr
    target = getattr(args, "target", None)
    if target not in ENDPOINT_TARGETS:
        print("error: the local-endpoint target accepts 'local-endpoint'",
              file=err)
        return 2

    os_notes = None
    os_name = None
    supported = None
    if os_sensor is not None:
        os_name = os_sensor.get("os", "unknown") if isinstance(os_sensor, dict) else "unknown"
        os_notes = oslayer.engine_notes(os_sensor, ("llama_cpp_cuda", "llama_cpp_metal"))
        if os_name == "unknown":
            print(oslayer.UNKNOWN_PHRASE, file=out)
            print("\n".join(os_notes), file=out)
            return 2
        supported = True

    technical = bool(getattr(args, "technical", False))
    knobs = getattr(args, "knobs", None)
    include_oc = bool(getattr(args, "include_output_changing", False))
    if knobs:
        knobs = [k.strip() for k in str(knobs).split(",") if k.strip()]

    text = render_plan(knobs=knobs, include_output_changing=include_oc,
                       technical=technical)
    if os_notes is not None:
        text += "\n\n" + "\n".join(os_notes)
    if getattr(args, "json", False):
        print(json.dumps({"target": "local-endpoint", "plan": text,
                          "technical": technical,
                          "include_output_changing": include_oc,
                          "os": os_name},
                         indent=2, sort_keys=True), file=out)
    else:
        print(text, file=out)
    return 0
