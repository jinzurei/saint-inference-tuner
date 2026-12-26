"""Read-only CLI for comparing caller-supplied greedy token identity files."""
import json
import os
import sys

from . import identity, oslayer


def os_explanation(sensor):
    """Explain local JSON-file handling on each platform."""
    sensor = sensor if isinstance(sensor, dict) else {"os": "unknown"}
    os_name = sensor.get("os", "unknown")
    os_label = {"linux": "Linux", "windows": "Windows",
                "macos": "macOS"}.get(os_name, "unknown")
    lines = ["Output identity comparison (read-only local files):",
             "OS detected: " + os_label + "."]
    if os_name == "unknown":
        lines.append(oslayer.UNKNOWN_PHRASE)
    else:
        lines.append(oslayer.detected_os_phrase(sensor))
    lines.extend((
        "  Linux: reads the supplied JSON files using ordinary file permissions.",
        "  Windows: reads the same JSON files using drive paths and ACL permissions.",
        "  macOS: reads the same JSON files using POSIX permissions; privacy controls may restrict access.",
    ))
    return "\n".join(lines)


def missing_files_message():
    return ("identity needs --baseline PATH and --candidate PATH, each naming "
            "a caller-supplied JSON file mapping prompt ids to objects with "
            "a list of integer token ids and optional text. It does not collect tokens or "
            "invent token ids.")


def _read_runs(path, label):
    if not os.path.isfile(path):
        raise FileNotFoundError("%s file not found: %s" % (label, path))
    with open(path, "r", encoding="utf-8") as source:
        runs = json.load(source)
    if not isinstance(runs, dict):
        raise ValueError("%s file must contain a JSON object mapping prompt ids to runs" % label)
    for prompt_id, run in runs.items():
        if not isinstance(prompt_id, str) or not isinstance(run, dict):
            raise ValueError("%s file entries must map prompt ids to run objects" % label)
        if not isinstance(run.get("tokens"), list):
            raise ValueError("%s run %r must contain a tokens list" % (label, prompt_id))
        if any(type(token_id) is not int or token_id < 0
               for token_id in run["tokens"]):
            raise ValueError("%s run %r token ids must be non-negative integers"
                             % (label, prompt_id))
        if "text" in run and not isinstance(run["text"], str):
            raise ValueError("%s run %r text must be a string" % (label, prompt_id))
    return runs


def render_text(report):
    lines = [
        "Output identity comparison (caller-supplied greedy token ids)",
        "Label: " + report["label"],
        "Identical prompts: %d/%d" % (report["passed"], report["total"]),
        "Generated tokens compared: baseline %d, candidate %d" % (
            report.get("generated_tokens_base", 0), report.get("generated_tokens_cand", 0)),
    ]
    for prompt_id, result in report["per_prompt"].items():
        if result.get("identical"):
            lines.append("  %s: output unchanged (token ids identical)" % prompt_id)
        elif result.get("missing"):
            lines.append("  %s: changes output (missing from candidate)" % prompt_id)
        else:
            detail = "first token divergence at %d" % result["first_divergence"]
            extra = ""
            if "baseline_token" in result or "candidate_token" in result:
                base_tok = result.get("baseline_token")
                cand_tok = result.get("candidate_token")
                extra = "; baseline token %s, candidate token %s" % (
                    "end of trace" if base_tok is None else base_tok,
                    "end of trace" if cand_tok is None else cand_tok,
                )
            lines.append("  %s: changes output (%s)%s" % (prompt_id, detail, extra))
            if result.get("baseline_text_snippet") is not None or result.get("candidate_text_snippet") is not None:
                lines.append("    baseline text: %s" % result.get("baseline_text_snippet", ""))
                lines.append("    candidate text: %s" % result.get("candidate_text_snippet", ""))
    lines.extend((
        "No speedup was measured or is claimed.",
        "No server was contacted, no inference was sent, no setting was changed, "
        "and no weights were edited.",
    ))
    return "\n".join(lines)


def cmd_identity(args, os_sensor=None, out=None, err=None):
    """Compare local token-id files; errors exit with code 2."""
    sensor = os_sensor if os_sensor is not None else oslayer.detect()
    stream = out if out is not None else sys.stdout
    error_stream = err if err is not None else sys.stderr
    try:
        if not args.baseline or not args.candidate:
            raise ValueError(missing_files_message())
        baseline = _read_runs(args.baseline, "baseline")
        candidate = _read_runs(args.candidate, "candidate")
        if not baseline:
            raise ValueError("baseline JSON must contain at least one prompt")
        report = identity.compare(baseline, candidate)
    except (OSError, ValueError, TypeError) as error:
        message = ("could not read identity JSON file (%s)" % error
                   if isinstance(error, OSError) else str(error))
        print("identity: %s" % message, file=error_stream)
        guidance = missing_files_message()
        if message != guidance:
            print(guidance, file=error_stream)
        print(os_explanation(sensor), file=error_stream)
        return 2
    print(render_text(report), file=stream)
    print(os_explanation(sensor), file=stream)
    return 0
