"""Read-only report of the retained Update 2 graph-v1 performance bar."""
import argparse
import json
import math
import sys
from pathlib import Path

from . import oslayer

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE
CONFIRMED_OS = ("linux", "windows", "macos")
ROOT = Path(__file__).resolve().parents[2]
P14 = Path("bench/graph-update2-20261211-p14")
BAR_SUMMARY = P14 / "update2-control-nodraft" / "summary.json"
DISQUALIFIED_SUMMARY = P14 / "update2" / "summary.json"
RESULT_FILE = P14 / "RESULT.md"

OS_DIFFERENCES = (
    ("Linux", "Reads the same repository-relative files using POSIX paths and permissions."),
    ("Windows", "Reads the same repository-relative files; drive paths and Windows ACLs apply."),
    ("macOS", "Reads the same repository-relative files using POSIX paths; privacy controls may deny access."),
)


def detect_os_sensor():
    """Detect the OS only; disable executable and filesystem hardware probes."""
    return oslayer.detect(which=lambda _name: None,
                          read_text=lambda _path: None,
                          run=lambda _argv: None)


def os_explanation(sensor):
    """Describe OS handling for this local, read-only report."""
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    os_name = sensor.get("os", "unknown")
    lines = ["Graph bar OS notes (read-only local report):"]
    if os_name in CONFIRMED_OS:
        lines.append("  " + oslayer.detected_os_phrase(sensor))
    else:
        lines.append("  Detected OS: unknown.")
        lines.append("  " + UNKNOWN_PHRASE)
    lines.extend("  %s: %s" % (name, detail)
                 for name, detail in OS_DIFFERENCES)
    lines.append("  This report is read-only on every OS; it starts no engine, "
                 "runs no benchmark, uses no GPU, loads no model, and changes no setting.")
    return "\n".join(lines)


def _read_json(root, relative):
    path = root / relative
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("could not read retained graph summary %s: %s"
                         % (relative.as_posix(), error)) from error
    if not isinstance(data, dict):
        raise ValueError("retained graph summary %s must contain a JSON object"
                         % relative.as_posix())
    return data


def _number(summary, field, source):
    value = summary.get(field)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("%s is missing numeric field %s" % (source, field))
    if not math.isfinite(float(value)):
        raise ValueError("%s has a non-finite value for %s" % (source, field))
    return value


def _control_rows(result_file):
    try:
        lines = result_file.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ValueError("could not read recorded graph controls %s: %s"
                         % (RESULT_FILE.as_posix(), error)) from error
    rows = {}
    for line in lines:
        if not line.lstrip().startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) < 3:
            continue
        label = cells[0]
        if label.startswith("base (b12977, earlier)"):
            key = "base"
        elif label.startswith("update1 best (cache, DIO off, p3)"):
            key = "update1"
        else:
            continue
        try:
            rows[key] = {
                "decode_tps": float(cells[1]),
                "prompt_tps": float(cells[2]),
            }
        except ValueError as error:
            raise ValueError("invalid recorded speed values for %s in %s"
                             % (key, RESULT_FILE.as_posix())) from error
    missing = {"base", "update1"} - set(rows)
    if missing:
        raise ValueError("recorded graph controls missing from %s: %s"
                         % (RESULT_FILE.as_posix(), ", ".join(sorted(missing))))
    return rows


def build_report(sensor=None, root=None, technical=False):
    """Load retained graph-v1 evidence and produce a report without side effects."""
    sensor = detect_os_sensor() if sensor is None else sensor
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    root = ROOT if root is None else Path(root)
    bar = _read_json(root, BAR_SUMMARY)
    candidate = _read_json(root, DISQUALIFIED_SUMMARY)
    for summary, relative in ((bar, BAR_SUMMARY),
                              (candidate, DISQUALIFIED_SUMMARY)):
        if summary.get("label") not in ("update2-control-nodraft", "update2"):
            raise ValueError("%s has an unexpected graph label"
                             % relative.as_posix())

    if bar.get("identity_across_reps") is not True:
        raise ValueError("%s does not verify the lossless bar identity"
                         % BAR_SUMMARY.as_posix())
    if candidate.get("identity_across_reps") is not False:
        raise ValueError("%s does not record the disqualified identity result"
                         % DISQUALIFIED_SUMMARY.as_posix())

    controls = _control_rows(root / RESULT_FILE)
    rows = [
        {
            "label": "Base control",
            **controls["base"],
            "status": "control",
            "source": RESULT_FILE.as_posix(),
        },
        {
            "label": "Update 1 control",
            **controls["update1"],
            "status": "control",
            "source": RESULT_FILE.as_posix(),
        },
        {
            "label": "Update 2 current bar: lossless no-draft crossover cache, P14",
            "decode_tps": _number(bar, "decode_tps_median_all", BAR_SUMMARY.as_posix()),
            "prompt_tps": _number(bar, "prompt_tps_median_long", BAR_SUMMARY.as_posix()),
            "status": "current",
            "identity_across_reps": True,
            "source": BAR_SUMMARY.as_posix(),
        },
        {
            "label": "ngram-mod on crossover (changes output)",
            "decode_tps": _number(candidate, "decode_tps_median_all",
                                  DISQUALIFIED_SUMMARY.as_posix()),
            "prompt_tps": _number(candidate, "prompt_tps_median_long",
                                  DISQUALIFIED_SUMMARY.as_posix()),
            "status": "disqualified",
            "output_effect": "changes output",
            "identity_across_reps": False,
            "reason": (
                "Failed identity across repetitions, was non-deterministic, "
                "and was slower overall. It is not counted toward the bar."
            ),
            "source": DISQUALIFIED_SUMMARY.as_posix(),
        },
    ]
    os_name = sensor.get("os", "unknown")
    report = {
        "feature": "graph-bar",
        "read_only": True,
        "purpose": "Track the best retained lossless Update 2 bar and show what evidence is still needed.",
        "why_it_helps": "A stable bar makes it clear whether a change is a real, reproducible improvement.",
        "pros": [
            "Keeps the current lossless result and its controls visible.",
            "Makes rejected output-changing candidates and missing evidence explicit.",
        ],
        "cons": [
            "The report only describes retained measurements and may be out of date.",
            "Graph-v1 measurements do not prove speed on a different machine or protocol.",
        ],
        "results": rows,
        "still_needed": (
            "A lossless K>0 or stacked speedup measured on the same graph-v1 protocol "
            "is still needed to move the bar."
        ),
        "operating_system": os_name if os_name in CONFIRMED_OS else "unknown",
        "os_explanation": os_explanation(sensor),
        "unsupported_notice": None if os_name in CONFIRMED_OS else UNKNOWN_PHRASE,
        "starts_engine": False,
        "runs_benchmark": False,
        "uses_gpu": False,
        "loads_model": False,
        "writes_files": False,
    }
    if technical:
        report["technical_detail"] = (
            "Reads only the P14 retained summary.json files and RESULT.md. "
            "The current bar uses decode_tps_median_all and prompt_tps_median_long "
            "from the no-draft summary; no benchmark or speed calculation is run."
        )
    return report


def render_text(report, technical=False):
    """Render a concise human-readable report from retained evidence."""
    lines = [
        "Update 2 graph bar (retained graph-v1 evidence)",
        "",
        "Why track it: A stable bar shows whether a change is a real, repeatable improvement.",
        "Pros: Keeps the lossless result and controls visible; makes rejected candidates and missing evidence clear.",
        "Cons: It only reflects retained measurements and does not prove speed on another machine or protocol.",
        "",
        "Retained controls and candidates (decode / long-prompt tok/s):",
    ]
    for row in report["results"]:
        values = "%.2f / %.1f" % (row["decode_tps"], row["prompt_tps"])
        if row["status"] == "current":
            lines.append("  CURRENT BAR: %s: %s" % (row["label"], values))
        elif row["status"] == "disqualified":
            lines.append("  DISQUALIFIED: %s: %s" % (row["label"], values))
            lines.append("    " + row["reason"])
        else:
            lines.append("  %s: %s" % (row["label"], values))
        lines.append("    Source: %s" % row["source"])
    lines.extend((
        "",
        "Still needed: " + report["still_needed"],
        "",
        report["os_explanation"],
        "",
        "This advice-only report starts nothing and changes no setting.",
    ))
    if technical:
        lines.extend(("", "Technical detail: " + report["technical_detail"]))
    return "\n".join(lines)


def add_arguments(parser):
    parser.add_argument("--json", action="store_true",
                        help="print the retained graph-bar report as JSON")


def cmd_graph_bar(args, sensor=None, root=None, out=None, err=None):
    """Print the read-only graph bar report; return 2 if retained evidence is invalid."""
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    sensor = detect_os_sensor() if sensor is None else sensor
    try:
        technical = bool(getattr(args, "technical", False))
        report = build_report(sensor=sensor, root=root, technical=technical)
    except (OSError, ValueError) as error:
        print("graph-bar: %s" % error, file=err)
        print(os_explanation(sensor), file=err)
        return 2
    if getattr(args, "json", False):
        print(json.dumps(report, indent=2), file=out)
    else:
        print(render_text(report, technical=bool(
            getattr(args, "technical", False))), file=out)
    return 0


def add_cli_parser(subparsers, prog):
    parser = subparsers.add_parser(
        "graph-bar",
        help="read-only report of the retained Update 2 graph performance bar",
        description=(
            "Report retained graph-v1 controls, the current lossless Update 2 bar, "
            "and disqualified candidates. Advice only: reads local evidence and "
            "starts no benchmark or engine, uses no GPU, loads no model, and "
            "changes no setting."
        ),
        epilog="examples:\n  %s graph-bar\n  %s graph-bar --json" % (prog, prog),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_arguments(parser)
    return parser
