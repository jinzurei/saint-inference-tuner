"""saint-tuner cache-miss-warning and cliff-sampler subcommands.

Report-only, experimental. Wraps saint_observer.cache_miss_warning and
saint_observer.cliff_sampler without changing their behavior.
"""
import argparse
import contextlib
import io
import json
import os
import sys

from . import cache_miss_warning as cmw
from . import cliff_sampler as cs
from . import oslayer

OS_DIFFERENCES = (
    "OS differences: Linux reads zram, memory and pressure files directly; "
    "Windows and macOS have no zram, so the live cliff sampler does not start "
    "there, while replaying a saved log works the same on every OS."
)


def detect_os_sensor():
    """Detect the OS only; disable executable and filesystem hardware probes."""
    return oslayer.detect(which=lambda _name: None,
                          read_text=lambda _path: None,
                          run=lambda _argv: None)


def os_explanation(sensor=None):
    sensor = sensor if sensor is not None else detect_os_sensor()
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    lines = []
    if sensor.get("os", "unknown") in ("linux", "windows", "macos"):
        lines.append(oslayer.detected_os_phrase(sensor))
    else:
        lines.append("Detected OS: unknown.")
        lines.append(oslayer.UNKNOWN_PHRASE)
    lines.append(OS_DIFFERENCES)
    return "\n".join(lines)


def _explain(out, what, why, pros, cons, technical, show_technical):
    print(what, file=out)
    print("Why: " + why, file=out)
    print("Pros: " + pros, file=out)
    print("Cons: " + cons, file=out)
    if show_technical:
        print("Technical detail: " + technical, file=out)
    else:
        print("Add --technical for the technical detail.", file=out)
    print(os_explanation(), file=out)


def add_cli_parser(subparsers, prog):
    p = subparsers.add_parser(
        "cache-miss-warning",
        help="report-only: replay a log and warn before long prompts likely to be re-read from scratch",
        description=("Report-only, experimental. Replays a JSON Lines server log and reports, "
                     "before each request, when a long prompt is likely to be re-processed "
                     "because the previous request replaced the cached prompt and the server "
                     "prompt cache is off. Reads the log only; starts no engine and changes no setting."),
        epilog="examples:\n  %s cache-miss-warning LOG.jsonl\n  %s cache-miss-warning LOG.jsonl --technical --json" % (prog, prog),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("logfile", help="server log in JSON Lines (read only)")
    p.add_argument("--cache-ram", type=float, default=None,
                   help="server --cache-ram in MiB; default: the arm recorded in the log, else 0")
    p.add_argument("--long-tokens", type=int, default=cmw.LONG_PROMPT_TOKENS,
                   help="a prompt at least this long counts as long (default: %(default)s)")
    p.add_argument("--json", action="store_true", help="print the result as JSON")
    p.add_argument("--technical", action="store_true", help="also print the technical detail")

    q = subparsers.add_parser(
        "cliff-sampler",
        help="report-only: record memory signals, or replay a sampler log against slowdown episodes",
        description=("Report-only, experimental. With --out PATH (Linux only) it records zram, "
                     "memory and pressure signals to a new JSON Lines file. With a LOGFILE and "
                     "--episodes it replays that log and reports which signals moved before each "
                     "episode. It changes no setting and starts no engine."),
        epilog=("examples:\n  %s cliff-sampler --out NEW.jsonl --duration 60\n"
                "  %s cliff-sampler LOG.jsonl --episodes 1700000000,1700000600 --technical" % (prog, prog)),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    for a in cs.build_parser(prog)._actions:
        if isinstance(a, argparse._HelpAction):
            continue
        kw = dict(default=a.default, help=a.help)
        if a.option_strings:
            if isinstance(a, argparse._StoreTrueAction):
                q.add_argument(*a.option_strings, action="store_true", help=a.help)
            else:
                q.add_argument(*a.option_strings, type=a.type, metavar=a.metavar, **kw)
        else:
            q.add_argument(a.dest, nargs=a.nargs, default=a.default, help=a.help)
    q.add_argument("--technical", action="store_true", help="also print the technical detail")
    return p, q


def cmd_cache_miss_warning(args, out=None, err=None):
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    sessions = {}
    try:
        with open(args.logfile, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    sessions.setdefault(rec.get("label", "session"), []).append(rec)
    except (OSError, ValueError) as e:
        print("cache-miss-warning: cannot read %s: %s" % (args.logfile, e), file=err)
        return 2
    result = {}
    for lab, recs in sessions.items():
        cr = args.cache_ram
        if cr is None:
            try:
                cr = float(recs[0].get("arm") or 0)
            except (TypeError, ValueError):
                cr = 0
        result[lab] = cmw.replay_session(recs, cr, args.long_tokens)
    if args.json:
        print(json.dumps(result, indent=1), file=out)
        return 0
    print("cache-miss warning (%s): %d session(s)" % (cmw.REPORT_LABEL, len(result)), file=out)
    for lab, preds in result.items():
        w = [p for p in preds if p["warn"]]
        print("  %s: %d request(s), %d warning(s) before the request" % (lab, len(preds), len(w)), file=out)
    _explain(out,
             "Cache-miss warning: report-only and experimental; it never triggers an action.",
             "many slowdowns are long prompts re-read from scratch after another request replaced the cached prompt.",
             "warns before the request runs, and stays quiet when the prompt cache is on.",
             "uses a proxy (previous prompt shorter) because logs store no prompt text, and it changes nothing by itself.",
             "a prompt of at least --long-tokens (%d by default) warns when the previous request's prompt was shorter "
             "and --cache-ram is 0; this request's own cache_n and time to first token are never used." % cmw.LONG_PROMPT_TOKENS,
             getattr(args, "technical", False))
    return 0


def cmd_cliff_sampler(args, out=None, err=None):
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    replay = bool(getattr(args, "logfile", None)) or args.episodes is not None
    buf_out, buf_err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
        rc = cs._cmd_sampler_replay(args) if replay else cs._cmd_sampler(args)
    if buf_out.getvalue():
        out.write(buf_out.getvalue())
    if buf_err.getvalue():
        err.write(buf_err.getvalue())
    if getattr(args, "json", False) and replay and rc == 0:
        return rc
    _explain(out,
             "Cliff sampler: report-only and experimental; it records or replays memory signals only.",
             "it shows whether memory signals such as zram use moved before a slowdown, which helps find causes of cliffs.",
             "fine-grained samples catch short spikes that coarse logs miss.",
             "live sampling is Linux only and adds a small background load; replay needs episode times you supply.",
             "defaults: interval %.2f s, lookback %.0f s, movement at %.0f percent or %.1f absolute change."
             % (args.interval, args.lookback, args.change_pct, args.min_abs),
             getattr(args, "technical", False))
    return rc
