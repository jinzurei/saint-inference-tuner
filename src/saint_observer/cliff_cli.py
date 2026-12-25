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
    p.add_argument("--rules", default=",".join(cmw.RULES),
                   help="comma separated rules to use (default: %(default)s)")
    p.add_argument("--score", action="store_true",
                   help="also score warnings against slowdown episodes in the log (time to first token at least 2x the previous request)")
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
    rules = tuple(r.strip() for r in (getattr(args, "rules", None) or ",".join(cmw.RULES)).split(",") if r.strip())
    bad = [r for r in rules if r not in cmw.RULES]
    if bad:
        print("cache-miss-warning: unknown rule %s; choose from %s" % (", ".join(bad), ", ".join(cmw.RULES)), file=err)
        return 2
    result = {}
    for lab, recs in sessions.items():
        cr = args.cache_ram
        if cr is None:
            try:
                cr = float(recs[0].get("arm") or 0)
            except (TypeError, ValueError):
                cr = 0
        result[lab] = cmw.replay_session_rules(recs, cr, args.long_tokens, rules=rules)
    scores = {lab: cmw.score_session(sessions[lab], preds) for lab, preds in result.items()} \
        if getattr(args, "score", False) else None
    if args.json:
        print(json.dumps({"predictions": result, "scores": scores} if scores is not None else result,
                         indent=1), file=out)
        return 0
    print("cache-miss warning (%s): %d session(s)" % (cmw.REPORT_LABEL, len(result)), file=out)
    for lab, preds in result.items():
        w = [p for p in preds if p["warn"]]
        per = {}
        for p in w:
            per[p.get("rule")] = per.get(p.get("rule"), 0) + 1
        detail = ", ".join("%s %d" % (r, per[r]) for r in cmw.RULES if r in per)
        print("  %s: %d request(s), %d warning(s) before the request%s"
              % (lab, len(preds), len(w), (" (" + detail + ")") if detail else ""), file=out)
        if scores is not None:
            sc = scores[lab]
            print("    episodes %d, caught %d, missed %d, false alarms %d"
                  % (sc["episodes"], sc["caught"], sc["missed"], sc["false_alarms"]), file=out)
    _explain(out,
             "Cache-miss warning: report-only and experimental; it never triggers an action.",
             "many slowdowns are prompts the server must read again from scratch, and this can be seen before the request runs. "
             "Three cases are checked: a long prompt after a different shorter one with the prompt cache off; a long prompt sent again "
             "after the prompt cache (--cache-ram) became too full to keep it; and a new prompt right after a request that was answered "
             "from the cache, whose quick time makes the next normal request look like a jump.",
             "warns before the request runs; on the archived test logs it caught 63 of 80 slowdown episodes by itself with 1 false alarm, "
             "and together with the memory warning it covers 77 of 80 early.",
             "uses proxies because logs store no prompt text (same length means same prompt); the cache entry size is measured for one "
             "model and is only an estimate for others; it does not see memory pressure, which the cliff warning covers; it changes nothing by itself.",
             "cache-miss: a prompt of at least --long-tokens (%d by default) warns when the previous prompt was shorter and --cache-ram is 0. "
             "ram-cache-evicted: --cache-ram above 0, the prompt was sent before, and the estimated saved entries since then "
             "(%.1f MiB plus %.5f MiB per token each) exceed --cache-ram, oldest dropped first. "
             "cache-hit-baseline: the previous request read at most %d new tokens and took at least %d from the cache, and this request's "
             "new tokens divided by the latest measured prompt tok/s of an uncached request is at least %.0f times the previous time to first "
             "token. This request's own cache_n and time to first token are never used."
             % (cmw.LONG_PROMPT_TOKENS, cmw.ENTRY_BASE_MIB, cmw.ENTRY_PER_TOKEN_MIB, cmw.HIT_NEW_MAX, cmw.HIT_CACHE_MIN,
                cmw.BASELINE_FACTOR),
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
