"""Console entry point: saint-tuner (alias: saint-observer).

Subcommands: run, once, check, report, rotate-logs, apply, rollback, gguf-audit, route, export-results, describe. Run "saint-tuner <command> --help"
for a command's flags, defaults and examples, or "saint-tuner describe" for a JSON manifest.
"""
import argparse
import json
import os
import sys

from . import __version__, adapters
from .branding import PRODUCT_NAME


class _Fmt(argparse.RawDescriptionHelpFormatter):
    """Raw description and epilog; lists the subcommands without a separate metavar line."""
    def _format_action(self, action):
        if isinstance(action, argparse._SubParsersAction):
            return "".join(self._format_action(a) for a in action._get_subactions())
        return super()._format_action(action)


def add_adapter_arguments(p):
    """Adapter settings shared by run, once and check. Precedence: flag, environment, adapter config file, default."""
    g = p.add_argument_group("adapter settings (flag > environment > adapter config file > built-in default)")
    g.add_argument("--adapter-config", default=None, metavar="PATH",
                   help="adapter config file (default: $SAINT_ADAPTER_CONF, else ~/.config/saint-inference-tuner/adapter.conf if it exists)")
    g.add_argument("--backend", default=None, metavar="URL",
                   help="server base URL (default: $SAINT_BACKEND or http://127.0.0.1:18080)")
    g.add_argument("--unit", default=None, metavar="UNIT",
                   help="systemd user unit to watch and, for a journal log source, read (default: $SAINT_UNIT or qwen4.service)")
    g.add_argument("--log-source", default=None, metavar="SOURCE",
                   help="where timing lines come from: 'journal' or 'file:PATH' (default: $SAINT_LOG_SOURCE, else the default log file)")
    g.add_argument("--metrics-path", default=None, metavar="PATH",
                   help="metrics path, query string allowed (default: $SAINT_METRICS_PATH or /metrics)")
    g.add_argument("--extra-skip-path", action="append", default=None, metavar="PATH",
                   help="a path that is never requested, added to the built-in skip list; repeatable (also $SAINT_EXTRA_SKIP_PATHS)")

ROUTE_EXAMPLES = """examples:
  saint-tuner route --workload code --max-tokens 512
  saint-tuner route --config warm-pair.json --workload prose --json
  saint-tuner route --workload code --max-tokens 512 --down long-draft
"""

EXPORT_EXAMPLES = """examples:
  saint-tuner export-results measurement.json
  saint-tuner export-results measurement.json --out results-2026-12-11.md --format md --private myhostname
"""


def _ex(text, prog):
    """Examples text with the invoked program name."""
    return text.replace("saint-tuner", prog)


def prog_name():
    """Invoked command name when it is one of the installed commands, else saint-tuner."""
    base = os.path.basename(sys.argv[0] or "")
    return base if base in ("saint-tuner", "saint-observer") else "saint-tuner"


TOP_DESCRIPTION = """Saint (v0.1): the observer plus one approval-gated setting. Manual start.

Saint changes no engine setting without your explicit approval each time; every change is logged and reversible.
The observer, check and report never send inference requests and never reconfigure or restart the engine;
the observer and check read only the engine's read-only HTTP endpoints (/health, /slots, /metrics) and local
OS and log sources, and report reads only the observer's files.
Only apply sends inference (its fixed test prompt), and only after an explicit y on the terminal.
"""

TOP_EXAMPLES = """examples:
  saint-tuner run --interval 5 --duration 120
  saint-tuner once
  saint-tuner check --backend http://127.0.0.1:18080
  saint-tuner report --date 2026-12-08
  saint-tuner apply --adapter-config ~/.config/saint-inference-tuner/adapter.conf
  saint-tuner rollback
  saint-tuner describe
"""

RUN_EXAMPLES = """examples:
  saint-tuner run
  saint-tuner run --interval 5 --duration 120 --gpu
  saint-tuner run --adapter-config ~/.config/saint-inference-tuner/adapter.conf
"""

ONCE_EXAMPLES = """examples:
  saint-tuner once
"""


GGUF_AUDIT_EXAMPLES = """examples:
  saint-tuner gguf-audit ~/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf
  saint-tuner gguf-audit model.gguf --pin 0123abcd...64 hex chars... --json
  saint-tuner gguf-audit model.gguf --no-hash --row-pins trusted-rows.json
"""


def build_parser(prog=None):
    """Top-level parser with every subcommand registered (also the source for describe)."""
    from . import apply, logrotate, report
    from .check import CHECK_EXAMPLES
    from .describe import DESCRIBE_EXAMPLES
    prog = prog or prog_name()
    ap = argparse.ArgumentParser(prog=prog, description=TOP_DESCRIPTION, epilog=_ex(TOP_EXAMPLES, prog),
                                 formatter_class=_Fmt)
    ap.add_argument("--version", action="version", version=f"{prog} {__version__}",
                    help="show the program name and version and exit")
    sp = ap.add_subparsers(dest="command", metavar="<command>", title="commands")

    r = sp.add_parser("run", help="poll loop: append records to the daily observer JSONL",
                      description="Poll loop. Appends records to data/observer-YYYY-MM-DD.jsonl "
                                  "(or $SAINT_DATA_DIR). Stop with Ctrl-C / SIGTERM (writes a note record).",
                      epilog=_ex(RUN_EXAMPLES, prog), formatter_class=_Fmt)
    r.add_argument("--interval", type=float, default=5.0,
                   help="OS sampling interval in seconds (default: %(default)s)")
    r.add_argument("--duration", type=float, default=0,
                   help="stop after this many seconds; 0 runs until stopped (default: %(default)s)")
    r.add_argument("--gpu", action="store_true",
                   help="also query nvidia-smi, only while the engine unit is active")
    add_adapter_arguments(r)

    o = sp.add_parser("once", help="take one sample of everything and print it to stdout",
                      description="Take one sample of everything and print it to stdout. Changes nothing.",
                      epilog=_ex(ONCE_EXAMPLES, prog), formatter_class=_Fmt)
    add_adapter_arguments(o)

    c = sp.add_parser("check", help="probe a running server against the adapter contract",
                      description="Probe a running server against the adapter contract and print one PASS or FAIL "
                                  "line per requirement: health, slots, metrics, timing, skip_list. It makes only "
                                  "the read-only GETs the observer makes and never sends an inference request. "
                                  "Each run appends one line to check-log.jsonl in the state directory "
                                  "(SAINT_STATE_DIR). Exit 0 only if every requirement passes.",
                      epilog=_ex(CHECK_EXAMPLES, prog), formatter_class=_Fmt)
    add_adapter_arguments(c)
    c.add_argument("--json", action="store_true", help="print the results as JSON instead of text lines")

    rp = sp.add_parser("report", help="build the daily Markdown and JSON report for one day",
                       description=report.__doc__, epilog=_ex(report.REPORT_EXAMPLES, prog),
                       formatter_class=_Fmt)
    report.add_report_arguments(rp)

    rl = sp.add_parser("rotate-logs", help="never-delete archive rotation of the .prev logs",
                       description=logrotate.__doc__, epilog=_ex(logrotate.ROTATE_EXAMPLES, prog),
                       formatter_class=_Fmt)
    logrotate.add_rotate_arguments(rl)

    ap_ = sp.add_parser("apply", help="propose the one evidence-backed setting and apply it only after your y",
                        description="Approval-gated apply of exactly one setting, LLAMA_MOE_CACHE_DIRECT_IO=1, as a "
                                    "systemd user drop-in (saint-direct-io.conf, Environment= only). It proposes it "
                                    "only when the engine log shows direct I/O off at a ratio of at least 1.40 with "
                                    "the expert cache already configured, else prints 'no change proposed'. It shows "
                                    "the exact diff and asks y/N on the terminal (/dev/tty) every time; anything but "
                                    "y exits 2 with nothing written. Off unless the adapter config file has "
                                    "'apply = enabled'. Quality gate: the fixed greedy prompt is hashed before and "
                                    "after the restart, health must be 200 and the log must say direct I/O on; any "
                                    "failure rolls back automatically (exit 5). Every change is logged and reversible "
                                    "with saint-tuner rollback.",
                        epilog=_ex(apply.APPLY_EXAMPLES, prog), formatter_class=_Fmt)
    add_adapter_arguments(ap_)
    apply.add_apply_arguments(ap_)

    rb = sp.add_parser("rollback", help="undo an applied change after your y (renames aside, deletes nothing)",
                       description="Undo a change made by saint-tuner apply. It shows the reverse diff and asks y/N "
                                   "on the terminal (/dev/tty); anything but y exits 2 with nothing written. The "
                                   "drop-in is renamed aside to saint-direct-io.conf.rolled-back-<UTC> (kept, "
                                   "ignored by systemd) and any prior same-named drop-in is rewritten from the "
                                   "rollback file. Nothing is deleted.",
                       epilog=_ex(apply.ROLLBACK_EXAMPLES, prog), formatter_class=_Fmt)
    add_adapter_arguments(rb)
    apply.add_rollback_arguments(rb)

    ga = sp.add_parser("gguf-audit", help="read-only check of a GGUF model file: SHA-256 pin, header and control-token scan",
                       description="Strictly read-only. Computes the SHA-256 of a local GGUF file (compared with a pin you "
                                   "supply), checks the header, tensor bounds and tokenizer metadata, and fingerprints the "
                                   "weight rows of control tokens such as the end-of-thinking tag. It never writes, edits "
                                   "or repairs a model file. Exit code: 0 ok, 1 warnings, 2 alerts.",
                       epilog=_ex(GGUF_AUDIT_EXAMPLES, prog), formatter_class=_Fmt)
    ga.add_argument("path", help="the GGUF file to audit")
    ga.add_argument("--pin", default=None, metavar="SHA256",
                    help="expected SHA-256 of the whole file (from a source you trust)")
    ga.add_argument("--row-pins", default=None, metavar="FILE",
                    help="JSON file mapping token id to the expected SHA-256 of that token's weight row")
    ga.add_argument("--no-hash", action="store_true",
                    help="skip the whole-file SHA-256 (a large file takes minutes to hash)")
    ga.add_argument("--json", action="store_true", help="print the result as JSON")

    rt = sp.add_parser("route", help="advice only: which warm server (short or long draft) should take a request",
                       description="Advice only. Given two warm local servers (one with a short draft length, one with a "
                                   "long draft length) it says which one a request should go to and why, in plain English. "
                                   "It never forwards a request, never starts or stops a server and never changes a setting. "
                                   "Exit code: 0 decision printed, 2 bad input or no usable backend.",
                       epilog=_ex(ROUTE_EXAMPLES, prog), formatter_class=_Fmt)
    rt.add_argument("--config", default=None, metavar="FILE",
                    help="JSON file with the warm pair (default: built-in 127.0.0.1:8081 short and :8082 long)")
    rt.add_argument("--workload", default="auto", help="auto, code, json, agentic, math, prose or long_prefill (default: auto)")
    rt.add_argument("--max-tokens", type=int, default=256, metavar="N", help="expected answer length in tokens (default: 256)")
    rt.add_argument("--down", action="append", default=[], metavar="NAME", help="mark a backend as down (repeatable)")
    rt.add_argument("--json", action="store_true", help="print the decision as JSON")

    ex = sp.add_parser("export-results", help="opt-in: write a sanitized, shareable benchmark bundle from one measurement file",
                       description="Opt-in and local only. Reads one measurement JSON and builds a sanitized bundle with "
                                   "hardware, engine, flags, checksums and determinism notes; paths, hostnames, IP addresses "
                                   "and secrets are redacted. It never uploads anything and never overwrites a file. Without "
                                   "--out it only prints a preview. Exit code: 0 ok, 2 bad input.",
                       epilog=_ex(EXPORT_EXAMPLES, prog), formatter_class=_Fmt)
    ex.add_argument("input", help="measurement JSON file to read")
    ex.add_argument("--out", default=None, metavar="FILE", help="write the bundle to this NEW file (refuses to overwrite)")
    ex.add_argument("--format", choices=("json", "md"), default="json", help="bundle format (default: json)")
    ex.add_argument("--private", action="append", default=[], metavar="TEXT",
                    help="extra text to redact, such as your hostname or user name (repeatable)")

    sp.add_parser("describe", help="print a JSON manifest describing this tool (for agents)",
                  description="Print a JSON manifest (schema_version 1) describing the whole tool: "
                              "subcommands and flags, environment variables, files written, exit codes "
                              "and installed engine adapters.",
                  epilog=_ex(DESCRIBE_EXAMPLES, prog), formatter_class=_Fmt)
    return ap


def _subparser_map(ap):
    for a in ap._actions:
        if isinstance(a, argparse._SubParsersAction):
            return a.choices
    return {}


def _gguf_audit_main(a, ap):
    """Run the read-only GGUF audit; exit 0 ok, 1 warnings, 2 alerts."""
    from . import gguf_audit
    row_pins = None
    try:
        pin = gguf_audit.normalize_pin(a.pin) if a.pin else None
        if a.row_pins:
            with open(a.row_pins, encoding="utf-8") as f:
                row_pins = json.load(f)
    except (ValueError, OSError) as e:
        ap.error(str(e))
    result = gguf_audit.audit(a.path, pin=pin, row_pins=row_pins, hash_file=not a.no_hash)
    print(gguf_audit.render_json(result) if a.json else gguf_audit.render_text(result))
    return {"ok": 0, "warn": 1}.get(result["verdict"], 2)


def _route_main(a, ap):
    """Print a warm-pair routing decision (advice only); exit 0 ok, 2 bad input."""
    from . import warm_router
    try:
        cfg = warm_router.load_config_file(a.config) if a.config else warm_router.DEFAULT_CONFIG
        healthy = {n: False for n in a.down} if a.down else None
        decision = warm_router.route(cfg, workload=a.workload, max_tokens=a.max_tokens, healthy=healthy)
    except (ValueError, OSError, warm_router.NoBackendError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(warm_router.render_json(decision) if a.json else warm_router.render_text(decision))
    return 0


def _export_results_main(a, ap):
    """Build (and optionally write to a NEW file) a sanitized results bundle; nothing is uploaded."""
    from . import results_export
    try:
        with open(a.input, "r", encoding="utf-8") as f:
            measurement = json.load(f)
        bundle = results_export.build_bundle(measurement, private=tuple(a.private))
        text = results_export.to_markdown(bundle) if a.format == "md" else results_export.to_json(bundle)
        if a.out:
            results_export.write_new_file(a.out, text)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if a.out:
        print(f"wrote {a.out}. Nothing was uploaded. You choose whether to share this file.")
    else:
        print(text)
        print("preview only: nothing was written or uploaded; add --out FILE to save it")
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = build_parser()
    if not argv or argv in (["-h"], ["--help"]):
        print(f"Product: {PRODUCT_NAME}")
        ap.print_help()
        return 0
    a = ap.parse_args(argv)
    cmd = a.command
    if cmd is None:
        print(f"Product: {PRODUCT_NAME}")
        ap.print_help()
        return 0
    if cmd in ("run", "once", "check", "apply", "rollback"):
        try:
            adapters.load(a)
        except ValueError as e:
            ap.error(str(e))
    if cmd == "check":
        from . import check
        return check.main(a)
    if cmd in ("apply", "rollback"):
        from . import apply
        return apply.main(a, cmd)
    if cmd == "gguf-audit":
        return _gguf_audit_main(a, ap)
    if cmd == "route":
        return _route_main(a, ap)
    if cmd == "export-results":
        return _export_results_main(a, ap)
    if cmd == "describe":
        from .describe import build_manifest
        print(json.dumps(build_manifest(ap), indent=2))
        return 0
    if cmd == "rotate-logs":
        from . import logrotate
        return logrotate.main(parser=_subparser_map(ap)["rotate-logs"], parsed=a)
    if cmd == "report":
        from . import report
        try:
            report.main(parsed=a)
        except FileNotFoundError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        return 0
    from . import observer
    if cmd == "run":
        observer.run(a)
        return 0
    if cmd == "once":
        observer.once(a)
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
