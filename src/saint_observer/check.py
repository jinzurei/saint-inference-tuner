"""saint-tuner check: probe a running server against the adapter contract.

It sends no inference and changes nothing in the engine; its one write is a line appended to check-log.jsonl in
the state directory (SAINT_STATE_DIR), the history of check runs. It makes exactly the GETs the observer makes (the adapter's health, slots and metrics
paths), through the observer's own request and parsing functions, and never sends an inference
request or requests a skip-listed path. It prints one PASS or FAIL line per requirement and exits
0 only if every requirement passes (exit 4 otherwise).

Requirements:
  health     GET health path answers 200
  slots      GET slots path parses; content-bearing fields are identified and dropped
  metrics    GET metrics path parses and the adapter's metric-name map finds the expected names
  timing     per-request timing lines are available from the configured log source
  skip_list  every endpoint that can carry generated text is on the skip list and never requested
"""
import json
import os
import sys

from . import adapters, observer, oslayer, statelog

TAIL_BYTES = 1 << 20
CONTENT_HINTS = {"prompt", "generated", "generation", "text", "content", "params", "response", "output", "next_token"}
LONG_STRING = 64


def _result(req, ok, detail):
    return {"requirement": req, "passed": bool(ok), "detail": detail}


def check_skip_list(ad, trace=None):
    bad = [p for p in ad.request_paths() if adapters.is_skipped(ad, p)]
    if trace is not None:
        bad += [p for p in trace if adapters.is_skipped(ad, p) and p not in bad]
    if not ad.skip_paths:
        return _result("skip_list", False, "the adapter has an empty skip list")
    if bad:
        return _result("skip_list", False, "skip-listed path(s) in the observer's request set: " + ", ".join(sorted(set(bad))))
    return _result("skip_list", True, f"observer requests {', '.join(adapters.path_only(p) for p in ad.request_paths())}; "
                   f"none is skip-listed; skip list: {', '.join(ad.skip_paths)}")


def check_health(base, ad, trace):
    code, _ = observer.http_get(base, ad.health_path, 3.0, adapter=ad, trace=trace)
    if code == 200:
        return _result("health", True, f"GET {ad.health_path} -> 200")
    return _result("health", False, f"GET {ad.health_path} -> {code or 'no answer'} (need a 200 JSON answer)")


def check_slots(base, ad, trace):
    code, sl = observer.http_get(base, ad.slots_path, 3.0, adapter=ad, trace=trace)
    if code != 200 or not isinstance(sl, list):
        return _result("slots", False, f"GET {ad.slots_path} -> {code or 'no answer'}, need 200 and a JSON list")
    entries = [x for x in sl if isinstance(x, dict)]
    dropped, content = set(), set()
    leaks = []
    for x in entries:
        reduced = observer.reduce_slot(x)
        gone = set(x) - set(observer.SLOT_KEEP)
        dropped |= gone
        content |= {k for k in gone if k in CONTENT_HINTS or (isinstance(x[k], str) and len(x[k]) > LONG_STRING)}
        leaks += [k for k, v in reduced.items() if isinstance(v, (str, list, dict))]
    if leaks:
        return _result("slots", False, "kept field(s) carry non-numeric values: " + ", ".join(sorted(set(leaks))))
    note = "no fields dropped" if not dropped else (
        f"dropped fields: {', '.join(sorted(dropped))}; content-bearing: {', '.join(sorted(content)) or 'none identified'}")
    if "next_token" in dropped:
        note += " (from next_token only n_decoded and n_remain are read)"
    return _result("slots", True, f"GET {ad.slots_path} -> 200, {len(entries)} slot(s); {note}")


def check_metrics(base, ad, trace):
    code, txt = observer.http_get(base, ad.metrics_path, 3.0, raw=True, adapter=ad, trace=trace)
    if code != 200 or not isinstance(txt, str):
        return _result("metrics", False, f"GET {adapters.path_only(ad.metrics_path)} -> {code or 'no answer'}, need 200")
    mapping = ad.metric_map
    parsed = adapters.parse_metrics(txt, mapping)
    names = {k.split("{")[0] for k in parsed}
    missing = [m for m in ad.required_metrics if m not in names]
    if not parsed:
        return _result("metrics", False, f"no series matched the metric-name map ({', '.join(sorted(mapping))})")
    if missing:
        return _result("metrics", False, f"mapped {len(names)} name(s) but expected names are missing: {', '.join(missing)}")
    return _result("metrics", True, f"GET {adapters.path_only(ad.metrics_path)} -> 200, {len(parsed)} series, "
                   f"{len(names)} mapped name(s) via map ({', '.join(sorted(mapping))})")


CHECK_EXAMPLES = """examples:
  saint-tuner check
  saint-tuner check --backend http://127.0.0.1:18080 --log-source file:/path/to/server.log
  saint-tuner check --adapter-config ~/.config/saint-inference-tuner/adapter.conf --json

The check makes only the read-only GETs the observer makes. Note that llama.cpp metrics gauges reset
on scrape, so do not run it while another scraper (or the observer) depends on /metrics.
Exit code 0 means every requirement passed; 4 means at least one failed.
"""


def _count_timing(ad, lines, journal=False):
    n = 0
    for line in lines:
        msg = adapters.strip_journal_prefix(line)[1] if journal else line
        if adapters.keep_line(ad, msg) and adapters.parse_timing(ad, msg):
            n += 1
    return n


def check_timing(ad, log_spec=None, unit=None):
    unit = unit or ad.unit
    try:
        kind, where = adapters.resolve_log_source(ad, spec=log_spec, unit=unit, default_file=observer.LOG_FILE)
    except ValueError as e:
        return _result("timing", False, str(e))
    os_note = ""
    if kind == "file":
        try:
            size = os.path.getsize(where)
            with open(where, "rb") as f:
                f.seek(max(0, size - TAIL_BYTES))
                text = f.read(TAIL_BYTES).decode("utf-8", "replace")
        except OSError as e:
            return _result("timing", False, f"cannot read log file {where} ({e.strerror or 'error'})")
        n = _count_timing(ad, text.splitlines())
        src = f"log file {where} (last {min(size, TAIL_BYTES)} bytes)"
    else:
        from . import oslayer
        sensor = oslayer.detect()
        os_note = "\n" + "\n".join(oslayer.engine_notes(sensor, ("systemd_journal",)))
        if not oslayer.available(sensor["features"], "systemd_journal"):
            detail = adapters.JOURNAL_LINUX_ONLY + f" (unit {where})" + os_note
            return _result("timing", False, detail)
        text = adapters.read_journal(where)
        if text is None:
            return _result("timing", False,
                           f"cannot read the journal for unit {where} (journalctl --user -u {where})" + os_note)
        n = _count_timing(ad, text.splitlines(), journal=True)
        src = f"journal of unit {where} (last 2000 lines)"
    if n == 0:
        return _result("timing", False, "no timing lines found in " + src + os_note)
    return _result("timing", True, f"{n} timing line(s) in {src}" + os_note)


def run_check(ad, backend, log_spec=None, unit=None):
    trace = []
    skip = check_skip_list(ad)
    if skip["passed"]:
        health = check_health(backend, ad, trace)
        if health["passed"]:
            slots, metrics = check_slots(backend, ad, trace), check_metrics(backend, ad, trace)
        else:
            why = "not probed: health failed (the observer only reads these when health is 200)"
            slots, metrics = _result("slots", False, why), _result("metrics", False, why)
    else:
        why = "not probed: the request set contains a skip-listed path"
        health, slots, metrics = (_result(r, False, why) for r in ("health", "slots", "metrics"))
    timing = check_timing(ad, log_spec, unit)
    skip = check_skip_list(ad, trace)
    return [health, slots, metrics, timing, skip], trace


def os_notes(sensor):
    """Per-feature OS lines for check: the systemd journal is Linux only, while the
    HTTP probes and a log-file timing source work on all three systems."""
    sensor = sensor if isinstance(sensor, dict) else {"os": "unknown", "features": {}}
    notes = oslayer.engine_notes(sensor, ("systemd_journal",))
    notes.append(
        "The health, slots, metrics and skip_list checks use read-only HTTP GETs and "
        "adapter rules that work the same on Linux, Windows and macOS. Timing from a "
        "log file also works on all three: Linux uses ordinary file permissions and "
        "mount access, Windows uses drive-letter paths and ACL permissions, and macOS "
        "uses POSIX permissions that privacy controls can also block. An unreachable "
        "server or an unreadable log file fails the check on any of them. Windows and "
        "macOS notes come from simulated platforms only, not from a real Windows or "
        "macOS machine.")
    return notes


def main(a):
    ad = adapters.load(a)
    backend = ad.backend
    conf = os.path.basename(ad.conf_file) if ad.conf_file else None
    sensor = oslayer.detect()
    notes = os_notes(sensor)
    for w in statelog.warning_lines():            # a read of the apply log; stderr only, the exit code is unchanged
        print(w, file=sys.stderr)
    results, trace = run_check(ad, backend)
    ok = all(r["passed"] for r in results)
    if a.json:
        print(json.dumps({"adapter": ad.name, "adapter_config": conf, "backend": backend, "requests": trace,
                          "passed": ok, "results": results, "os": sensor.get("os", "unknown"),
                          "os_notes": notes}, indent=2))
    else:
        print(f"saint-tuner check: adapter={ad.name} backend={backend}" + (f" config={conf}" if conf else ""))
        for r in results:
            print(f"{'PASS' if r['passed'] else 'FAIL'} {r['requirement']:<9} {r['detail']}")
        print(f"Result: {sum(r['passed'] for r in results)}/{len(results)} requirements passed")
        print()
        print("\n".join(notes))
    code = 0 if ok else adapters.EXIT_CHECK_FAILED
    if not statelog.record_check(ad.name, results, code):
        print("saint-tuner check: the check history (check-log.jsonl) could not be appended to; the result above "
              "is unaffected.", file=sys.stderr)
    return code
