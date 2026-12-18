#!/usr/bin/env python3
"""v0.2.0 daily "regime vs config" report. Findings only.

Reads data/observer-YYYY-MM-DD.jsonl (malformed lines are skipped, never fatal)
and writes NEW files reports/report-YYYY-MM-DD.md and .json. Existing files are
never overwritten: a numeric suffix (-1, -2, ...) is appended instead.

v0.2.0 states findings only. It makes no recommendation.
"""
import argparse
import bisect
import json
import math
import os
import statistics
import sys
from datetime import datetime

from . import oslayer
from .branding import PRODUCT_NAME
from .profiles import config_diff, load_profiles, match_regime

VERSION = "0.2.0"
GAP_S = 120          # gap between records longer than this counts as a coverage gap
PROMPT_LONG_N = 4000 # prompt=long cut [ASSUMED starting point, not fitted]: ~1k short / ~4k long


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    return xs[max(0, min(len(xs) - 1, math.ceil(q / 100.0 * len(xs)) - 1))]


def med(xs):
    return statistics.median(xs) if xs else None


def hm(t):
    return datetime.fromtimestamp(t).strftime("%H:%M:%S")


def read_day(path):
    """Parse the day's JSONL. Returns (records, n_malformed)."""
    recs, bad = [], 0
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                bad += 1
                continue
            if not isinstance(r, dict) or not isinstance(r.get("t"), (int, float)) \
                    or not isinstance(r.get("type"), str):
                bad += 1
                continue
            recs.append(r)
    recs.sort(key=lambda r: r["t"])
    return recs, bad


def latest_ident_flags(recs):
    flags = {}
    for r in recs:
        if r["type"] == "ident":
            flags = r.get("key_flags") or {}
    return flags


def regime_key(r):
    return (r.get("machine_use", "unknown"), r.get("zram", "unknown"))


def collect_rows(recs):
    """Regime rows keyed by (machine_use, zram), with logline-derived stats and
    guard-flag episodes. Loglines join the nearest preceding regime record."""
    regimes = [r for r in recs if r["type"] == "regime"]
    rows = {}
    for r in regimes:
        k = regime_key(r)
        row = rows.setdefault(k, {"machine_use": k[0], "zram": k[1], "n": 0,
                                  "contaminated": 0, "loglines": []})
        row["n"] += 1
        row["contaminated"] += int(bool(r.get("contaminated")))
    # assign loglines to their regime window (nearest preceding regime record)
    times = [r["t"] for r in regimes]
    for r in recs:
        if r["type"] != "logline":
            continue
        i = bisect.bisect_right(times, r["t"]) - 1
        k = regime_key(regimes[i]) if i >= 0 else ("unknown", "unknown")
        rows.setdefault(k, {"machine_use": k[0], "zram": k[1], "n": 0,
                            "contaminated": 0, "loglines": []})["loglines"].append(r)
    # request stats per row (source=log), and prompt/drafter axes for mismatch
    for row in rows.values():
        ll = row["loglines"]
        pe_n = [x["prompt"]["n"] for x in ll if "prompt" in x]
        row["prompt_tps"] = [x["prompt"]["tps"] for x in ll if "prompt" in x]
        row["decode_tps"] = [x["decode"]["tps"] for x in ll if "decode" in x]
        row["draft_len"] = [x["draft"]["mean_len"] for x in ll if "draft" in x]
        row["n_prompt"] = len(row["prompt_tps"])
        row["n_decode"] = len(row["decode_tps"])
        row["n_draft"] = len(row["draft_len"])
        row["prompt_n_med"] = med(pe_n)
        if pe_n:
            row["prompt_axis"] = "long" if med(pe_n) >= PROMPT_LONG_N else "short"
        else:
            row["prompt_axis"] = None
        row["drafter_axis"] = "ok" if row["draft_len"] else "na"
    return rows, regimes


def guard_episodes(regimes):
    """Group consecutive zram amber/red regime records into episodes."""
    episodes, cur = [], None
    for r in regimes:
        lvl = r.get("zram")
        if lvl in ("amber", "red"):
            if cur and cur["level"] == lvl:
                cur["end"], cur["n"] = r["t"], cur["n"] + 1
            else:
                cur = {"level": lvl, "start": r["t"], "end": r["t"], "n": 1}
                episodes.append(cur)
        else:
            cur = None
    return episodes


def gaps(recs):
    out = []
    for a, b in zip(recs, recs[1:]):
        d = b["t"] - a["t"]
        if d > GAP_S:
            out.append({"start": a["t"], "end": b["t"], "seconds": round(d, 1)})
    return out


def evaluate_profiles(observed_regime, observed_flags, profiles):
    """Mismatch rule: flag a mismatch ONLY if a measured profile for the observed
    regime shows a different config winning by more than its gate, with evidence.
    Otherwise 'match', 'unmeasured', or 'no profile'."""
    matches = [p for p in profiles if match_regime(p["regime"], observed_regime)]
    findings = []
    for p in matches:
        if p["status"] != "measured":
            findings.append({"profile": p["id"], "verdict": "unmeasured"})
            continue
        diff = config_diff(p["config"], observed_flags)
        if not diff:
            findings.append({"profile": p["id"], "verdict": "match",
                             "evidence": p["evidence"],
                             "note": "observed config equals the profile config "
                                     "(confirms the choice)"})
            continue
        gate, metric = p["gate"], p["gate"].get("metric")
        margin = p["metrics"].get(metric) if metric else None
        f = {"profile": p["id"], "evidence": p["evidence"], "rule": gate["rule"],
             "config_diff": {k: [obs, prof] for k, (obs, prof) in diff.items()}}
        if margin is not None and margin > gate["threshold"]:
            f.update(verdict="mismatch", metric=metric, margin=margin,
                     threshold=gate["threshold"])
        else:
            f.update(verdict="differs-within-gate", metric=metric, margin=margin,
                     threshold=gate["threshold"])
        findings.append(f)
    verdicts = {f["verdict"] for f in findings}
    if "mismatch" in verdicts:
        summary = "MISMATCH"
    elif "match" in verdicts:
        summary = "match"
    elif findings:
        summary = "unmeasured"
    else:
        summary = "no profile"
    return {"summary": summary, "findings": findings}


def os_notes(sensor):
    """Per-feature OS lines for report: how Linux, Windows and macOS differ for
    the observer readings behind the report, reading the saved day file and
    writing the Markdown and JSON reports, and why it may not work."""
    sensor = sensor if isinstance(sensor, dict) else {"os": "unknown", "features": {}}
    notes = oslayer.engine_notes(sensor, ("proc_sys_readings", "cgroup_pressure", "zram", "systemd_journal"))
    notes.append(
        "The report reads the saved observer-YYYY-MM-DD.jsonl file, so once that file exists it "
        "works the same on Linux, Windows and macOS. Engine request stats come from read-only HTTP "
        "probes and log timing lines, which also work on all three. On Linux and macOS the data and "
        "report folders use POSIX paths and permissions, and macOS privacy controls can also block "
        "a folder. On Windows they use drive-letter paths and ACL permissions, and another program "
        "such as a sync tool or editor can lock a file. The Markdown and JSON reports are written "
        "with exclusive creation (mode x) and a numeric suffix (-1, -2, ...) when a name is taken, "
        "so existing report files are never overwritten on any of them. It may not work if there is "
        "no observer data for the date, the data folder cannot be read, or the output folder cannot "
        "be written. Windows and macOS notes are simulated only, not tested on a real machine.")
    return notes


def build_report(date, data_dir, profiles_path, os_sensor=None):
    path = os.path.join(data_dir, "observer-%s.jsonl" % date)
    if not os.path.exists(path):
        raise FileNotFoundError("no data for %s (%s)" % (date, path))
    if os_sensor is None:
        os_sensor = oslayer.detect()
    profiles = load_profiles(profiles_path)
    recs, n_bad = read_day(path)
    flags = latest_ident_flags(recs)
    rows, regimes = collect_rows(recs)
    idents = [r for r in recs if r["type"] == "ident"]
    hashes = sorted({r.get("identity_hash") for r in idents} - {None})
    span = (recs[-1]["t"] - recs[0]["t"]) if recs else 0.0
    g = gaps(recs)
    n_reg = len(regimes)
    n_cont = sum(1 for r in regimes if r.get("contaminated"))

    mismatch_rows = []
    for k in sorted(rows):
        row = rows[k]
        obs_reg = {"machine_use": row["machine_use"], "zram": row["zram"],
                   "drafter": row["drafter_axis"]}
        if row["prompt_axis"]:
            obs_reg["prompt"] = row["prompt_axis"]
        ev = evaluate_profiles(obs_reg, flags, profiles)
        mismatch_rows.append({"regime": "%s/%s" % k, "observed_regime": obs_reg,
                              **ev})

    rep = {
        "date": date, "version": VERSION,
        "os": os_sensor.get("os", "unknown"),
        "os_notes": os_notes(os_sensor),
        "header": {
            "coverage_pct": round(min(100.0, span / 86400.0 * 100), 1),
            "span": [hm(recs[0]["t"]), hm(recs[-1]["t"])] if recs else None,
            "gaps": g, "n_gaps": len(g),
            "identity_hashes": hashes,
            "change_events": max(0, len(idents) - 1),
            "contaminated_pct": round(n_cont / n_reg * 100, 1) if n_reg else 0.0,
            "observed_config": flags,
        },
        "regime_budget": [
            {"regime": "%s/%s" % k, "minutes": rows[k]["n"],
             "hours": round(rows[k]["n"] / 60.0, 2),
             "n_requests": rows[k]["n_prompt"] + rows[k]["n_decode"],
             "contaminated_minutes": rows[k]["contaminated"]}
            for k in sorted(rows)],
        "request_stats": [
            {"regime": "%s/%s" % k, "source": "log",
             "n_prompt": rows[k]["n_prompt"],
             "prompt_tps_med": med(rows[k]["prompt_tps"]),
             "prompt_tps_p95": pct(rows[k]["prompt_tps"], 95),
             "prompt_n_med": rows[k]["prompt_n_med"],
             "n_decode": rows[k]["n_decode"],
             "decode_tps_med": med(rows[k]["decode_tps"]),
             "decode_tps_p95": pct(rows[k]["decode_tps"], 95),
             "n_draft": rows[k]["n_draft"],
             "draft_mean_len_med": med(rows[k]["draft_len"]),
             "draft_mean_len_p95": pct(rows[k]["draft_len"], 95)}
            for k in sorted(rows)],
        "guard_flags": [
            {"level": e["level"], "start": hm(e["start"]), "end": hm(e["end"]),
             "n_windows": e["n"]} for e in guard_episodes(regimes)],
        "cliff_findings": {
            "n": sum(1 for r in recs if r["type"] == "finding" and r.get("id") == "zram-cliff"),
            "samples": [{"t": r["t"], "zram_used_b": r.get("zram_used_b"),
                         "zram_memused_b": r.get("zram_memused_b")}
                        for r in recs if r["type"] == "finding" and r.get("id") == "zram-cliff"]},
        "mismatch": mismatch_rows,
        "data_quality": {
            "records_by_type": {t: sum(1 for r in recs if r["type"] == t)
                                for t in sorted({r["type"] for r in recs})},
            "malformed_lines": n_bad,
            "sources_live": {
                "log": any(r["type"] == "logline" for r in recs),
                "os": any(r["type"] == "os" for r in recs),
                "engine": any(r["type"] == "engine" for r in recs)},
            "approximated": [
                "prompt axis cut %d tok is an ASSUMED starting point, not fitted" % PROMPT_LONG_N,
                "request stats derive from log timing lines (source=log); "
                "v0.2.0 has no req records from timings/poll/tap",
                "regime labels are the observer's coarse v0.2.0 labels"],
        },
    }
    return rep


def render_md(rep):
    h = rep["header"]
    out = ["# %s observer v%s report %s" % (PRODUCT_NAME, rep["version"], rep["date"]), ""]
    out += ["## 1. Header",
            "- observation coverage: %s%% of the day; %d gap(s) over %d s"
            % (h["coverage_pct"], h["n_gaps"], GAP_S),
            "- span: %s-%s" % tuple(h["span"] or ["-", "-"]),
            "- identity hashes seen: %s"
            % (", ".join(h["identity_hashes"]) or "none"),
            "- change events: %d" % h["change_events"],
            "- time contaminated: %s%% of regime windows" % h["contaminated_pct"],
            "- observed config (latest ident): `%s`"
            % json.dumps(h["observed_config"], sort_keys=True)]
    for gp in h["gaps"]:
        out.append("  - gap %s-%s (%s s)" % (hm(gp["start"]), hm(gp["end"]),
                                             gp["seconds"]))
    out += ["", "## 2. Regime time budget (60 s windows)",
            "| regime | hours | windows | requests | contaminated windows |",
            "|---|---|---|---|---|"]
    for r in rep["regime_budget"]:
        out.append("| %s | %s | %d | %d | %d |"
                   % (r["regime"], r["hours"], r["minutes"],
                      r["n_requests"], r["contaminated_minutes"]))
    out += ["", "## 3. Request stats by regime (source=log)",
            "| regime | n prompt | prompt tok/s med | p95 | n decode | decode tok/s med | p95 | n draft | draft mean_len med | p95 |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda x: "-" if x is None else (("%.2f" % x) if isinstance(x, float)
                                           else str(x))
    for r in rep["request_stats"]:
        out.append("| %s | %d | %s | %s | %d | %s | %s | %d | %s | %s |"
                   % (r["regime"], r["n_prompt"], fmt(r["prompt_tps_med"]),
                      fmt(r["prompt_tps_p95"]), r["n_decode"],
                      fmt(r["decode_tps_med"]), fmt(r["decode_tps_p95"]),
                      r["n_draft"], fmt(r["draft_mean_len_med"]),
                      fmt(r["draft_mean_len_p95"])))
    out += ["", "## 4. Guard flags (zram amber/red; evidence: the project's measurement reports)"]
    if rep["guard_flags"]:
        for e in rep["guard_flags"]:
            out.append("- zram **%s** episode %s-%s (%d windows)"
                       % (e["level"], e["start"], e["end"], e["n_windows"]))
    else:
        out.append("- none")
    cf = rep.get("cliff_findings") or {}
    out += ["", "## 4b. Cliff findings (zram approach rate and page cache drain rate; report only, no action taken)",
            "- zram-cliff findings: %d" % cf.get("n", 0)]
    for s in cf.get("samples", [])[:5]:
        out.append("  - at %s: used %s B, mem_used %s B"
                   % (hm(s["t"]), s["zram_used_b"], s["zram_memused_b"]))
    out += ["", "## 5. Mismatch table (findings only; v0.2.0 makes no recommendation)",
            "| regime | observed axes | verdict | detail |", "|---|---|---|---|"]
    for m in rep["mismatch"]:
        axes = ", ".join("%s=%s" % kv for kv in sorted(m["observed_regime"].items()))
        details = []
        for f in m["findings"]:
            if f["verdict"] == "mismatch":
                details.append("MISMATCH vs profile `%s`: %s=%s > gate %s "
                               "(evidence %s); config diff %s"
                               % (f["profile"], f["metric"], f["margin"],
                                  f["threshold"], f["evidence"],
                                  json.dumps(f["config_diff"])))
            elif f["verdict"] == "match":
                details.append("profile `%s`: match (%s; evidence %s)"
                               % (f["profile"], f["note"], f["evidence"]))
            elif f["verdict"] == "differs-within-gate":
                details.append("profile `%s`: config differs but within gate "
                               "(evidence %s)" % (f["profile"], f["evidence"]))
            else:
                details.append("profile `%s`: unmeasured" % f["profile"])
        if not details:
            details = ["no profile"]
        out.append("| %s | %s | %s | %s |"
                   % (m["regime"], axes, m["summary"], "; ".join(details)))
    dq = rep["data_quality"]
    out += ["", "## 6. Data quality",
            "- records by type: %s" % json.dumps(dq["records_by_type"]),
            "- malformed lines skipped: %d" % dq["malformed_lines"],
            "- sources live: %s" % json.dumps(dq["sources_live"]),
            "- approximated: " + "; ".join(dq["approximated"]),
            ""]
    out += ["## 7. OS support notes", ""]
    for note in rep.get("os_notes") or []:
        out += [note.strip(), ""]
    return "\n".join(out)


def write_reports(rep, out_dir):
    """Pick a fresh name (never overwrite) and write the .md and .json pair."""
    os.makedirs(out_dir, exist_ok=True)
    n = 0
    while True:
        suffix = "" if n == 0 else "-%d" % n
        md = os.path.join(out_dir, "report-%s%s.md" % (rep["date"], suffix))
        js = os.path.join(out_dir, "report-%s%s.json" % (rep["date"], suffix))
        if not os.path.exists(md) and not os.path.exists(js):
            break
        n += 1
    with open(md, "x") as f:                    # "x": a file that appeared since the check is never truncated
        f.write(render_md(rep))
    with open(js, "x") as f:
        json.dump(rep, f, indent=1)
    return md, js


REPORT_EXAMPLES = """examples:
  saint-tuner report --date 2026-12-08
  saint-tuner report --date 2026-12-08 --data-dir data --out-dir reports
"""


def add_report_arguments(ap):
    """Add the report options to a parser (used by main and by the top-level CLI)."""
    ap.add_argument("--date", required=True, help="day to report, YYYY-MM-DD (required)")
    ap.add_argument("--data-dir", default="data",
                    help="directory with observer-YYYY-MM-DD.jsonl (default: %(default)s)")
    ap.add_argument("--profiles", default="profiles/profiles.example.json",
                    help="profiles file (default: %(default)s)")
    ap.add_argument("--out-dir", default="reports",
                    help="report output directory (default: %(default)s)")


def build_parser(prog="saint-tuner report"):
    ap = argparse.ArgumentParser(prog=prog, description=__doc__, epilog=REPORT_EXAMPLES,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_report_arguments(ap)
    return ap


def main(argv=None, parsed=None, os_sensor=None):
    """Run report. parsed lets the top-level CLI reuse its own subparser."""
    a = parsed if parsed is not None else build_parser().parse_args(argv)
    sensor = os_sensor if os_sensor is not None else oslayer.detect()
    try:
        rep = build_report(a.date, a.data_dir, a.profiles, os_sensor=sensor)
        md, js = write_reports(rep, a.out_dir)
    except FileNotFoundError as e:
        print("error: %s" % e, file=sys.stderr)
        print("\n".join(os_notes(sensor)), file=sys.stderr)
        return 1
    except (ValueError, OSError) as e:
        print("error: %s" % e, file=sys.stderr)
        print("\n".join(os_notes(sensor)), file=sys.stderr)
        return 2
    print("wrote %s and %s" % (md, js))
    print("\n".join(rep["os_notes"]))
    return md, js


if __name__ == "__main__":
    _result = main()
    if isinstance(_result, int):
        sys.exit(_result)
