"""Read a finished Basalt knob sweep folder and build verified findings.

A sweep folder is what gpu-window32b.sh writes (one window, one tag):
launch-<tag>.log with one line per config launch/load/failure, a
cmds-<tag>/ folder with the exact serve argv per config label, and one
folder per config label holding svgjs.log (the bench summary line with
decode_tps_median and identical_across_reps), svgjs/runs.jsonl (one
record per rep with wall_s, text_md5, decode_n, acc_pct), conc/
conc.jsonl for the concurrency probes, server.log, and the cgroup/psi
files.

This module only reads. It turns that folder into findings rows for the
"Basalt knob sweep on Laplace (verified)" table in update2_findings.py:
per config label the knob changes versus the same-window baseline
argv, the decode tok/s median and best, the wall time for 1024 tokens
(time to answer), the draft acceptance, and the output label. The label
is "lossless" only when the output md5 equals the same-window
baseline's (basalt_tune.label_from_paired does the comparison and the
honest NVFP4 baseline-varies note); anything else is "changes output".
Flags that failed to load or were clamped to a different effective value
are marked from launch-<tag>.log and the server.log config echo line.

Recommendation rows are gated on the baseline-to-baseline noise: a
config counts only when its decode tok/s median beats the baseline
median by more than the spread between the same-pack baselines (D0, E0,
E1 for NVFP4; when a pack has a single baseline, the baseline's own
rep-to-rep spread is used and the row says so).

seed_candidates() distills the winning knob values for seeding
basalt_tune.py candidate defaults by hand; Saint never edits the knob
table by itself.

Delete-nothing rule (verbatim): "nothing under the project directories
and nothing derived from measurements is ever deleted, and self-created
scratch is not deleted either. Leave it in place and let /tmp reap itself
on reboot. The rule stays absolute with zero cleanup actions."
"""
import json
import os
import re
import statistics

from saint_observer import basalt_tune

CHANGES_OUTPUT = basalt_tune.CHANGES_OUTPUT
LOSSLESS = basalt_tune.LOSSLESS

DEFAULT_BASELINE_PREFIXES = ("D0", "E0", "E1", "U0")

# server.log config echo: "[server] Qwen4-35B-A3B  kv=int8 ctx=8192
# ple-io=direct stall-seconds=300 reserve=256MiB ram-reserve=1024MiB
# spec=8 ..." -- the engine's own statement of what it actually runs,
# so a requested flag that comes back different was clamped.
_ECHO_KEYS = (("kv", "--kv", str),
              ("ctx", "--max-context", int),
              ("stall-seconds", "--stall-seconds", int),
              ("reserve", "--vram-reserve-mib", int),
              ("ram-reserve", "--ram-reserve-mib", int),
              ("spec", "--spec", int))


def _read_text(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def _read_jsonl(path):
    """The parsed records of a JSONL file; malformed lines are skipped."""
    out = []
    for line in _read_text(path).splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict):
            out.append(rec)
    return out


def _median(values):
    vals = [float(v) for v in values
            if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return statistics.median(vals) if vals else None


def _num(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# launch-<tag>.log and cmds-<tag>/
# ---------------------------------------------------------------------------

def parse_launch_log(text):
    """The per-label facts from a launch log's text.

    Returns {label: {"argv": [...] or None, "loaded": bool,
    "failed": bool, "svg_exit": int or None, "conc_exit": int or None,
    "oom_kills": int or None, "vram_peak_mib": int or None,
    "fail_note": str or None}}. A label that never loaded is "failed".
    """
    configs = {}

    def rec(label):
        return configs.setdefault(
            label, {"argv": None, "loaded": False, "failed": False,
                    "svg_exit": None, "conc_exit": None,
                    "oom_kills": None, "vram_peak_mib": None,
                    "fail_note": None})

    for line in text.splitlines():
        line = line.rstrip()
        if not line.strip():
            continue
        m = re.match(r"^(\S+) unit \S+ pid \d+: (.*)$", line)
        if m:
            rec(m.group(1))["argv"] = m.group(2).split()
            continue
        m = re.match(r"^(\S+) loaded in (\d+)s\b", line)
        if m:
            rec(m.group(1))["loaded"] = True
            continue
        m = re.match(r"^(\S+) FAILED to load\b(.*)$", line)
        if m:
            r = rec(m.group(1))
            r["failed"] = True
            r["fail_note"] = m.group(2).strip() or None
            continue
        m = re.match(r"^(\S+) svg exit (\d+)\b", line)
        if m:
            rec(m.group(1))["svg_exit"] = int(m.group(2))
            continue
        m = re.match(r"^(\S+) conc exit (\d+)\b", line)
        if m:
            rec(m.group(1))["conc_exit"] = int(m.group(2))
            continue
        m = re.match(r"^(\S+) vram_peak (\S+)(?:\s|$)", line)
        if m:
            r = rec(m.group(1))
            peak = _num(m.group(2))
            r["vram_peak_mib"] = int(peak) if peak is not None else None
            kill = re.search(r"\boom_kill (\d+)\b", line)
            if kill:
                r["oom_kills"] = int(kill.group(1))
            continue
    return configs


def read_cmds(cmds_dir):
    """{label: argv tokens} from the cmds-<tag> folder (one token per
    line per file); a missing folder gives an empty map."""
    out = {}
    if not os.path.isdir(cmds_dir):
        return out
    for name in sorted(os.listdir(cmds_dir)):
        path = os.path.join(cmds_dir, name)
        if os.path.isfile(path):
            out[name] = _read_text(path).split()
    return out


# ---------------------------------------------------------------------------
# One config folder
# ---------------------------------------------------------------------------

def read_svgjs_summary(cfg_dir):
    """The bench summary dict from svgjs.log's last JSON line, or
    None when there is none."""
    summary = None
    for line in _read_text(os.path.join(cfg_dir, "svgjs.log")).splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict) and "decode_tps_median" in rec:
                summary = rec
    return summary


def read_runs(cfg_dir):
    """The rep records from svgjs/runs.jsonl (warmup records kept; the
    caller filters)."""
    return _read_jsonl(os.path.join(cfg_dir, "svgjs", "runs.jsonl"))


def read_conc(cfg_dir):
    """The concurrency probe records from conc/conc.jsonl."""
    return _read_jsonl(os.path.join(cfg_dir, "conc", "conc.jsonl"))


def detect_clamps(cfg_dir, argv):
    """Flags whose effective value in the server.log config echo differs
    from what the argv asked for (clamped or overridden by the engine).

    Returns a list of plain strings like "vram-reserve-mib: requested 0,
    the engine runs 128". Empty when there is no echo line or no
    mismatch."""
    text = _read_text(os.path.join(cfg_dir, "server.log"))
    echo = None
    for line in text.splitlines():
        if line.startswith("[server]") and " kv=" in line \
                and " ctx=" in line:
            echo = line
            break
    if echo is None:
        return []
    effective = {}
    for key, cast in (("kv", str), ("ctx", int), ("stall-seconds", int),
                      ("reserve", int), ("ram-reserve", int),
                      ("spec", int)):
        m = re.search(r"\b%s=([0-9A-Za-z._-]+?)(?:MiB)?(?:\s|$)"
                      % re.escape(key), echo)
        if m:
            try:
                effective[key] = cast(m.group(1))
            except ValueError:
                pass
    requested = {}
    args = list(argv or [])
    for i, token in enumerate(args):
        for key, flag, cast in _ECHO_KEYS:
            if token == flag and i + 1 < len(args):
                try:
                    requested[key] = cast(args[i + 1])
                except ValueError:
                    pass
    out = []
    names = {"kv": "kv", "ctx": "max-context",
             "stall-seconds": "stall-seconds", "reserve": "vram-reserve-mib",
             "ram-reserve": "ram-reserve-mib", "spec": "spec"}
    for key, _flag, _cast in _ECHO_KEYS:
        if key in requested and key in effective \
                and requested[key] != effective[key]:
            out.append("%s: requested %s, the engine runs %s"
                       % (names[key], requested[key], effective[key]))
    return out


# ---------------------------------------------------------------------------
# Knob changes versus the baseline argv
# ---------------------------------------------------------------------------

def _flag_value_map(argv):
    """{knob name: value text} for the known Basalt knob flags in an
    argv, plus {"--other": [...]} for unknown flags."""
    known = {k["flag"]: k["name"] for k in basalt_tune.KNOBS}
    out = {}
    other = []
    args = list(argv or [])
    i = 0
    while i < len(args):
        token = args[i]
        if token in known:
            if i + 1 < len(args) and not args[i + 1].startswith("--"):
                out[known[token]] = args[i + 1]
                i += 2
            else:                       # a valueless flag means "on"
                out[known[token]] = "on"
                i += 1
        elif token.startswith("--"):
            other.append(token)
            if i + 1 < len(args) and not args[i + 1].startswith("--"):
                other.append(args[i + 1])
                i += 2
            else:
                i += 1
        else:
            i += 1
    if other:
        out["--other"] = other
    return out


def knob_changes(argv, baseline_argv):
    """The knob values that differ from the baseline argv: {name:
    {"value": text, "baseline": text or None}}."""
    cand = _flag_value_map(argv)
    base = _flag_value_map(baseline_argv)
    out = {}
    for name in sorted(set(cand) | set(base)):
        if name == "--other":
            if cand.get(name) != base.get(name):
                out[name] = {"value": cand.get(name),
                             "baseline": base.get(name)}
            continue
        if cand.get(name) != base.get(name):
            out[name] = {"value": cand.get(name),
                         "baseline": base.get(name)}
    return out


# ---------------------------------------------------------------------------
# The findings rows
# ---------------------------------------------------------------------------

def pack_of(label):
    """The pack family a config label belongs to, from its name.

    The STQ check comes first: a label like S1-stq275-kvnvfp4 names the
    STQ pack and only mentions nvfp4 as the --kv value."""
    low = str(label or "").lower()
    if "stq" in low:
        return "stq"
    if "nvfp4" in low:
        return "nvfp4"
    return "unknown"


def is_baseline(label, prefixes=DEFAULT_BASELINE_PREFIXES):
    return any(str(label or "").startswith(p) for p in prefixes)


def _wall_1024(runs):
    """Median wall_s over the non-warmup reps that generated 1024
    tokens: the measured time to a full answer."""
    return _median([r.get("wall_s") for r in runs
                    if not r.get("warmup") and r.get("decode_n") == 1024])


def _md5s(runs):
    return [r.get("text_md5") for r in runs
            if not r.get("warmup") and r.get("text_md5")]


def parse_sweep(root, tag, baseline_prefixes=DEFAULT_BASELINE_PREFIXES):
    """Every config of one sweep window as a raw record.

    Reads launch-<tag>.log, cmds-<tag>/ and the per-config folders under
    root. Records carry the parsed bench numbers but no labels or
    recommendations yet; build_findings adds those."""
    root = str(root)
    launch_path = os.path.join(root, "launch-%s.log" % tag)
    if not os.path.isfile(launch_path):
        raise ValueError("no sweep launch log at %s; the window has not "
                         "run (or used a different tag)" % launch_path)
    launch = parse_launch_log(_read_text(launch_path))
    cmds = read_cmds(os.path.join(root, "cmds-%s" % tag))
    labels = sorted(set(launch) | set(cmds))
    records = []
    for label in labels:
        cfg_dir = os.path.join(root, label)
        facts = launch.get(label) or {"argv": None, "loaded": False,
                                      "failed": False, "svg_exit": None,
                                      "conc_exit": None, "oom_kills": None,
                                      "vram_peak_mib": None,
                                      "fail_note": None}
        argv = facts["argv"] if facts["argv"] is not None \
            else cmds.get(label)
        summary = read_svgjs_summary(cfg_dir)
        runs = read_runs(cfg_dir)
        conc = read_conc(cfg_dir)
        records.append({
            "label": label,
            "pack": pack_of(label),
            "baseline": is_baseline(label, baseline_prefixes),
            "argv": argv,
            "loaded": bool(facts["loaded"]),
            "failed": bool(facts["failed"]) or not facts["loaded"],
            "fail_note": facts["fail_note"],
            "svg_exit": facts["svg_exit"],
            "conc_exit": facts["conc_exit"],
            "oom_kills": facts["oom_kills"],
            "vram_peak_mib": facts["vram_peak_mib"],
            "clamped": detect_clamps(cfg_dir, argv),
            "summary": summary,
            "runs": runs,
            "conc": conc,
        })
    return records


def _baseline_stats(records, pack):
    """The baseline median decode tok/s and the noise fraction for one
    pack family.

    With two or more same-pack baselines the noise is their
    median-to-median spread; with one baseline it is that baseline's
    rep-to-rep spread (and the note says so). Returns (median, noise,
    basis, md5s) or (None, None, reason, []) when no baseline of the
    pack loaded."""
    bases = [r for r in records
             if r["baseline"] and r["pack"] == pack and r["loaded"]
             and r["summary"]]
    if not bases:
        return None, None, "no loaded same-pack baseline", []
    medians = [b["summary"].get("decode_tps_median") for b in bases]
    medians = [m for m in medians if m is not None]
    md5s = []
    for b in bases:
        md5s.extend(_md5s(b["runs"]))
    if not medians:
        return None, None, "the same-pack baselines have no decode " \
            "tok/s median", md5s
    base_median = statistics.median(medians)
    if len(medians) >= 2 and base_median:
        noise = (max(medians) - min(medians)) / base_median
        basis = ("baseline-to-baseline spread of %d same-pack baselines"
                 % len(medians))
    else:
        rep_tps = [r.get("decode_tps") for b in bases
                   for r in b["runs"]
                   if not r.get("warmup")
                   and isinstance(r.get("decode_tps"), (int, float))]
        if len(rep_tps) >= 2 and base_median:
            noise = (max(rep_tps) - min(rep_tps)) / base_median
            basis = ("a single same-pack baseline; the noise is its "
                     "rep-to-rep spread")
        else:
            noise = 0.0
            basis = "a single same-pack baseline with one rep"
    return base_median, max(0.0, noise), basis, md5s


def build_findings(records):
    """The verified findings rows from parse_sweep records.

    Each row: config (the config label), pack, knobs (changes versus
    the same-pack baseline
    argv), decode_tps_median, decode_tps_max (best rep), wall_1024_s
    (median wall time for a 1024-token answer), acc_pct_median, the
    output label and basis, failed/clamped marks, the gain versus the
    same-pack baseline median, the noise fraction, and "recommended"
    (True only when the gain beats the noise). Baseline rows are
    included (they are the reference) and never "recommended".
    """
    records = list(records or [])
    stats = {}
    for pack in sorted({r["pack"] for r in records}):
        stats[pack] = _baseline_stats(records, pack)
    ref_argv = {}
    for r in records:
        if r["baseline"] and r["argv"] and r["pack"] not in ref_argv:
            ref_argv[r["pack"]] = r["argv"]
    rows = []
    for r in records:
        base_median, noise, noise_basis, base_md5s = stats[r["pack"]]
        summary = r["summary"] or {}
        cand_md5s = _md5s(r["runs"])
        if r["baseline"]:
            label, basis = ("baseline", "same-window reference config")
        elif not r["loaded"]:
            label, basis = (CHANGES_OUTPUT,
                            "never loaded, so output identity is "
                            "unmeasured; unknown counts as changes "
                            "output until measured")
        else:
            label, basis = basalt_tune.label_from_paired(base_md5s,
                                                         cand_md5s)
        median = summary.get("decode_tps_median")
        gain = None
        recommended = False
        if not r["baseline"] and r["loaded"] and median is not None \
                and base_median:
            gain = (median - base_median) / base_median
            recommended = noise is not None and gain > noise
        conc = None
        if r["conc"]:
            conc = {"streams": sorted({c.get("streams") for c in r["conc"]
                                       if c.get("streams") is not None}),
                    "aggregate_tps_best": max(
                        (c.get("aggregate_tps") for c in r["conc"]
                         if isinstance(c.get("aggregate_tps"),
                                       (int, float))), default=None)}
        rows.append({
            "config": r["label"],
            "pack": r["pack"],
            "baseline": r["baseline"],
            "knobs": knob_changes(r["argv"],
                                  ref_argv.get(r["pack"]) or []),
            "decode_tps_median": median,
            "decode_tps_max": summary.get("decode_tps_max"),
            "wall_1024_s": _wall_1024(r["runs"]),
            "acc_pct_median": summary.get("acc_pct_median"),
            "identical_across_reps": summary.get("identical_across_reps"),
            "label": label,
            "label_basis": basis,
            "loaded": r["loaded"],
            "failed": r["failed"],
            "fail_note": r["fail_note"],
            "svg_exit": r["svg_exit"],
            "conc_exit": r["conc_exit"],
            "clamped": r["clamped"],
            "oom_kills": r["oom_kills"],
            "vram_peak_mib": r["vram_peak_mib"],
            "baseline_median_tps": base_median,
            "noise_frac": (round(noise, 4)
                           if isinstance(noise, float) else noise),
            "noise_basis": noise_basis,
            "gain_frac": (round(gain, 4) if gain is not None else None),
            "recommended": recommended,
            "conc": conc,
        })
    return rows


def recommendations(rows):
    """The rows that beat the same-pack baseline by more than the
    baseline-to-baseline noise."""
    return [r for r in (rows or []) if r.get("recommended")]


def seed_candidates(rows):
    """The winning knob values, for seeding basalt_tune.py candidate
    defaults by hand: {knob name: [winning value texts in first-seen
    order]}. Only recommended rows contribute; routing knobs (never
    auto-picked) are excluded."""
    skip = {k["name"] for k in basalt_tune.KNOBS if not k["auto_tune"]}
    out = {}
    for row in recommendations(rows):
        for name, change in (row.get("knobs") or {}).items():
            if name == "--other" or name in skip:
                continue
            value = change.get("value")
            if value is None:
                continue
            out.setdefault(name, [])
            if value not in out[name]:
                out[name].append(value)
    return out


def render_rows(rows, title="Basalt knob sweep on Laplace (verified)"):
    """The findings rows as plain text lines, in sweep order with the
    baselines first (they are the reference)."""
    rows = list(rows or [])
    lines = [title]
    if not rows:
        lines.append("  no measured rows yet")
        return lines
    ordered = [r for r in rows if r.get("baseline")] + \
        [r for r in rows if not r.get("baseline")]
    for r in ordered:
        if r.get("baseline"):
            head = "%s (baseline, %s)" % (r["config"], r["pack"])
        else:
            knobs = r.get("knobs") or {}
            shown = ", ".join(
                "%s=%s" % (k, v.get("value")) for k, v in
                sorted(knobs.items()) if k != "--other") or "no knob change"
            head = "%s (%s): %s" % (r["config"], r["pack"], shown)
        if not r.get("loaded"):
            lines.append("  %s -- FAILED to load%s" %
                         (head, (" (%s)" % r["fail_note"])
                          if r.get("fail_note") else ""))
            continue
        parts = []
        if r.get("decode_tps_median") is not None:
            best = r.get("decode_tps_max")
            parts.append("decode %.1f tok/s median%s"
                         % (r["decode_tps_median"],
                            " (best %.1f)" % best
                            if best is not None else ""))
        if r.get("wall_1024_s") is not None:
            parts.append("time to answer %.2f s for 1024 tokens"
                         % r["wall_1024_s"])
        if r.get("acc_pct_median") is not None:
            parts.append("draft acceptance %s%%" % r["acc_pct_median"])
        if r.get("conc"):
            parts.append("concurrency aggregate best %s tok/s at streams "
                         "%s" % (r["conc"].get("aggregate_tps_best"),
                                 r["conc"].get("streams")))
        line = "  %s -- %s" % (head, "; ".join(parts) or "no bench data")
        if not r.get("baseline"):
            line += "; %s" % r.get("label", CHANGES_OUTPUT)
            if r.get("gain_frac") is not None:
                line += "; gain %+.1f%% vs baseline (noise %.1f%%)" % (
                    r["gain_frac"] * 100.0,
                    (r.get("noise_frac") or 0.0) * 100.0)
            if r.get("recommended"):
                line += "; RECOMMENDED"
        lines.append(line)
        if r.get("clamped"):
            for note in r["clamped"]:
                lines.append("    clamped: %s" % note)
        if r.get("label_basis") and not r.get("baseline"):
            lines.append("    %s" % r["label_basis"])
    recs = recommendations(rows)
    lines.append("  recommendations (beat the baseline by more than the "
                 "%s): %s"
                 % ("baseline-to-baseline noise",
                    ", ".join(r["config"] for r in recs)
                    if recs else "none"))
    return lines
