"""Phase 32 acceptance measurements for item 32 (report only, no settings changed).

Reads the derived per-session sample logs (produced by flatten_crexp.py from the
read-only crexp run logs) and measures, with the built cliff_warning module itself:

  * per session: first approach-rate warning, first zram level crossing (amber 3 GiB
    and red 6 GiB, the thresholds observer.zram_level uses), the first ttft slowdown
    episode, and the lead of each signal to that episode in seconds and in requests;
  * the module's own acceptance replay verdict (replay());
  * false alarms per session, grouped by cache-ram arm (cr0, cr1024, cr2048, cr8192).

Nothing is estimated: every number comes from recorded samples. Usage:
  PYTHONPATH=<worktree>/src python analyze_replay.py RESDIR
"""
import json
import os
import sys

from saint_observer import cliff_warning as cw

GIB = 1024 ** 3
AMBER_B = 3 * GIB      # observer.zram_level: amber starts at 3 GiB
RED_B = 6 * GIB        # observer.zram_level: red starts at 6 GiB


def load(path):
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def first_index(pred, seq):
    for i, s in enumerate(seq):
        if pred(s):
            return i
    return None


def arm_of(label):
    for a in ("cr0", "cr1024", "cr2048", "cr8192"):
        if label.endswith(a):
            return a
    return "unknown"


def measure(path):
    raw = load(path)
    norm = cw.normalize(raw)
    label = raw[0].get("label", os.path.basename(path))
    warn_i = None
    warn_res = None
    for i in range(len(norm)):
        r = cw.warn(norm[:i + 1])
        if r["warn"]:
            warn_i, warn_res = i, r
            break
    amber_i = first_index(lambda s: s[1] is not None and s[1] >= AMBER_B, norm)
    red_i = first_index(lambda s: s[1] is not None and s[1] >= RED_B, norm)
    eps = cw.ttft_episodes(norm)
    res = cw.replay(raw)
    t = [s[0] for s in norm]
    first_jump = eps[0][0] if eps else None
    out = {
        "label": label,
        "arm": arm_of(label),
        "samples": len(norm),
        "span_s": round((t[-1] - t[0]), 1) if len(t) >= 2 and None not in (t[0], t[-1]) else None,
        "warn_index": warn_i,
        "warn_t": round(t[warn_i], 1) if warn_i is not None else None,
        "warn_zram_rate_bps": warn_res["zram_rate_bps"] if warn_res else None,
        "warn_drain_rate_bps": warn_res["drain_rate_bps"] if warn_res else None,
        "amber_index": amber_i,
        "amber_t": round(t[amber_i], 1) if amber_i is not None else None,
        "red_index": red_i,
        "red_t": round(t[red_i], 1) if red_i is not None else None,
        "episodes": res["episodes"],
        "early": res["early"],
        "late": res["late"],
        "missed": res["missed"],
        "false_alarms": res["false_alarms"],
        "fa_per_24h": res["fa_per_24h"],
        "kept": res["kept"],
        "reasons": res["reasons"],
        "zram_used_max_b": max(s[1] for s in norm if s[1] is not None),
        "episode_indices": [e[0] for e in eps],
    }
    # lead of each signal to the first slowdown episode (negative = signal came after)
    if first_jump is not None:
        tj = t[first_jump]
        out["first_jump_index"] = first_jump
        out["first_jump_t"] = round(tj, 1)
        out["lead_warn_s"] = round(tj - t[warn_i], 1) if warn_i is not None else None
        out["lead_warn_req"] = first_jump - warn_i if warn_i is not None else None
        out["lead_amber_s"] = round(tj - t[amber_i], 1) if amber_i is not None else None
        out["lead_amber_req"] = first_jump - amber_i if amber_i is not None else None
        out["lead_red_s"] = round(tj - t[red_i], 1) if red_i is not None else None
        out["lead_red_req"] = first_jump - red_i if red_i is not None else None
    else:
        out["first_jump_index"] = None
    return out


def main(argv):
    resdir = argv[1]
    rows = []
    for d in ("sessions_prefix", "sessions_heavy"):
        p = os.path.join(resdir, d)
        for name in sorted(os.listdir(p)):
            if name.startswith("_") or not name.endswith(".jsonl"):
                continue
            rows.append(measure(os.path.join(p, name)))

    lines = []
    hdr = ("session", "arm", "n", "warn@req", "amber@req", "red@req", "eps", "early",
           "late", "missed", "FA", "kept", "lead_warn_s", "lead_amber_s", "lead_red_s")
    lines.append(" | ".join(hdr))
    lines.append("-" * 140)
    for r in rows:
        lines.append(" | ".join(str(x) for x in (
            r["label"], r["arm"], r["samples"],
            r["warn_index"] if r["warn_index"] is not None else "-",
            r["amber_index"] if r["amber_index"] is not None else "-",
            r["red_index"] if r["red_index"] is not None else "-",
            r["episodes"], r["early"], r["late"], r["missed"], r["false_alarms"],
            "yes" if r["kept"] else "no",
            r.get("lead_warn_s", "-") if r.get("lead_warn_s") is not None else "-",
            r.get("lead_amber_s", "-") if r.get("lead_amber_s") is not None else "-",
            r.get("lead_red_s", "-") if r.get("lead_red_s") is not None else "-")))

    tot = {k: sum(r[k] for r in rows) for k in
           ("samples", "episodes", "early", "late", "missed", "false_alarms")}
    lines.append("-" * 140)
    lines.append("TOTAL sessions=%d samples=%d episodes=%d early=%d late=%d missed=%d "
                 "false_alarms=%d" % (len(rows), tot["samples"], tot["episodes"],
                                      tot["early"], tot["late"], tot["missed"],
                                      tot["false_alarms"]))
    lines.append("sessions where the approach rate ever warned: %d/%d (%s)"
                 % (sum(1 for r in rows if r["warn_index"] is not None), len(rows),
                    ", ".join(r["label"] for r in rows if r["warn_index"] is not None) or "none"))
    lines.append("sessions kept by the built replay rule: %d/%d (%s)"
                 % (sum(1 for r in rows if r["kept"]), len(rows),
                    ", ".join(r["label"] for r in rows if r["kept"]) or "none"))

    lines.append("")
    lines.append("by cache-ram arm:")
    for arm in ("cr0", "cr1024", "cr2048", "cr8192"):
        grp = [r for r in rows if r["arm"] == arm]
        if not grp:
            continue
        lines.append("  %-7s sessions=%2d episodes=%2d early=%d late=%d missed=%d "
                     "false_alarms=%d warned_sessions=%d amber_trips=%d red_trips=%d kept=%d"
                     % (arm, len(grp), sum(r["episodes"] for r in grp),
                        sum(r["early"] for r in grp), sum(r["late"] for r in grp),
                        sum(r["missed"] for r in grp),
                        sum(r["false_alarms"] for r in grp),
                        sum(1 for r in grp if r["warn_index"] is not None),
                        sum(1 for r in grp if r["amber_index"] is not None),
                        sum(1 for r in grp if r["red_index"] is not None),
                        sum(1 for r in grp if r["kept"])))

    # lead comparison on the sessions that have both a warning and a slowdown episode
    lines.append("")
    lines.append("lead comparison (first ttft slowdown episode; negative = signal fires after it):")
    both = [r for r in rows if r.get("first_jump_index") is not None
            and r["warn_index"] is not None]
    if not both:
        lines.append("  no session has both an approach-rate warning and a slowdown episode")
    for r in both:
        lines.append("  %-18s lead_warn=%s s (%s req)  lead_amber=%s s  lead_red=%s s"
                     % (r["label"], r.get("lead_warn_s"), r.get("lead_warn_req"),
                        r.get("lead_amber_s"), r.get("lead_red_s")))

    # level-only comparison: sessions where the level threshold tripped but the rate did not warn
    lvl_only = [r for r in rows if r["warn_index"] is None
                and (r["amber_index"] is not None or r["red_index"] is not None)]
    rate_only = [r for r in rows if r["warn_index"] is not None
                 and r["amber_index"] is None and r["red_index"] is None]
    lines.append("")
    lines.append("level threshold tripped but the approach rate never warned: %d (%s)"
                 % (len(lvl_only), ", ".join(r["label"] for r in lvl_only) or "none"))
    lines.append("approach rate warned but the level threshold never tripped: %d (%s)"
                 % (len(rate_only), ", ".join(r["label"] for r in rate_only) or "none"))

    text = "\n".join(lines) + "\n"
    with open(os.path.join(resdir, "analysis.txt"), "x") as f:
        f.write(text)
    with open(os.path.join(resdir, "analysis.json"), "x") as f:
        json.dump(rows, f, indent=1)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
