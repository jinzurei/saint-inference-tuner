"""Per-episode lead detail for the Phase 32 acceptance replay (item 32).

For every ttft slowdown episode found by the built module in every derived
per-session sample log, prints when the episode happened, whether the approach-rate
warning was active at that point, when the zram level thresholds (amber 3 GiB, red
6 GiB) first crossed, and the lead of each signal to that episode in seconds and in
requests. Negative lead means the signal fired after the slowdown.

Read-only. Usage:
  PYTHONPATH=<worktree>/src python analyze_episodes.py RESDIR
"""
import json
import os
import sys

from saint_observer import cliff_warning as cw

GIB = 1024 ** 3
AMBER_B = 3 * GIB
RED_B = 6 * GIB


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def first_index(pred, seq):
    for i, s in enumerate(seq):
        if pred(s):
            return i
    return None


def main(argv):
    resdir = argv[1]
    lines = []
    lines.append("episode-level detail (lead = episode time minus signal time; "
                 "negative = signal after the slowdown)")
    lines.append("")
    agg = {"episodes": 0, "warn_active": 0, "warn_before": 0, "amber_before": 0,
           "red_before": 0, "warn_more_lead_than_amber": 0,
           "warn_more_lead_than_red": 0, "warn_equal_amber": 0,
           "warn_less_lead_than_amber": 0}
    for d in ("sessions_prefix", "sessions_heavy"):
        p = os.path.join(resdir, d)
        for name in sorted(os.listdir(p)):
            if name.startswith("_") or not name.endswith(".jsonl"):
                continue
            raw = load(os.path.join(p, name))
            norm = cw.normalize(raw)
            label = raw[0].get("label", name)
            t = [s[0] for s in norm]
            warn_i = None
            for i in range(len(norm)):
                if cw.warn(norm[:i + 1])["warn"]:
                    warn_i = i
                    break
            amber_i = first_index(lambda s: s[1] is not None and s[1] >= AMBER_B, norm)
            red_i = first_index(lambda s: s[1] is not None and s[1] >= RED_B, norm)
            eps = cw.ttft_episodes(norm)
            if not eps:
                continue
            lines.append("%s  warn@%s amber@%s red@%s  episodes=%d"
                         % (label,
                            warn_i if warn_i is not None else "-",
                            amber_i if amber_i is not None else "-",
                            red_i if red_i is not None else "-", len(eps)))
            for (i, ratio) in eps:
                agg["episodes"] += 1
                active = cw.warn(norm[:i + 1])["warn"]
                if active:
                    agg["warn_active"] += 1
                lj = t[i]
                lw = round(lj - t[warn_i], 1) if warn_i is not None else None
                la = round(lj - t[amber_i], 1) if amber_i is not None else None
                lr = round(lj - t[red_i], 1) if red_i is not None else None
                if warn_i is not None and warn_i <= i:
                    agg["warn_before"] += 1
                if amber_i is not None and amber_i <= i:
                    agg["amber_before"] += 1
                if red_i is not None and red_i <= i:
                    agg["red_before"] += 1
                if lw is not None and la is not None:
                    agg.setdefault("both_warn_amber", 0)
                    agg["both_warn_amber"] += 1
                    if lw > la:
                        agg["warn_more_lead_than_amber"] += 1
                    elif lw == la:
                        agg["warn_equal_amber"] += 1
                    else:
                        agg["warn_less_lead_than_amber"] += 1
                if lw is not None and lr is not None:
                    agg.setdefault("both_warn_red", 0)
                    agg["both_warn_red"] += 1
                    if lw > lr:
                        agg["warn_more_lead_than_red"] += 1
                    elif lw == lr:
                        agg.setdefault("warn_equal_red", 0)
                        agg["warn_equal_red"] += 1
                    else:
                        agg.setdefault("warn_less_lead_than_red", 0)
                        agg["warn_less_lead_than_red"] += 1
                if la is not None and lr is not None:
                    agg.setdefault("both_amber_red", 0)
                    agg["both_amber_red"] += 1
                lines.append("    ep@req=%3d ratio=%5.2f ttft=%7.3f warn_active=%s "
                             "lead_warn=%s s lead_amber=%s s lead_red=%s s"
                             % (i, ratio, norm[i][3] if norm[i][3] is not None else -1,
                                "yes" if active else "no", lw, la, lr))
    lines.append("")
    lines.append("totals: %s" % json.dumps(agg, sort_keys=True))
    text = "\n".join(lines) + "\n"
    with open(os.path.join(resdir, "episodes.txt"), "x") as f:
        f.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
