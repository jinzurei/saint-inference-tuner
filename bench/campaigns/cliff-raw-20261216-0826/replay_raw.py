"""Fresh raw replay of the current default cliff warning (300 s latch) against
the Dec 5 2026 crexp logs, plus an exhaustive recorded-signal search over every
host_before counter for the missed episodes.

Reads the supplied flat_prefix / flat_heavy files in place (read-only) and the
freshly flattened host_before-preserving copies under cliff-raw-20261216-0826/.
Writes replay_raw.txt with exclusive create. Nothing is deleted.
"""
import json
import os
import sys

from saint_observer import cliff_warning as cw

GIB = 1024 ** 3
MIB = 1024 ** 2
AMBER_B = 3 * GIB
RED_B = 6 * GIB
SUPPLIED = ("/home/jin/saint-update2-20261210-1905/kimi-cliff-default-20261216-0742/"
            "cliff-default-20261216-0742")
ROOT = os.path.dirname(os.path.abspath(__file__))


def load_sessions(root, sub):
    out = {}
    p = os.path.join(root, sub)
    for fn in sorted(os.listdir(p)):
        if fn.startswith("_") or not fn.endswith(".jsonl"):
            continue
        with open(os.path.join(p, fn), "r") as f:
            out[fn[:-6]] = [json.loads(line) for line in f if line.strip()]
    return out


def merge(tot, r):
    for k in ("episodes", "early", "late", "missed", "false_alarms"):
        tot[k] += r[k]


def split_counts(sessions, threshold_b):
    tot = dict(episodes=0, early=0, late=0, missed=0, false_alarms=0)
    for samples in sessions.values():
        merge(tot, cw.replay(samples, threshold_b=threshold_b))
    return tot


def main():
    supplied = {sub: load_sessions(SUPPLIED, sub) for sub in ("flat_prefix", "flat_heavy")}
    local = {sub: load_sessions(ROOT, sub) for sub in ("flat_prefix", "flat_heavy")}
    lines = []

    lines.append("== Fresh raw replay: current default CliffWarn (z>=10 MiB/s AND d>=5 MiB/s, w=5, latch=300 s) ==")
    for label, th in (("amber 3 GiB", AMBER_B), ("red 6 GiB", RED_B)):
        for sub in ("flat_prefix", "flat_heavy"):
            c_sup = split_counts(supplied[sub], th)
            c_loc = split_counts(local[sub], th)
            assert c_sup == c_loc, (label, sub, c_sup, c_loc)
            lines.append("  %-12s %-12s supplied=%s local_host_before=%s"
                         % (sub, label, json.dumps(c_sup, sort_keys=True),
                            json.dumps(c_loc, sort_keys=True)))
        combined = {k: split_counts(supplied["flat_prefix"], th)[k]
                    + split_counts(supplied["flat_heavy"], th)[k]
                    for k in ("episodes", "early", "late", "missed", "false_alarms")}
        lines.append("  %-12s %-12s total=%s" % ("all 20", label, json.dumps(combined, sort_keys=True)))

    lines.append("")
    lines.append("== Per-session episode classification (amber 3 GiB / red 6 GiB) ==")
    missed = {}
    for sub in ("flat_prefix", "flat_heavy"):
        for name, samples in local[sub].items():
            norm = cw.normalize(samples)
            det = cw.CliffWarn()
            fires = [i for i, s in enumerate(norm) if det.update(s)["triggered"]]
            ff = fires[0] if fires else None
            amber_i = next((i for i, s in enumerate(norm) if s[1] is not None and s[1] >= AMBER_B), None)
            red_i = next((i for i, s in enumerate(norm) if s[1] is not None and s[1] >= RED_B), None)
            eps = [i for i, _ in cw.ttft_episodes(norm)]
            desc = []
            for e in eps:
                prev = [f for f in fires if f <= e]
                age = round(norm[e][0] - norm[prev[-1]][0], 1) if prev else None
                in_latch = bool(prev) and age <= 300.0
                amber_cls = "early" if (in_latch and (amber_i is None or ff < amber_i)) else (
                    "late" if in_latch else "miss")
                red_cls = "early" if (in_latch and (red_i is None or ff < red_i)) else (
                    "late" if in_latch else "miss")
                if amber_cls == "miss":
                    missed.setdefault(name, []).append(e)
                desc.append("@%d:%s/%s(age=%s)" % (e, amber_cls, red_cls, age))
            lines.append("  %-16s ff=%-4s amber=%-4s red=%-4s eps=%s"
                         % (name, ff, amber_i, red_i, desc))

    lines.append("")
    lines.append("== Recorded host_before signal search for the %d missed episodes ==" % sum(len(v) for v in missed.values()))
    sessions = {name: samples for sub in local.values() for name, samples in sub.items()}
    keys = list(next(iter(sessions.values()))[0]["host_before"].keys())
    for w in (2, 3, 5):
        lines.append("  window = %d samples (%d-step rate)" % (w, w - 1))
        for k in keys:
            pre, non = [], []
            for name, samples in sessions.items():
                for i in range(w - 1, len(samples)):
                    t0, t1 = samples[i - w + 1]["ts"], samples[i]["ts"]
                    v0, v1 = samples[i - w + 1]["host_before"][k], samples[i]["host_before"][k]
                    rate = (v1 - v0) / (t1 - t0)
                    if name in missed and i in missed[name]:
                        pre.append(rate)
                    else:
                        non.append(rate)
            pos_pre = sorted((r for r in pre if r > 0), reverse=True)
            lines.append("    %-15s pos_pre_max=%10.1f KiB/s  non_miss_p95=%10.1f KiB/s  non_miss_max=%10.1f KiB/s"
                         % (k, pos_pre[0] / 1024.0 if pos_pre else 0.0,
                            sorted(non)[int(len(non) * 0.95)] / 1024.0, max(non) / 1024.0))

    lines.append("")
    lines.append("  absolute levels at missed episodes vs all other samples:")
    for k in keys:
        pm = [s["host_before"][k] for name, samples in sessions.items()
              for i, s in enumerate(samples) if name in missed and i in missed[name]]
        nm = [s["host_before"][k] for name, samples in sessions.items()
              for i, s in enumerate(samples) if not (name in missed and i in missed[name])]
        lines.append("    %-15s miss=[%.6g, %.6g]  non_miss=[%.6g, %.6g]"
                     % (k, min(pm), max(pm), min(nm), max(nm)))

    out_path = os.path.join(ROOT, "replay_raw.txt")
    with open(out_path, "x") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote %s" % out_path)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
