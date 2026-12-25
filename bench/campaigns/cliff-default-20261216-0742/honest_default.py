"""Compare honest candidate configs: no extreme-alone arm (that arm fired on
drain noise in the cr0 sessions), with a fresh-vs-stale coverage breakdown.

fresh = the last firing before the episode is <= 30 s old (a genuine, recent
preceding signal). stale = covered only by an older latch tail. no-fire = missed.
Also reports total firings per split (noise discipline proxy) and whether any
session fires where the experimental detector stayed silent (cr0 noise check).
"""
import json
import os
import sys

from saint_observer import cliff_warning as cw

GIB = 1024 ** 3
MIB = 1024 ** 2
AMBER_B = 3 * GIB
ROOT = os.path.dirname(os.path.abspath(__file__))
FRESH_S = 30.0

CONFIGS = [
    ("z15 d10 L120 (exp)", 15, 10, 120.0),
    ("z15 d10 L180", 15, 10, 180.0),
    ("z10 d10 L120", 10, 10, 120.0),
    ("z10 d10 L180", 10, 10, 180.0),
    ("z10 d5  L120", 10, 5, 120.0),
    ("z10 d5  L180", 10, 5, 180.0),
    ("z5  d5  L120", 5, 5, 120.0),
    ("z5  d5  L180", 5, 5, 180.0),
    ("z15 d5  L120", 15, 5, 120.0),
]


def load_sessions(sub):
    d = os.path.join(ROOT, sub)
    out = {}
    for name in sorted(os.listdir(d)):
        if name.startswith("_") or not name.endswith(".jsonl"):
            continue
        with open(os.path.join(d, name)) as f:
            out[name[:-6]] = cw.normalize([json.loads(l) for l in f if l.strip()])
    return out


def fires(norm, z, d, w=5):
    out = []
    for i in range(len(norm)):
        zr, dr = cw._rates(norm[:i + 1], w=w)
        if (zr is not None and dr is not None
                and zr >= z * MIB and dr >= d * MIB):
            out.append(i)
    return out


def main():
    train = load_sessions("flat_prefix")
    hold = load_sessions("flat_heavy")
    lines = []
    for label, sessions in (("train", train), ("heldout", hold)):
        lines.append("== %s ==" % label)
        for cname, z, d, latch in CONFIGS:
            tot = dict(episodes=0, fresh=0, stale=0, nofire=0, fa=0, fires=0)
            cr0_firing_sessions = []
            for name, norm in sessions.items():
                fs = fires(norm, z, d)
                tot["fires"] += len(fs)
                if "cr0" in name and fs:
                    cr0_firing_sessions.append("%s:%d" % (name, len(fs)))
                eps = [i for i, _ in cw.ttft_episodes(norm)]
                amber_i = next((i for i, s in enumerate(norm)
                                if s[1] is not None and s[1] >= AMBER_B), None)
                ff = fs[0] if fs else None
                for e in eps:
                    prev = [f for f in fs if f <= e]
                    tot["episodes"] += 1
                    if not prev:
                        tot["nofire"] += 1
                        continue
                    t0, t1 = norm[prev[-1]][0], norm[e][0]
                    age = (t1 - t0) if (t0 is not None and t1 is not None) else None
                    active = age is not None and age <= latch
                    early_ok = ff is not None and (amber_i is None or ff < amber_i)
                    if active and early_ok and age is not None and age <= FRESH_S:
                        tot["fresh"] += 1
                    elif active and early_ok:
                        tot["stale"] += 1
                    else:
                        tot["nofire"] += 1
                if fs and (not eps or fs[0] > eps[-1]):
                    tot["fa"] += 1
            lines.append("  %-18s %s cr0firings=%s" % (cname, json.dumps(tot, sort_keys=True),
                                                       ",".join(cr0_firing_sessions) or "-"))
        lines.append("")
    text = "\n".join(lines) + "\n"
    dest = os.path.join(ROOT, "honest_default.txt")
    n = 1
    while os.path.exists(dest):
        n += 1
        dest = os.path.join(ROOT, "honest_default_%d.txt" % n)
    with open(dest, "x") as f:
        f.write(text)
    print("wrote %s" % dest)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
