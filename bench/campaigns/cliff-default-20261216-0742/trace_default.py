"""Per-session traces for the candidate default-detector configs.

For each session: episode indices, trigger (firing) indices, and for each episode
whether it was covered by a firing within the latch window (fresh, retriggered
signal) or only by a stale latch from an old firing (how far back the last firing
was, in seconds). Also the lead time of the most recent firing before the episode.
"""
import json
import os
import sys

from saint_observer import cliff_warning as cw

GIB = 1024 ** 3
MIB = 1024 ** 2
AMBER_B = 3 * GIB
ROOT = os.path.dirname(os.path.abspath(__file__))

CONFIGS = [
    ("exp z15 d10 latch120 xo0", 15, 10, 120.0, False),
    ("z15 d10 latch240 xo0", 15, 10, 240.0, False),
    ("z5 d5 latch180 xo1", 5, 5, 180.0, True),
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


def fires(norm, z, d, w=5, extreme_or=False):
    out = []
    for i in range(len(norm)):
        zr, dr = cw._rates(norm[:i + 1], w=w)
        trig = (zr is not None and dr is not None
                and zr >= z * MIB and dr >= d * MIB)
        if not trig and extreme_or and zr is not None and zr >= 3 * z * MIB:
            trig = True
        if not trig and extreme_or and dr is not None and dr >= 3 * d * MIB:
            trig = True
        if trig:
            out.append(i)
    return out


def main():
    train = load_sessions("flat_prefix")
    hold = load_sessions("flat_heavy")
    lines = []
    for label, sessions in (("train", train), ("heldout", hold)):
        for name, norm in sessions.items():
            eps = [i for i, _ in cw.ttft_episodes(norm)]
            amber_i = next((i for i, s in enumerate(norm)
                            if s[1] is not None and s[1] >= AMBER_B), None)
            lines.append("%s/%s amber=%s episodes=%s" % (label, name, amber_i, eps))
            for cname, z, d, latch, xo in CONFIGS:
                fs = fires(norm, z, d, extreme_or=xo)
                cov = []
                for e in eps:
                    prev = [f for f in fs if f <= e]
                    if not prev:
                        cov.append("no-fire")
                        continue
                    f = prev[-1]
                    t0, t1 = norm[f][0], norm[e][0]
                    age = (t1 - t0) if (t0 is not None and t1 is not None) else None
                    fresh = age is not None and age <= latch
                    cov.append("%s:%s" % ("fresh" if fresh else "stale",
                                          round(age, 1) if age is not None else "?"))
                lines.append("  %-24s fires=%s" % (cname, fs))
                lines.append("  %-24s cover=%s" % ("", cov))
            lines.append("")
    text = "\n".join(lines) + "\n"
    dest = os.path.join(ROOT, "trace_default.txt")
    n = 1
    while os.path.exists(dest):
        n += 1
        dest = os.path.join(ROOT, "trace_default_%d.txt" % n)
    with open(dest, "x") as f:
        f.write(text)
    print("wrote %s" % dest)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
