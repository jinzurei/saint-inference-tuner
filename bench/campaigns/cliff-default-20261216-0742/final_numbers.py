"""Final report numbers for CLIFF-DEFAULT-20261216-0742.md, using the module's
own replay functions (replay_classic, replay_latched, replay) on the flattened
crexp sessions. Read-only over the flattened logs.

Also produces the honesty breakdown for the NEW default: for each episode, the
age of the last trigger before it (fresh <= 30 s = a genuine recent signal;
older = covered only by the latch tail), so nothing is hidden by the latch.
"""
import json
import os
import sys

from saint_observer import cliff_warning as cw

GIB = 1024 ** 3
MIB = 1024 ** 2
AMBER_B = 3 * GIB
RED_B = 6 * GIB
FRESH_S = 30.0
ROOT = os.path.dirname(os.path.abspath(__file__))


def load_sessions(sub):
    d = os.path.join(ROOT, sub)
    out = {}
    for name in sorted(os.listdir(d)):
        if name.startswith("_") or not name.endswith(".jsonl"):
            continue
        with open(os.path.join(d, name)) as f:
            out[name[:-6]] = cw.normalize([json.loads(l) for l in f if l.strip()])
    return out


def merge(tot, r):
    for k in ("episodes", "early", "late", "missed", "false_alarms"):
        tot[k] += r[k]


def main():
    train = load_sessions("flat_prefix")
    hold = load_sessions("flat_heavy")
    lines = []

    for split, sessions in (("train prefix", train), ("held-out heavy", hold)):
        lines.append("== %s ==" % split)
        for label, fn in (("old default (classic instantaneous)", cw.replay_classic),
                          ("experimental latched z15 d10 L120", cw.replay_latched),
                          ("NEW default (latched combined z10 d5 L120)", cw.replay)):
            ta = dict(episodes=0, early=0, late=0, missed=0, false_alarms=0)
            tr = dict(episodes=0, early=0, late=0, missed=0, false_alarms=0)
            for name, norm in sessions.items():
                merge(ta, fn(norm, threshold_b=AMBER_B))
                merge(tr, fn(norm, threshold_b=RED_B))
            lines.append("  %-42s amber %s" % (label, json.dumps(ta, sort_keys=True)))
            lines.append("  %-42s red   %s" % (label, json.dumps(tr, sort_keys=True)))
        lines.append("")

    # honesty breakdown for the new default
    lines.append("== NEW default, age of last trigger before each episode (s) ==")
    stats = dict(fresh=0, tail=0, none=0)
    for split, sessions in (("train", train), ("heldout", hold)):
        for name, norm in sessions.items():
            det = cw.CliffWarn()
            fires = []
            for i, s in enumerate(norm):
                if det.update(s)["triggered"]:
                    fires.append(i)
            eps = [i for i, _ in cw.ttft_episodes(norm)]
            ages = []
            for e in eps:
                prev = [f for f in fires if f <= e]
                if not prev:
                    ages.append(None)
                    stats["none"] += 1
                    continue
                t0, t1 = norm[prev[-1]][0], norm[e][0]
                age = (t1 - t0) if (t0 is not None and t1 is not None) else None
                ages.append(round(age, 1) if age is not None else None)
                if age is not None and age <= FRESH_S:
                    stats["fresh"] += 1
                else:
                    stats["tail"] += 1
            lines.append("  %s/%s episodes=%s trigger_ages=%s" % (split, name, eps, ages))
    lines.append("breakdown: %s" % json.dumps(stats, sort_keys=True))

    text = "\n".join(lines) + "\n"
    dest = os.path.join(ROOT, "final_numbers.txt")
    n = 1
    while os.path.exists(dest):
        n += 1
        dest = os.path.join(ROOT, "final_numbers_%d.txt" % n)
    with open(dest, "x") as f:
        f.write(text)
    print("wrote %s" % dest)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
