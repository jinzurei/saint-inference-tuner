"""Item 32 follow-up (cliff-default-20261216-0742): pick the new DEFAULT detector.

Train: the 12 derived prefix sessions (32 ttft episodes). Held out: the 8 derived
heavy sessions (48 episodes); nothing is tuned on them. Same flattened logs, same
scoring as CLIFF32-20261215-2249: an episode is early only when the warning is
active at the episode and the first firing was strictly before the zram level
crossing (amber 3 GiB reported, red 6 GiB reported). A false alarm is a first
firing with no episode after it in the session.

Candidates are latched combined-rate detectors (zr >= Z and dr >= D over the last
5 samples, warning latched for L seconds after the last trigger), optionally with
an extreme-alone OR arm (either rate at 3x its floor alone, the shape of the old
default's escape hatch). Grid-searched on train only; zero train false alarms
required. Top candidates are then applied to the held-out split untouched.
"""
import json
import os
import sys

from saint_observer import cliff_warning as cw

GIB = 1024 ** 3
MIB = 1024 ** 2
AMBER_B = 3 * GIB
RED_B = 6 * GIB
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


def activity(norm, z, d, latch_s, extreme_or=False, w=5):
    """(active_set, first_fire) for a latched combined detector on one session."""
    active = []
    first_fire = None
    last_fire = None
    for i in range(len(norm)):
        zr, dr = cw._rates(norm[:i + 1], w=w)
        trig = (zr is not None and dr is not None
                and zr >= z * MIB and dr >= d * MIB)
        if not trig and extreme_or and zr is not None and zr >= 3 * z * MIB:
            trig = True
        if not trig and extreme_or and dr is not None and dr >= 3 * d * MIB:
            trig = True
        if trig:
            last_fire = i
            if first_fire is None:
                first_fire = i
        if last_fire is not None:
            t0, t1 = norm[last_fire][0], norm[i][0]
            if t0 is not None and t1 is not None and t1 - t0 <= latch_s:
                active.append(i)
            elif t0 is not None and t1 is not None:
                last_fire = None
    return set(active), first_fire


def score(norm, z, d, latch_s, extreme_or=False, threshold_b=AMBER_B):
    act, ff = activity(norm, z, d, latch_s, extreme_or=extreme_or)
    level_i = next((i for i, s in enumerate(norm)
                    if s[1] is not None and s[1] >= threshold_b), None)
    eps = [i for i, _ in cw.ttft_episodes(norm)]
    early = late = missed = 0
    for i in eps:
        if i in act and ff is not None and (level_i is None or ff < level_i):
            early += 1
        elif i in act:
            late += 1
        else:
            missed += 1
    fa = 1 if (ff is not None and (not eps or ff > eps[-1])) else 0
    return dict(episodes=len(eps), early=early, late=late, missed=missed, fa=fa)


def score_split(sessions, z, d, latch_s, extreme_or=False, threshold_b=AMBER_B):
    tot = dict(episodes=0, early=0, late=0, missed=0, fa=0)
    for norm in sessions.values():
        r = score(norm, z, d, latch_s, extreme_or=extreme_or, threshold_b=threshold_b)
        for k in tot:
            tot[k] += r[k]
    return tot


def classic_split(sessions, threshold_b=AMBER_B):
    """The OLD default (instantaneous 100/50 rule) scored the same way."""
    tot = dict(episodes=0, early=0, late=0, missed=0, fa=0)
    for norm in sessions.values():
        act, ff = set(), None
        for i in range(len(norm)):
            zr, dr = cw._rates(norm[:i + 1], w=5)
            warn_ = False
            if zr is not None:
                warn_ = warn_ or (zr >= 3 * 100 * MIB) or \
                    (zr >= 100 * MIB and dr is not None and dr >= 50 * MIB)
            if dr is not None and zr is None:
                warn_ = dr >= 3 * 50 * MIB
            if warn_:
                act.add(i)
                if ff is None:
                    ff = i
        level_i = next((i for i, s in enumerate(norm)
                        if s[1] is not None and s[1] >= threshold_b), None)
        eps = [i for i, _ in cw.ttft_episodes(norm)]
        for i in eps:
            if i in act and ff is not None and (level_i is None or ff < level_i):
                tot["early"] += 1
            elif i in act:
                tot["late"] += 1
            else:
                tot["missed"] += 1
        tot["episodes"] += len(eps)
        if ff is not None and (not eps or ff > eps[-1]):
            tot["fa"] += 1
    return tot


def main():
    train = load_sessions("flat_prefix")
    hold = load_sessions("flat_heavy")
    lines = []
    lines.append("sessions: train=%d hold=%d" % (len(train), len(hold)))

    lines.append("")
    lines.append("== OLD default (instantaneous 100/50) ==")
    for label, sessions in (("train", train), ("heldout", hold)):
        ta = classic_split(sessions, AMBER_B)
        tr = classic_split(sessions, RED_B)
        lines.append("  %-8s amber %s" % (label, json.dumps(ta, sort_keys=True)))
        lines.append("  %-8s red   %s" % (label, json.dumps(tr, sort_keys=True)))

    lines.append("")
    lines.append("== grid search on TRAIN only (combined, strict amber scoring) ==")
    results = []
    for z in (5, 10, 15, 20, 25, 30, 40, 50, 75):
        for d in (5, 10, 25, 50, 75, 100, 150, 200, 250):
            for latch in (60.0, 120.0, 180.0, 240.0, 300.0):
                for xo in (False, True):
                    t = score_split(train, z, d, latch, extreme_or=xo)
                    if t["fa"] == 0:
                        results.append((t["early"], -t["missed"], z, d, latch, xo, t))
    results.sort(reverse=True)
    seen = set()
    shown = 0
    for ea, nm, z, d, latch, xo, t in results:
        key = (z, d, latch, xo)
        if key in seen:
            continue
        seen.add(key)
        th = score_split(hold, z, d, latch, extreme_or=xo)
        th_red = score_split(hold, z, d, latch, extreme_or=xo, threshold_b=RED_B)
        tt_red = score_split(train, z, d, latch, extreme_or=xo, threshold_b=RED_B)
        lines.append("  z=%2d d=%3d latch=%5.0f xo=%d train=%s train_red=%s"
                     % (z, d, latch, xo, json.dumps(t, sort_keys=True),
                        json.dumps(tt_red, sort_keys=True)))
        lines.append("      heldout=%s heldout_red=%s" % (json.dumps(th, sort_keys=True),
                                                          json.dumps(th_red, sort_keys=True)))
        shown += 1
        if shown >= 15:
            break

    text = "\n".join(lines) + "\n"
    dest = os.path.join(ROOT, "eval_default.txt")
    n = 1
    while os.path.exists(dest):
        n += 1
        dest = os.path.join(ROOT, "eval_default_%d.txt" % n)
    with open(dest, "x") as f:
        f.write(text)
    print("wrote %s" % dest)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
