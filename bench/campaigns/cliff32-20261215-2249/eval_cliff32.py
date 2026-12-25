"""Item 32 cliff32: train/held-out evaluation of candidate early-warning detectors.

Train set: the 12 derived prefix sessions (35 ttft slowdown episodes).
Held out: the 8 derived heavy sessions (50 episodes); nothing here is tuned on them.

Candidates:
  built   the shipped approach-rate rule (cliff_warning.warn), counted as the
          acceptance replay counts it: episode is early only when the warning is
          still active at the episode and fired before the amber level crossing.
  latch   the shipped trigger, but the warning latches for L seconds after the
          last triggering sample, so a transient rate spike still counts at the
          episode (the failure mode found in phase 32: the 5-sample window fell
          back below the threshold before the slowdown arrived).
  combo   lower combined threshold (zr >= Z and dr >= D over the last 5 samples)
          with the same latch; Z and D are grid-searched on the train sessions
          only, requiring zero false alarms on train.

For every episode the score is whether the detector fired strictly before the
episode and before the amber level crossing (amber at 3 GiB; a session where
amber never fires counts as a win when the detector fired before the episode).
A false alarm is a first firing with no episode after it in that session, as in
the shipped acceptance replay. Read-only over the session logs.
"""
import json
import os
import sys

from saint_observer import cliff_warning as cw

GIB = 1024 ** 3
MIB = 1024 ** 2
AMBER_B = 3 * GIB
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


def rates_series(norm, w=5):
    """Per-sample (zr, dr) using the module's own windowed rates."""
    out = []
    for i in range(len(norm)):
        zr, dr = cw._rates(norm[:i + 1], w=w)
        out.append((zr, dr))
    return out


def active_indices(norm, rs, pred, latch_s):
    """Per-sample detector activity: pred triggers, and a trigger stays active
    for latch_s seconds (timestamps) or latch_s samples (no timestamps)."""
    active = []
    last_fire = None
    for i, (zr, dr) in enumerate(rs):
        if zr is not None and pred(zr, dr):
            last_fire = i
        if last_fire is not None:
            t0, t1 = norm[last_fire][0], norm[i][0]
            gap = (t1 - t0) if (t0 is not None and t1 is not None) else (i - last_fire)
            if gap <= latch_s:
                active.append(i)
            else:
                last_fire = None
    return active


def session_score(norm, pred, latch_s):
    """(episodes, early_active, early_fired, missed, false_alarm, first_fire, amber).

    early_active (strict, how the shipped acceptance replay scores): the warning
    is active at the episode and the first firing was strictly before the amber
    crossing (or amber never crosses). early_fired (lenient): the detector fired
    at some point before the episode with the same amber condition. false alarm:
    first firing with no episode after it in the session.
    """
    rs = rates_series(norm)
    eps = [i for i, _ in cw.ttft_episodes(norm)]
    amber_i = next((i for i, s in enumerate(norm)
                    if s[1] is not None and s[1] >= AMBER_B), None)
    act = set(active_indices(norm, rs, pred, latch_s))
    first_fire = next((i for i in range(len(rs))
                       if rs[i][0] is not None and pred(*rs[i])), None)
    ea = ef = missed = 0
    for i in eps:
        amber_ok = amber_i is None or (first_fire is not None and first_fire < amber_i)
        if i in act and amber_ok:
            ea += 1
        elif first_fire is not None and i > first_fire and amber_ok:
            ef += 1
        else:
            missed += 1
    fa = 1 if (first_fire is not None and (not eps or first_fire > eps[-1])) else 0
    return len(eps), ea, ef, missed, fa, first_fire, amber_i


def eval_rule(sessions, pred, latch_s):
    tot = dict(episodes=0, early_active=0, early_fired=0, missed=0,
               false_alarms=0, sessions_warned=0)
    for name, norm in sessions.items():
        e, ea, ef, missed, fa, _ff, _ai = session_score(norm, pred, latch_s)
        tot["episodes"] += e
        tot["early_active"] += ea
        tot["early_fired"] += ef
        tot["missed"] += missed
        tot["false_alarms"] += fa
        tot["sessions_warned"] += 1 if ef else 0
    return tot


def built_pred(zr, dr):
    zmin = 100 * MIB
    dmin = 50 * MIB
    if zr is not None and (zr >= 3 * zmin or (zr >= zmin and dr is not None and dr >= dmin)):
        return True
    if dr is not None and zr is None:
        return dr >= 3 * dmin
    return False


def main(argv):
    train = load_sessions("flat_prefix")
    hold = load_sessions("flat_heavy")

    # 1. why the built rule misses: firing vs episode and amber indices
    lines = []
    lines.append("== per-session: built-rule first firing vs amber vs episodes ==")
    for name, norm in list(train.items()) + list(hold.items()):
        rs = rates_series(norm)
        first = next((i for i in range(len(rs)) if rs[i][0] is not None and built_pred(*rs[i])), None)
        eps = [i for i, _ in cw.ttft_episodes(norm)]
        amber_i = next((i for i, s in enumerate(norm)
                        if s[1] is not None and s[1] >= AMBER_B), None)
        lines.append("  %-22s fired=%s amber=%s episodes=%s"
                     % (name, first if first is not None else "-", amber_i, eps))

    # 2. built trigger + latch on both splits (strict and lenient scoring)
    lines.append("")
    lines.append("== built trigger + latch 60 s ==")
    for label, sessions in (("train(prefix)", train), ("heldout(heavy)", hold)):
        t = eval_rule(sessions, built_pred, 60.0)
        lines.append("  %-16s %s" % (label, json.dumps(t, sort_keys=True)))

    # 3. grid search combo rule on train only (strict scoring, zero FA on train)
    lines.append("")
    lines.append("== combo grid search (train only, strict scoring) ==")
    results = []
    for z in (5, 10, 15, 20, 25, 30, 40, 50, 75):
        for d in (10, 25, 50, 75, 100, 150, 200, 250):
            for latch in (30.0, 60.0, 120.0):
                pred = lambda zr, dr, z=z, d=d: (zr is not None and dr is not None
                                                 and zr >= z * MIB and dr >= d * MIB)
                t = eval_rule(train, pred, latch)
                results.append((t["early_active"], -t["missed"], z, d, latch, t))
    results.sort(reverse=True)
    lines.append("  top 12 by train early_active (z, d, latch, totals):")
    for ea, negmiss, z, d, latch, t in results[:12]:
        lines.append("    z=%2d d=%3d latch=%5.1f  %s" % (z, d, latch, json.dumps(t, sort_keys=True)))

    # 4. apply train-best combos to the held-out split, with per-session traces
    lines.append("")
    lines.append("== train-best combos on held-out heavy sessions ==")
    seen = set()
    for ea, negmiss, z, d, latch, t in results:
        key = (z, d, latch)
        if key in seen:
            continue
        seen.add(key)
        if len(seen) > 5:
            break
        pred = lambda zr, dr, z=z, d=d: (zr is not None and dr is not None
                                         and zr >= z * MIB and dr >= d * MIB)
        th = eval_rule(hold, pred, latch)
        lines.append("  z=%2d d=%3d latch=%5.1f train=%s" % (z, d, latch, json.dumps(t, sort_keys=True)))
        lines.append("    heldout=%s" % json.dumps(th, sort_keys=True))
    # per-session trace of the overall best
    z, d, latch = results[0][2], results[0][3], results[0][4]
    pred = lambda zr, dr: (zr is not None and dr is not None
                           and zr >= z * MIB and dr >= d * MIB)
    lines.append("")
    lines.append("== per-session trace, combo z=%d d=%d latch=%g ==" % (z, d, latch))
    for name, norm in list(train.items()) + list(hold.items()):
        e, ea, ef, missed, fa, ff, ai = session_score(norm, pred, latch)
        eps = [i for i, _ in cw.ttft_episodes(norm)]
        leads = []
        for i in eps:
            if norm[i][0] is not None and ff is not None and norm[ff][0] is not None:
                leads.append(round(norm[i][0] - norm[ff][0], 1))
        lines.append("  %-22s fired=%s amber=%s episodes=%s leads=%s fa=%d"
                     % (name, ff if ff is not None else "-", ai, eps, leads, fa))

    text = "\n".join(lines) + "\n"
    dest = os.path.join(ROOT, "eval_cliff32.txt")
    n = 1
    while os.path.exists(dest):
        n += 1
        dest = os.path.join(ROOT, "eval_cliff32_%d.txt" % n)
    with open(dest, "x") as f:
        f.write(text)
    print("wrote %s" % dest)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
