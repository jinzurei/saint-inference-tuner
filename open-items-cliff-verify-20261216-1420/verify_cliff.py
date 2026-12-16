"""Independent item-32 cliff verification for OPEN-ITEMS-20261216-1420 (audit branch).

Read-only over the original Dec 5 2026 crexp logs. Three parts:

1. Reproduce the latest-replay counts with the module's own replay_latched(),
   parameterized at the kimi-cliff-kind-20261216-0843 default rule
   (zram fill >= 10 MiB/s AND page-cache drain >= 5 MiB/s over the last 5
   samples, 300 s latch), per session, at both level thresholds (amber 3 GiB,
   red 6 GiB). This branch's shipped detector is NOT changed; replay_latched
   takes the parameters.

2. Identify the union of missed episodes across both thresholds.

3. Independent pre-episode signal search over the ORIGINAL records: for every
   numeric host_before counter and the host_after[i-1] -> host_before[i] gap,
   windowed rates (2, 3, 5 samples) and absolute levels strictly BEFORE each
   missed episode, swept thresholds, reporting (a) the maximum number of
   misses coverable with zero false alarms on normal samples, and (b) how many
   normal samples fire at any threshold that covers all misses.

A "real signal" per the audit rule must be known strictly before the episode
starts. Request-level fields of the episode's own record are zero-lead by
construction (t is the request start; every record's own fields exist only at
its own t), so only earlier samples are searched here.

Usage: python verify_cliff.py CREXP_DIR FLAT_PREFIX_DIR FLAT_HEAVY_DIR OUT.txt
"""
import json
import sys

MIB = 1024 ** 2
GIB = 1024 ** 3
ZRAM_RATE_MIN = 10 * MIB
DRAIN_RATE_MIN = 5 * MIB
W = 5
LATCH_S = 300.0
AMBER_B = 3 * GIB
RED_B = 6 * GIB

sys.path.insert(0, "src")
from saint_observer import cliff_warning as cw  # noqa: E402

COUNTERS = [
    "zram_memused_B", "zram_compr_B", "zram_orig_B", "Cached_kB",
    "MemAvailable_kB", "AnonPages_kB", "SwapFree_kB", "SwapTotal_kB",
    "pgmajfault", "pswpin", "pswpout", "srv_RssAnon", "srv_RssFile",
    "srv_VmRSS", "srv_VmSwap", "srv_majflt",
]


def load_sessions(path):
    """Original records grouped by label, in file order."""
    sessions = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            sessions.setdefault(rec.get("label"), []).append(rec)
    return sessions


def replay_all(flat_dir):
    """Per-session latched replay at both thresholds. Returns (stats, misses)."""
    import glob
    stats = {}
    misses = {}
    for path in sorted(glob.glob(flat_dir + "/*.jsonl")):
        label = path.rsplit("/", 1)[1][:-6]
        if label.startswith("_"):
            continue
        samples = cw.parse_log(path)
        row = {}
        for name, thr in (("amber", AMBER_B), ("red", RED_B)):
            res = cw.replay_latched(samples, w=W, zram_rate_min=ZRAM_RATE_MIN,
                                    drain_rate_min=DRAIN_RATE_MIN, latch_s=LATCH_S,
                                    threshold_b=thr)
            row[name] = res
        stats[label] = row
        # episode indices
        norm = cw.normalize(samples)
        eps = [i for (i, _r) in cw.ttft_episodes(norm)]
        det = cw.LatchedCliffWarn(zram_rate_min=ZRAM_RATE_MIN, drain_rate_min=DRAIN_RATE_MIN,
                                  w=W, latch_s=LATCH_S)
        active = set()
        first_fire = None
        for i, s in enumerate(norm):
            r = det.update(s)
            if first_fire is None and cw._combined_pred(r["zram_rate_bps"], r["drain_rate_bps"],
                                                       ZRAM_RATE_MIN, DRAIN_RATE_MIN):
                first_fire = i
            if r["warn"]:
                active.add(i)
        for name, thr in (("amber", AMBER_B), ("red", RED_B)):
            level_i = next((i for i, s in enumerate(norm)
                            if s[1] is not None and s[1] >= thr), None)
            for i in eps:
                early = (i in active and first_fire is not None
                         and (level_i is None or first_fire < level_i))
                late = i in active and not early
                if not (early or late):
                    misses.setdefault((label, i), set()).add(name)
    return stats, misses


def rates_at(recs, counter, w, gap=False):
    """Series of (index, rate) for windowed rates ending at each index.

    gap=True uses host_after[i-1] -> host_before[i] across the boundary.
    Rate is None where the window or timestamps are unusable.
    """
    vals = []
    for i, rec in enumerate(recs):
        if gap:
            if i == 0:
                vals.append((i, None))
                continue
            a = (recs[i - 1].get("host_after") or {}).get(counter)
            b = (rec.get("host_before") or {}).get(counter)
            ta = recs[i - 1].get("t")
            tb = rec.get("t")
        else:
            j = i - w + 1
            if j < 0:
                vals.append((i, None))
                continue
            a = (recs[j].get("host_before") or {}).get(counter)
            b = (rec.get("host_before") or {}).get(counter)
            ta = recs[j].get("t")
            tb = rec.get("t")
        try:
            if a is None or b is None or tb is None or ta is None or tb <= ta:
                vals.append((i, None))
            else:
                vals.append((i, (float(b) - float(a)) / (float(tb) - float(ta))))
        except (TypeError, ValueError):
            vals.append((i, None))
    return vals


def levels_at(recs, counter):
    return [(i, (rec.get("host_before") or {}).get(counter)) for i, rec in enumerate(recs)]


def scan(sessions, misses):
    """For each counter/transform, sweep thresholds: max misses coverable with
    zero false alarms, and normal-sample fires at full coverage.

    A sample position (label, j) is 'normal' when it is strictly before some
    episode in its session but is not itself within the coverage set needed...
    simpler and stricter: any position in any session that is not strictly
    before one of the 34 missed episodes in the SAME session counts as normal
    if a fire there would precede any non-missed episode or no episode at all.
    We count a false alarm as any fire at a normal position that precedes the
    session's first episode-or-miss... To stay comparable with the prior
    investigations ('best threshold covering all misses flags 191-736 normal
    samples'), a false alarm is a fire at any sample that does NOT strictly
    precede one of the 34 missed episodes.
    """
    miss_by_label = {}
    for (label, i) in misses:
        miss_by_label.setdefault(label, set()).add(i)
    out_lines = []
    for counter in COUNTERS:
        for kind in ("rate2", "rate3", "rate5", "gap_rate", "level"):
            if kind == "rate2":
                series = {lb: rates_at(rs, counter, 2) for lb, rs in sessions.items()}
            elif kind == "rate3":
                series = {lb: rates_at(rs, counter, 3) for lb, rs in sessions.items()}
            elif kind == "rate5":
                series = {lb: rates_at(rs, counter, 5) for lb, rs in sessions.items()}
            elif kind == "gap_rate":
                series = {lb: rates_at(rs, counter, 2, gap=True) for lb, rs in sessions.items()}
            else:
                series = {lb: levels_at(rs, counter) for lb, rs in sessions.items()}
            # all observed values
            vals = sorted({v for s in series.values() for (_i, v) in s if v is not None})
            if not vals:
                continue
            # pre-miss maxima: for each miss, best (max) value strictly before it
            pre_max = {}
            for (label, epi) in misses:
                cand = [v for (i, v) in series[label] if v is not None and i < epi]
                pre_max[(label, epi)] = max(cand) if cand else None
            none_pre = [k for k, v in pre_max.items() if v is None]
            # threshold candidates: every observed value
            best_cover0fa = (0, None)
            full_cover_fa = None
            for t in vals:
                cover = sum(1 for k, m in pre_max.items() if m is not None and m >= t)
                fa = 0
                for lb, s in series.items():
                    miss_idx = miss_by_label.get(lb, set())
                    for (i, v) in s:
                        if v is not None and v >= t:
                            precedes_miss = any(i < e for e in miss_idx)
                            if not precedes_miss:
                                fa += 1
                if cover == len(misses):
                    full_cover_fa = fa if full_cover_fa is None else min(full_cover_fa, fa)
                if fa == 0 and cover > best_cover0fa[0]:
                    best_cover0fa = (cover, t)
            line = ("%s %-9s misses_with_no_prior_value=%d best_cover_0fa=%d/%d best_0fa_thresh=%s "
                    "normal_fires_at_full_coverage=%s"
                    % (counter, kind, len(none_pre), best_cover0fa[0], len(misses),
                       "%g" % best_cover0fa[1] if best_cover0fa[1] is not None else "-",
                       full_cover_fa if full_cover_fa is not None else "never"))
            out_lines.append(line)
    return out_lines


def main(argv):
    crexp, flat_p, flat_h, out_path = argv[1], argv[2], argv[3], argv[4]
    sessions = {}
    for name in ("prefix", "heavy"):
        for lb, rs in load_sessions(crexp + "/runs_%s.jsonl" % name).items():
            sessions[lb] = rs

    stats_p, misses_p = replay_all(flat_p)
    stats_h, misses_h = replay_all(flat_h)
    stats = {**stats_p, **stats_h}
    misses = {**{k: set(v) for k, v in misses_p.items()},
              **{k: set(v) for k, v in misses_h.items()}}
    for k in misses:
        misses[k] |= misses_p.get(k, set()) | misses_h.get(k, set())

    lines = []
    lines.append("== part 1: parameterized latched replay (z>=10MiB/s AND drain>=5MiB/s, w=5, latch=300s) ==")
    for name in ("amber", "red"):
        tot = {"episodes": 0, "early": 0, "late": 0, "missed": 0, "false_alarms": 0}
        for lb in sorted(stats):
            r = stats[lb][name]
            for k in tot:
                tot[k] += r[k]
        lines.append("%s(3 GiB): %s" % (name if name == "amber" else name, tot) if name == "amber"
                     else "%s(6 GiB): %s" % (name, tot))
    n_union = len(misses)
    lines.append("union of missed (session, episode_index) across both thresholds: %d" % n_union)
    lines.append("")
    lines.append("== part 3: pre-episode signal scan over original host_before counters ==")
    lines.extend(scan(sessions, misses))
    text = "\n".join(lines) + "\n"
    with open(out_path, "x") as f:
        f.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
