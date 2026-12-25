"""Update 2 item 32 cliff early warning: causality check of the recorded
request fields kind / cache_n / prompt_n / label as detector inputs.

Question (CLIFF-KIND-20261216-0843): are those fields known BEFORE the
episode they end up labeling, so a detector could warn before the miss?
A warning must be strictly before the slowdown and must not count the
episode itself as the warning.

Read-only over the original records:
  /home/jin/models/qwen4/saint-stage-2026-12-05/crexp/runs_prefix.jsonl
  /home/jin/models/qwen4/saint-stage-2026-12-05/crexp/runs_heavy.jsonl

Checks:
  1. timestamp semantics: t = request start; next request starts when the
     previous one completes (gap == wall_s), so a request's own fields are
     knowable only at the moment its slowdown begins (zero lead).
  2. field availability: the episode request's fields are recorded with the
     completed request; the same values appear on non-episode requests, so
     the fields do not identify the episode at request start.
  3. replay of a request-field rule under BOTH scorings:
       coincident  warning allowed at the episode request's own start
                   (what the fields could claim; zero lead, rejected)
       strict      warning index must be strictly before the episode index
                   (the acceptance rule in the task brief)
  4. schedule prediction as the only strictly-early variant: count-based
     probe anticipation in the heavy sessions, to show it is protocol
     memorization and still misses the first episode of each session.
Output: kind_timing.txt (exclusive create).
"""
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))

from saint_observer import cliff_warning as cw  # noqa: E402

GIB = 1024 ** 3
AMBER_B = 3 * GIB
CREXP = "/home/jin/models/qwen4/saint-stage-2026-12-05/crexp"
ROOT = os.path.dirname(os.path.abspath(__file__))


def load_runs(name):
    sessions = defaultdict(list)
    with open(os.path.join(CREXP, name), "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            sessions[rec["label"]].append(rec)
    for label in sessions:
        sessions[label].sort(key=lambda r: r["t"])
    return sessions


def flat(rec):
    return {"ts": rec["t"],
            "zram_used_bytes": rec["host_before"]["zram_memused_B"],
            "page_cache_bytes": rec["host_before"]["Cached_kB"] * 1024,
            "ttft_s": rec["ttft_s"]}


def amber_missed(recs):
    """Missed episode ordinals under the shipped default (amber 3 GiB), same
    rule as cliff-raw-20261216-0826/replay_raw.py and probe_search.py."""
    norm = cw.normalize([flat(r) for r in recs])
    det = cw.CliffWarn()
    fires = [i for i, s in enumerate(norm) if det.update(s)["triggered"]]
    ff = fires[0] if fires else None
    amber_i = next((i for i, s in enumerate(norm) if s[1] is not None and s[1] >= AMBER_B), None)
    out = []
    for e, _ratio in cw.ttft_episodes(norm):
        prev = [f for f in fires if f <= e]
        age = norm[e][0] - norm[prev[-1]][0] if prev else None
        in_latch = bool(prev) and age <= 300.0
        early = in_latch and (amber_i is None or ff < amber_i)
        if not early and not in_latch:
            out.append(e)
    return out, norm


def main():
    sessions = load_runs("runs_prefix.jsonl")
    sessions.update(load_runs("runs_heavy.jsonl"))
    missed = {}
    norm_by = {}
    episodes = {}
    for lab, recs in sessions.items():
        missed[lab], norm_by[lab] = amber_missed(recs)
        episodes[lab] = [i for i, _ in cw.ttft_episodes(norm_by[lab])]

    lines = []

    # ---- 1. timestamp semantics -------------------------------------------------
    lines.append("== 1. Recorded timestamp semantics ==")
    tot = bad = 0
    worst = 0.0
    for lab, recs in sessions.items():
        for i in range(len(recs) - 1):
            tot += 1
            d = abs((recs[i + 1]["t"] - recs[i]["t"]) - recs[i]["wall_s"])
            worst = max(worst, d)
            if d > 0.5:
                bad += 1
    lines.append("  t is the request START: %d/%d inter-request gaps equal the"
                 " previous request's wall_s within 0.5 s (worst %.4f s)."
                 % (tot - bad, tot, worst))
    lines.append("  => a request's own fields exist only at its own start t_i,")
    lines.append("     exactly when its slowdown begins; there is no earlier")
    lines.append("     sample at which they are knowable (requests are back-to-back).")

    # ---- 2. do the fields identify the episode? --------------------------------
    lines.append("")
    lines.append("== 2. Field values at episodes vs non-episodes (all 824 records) ==")
    ep_set = {(lab, i) for lab in sessions for i in episodes[lab]}
    miss_set = {(lab, i) for lab in sessions for i in missed[lab]}

    def shape(r):
        return (r["kind"], r["cache_n"], r["prompt_n"])

    same_shape_elsewhere = 0
    detail = []
    for lab in sorted(miss_set):
        pass
    for lab in sorted(missed):
        for e in missed[lab]:
            r = sessions[lab][e]
            hits = []
            for lab2, recs in sessions.items():
                for j, r2 in enumerate(recs):
                    if shape(r2) == shape(r) and not (lab2 == lab and j == e):
                        hits.append("%s@%d%s" % (lab2, j, "(ep)" if (lab2, j) in ep_set else ""))
            same_shape_elsewhere += 1 if hits else 0
            detail.append("  %-18s @%-3d kind=%-14s pn=%-6s cn=%-6s same-shape records: %s"
                          % (lab, e, r["kind"], r["prompt_n"], r["cache_n"],
                             ", ".join(hits[:6]) + (" ..." if len(hits) > 6 else "")))
    lines.append("  missed episodes whose exact (kind, cache_n, prompt_n) shape also")
    lines.append("    occurs on at least one other record: %d of %d"
                 % (same_shape_elsewhere, len(miss_set)))
    lines.append("  per-missed-episode shapes (episode records marked (ep)):")
    lines.extend(detail)

    # big-uncached-prompt rule coverage over all records
    def rule_big_uncached(r):
        return r["cache_n"] == 0 and r["prompt_n"] >= 4000

    fires = [(lab, i) for lab, recs in sessions.items()
             for i, r in enumerate(recs) if rule_big_uncached(r)]
    fire_ep = [f for f in fires if f in ep_set]
    fire_non = [f for f in fires if f not in ep_set]
    lines.append("")
    lines.append("  rule 'cache_n==0 and prompt_n>=4000' fired on %d records:" % len(fires))
    lines.append("    episode records: %d (of %d episodes total)" % (len(fire_ep), len(ep_set)))
    lines.append("    non-episode records: %d (incl. every session's first request,"
                 " which cannot be an episode)" % len(fire_non))
    trailing = [f for f in fires if all(f == (lab, i) and i > max(episodes[lab] or [-1])
                                        for lab, i in [f])]
    lines.append("    fires after the last episode of their session (false alarms by")
    lines.append("      the replay definition): %d" % len(trailing))

    # ---- 3. replay of the request-field rule under both scorings ---------------
    lines.append("")
    lines.append("== 3. What the fields could claim, scored two ways (amber 3 GiB) ==")
    # coincident: warning at the episode request's own start counts as 'early'
    # strict:     the task rule -- the warning must be strictly BEFORE the episode
    coinc_early = strict_early = 0
    tot_eps = 0
    prior_fire_kind = defaultdict(int)
    per_sess = []
    for lab in sorted(sessions):
        recs = sessions[lab]
        act = [i for i, r in enumerate(recs) if rule_big_uncached(r)]
        act_set = set(act)
        c_e = s_e = 0
        for e, _r in cw.ttft_episodes(norm_by[lab]):
            tot_eps += 1
            if e in act_set:
                c_e += 1          # coincident claim: active AT the episode
                prior = [a for a in act if a < e]
                if prior:
                    s_e += 1
                    prior_fire_kind[recs[prior[0]]["kind"]] += 1
        coinc_early += c_e
        strict_early += s_e
        if episodes[lab]:
            per_sess.append("  %-18s episodes=%-3d coincident=%-3d strict-early=%-3d"
                            % (lab, len(episodes[lab]), c_e, s_e))
    lines.append("  default host-signal detector (unchanged): early=42 late=4 missed=34"
                 " false_alarms=0 (fresh replay, amber 3 GiB)")
    lines.append("  request-field rule 'cache_n==0 and prompt_n>=4000':")
    lines.append("    coincident scoring (warning at the episode's own start counts):")
    lines.append("      early=%d of %d episodes, not covered=%d -- every such warning has"
                 % (coinc_early, tot_eps, tot_eps - coinc_early))
    lines.append("      ZERO lead time: it fires at t_i, when the slowdown begins.")
    lines.append("    strict scoring (a fire strictly before the episode index):")
    lines.append("      early=%d -- every one of those prior fires is the session's own"
                 % strict_early)
    lines.append("      scripted earlier uncached request (earliest prior fire by kind:")
    lines.append("      %s), not a prediction of this episode; %d episodes have no"
                 % (dict(prior_fire_kind), tot_eps - strict_early))
    lines.append("      strictly-prior fire at all.")
    lines.extend(per_sess)

    # ---- 4. the only strictly-early variant: schedule memorization --------------
    lines.append("")
    lines.append("== 4. Strictly-early variant: anticipate the probe by its schedule ==")
    lines.append("  In heavy sessions a P_probe (pn=13238, cn=0) arrives every 9 requests.")
    lines.append("  A detector that learned that cadence could warn before @18..@72 after")
    lines.append("  seeing the first probes, but:")
    for lab in sorted(sessions):
        recs = sessions[lab]
        probes = [i for i, r in enumerate(recs) if r["kind"] == "P_probe"]
        if probes:
            gaps = [probes[k + 1] - probes[k] for k in range(len(probes) - 1)]
            first = probes[0]
            lines.append("  %-18s probes=%s gaps=%s first_probe=@%d (unpredictable from"
                         " prior samples in the session)" % (lab, probes, gaps, first))
    lines.append("  - the first probe of each session has no in-session precedent; the")
    lines.append("    rule cannot warn before it, so 2 of the 16 heavy misses stay missed")
    lines.append("    no matter the cadence logic;")
    lines.append("  - predicting probe N from probes <N is memorizing the benchmark")
    lines.append("    script (and 'label' is the benchmark's own session name): it fires")
    lines.append("    on the schedule regardless of machine state, i.e. protocol, not a")
    lines.append("    machine signal.")

    # ---- verdict -----------------------------------------------------------------
    lines.append("")
    lines.append("== Verdict ==")
    lines.append("  kind/cache_n/prompt_n/label are recorded per completed request and")
    lines.append("  are known at the START of the episode request -- but that start IS")
    lines.append("  the slowdown onset (requests are back-to-back), and the same field")
    lines.append("  shapes occur on non-episode records. Using them can only label the")
    lines.append("  episode as it happens; it cannot warn before the miss without")
    lines.append("  counting the episode itself (or memorizing the benchmark schedule).")
    lines.append("  Per the task rule: the detector is NOT changed. Misses stay 34.")
    lines.append("  The cliff warning is not 'done' while these 34 misses remain; the")
    lines.append("  recorded fields provide no pre-episode signal to close them.")

    out_path = os.path.join(ROOT, "kind_timing.txt")
    n = 1
    while os.path.exists(out_path):
        n += 1
        out_path = os.path.join(ROOT, "kind_timing_%d.txt" % n)
    with open(out_path, "x") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote %s" % out_path)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
