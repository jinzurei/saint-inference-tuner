"""Update 2 item 32 cliff early warning: precursor search over the ORIGINAL
Dec 5 2026 crexp records and server logs.

The flattened replay (cliff-raw-20261216-0826) already showed no host_before
counter rate or level precedes the 34 missed episodes. This script checks the
fields the flattening dropped or the replay never used, all read in place:

  from runs_prefix.jsonl / runs_heavy.jsonl (read-only):
    - host_after (every counter, windows and gap rates)
    - request-level tg_tps, pp_tps, wall_s, prompt_ms at the 1-2 samples
      before each episode (a warning must come BEFORE the episode)
    - err non-null occurrences
    - kind / prompt_n / cache_n protocol shape around episodes
  from logs/server_*.log (read-only):
    - every non-timing line type (the only recorded event lines are
      "making room for prompt cache entry" evictions)
    - attribution of each eviction line to a request ordinal, and whether
      any eviction is attributed strictly before a missed episode

Nothing is written to the source logs. Output: probe_search.txt (exclusive).
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))

from saint_observer import cliff_warning as cw  # noqa: E402

GIB = 1024 ** 3
MIB = 1024 ** 2
AMBER_B = 3 * GIB
CREXP = "/home/jin/models/qwen4/saint-stage-2026-12-05/crexp"
ROOT = os.path.dirname(os.path.abspath(__file__))


def load_runs(name):
    sessions = {}
    with open(os.path.join(CREXP, name), "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            sessions.setdefault(rec["label"], []).append(rec)
    for label in sessions:
        sessions[label].sort(key=lambda r: r["t"])
    return sessions


def flat(rec):
    return {"ts": rec["t"],
            "zram_used_bytes": rec["host_before"]["zram_memused_B"],
            "page_cache_bytes": rec["host_before"]["Cached_kB"] * 1024,
            "ttft_s": rec["ttft_s"]}


def classify_missed(recs):
    """Amber-3GiB miss ordinals for one session, same rule as replay_raw.py."""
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
    missed = {lab: classify_missed(recs)[0] for lab, recs in sessions.items()}
    n_miss = sum(len(v) for v in missed.values())
    lines = []

    lines.append("== Missed episodes (amber 3 GiB) from the ORIGINAL records ==")
    for lab in sorted(missed):
        if missed[lab]:
            lines.append("  %-18s %s" % (lab, missed[lab]))
    lines.append("  total missed: %d" % n_miss)

    # ---- A. request-level perf fields of the PREVIOUS samples ----------------
    lines.append("")
    lines.append("== A. Previous-sample request fields (must be strictly before the episode) ==")
    fields = ("tg_tps", "pp_tps", "wall_s", "prompt_ms")
    # positions: (lag behind episode). Collect pre-miss values and every other value.
    for lag in (1, 2):
        for fld in fields:
            pre, other = [], []
            for lab, recs in sessions.items():
                for e in missed[lab]:
                    i = e - lag
                    if i >= 0 and recs[i].get(fld) is not None:
                        pre.append(recs[i][fld])
                for i, r in enumerate(recs):
                    if any(i == e - lag for e in missed[lab]):
                        continue
                    if r.get(fld) is not None:
                        other.append(r[fld])
            if not pre:
                continue
            # best two-sided split: does any threshold flag all pre values while
            # flagging few/none of the others? report closest achievable split.
            best = None
            for cand in sorted(set(pre)):
                # try both directions explicitly
                for direction in ("le", "ge"):
                    cnt = sum(1 for o in other if (o <= cand) if direction == "le")
                    cnt = sum(1 for o in other if ((o <= cand) if direction == "le" else (o >= cand)))
                    if all((p <= cand) if direction == "le" else (p >= cand) for p in pre):
                        if best is None or cnt < best[0]:
                            best = (cnt, direction, cand)
            lines.append("  lag=%d %-9s pre_miss=[%.6g, %.6g]  others=[%.6g, %.6g]  best_full_coverage_split=%s"
                         % (lag, fld, min(pre), max(pre), min(other), max(other),
                            best if best else "none (no threshold covers all misses)"))
    # same-session baseline-normalized tg drop at lag 1
    lines.append("  -- tg_tps at lag 1 relative to session median:")
    pre_r, other_r = [], []
    for lab, recs in sessions.items():
        tgs = [r["tg_tps"] for r in recs if r.get("tg_tps")]
        med = sorted(tgs)[len(tgs) // 2]
        for e in missed[lab]:
            if e - 1 >= 0 and recs[e - 1].get("tg_tps"):
                pre_r.append(recs[e - 1]["tg_tps"] / med)
        for i, r in enumerate(recs):
            if any(i == e - 1 for e in missed[lab]):
                continue
            if r.get("tg_tps"):
                other_r.append(r["tg_tps"] / med)
    lines.append("    pre_miss ratio=[%.3f, %.3f]  others ratio=[%.3f, %.3f]"
                 % (min(pre_r), max(pre_r), min(other_r), max(other_r)))

    # ---- B. err ---------------------------------------------------------------
    lines.append("")
    lines.append("== B. err field ==")
    errs = [(lab, i, r["err"]) for lab, recs in sessions.items()
            for i, r in enumerate(recs) if r.get("err") not in (None, "")]
    lines.append("  non-null err records: %d" % len(errs))
    for lab, i, e in errs[:20]:
        lines.append("    %s @%d %r" % (lab, i, e))

    # ---- C. host_after counters ------------------------------------------------
    lines.append("")
    lines.append("== C. host_after counter rates (windows ending BEFORE the episode) ==")
    keys = list(next(iter(next(iter(sessions.values()))))["host_after"].keys())
    for w in (2, 3, 5):
        lines.append("  window = %d samples over the host_after series, last sample at e-%d"
                     % (w, w - 1))
        for k in keys:
            pre, other = [], []
            for lab, recs in sessions.items():
                series = [(r["t"], r["host_after"][k]) for r in recs]
                for i in range(w - 1, len(series)):
                    t0, t1 = series[i - w + 1][0], series[i][0]
                    v0, v1 = series[i - w + 1][1], series[i][1]
                    if t1 <= t0:
                        continue
                    rate = (v1 - v0) / (t1 - t0)
                    if i + 1 in missed[lab]:
                        pre.append(rate)   # window ends at i, episode at i+1: strictly before
                    else:
                        other.append(rate)
            pos_pre = sorted((r for r in pre if r > 0), reverse=True)
            lines.append("    %-15s pos_pre_max=%10.1f KiB/s  other_p95=%10.1f KiB/s  other_max=%10.1f KiB/s"
                         % (k, pos_pre[0] / 1024.0 if pos_pre else 0.0,
                            sorted(other)[int(len(other) * 0.95)] / 1024.0, max(other) / 1024.0))
    lines.append("  -- host_after[e-1] -> host_before[e] gap at missed episodes vs others:")
    for k in keys:
        pre, other = [], []
        for lab, recs in sessions.items():
            for e in missed[lab]:
                if e >= 1:
                    t0, t1 = recs[e - 1]["t"], recs[e]["t"]
                    v0 = recs[e - 1]["host_after"][k]
                    v1 = recs[e]["host_before"][k]
                    if t1 > t0:
                        pre.append((v1 - v0) / (t1 - t0))
            for i in range(1, len(recs)):
                if i in missed[lab]:
                    continue
                t0, t1 = recs[i - 1]["t"], recs[i]["t"]
                v0 = recs[i - 1]["host_after"][k]
                v1 = recs[i]["host_before"][k]
                if t1 > t0:
                    other.append((v1 - v0) / (t1 - t0))
        pos_pre = sorted((r for r in pre if r > 0), reverse=True)
        lines.append("    %-15s pos_pre_max=%10.1f KiB/s  other_max=%10.1f KiB/s"
                     % (k, pos_pre[0] / 1024.0 if pos_pre else 0.0, max(other) / 1024.0))

    # ---- D. protocol shape ------------------------------------------------------
    lines.append("")
    lines.append("== D. kind / prompt_n / cache_n around episodes (protocol shape) ==")
    for lab in sorted(sessions):
        recs = sessions[lab]
        ms = missed[lab]
        if not ms:
            continue
        shapes = []
        for e in ms:
            prev = recs[e - 1]["kind"] if e >= 1 else "-"
            shapes.append("%s->%s(pn=%s,cn=%s)" % (prev, recs[e]["kind"],
                                                   recs[e]["prompt_n"], recs[e]["cache_n"]))
        lines.append("  %-18s %s" % (lab, shapes))
    lines.append("  (probe requests carry ~13k tokens with cache_n=0 by arm design;"
                 " the preceding turn is an ordinary fast turn)")

    # ---- E. server logs ---------------------------------------------------------
    lines.append("")
    lines.append("== E. server logs: recorded events before the missed episodes ==")
    launch_re = re.compile(r"launch_slot_")
    evict_re = re.compile(r"making room for prompt cache entry, removing oldest entry \(size = ([0-9.]+) MiB\)")
    timing_re = re.compile(r"print_timing: id\s+\d+ \| task\s+(\d+) \|")
    any_cr0_evict = 0
    for lab in sorted(sessions):
        path = os.path.join(CREXP, "logs", "server_%s.log" % lab)
        with open(path, "r") as f:
            log_lines = f.readlines()
        ms = missed[lab]
        if not ms:
            continue
        first_miss = min(ms)
        req_ordinal = -1  # ordinal of the request being processed
        evict_by_ord = {}
        events_before = []
        for ln, text in enumerate(log_lines):
            if launch_re.search(text):
                req_ordinal += 1
            m = evict_re.search(text)
            if m:
                evict_by_ord.setdefault(req_ordinal, []).append(float(m.group(1)))
            if req_ordinal < first_miss and req_ordinal >= 0 and not timing_re.search(text) \
                    and not launch_re.search(text) and not evict_re.search(text):
                if any(x in text for x in (" W ", " E ")) and "making room" not in text:
                    events_before.append((ln, req_ordinal, text.strip()[:100]))
        evict_pre = {o: v for o, v in evict_by_ord.items() if o < first_miss}
        pre_count = sum(1 for e in ms if any(o < e for o in evict_by_ord))
        lines.append("  %-18s first_miss=@%d  evictions_total=%d  evictions_before_first_miss=%s"
                     "  misses_with_any_preceding_eviction=%d/%d"
                     % (lab, first_miss, sum(len(v) for v in evict_by_ord.values()),
                        json.dumps(evict_pre) if evict_pre else "none",
                        pre_count, len(ms)))
        for ln, o, t in events_before[:6]:
            lines.append("      line %d (req@%d): %s" % (ln, o, t))
        if lab.endswith("_cr0") and evict_by_ord:
            any_cr0_evict += 1
    lines.append("  cr0 sessions with any eviction line at all: %d (of the 5 cr0 sessions with misses)"
                 % any_cr0_evict)

    out_path = os.path.join(ROOT, "probe_search_run2.txt")
    with open(out_path, "x") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote %s" % out_path)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
