"""Turn live observer JSONL into a sanitized regime-day CSV for figures/regime-day.png.

  python3 figures/extract_regime_day.py --observer-dir DIR [--observer-dir DIR ...] --list
      show every recorded day with its coverage and whether it can be a candidate
  python3 figures/extract_regime_day.py --observer-dir DIR --day YYYY-MM-DD --out figures/data/regime-day.csv
      write the CSV for one candidate day (and a .coverage.json sidecar next to it)
  add --smoke to write a SMOKE output for a day that is not a candidate (the file names get a SMOKE- prefix)

Standard library only. The observer files are only read, never written.

Rules
-----
- One row per segment of the local-time day, from 00:00 to 24:00 (seconds 0 to 86400).
- A regime record is a 60-second window that ends at the record's timestamp. It is clipped at the observer's
  own "observer stop" note when the observer stopped before the full 60 seconds.
- Time with no window is "no_data" (observer not running, or a gap between runs).
- Lab exclusion: a window is lab when its regime record has lab=1 (the lab lock file existed). An hour that
  contains a lab window is excluded as a whole (all 60 minutes), status "lab_excluded".
- A day is a candidate only when it is on or after 2026-12-09 (2026-12-08 is excluded by decision) and it is a
  full live day: the first window ends at or before 00:05 and the last window ends at or after 23:55 local time.
  The 5-minute tolerance covers observer restarts at midnight.
- The CSV holds no paths, host names, user names, process ids or record timestamps other than seconds of the day.
"""
import argparse
import csv
import datetime
import glob
import json
import os
import sys

FIRST_CANDIDATE_DAY = datetime.date(2026, 12, 9)
EXCLUDED_DAYS = {datetime.date(2026, 12, 8)}
WINDOW_S = 60.0
JOIN_GAP_S = 90.0
EDGE_TOLERANCE_S = 300.0
DAY_S = 86400
FIELDS = ["day", "start_s", "end_s", "start_clock", "end_clock", "status", "machine_use", "zram",
          "session_source", "engine_up"]
MACHINE_USE = ("idle", "inference", "gaming", "game-under-load")
ZRAM = ("green", "amber", "red")


def find_inputs(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            files += glob.glob(os.path.join(p, "**", "observer-*.jsonl"), recursive=True)
        elif os.path.isfile(p):
            files.append(p)
        else:
            raise SystemExit("no such observer file or directory: " + p)
    return sorted({os.path.realpath(f) for f in files})


def read_events(files):
    """(regime records, observer stop times, bad line count). Records are deduplicated on their timestamp."""
    regimes, stops, starts, bad, seen = [], [], [], 0, set()
    for f in files:
        with open(f, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except ValueError:
                    bad += 1
                    continue
                if not isinstance(d, dict) or not isinstance(d.get("t"), (int, float)):
                    bad += 1
                    continue
                if d.get("type") == "regime":
                    key = round(float(d["t"]), 3)
                    if key in seen:
                        continue
                    seen.add(key)
                    regimes.append(d)
                elif d.get("type") == "note" and d.get("msg") == "observer stop":
                    stops.append(float(d["t"]))
                elif d.get("type") == "note" and d.get("msg") == "observer start":
                    starts.append(float(d["t"]))
    regimes.sort(key=lambda d: d["t"])
    return regimes, sorted(set(stops)), sorted(set(starts)), bad


def local_midnight(day):
    return datetime.datetime.combine(day, datetime.time(0, 0)).timestamp()


def windows(regimes, stops, starts=()):
    """[(start, end, record)] in epoch seconds.

    A regime record is written every 60 s or so (about 60.3 s in practice) while the observer runs, so consecutive
    records of one run tile the time line: a window runs from the previous record to this record when the previous
    record is at most JOIN_GAP_S earlier. Otherwise (the first record of a run) the window starts 60 s before the
    record. A window never starts before the observer start note of its run and never ends after an observer stop
    note."""
    out = []
    prev_end = None
    for r in regimes:
        end = float(r["t"])
        if prev_end is not None and 0 < end - prev_end <= JOIN_GAP_S:
            start = prev_end
        else:
            start = end - WINDOW_S
        prior_stop = [s for s in stops if start < s < end]
        if prior_stop:
            start = max(prior_stop)
        run_start = [s for s in starts if start < s <= end]
        if run_start:
            start = max(run_start)
        later_stop = [s for s in stops if (prev_end is None or s > prev_end) and start < s < end]
        if later_stop:
            end = min(later_stop)
        prev_end = float(r["t"])
        if end > start:
            out.append((start, end, r))
    return out


def day_segments(wins, day):
    """Segments covering the whole local day: list of dicts with start_s, end_s, status and labels."""
    t0 = local_midnight(day)
    t1 = local_midnight(day + datetime.timedelta(days=1))
    span = t1 - t0
    inside = []
    for s, e, r in wins:
        s2, e2 = max(s, t0), min(e, t1)
        if e2 > s2:
            inside.append((s2 - t0, e2 - t0, r))
    # Clock hours (local time) that hold the timestamp of any lab window (lab=1, or contaminated). Each such hour
    # is excluded as a whole, 60 minutes.
    lab_hours = set()
    for s, e, r in inside:
        if int(r.get("lab") or 0) or r.get("contaminated"):
            lab_hours.add(int(min(max(float(r["t"]) - t0, 0.0), span - 1e-3) // 3600))
    cuts = {0.0, float(span)}
    for s, e, _ in inside:
        cuts.update((s, e))
    for h in range(25):
        cuts.add(min(float(h * 3600), float(span)))
    cuts = sorted(c for c in cuts if 0.0 <= c <= span)
    segs = []
    for a, b in zip(cuts, cuts[1:]):
        if b - a <= 1e-6:
            continue
        mid = (a + b) / 2
        hit = [r for s, e, r in inside if s <= mid < e]
        hour = int(mid // 3600)
        if hour in lab_hours:
            seg = {"status": "lab_excluded", "machine_use": "", "zram": "", "session_source": "", "engine_up": ""}
        elif not hit:
            seg = {"status": "no_data", "machine_use": "", "zram": "", "session_source": "", "engine_up": ""}
        else:
            r = hit[-1]
            seg = {"status": "observed", "machine_use": str(r.get("machine_use", "unknown")),
                   "zram": str(r.get("zram", "unknown")), "session_source": str(r.get("session_source", "unknown")),
                   "engine_up": "1" if r.get("engine_up") else "0"}
        seg.update(start_s=a, end_s=b)
        if segs and all(segs[-1][k] == seg[k] for k in ("status", "machine_use", "zram", "session_source", "engine_up")):
            segs[-1]["end_s"] = b
        else:
            segs.append(seg)
    return segs


def clock(sec):
    sec = round(sec)
    return f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"


def coverage(segs):
    tot = {"observed": 0.0, "lab_excluded": 0.0, "no_data": 0.0}
    for s in segs:
        tot[s["status"]] += s["end_s"] - s["start_s"]
    obs = [s for s in segs if s["status"] == "observed"]
    first = min((s["start_s"] for s in obs), default=None)
    last = max((s["end_s"] for s in obs), default=None)
    return {
        "observed_hours": round(tot["observed"] / 3600, 3),
        "lab_excluded_hours": round(tot["lab_excluded"] / 3600, 3),
        "no_data_hours": round(tot["no_data"] / 3600, 3),
        "first_observed_clock": clock(first) if first is not None else None,
        "last_observed_clock": clock(last) if last is not None else None,
        "_first": first, "_last": last,
    }


def recorded_days(wins):
    days = set()
    for s, e, _ in wins:
        d = datetime.datetime.fromtimestamp(s).date()
        days.add(d)
        days.add(datetime.datetime.fromtimestamp(max(s, e - 1e-3)).date())
    return sorted(days)


def candidate_status(day, cov):
    if day in EXCLUDED_DAYS:
        return False, "excluded by decision (2026-12-08)"
    if day < FIRST_CANDIDATE_DAY:
        return False, "before 2026-12-09"
    if cov["_first"] is None:
        return False, "no observed windows outside lab hours"
    if cov["_first"] > EDGE_TOLERANCE_S:
        return False, "partial day: first observed window ends at " + cov["first_observed_clock"]
    if cov["_last"] < DAY_S - EDGE_TOLERANCE_S:
        return False, "partial day: last observed window ends at " + cov["last_observed_clock"]
    return True, "candidate"


def write_csv(path, day, segs):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(FIELDS)
        for s in segs:
            w.writerow([day.isoformat(), "{:.1f}".format(s["start_s"]), "{:.1f}".format(s["end_s"]), clock(s["start_s"]),
                        clock(s["end_s"]), s["status"], s["machine_use"], s["zram"], s["session_source"],
                        s["engine_up"]])


def main(argv=None):
    ap = argparse.ArgumentParser(description="observer JSONL -> sanitized regime-day CSV")
    ap.add_argument("--observer-dir", action="append", required=True, metavar="PATH",
                    help="observer JSONL file, or a directory searched recursively for observer-*.jsonl")
    ap.add_argument("--day", help="local-time day to extract, YYYY-MM-DD")
    ap.add_argument("--out", help="output CSV path")
    ap.add_argument("--list", action="store_true", help="list recorded days and candidate status, write nothing")
    ap.add_argument("--smoke", action="store_true", help="allow a non-candidate day; mark the output SMOKE")
    ap.add_argument("--min-candidates", type=int, default=3,
                    help="refuse a candidate extraction until this many candidate days exist (default 3)")
    a = ap.parse_args(argv)

    files = find_inputs(a.observer_dir)
    regimes, stops, starts, bad = read_events(files)
    wins = windows(regimes, stops, starts)
    days = recorded_days(wins)
    table = []
    for d in days:
        cov = coverage(day_segments(wins, d))
        ok, why = candidate_status(d, cov)
        table.append((d, cov, ok, why))
    n_cand = sum(1 for _, _, ok, _ in table if ok)

    if a.list or not a.day:
        print(f"observer files read: {len(files)}, regime records: {len(regimes)}, unreadable lines: {bad}")
        print(f"{'day':<12} {'observed_h':<10} {'lab_excl_h':<10} {'no_data_h':<10} {'first':<9} {'last':<9} status")
        for d, cov, ok, why in table:
            print(f"{d.isoformat():<12} {cov['observed_hours']!s:<10} {cov['lab_excluded_hours']!s:<10} "
                  f"{cov['no_data_hours']!s:<10} {cov['first_observed_clock']!s:<9} "
                  f"{cov['last_observed_clock']!s:<9} {why}")
        print(f"candidate days: {n_cand} (need {a.min_candidates})")
        return 0

    day = datetime.date.fromisoformat(a.day)
    segs = day_segments(wins, day)
    cov = coverage(segs)
    ok, why = candidate_status(day, cov)
    if not a.smoke:
        if not ok:
            print(f"refusing: {day} is not a candidate: {why} (use --smoke for a marked smoke test)", file=sys.stderr)
            return 3
        if n_cand < a.min_candidates:
            print(f"refusing: only {n_cand} candidate day(s) recorded, need {a.min_candidates}", file=sys.stderr)
            return 3
    if not a.out:
        print("--out is required", file=sys.stderr)
        return 2
    out = a.out
    if a.smoke:
        d, b = os.path.split(out)
        if not b.startswith("SMOKE-"):
            out = os.path.join(d, "SMOKE-" + b)
    write_csv(out, day, segs)
    side = os.path.splitext(out)[0] + ".coverage.json"
    summary = {"day": day.isoformat(), "smoke": bool(a.smoke), "candidate": ok, "candidate_status": why,
               "candidate_days_recorded": n_cand, "observer_files_read": len(files), "unreadable_lines": bad}
    summary.update({k: v for k, v in cov.items() if not k.startswith("_")})
    with open(side, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, sort_keys=True)
        f.write("\n")
    print("wrote {} and {} ({})".format(out, side, "SMOKE, not a candidate" if a.smoke else why))
    return 0


if __name__ == "__main__":
    sys.exit(main())
