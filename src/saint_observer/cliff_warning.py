"""Phase 32 cliff early warning (report only).

A coming zram cliff (regime axis D) is flagged before the slowdown happens, from two
rates measured over a recent window of samples:

- zram fill rate: how fast the compressed pool is growing,
- page cache drain rate: how fast Cached is falling,
- ttft_s: optional latency; used only to judge whether a warning fired earlier
  than the slowdown itself, never as the trigger.

The DEFAULT detector (since Dec 16 2026, docs/notes/CLIFF-DEFAULT-20261216-0742.md) is the
latched combined-rate rule (CliffWarn): warn when the zram fill rate is at least
DEFAULT_ZRAM_RATE_MIN AND the page cache drain rate is at least
DEFAULT_DRAIN_RATE_MIN over the last DEFAULT_W samples, and keep the warning
active for DEFAULT_LATCH_S after the last triggering sample. The latch is what
makes the warning count at the episode: the previous instantaneous rule fired
before most episodes but its 5-sample rate window fell back below the floor
within seconds. Requiring BOTH rates together is what keeps the detector quiet
in sessions where the zram pool barely grows and only the page cache churns.

On the Dec 5 2026 crexp replay logs this default warned early on 14 of 32 train
and 24 of 48 held-out episodes with 0 false alarms, versus 2 of 80 for the
previous default. The floors were grid-searched on the 12 derived prefix
sessions only (zero false alarms there, no firing in the signal-less cr0
sessions) and verified on the 8 heavy sessions held out of tuning. Lower
combined floors and an extreme-alone escape hatch (either rate at 3x its floor)
were measured to fire on zram jitter and drain noise in those signal-less cr0
sessions, so they were rejected; see bench/campaigns/cliff-default-20261216-0742/.

The previous default (the instantaneous 100/50 MiB/s approach-rate rule, 2 of 80
episodes warned early) is kept unchanged as warn_classic()/replay_classic() for
comparison. The experimental latched variant from cliff32 (LatchedCliffWarn,
replay_latched, cliff-replay --experimental-latched) with slightly higher floors
(15/10 MiB/s) is kept as an opt-in, labeled alternative; see
docs/notes/CLIFF32-20261215-2249.md. It is never the default.

The zram level thresholds (green/amber/red on used bytes) stay as they are; this
module adds a flag plus its lead time next to them. It never changes config,
never restarts anything, and never edits the model.

Acceptance rule: the approach rate is kept only if it warns EARLIER than the
current zram level thresholds, with at most 1 false alarm per 24 h of samples.
The replay below implements exactly that rule and reports the verdict.
"""
import json
import sys

GIB = 1024 ** 3
MIB = 1024 ** 2
LEVEL_THRESHOLD_B = 6 * GIB      # the existing zram level threshold (amber starts here)
WARN_LEAD_S_MIN = 1.0            # a lead time below this does not count as early
FA_RATE_PER_24H = 1.0            # at most 1 false alarm per 24 h of samples
TTFT_JUMP_FACTOR = 2.0           # a slowdown episode is a ttft jump of at least 2x

# Default detector floors (cliff-default-20261216-0742, Dec 16 2026); see the
# module docstring and docs/notes/CLIFF-DEFAULT-20261216-0742.md. Grid-searched on the 12
# derived prefix sessions of the Dec 5 2026 crexp replay logs, requiring zero
# false alarms and no firing in the signal-less cr0 sessions; verified on the 8
# heavy sessions held out of tuning (bench/campaigns/cliff-default-20261216-0742/honest_default.txt).
DEFAULT_W = 5
DEFAULT_ZRAM_RATE_MIN = 10 * MIB     # zram fill rate floor (combined rule)
DEFAULT_DRAIN_RATE_MIN = 5 * MIB     # page cache drain rate floor (combined rule)
DEFAULT_LATCH_S = 300.0              # covers the longest recorded pre-episode signal (267.4 s)

# Previous default (instantaneous rule) floors, kept for warn_classic/replay_classic.
CLASSIC_ZRAM_RATE_MIN = 100 * MIB
CLASSIC_DRAIN_RATE_MIN = 50 * MIB

# Experimental latched detector (cliff32, Dec 15 2026). Tuned on the 12 derived
# prefix sessions of the Dec 5 2026 crexp replay logs and evaluated on the 8 heavy
# sessions held out of tuning; see docs/notes/CLIFF32-20261215-2249.md. It is opt-in, labeled
# experimental, and never the default; the module-level warn() above is the default.
LATCHED_ZRAM_RATE_MIN = 15 * MIB   # zram fill rate floor (combined rule)
LATCHED_DRAIN_RATE_MIN = 10 * MIB  # page cache drain rate floor (combined rule)
LATCHED_LATCH_S = 120.0            # a trigger keeps the warning active this long


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _num(sample, *keys):
    for k in keys:
        v = _f(sample.get(k))
        if v is not None:
            return v
    return None


def normalize(samples):
    """Turn raw dicts or lists into (ts, zram_used_bytes, page_cache_bytes, ttft_s) tuples.

    Accepts keys: ts or t or time; zram_used_bytes or zram_used_b or zram_used or zram;
    page_cache_bytes or page_cache_b or cached_bytes or cached or page_cache;
    ttft_s or ttft or ttft_ms or prompt_ms. Timestamps may be epoch seconds or ISO-ish
    strings; zram values may be given in bytes or gib. Returns a list of tuples with
    None for anything unreadable; sort order is preserved, not sorted.
    """
    out = []
    for s in samples:
        t = None
        if isinstance(s, (tuple, list)):
            vals = (list(s) + [None, None, None, None])[:4]
            ts, z, c, t = vals
        elif isinstance(s, dict):
            ts = s.get("ts", s.get("t", s.get("time")))
            z = _num(s, "zram_used_bytes", "zram_used_b", "zram_used", "zram", "zram_orig_b", "zram_compr_b")
            c = _num(s, "page_cache_bytes", "page_cache_b", "cached_bytes", "cached", "page_cache", "cached_kb")
            t = _num(s, "ttft_s", "ttft", "ttft_ms", "prompt_ms", "ttft_s_baseline")
        else:
            ts = z = c = None
        if isinstance(ts, str):
            ts = _ts_from_str(ts)
        elif ts is not None and not isinstance(ts, (int, float)):
            ts = None
        # cached_kb from /proc/meminfo style logs is in KiB; convert to bytes
        if isinstance(s, dict) and c is not None and "cached_kb" in s and "page_cache_bytes" not in s \
                and "page_cache_b" not in s and "cached_bytes" not in s and "cached" not in s:
            c *= 1024.0
        if z is not None and z < 1024 * 1024:   # values below 1 MiB were given in GiB
            z *= GIB
        out.append((ts, z, c, t))
    return out


def _ts_from_str(s):
    """Best effort: 'HH:MM:SS' or 'YYYY-MM-DD HH:MM:SS' to epoch-ish seconds; None if not parseable."""
    import datetime
    s = s.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%H:%M:%S"):
        try:
            dt = datetime.datetime.strptime(s, fmt)
            return dt.timestamp()
        except ValueError:
            pass
    return None


def _rates(series, w=5):
    """Return (zram_rate_B_per_s, cache_drain_B_per_s) over the last w samples, or (None, None)."""
    pts = [p for p in series if p[0] is not None and p[1] is not None]
    if len(pts) < 2:
        return None, None
    tail = pts[-w:] if len(pts) >= w else pts
    dt = tail[-1][0] - tail[0][0]
    if dt <= 0:
        return None, None
    zr = (tail[-1][1] - tail[0][1]) / dt
    cp = [p for p in tail if p[2] is not None]
    dr = None
    if len(cp) >= 2:
        dtc = cp[-1][0] - cp[0][0]
        if dtc > 0:
            dr = -(cp[-1][2] - cp[0][2]) / dtc   # positive when the cache is draining
    return zr, dr


def _combined_pred(zr, dr, zram_rate_min, drain_rate_min):
    """The combined trigger: both the zram fill rate and the page cache
    drain rate above their floors over the last w samples. Requiring both is what
    keeps it quiet in sessions where the zram pool barely grows (the drain alone
    is noisy there)."""
    return (zr is not None and dr is not None
            and zr >= zram_rate_min and dr >= drain_rate_min)


class CliffWarn:
    """The default cliff warning (report only; since Dec 16 2026).

    Warn when the zram fill rate AND the page cache drain rate are both above
    their floors over the last w samples, and latch: once triggered, the warning
    stays active for latch_s seconds after the last triggering sample, even when
    the instantaneous rates fall back below the floors. The latch is the fix for
    the shipped instantaneous rule, whose 5-sample window fell back within
    seconds of a spike so the episode was never scored as warned.

    The floors are tuned on the derived prefix sessions of the Dec 5 2026 crexp
    replay logs and verified on the heavy sessions held out of tuning
    (docs/notes/CLIFF-DEFAULT-20261216-0742.md). Requiring both rates together is what keeps
    it silent where the zram pool is pinned and only the cache churns.

    Like every detector here, the rates need timestamps: samples without them
    stay silent. Stateful: create one instance per watched series, feed with update().
    """

    def __init__(self, zram_rate_min=DEFAULT_ZRAM_RATE_MIN,
                 drain_rate_min=DEFAULT_DRAIN_RATE_MIN, w=DEFAULT_W,
                 latch_s=DEFAULT_LATCH_S):
        self.zram_rate_min = zram_rate_min
        self.drain_rate_min = drain_rate_min
        self.w = w
        self.latch_s = latch_s
        self._norm = []

    def update(self, sample):
        """Feed one raw sample dict (any shape normalize() accepts, or a tuple).
        Returns {"warn", "triggered", "zram_rate_bps", "drain_rate_bps",
        "latched_s"}: warn is True while a trigger is latched, and stays True
        between triggers for the latch window even when the instantaneous rates
        fall back; triggered marks the sample that (re)armed the latch."""
        if isinstance(sample, (tuple, list)):
            self._norm.append(tuple((list(sample) + [None] * 4)[:4]))
        else:
            self._norm.append(normalize([sample])[0])
        zr, dr = _rates(self._norm, w=self.w)
        triggered = _combined_pred(zr, dr, self.zram_rate_min, self.drain_rate_min)
        if triggered:
            self._last_fire = len(self._norm) - 1
        last = getattr(self, "_last_fire", None)
        warn_ = False
        latched_s = 0.0
        if last is not None:
            t0 = self._norm[last][0]
            t1 = self._norm[-1][0]
            if t0 is not None and t1 is not None and t1 - t0 <= self.latch_s:
                warn_ = True
                latched_s = self.latch_s - (t1 - t0)
            elif t0 is not None and t1 is not None:
                self._last_fire = None
        return {"warn": warn_, "triggered": triggered,
                "zram_rate_bps": zr, "drain_rate_bps": dr,
                "latched_s": round(latched_s, 3)}


class LatchedCliffWarn(CliffWarn):
    """Experimental latched cliff warning (cliff32, opt-in, report only).

    The cliff32 predecessor of the default CliffWarn with slightly higher floors
    (15/10 MiB/s instead of 10/5). On the Dec 5 2026 crexp replay logs it warned
    early on 13 of 32 train and 23 of 48 held-out episodes with 0 false alarms.
    Tuned on the derived prefix sessions and evaluated on the heavy sessions held
    out of tuning (docs/notes/CLIFF32-20261215-2249.md). Kept as an opt-in, labeled
    experimental alternative via cliff-replay --experimental-latched; it is never
    the default. The floors are log specific; never enable without the user's
    opt-in.
    """

    def __init__(self, zram_rate_min=LATCHED_ZRAM_RATE_MIN,
                 drain_rate_min=LATCHED_DRAIN_RATE_MIN, w=5,
                 latch_s=LATCHED_LATCH_S):
        super().__init__(zram_rate_min=zram_rate_min, drain_rate_min=drain_rate_min,
                         w=w, latch_s=latch_s)


def warn_classic(samples, w=5, zram_rate_min=CLASSIC_ZRAM_RATE_MIN,
                 drain_rate_min=CLASSIC_DRAIN_RATE_MIN):
    """The previous default (pre Dec 16 2026), kept for comparison: an
    INSTANTANEOUS rule with 100/50 MiB/s floors. Either rate alone warns when it
    is extreme (more than 3x the minimum); both together warn at the minimums.
    Its floors sit about an order of magnitude above the pre-episode rates in the
    crexp replay logs and its window falls back within seconds, so it warned
    early on only 2 of 80 episodes; see docs/notes/CLIFF-DEFAULT-20261216-0742.md."""
    norm = normalize(samples) if samples and not isinstance(samples[0], tuple) else samples
    if not norm:
        return {"warn": False, "zram_rate_bps": None, "drain_rate_bps": None}
    zr, dr = _rates(norm, w=w)
    warn_ = False
    if zr is not None:
        warn_ = warn_ or (zr >= 3 * zram_rate_min) or (zr >= zram_rate_min and dr is not None and dr >= drain_rate_min)
    if dr is not None and zr is None:
        warn_ = dr >= 3 * drain_rate_min
    return {"warn": bool(warn_), "zram_rate_bps": zr, "drain_rate_bps": dr}


def warn(samples, w=DEFAULT_W, zram_rate_min=DEFAULT_ZRAM_RATE_MIN,
         drain_rate_min=DEFAULT_DRAIN_RATE_MIN, latch_s=DEFAULT_LATCH_S):
    """The default cliff warning (report only): the latched combined-rate rule.

    Returns {"warn", "triggered", "zram_rate_bps", "drain_rate_bps",
    "latched_s"} for the LAST sample of the given history: warn is True when a
    combined-rate trigger is latched at that sample. The history is replayed
    through CliffWarn, so a spike earlier in the history keeps the warning active
    for latch_s seconds; this is stateless, so pass the full history each call
    (or use a CliffWarn instance directly for streaming).
    """
    norm = normalize(samples) if samples and not isinstance(samples[0], tuple) else (samples or [])
    if not norm:
        return {"warn": False, "triggered": False, "zram_rate_bps": None,
                "drain_rate_bps": None, "latched_s": 0.0}
    det = CliffWarn(zram_rate_min=zram_rate_min, drain_rate_min=drain_rate_min,
                    w=w, latch_s=latch_s)
    res = None
    for s in norm:
        res = det.update(s)
    return res


def ttft_episodes(samples, factor=TTFT_JUMP_FACTOR):
    """Return [(index, ratio)] for each sample whose ttft jumps by at least factor x
    over the previous readable ttft value."""
    out = []
    prev = None
    for i, s in enumerate(normalize(samples) if samples and not isinstance(samples[0], tuple) else samples):
        t = s[3]
        if t is None:
            continue
        if prev is not None and prev > 0 and t >= factor * prev:
            out.append((i, t / prev))
        prev = t
    return out


def lead_time(samples, w=DEFAULT_W, zram_rate_min=DEFAULT_ZRAM_RATE_MIN,
              drain_rate_min=DEFAULT_DRAIN_RATE_MIN, latch_s=DEFAULT_LATCH_S):
    """Seconds (or requests, when timestamps are absent) between the first warning and
    the first ttft jump episode that follows it. None when the warning did not fire
    before the jump, or when the warning never fired."""
    norm = normalize(samples) if samples and not isinstance(samples[0], tuple) else samples
    warn_i = None
    for i in range(len(norm)):
        if warn(norm[:i + 1], w=w, zram_rate_min=zram_rate_min,
                drain_rate_min=drain_rate_min, latch_s=latch_s)["warn"]:
            warn_i = i
            break
    if warn_i is None:
        return None
    jumps = ttft_episodes(norm)
    after = [j for j in jumps if j[0] > warn_i]
    if not after:
        return None
    jump_i = after[0][0]
    ts_w = norm[warn_i][0]
    ts_j = norm[jump_i][0]
    if ts_w is not None and ts_j is not None and ts_j > ts_w:
        return ts_j - ts_w
    return jump_i - warn_i


def _empty_replay(detector_name, params):
    d = {"detector": detector_name, "episodes": 0, "early": 0, "late": 0,
         "missed": 0, "false_alarms": 0, "span_h": 0.0, "fa_per_24h": 0.0,
         "kept": False, "reasons": ["no samples; nothing to replay"]}
    if params is not None:
        d["params"] = params
    return d


def _replay_active(norm, det):
    """Feed the detector over the series; return (active_index_set, first_trigger)."""
    active = []
    first_fire = None
    for i, s in enumerate(norm):
        res = det.update(s)
        if first_fire is None and res.get("triggered"):
            first_fire = i
        if res["warn"]:
            active.append(i)
    return set(active), first_fire


def _score_replay(norm, active, first_fire, span_s, threshold_b):
    """Shared acceptance scoring over per-sample activity; see replay()."""
    level_i = None
    for i, s in enumerate(norm):
        if s[1] is not None and s[1] >= threshold_b:
            level_i = i
            break
    eps = ttft_episodes(norm)
    early = late = missed = 0
    for (i, _ratio) in eps:
        if i in active and first_fire is not None and (level_i is None or first_fire < level_i):
            early += 1
        elif i in active:
            late += 1
        else:
            missed += 1
    false_alarms = 0
    if first_fire is not None and not eps:
        false_alarms = 1
    elif first_fire is not None and eps and first_fire > eps[-1][0]:
        false_alarms = 1
    ts = [s[0] for s in norm if s[0] is not None]
    span = (span_s if span_s is not None else ((max(ts) - min(ts)) if len(ts) >= 2 else 0.0))
    span_h = span / 3600.0 if span > 0 else 0.0
    fa_per_24h = (false_alarms * 24.0 / span_h) if span_h > 0 else float(false_alarms)
    reasons = []
    kept = True
    if eps:
        if early == 0:
            kept = False
            reasons.append("the approach rate never warned earlier than the zram level thresholds")
        if fa_per_24h > FA_RATE_PER_24H:
            kept = False
            reasons.append("false alarm rate above %g per 24 h" % FA_RATE_PER_24H)
    else:
        kept = False
        reasons.append("no ttft slowdown episodes in this log; early warning could not be shown")
    return {"episodes": len(eps), "early": early, "late": late, "missed": missed,
            "false_alarms": false_alarms, "span_h": round(span_h, 3),
            "fa_per_24h": round(fa_per_24h, 3), "kept": kept, "reasons": reasons}


def replay(samples, w=DEFAULT_W, zram_rate_min=DEFAULT_ZRAM_RATE_MIN,
           drain_rate_min=DEFAULT_DRAIN_RATE_MIN, latch_s=DEFAULT_LATCH_S,
           span_s=None, threshold_b=LEVEL_THRESHOLD_B):
    """Acceptance replay of the DEFAULT detector over one log's sample series.

    For each ttft slowdown episode: was the latched combined-rate warning active
    at the episode, with the first trigger before the existing zram level
    threshold crossing? Counts false alarms (a trigger with no episode after it).
    Verdict keeps the feature only when it warned earlier than the level
    thresholds with at most 1 false alarm per 24 h of samples.

    Returns a dict: detector, episodes, early, late, missed, false_alarms, span_h,
    fa_per_24h, kept, reasons, params.
    """
    norm = normalize(samples) if samples and not isinstance(samples[0], tuple) else samples
    params = {"w": w, "zram_rate_min": zram_rate_min,
              "drain_rate_min": drain_rate_min, "latch_s": latch_s}
    if not norm:
        return _empty_replay("latched-combined", params)
    det = CliffWarn(zram_rate_min=zram_rate_min, drain_rate_min=drain_rate_min,
                    w=w, latch_s=latch_s)
    active, first_fire = _replay_active(norm, det)
    res = _score_replay(norm, active, first_fire, span_s, threshold_b)
    res["detector"] = "latched-combined"
    res["params"] = params
    return res


def replay_classic(samples, w=5, zram_rate_min=CLASSIC_ZRAM_RATE_MIN,
                   drain_rate_min=CLASSIC_DRAIN_RATE_MIN,
                   span_s=None, threshold_b=LEVEL_THRESHOLD_B):
    """Acceptance replay of the PREVIOUS default (instantaneous 100/50 rule),
    kept for comparison; see warn_classic(). Same scoring as replay(): an
    episode counts early only when the instantaneous warning was active at the
    episode and the first firing was before the level threshold crossing."""
    norm = normalize(samples) if samples and not isinstance(samples[0], tuple) else samples
    params = {"w": w, "zram_rate_min": zram_rate_min, "drain_rate_min": drain_rate_min}
    if not norm:
        return _empty_replay("classic-instantaneous", params)
    active = set()
    first_fire = None
    for i in range(len(norm)):
        if warn_classic(norm[:i + 1], w=w, zram_rate_min=zram_rate_min,
                        drain_rate_min=drain_rate_min)["warn"]:
            active.add(i)
            if first_fire is None:
                first_fire = i
    res = _score_replay(norm, active, first_fire, span_s, threshold_b)
    res["detector"] = "classic-instantaneous"
    res["params"] = params
    return res


def replay_latched(samples, w=5, zram_rate_min=LATCHED_ZRAM_RATE_MIN,
                   drain_rate_min=LATCHED_DRAIN_RATE_MIN,
                   latch_s=LATCHED_LATCH_S,
                   span_s=None, threshold_b=LEVEL_THRESHOLD_B):
    """Acceptance replay of the EXPERIMENTAL latched detector over one log.

    Same scoring as replay() (an episode counts early only when the warning is
    active at the episode and first fired before the level threshold crossing),
    but the detector is the experimental cliff32 variant with its own floors.
    Opt-in only (cliff-replay --experimental-latched); kept for comparison with
    the default CliffWarn, whose floors are slightly lower.
    """
    norm = normalize(samples) if samples and not isinstance(samples[0], tuple) else samples
    params = {"w": w, "zram_rate_min": zram_rate_min,
              "drain_rate_min": drain_rate_min, "latch_s": latch_s}
    if not norm:
        return _empty_replay("latched-combined", params)
    det = LatchedCliffWarn(zram_rate_min=zram_rate_min, drain_rate_min=drain_rate_min,
                           w=w, latch_s=latch_s)
    active, first_fire = _replay_active(norm, det)
    res = _score_replay(norm, active, first_fire, span_s, threshold_b)
    res["detector"] = "latched-combined"
    res["params"] = params
    return res


def parse_log(path):
    """Read a log file read-only and return a list of sample dicts.

    Accepts JSON Lines (one object per line) or JSON (a list of objects). Recognized
    keys are documented on normalize(). Lines that are not objects are skipped.
    """
    with open(path, "r") as f:
        text = f.read()
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return [d for d in data if isinstance(d, dict)]
        if isinstance(data, dict):
            return [data]
        return []
    except ValueError:
        pass
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if isinstance(d, dict):
            out.append(d)
    return out


def platform_note():
    """Non-Linux explanation for the live cliff warning, or None on Linux.

    The live sampler reads /sys/block/zram0/mm_stat, which exists only on Linux. The
    offline replay (cliff-replay LOGFILE) reads a log file and works on every OS.
    """
    if sys.platform.startswith("linux"):
        return None
    from . import oslayer
    sensor = oslayer.detect()
    system = sensor.get("os")
    if system == "linux":
        return None
    notes = oslayer.engine_notes(sensor, ("zram",))
    if system in ("windows", "macos"):
        notes.insert(1, "The live zram warning is not supported here.")
    notes.append("Offline replay, saint-tuner cliff-replay LOGFILE, reads a log file and works on all three systems.")
    return "\n".join(notes)


def replay_os_notes(sensor):
    """Per-feature OS lines for offline replay: the zram thresholds are Linux
    readings, while replaying a saved log works on all three systems."""
    from . import oslayer
    sensor = sensor if isinstance(sensor, dict) else {"os": "unknown", "features": {}}
    notes = oslayer.engine_notes(sensor, ("zram",))
    notes.append(
        "Offline replay reads a log file and works the same on Linux, Windows and "
        "macOS; the live zram sampler behind the shipped warning is Linux only.")
    return notes


def _print_replay_block(title, res):
    print("%s: %d slowdown episode(s), %d warned earlier than the zram level "
          "thresholds, %d warned late, %d missed, %d false alarm(s), span %.1f h, "
          "false alarms %.2f per 24 h."
          % (title, res["episodes"], res["early"], res["late"], res["missed"],
             res["false_alarms"], res["span_h"], res["fa_per_24h"]))


def cmd_cliff_replay(a, os_sensor=None):
    """saint-tuner cliff-replay LOGFILE: parse a log read-only and print the replay result."""
    from . import oslayer
    sensor = os_sensor if os_sensor is not None else oslayer.detect()
    os_notes = replay_os_notes(sensor)
    path = getattr(a, "logfile", None)
    if not path:
        print("cliff-replay needs a log file: saint-tuner cliff-replay LOGFILE. "
              "The log is read read-only; nothing is changed.")
        print("\n".join(os_notes))
        return 2
    try:
        samples = parse_log(path)
    except OSError as e:
        print("cliff-replay: cannot read %s: %s" % (path, e), file=sys.stderr)
        print("\n".join(os_notes), file=sys.stderr)
        return 2
    res = replay(samples)
    res_classic = replay_classic(samples)
    exp = getattr(a, "experimental_latched", False)
    res2 = replay_latched(samples) if exp else None
    if getattr(a, "json", False):
        payload = {**res, "previous_default": res_classic,
                   "os": sensor.get("os", "unknown"), "os_notes": os_notes}
        if res2 is not None:
            payload["experimental_latched"] = res2
        print(json.dumps(payload, indent=1))
    else:
        print("cliff replay of %s" % path)
        _print_replay_block("default detector (latched combined-rate rule; see "
                            "docs/notes/CLIFF-DEFAULT-20261216-0742.md)", res)
        print("verdict: %s" % ("keep the approach-rate warning" if res["kept"] else "do not keep it"))
        for r in res["reasons"]:
            print("  - %s" % r)
        _print_replay_block("previous default (instantaneous 100/50 MiB/s rule)", res_classic)
        print("verdict (previous default): %s" % ("keep" if res_classic["kept"] else "do not keep"))
        for r in res_classic["reasons"]:
            print("  - %s" % r)
        if res2 is not None:
            _print_replay_block("experimental latched detector (opt-in; cliff32 floors, "
                                "see docs/notes/CLIFF32-20261215-2249.md)", res2)
            print("verdict (experimental): %s" % ("keep" if res2["kept"] else "do not keep"))
            for r in res2["reasons"]:
                print("  - %s" % r)
        print("\n".join(os_notes))
    return 0


def observer_finding_line():
    """A clearly labeled report-only line for the observer findings, or a skip note.

    Returns None on non-Linux after printing nothing (the caller decides); the line
    itself is pure text with no action taken.
    """
    if not sys.platform.startswith("linux"):
        return platform_note()
    return None
