# SPDX-License-Identifier: MIT
"""Fine-grained memory-pressure sampler for the cliff early-warning study (item 32).

NEW instrumentation, opt-in, REPORT-ONLY and EXPERIMENTAL. It records memory-pressure
signals at a fine grain (0.1-0.25 s by default) so a later offline replay can test
whether those signals warn earlier than the shipped per-request detector, which missed
34 of 80 slowdown episodes.

The sampler never changes any engine, model or system setting and never triggers an
action: it only reads Linux proc/sys files and writes one JSON Lines file. It does NOT
touch the existing detector defaults or thresholds in cliff_warning.py.

Signals recorded per sample (null when unreadable):
  zram mm_stat fields   /sys/block/zram0/mm_stat
      (orig_data_size, compr_data_size, mem_used_max,
       same_pages, same_pages_ooh, pages_zeroed)
  swap                  /proc/meminfo SwapTotal/SwapFree/SwapCached
  PSI memory            /proc/pressure/memory  (some/full avg10/avg60/total)
  PSI io                /proc/pressure/io      (some/full avg10/avg60/total)
  MemAvailable          /proc/meminfo

OS wording follows the repo rules: Linux-only live sampling. On Windows/macOS, or when
the OS cannot be detected, the CLI prints Saint's existing OS notes and, when the OS is
unknown, the exact phrase "Saint could not confirm support on this machine, so it will
not recommend this." (oslayer.UNKNOWN_PHRASE).
"""
import argparse
import json
import os
import sys
import threading
import time

from . import oslayer

ZRAM_MM_STAT = "/sys/block/zram0/mm_stat"
MEMINFO = "/proc/meminfo"
PSI_MEMORY = "/proc/pressure/memory"
PSI_IO = "/proc/pressure/io"
SWAPS = "/proc/swaps"

DEFAULT_INTERVAL_S = 0.2
MIN_INTERVAL_S = 0.05
MAX_INTERVAL_S = 60.0

# Kernel zram mm_stat column order (Documentation/admin-guide/blockdev/zram.rst).
SIGNAL_FIELDS = ("orig_data_size", "compr_data_size", "mem_used_total",
                 "mem_limit", "mem_used_max", "same_pages", "pages_compacted",
                 "huge_pages", "huge_pages_since")


def _read_text(path):
    """Read a small kernel file; None when it cannot be read (never raises)."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def _int_field(text, name):
    """Extract '<name>:  N kB' from /proc/meminfo-style text; None when absent."""
    if not text:
        return None
    for line in text.splitlines():
        if line.startswith(name + ":"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    return int(parts[1])
                except ValueError:
                    return None
    return None


def _psi_text(text, which):
    """Parse a PSI file body; return {full/some: {avg10, avg60, total}} or None.

    PSI lines look like:
      some avg10=12.34 avg60=5.67 avg300=1.23 total=98765
      full avg10=0.00 avg60=0.00 avg300=0.00 total=0
    """
    out = {}
    if not text:
        return None
    for line in text.splitlines():
        line = line.strip()
        for key in ("some", "full"):
            if line.startswith(key):
                vals = {}
                for field in line.split()[1:]:
                    if "=" in field:
                        k, _, v = field.partition("=")
                        try:
                            vals[k] = float(v)
                        except ValueError:
                            pass
                out[key] = vals
    return out or None


def take_sample(zram_text=None, meminfo_text=None, psi_mem_text=None,
                psi_io_text=None, swaps_text=None, now=None):
    """Take one sample and return a dict. Any argument may be a pre-read string;
    when None, the live file is read (None when unreadable). 'now' defaults to
    time.time() and can be supplied for deterministic tests."""
    if zram_text is None:
        zram_text = _read_text(ZRAM_MM_STAT)
    if meminfo_text is None:
        meminfo_text = _read_text(MEMINFO)
    if psi_mem_text is None:
        psi_mem_text = _read_text(PSI_MEMORY)
    if psi_io_text is None:
        psi_io_text = _read_text(PSI_IO)
    if swaps_text is None:
        swaps_text = _read_text(SWAPS)
    if now is None:
        now = time.time()

    sample = {"ts": now}

    # zram mm_stat: space-separated integers, in SIGNAL_FIELDS order.
    zram = None
    if zram_text:
        fields = zram_text.split()
        try:
            zram = {name: int(value) for name, value
                    in zip(SIGNAL_FIELDS, fields)}
        except ValueError:
            zram = None
    sample["zram"] = zram

    # swap usage from meminfo.
    swap_total = _int_field(meminfo_text, "SwapTotal")
    swap_free = _int_field(meminfo_text, "SwapFree")
    sample["swap"] = {
        "total_kb": swap_total,
        "free_kb": swap_free,
        "used_kb": (swap_total - swap_free)
        if swap_total is not None and swap_free is not None else None,
    }

    # PSI memory and io.
    sample["psi_memory"] = _psi_text(psi_mem_text, "memory")
    sample["psi_io"] = _psi_text(psi_io_text, "io")

    # MemAvailable in kB.
    sample["mem_available_kb"] = _int_field(meminfo_text, "MemAvailable")

    # Swap device list, recorded as raw lines for provenance.
    sample["swaps"] = swaps_text.splitlines() if swaps_text else None

    return sample


def sample_to_line(sample):
    """Serialize one sample as a JSON Lines string (compact, one line)."""
    return json.dumps(sample, separators=(",", ":"), sort_keys=True)


def load_sampler_log_from_text(text):
    """Parse sampler log text (JSON Lines or a JSON list of samples).

    Returns a list of dicts. Lines that are not objects are skipped.
    """
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = None
    if isinstance(data, list):
        return [d for d in data if isinstance(d, dict)]
    if isinstance(data, dict):
        return [data]
    samples = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            samples.append(obj)
    return samples


def load_sampler_log(path):
    """Read a sampler log file read-only (JSON Lines or a JSON list of samples).

    Returns a list of dicts. Lines that are not objects are skipped. Raises OSError
    when the file cannot be read, so the CLI can report it honestly.
    """
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    return load_sampler_log_from_text(text)


class Sampler:
    """Background memory-pressure sampler thread. Report-only: reads kernel files
    and writes JSONL; never changes any setting and never triggers an action."""

    def __init__(self, interval_s=DEFAULT_INTERVAL_S, out_path=None, out_file=None):
        self.interval_s = max(MIN_INTERVAL_S, min(MAX_INTERVAL_S, float(interval_s)))
        self._stop = threading.Event()
        self._thread = None
        self._out_file = out_file
        self._out_path = out_path
        self._count = 0

    def _write(self, sample):
        line = sample_to_line(sample)
        if self._out_file is not None:
            self._out_file.write(line + "\n")
            self._out_file.flush()
        elif self._out_path is not None:
            with open(self._out_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        else:
            raise ValueError("Sampler needs out_path or out_file")
        self._count += 1

    def _run(self):
        while not self._stop.is_set():
            try:
                self._write(take_sample())
            except OSError:
                # Report-only: a read/write failure must never crash the host process.
                pass
            self._stop.wait(self.interval_s)

    def start(self):
        if self._thread is not None:
            return self
        self._thread = threading.Thread(target=self._run, name="cliff-sampler",
                                        daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout=None):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None
        return self._count

    @property
    def count(self):
        return self._count


DEFAULT_SIGNALS = ("mem_available", "swap_used", "zram:mem_used_total",
                   "zram:orig_data_size", "psi_memory", "psi_io")


def _sample_signal(sample, name):
    """Return a comparable scalar for one signal in a sample, or None."""
    if name == "mem_available":
        return sample.get("mem_available_kb")
    if name == "swap_used":
        return (sample.get("swap") or {}).get("used_kb")
    if name.startswith("zram:"):
        return (sample.get("zram") or {}).get(name.split(":", 1)[1])
    # PSI "total" is the cumulative stall time in microseconds. avg10 is a
    # 10-second rolling average, too slow to show movement inside a fine-grained
    # window, so the cumulative counter is used.
    if name == "psi_memory":
        return ((sample.get("psi_memory") or {}).get("some") or {}).get("total")
    if name == "psi_io":
        return ((sample.get("psi_io") or {}).get("some") or {}).get("total")
    return None


def _moved_before(samples, signal, episode_ts, lookback_s, change_pct, min_abs):
    """Did `signal` move before `episode_ts`?

    Looks back at most `lookback_s` seconds before the episode. Returns the first
    sample where the signal changed by at least change_pct% or min_abs (whichever
    comes first), or None when no movement is seen.
    """
    window = [s for s in samples if episode_ts - lookback_s <= s.get("ts", 0) < episode_ts]
    if not window:
        return None
    base = _sample_signal(window[0], signal)
    if base is None:
        return None
    for s in window[1:]:
        value = _sample_signal(s, signal)
        if value is None:
            continue
        delta = value - base
        if abs(delta) >= min_abs or (base != 0 and abs(delta) / abs(base) * 100.0 >= change_pct):
            return {"signal": signal, "from": base, "to": value, "ts": s.get("ts")}
    return None


def analyze(samples, episodes, signals=DEFAULT_SIGNALS,
            lookback_s=30.0, change_pct=5.0, min_abs=1.0, false_alarm_gap_s=5.0):
    """Offline analysis: for each episode, report which signal moved beforehand.

    episodes: list of episode timestamps on the same clock as sample ts.
    Returns a dict with per-episode movement and a false-alarm count.
    A false alarm is one movement event (per signal) whose time is not followed by
    any episode within lookback_s. Consecutive movements of the same signal less
    than false_alarm_gap_s apart count as one event. These thresholds are analysis
    knobs for this report only; they are not detector defaults.
    This function invents nothing: it reports only what the samples contain.
    """
    samples = sorted((x for x in samples if isinstance(x.get("ts"), (int, float))),
                     key=lambda x: x["ts"])
    episodes = sorted(episodes)
    results = []
    moved_count = 0
    for ep in episodes:
        ep_moves = {}
        for sig in signals:
            move = _moved_before(samples, sig, ep, lookback_s, change_pct, min_abs)
            if move is not None:
                ep_moves[sig] = move
        if ep_moves:
            moved_count += 1
        results.append({"episode_ts": ep, "moved": ep_moves})

    # Movement events across the whole log, per signal, compared with the
    # previous sample.
    false_alarms = 0
    events = 0
    for sig in signals:
        last_event_ts = None
        for prev, cur in zip(samples, samples[1:]):
            base = _sample_signal(prev, sig)
            value = _sample_signal(cur, sig)
            if base is None or value is None:
                continue
            delta = value - base
            if not (abs(delta) >= min_abs or
                    (base != 0 and abs(delta) / abs(base) * 100.0 >= change_pct)):
                continue
            ts = cur["ts"]
            if last_event_ts is not None and ts - last_event_ts < false_alarm_gap_s:
                last_event_ts = ts
                continue
            last_event_ts = ts
            events += 1
            if not any(ts < ep <= ts + lookback_s for ep in episodes):
                false_alarms += 1

    return {"episodes": len(episodes), "episodes_with_movement": moved_count,
            "false_alarms": false_alarms, "movement_events": events,
            "results": results,
            "samples": len(samples), "signals": list(signals),
            "lookback_s": lookback_s, "change_pct": change_pct, "min_abs": min_abs}


def _parse_episode(text):
    """Parse an episode spec: a float timestamp, or 'ts=value' style list."""
    try:
        return float(text)
    except ValueError:
        return None


def _cmd_sampler(args, os_sensor=None):
    """saint-tuner cliff-sampler: opt-in background sampler. Linux only, report-only."""
    from . import oslayer
    sensor = os_sensor if os_sensor is not None else oslayer.detect()
    if sensor.get("os") != "linux":
        # Follow the repo OS wording rules: print the OS notes and, when the OS is
        # unknown, the exact unknown-OS phrase (oslayer.detected_os_phrase returns
        # UNKNOWN_PHRASE only when the OS is unknown).
        print("\n".join(oslayer.engine_notes(sensor, ("zram",))))
        print(oslayer.detected_os_phrase(sensor))
        print("The cliff sampler is a Linux-only live sampler; it did not start.")
        return 2
    if not args.out:
        print("cliff-sampler needs an output path: saint-tuner cliff-sampler --out PATH "
              "(report-only; it writes JSON Lines and changes nothing).")
        print("\n".join(oslayer.engine_notes(sensor, ("zram",))))
        return 2
    interval = args.interval
    if interval < MIN_INTERVAL_S or interval > MAX_INTERVAL_S:
        print("cliff-sampler: interval must be between %.2f and %.0f seconds."
              % (MIN_INTERVAL_S, MAX_INTERVAL_S), file=sys.stderr)
        return 2
    if os.path.exists(args.out):
        print("cliff-sampler: %s already exists; refusing to append to or replace it. "
              "Choose a new path." % args.out, file=sys.stderr)
        return 2
    duration = getattr(args, "duration", None)
    if duration is not None and duration <= 0:
        print("cliff-sampler: --duration must be positive.", file=sys.stderr)
        return 2
    sampler = Sampler(interval_s=interval, out_path=args.out)
    sampler.start()
    print("cliff-sampler: recording %s every %.2f s (report-only). "
          "Press Ctrl-C to stop." % (args.out, interval))
    deadline = None if duration is None else time.monotonic() + duration
    try:
        while deadline is None or time.monotonic() < deadline:
            time.sleep(0.5)
            if sampler.count and sampler.count % 50 == 0:
                print("cliff-sampler: %d sample(s) so far." % sampler.count)
    except KeyboardInterrupt:
        pass
    finally:
        count = sampler.stop(timeout=5)
    print("cliff-sampler: stopped after %d sample(s); log at %s." % (count, args.out))
    return 0


def _cmd_sampler_replay(args, os_sensor=None):
    """saint-tuner cliff-sampler-replay: offline analysis of a sampler log."""
    from . import oslayer
    sensor = os_sensor if os_sensor is not None else oslayer.detect()
    os_notes = oslayer.engine_notes(sensor, ("zram",))
    path = getattr(args, "logfile", None)
    if not path:
        print("cliff-sampler-replay needs a sampler log: "
              "saint-tuner cliff-sampler-replay LOGFILE --episodes T1,T2,... "
              "(report-only; no fine-grained log is invented).")
        print("\n".join(os_notes))
        return 2
    if not args.episodes:
        print("cliff-sampler-replay needs episode times: --episodes T1,T2,... "
              "(seconds since epoch). No episodes were invented.")
        print("\n".join(os_notes))
        return 2
    try:
        samples = load_sampler_log(path)
    except OSError as e:
        print("cliff-sampler-replay: cannot read %s: %s" % (path, e), file=sys.stderr)
        print("\n".join(os_notes), file=sys.stderr)
        return 2
    episodes = []
    for part in args.episodes.split(","):
        part = part.strip()
        if not part:
            continue
        ep = _parse_episode(part)
        if ep is None:
            print("cliff-sampler-replay: ignoring unparsable episode %r; "
                  "no episode was invented." % part, file=sys.stderr)
            continue
        episodes.append(ep)
    if not episodes:
        print("cliff-sampler-replay: no valid episode times given; nothing was "
              "analyzed. Report only.")
        print("\n".join(os_notes))
        return 2
    res = analyze(samples, episodes,
                  lookback_s=args.lookback, change_pct=args.change_pct, min_abs=args.min_abs)
    if getattr(args, "json", False):
        print(json.dumps(res, indent=1))
    else:
        print("cliff-sampler-replay of %s: %d sample(s), %d episode(s), "
              "%d episode(s) had signal movement beforehand, %d false alarm(s)."
              % (path, res["samples"], res["episodes"],
                 res["episodes_with_movement"], res["false_alarms"]))
        for r in res["results"]:
            if r["moved"]:
                parts = []
                for sig, move in sorted(r["moved"].items()):
                    parts.append("%s %s->%s" % (sig, move["from"], move["to"]))
                print("  episode %s: moved before: %s" % (r["episode_ts"], "; ".join(parts)))
            else:
                print("  episode %s: no new signal moved beforehand." % r["episode_ts"])
        print("\n".join(os_notes))
    return 0


def build_parser(prog="saint-tuner"):
    """Build the argparse parser for the new sampler subcommands."""
    parser = argparse.ArgumentParser(prog=prog, add_help=False)
    parser.add_argument("--interval", type=float, default=DEFAULT_INTERVAL_S,
                        help="sampling interval in seconds (0.05-60, default 0.2)")
    parser.add_argument("--duration", type=float, default=None,
                        help="stop after this many seconds (default: run until Ctrl-C)")
    parser.add_argument("--out", metavar="PATH", default=None,
                        help="output JSONL path for the sampler log")
    parser.add_argument("--episodes", metavar="T1,T2,...", default=None,
                        help="episode timestamps (seconds since epoch), comma separated")
    parser.add_argument("--lookback", type=float, default=30.0,
                        help="seconds before each episode to look for movement (default 30)")
    parser.add_argument("--change-pct", type=float, default=5.0,
                        help="percent change that counts as movement (default 5)")
    parser.add_argument("--min-abs", type=float, default=1.0,
                        help="absolute change that counts as movement (default 1)")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    parser.add_argument("logfile", nargs="?", default=None,
                        help="path to the sampler log (read-only)")
    return parser


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    parser = build_parser()
    args, _ = parser.parse_known_args(argv)
    if "cliff-sampler-replay" in argv or args.episodes is not None:
        return _cmd_sampler_replay(args)
    return _cmd_sampler(args)

if __name__ == "__main__":
    sys.exit(main())
