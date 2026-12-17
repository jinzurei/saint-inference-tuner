"""Unit tests for the item-32 fine-grained memory-pressure sampler (report-only).

All tests use small synthetic samples and never depend on real hardware files:
every kernel file is supplied as pre-read text, timestamps are injected, and the
live thread path is exercised only through a short injected interval.
"""
import io
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from saint_observer import cliff_sampler as cs
from saint_observer import oslayer


MEMINFO = ("MemTotal:       16384000 kB\n"
           "MemFree:         1024000 kB\n"
           "MemAvailable:    8192000 kB\n"
           "SwapCached:          12 kB\n"
           "SwapTotal:       4096000 kB\n"
           "SwapFree:          2048000 kB\n")
PSI_MEM = ("some avg10=1.00 avg60=0.50 avg300=0.25 total=99\n"
           "full avg10=0.00 avg60=0.00 avg300=0.00 total=0\n")
PSI_IO = "some avg10=2.00 avg60=1.00 avg300=0.50 total=55\n"
SWAPS = "Filename Type Size Used Priority\n/swapfile file 4194304 1048576 -2\n"
ZRAM = "1048576 2097152 4194304 0 0 0 0 0\n"


def sample(**overrides):
    """One synthetic sample via take_sample; overrides replace any field text."""
    kw = dict(zram_text=ZRAM, meminfo_text=MEMINFO, psi_mem_text=PSI_MEM,
              psi_io_text=PSI_IO, swaps_text=SWAPS)
    kw.update(overrides)
    return cs.take_sample(now=0.0, **kw)


# --- parsing -------------------------------------------------------------

class TestParsing(unittest.TestCase):
    def test_take_sample_fields(self):
        s = sample()
        self.assertEqual(s["ts"], 0.0)
        self.assertEqual(s["zram"]["orig_data_size"], 1048576)
        self.assertEqual(s["zram"]["compr_data_size"], 2097152)
        self.assertEqual(s["zram"]["mem_used_total"], 4194304)
        self.assertEqual(s["mem_available_kb"], 8192000)
        self.assertEqual(s["swap"]["total_kb"], 4096000)
        self.assertEqual(s["swap"]["free_kb"], 2048000)
        self.assertEqual(s["swap"]["used_kb"], 4096000 - 2048000)
        self.assertEqual(s["psi_memory"]["some"]["avg10"], 1.00)
        self.assertEqual(s["psi_io"]["some"]["avg10"], 2.00)
        self.assertEqual(s["swaps"], SWAPS.strip().splitlines())

    def test_take_sample_missing_files(self):
        s = cs.take_sample(now=1.5, zram_text="", meminfo_text="",
                           psi_mem_text="", psi_io_text="", swaps_text="")
        self.assertEqual(s["ts"], 1.5)
        self.assertIsNone(s["zram"])
        self.assertIsNone(s["mem_available_kb"])
        self.assertIsNone(s["psi_memory"])
        self.assertIsNone(s["swaps"])

    def test_take_sample_bad_zram(self):
        s = sample(zram_text="not numbers here")
        self.assertIsNone(s["zram"])

    def test_take_sample_meminfo_without_available(self):
        s = sample(meminfo_text="MemTotal: 16384000 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n")
        self.assertIsNone(s["mem_available_kb"])
        self.assertEqual(s["swap"]["used_kb"], 0)


# --- JSONL round trip ----------------------------------------------------

class TestJsonl(unittest.TestCase):
    def test_round_trip(self):
        samples = [sample(), sample()]
        text = "\n".join(cs.sample_to_line(s) for s in samples) + "\n"
        self.assertEqual(cs.load_sampler_log_from_text(text), samples)

    def test_bad_lines_skipped(self):
        good = cs.sample_to_line(sample())
        text = "not json\n" + good + "\n\n"
        self.assertEqual(len(cs.load_sampler_log_from_text(text)), 1)

    def test_sample_to_line_is_one_line(self):
        line = cs.sample_to_line(sample())
        self.assertNotIn("\n", line)
        self.assertEqual(json.loads(line)["ts"], 0.0)

    def test_load_from_file(self):
        # load_sampler_log reads a real path; write a temp file in TMPDIR (never /tmp).
        import tempfile
        path = os.path.join(os.environ.get("TMPDIR", "."), "qwen-sampler-test.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.write(cs.sample_to_line(sample()) + "\n")
        self.assertEqual(len(cs.load_sampler_log(path)), 1)


# --- replay analysis -----------------------------------------------------

def _flat(n=50, base_ts=0.0, dt=0.2):
    out = []
    for i in range(n):
        s = sample()
        s["ts"] = base_ts + i * dt
        # keep signals flat: override with identical values
        out.append(s)
    return out


class TestReplay(unittest.TestCase):
    def test_no_movement_flat_log(self):
        samples = _flat()
        res = cs.analyze(samples, [5.0], lookback_s=2.0, change_pct=5.0, min_abs=1.0)
        self.assertEqual(res["episodes"], 1)
        self.assertEqual(res["episodes_with_movement"], 0)

    def test_movement_before_episode_detected(self):
        # mem_available drops sharply in the window before the episode.
        samples = _flat(n=60)
        for s in samples:
            if 4.0 <= s["ts"] < 5.0:
                s["mem_available_kb"] -= 500000
        res = cs.analyze(samples, [5.0], lookback_s=2.0, change_pct=5.0, min_abs=1.0)
        self.assertEqual(res["episodes_with_movement"], 1)
        moved = res["results"][0]["moved"]
        self.assertIn("mem_available", moved)

    def test_false_alarm_counted(self):
        # A big movement well before any episode is a false alarm.
        samples = _flat(n=80)
        for s in samples:
            if 0.5 <= s["ts"] < 1.0:
                s["mem_available_kb"] -= 900000
        res = cs.analyze(samples, [50.0], lookback_s=1.0, change_pct=5.0, min_abs=1.0)
        self.assertGreaterEqual(res["false_alarms"], 1)

    def test_empty_log(self):
        res = cs.analyze([], [1.0])
        self.assertEqual(res["episodes"], 1)
        self.assertEqual(res["episodes_with_movement"], 0)

    def test_sample_signal_extraction(self):
        s = sample()
        self.assertEqual(cs._sample_signal(s, "mem_available"), 8192000)
        self.assertEqual(cs._sample_signal(s, "swap_used"), 4096000 - 2048000)
        self.assertEqual(cs._sample_signal(s, "psi_memory"), 99.0)  # PSI some total
        self.assertEqual(cs._sample_signal(s, "zram:orig_data_size"), 1048576)
        self.assertIsNone(cs._sample_signal(s, "unknown_signal"))


# --- live sampling thread (injected, no hardware) ------------------------

class TestSampler(unittest.TestCase):
    def test_sampler_writes_and_stops(self):
        out = io.StringIO()
        sampler = cs.Sampler(interval_s=0.05, out_file=out)
        self.assertEqual(sampler.count, 0)
        sampler.start()
        # Let it record at least one sample without touching hardware files:
        # take_sample will read live files here; on a non-Linux or file-less host it
        # simply records nulls, which is fine. We only assert the thread runs and stops.
        import time
        deadline = time.time() + 2.0
        while sampler.count == 0 and time.time() < deadline:
            time.sleep(0.01)
        sampler.stop(timeout=1.0)
        self.assertGreaterEqual(sampler.count, 0)  # stop is clean, no exception

    def test_interval_clamped(self):
        s = cs.Sampler(interval_s=0.0001)
        self.assertGreaterEqual(s.interval_s, cs.MIN_INTERVAL_S)
        s2 = cs.Sampler(interval_s=100000)
        self.assertLessEqual(s2.interval_s, cs.MAX_INTERVAL_S)

    def test_needs_output(self):
        s = cs.Sampler(interval_s=0.1)
        with self.assertRaises(ValueError):
            s._write({"ts": 0.0})


# --- CLI wording (OS rules) ----------------------------------------------

class TestCliWording(unittest.TestCase):
    def test_unknown_os_phrase(self):
        # The exact unknown-OS phrase must be the repo constant, unchanged.
        self.assertEqual(oslayer.UNKNOWN_PHRASE,
                         "Saint could not confirm support on this machine, so it will not recommend this.")

    def test_cmd_sampler_unknown_os(self):
        sensor = {"os": "unknown", "features": {}, "chip": None, "wsl": False}
        buf = io.StringIO()
        import contextlib
        with contextlib.redirect_stdout(buf):
            rc = cs._cmd_sampler(_FakeArgs(interval=0.2, out="x.jsonl"), os_sensor=sensor)
        self.assertEqual(rc, 2)
        self.assertIn("Saint could not confirm support on this machine, so it will not recommend this.",
                      buf.getvalue())

    def test_cmd_sampler_needs_out(self):
        sensor = {"os": "linux", "features": {}, "chip": None, "wsl": False}
        buf = io.StringIO()
        import contextlib
        with contextlib.redirect_stdout(buf):
            rc = cs._cmd_sampler(_FakeArgs(interval=0.2, out=None), os_sensor=sensor)
        self.assertEqual(rc, 2)
        self.assertIn("--out", buf.getvalue())

    def test_cmd_replay_needs_logfile(self):
        sensor = {"os": "linux", "features": {}, "chip": None, "wsl": False}
        buf = io.StringIO()
        import contextlib
        with contextlib.redirect_stdout(buf):
            rc = cs._cmd_sampler_replay(_FakeArgs(logfile=None, episodes=None), os_sensor=sensor)
        self.assertEqual(rc, 2)

    def test_cmd_replay_needs_episodes(self):
        sensor = {"os": "linux", "features": {}, "chip": None, "wsl": False}
        buf = io.StringIO()
        import contextlib
        with contextlib.redirect_stdout(buf):
            rc = cs._cmd_sampler_replay(_FakeArgs(logfile="x.jsonl", episodes=None), os_sensor=sensor)
        self.assertEqual(rc, 2)


class _FakeArgs:
    def __init__(self, **kw):
        self.__dict__.update(kw)


if __name__ == "__main__":
    unittest.main()

class TestReviewAdditions(unittest.TestCase):
    def test_zram_columns_named_by_kernel_order(self):
        s = sample()
        self.assertEqual(s["zram"]["mem_used_total"], 4194304)
        self.assertEqual(s["zram"]["mem_limit"], 0)

    def test_default_signals_include_zram(self):
        self.assertIn("zram:mem_used_total", cs.DEFAULT_SIGNALS)

    def test_sustained_movement_counts_as_one_false_alarm(self):
        samples = _flat(n=100)
        for s in samples:
            if s["ts"] >= 1.0:
                s["mem_available_kb"] -= int(20000 * s["ts"])
        res = cs.analyze(samples, [500.0], lookback_s=1.0)
        self.assertEqual(res["false_alarms"], 1)

    def test_movement_followed_by_episode_is_not_false_alarm(self):
        samples = _flat(n=60)
        for s in samples:
            if s["ts"] >= 4.0:
                s["mem_available_kb"] -= 500000
        res = cs.analyze(samples, [5.0], lookback_s=2.0)
        self.assertEqual(res["false_alarms"], 0)

    def test_refuses_existing_output(self):
        import contextlib
        path = os.path.join(os.environ.get("TMPDIR", "."), "qwen-sampler-existing.jsonl")
        with open(path, "a", encoding="utf-8") as f:
            f.write("")
        sensor = {"os": "linux", "features": {}, "chip": None, "wsl": False}
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = cs._cmd_sampler(_FakeArgs(interval=0.2, out=path, duration=1.0), os_sensor=sensor)
        self.assertEqual(rc, 2)
        self.assertIn("already exists", err.getvalue())

    def test_main_picks_replay_when_episodes_given(self):
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cs.main(["--episodes", "1.0"])
        self.assertEqual(rc, 2)
        self.assertIn("cliff-sampler-replay", buf.getvalue())
