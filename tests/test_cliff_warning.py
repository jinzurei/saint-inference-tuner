"""Phase 32 cliff early warning: pure logic, offline replay.

Since Dec 16 2026 (CLIFF-DEFAULT-20261216-0742.md) the default warn()/replay()
are the latched combined-rate rule; the previous instantaneous 100/50 rule is
kept as warn_classic()/replay_classic() and these tests cover both.
"""
import json
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from saint_observer import cliff_warning as cw

GIB = 1024 ** 3
MIB = 1024 ** 2
DT = 10          # sample interval in seconds
ZRAM_MIN = 100 * MIB    # classic rule zram fill rate minimum
CACHE_MIN = 50 * MIB    # classic rule page cache drain minimum


def ramp(n=30, start=1 * GIB, rate_bps=ZRAM_MIN, cache=None, ttft=None, dt=DT):
    """Synthetic samples: zram rising linearly, one per dt seconds.

    The default zram rate is the classic minimum (100 MiB/s); with the default
    cache drain (50 MiB/s) that is the classic combined minimum signal, so the
    classic rule warns as soon as the window fills, before the level threshold
    is crossed.
    """
    c = [8 * GIB - CACHE_MIN * i * dt for i in range(n)] if cache is None else cache
    out = []
    for i in range(n):
        s = {"ts": i * dt, "zram_used_bytes": start + rate_bps * i * dt,
             "page_cache_bytes": c[i] if i < len(c) else c[-1]}
        if ttft is not None:
            s["ttft_s"] = ttft[i] if i < len(ttft) else ttft[-1]
        out.append(s)
    return out


def flat(n=30, z=4 * GIB, c=8 * GIB):
    """Steady state: zram and cache flat, no warning."""
    return [{"ts": i * DT, "zram_used_bytes": z, "page_cache_bytes": c} for i in range(n)]


def noisy(n=60, z=4 * GIB, c=8 * GIB, seed=7):
    """Noisy series: small jitter around steady state, no warning."""
    import random
    rng = random.Random(seed)
    out = []
    for i in range(n):
        out.append({"ts": i * DT,
                    "zram_used_bytes": z + rng.randint(-50 * MIB, 50 * MIB),
                    "page_cache_bytes": c + rng.randint(-50 * MIB, 50 * MIB)})
    return out


def rising_then_jump(n=200, jump_at=150):
    """Rising zram ramp with the combined minimum signal that warns early, then one
    ttft slowdown episode after the level threshold was already crossed."""
    ttft = [1.1] * n
    ttft[jump_at] = 3.5
    return ramp(n=n, start=1 * GIB, rate_bps=ZRAM_MIN, ttft=ttft)


class PureFunctionTests(unittest.TestCase):
    """The classic instantaneous rule (previous default)."""

    def test_rising_zram_warns(self):
        r = cw.warn_classic(ramp())
        self.assertTrue(r["warn"], r)
        self.assertGreaterEqual(r["zram_rate_bps"], ZRAM_MIN)

    def test_steady_state_does_not_warn(self):
        r = cw.warn_classic(flat())
        self.assertFalse(r["warn"], r)

    def test_extreme_fill_rate_alone_warns(self):
        # 6x the minimum zram rate warns on its own, without the cache signal
        r = cw.warn_classic(ramp(rate_bps=6 * ZRAM_MIN))
        self.assertTrue(r["warn"], r)

    def test_cache_drain_rate_reported(self):
        # cache draining at the minimum alongside the zram minimum: drain rate is reported
        samples = [{"ts": i * DT, "zram_used_bytes": 1 * GIB + ZRAM_MIN * i * DT,
                    "page_cache_bytes": 8 * GIB - CACHE_MIN * i * DT} for i in range(30)]
        r = cw.warn_classic(samples)
        self.assertTrue(r["warn"], r)
        self.assertIsNotNone(r["drain_rate_bps"], r)
        self.assertGreaterEqual(r["drain_rate_bps"], CACHE_MIN)

    def test_never_raises_on_garbage(self):
        for bad in ([], [None], [{"ts": None}], [{"zram_used_bytes": "x"}],
                    [{"ts": "not a time", "zram_used_bytes": 1, "page_cache_bytes": 2}],
                    [{"ts": 0, "zram_used_bytes": 0, "page_cache_bytes": 0}]):
            r = cw.warn_classic(bad)
            self.assertIn("warn", r)
            self.assertIsInstance(r["warn"], bool)

    def test_lead_time_none_when_no_warning(self):
        self.assertIsNone(cw.lead_time(flat()))

    def test_lead_time_positive_when_warning_precedes_jump(self):
        samples = rising_then_jump()
        lt = cw.lead_time(samples)
        self.assertIsNotNone(lt, "warning should fire before the ttft jump")
        self.assertGreaterEqual(lt, 0)


class DefaultWarnTests(unittest.TestCase):
    """The current default: latched combined rates, with the replay-backed 300 s latch."""

    def test_fires_below_classic_floors(self):
        # 20 MiB/s fill + 30 MiB/s drain: the classic rule is silent, the default warns
        samples = [{"ts": i * 2, "zram_used_bytes": 1 * GIB + 20 * MIB * i * 2,
                    "page_cache_bytes": 8 * GIB - 30 * MIB * i * 2} for i in range(30)]
        self.assertFalse(cw.warn_classic(samples)["warn"])
        r = cw.warn(samples)
        self.assertTrue(r["warn"], r)
        self.assertTrue(r["triggered"], r)

    def test_latch_keeps_warning_active_after_rates_fall_back(self):
        # a 3-sample combined pulse, then flat: the instantaneous window falls
        # back, the default warning stays active while the latch lasts
        out = []
        for i in range(40):
            if 10 <= i < 13:
                z = 2 * GIB + 20 * MIB * (i - 9) * 2
                c = 8 * GIB - 30 * MIB * (i - 9) * 2
            else:
                z, c = 2 * GIB, 8 * GIB
            out.append({"ts": i * 2, "zram_used_bytes": z, "page_cache_bytes": c})
        self.assertFalse(cw.warn_classic(out)["warn"])
        r = cw.warn(out)
        self.assertTrue(r["warn"], r)
        self.assertGreater(r["latched_s"], 0.0, r)

    def test_latch_covers_recorded_long_gap_and_then_expires(self):
        out = []
        for i in range(200):
            if 10 <= i < 13:
                z = 2 * GIB + 20 * MIB * (i - 9) * 2
                c = 8 * GIB - 30 * MIB * (i - 9) * 2
            else:
                z, c = 2 * GIB, 8 * GIB
            out.append({"ts": i * 2, "zram_used_bytes": z, "page_cache_bytes": c})

        det = cw.CliffWarn()
        results = [det.update(sample) for sample in out]
        fire_i = max(i for i, result in enumerate(results) if result["triggered"])
        self.assertTrue(results[fire_i + 150]["warn"], "warning should persist for 300 seconds")
        self.assertFalse(results[fire_i + 151]["warn"], "warning should expire after 300 seconds")

    def test_ttft_jump_without_preceding_memory_signal_does_not_warn(self):
        samples = flat(n=6)
        for sample in samples:
            sample["ttft_s"] = 1.0
        samples[-1]["ttft_s"] = 20.0
        r = cw.replay(samples)
        self.assertEqual(r["episodes"], 1, r)
        self.assertEqual(r["early"], 0, r)
        self.assertEqual(r["missed"], 1, r)
        self.assertEqual(r["false_alarms"], 0, r)

    def test_drain_only_noise_stays_silent(self):
        import random
        rng = random.Random(7)
        samples = [{"ts": i * 2,
                    "zram_used_bytes": int(1.8 * GIB) + rng.randint(-2 * MIB, 2 * MIB),
                    "page_cache_bytes": int(8 * GIB) + rng.randint(-150 * MIB, 150 * MIB)}
                   for i in range(60)]
        self.assertFalse(cw.warn(samples)["warn"], "drain noise without fill must stay silent")

    def test_never_raises_on_garbage(self):
        for bad in ([], [None], [{"ts": None}], [{"zram_used_bytes": "x"}],
                    [{"ts": "not a time", "zram_used_bytes": 1, "page_cache_bytes": 2}]):
            r = cw.warn(bad)
            self.assertIn("warn", r)
            self.assertIsInstance(r["warn"], bool)
            self.assertIsInstance(r["triggered"], bool)

    def test_default_replay_counts_episode_during_latch_as_early(self):
        # combined pulse at 10-12, ttft jump at 20: the latch is still active at
        # the episode; the classic instantaneous rule misses it
        out = []
        ttft = [0.6] * 40
        ttft[20] = 3.5
        for i in range(40):
            if 10 <= i < 13:
                z = 2 * GIB + 20 * MIB * (i - 9) * 2
                c = 8 * GIB - 30 * MIB * (i - 9) * 2
            else:
                z, c = 2 * GIB, 8 * GIB
            out.append({"ts": i * 2, "zram_used_bytes": z,
                        "page_cache_bytes": c, "ttft_s": ttft[i]})
        r = cw.replay(out)
        self.assertEqual(r["episodes"], 1, r)
        self.assertEqual(r["early"], 1, r)
        self.assertEqual(r["false_alarms"], 0, r)
        self.assertEqual(r["detector"], "latched-combined", r)
        rc = cw.replay_classic(out)
        self.assertEqual(rc["early"], 0, rc)
        self.assertEqual(rc["missed"], 1, rc)

    def test_default_replay_empty(self):
        r = cw.replay([])
        self.assertEqual(r["episodes"], 0)
        self.assertFalse(r["kept"])
        self.assertTrue(r["reasons"])
        rc = cw.replay_classic([])
        self.assertEqual(rc["episodes"], 0)
        self.assertFalse(rc["kept"])


class ReplayTests(unittest.TestCase):
    """The classic replay scoring (previous default), kept for comparison."""

    def test_replay_counts_episodes_and_false_alarms(self):
        samples = rising_then_jump()
        r = cw.replay_classic(samples)
        self.assertEqual(r["episodes"], 1, r)
        self.assertEqual(r["false_alarms"], 0, r)
        self.assertGreaterEqual(r["early"], 1, r)
        self.assertTrue(r["kept"], r["reasons"])

    def test_acceptance_rule_keeps_earlier_warning(self):
        r = cw.replay_classic(rising_then_jump())
        self.assertTrue(r["kept"], r["reasons"])
        self.assertEqual(r["reasons"], [], r)

    def test_acceptance_rule_rejects_late_warning(self):
        # ttft jumps at sample 5, before the warning has any history: not early
        n = 40
        ttft = [1.1] * n
        ttft[5] = 3.5
        r = cw.replay_classic(ramp(n=n, start=1 * GIB, rate_bps=10 * MIB, ttft=ttft),
                              zram_rate_min=100 * MIB)
        # slow ramp never warns early enough; either late or kept False
        self.assertTrue(r["early"] == 0 or not r["kept"])

    def test_no_episodes_is_not_kept(self):
        r = cw.replay_classic(flat())
        self.assertFalse(r["kept"])
        self.assertTrue(any("no ttft slowdown episodes" in x for x in r["reasons"]))

    def test_false_alarm_rate_counted(self):
        # warning fires but no ttft jump ever follows: one false alarm over a 12 h span
        r = cw.replay_classic(ramp(n=30), span_s=12 * 3600)   # 12 h span, 1 false alarm -> 2 per 24 h
        self.assertEqual(r["false_alarms"], 1)
        self.assertGreater(r["fa_per_24h"], cw.FA_RATE_PER_24H)
        self.assertFalse(r["kept"])

    def test_replay_on_empty_samples(self):
        r = cw.replay_classic([])
        self.assertEqual(r["episodes"], 0)
        self.assertFalse(r["kept"])
        self.assertTrue(r["reasons"])


class ParseLogTests(unittest.TestCase):
    def test_parse_json_lines(self):
        import tempfile
        fd, path = tempfile.mkstemp(suffix=".jsonl", dir=os.environ.get("TMPDIR", "."))
        try:
            with os.fdopen(fd, "w") as f:
                f.write(json.dumps({"ts": 0, "zram_used_bytes": GIB, "page_cache_bytes": 8 * GIB}) + "\n")
                f.write("not json\n")
                f.write(json.dumps({"ts": 10, "zram_used_bytes": 2 * GIB, "page_cache_bytes": 7 * GIB}) + "\n")
            recs = cw.parse_log(path)
            self.assertEqual(len(recs), 2)
            self.assertEqual(recs[0]["zram_used_bytes"], GIB)
        finally:
            os.close(fd) if False else None  # file left in place per the no-delete rule

    def test_parse_json_array(self):
        import tempfile
        fd, path = tempfile.mkstemp(suffix=".json", dir=os.environ.get("TMPDIR", "."))
        try:
            with os.fdopen(fd, "w") as f:
                f.write(json.dumps([{"ts": 0, "zram_used_bytes": GIB}, {"ts": 10, "zram_used_bytes": 2 * GIB}]))
            recs = cw.parse_log(path)
            self.assertEqual(len(recs), 2)
        finally:
            os.close(fd) if False else None


class CmdTests(unittest.TestCase):
    def test_missing_logfile_explains(self):
        a = types.SimpleNamespace(logfile=None, json=False)
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cw.cmd_cliff_replay(a)
        self.assertEqual(rc, 2)
        self.assertIn("needs a log file", buf.getvalue())

    def test_unreadable_path_reports_cannot_read(self):
        a = types.SimpleNamespace(logfile="/nonexistent/cliff-replay-target.jsonl", json=False)
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            rc = cw.cmd_cliff_replay(a)
        self.assertEqual(rc, 2)
        self.assertIn("cannot read", buf.getvalue())

    def test_json_flag_emits_json(self):
        import tempfile
        fd, path = tempfile.mkstemp(suffix=".jsonl", dir=os.environ.get("TMPDIR", "."))
        try:
            with os.fdopen(fd, "w") as f:
                f.write(json.dumps({"ts": 0, "zram_used_bytes": GIB, "page_cache_bytes": 8 * GIB}) + "\n")
                f.write(json.dumps({"ts": 10, "zram_used_bytes": 2 * GIB, "page_cache_bytes": 7 * GIB}) + "\n")
            a = types.SimpleNamespace(logfile=path, json=True)
            import io, contextlib
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cw.cmd_cliff_replay(a)
            self.assertEqual(rc, 0)
            d = json.loads(buf.getvalue())
            for key in ("episodes", "early", "late", "missed", "false_alarms", "kept", "reasons"):
                self.assertIn(key, d)
            self.assertIn("previous_default", d)
        finally:
            os.close(fd) if False else None


class PlatformSkipTests(unittest.TestCase):
    def test_non_linux_returns_explanation(self):
        import saint_observer.cliff_warning as m
        orig = m.sys.platform
        try:
            m.sys.platform = "win32"
            note = m.platform_note()
            self.assertIsNotNone(note)
            self.assertIn("not supported here", note)
            self.assertIn("Windows", note)
            line = m.observer_finding_line()
            self.assertIsNotNone(line)
            self.assertIn("not supported here", line)
        finally:
            m.sys.platform = orig

    def test_linux_returns_none(self):
        import saint_observer.cliff_warning as m
        if not sys.platform.startswith("linux"):
            self.skipTest("not linux")
        self.assertIsNone(m.platform_note())
        self.assertIsNone(m.observer_finding_line())


class ReviewFixTests(unittest.TestCase):
    """Review fixes: offline replay runs on every OS; unknown OS is not called Windows."""

    def test_replay_runs_on_simulated_windows(self):
        import io, json, os, tempfile
        from contextlib import redirect_stdout
        import saint_observer.cliff_warning as m
        d = tempfile.mkdtemp(prefix="cliff-review-", dir=os.environ.get("TMPDIR"))
        path = os.path.join(d, "log.jsonl")
        with open(path, "w") as f:
            for i in range(6):
                f.write(json.dumps({"ts": i * 10, "zram_used_bytes": 1e9 + i * 2e9, "page_cache_bytes": 8e9 - i * 1e9}) + "\n")
        orig = m.sys.platform
        buf = io.StringIO()
        try:
            m.sys.platform = "win32"
            with redirect_stdout(buf):
                rc = m.cmd_cliff_replay(types.SimpleNamespace(logfile=path, json=True))
        finally:
            m.sys.platform = orig
        self.assertEqual(rc, 0)
        self.assertIn("episodes", json.loads(buf.getvalue()))

    def test_unknown_os_note_does_not_claim_windows(self):
        from unittest import mock
        import saint_observer.cliff_warning as m
        from saint_observer import oslayer
        orig = m.sys.platform
        try:
            m.sys.platform = "sunos5"
            with mock.patch.object(oslayer, "detect", lambda *a, **k: {"os": "unknown"}):
                note = m.platform_note()
        finally:
            m.sys.platform = orig
        self.assertIn("could not confirm", note)
        self.assertIn("Windows:", note)
        self.assertNotIn("Saint detected Windows", note)


if __name__ == "__main__":
    unittest.main(verbosity=2)