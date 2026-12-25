"""Phase 32 cliff32: the experimental latched combined-rate detector (item 32 follow-up).

Since Dec 16 2026 (CLIFF-DEFAULT-20261216-0742.md) the DEFAULT warn()/replay() are
the latched combined-rate rule too, with slightly lower floors (10/5 MiB/s); the
previous instantaneous 100/50 rule lives on as warn_classic()/replay_classic().
LatchedCliffWarn and replay_latched remain the opt-in experimental variant with
the cliff32 floors (15/10 MiB/s), tuned on the Dec 15 2026 crexp replay logs
(train: derived prefix sessions; held out: derived heavy sessions; see
CLIFF32-20261215-2249.md). These tests exercise the pure logic with synthetic
series only; the real-log numbers live in the reports, not here.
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
DT = 2           # sample interval in seconds, like the crexp logs


def ramp(n=30, start=1 * GIB, zr_mib=20, dr_mib=30, dt=DT):
    """Synthetic samples: zram rising at zr_mib MiB/s, cache draining at dr_mib
    MiB/s, one sample per dt seconds. Defaults exceed the latched floors
    (15 MiB/s fill, 10 MiB/s drain) but stay far below the shipped floors."""
    return [{"ts": i * dt,
             "zram_used_bytes": start + zr_mib * MIB * i * dt,
             "page_cache_bytes": 8 * GIB - dr_mib * MIB * i * dt}
            for i in range(n)]


def pulse_then_flat(n=40, pulse_at=10, pulse_len=3, dt=DT):
    """Quiet series with a short combined-rate pulse at pulse_at, then flat again:
    the shape that made the shipped 5-sample rule count episodes as missed."""
    out = []
    for i in range(n):
        if pulse_at <= i < pulse_at + pulse_len:
            z = 2 * GIB + 20 * MIB * (i - pulse_at + 1) * dt
            c = 8 * GIB - 30 * MIB * (i - pulse_at + 1) * dt
        else:
            z = 2 * GIB
            c = 8 * GIB
        out.append({"ts": i * dt, "zram_used_bytes": z, "page_cache_bytes": c})
    return out


def drain_only_noise(n=60, dt=DT, seed=7):
    """cr0-session shape: zram nearly flat (fill never reaches 15 MiB/s) while the
    page cache drain swings hard in both directions. The combined rule must stay
    silent; the drain alone is not the signal."""
    import random
    rng = random.Random(seed)
    out = []
    for i in range(n):
        out.append({"ts": i * dt,
                    "zram_used_bytes": int(1.8 * GIB) + rng.randint(-2 * MIB, 2 * MIB),
                    "page_cache_bytes": int(8 * GIB) + rng.randint(-150 * MIB, 150 * MIB)})
    return out


class LatchedWarnTests(unittest.TestCase):
    def test_combined_rates_below_classic_floor_still_trigger(self):
        # 20 MiB/s fill + 30 MiB/s drain: the classic 100/50 rule stays silent,
        # the default warn() (latched combined, 10/5 floors) and the
        # experimental detector both fire once the window fills
        samples = ramp()
        self.assertFalse(cw.warn_classic(samples)["warn"])
        self.assertTrue(cw.warn(samples)["warn"])
        det = cw.LatchedCliffWarn()
        states = [det.update(s)["warn"] for s in samples]
        self.assertTrue(any(states), "latched detector should fire below the classic floors")

    def test_latch_stays_active_after_rates_fall_back(self):
        samples = pulse_then_flat()          # pulse at samples 10-12, flat after
        det = cw.LatchedCliffWarn()
        states = [det.update(s)["warn"] for s in samples]
        self.assertTrue(any(states[10:13]), "pulse should trigger")
        self.assertTrue(states[33], "warning should still be latched well after the pulse")

    def test_latch_expires(self):
        samples = pulse_then_flat(n=400, pulse_at=10, pulse_len=3, dt=DT)
        det = cw.LatchedCliffWarn()
        states = [det.update(s)["warn"] for s in samples]
        # last pulse sample is 12 (t=24 s); 120 s later (t>=144 s, index 72+) it
        # must be inactive again
        self.assertFalse(any(states[80:]), "latch should expire after latch_s")

    def test_no_timestamps_stays_silent(self):
        # like the shipped warn(), the rates need timestamps: without them the
        # detector cannot rate and must stay quiet, never raise
        det = cw.LatchedCliffWarn()
        flat_ = [{"zram_used_bytes": 2 * GIB + 20 * MIB * (i + 1) * DT,
                  "page_cache_bytes": 8 * GIB - 30 * MIB * (i + 1) * DT}
                 for i in range(10)]
        for s in flat_:
            self.assertFalse(det.update(s)["warn"])

    def test_drain_noise_without_fill_stays_silent(self):
        det = cw.LatchedCliffWarn()
        for s in drain_only_noise():
            res = det.update(s)
            self.assertFalse(res["warn"], res)

    def test_garbage_samples_never_raise(self):
        det = cw.LatchedCliffWarn()
        for bad in ([], None, {"ts": None}, {"zram_used_bytes": "x"},
                    {"ts": "not a time", "zram_used_bytes": 1, "page_cache_bytes": 2}):
            res = det.update(bad)
            self.assertIn("warn", res)
            self.assertIsInstance(res["warn"], bool)


class ReplayLatchedTests(unittest.TestCase):
    def _with_episode(self, samples, at):
        out = [dict(s) for s in samples]
        ttft = [0.6] * len(out)
        ttft[at] = 3.5
        for s, t in zip(out, ttft):
            s["ttft_s"] = t
        return out

    def test_replay_counts_early(self):
        # pulse at 10-12, episode at 20: latched warning active, first fired
        # before the level threshold (zram never reaches 6 GiB here)
        r = cw.replay_latched(self._with_episode(pulse_then_flat(), 20))
        self.assertEqual(r["episodes"], 1, r)
        self.assertEqual(r["early"], 1, r)
        self.assertEqual(r["false_alarms"], 0, r)
        self.assertEqual(r["detector"], "latched-combined", r)

    def test_replay_marks_active_after_level_as_late(self):
        # zram already above the level threshold before the rates reach the
        # floors: the first firing is not earlier than the level thresholds
        samples = ramp(n=60, start=5.9 * GIB, zr_mib=5, dr_mib=5)
        for s in samples[20:]:
            s["zram_used_bytes"] = 5.9 * GIB + 20 * MIB * (s["ts"] - 20 * DT)
            s["page_cache_bytes"] = 8 * GIB - 30 * MIB * (s["ts"] - 20 * DT)
        r = cw.replay_latched(self._with_episode(samples, 40))
        self.assertEqual(r["early"], 0, r)
        self.assertEqual(r["late"], 1, r)

    def test_replay_false_alarm(self):
        r = cw.replay_latched(pulse_then_flat(), span_s=3600)
        self.assertEqual(r["false_alarms"], 1, r)
        self.assertGreater(r["fa_per_24h"], cw.FA_RATE_PER_24H)
        self.assertFalse(r["kept"])

    def test_replay_empty(self):
        r = cw.replay_latched([])
        self.assertEqual(r["episodes"], 0)
        self.assertFalse(r["kept"])
        self.assertTrue(r["reasons"])

    def test_matches_acceptance_scoring_of_shipped_replay(self):
        # same scoring shape as replay(): episode early only when the warning is
        # active at the episode and fired before the level crossing
        samples = self._with_episode(pulse_then_flat(), 20)
        r2 = cw.replay_latched(samples, threshold_b=6 * GIB)
        self.assertTrue(r2["kept"], r2["reasons"])


class CmdLatchedTests(unittest.TestCase):
    def test_experimental_flag_prints_both_detectors(self):
        import io, contextlib, tempfile
        fd, path = tempfile.mkstemp(suffix=".jsonl", dir=os.environ.get("TMPDIR", "."))
        with os.fdopen(fd, "w") as f:
            for s in self._log_samples():
                f.write(json.dumps(s) + "\n")
        a = types.SimpleNamespace(logfile=path, json=False, experimental_latched=True)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cw.cmd_cliff_replay(a)
        out = buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn("experimental latched detector", out)
        self.assertIn("verdict (experimental)", out)

    def _log_samples(self):
        ttft = [0.6] * 40
        ttft[20] = 3.5
        out = []
        for i, s in enumerate(pulse_then_flat()):
            d = dict(s)
            d["ttft_s"] = ttft[i]
            out.append(d)
        return out


if __name__ == "__main__":
    unittest.main()
