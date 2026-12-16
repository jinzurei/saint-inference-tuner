import json
import os
import sys
import tempfile
import unittest

from saint_observer import restart_manager as rmod


class FakeProc(object):
    def __init__(self, pid):
        self.pid, self.code = pid, None

    def poll(self):
        return self.code


class Rig(object):
    def __init__(self, approve=True):
        self.next_pid, self.starts, self.kills, self.answers = 1000, {}, [], approve
        self.asked = []
        self.t = 0.0

    def popen(self, argv, **kw):
        self.next_pid += 1
        p = FakeProc(self.next_pid)
        self.starts[p.pid] = 5000 + p.pid
        self.procs = getattr(self, "procs", {})
        self.procs[p.pid] = p
        return p

    def kill(self, pid, sig):
        self.kills.append((pid, sig))
        self.procs[pid].code = 0

    def approve(self, text):
        self.asked.append(text)
        return self.answers

    def clock(self):
        self.t += 1.0
        return self.t

    def mgr(self):
        d = os.path.join(tempfile.mkdtemp(prefix="saint-rm-"), "run")
        print("kept restart-manager test directory: " + os.path.dirname(d), file=sys.stderr)
        return rmod.RestartManager(d, self.approve, popen=self.popen, start_time=lambda pid: self.starts.get(pid),
                                   kill=self.kill, healthy=lambda url: True, clock=self.clock, sleep=lambda s: None,
                                   geteuid=lambda: 1000, environ={})


ARGV = ["llama-server", "-m", "m.gguf", "--port", "18190"]


class RestartManagerTests(unittest.TestCase):
    def test_start_needs_approval(self):
        rig = Rig(approve=False)
        m = rig.mgr()
        with self.assertRaises(rmod.NotApproved):
            m.start(ARGV, {}, 18190, "cand", "test")
        self.assertEqual(rig.starts, {})

    def test_start_stop_own_process(self):
        rig = Rig()
        m = rig.mgr()
        h = m.start(ARGV, {"LLAMA_MOE_CACHE_DIRECT_IO": "1"}, 18190, "cand", "test")
        self.assertTrue(m.owns(h))
        m.stop(h)
        self.assertEqual(rig.kills[0][0], h.pid)
        self.assertFalse(m.owns(h))

    def test_refuses_foreign_or_reused_pid(self):
        rig = Rig()
        m = rig.mgr()
        h = m.start(ARGV, {}, 18190, "cand", "test")
        rig.starts[h.pid] = 1  # same pid, different process now
        with self.assertRaises(rmod.NotOurs):
            m.stop(h)
        foreign = rmod.Handle(FakeProc(4242), ARGV, {}, 18080, "jin", "x", 7, 0)
        with self.assertRaises(rmod.NotOurs):
            m.stop(foreign)
        self.assertEqual(rig.kills, [])

    def test_restart_skipped_when_not_worth_it(self):
        rig = Rig()
        m = rig.mgr()
        h = m.start(ARGV, {}, 18190, "cand", "test")
        self.assertIsNone(m.restart(h, ARGV + ["--spec-draft-n-max", "3"], {}, "k", predicted_gain_s=2, restart_cost_s=9))
        self.assertTrue(m.owns(h))

    def test_restart_declined_leaves_server(self):
        rig = Rig()
        m = rig.mgr()
        h = m.start(ARGV, {}, 18190, "cand", "test")
        rig.answers = False
        with self.assertRaises(rmod.NotApproved):
            m.restart(h, ARGV, {}, "k")
        self.assertTrue(m.owns(h))
        self.assertEqual(rig.kills, [])

    def test_restart_shows_diff_and_journal_is_append_only(self):
        rig = Rig()
        m = rig.mgr()
        h = m.start(ARGV, {}, 18190, "cand", "test")
        h2 = m.restart(h, ARGV + ["--spec-draft-n-max", "3"], {}, "k", predicted_gain_s=30, restart_cost_s=9)
        self.assertIn("--spec-draft-n-max 3", rig.asked[-1])
        self.assertNotEqual(h2.pid, h.pid)
        with open(m.journal) as f:
            events = [json.loads(l)["event"] for l in f]
        self.assertEqual(events, ["started", "healthy", "stopped", "started", "healthy"])

    def test_acceptance_measurements_are_append_only_and_latest_is_read(self):
        rig = Rig()
        m = rig.mgr()
        m.record_acceptance(0.4, "prometheus", accepted_tokens=4, draft_tokens=10)
        m.record_acceptance(0.7, "timing log", accepted_tokens=7, draft_tokens=10)
        self.assertEqual(m.latest_acceptance(), {
            "acceptance_rate": 0.7, "source": "journal",
            "measurement_source": "timing log", "accepted_tokens": 7,
            "draft_tokens": 10})
        with open(m.journal, encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle]
        self.assertEqual([row["event"] for row in rows],
                         ["draft_acceptance", "draft_acceptance"])

    def test_refuses_root(self):
        with self.assertRaises(Exception):
            rmod.RestartManager(os.path.join(tempfile.mkdtemp(), "r"), lambda t: True, geteuid=lambda: 0)

    def test_run_dir_must_be_fresh(self):
        d = tempfile.mkdtemp(prefix="saint-rm-")
        print("kept restart-manager test directory: " + d, file=sys.stderr)
        with self.assertRaises(OSError):
            rmod.RestartManager(d, lambda t: True, geteuid=lambda: 1000)


if __name__ == "__main__":
    unittest.main()
