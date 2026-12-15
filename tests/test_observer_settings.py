"""Tests for the overridable observer settings: SAINT_SESSIONS_DIR, SAINT_LAB_LOCK_FILE, SAINT_UNIT,
and the local session-label mapping (SAINT_SESSION_LABELS).
Fixtures live in temp dirs; the real home directory is never read."""
import importlib
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from saint_observer import observer as ob

SETTING_VARS = ("SAINT_SESSIONS_DIR", "SAINT_LAB_LOCK_FILE", "SAINT_UNIT", "SAINT_SESSION_LABELS", "XDG_CONFIG_HOME")


def clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in SETTING_VARS}
    env.update(extra)
    return mock.patch.dict(os.environ, env, clear=True)


class SessionsDirTests(unittest.TestCase):
    def test_default_when_unset(self):
        with clean_env():
            self.assertEqual(ob.sessions_dir(), ob.DEFAULT_SESSIONS)

    def test_env_override(self):
        with tempfile.TemporaryDirectory() as d, clean_env(SAINT_SESSIONS_DIR=d):
            self.assertEqual(ob.sessions_dir(), d)

    def test_empty_env_falls_back_to_default(self):
        with clean_env(SAINT_SESSIONS_DIR=""):
            self.assertEqual(ob.sessions_dir(), ob.DEFAULT_SESSIONS)

    def test_session_source_labels(self):
        with tempfile.TemporaryDirectory() as d, clean_env(SAINT_SESSIONS_DIR=d,
                                                           XDG_CONFIG_HOME=os.path.join(d, "noconf")):
            self.assertEqual(ob.session_source(), "none")             # empty dir
            open(os.path.join(d, "other.1"), "w").close()
            self.assertEqual(ob.session_source(), "direct")           # unmapped kind
            open(os.path.join(d, "chat.1"), "w").close()
            self.assertEqual(ob.session_source(), "chat")             # generic label passes through

    def test_missing_dir_is_none(self):
        with tempfile.TemporaryDirectory() as d, clean_env(SAINT_SESSIONS_DIR=os.path.join(d, "absent")):
            self.assertEqual(ob.session_source(), "none")


def touch(*paths):
    for p in paths:
        open(p, "w").close()


class SessionLabelMappingTests(unittest.TestCase):
    """Local session-label mapping: config present / absent / unknown raw name."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.sessions = os.path.join(self.tmp.name, "sessions")
        os.mkdir(self.sessions)
        self.cfg = os.path.join(self.tmp.name, "session-labels.conf")

    def tearDown(self):
        self.tmp.cleanup()   # only this test's own temp fixture

    def write_cfg(self, text):
        with open(self.cfg, "w") as f:
            f.write(text)

    def test_config_absent_uses_generic_vocabulary(self):
        with clean_env(SAINT_SESSIONS_DIR=self.sessions, SAINT_SESSION_LABELS=os.path.join(self.tmp.name, "absent.conf")):
            touch(os.path.join(self.sessions, "alpha.101"), os.path.join(self.sessions, "beta.102"))
            self.assertEqual(ob.session_source(), "direct")           # unknown raw names, no mapping
        with clean_env(SAINT_SESSIONS_DIR=self.sessions, XDG_CONFIG_HOME=os.path.join(self.tmp.name, "noconf")):
            self.assertEqual(ob.session_labels_file(),
                             os.path.join(self.tmp.name, "noconf", "saint-inference-tuner", "session-labels.conf"))
            self.assertEqual(ob.session_label_map(), {})

    def test_config_present_maps_raw_names(self):
        self.write_cfg("[session_labels]\nalpha = chat\nbeta = batch\n")
        with clean_env(SAINT_SESSIONS_DIR=self.sessions, SAINT_SESSION_LABELS=self.cfg):
            touch(os.path.join(self.sessions, "beta.7"))
            self.assertEqual(ob.session_source(), "batch")
            touch(os.path.join(self.sessions, "alpha.8"))
            self.assertEqual(ob.session_source(), "chat")             # file order = priority

    def test_unknown_name_falls_back(self):
        self.write_cfg("[session_labels]\nalpha = chat\n")
        with clean_env(SAINT_SESSIONS_DIR=self.sessions, SAINT_SESSION_LABELS=self.cfg):
            touch(os.path.join(self.sessions, "gamma.9"))
            self.assertEqual(ob.session_source(), "direct")           # not mapped
            touch(os.path.join(self.sessions, "idle.10"))
            self.assertEqual(ob.session_source(), "idle")             # generic label
            touch(os.path.join(self.sessions, "alpha.11"))
            self.assertEqual(ob.session_source(), "chat")             # mapped beats generic

    def test_raw_names_are_case_sensitive_and_bad_file_is_ignored(self):
        self.write_cfg("[session_labels]\nAlpha = chat\n")
        with clean_env(SAINT_SESSIONS_DIR=self.sessions, SAINT_SESSION_LABELS=self.cfg):
            touch(os.path.join(self.sessions, "alpha.1"))
            self.assertEqual(ob.session_source(), "direct")
        self.write_cfg("this is not ini [[[\n")
        with clean_env(SAINT_SESSIONS_DIR=self.sessions, SAINT_SESSION_LABELS=self.cfg):
            self.assertEqual(ob.session_label_map(), {})
            self.assertEqual(ob.session_source(), "direct")

    def test_record_field_name_unchanged(self):
        self.write_cfg("[session_labels]\nalpha = chat\n")
        with clean_env(SAINT_SESSIONS_DIR=self.sessions, SAINT_SESSION_LABELS=self.cfg):
            touch(os.path.join(self.sessions, "alpha.1"))
            sample = {"session_source": ob.session_source()}
            self.assertEqual(list(sample), ["session_source"])
            self.assertEqual(sample["session_source"], "chat")


class LabFlagTests(unittest.TestCase):
    def test_unset_is_false_and_no_default_path(self):
        with clean_env():
            self.assertIsNone(ob.lab_lock_file())
            self.assertFalse(ob.lab_flag())

    def test_existing_lock_file_sets_flag(self):
        with tempfile.TemporaryDirectory() as d, clean_env():
            p = os.path.join(d, "lab.lock")
            with mock.patch.dict(os.environ, {"SAINT_LAB_LOCK_FILE": p}):
                self.assertFalse(ob.lab_flag())                        # named but absent
                open(p, "w").close()
                self.assertTrue(ob.lab_flag())
                self.assertEqual(int(ob.lab_flag()), 1)

    def test_empty_env_is_false(self):
        with clean_env(SAINT_LAB_LOCK_FILE=""):
            self.assertFalse(ob.lab_flag())


class CliffWarningTests(unittest.TestCase):
    """zram cliff warning: pure logic + sysfs reads, findings only, no action taken."""

    def test_zram_warn_threshold(self):
        # 85% of the memory used in it is the cliff: above it, warn.
        self.assertFalse(ob.zram_warn(84 * 2**30, 100 * 2**30))
        self.assertTrue(ob.zram_warn(86 * 2**30, 100 * 2**30))
        self.assertTrue(ob.zram_warn(100 * 2**30, 100 * 2**30))

    def test_zram_warn_never_raises(self):
        for u, m in ((None, None), (None, 100 * 2**30), (5 * 2**30, None),
                     (0, 0), (-1, -1), ("x", 1), (float("nan"), 1)):
            self.assertIsInstance(ob.zram_warn(u, m), bool)

    def test_zram_warn_pct_matches_rule(self):
        self.assertEqual(ob.ZRAM_WARN_PCT, 85.0)

    def test_zram_used_and_memused_read_mm_stat(self):
        # Real mm_stat layout: orig_data_size compr_data_size mem_used_ram mem_used_swap
        # (space separated, positional). The observer convention reads the compressed
        # pool used (field 3, mem_used_ram) and the memory used in it (field 4).
        body = "%d %d %d %d\n" % (9 * 2**30, 4 * 2**30, 7 * 2**30, 0)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "mm_stat")
            with open(p, "w", encoding="utf-8") as f:
                f.write(body)
            with mock.patch.object(ob, "ZRAM_STAT", p):
                self.assertEqual(ob.zram_used_b(), 7 * 2**30)
                self.assertEqual(ob.zram_memused_b(), 0)
            with open(p, "w", encoding="utf-8") as f:
                f.write("garbage\n")
            with mock.patch.object(ob, "ZRAM_STAT", p):
                self.assertIsNone(ob.zram_used_b())
                self.assertIsNone(ob.zram_memused_b())

    def test_zram_used_none_when_no_sysfs(self):
        with mock.patch.object(ob, "ZRAM_STAT", "/nonexistent/zram/mm_stat"):
            self.assertIsNone(ob.zram_used_b())
            self.assertIsNone(ob.zram_memused_b())
            self.assertFalse(ob.zram_warn(None, None))

    def test_cliff_finding_never_raises(self):
        # cliff_finding returns a finding dict or None and never raises on bad input
        for bad in (None, [], [("x", 1)], [(0, 0)], [("a", "b", "c")]):
            try:
                r = ob.cliff_finding(samples=bad)
            except Exception as e:
                self.fail("cliff_finding raised on %r: %r" % (bad, e))
            self.assertTrue(r is None or isinstance(r, dict))

    def test_cliff_finding_returns_none_without_data(self):
        self.assertIsNone(ob.cliff_finding(samples=[]))


class UnitTests(unittest.TestCase):
    def tearDown(self):
        with clean_env():
            importlib.reload(ob)

    def test_unit_default_and_override(self):
        with clean_env():
            importlib.reload(ob)
            self.assertEqual(ob.UNIT, "qwen4.service")
        with clean_env(SAINT_UNIT="my-llama.service"):
            importlib.reload(ob)
            self.assertEqual(ob.UNIT, "my-llama.service")
            self.assertTrue(ob.UNIT_FILE.endswith("/.config/systemd/user/my-llama.service"))


if __name__ == "__main__":
    unittest.main()
