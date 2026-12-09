"""Tests for the never-delete archive rotation. All in temp dirs; no real logs are touched."""
import gzip
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from saint_observer import logrotate as lr


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.logs = os.path.join(self.tmp.name, "logs"); os.mkdir(self.logs)
        self.arch = os.path.join(self.tmp.name, "archive"); os.mkdir(self.arch)
        self.live = os.path.join(self.logs, "qwen4.llama.log")
        self.write(self.live, b"live log content\n" * 50)
        self.prev = os.path.join(self.logs, "qwen4.llama.log.20261208T060000-0700.prev")
        self.write(self.prev, b"old run log\n" * 500)

    def tearDown(self):
        self.tmp.cleanup()   # temp fixture only

    def write(self, p, b):
        with open(p, "wb") as f: f.write(b)

    def rotate(self, **kw):
        kw.setdefault("no_mount", True)
        return lr.run_rotation(self.logs, archive_dirs=kw.pop("dirs", [self.arch]),
                               require_mount=not kw.pop("no_mount"), **kw)


class TestRotation(Base):
    def test_target_available_verified_default_keeps_local(self):
        r = self.rotate()
        self.assertEqual(r["results"][0]["status"], "verified-kept-locally")
        arc = os.path.join(self.arch, os.path.basename(self.prev) + ".gz")
        self.assertTrue(os.path.exists(arc))
        self.assertEqual(lr.sha256(arc), lr.sha256(self.prev + ".gz"))
        self.assertTrue(os.path.exists(self.prev))            # default: nothing removed
        with gzip.open(arc, "rb") as f:
            self.assertEqual(f.read(), b"old run log\n" * 500)

    def test_target_available_remove_verified_is_a_move(self):
        r = self.rotate(remove_verified=True)
        self.assertEqual(r["results"][0]["status"], "moved-to-archive")
        self.assertFalse(os.path.exists(self.prev))
        self.assertFalse(os.path.exists(self.prev + ".gz"))
        self.assertTrue(os.path.exists(os.path.join(self.arch, os.path.basename(self.prev) + ".gz")))
        self.assertTrue(os.path.exists(self.live))             # live log untouched

    def test_target_missing_holds_locally(self):
        r = self.rotate(dirs=[os.path.join(self.tmp.name, "not-there")])
        self.assertEqual(r["results"][0]["status"], "held")
        self.assertTrue(os.path.exists(self.prev))
        self.assertEqual(r["reachable_targets"], [])

    def test_mount_check_rejects_plain_dir_and_holds(self):
        orig = lr.is_mounted_target
        lr.is_mounted_target = lambda p: False          # simulate "target not mounted"
        try:
            r = self.rotate(no_mount=False)
        finally:
            lr.is_mounted_target = orig
        self.assertEqual(r["reachable_targets"], [])
        self.assertEqual(r["results"][0]["status"], "held")
        self.assertTrue(os.path.exists(self.prev))

    def test_mount_check_accepts_mounted_target(self):
        orig = lr.is_mounted_target
        lr.is_mounted_target = lambda p: True
        try:
            r = self.rotate(no_mount=False)
        finally:
            lr.is_mounted_target = orig
        self.assertEqual(r["reachable_targets"], [self.arch])
        self.assertEqual(r["results"][0]["status"], "verified-kept-locally")

    def test_checksum_mismatch_keeps_local(self):
        arc = os.path.join(self.arch, os.path.basename(self.prev) + ".gz")
        self.write(arc, b"something else")                     # name taken by different content
        r = self.rotate(remove_verified=True)
        self.assertNotIn(r["results"][0]["status"], ("moved-to-archive",))
        self.assertTrue(os.path.exists(self.prev))
        with open(arc, "rb") as f: self.assertEqual(f.read(), b"something else")   # not overwritten

    def test_corrupt_copy_is_detected(self):
        real_sha = lr.sha256
        def fake_sha(path):   # archive-side copy reads back wrong
            return "0" * 64 if (self.arch + os.sep) in path else real_sha(path)
        lr.sha256 = fake_sha
        try:
            r = self.rotate(remove_verified=True)
        finally:
            lr.sha256 = real_sha
        self.assertNotEqual(r["results"][0]["status"], "moved-to-archive")
        self.assertTrue(os.path.exists(self.prev))

    def test_threshold_alert(self):
        r = self.rotate(threshold_mib=0.0001)
        self.assertTrue(r["alert"])
        self.assertTrue(any(m.startswith("ALERT") for m in r["messages"]))
        self.assertTrue(os.path.exists(self.prev))             # alert never deletes

    def test_no_alert_below_threshold(self):
        self.assertFalse(self.rotate(threshold_mib=512)["alert"])

    def test_dry_run_changes_nothing(self):
        before = sorted(os.listdir(self.logs))
        self.rotate(dry_run=True, remove_verified=True)
        self.assertEqual(sorted(os.listdir(self.logs)), before)
        self.assertEqual(os.listdir(self.arch), [])

    def test_live_log_never_touched(self):
        with open(self.live, "rb") as f: before = f.read()
        self.rotate(remove_verified=True)
        with open(self.live, "rb") as f: self.assertEqual(f.read(), before)

    def test_idempotent_second_run(self):
        self.rotate(); r = self.rotate()
        self.assertEqual(r["results"][0]["status"], "verified-kept-locally")


if __name__ == "__main__":
    unittest.main()


class TestLocalConfig(Base):
    def cfg(self, text):
        p = os.path.join(self.tmp.name, "rotate-logs.conf")
        self.write(p, text.encode())
        return p

    def call(self, *args, env=None):
        import contextlib
        import io
        e = dict(os.environ)
        for k in ("SAINT_REMOVE_VERIFIED", "SAINT_ARCHIVE_DIRS", "SAINT_LOG_DIR", "SAINT_ROTATE_CONFIG", "XDG_CONFIG_HOME"):
            e.pop(k, None)
        e["XDG_CONFIG_HOME"] = os.path.join(self.tmp.name, "noconf")
        e.update(env or {})
        old = dict(os.environ); os.environ.clear(); os.environ.update(e)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                return lr.main(list(args))
        finally:
            os.environ.clear(); os.environ.update(old)

    def base_args(self):
        return ["--log-dir", self.logs, "--archive-dir", self.arch, "--no-mount-check"]

    def test_default_keeps_both_copies(self):
        self.call(*self.base_args())
        self.assertTrue(os.path.exists(self.prev))

    def test_config_file_enables_move(self):
        c = self.cfg("[rotate-logs]\nremove_verified = true\n")
        self.call(*self.base_args(), "--config", c)
        self.assertFalse(os.path.exists(self.prev))

    def test_config_file_false_keeps(self):
        c = self.cfg("[rotate-logs]\nremove_verified = false\n")
        self.call(*self.base_args(), "--config", c)
        self.assertTrue(os.path.exists(self.prev))

    def test_env_enables_move_and_env_overrides_config(self):
        self.call(*self.base_args(), env={"SAINT_REMOVE_VERIFIED": "1"})
        self.assertFalse(os.path.exists(self.prev))

    def test_env_false_overrides_config_true(self):
        self.write(self.prev, b"x" * 10)
        c = self.cfg("[rotate-logs]\nremove_verified = true\n")
        self.call(*self.base_args(), "--config", c, env={"SAINT_REMOVE_VERIFIED": "0"})
        self.assertTrue(os.path.exists(self.prev))
