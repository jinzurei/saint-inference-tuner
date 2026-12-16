"""The once command prints complete per-feature OS notes on simulated platforms.

Windows and macOS are simulated only; these tests do not claim either was tested
on real hardware.
"""
import contextlib
import io
import json
import os
import sys
import unittest
from unittest import mock

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import adapters, cli, observer, oslayer


PLATFORMS = {
    "linux": ("Linux", "x86_64", "linux", "Saint detected Linux."),
    "windows": ("Windows", "x86_64", "win32", "Saint detected Windows."),
    "macos": ("Darwin", "arm64", "darwin",
              "Saint detected macOS on Apple Silicon."),
    "unknown": ("Plan9", "x86_64", "plan9", oslayer.UNKNOWN_PHRASE),
}


def simulated_sensor(system, machine):
    return oslayer.detect(platform_system=system, machine=machine, env={},
                          which=lambda name: None, run=lambda argv: None,
                          read_text=lambda path: None)


class OnceOsNotesTests(unittest.TestCase):
    def assert_once_notes(self, name):
        system, machine, sys_platform, expected = PLATFORMS[name]
        sensor = simulated_sensor(system, machine)
        out = io.StringIO()
        with mock.patch("sys.platform", sys_platform), \
                mock.patch.object(oslayer, "detect", return_value=sensor), \
                mock.patch.object(adapters, "load", return_value=adapters.default_adapter()), \
                mock.patch.object(observer, "sh", return_value=""), \
                mock.patch.object(observer, "rd", return_value=None), \
                mock.patch.object(observer, "kv_file", return_value={}), \
                mock.patch.object(observer, "temps", return_value={}), \
                mock.patch.object(observer, "game_running", return_value=False), \
                mock.patch.object(observer, "zram_used_b", return_value=None), \
                mock.patch.object(observer, "zram_memused_b", return_value=None), \
                mock.patch.object(observer, "cliff_finding", return_value=None), \
                mock.patch.object(observer.memtruth.MemTruth, "sample", return_value=None), \
                mock.patch.object(observer.memtruth, "read_log_tail", return_value=[]), \
                mock.patch.object(observer, "emit") as emit, \
                contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(["once"]), 0)

        payload = json.loads(out.getvalue())
        self.assertEqual(
            set(payload),
            {"ident", "engine", "os", "game_running", "memtruth", "session_source"},
        )
        self.assertEqual(payload["engine"], {"up": False})
        notes = payload["os"]["os_notes"]
        self.assertIsInstance(notes, list)
        text = "\n".join(notes)
        self.assertIn(expected, text)
        for label in ("Linux:", "Windows:", "macOS:"):
            self.assertEqual(text.count(label), len(observer.OBSERVER_FEATURE_IDS))
        for fid in observer.OBSERVER_FEATURE_IDS:
            title = oslayer.EXPLAIN[fid]["title"]
            self.assertIn(title + ":", text)
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)
        if name == "unknown":
            self.assertIn("could not confirm", text)
            self.assertIn("will not recommend", text)
        self.assertFalse(emit.called)

    def test_linux_notes(self):
        self.assert_once_notes("linux")

    def test_windows_simulated_notes(self):
        self.assert_once_notes("windows")

    def test_macos_simulated_notes(self):
        self.assert_once_notes("macos")

    def test_unknown_os_notes_do_not_recommend_features(self):
        self.assert_once_notes("unknown")


if __name__ == "__main__":
    unittest.main()
