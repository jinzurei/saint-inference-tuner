"""OS explanations for rotate-logs, using simulated sensors and no filesystem access."""
import contextlib
import io
import json
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from saint_observer import logrotate


class TestRotateOsExplanation(unittest.TestCase):
    def run_for_os(self, name):
        detected = {
            "os": name,
            "chip": "apple_silicon" if name == "macos" else None,
            "wsl": False,
        }
        output = io.StringIO()
        with mock.patch.object(logrotate.oslayer, "detect", return_value=detected), \
                mock.patch.object(logrotate.os.path, "exists", return_value=False), \
                contextlib.redirect_stdout(output):
            code = logrotate.main(["--log-dir", "unused-log-dir", "--dry-run", "--json"])
        self.assertEqual(code, 0)
        return json.loads(output.getvalue())["os_explanation"]

    def assert_platform_notes(self, name, detected):
        notes = self.run_for_os(name)
        self.assertIn(detected, notes)
        self.assertIn("Linux:", notes)
        self.assertIn("Windows:", notes)
        self.assertIn("macOS:", notes)
        self.assertIn("mount", notes)
        self.assertIn("rotation", notes.lower())
        self.assertIn("Windows and macOS notes are simulated only, not tested on a real machine.", notes)

    def test_linux_notes(self):
        self.assert_platform_notes("linux", "Saint detected Linux.")

    def test_windows_notes(self):
        self.assert_platform_notes("windows", "Saint detected Windows.")

    def test_macos_notes(self):
        self.assert_platform_notes("macos", "Saint detected macOS on Apple Silicon.")

    def test_unknown_os_uses_exact_phrase(self):
        notes = self.run_for_os("unknown")
        self.assertIn(
            "Saint could not confirm support on this machine, so it will not recommend this.",
            notes,
        )

    def test_text_output_includes_os_notes(self):
        output = io.StringIO()
        with mock.patch.object(logrotate.oslayer, "detect", return_value={"os": "linux"}), \
                mock.patch.object(logrotate.os.path, "exists", return_value=False), \
                contextlib.redirect_stdout(output):
            code = logrotate.main(["--log-dir", "unused-log-dir", "--dry-run"])
        self.assertEqual(code, 0)
        self.assertIn("OS notes for rotate-logs: Saint detected Linux.", output.getvalue())


if __name__ == "__main__":
    unittest.main()
