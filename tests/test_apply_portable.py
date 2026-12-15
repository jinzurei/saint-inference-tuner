"""apply and rollback on systems without systemd drop-ins (simulated Windows, macOS, unknown OS): they write nothing,
say why per feature, and exit with the refused code. Simulated platforms only; not run on a real Windows or macOS machine."""
import io
import os
import sys
import unittest
from contextlib import redirect_stderr
from unittest import mock

from saint_observer import apply as ap, oslayer


_REAL_DETECT = oslayer.detect


def _sensor(system, machine):
    return _REAL_DETECT(platform_system=system, machine=machine, which=lambda n: None,
                          read_text=lambda p: None, run=lambda a: (1, ""))


class PortableRefusalTests(unittest.TestCase):
    def _run(self, system, machine, command):
        err = io.StringIO()
        with mock.patch.object(oslayer, "detect", lambda *a, **k: _sensor(system, machine)), redirect_stderr(err):
            rc = ap.main(object(), command)
        return rc, err.getvalue()

    def test_windows_refuses_with_explanation(self):
        for command in ("apply", "rollback"):
            rc, text = self._run("Windows", "AMD64", command)
            self.assertEqual(rc, ap.EXIT_REFUSED)
            self.assertIn("nothing was written", text)
            self.assertIn("Saint detected Windows", text)
            self.assertIn("simulated", text)
            self.assertNotIn("/dev/tty", text)

    def test_macos_refuses_with_explanation(self):
        rc, text = self._run("Darwin", "arm64", "apply")
        self.assertEqual(rc, ap.EXIT_REFUSED)
        self.assertIn("Saint detected macOS", text)

    def test_unknown_os_could_not_confirm(self):
        rc, text = self._run("Plan9", "x", "rollback")
        self.assertEqual(rc, ap.EXIT_REFUSED)
        self.assertIn("could not confirm", text)

    def test_no_dashes(self):
        rc, text = self._run("Windows", "AMD64", "apply")
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)

    def test_linux_keeps_the_old_path(self):
        with mock.patch.object(oslayer, "detect", lambda *a, **k: _sensor("Linux", "x86_64")):
            self.assertIsNone(ap._portable_refusal("apply"))


if __name__ == "__main__":
    unittest.main()
