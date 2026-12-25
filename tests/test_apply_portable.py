"""apply and rollback routing across OS (simulated Windows, macOS, unknown OS). Windows and macOS take the setting
file path; an unknown OS says Saint could not confirm support, leaves every file as it was and recommends nothing. Simulated
platforms only; not run on a real Windows or macOS machine."""
import io
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr
from unittest import mock

from saint_observer import apply as ap, oslayer

_REAL_DETECT = oslayer.detect
SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")


def _sensor(system, machine):
    return _REAL_DETECT(platform_system=system, machine=machine, which=lambda n: None,
                        read_text=lambda p: None, run=lambda a: (1, ""))


def _patched(system, machine):
    return mock.patch.object(oslayer, "detect", lambda *a, **k: _sensor(system, machine))


class RouteTests(unittest.TestCase):
    def test_windows_and_macos_take_the_setting_file_path(self):
        for system, machine, name in (("Windows", "AMD64", "windows"), ("Darwin", "arm64", "macos"),
                                      ("Darwin", "x86_64", "macos")):
            with _patched(system, machine):
                route, sensor = ap.platform_route()
            self.assertEqual(route, "setting_file")
            self.assertEqual(sensor["os"], name)

    def test_linux_keeps_the_systemd_path(self):
        with _patched("Linux", "x86_64"):
            self.assertEqual(ap.platform_route()[0], "systemd")

    def test_unknown_os_could_not_confirm(self):
        for command in ("apply", "rollback"):
            err = io.StringIO()
            with _patched("Plan9", "x"), redirect_stderr(err), \
                    mock.patch.object(ap.adapters, "load", side_effect=AssertionError("must not load")):
                rc = ap.main(object(), command)
            text = err.getvalue()
            self.assertEqual(rc, ap.EXIT_REFUSED)
            self.assertIn(oslayer.UNKNOWN_PHRASE, text)
            self.assertIn("Linux:", text)
            self.assertIn("Windows:", text)
            self.assertIn("macOS:", text)
            self.assertIn("Nothing was written", text)
            self.assertNotIn("recommend it", text.lower())
            self.assertNotIn("propose", text.lower())

    def test_windows_without_console_writes_nothing(self):
        from saint_observer import apply_portable
        err = io.StringIO()
        with _patched("Windows", "AMD64"), redirect_stderr(err), \
                mock.patch.object(ap.adapters, "load", lambda a: object()), \
                mock.patch.object(apply_portable, "open_console", lambda p: None):
            rc = ap.main(mock.Mock(timeout=1.0, id=None), "apply")
        self.assertEqual(rc, ap.EXIT_DECLINED)
        self.assertIn("CONIN$", err.getvalue())
        self.assertNotIn("needs an interactive terminal (/dev/tty)", err.getvalue())


class ExplainTests(unittest.TestCase):
    def test_windows_and_macos_explain_the_setting_file(self):
        for system, machine, label in (("Windows", "AMD64", "Windows"), ("Darwin", "arm64", "macOS")):
            text = oslayer.explain("systemd_dropin_settings", _sensor(system, machine))
            self.assertIn("no systemd here", text)
            self.assertIn("own state folder", text)
            self.assertIn("cannot restart your engine for you", text)
            self.assertIn("who restarts", text)
            self.assertIn("simulated platforms only", text)
            self.assertIn(f"not yet on a real {label} machine", text)
            self.assertNotIn("\u2014", text)
            self.assertNotIn("\u2013", text)

    def test_unknown_os_explain_says_could_not_confirm(self):
        text = oslayer.explain("systemd_dropin_settings", _sensor("Plan9", "x"))
        self.assertIn("could not confirm", text)


class ImportWithoutPosixModulesTests(unittest.TestCase):
    def test_apply_imports_with_fcntl_and_termios_blocked(self):
        code = ("import sys\n"
                "sys.modules['fcntl'] = None\n"
                "sys.modules['termios'] = None\n"
                "from saint_observer import apply, apply_portable\n"
                "assert apply.fcntl is None and apply.termios is None\n"
                "assert 'fcntl' not in [m for m in sys.modules if sys.modules[m] is not None]\n"
                "print('imported')\n")
        env = dict(os.environ, PYTHONPATH=SRC)
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("imported", p.stdout)


if __name__ == "__main__":
    unittest.main()
