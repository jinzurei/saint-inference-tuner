"""OS explanations on remaining error paths: guided plan failures, Basalt
bad input, adapter validation, and memory write failures.

Scratch folders are created under TMPDIR and left in place. Every OS is a
simulated sensor. No GPU, server, or setting is changed.
"""
import contextlib
import io
import os
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_tmproot  # noqa: F401,E402
from saint_observer import basalt_tune, cli, cli_ui, guided_start, oslayer  # noqa: E402

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE


def simulate(name):
    plat = {"linux": "Linux", "windows": "Windows", "macos": "Darwin",
            "unknown": "Plan9"}[name]
    return oslayer.detect(
        platform_system=plat,
        machine="arm64" if name == "macos" else "x86_64",
        env={}, which=lambda n: None, run=lambda a: None,
        read_text=lambda p: None)


SENSORS = {name: simulate(name) for name in ("linux", "windows", "macos", "unknown")}
DETECTED = {
    "linux": "Saint detected Linux.",
    "windows": "Saint detected Windows.",
    "macos": "Saint detected macOS on Apple Silicon.",
    "unknown": UNKNOWN_PHRASE,
}


class RemainingErrorOsNotes(unittest.TestCase):
    def run_cli(self, argv, sensor):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(oslayer, "detect", return_value=sensor), \
                contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            try:
                rc = cli.main(argv)
            except SystemExit as exc:
                rc = exc.code
        text = out.getvalue() + err.getvalue()
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)
        self.assertNotIn("Traceback", text)
        return rc, text

    def assert_os(self, text, name):
        self.assertIn(DETECTED[name], text)
        for label in ("Linux:", "Windows:", "macOS:"):
            self.assertIn(label, text)
        if name == "unknown":
            self.assertIn(UNKNOWN_PHRASE, text)

    def test_tune_missing_pack_prints_basalt_os_notes(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                sensor = dict(sensor)
                features = dict(sensor.get("features") or {})
                features["basalt"] = True
                sensor["features"] = features
                if name == "unknown":
                    # Unknown detection must refuse before the pack check.
                    rc, text = self.run_cli(["tune", "basalt"], SENSORS[name])
                    self.assertEqual(rc, 2)
                    self.assertIn(UNKNOWN_PHRASE, text)
                    continue
                rc, text = self.run_cli(["tune", "basalt"], sensor)
                self.assertEqual(rc, 2)
                self.assertIn("needs --pack", text)
                self.assertIn("Basalt:", text)
                self.assert_os(text, name)

    def test_basalt_unknown_knob_prints_basalt_os_notes(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                rc, text = self.run_cli(["basalt", "set", "no-such-knob", "1"], sensor)
                self.assertEqual(rc, 2)
                self.assertIn("unknown Basalt knob", text)
                self.assertIn("Basalt:", text)
                self.assert_os(text, name)

    def test_check_bad_backend_prints_check_os_notes(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                rc, text = self.run_cli(["check", "--backend", "ftp://bad"], sensor)
                self.assertEqual(rc, 2)
                self.assertIn("backend must be an http:// or https:// URL", text)
                self.assertIn("systemd journal", text)
                self.assert_os(text, name)

    def test_once_bad_backend_prints_observer_os_notes(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                rc, text = self.run_cli(["once", "--backend", "ftp://bad"], sensor)
                self.assertEqual(rc, 2)
                self.assertIn("backend must be an http:// or https:// URL", text)
                self.assert_os(text, name)

    def test_cli_ui_guided_plan_error_prints_guided_os_notes(self):
        for name, sensor in SENSORS.items():
            for tty in (True, False):
                with self.subTest(platform=name, tty=tty):
                    def boom():
                        raise ValueError("named model missing")
                    out, err = io.StringIO(), io.StringIO()
                    ui = cli_ui.CliUi(
                        stdin=io.StringIO(""), stdout=out, stderr=err,
                        deps=cli_ui.CliUiDeps(plan_fn=boom, os_sensor=sensor),
                        is_tty=lambda tty=tty: tty)
                    rc = ui.run()
                    text = out.getvalue() + err.getvalue()
                    self.assertIn("Could not build the guided plan", text)
                    self.assertIn("Hard memory cap", text)
                    self.assert_os(text, name)
                    if tty:
                        self.assertEqual(rc, 2)
                    else:
                        self.assertEqual(rc, 0)

    def test_guided_start_profile_write_error_prints_os_notes(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                out, err = io.StringIO(), io.StringIO()
                args = type("A", (), {})()
                args.dirs = None
                args.model = None
                args.expert = False
                args.memory_cap_gib = None
                args.swift = False
                args.json = False
                args.apply = True
                args.yes = True
                args.state_dir = None
                plan = {"hardware": {}, "actions": [], "chosen_model": {},
                        "models_found": 0, "cpu": {}, "memory": {}, "notes": []}
                with mock.patch.object(guided_start, "build_plan", return_value=plan), \
                        mock.patch.object(guided_start, "_apply_writes",
                                          side_effect=OSError("disk full")), \
                        mock.patch.object(oslayer, "detect", return_value=sensor), \
                        mock.patch.object(guided_start.statelog, "state_dir",
                                          return_value=os.environ.get("TMPDIR", ".")), \
                        mock.patch.object(guided_start, "render_text",
                                          return_value="plan"):
                    rc = guided_start.run(args, out=out, err=err)
                text = out.getvalue() + err.getvalue()
                self.assertEqual(rc, guided_start.EXIT_REFUSED)
                self.assertIn("could not write the profile", text)
                self.assertIn("Hard memory cap", text)
                self.assert_os(text, name)


if __name__ == "__main__":
    unittest.main()
