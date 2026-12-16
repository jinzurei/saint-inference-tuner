"""OS explanation coverage for every command and expert-menu entry."""
import argparse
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
from saint_observer import cli, cli_ui, oslayer  # noqa: E402


SYSTEMS = (
    ("linux", "Linux", "x86_64", "linux"),
    ("windows", "Windows", "AMD64", "win32"),
    ("macos", "Darwin", "arm64", "darwin"),
    ("unknown", "Plan9", "x86_64", "haiku"),
)


def simulated_sensor(system, machine):
    return oslayer.detect(
        platform_system=system, machine=machine, env={},
        which=lambda _name: None, read_text=lambda _path: None,
        run=lambda _argv: None)


def assert_os_coverage(test, text, os_name):
    if os_name == "unknown":
        test.assertIn(oslayer.UNKNOWN_PHRASE, text)
        return
    detected = {"linux": "Saint detected Linux",
                "windows": "Saint detected Windows",
                "macos": "Saint detected macOS"}[os_name]
    test.assertIn(detected, text)
    for label in ("Linux", "Windows", "macOS"):
        test.assertIn(label, text)


def commands():
    parser = cli.build_parser("saint-tuner")
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return tuple(action.choices)
    raise AssertionError("saint-tuner parser has no subcommands")


def command_paths():
    paths = [(command,) for command in commands()]
    paths.extend(("snapshot", action) for action in (
        "describe", "verify", "speedup", "save", "restore", "restore-proof"))
    return tuple(paths)


class OsCoverageTests(unittest.TestCase):
    def test_every_command_os_renderer_covers_known_and_unknown_systems(self):
        for os_name, system, machine, sys_platform in SYSTEMS:
            sensor = simulated_sensor(system, machine)
            with mock.patch.object(oslayer, "detect", return_value=sensor), \
                    mock.patch("sys.platform", sys_platform):
                for path in command_paths():
                    label = " ".join(path)
                    with self.subTest(command=label, os=os_name):
                        text = cli.usage_error_os_notes(path)
                        assert_os_coverage(self, text, os_name)

    def test_every_command_usage_error_covers_detected_and_unknown_os(self):
        for os_name, system, machine, sys_platform in (SYSTEMS[0], SYSTEMS[-1]):
            sensor = simulated_sensor(system, machine)
            with mock.patch.object(oslayer, "detect", return_value=sensor), \
                    mock.patch("sys.platform", sys_platform):
                for path in command_paths():
                    label = " ".join(path)
                    err = io.StringIO()
                    with self.subTest(command=label, os=os_name), \
                            contextlib.redirect_stderr(err), \
                            contextlib.redirect_stdout(io.StringIO()):
                        with self.assertRaises(SystemExit) as result:
                            cli.main([*path, "--__os_coverage_invalid__"])
                        self.assertEqual(result.exception.code, 2)
                        assert_os_coverage(self, err.getvalue(), os_name)

    def test_every_expert_menu_os_renderer_covers_known_and_unknown_systems(self):
        for os_name, system, machine, sys_platform in SYSTEMS:
            sensor = simulated_sensor(system, machine)
            with mock.patch.object(oslayer, "detect", return_value=sensor), \
                    mock.patch("sys.platform", sys_platform):
                for feature, _title in cli_ui.EXPERT_FEATURES:
                    out = io.StringIO()
                    ui = cli_ui.CliUi(
                        stdin=io.StringIO(), stdout=out, stderr=io.StringIO(),
                        deps=cli_ui.CliUiDeps(os_sensor=sensor), is_tty=True)
                    with self.subTest(feature=feature, os=os_name):
                        ui._write_expert_os_notes(feature)
                        assert_os_coverage(self, out.getvalue(), os_name)


if __name__ == "__main__":
    unittest.main()
