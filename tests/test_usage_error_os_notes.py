"""OS explanations on command-line usage errors.

Missing required arguments, invalid values, and unrecognized flags used to
exit from argparse before the feature's OS explanation. These tests check
that the existing per-feature explanation is printed, including the unknown
phrase when support could not be confirmed.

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
from saint_observer import cli, oslayer  # noqa: E402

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


def run_cli(argv):
    err = io.StringIO()
    out = io.StringIO()
    code = None
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(out):
        try:
            code = cli.main(argv)
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue(), err.getvalue()


class UsageErrorOsNotes(unittest.TestCase):
    CASES = (
        ("report", ["report"]),
        ("time-to-answer", ["time-to-answer"]),
        ("reasoning-guard", ["reasoning-guard"]),
        ("cold-experts", ["cold-experts"]),
        ("cold-stream", ["cold-stream", "--nope"]),
        ("gguf-audit", ["gguf-audit"]),
        ("weight-tune", ["weight-tune", "--nope"]),
        ("export-results", ["export-results"]),
        ("snapshot-describe", ["snapshot", "describe"]),
        ("snapshot-verify", ["snapshot", "verify"]),
        ("snapshot-speedup", ["snapshot", "speedup"]),
        ("snapshot-restore-proof", ["snapshot", "restore-proof"]),
        ("snapshot-save", ["snapshot", "save"]),
        ("memory", ["memory", "--set", "nope"]),
        ("gpu-unlock", ["gpu-unlock", "--power-limit", "nope"]),
        ("rotate-logs", ["rotate-logs", "--nope"]),
        ("basalt", ["basalt"]),
        ("findings", ["findings", "--nope"]),
        ("batch-tuning", ["batch-tuning", "--p-cores", "nope"]),
        ("speedcheck", ["speedcheck", "--metric", "nope"]),
    )

    def test_usage_errors_print_os_explanation(self):
        for label, argv in self.CASES:
            for name, sensor in SENSORS.items():
                with self.subTest(case=label, os=name):
                    with mock.patch.object(oslayer, "detect", return_value=sensor):
                        code, _out, err = run_cli(argv)
                    self.assertEqual(code, 2)
                    self.assertIn("error:", err)
                    if name == "unknown":
                        self.assertIn(UNKNOWN_PHRASE, err)
                    elif name == "linux":
                        self.assertIn("Linux", err)
                    elif name == "windows":
                        self.assertIn("Windows", err)
                    else:
                        self.assertIn("macOS", err)

    def test_help_does_not_add_usage_error_notes(self):
        code, out, err = run_cli(["report", "--help"])
        self.assertEqual(code, 0)
        self.assertNotIn("saint-tuner report: error:", out + err)

    def test_rotate_logs_missing_config_does_not_repeat_notes(self):
        missing = os.path.join(
            os.environ.get("TMPDIR", HERE),
            "usage-os-missing-rotate-config.conf")
        code, _out, err = run_cli(["rotate-logs", "--config", missing])
        self.assertEqual(code, 2)
        self.assertEqual(err.count("OS notes for rotate-logs:"), 1)


if __name__ == "__main__":
    unittest.main()
