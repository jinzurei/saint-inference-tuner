"""OS explanations and support gating for saint-tuner tune.

All tuning measurements use an injected fake runner. No test starts Basalt
or a GPU run, and generated state is kept under TMPDIR.
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "src")
sys.path.insert(0, SRC)

from saint_observer import basalt_tune, cli, oslayer

UNKNOWN_PHRASE = (
    "Saint could not confirm support on this machine, so it will not recommend this."
)


def sensor(os_name, support=True):
    features = {"basalt": support}
    chip = "apple_silicon" if os_name == "macos" else "x86_64"
    return {"os": os_name, "chip": chip, "features": features}


def run_tune(os_sensor, json_output=False):
    state_dir = tempfile.mkdtemp(prefix="saint-tune-os-", dir=os.environ["TMPDIR"])
    args = types.SimpleNamespace(
        target="basalt", pack=None, port=None, log_dir=None,
        knobs="adapt-swaps", reps=1, noise=0.02,
        include_output_changing=False, apply=False, yes=False,
        json=json_output,
    )
    calls = []

    def fake_runner(overrides, rep):
        calls.append((overrides, rep))
        return {"tta_seconds": 2.0, "tok_per_s": 300.0, "output_md5": "same"}

    out, err = io.StringIO(), io.StringIO()
    rc = basalt_tune.cmd_tune(
        args, out=out, err=err, io=basalt_tune.TuneIo(state_dir=state_dir),
        runner=fake_runner, os_sensor=os_sensor)
    return rc, out.getvalue(), err.getvalue(), calls


class TuneOsTests(unittest.TestCase):
    def test_linux_explains_platform_differences_and_runs_fake_sweep(self):
        rc, output, err, calls = run_tune(sensor("linux"))
        self.assertEqual(rc, 0, err)
        self.assertTrue(calls)
        self.assertIn("Saint detected: Linux", output)
        self.assertIn("Basalt: available", output)
        for label in ("Linux:", "Windows:", "macOS:"):
            self.assertIn(label, output)
        self.assertNotIn("\u2014", output)
        self.assertNotIn("\u2013", output)

    def test_windows_explains_platform_differences_and_runs_fake_sweep(self):
        rc, output, err, calls = run_tune(sensor("windows"))
        self.assertEqual(rc, 0, err)
        self.assertTrue(calls)
        self.assertIn("Saint detected: Windows", output)
        self.assertIn("Basalt runs on NVIDIA Blackwell GPUs on Linux and Windows.",
                      output)
        self.assertIn("macOS:", output)

    def test_macos_explains_unsupported_feature_without_running(self):
        rc, output, err, calls = run_tune(sensor("macos", support=False))
        self.assertEqual(rc, 2, err)
        self.assertFalse(calls)
        self.assertIn("Saint detected: macOS on Apple Silicon", output)
        self.assertIn("Basalt: not available", output)
        self.assertIn("not on Apple or Metal", output)
        self.assertIn("Basalt tuning was not started", output)

    def test_unknown_does_not_run_or_recommend_and_json_has_os_notes(self):
        rc, output, err, calls = run_tune(
            sensor("unknown", support="unknown"), json_output=True)
        self.assertEqual(rc, 2, err)
        self.assertFalse(calls)
        data = json.loads(output)
        self.assertEqual(data["status"], "not_run")
        self.assertEqual(data["os"], "unknown")
        self.assertIn(UNKNOWN_PHRASE, data["reason"])
        self.assertTrue(any(UNKNOWN_PHRASE in note for note in data["os_notes"]))
        self.assertEqual(oslayer.UNKNOWN_PHRASE, UNKNOWN_PHRASE)

    def test_cli_detects_unknown_and_blocks_before_pack_or_sweep(self):
        out, err = io.StringIO(), io.StringIO()
        unknown = sensor("unknown", support="unknown")
        with mock.patch.object(oslayer, "detect", return_value=unknown), \
                contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            rc = cli.main(["tune", "basalt"])
        self.assertEqual(rc, 2, err.getvalue())
        self.assertIn(UNKNOWN_PHRASE, out.getvalue())
        self.assertNotIn("--pack", err.getvalue())

    def test_json_preserves_proposal_fields_and_adds_os_notes(self):
        rc, output, err, calls = run_tune(sensor("linux"), json_output=True)
        self.assertEqual(rc, 0, err)
        self.assertTrue(calls)
        data = json.loads(output)
        for key in ("schema", "kind", "engine", "overrides", "baseline",
                    "winner", "tried", "ranked_by", "advice"):
            self.assertIn(key, data)
        self.assertEqual(data["os"], "linux")
        self.assertTrue(any("Saint detected: Linux" in note
                            for note in data["os_notes"]))


if __name__ == "__main__":
    unittest.main()
