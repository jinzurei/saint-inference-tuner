"""Tests for the saint-tuner tune command (llama.cpp target, gap 2):
the CLI wiring, dry-run plan, refusal paths, and the OS gate, all
against a throwaway state directory. No GPU, no server, no real
terminal.
"""
import io
import json
import os
import sys
import tempfile
import types
import unittest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import llama_cpp_tune as lap
from saint_observer import oslayer

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE


def args(**kw):
    base = dict(target="llamacpp", model=None, ctx_size=8192, port=None,
                knobs=None, reps=2, noise=0.02,
                include_output_changing=False, dry_run=False,
                technical=False, json=False)
    base.update(kw)
    return types.SimpleNamespace(**base)


def fake_runner(gains=None, tta_base=2.0):
    gains = gains or {}

    def run(overrides, rep):
        mult = 1.0
        for name, value in overrides.items():
            mult *= gains.get((name, value), 1.0)
        return {"tta_seconds": tta_base * mult,
                "tok_per_s": 300.0 / mult, "output_md5": "same"}
    return run


def sensor(os_name, features=None):
    features = features or {"llama_cpp_cuda": True, "llama_cpp_metal": False}
    chip = "apple_silicon" if os_name == "macos" else "x86_64"
    return {"os": os_name, "chip": chip, "features": features}


class TestCliTune(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="lap-cli-", dir=os.environ["TMPDIR"])
        self.io = types.SimpleNamespace(state_dir=self.dir)

    def test_wrong_target_refused(self):
        err = io.StringIO()
        rc = lap.cmd_tune(args(target="basalt"),
                          out=io.StringIO(), err=err,
                          io=self.io, runner=fake_runner(),
                          os_sensor=sensor("linux"))
        self.assertEqual(rc, 2)

    def test_real_run_needs_a_model(self):
        err = io.StringIO()
        rc = lap.cmd_tune(args(), out=io.StringIO(), err=err,
                          io=self.io, runner=None,
                          os_sensor=sensor("linux"))
        self.assertEqual(rc, 2)
        self.assertIn("--model", err.getvalue())

    def test_dry_run_prints_plan_and_launches_nothing(self):
        out = io.StringIO()
        rc = lap.cmd_tune(args(dry_run=True, technical=True),
                          out=out, err=io.StringIO(),
                          io=self.io, runner=None,
                          os_sensor=sensor("linux"))
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("sweep plan", text)
        self.assertIn("technical:", text)
        self.assertIn("not swept by default", text)
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)

    def test_linux_runs_fake_sweep_and_writes_proposal(self):
        out = io.StringIO()
        rc = lap.cmd_tune(
            args(knobs="batch-size", reps=2),
            out=out, err=io.StringIO(), io=self.io,
            runner=fake_runner({("batch-size", 1024): 0.8}),
            os_sensor=sensor("linux"))
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("Saint detected: Linux", text)
        self.assertIn("Linux:", text)
        self.assertIn("Windows:", text)
        self.assertIn("macOS:", text)
        self.assertIn("proposed settings", text)
        self.assertIn("advice only", text)
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)

    def test_macos_metal_runs_fake_sweep(self):
        features = {"llama_cpp_cuda": False, "llama_cpp_metal": True}
        out = io.StringIO()
        rc = lap.cmd_tune(
            args(knobs="threads", reps=1),
            out=out, err=io.StringIO(), io=self.io,
            runner=fake_runner(),
            os_sensor=sensor("macos", features=features))
        self.assertEqual(rc, 0)
        self.assertIn("Saint detected: macOS", out.getvalue())

    def test_windows_runs_fake_sweep(self):
        features = {"llama_cpp_cuda": True, "llama_cpp_metal": False}
        out = io.StringIO()
        rc = lap.cmd_tune(
            args(knobs="batch-size", reps=1),
            out=out, err=io.StringIO(), io=self.io,
            runner=fake_runner(),
            os_sensor=sensor("windows", features=features))
        self.assertEqual(rc, 0)
        self.assertIn("Saint detected: Windows", out.getvalue())

    def test_unknown_os_refused_with_exact_phrase(self):
        out = io.StringIO()
        rc = lap.cmd_tune(
            args(),
            out=out, err=io.StringIO(), io=self.io,
            runner=fake_runner(),
            os_sensor=sensor("unknown", features={
                "llama_cpp_cuda": "unknown", "llama_cpp_metal": "unknown"}))
        self.assertEqual(rc, 2)
        self.assertIn(UNKNOWN_PHRASE, out.getvalue())

    def test_not_available_refused(self):
        features = {"llama_cpp_cuda": False, "llama_cpp_metal": False}
        out = io.StringIO()
        rc = lap.cmd_tune(
            args(),
            out=out, err=io.StringIO(), io=self.io,
            runner=fake_runner(),
            os_sensor=sensor("linux", features=features))
        self.assertEqual(rc, 2)
        self.assertIn("llama.cpp support is not available", out.getvalue())

    def test_json_output(self):
        out = io.StringIO()
        rc = lap.cmd_tune(
            args(knobs="batch-size", reps=1, json=True),
            out=out, err=io.StringIO(), io=self.io,
            runner=fake_runner(),
            os_sensor=sensor("linux"))
        self.assertEqual(rc, 0)
        data = json.loads(out.getvalue())
        self.assertEqual(data["engine"], "llama.cpp")
        self.assertEqual(data["os"], "linux")

    def test_knobs_filter_and_include_output_changing(self):
        out = io.StringIO()
        rc = lap.cmd_tune(
            args(knobs="cache-type-k", include_output_changing=True, reps=1),
            out=out, err=io.StringIO(), io=self.io,
            runner=fake_runner({("cache-type-k", "q8_0"): 0.8}),
            os_sensor=sensor("linux"))
        self.assertEqual(rc, 0)
        self.assertIn("cache-type-k = q8_0", out.getvalue())


if __name__ == "__main__":
    unittest.main()
