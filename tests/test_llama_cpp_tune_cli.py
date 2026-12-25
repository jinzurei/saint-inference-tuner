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


class TestRealRunnerCli(unittest.TestCase):
    """The real sweep path against fakes: engine-bin, trial logs,
    early exit with readable error, no traceback. No engine, no GPU."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="lap-cli-real-", dir=os.environ["TMPDIR"])
        self.io = types.SimpleNamespace(state_dir=self.dir)

    def _popen(self, exit_code, argv_capture=None, stdout_content=None):
        class FakeProc:
            def __init__(self, returncode):
                self.returncode = returncode

            def poll(self):
                return self.returncode

            def terminate(self):
                self.returncode = 0

            def wait(self, timeout=None):
                if self.returncode is None:
                    self.returncode = 0
                return self.returncode

            def kill(self):
                self.returncode = 0

        def popen(argv, stdout=None, stderr=None):
            if argv_capture is not None:
                argv_capture.append(list(argv))
            if stdout is not None and stdout_content:
                stdout.write(stdout_content.encode("utf-8", "replace"))
            return FakeProc(exit_code)
        return popen

    def _runner(self, engine_bin, exit_code=None, healthy=True, log_dir=None,
               argv_capture=None):
        popen = self._popen(exit_code, argv_capture,
                           stdout_content="fake log line\n")
        return lap.RealRunner(
            "model.gguf", port=18080, ctx_size=8192,
            engine_bin=engine_bin, log_dir=log_dir or self.dir,
            popen=popen, sleep=lambda s: None,
            version_fn=lambda b: "fake-v1",
            health_probe=(lambda port: True) if healthy else None,
            post_json=(lambda req: ({"choices": [{"message": {"content": "answer"}}],
                                      "usage": {"completion_tokens": 5}}, 1.0))
        )

    def test_engine_bin_recorded_and_used_in_argv(self):
        argv_capture = []
        runner = self._runner(
            "/home/jin/llama.cpp/opt/llama-b12977/llama-server",
            healthy=True, argv_capture=argv_capture)
        out = io.StringIO()
        rc = lap.cmd_tune(
            args(target="llamacpp", model="model.gguf",
                 engine_bin="/home/jin/llama.cpp/opt/llama-b12977/llama-server",
                 log_dir=self.dir, reps=1),
            out=out, err=io.StringIO(), io=self.io,
            runner=runner, os_sensor=sensor("linux"))
        self.assertEqual(rc, 0)
        self.assertEqual(argv_capture[0][0],
                         "/home/jin/llama.cpp/opt/llama-b12977/llama-server")
        text = out.getvalue()
        self.assertIn("engine binary:", text)
        self.assertIn("fake-v1", text)

    def test_real_run_writes_trial_logs(self):
        runner = self._runner("/bin/fake-server", healthy=True)
        out = io.StringIO()
        rc = lap.cmd_tune(
            args(target="llamacpp", model="model.gguf",
                 engine_bin="/bin/fake-server", log_dir=self.dir, reps=1),
            out=out, err=io.StringIO(), io=self.io,
            runner=runner, os_sensor=sensor("linux"))
        self.assertEqual(rc, 0)
        files = [n for n in os.listdir(self.dir) if n.startswith("llamacpp-trial-")]
        self.assertTrue(files)

    def test_early_exit_fail_readable_no_traceback(self):
        runner = self._runner("/bin/fake-server", exit_code=1, healthy=False)
        out = io.StringIO()
        err = io.StringIO()
        rc = lap.cmd_tune(
            args(target="llamacpp", model="model.gguf",
                 engine_bin="/bin/fake-server", log_dir=self.dir, reps=1),
            out=out, err=err, io=self.io,
            runner=runner, os_sensor=sensor("linux"))
        self.assertEqual(rc, 2)
        err_text = err.getvalue()
        self.assertIn("exit code 1", err_text)
        self.assertIn("fake log line", err_text)
        self.assertNotIn("Traceback", err_text)

    def test_log_dir_required_for_real_run(self):
        err = io.StringIO()
        rc = lap.cmd_tune(
            args(target="llamacpp", model="model.gguf",
                 engine_bin="/bin/fake-server", log_dir=None, reps=1),
            out=io.StringIO(), err=err, io=self.io,
            runner=None, os_sensor=sensor("linux"))
        self.assertEqual(rc, 2)
        self.assertIn("--log-dir", err.getvalue())

    def test_dry_run_records_engine_bin_text(self):
        out = io.StringIO()
        rc = lap.cmd_tune(
            args(dry_run=True, engine_bin="/bin/fake-server"),
            out=out, err=io.StringIO(), io=self.io,
            runner=None, os_sensor=sensor("linux"))
        self.assertEqual(rc, 0)
        self.assertIn("engine binary: /bin/fake-server", out.getvalue())

class TestMeasurementDefaults(unittest.TestCase):
    """The speed-bar-comparable defaults: max_new and code prompt."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="lap-cli-meas-", dir=os.environ["TMPDIR"])
        self.io = types.SimpleNamespace(state_dir=self.dir)

    def test_max_new_and_prompt_in_measurement_block(self):
        out = io.StringIO()
        rc = lap.cmd_tune(
            args(knobs="batch-size", reps=2, max_new=128, prompt="hello",
                 json=False),
            out=out, err=io.StringIO(), io=self.io,
            runner=fake_runner(), os_sensor=sensor("linux"))
        self.assertEqual(rc, 0)
        self.assertIn("max_new 128", out.getvalue())

    def test_json_measurement_block_carries_max_new_and_prompt(self):
        out = io.StringIO()
        rc = lap.cmd_tune(
            args(knobs="batch-size", reps=2, max_new=256, prompt="hello",
                 json=True),
            out=out, err=io.StringIO(), io=self.io,
            runner=fake_runner(), os_sensor=sensor("linux"))
        self.assertEqual(rc, 0)
        data = json.loads(out.getvalue())
        meas = data.get("measurement") or {}
        self.assertEqual(meas.get("max_new"), 256)
        self.assertEqual(meas.get("reps"), 2)



if __name__ == "__main__":
    unittest.main()
