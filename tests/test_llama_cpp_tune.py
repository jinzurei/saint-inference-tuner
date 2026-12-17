"""Tests for saint_observer.llama_cpp_tune (gap 2): the llama.cpp knob
table, labels, the bounded sweep and the proposal writer.

Everything runs against fake runners and a throwaway state directory;
no GPU, no server, no real terminal.
"""
import json
import os
import sys
import tempfile
import unittest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import llama_cpp_tune as lap

REQUIRED_FLAGS = ("-ngl", "--n-cpu-moe", "-t", "-b", "-ub",
                  "-ctk", "-ctv", "-fa")


def fake_runner(gains=None, tta_base=2.0):
    gains = gains or {}

    def run(overrides, rep):
        mult = 1.0
        for name, value in overrides.items():
            mult *= gains.get((name, value), 1.0)
        return {"tta_seconds": tta_base * mult,
                "tok_per_s": 300.0 / mult, "output_md5": "same"}

    return run


class TestKnobTable(unittest.TestCase):
    def test_every_required_flag_is_there(self):
        flags = {k["flag"] for k in lap.KNOBS}
        for flag in REQUIRED_FLAGS:
            self.assertIn(flag, flags)

    def test_every_knob_is_complete(self):
        for k in lap.KNOBS:
            with self.subTest(knob=k["name"]):
                self.assertTrue(k["name"])
                self.assertTrue(k["flag"])
                for field in ("what", "pros", "cons", "who"):
                    self.assertGreaterEqual(len(k["explain"][field]), 24)
                self.assertTrue(k.get("choices") or k.get("safe_range"))
                self.assertTrue(k["candidates"])
                self.assertIn(k["label"], (lap.LOSSLESS, lap.CHANGES_OUTPUT))
                self.assertTrue(k["label_basis"])

    def test_engine_defaults_match_help_text(self):
        d = {k["name"]: k["engine_default"] for k in lap.KNOBS}
        self.assertEqual(d["gpu-layers"], 99)
        self.assertEqual(d["n-cpu-moe"], 0)
        self.assertEqual(d["threads"], lap.AUTO)
        self.assertEqual(d["batch-size"], 2048)
        self.assertEqual(d["ubatch-size"], 512)
        self.assertEqual(d["cache-type-k"], "f16")
        self.assertEqual(d["cache-type-v"], "f16")
        self.assertEqual(d["flash-attn"], "auto")

    def test_output_changing_knobs_are_never_auto_tuned(self):
        for name in ("cache-type-k", "cache-type-v", "flash-attn"):
            k = lap.get_knob(name)
            self.assertFalse(k["auto_tune"])
            self.assertEqual(k["label"], lap.CHANGES_OUTPUT)
            self.assertIn("changes output", k["label_basis"])


class TestValidation(unittest.TestCase):
    def test_int_knob(self):
        k = lap.get_knob("batch-size")
        self.assertEqual(lap.validate_value(k, "2048"), 2048)
        self.assertEqual(lap.validate_value(k, 1024), 1024)

    def test_threads_auto_and_range(self):
        k = lap.get_knob("threads")
        self.assertEqual(lap.validate_value(k, "auto"), lap.AUTO)
        self.assertEqual(lap.validate_value(k, "16"), 16)

    def test_underscores_and_case_in_names(self):
        self.assertEqual(lap.get_knob("cache_type_k")["name"], "cache-type-k")

    def test_out_of_range_refused(self):
        k = lap.get_knob("gpu-layers")
        with self.assertRaises(ValueError):
            lap.validate_value(k, "999")

    def test_fractional_refused_for_int_knob(self):
        k = lap.get_knob("batch-size")
        with self.assertRaises(ValueError):
            lap.validate_value(k, "1024.5")

    def test_bool_refused(self):
        k = lap.get_knob("batch-size")
        with self.assertRaises(ValueError):
            lap.validate_value(k, True)

    def test_choice_knob(self):
        k = lap.get_knob("flash-attn")
        self.assertEqual(lap.validate_value(k, "on"), "on")
        with self.assertRaises(ValueError):
            lap.validate_value(k, "maybe")


class TestLabels(unittest.TestCase):
    def test_unmeasured_knobs_ship_as_changes_output(self):
        for k in lap.KNOBS:
            with self.subTest(knob=k["name"]):
                if k["auto_tune"]:
                    self.assertEqual(k["label"], lap.LOSSLESS,
                                     "placement and scheduling knobs ship lossless")
                else:
                    self.assertEqual(k["label"], lap.CHANGES_OUTPUT,
                                     "output-changing knobs ship as changes output")

    def test_label_from_paired(self):
        label, _ = lap.label_from_paired(["a"], ["a", "a"])
        self.assertEqual(label, lap.LOSSLESS)
        label, _ = lap.label_from_paired(["a"], ["b"])
        self.assertEqual(label, lap.CHANGES_OUTPUT)
        label, _ = lap.label_from_paired([], ["b"])
        self.assertEqual(label, lap.CHANGES_OUTPUT)

    def test_with_labels_upgrades_measured_knobs(self):
        measured = {"batch-size": {"baseline_md5s": ["x"],
                                   "candidate_md5s": ["x"]}}
        labeled = lap.with_labels(measured)
        by_name = {k["name"]: k for k in labeled}
        self.assertEqual(by_name["batch-size"]["label"], lap.LOSSLESS)


class TestSweep(unittest.TestCase):
    def test_one_knob_improves_others_do_not(self):
        proposal = lap.coordinate_descent(
            fake_runner({("batch-size", 1024): 0.8}),
            knobs=["batch-size", "ubatch-size"], reps=2)
        self.assertEqual(proposal["schema"], 1)
        self.assertEqual(proposal["engine"], "llama.cpp")
        self.assertEqual(proposal["overrides"], {"batch-size": 1024})
        self.assertIn("ranked_by", proposal)
        self.assertTrue(proposal["advice"])

    def test_output_changing_knobs_are_skipped_by_default(self):
        proposal = lap.coordinate_descent(
            fake_runner({("cache-type-k", "q8_0"): 0.8}), reps=1)
        names = {t["knob"] for t in proposal["tried"]}
        self.assertNotIn("cache-type-k", names)

    def test_output_changing_swept_with_opt_in(self):
        proposal = lap.coordinate_descent(
            fake_runner({("cache-type-k", "q8_0"): 0.8}),
            knobs=["cache-type-k"], reps=1, include_output_changing=True)
        self.assertEqual(proposal["overrides"], {"cache-type-k": "q8_0"})
        self.assertTrue(proposal["include_output_changing"])

    def test_gains_under_noise_band_are_ignored(self):
        proposal = lap.coordinate_descent(
            fake_runner({("batch-size", 1024): 0.99}),
            knobs=["batch-size"], reps=2, noise_frac=0.02)
        self.assertEqual(proposal["overrides"], {})

    def test_reps_must_be_at_least_one(self):
        with self.assertRaises(ValueError):
            lap.coordinate_descent(fake_runner(), reps=0)

    def test_proposal_is_advice_only(self):
        proposal = lap.coordinate_descent(fake_runner(), reps=1)
        self.assertTrue(proposal["advice"])
        self.assertTrue(proposal["overrides"] == {})


class TestProposal(unittest.TestCase):
    def test_write_proposal_and_render(self):
        sdir = tempfile.mkdtemp(prefix="lap-prop-", dir=os.environ["TMPDIR"])
        proposal = lap.coordinate_descent(
            fake_runner({("batch-size", 1024): 0.8}),
            knobs=["batch-size"], reps=1)
        path = lap.write_proposal(proposal, state_dir=sdir)
        self.assertIn("llama-cpp-tune-proposal-", path)
        self.assertTrue(os.path.exists(path))
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data["overrides"], {"batch-size": 1024})
        text = lap.render_proposal(proposal, path=path)
        self.assertIn("proposed settings", text)
        self.assertIn("batch-size = 1024", text)
        self.assertIn("advice only", text)
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)
        technical = lap.render_proposal(proposal, technical=True)
        self.assertIn("technical:", technical)

    def test_render_proposal_no_gain_line(self):
        proposal = lap.coordinate_descent(fake_runner(), reps=1)
        text = lap.render_proposal(proposal)
        self.assertIn("already near optimal", text)


if __name__ == "__main__":
    unittest.main()


class TestRealRunnerFakes(unittest.TestCase):
    """The real sweep runner against fakes (no engine, no GPU)."""

    def _fake_popen(self, outcome, argv_capture=None, stdout_content=None):
        import subprocess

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
            if stdout is not None:
                try:
                    if stdout_content:
                        stdout.write(stdout_content.encode("utf-8", "replace"))
                except Exception:
                    pass
            return FakeProc(outcome)
        return popen

    def _fake_runner(self, engine_bin=None, healthy=True, log_dir=None,
                     exit_code=None, stdout_content=None):
        argv_capture = []
        sdir = tempfile.mkdtemp(prefix="lap-real-", dir=os.environ["TMPDIR"])
        popen = self._fake_popen(None, argv_capture, stdout_content) \
            if healthy else self._fake_popen(exit_code if exit_code is not None else 1,
                                             argv_capture, stdout_content)
        runner = lap.RealRunner(
            "model.gguf", port=18080, ctx_size=8192,
            engine_bin=engine_bin, log_dir=sdir,
            popen=popen, sleep=lambda s: None,
            version_fn=lambda b: "fake-v1",
            health_probe=(lambda port: True) if healthy else None,
            post_json=(lambda req: ({"choices": [{"message": {"content": "answer"}}],
                                      "usage": {"completion_tokens": 5}}, 1.0)))
        return runner, sdir, argv_capture

    def test_engine_bin_used_in_argv(self):
        runner, sdir, argv = self._fake_runner(
            engine_bin="/home/jin/llama.cpp/opt/llama-b12977/llama-server")
        runner.__call__({}, 0)
        self.assertEqual(argv[0][0],
                         "/home/jin/llama.cpp/opt/llama-b12977/llama-server")

    def test_default_binary_is_path_lookup_name(self):
        runner, sdir, argv = self._fake_runner(engine_bin=None)
        runner.__call__({}, 0)
        self.assertEqual(argv[0][0], "llama-server")

    def test_trial_logs_written_and_kept(self):
        runner, sdir, argv = self._fake_runner(healthy=True,
                                               stdout_content="fake log line\n")
        rec = runner.__call__({}, 0)
        files = os.listdir(sdir)
        self.assertEqual(len(files), 1)
        self.assertTrue(files[0].startswith("llamacpp-trial-"))
        path = os.path.join(sdir, files[0])
        self.assertTrue(os.path.exists(path))
        with open(path, "rb") as f:
            self.assertIn(b"fake log line", f.read())
        self.assertTrue(rec["engine_log"].endswith(files[0]))

    def test_engine_version_recorded(self):
        runner, sdir, argv = self._fake_runner(healthy=True)
        runner.__call__({}, 0)
        self.assertEqual(runner.engine_version(), "fake-v1")

    def test_early_exit_detected_and_reported_with_log_tail(self):
        runner, sdir, argv = self._fake_runner(healthy=False, exit_code=1,
                                               stdout_content="boom\n")
        with self.assertRaises(RuntimeError) as ctx:
            runner.__call__({}, 0)
        message = str(ctx.exception)
        self.assertIn("exit code 1", message)
        self.assertIn("boom", message)
        self.assertIn("llamacpp-trial-", message)
        files = os.listdir(sdir)
        self.assertEqual(len(files), 1)

    def test_log_dir_required_for_real_run(self):
        runner = lap.RealRunner("model.gguf", engine_bin="/bin/fake")
        with self.assertRaises(RuntimeError):
            runner.__call__({}, 0)
