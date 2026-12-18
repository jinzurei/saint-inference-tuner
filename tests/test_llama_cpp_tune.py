"""Tests for saint_observer.llama_cpp_tune (gap 2): the llama.cpp knob
table, labels, the bounded sweep and the proposal writer.

Everything runs against fake runners and a throwaway state directory;
no GPU, no server, no real terminal.
"""
import io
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
        for name in ("cache-type-k", "cache-type-v", "flash-attn", "n-cpu-moe"):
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


class TestOOMBaselineFallback(unittest.TestCase):
    """OOM baseline fallback and failed-candidate skipping, all fakes."""

    def _fake_runner(self, base_ok=True, fail_candidate=None):
        calls = []

        def run(overrides, rep):
            calls.append(dict(overrides))
            if not base_ok and not overrides:
                raise RuntimeError("llama-server exited with code 1 during "
                                   "health wait (allocating 20628.48 MiB on "
                                   "device 0: cudaMalloc failed: out of memory)")
            if fail_candidate is not None:
                for name, value in overrides.items():
                    if (name, value) == fail_candidate:
                        raise RuntimeError("candidate failed to load (OOM)")
            return {"tta_seconds": 2.0, "tok_per_s": 100.0,
                    "output_md5": "same"}
        return run, calls

    def test_manual_baseline_n_cpu_moe_fallback(self):
        run, calls = self._fake_runner(base_ok=False)
        import types
        from saint_observer import llama_cpp_tune as lap
        args = types.SimpleNamespace(
            target="llamacpp", model="model.gguf", log_dir="logs",
            port=None, ctx_size=8192, reps=1, noise=0.02,
            knobs=None, include_output_changing=False, technical=False,
            json=False, dry_run=False, engine_bin=None,
            baseline_n_cpu_moe=9, vram_mib=None, cap_gib=None)
        err = io.StringIO()
        out = io.StringIO()
        rc = lap.cmd_tune(args, out=out, err=err,
                          runner=run, os_sensor={"os": "linux",
                                                 "features": {"llama_cpp_cuda": True,
                                                               "llama_cpp_metal": False}})
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("baseline placement", text)
        self.assertIn("--n-cpu-moe 9", text)
        self.assertIn("baseline fallback used", err.getvalue())
        # The baseline was measured with the placement overrides
        base_calls = [c for c in calls if c.get("n-cpu-moe") == 9]
        self.assertTrue(base_calls)

    def test_failed_candidate_trials_are_skipped_and_recorded(self):
        run, calls = self._fake_runner(base_ok=True,
                                       fail_candidate=("gpu-layers", 24))
        import types
        from saint_observer import llama_cpp_tune as lap
        args = types.SimpleNamespace(
            target="llamacpp", model="model.gguf", log_dir="logs",
            port=None, ctx_size=8192, reps=1, noise=0.02,
            knobs="gpu-layers", include_output_changing=False,
            technical=False, json=False, dry_run=False, engine_bin=None,
            baseline_n_cpu_moe=None, vram_mib=None, cap_gib=None)
        out = io.StringIO()
        rc = lap.cmd_tune(args, out=out, err=io.StringIO(),
                          runner=run, os_sensor={"os": "linux",
                                                 "features": {"llama_cpp_cuda": True,
                                                               "llama_cpp_metal": False}})
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("gpu-layers = 24", text)
        self.assertIn("failed trials", text)

    def test_auto_plan_fallback_and_no_plan_is_refused(self):
        from saint_observer import llama_cpp_tune as lap
        import types
        import os
        facts = {"name": "model.gguf", "path": "model.gguf",
                 "layers": [dict(index=i) for i in range(40)]}
        lossless = {"style": "--n-cpu-moe", "kv": "f16", "kv_label": None,
                    "cpu_layers": list(range(9)), "gpu_layers": list(range(9, 40)),
                    "context": 4096, "load_mode": "mmap", "fits": True,
                    "split": "31 expert layers on the GPU, 9 on the CPU",
                    "spec": {"style": "--n-cpu-moe",
                             "cpu_layers": list(range(9)), "n_cpu_moe": 9,
                             "kv": "f16", "context": 4096, "load_mode": "mmap"}}
        fake_plan_dict = {"candidates": [lossless],
                          "lossless_top": lossless,
                          "fits": True, "top": lossless,
                          "n_fitting": 1, "cap_gib": 14.0,
                          "vram_total_mib": 16384,
                          "split": "31 expert layers on the GPU, 9 on the CPU"}

        # no cache line; autofit is monkeypatched below
        def fake_facts(path):
            return facts

        def fake_plan(facts, vram, cap):
            return fake_plan_dict

        import saint_observer.autofit as autofit
        orig_facts = autofit.model_facts_from_gguf
        orig_plan = autofit.plan
        autofit.model_facts_from_gguf = fake_facts
        autofit.plan = fake_plan
        try:
            run, calls = self._fake_runner(base_ok=False)
            args = types.SimpleNamespace(
                target="llamacpp", model="model.gguf", log_dir="logs",
                port=None, ctx_size=8192, reps=1, noise=0.02,
                knobs=None, include_output_changing=False, technical=False,
                json=False, dry_run=False, engine_bin=None,
                baseline_n_cpu_moe=None, vram_mib=16384, cap_gib=14.0)
            err = io.StringIO()
            out = io.StringIO()
            rc = lap.cmd_tune(args, out=out, err=err,
                              runner=run, os_sensor={"os": "linux",
                                                     "features": {"llama_cpp_cuda": True,
                                                                   "llama_cpp_metal": False}})
            self.assertEqual(rc, 0)
            text = out.getvalue()
            self.assertIn("--n-cpu-moe 9", text)
            self.assertIn("auto-fit plan", err.getvalue())

            # no fitting plan -> refused
            autofit.plan = lambda facts, vram, cap: {"candidates": [], "fits": False}
            err2 = io.StringIO()
            rc2 = lap.cmd_tune(args, out=io.StringIO(), err=err2,
                               runner=run, os_sensor={"os": "linux",
                                                      "features": {"llama_cpp_cuda": True,
                                                                    "llama_cpp_metal": False}})
            self.assertEqual(rc2, 2)
            self.assertIn("baseline", err2.getvalue())
        finally:
            autofit.model_facts_from_gguf = orig_facts
            autofit.plan = orig_plan


class TestHealthCheck(unittest.TestCase):
    """llama.cpp's /health reply and the early-exit detection, fakes."""

    def _fake_proc(self):
        class P:
            def poll(self):
                return None
            def terminate(self):
                pass
            def wait(self, timeout=None):
                return 0
            def kill(self):
                pass
        return P()

    def test_llama_cpp_status_ok_accepted(self):
        import urllib.request
        import io as _io

        class FakeResp(_io.BytesIO):
            status = 200
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False

        orig_urlopen = urllib.request.urlopen
        def fake_urlopen(url, timeout=None):
            return FakeResp(json.dumps({"status": "ok"}).encode("utf-8"))
        urllib.request.urlopen = fake_urlopen
        try:
            runner = lap.RealRunner(
                "model.gguf", port=18080, ctx_size=8192,
                engine_bin="/bin/fake", log_dir=None,
                sleep=lambda s: None)
            runner._wait_health(18080, lambda s: None, self._fake_proc())
        finally:
            urllib.request.urlopen = orig_urlopen

    def test_basalt_loaded_reply_still_accepted(self):
        import urllib.request
        import io as _io

        class FakeResp(_io.BytesIO):
            status = 200
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False

        orig_urlopen = urllib.request.urlopen
        def fake_urlopen(url, timeout=None):
            return FakeResp(json.dumps({"loaded": True}).encode("utf-8"))
        urllib.request.urlopen = fake_urlopen
        try:
            runner = lap.RealRunner(
                "model.gguf", port=18080, ctx_size=8192,
                engine_bin="/bin/fake", log_dir=None,
                sleep=lambda s: None)
            runner._wait_health(18080, lambda s: None, self._fake_proc())
        finally:
            urllib.request.urlopen = orig_urlopen

    def test_loading_reply_is_not_healthy_and_exit_is_detected(self):
        import urllib.request
        import io as _io
        orig_urlopen = urllib.request.urlopen

        class FakeResp(_io.BytesIO):
            status = 503
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False

        def fake_urlopen(url, timeout=None):
            return FakeResp(json.dumps({"status": "loading model"}).encode("utf-8"))
        urllib.request.urlopen = fake_urlopen
        try:
            runner = lap.RealRunner(
                "model.gguf", port=18080, ctx_size=8192,
                engine_bin="/bin/fake", log_dir=None,
                sleep=lambda s: None)
            with self.assertRaises(RuntimeError) as ctx:
                runner._wait_health(18080, lambda s: None, self._fake_proc(),
                                   tries=3)
            self.assertIn("did not become healthy", str(ctx.exception))
        finally:
            urllib.request.urlopen = orig_urlopen

    def test_early_child_exit_detected_during_health_wait(self):
        class ExitProc:
            def poll(self):
                return 1
            def terminate(self):
                pass
            def wait(self, timeout=None):
                return 1
            def kill(self):
                pass
        runner = lap.RealRunner(
            "model.gguf", port=18080, ctx_size=8192,
            engine_bin="/bin/fake", log_dir=None,
            sleep=lambda s: None)
        with self.assertRaises(RuntimeError) as ctx:
            runner._wait_health(18080, lambda s: None, ExitProc())
        self.assertIn("exited with code 1", str(ctx.exception))


class TestAutoPlanDerivation(unittest.TestCase):
    """plan_baseline_placement with a realistic autofit plan dict (the
    candidate dicts have no n_cpu_moe key): derive from cpu_layers and the
    split text."""

    def _facts(self):
        return {
            "name": "Qwen4-35B-A3B-Q4_K_M.gguf",
            "path": "model.gguf",
            "layers": [{"index": i, "expert_bytes": 522190848, "passes": 1}
                        for i in range(40)],
        }

    def _realistic_plan(self):
        return {
            "model": "Qwen4-35B-A3B-Q4_K_M.gguf",
            "fits": True,
            "top": {"style": "--n-cpu-moe", "kv": "q8_0", "context": 8192,
                    "cpu_expert_gib": 4.18, "gpu_expert_gib": 13.98,
                    "cpu_layers": [0, 1, 2, 3, 4, 5, 6, 7, 8],
                    "gpu_layers": list(range(9, 40)), "fits": True},
            "candidates": [
                {"style": "--n-cpu-moe", "kv": "q8_0", "context": 8192,
                 "cpu_expert_gib": 4.18, "gpu_expert_gib": 13.98,
                 "cpu_layers": [0, 1, 2, 3, 4, 5, 6, 7, 8],
                 "fits": True, "kv_label": "changes output"},
            ],
            "split": "31 expert layers on the GPU, 9 on the CPU",
            "lossless_top": {"style": "--n-cpu-moe", "kv": "f16",
                             "context": 4096, "cpu_expert_gib": 4.18,
                             "gpu_expert_gib": 13.98,
                             "cpu_layers": [0, 1, 2, 3, 4, 5, 6, 7, 8],
                             "gpu_layers": list(range(9, 40)),
                             "kv_label": None, "fits": True,
                             "est_tps": 278.89},
            "n_fitting": 801, "cap_gib": 14.0, "vram_total_mib": 16384,
        }

    def test_derives_n_cpu_moe_from_lossless_top_cpu_layers(self):
        import saint_observer.autofit as autofit
        orig_facts = autofit.model_facts_from_gguf
        orig_plan = autofit.plan
        autofit.model_facts_from_gguf = lambda path: self._facts()
        autofit.plan = lambda facts, vram, cap: self._realistic_plan()
        try:
            out = lap.plan_baseline_placement("model.gguf", 16384.0, 14.0)
            self.assertEqual(out["n_cpu_moe"], 9)
            self.assertEqual(out["total_layers"], 40)
            self.assertIn("auto-fit plan", out["why"])
        finally:
            autofit.model_facts_from_gguf = orig_facts
            autofit.plan = orig_plan

    def test_derives_n_cpu_moe_from_split_text(self):
        import saint_observer.autofit as autofit
        orig_facts = autofit.model_facts_from_gguf
        orig_plan = autofit.plan
        plan = {
            "model": "model.gguf",
            "fits": True,
            "split": "31 expert layers on the GPU, 9 on the CPU",
            "candidates": [],
            "lossless_top": {"style": "--n-cpu-moe", "kv": "f16",
                             "fits": True},
        }
        autofit.model_facts_from_gguf = lambda path: self._facts()
        autofit.plan = lambda facts, vram, cap: plan
        try:
            out = lap.plan_baseline_placement("model.gguf", 16384.0, 14.0)
            self.assertEqual(out["n_cpu_moe"], 9)
        finally:
            autofit.model_facts_from_gguf = orig_facts
            autofit.plan = orig_plan

    def test_no_lossless_plan_refused(self):
        import saint_observer.autofit as autofit
        orig_facts = autofit.model_facts_from_gguf
        orig_plan = autofit.plan
        plan = {"fits": False, "candidates": [], "lossless_top": None,
                "split": None}
        autofit.model_facts_from_gguf = lambda path: self._facts()
        autofit.plan = lambda facts, vram, cap: plan
        try:
            out = lap.plan_baseline_placement("model.gguf", 16384.0, 14.0)
            self.assertIsNone(out)
        finally:
            autofit.model_facts_from_gguf = orig_facts
            autofit.plan = orig_plan


class TestFallbackStepping(unittest.TestCase):
    """The fallback placement is probed and, when it fails with GPU OOM,
    larger --n-cpu-moe values are tried step by step and recorded."""

    def _fake_facts(self):
        return {"name": "model.gguf", "path": "model.gguf",
                "layers": [{"index": i, "expert_bytes": 522190848, "passes": 1}
                            for i in range(40)]}

    def _realistic_plan(self):
        return {
            "fits": True,
            "split": "31 expert layers on the GPU, 9 on the CPU",
            "candidates": [],
            "lossless_top": {"style": "--n-cpu-moe", "kv": "f16",
                             "fits": True,
                             "cpu_layers": [0, 1, 2, 3, 4, 5, 6, 7, 8]},
        }

    def test_step_up_past_oom_and_record_failed_tries(self):
        import saint_observer.autofit as autofit
        orig_facts = autofit.model_facts_from_gguf
        orig_plan = autofit.plan
        autofit.model_facts_from_gguf = lambda path: self._fake_facts()
        autofit.plan = lambda facts, vram, cap: self._realistic_plan()
        try:
            calls = []
            def run(overrides, rep):
                calls.append(dict(overrides))
                if not overrides:
                    raise RuntimeError(
                        "llama-server exited with code 1 during health "
                        "wait (allocating 20628.48 MiB on device 0: cudaMalloc "
                        "failed: out of memory)")
                n = overrides.get("n-cpu-moe", 0)
                if n == 9:
                    raise RuntimeError(
                        "llama-server exited with code 1 during health wait "
                        "(GPU out of memory)")
                return {"tta_seconds": 2.0, "tok_per_s": 100.0,
                        "output_md5": "same"}
            import types
            args = types.SimpleNamespace(
                target="llamacpp", model="model.gguf", log_dir="logs",
                port=None, ctx_size=8192, reps=1, noise=0.02,
                knobs=None, include_output_changing=False, technical=False,
                json=False, dry_run=False, engine_bin=None,
                baseline_n_cpu_moe=None, vram_mib=16384, cap_gib=14.0)
            err = io.StringIO()
            out = io.StringIO()
            rc = lap.cmd_tune(args, out=out, err=err, runner=run,
                              os_sensor={"os": "linux",
                                          "features": {"llama_cpp_cuda": True,
                                                       "llama_cpp_metal": False}})
            self.assertEqual(rc, 0)
            text = out.getvalue()
            self.assertIn("--n-cpu-moe 10", text)
            self.assertIn("baseline fallback used", err.getvalue())
            self.assertIn("tried", err.getvalue())
        finally:
            autofit.model_facts_from_gguf = orig_facts
            autofit.plan = orig_plan

    def test_all_oom_fallback_refused(self):
        import saint_observer.autofit as autofit
        orig_facts = autofit.model_facts_from_gguf
        orig_plan = autofit.plan
        autofit.model_facts_from_gguf = lambda path: self._fake_facts()
        autofit.plan = lambda facts, vram, cap: self._realistic_plan()
        try:
            # every n-cpu-moe fails with OOM
            def run(overrides, rep):
                if not overrides:
                    raise RuntimeError("GPU out of memory")
                raise RuntimeError("GPU out of memory")
            import types
            args = types.SimpleNamespace(
                target="llamacpp", model="model.gguf", log_dir="logs",
                port=None, ctx_size=8192, reps=1, noise=0.02,
                knobs=None, include_output_changing=False, technical=False,
                json=False, dry_run=False, engine_bin=None,
                baseline_n_cpu_moe=None, vram_mib=16384, cap_gib=14.0)
            err = io.StringIO()
            rc = lap.cmd_tune(args, out=io.StringIO(), err=err, runner=run,
                              os_sensor={"os": "linux",
                                          "features": {"llama_cpp_cuda": True,
                                                       "llama_cpp_metal": False}})
            self.assertEqual(rc, 2)
            self.assertIn("could not load", err.getvalue())
            self.assertIn("--n-cpu-moe", err.getvalue())
        finally:
            autofit.model_facts_from_gguf = orig_facts
            autofit.plan = orig_plan


class TestWarmupAndMeasurement(unittest.TestCase):
    """Warmup, spread, identity, engine version, failure reason: fakes."""

    def _fake_popen(self):
        import subprocess

        class FakeProc:
            def __init__(self):
                self.returncode = None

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
            return FakeProc()
        return popen

    def test_warmup_request_precedes_measurement(self):
        posts = []

        def post_json(req):
            posts.append(req)
            return ({"choices": [{"message": {"content": "answer"}}],
                      "usage": {"completion_tokens": 5}}, 1.0)

        sdir = tempfile.mkdtemp(prefix="lap-warmup-", dir=os.environ["TMPDIR"])
        runner = lap.RealRunner(
            "model.gguf", port=18080, ctx_size=8192, log_dir=sdir,
            popen=self._fake_popen(), sleep=lambda s: None,
            health_probe=(lambda port: True),
            post_json=post_json,
            engine_bin="/nonexistent/llama-b12977/llama-server",
            version_fn=lambda b: "fake-v1")
        runner({}, 0)
        self.assertEqual(len(posts), 2)

    def test_warmup_failure_is_best_effort_and_recorded(self):
        calls = []

        def post_json(req):
            calls.append(req)
            if len(calls) <= 3:
                raise RuntimeError("warmup failed")
            return ({"choices": [{"message": {"content": "answer"}}],
                      "usage": {"completion_tokens": 5}}, 1.0)

        sdir = tempfile.mkdtemp(prefix="lap-warmup-fail-", dir=os.environ["TMPDIR"])
        runner = lap.RealRunner(
            "model.gguf", port=18080, ctx_size=8192, log_dir=sdir,
            popen=self._fake_popen(), sleep=lambda s: None,
            health_probe=(lambda port: True),
            post_json=post_json,
            engine_bin="/nonexistent/llama-b12977/llama-server",
            version_fn=lambda b: "fake-v1")
        rec = runner({}, 0)
        self.assertTrue(rec["warmup_failed"])

    def test_summarize_reps_spread_present(self):
        recs = [
            {"tta_seconds": 1.0, "tok_per_s": 10.0, "output_md5": "a"},
            {"tta_seconds": 2.0, "tok_per_s": 20.0, "output_md5": "b"},
            {"tta_seconds": 3.0, "tok_per_s": 30.0, "output_md5": "c"},
        ]
        out = lap.summarize_reps(recs)
        self.assertEqual(out["tta_spread"]["min"], 1.0)
        self.assertEqual(out["tta_spread"]["max"], 3.0)
        self.assertEqual(out["tps_spread"]["min"], 10.0)
        self.assertEqual(out["tps_spread"]["max"], 30.0)
        self.assertEqual(out["tta_spread"]["median_abs_deviation"], 1.0)
        self.assertEqual(out["tps_spread"]["median_abs_deviation"], 10.0)

    def test_engine_version_fallback_from_binary_path(self):
        runner = lap.RealRunner(
            "model.gguf", engine_bin="/nonexistent/llama-b12977/llama-server",
            version_fn=None)
        self.assertEqual(runner.engine_version(), "b12977")

    def test_one_prompt_failure_reports_clear_reason(self):
        def post_json(req):
            raise RuntimeError("remote end closed connection without response")

        runner = lap.RealRunner(
            "model.gguf", port=18080, log_dir="logs",
            popen=self._fake_popen(), sleep=lambda s: None,
            health_probe=(lambda port: True),
            post_json=post_json,
            engine_bin="/nonexistent/llama-b12977/llama-server",
            version_fn=lambda b: "fake-v1")
        with self.assertRaises(RuntimeError) as ctx:
            runner._one_prompt(18080, "prompt")
        message = str(ctx.exception)
        self.assertIn("after", message)
        self.assertIn("connection closed", message)

    def test_identity_recorded_per_tried_trial(self):
        class FakeRunnerWithPrompts:
            prompts = ["hello prompt"]

            def __init__(self):
                self.calls = []

            def __call__(self, overrides, rep):
                self.calls.append(dict(overrides))
                if overrides.get("gpu-layers") == 48:
                    return {"tta_seconds": 1.0, "tok_per_s": 40.0,
                            "output_md5": "cand", "engine_bin": "/bin/fake",
                            "engine_log": "log", "warmup_failed": False}
                return {"tta_seconds": 2.0, "tok_per_s": 30.0,
                        "output_md5": "same", "engine_bin": "/bin/fake",
                        "engine_log": "log", "warmup_failed": False}

        fake = FakeRunnerWithPrompts()
        proposal = lap.coordinate_descent(fake, knobs=["gpu-layers"], reps=1)
        self.assertTrue(proposal["tried"])
        cand = [t for t in proposal["tried"]
                if t.get("knob") == "gpu-layers"]
        self.assertTrue(cand)
        labels = [t.get("identity") for t in cand]
        self.assertTrue(any(l == lap.CHANGES_OUTPUT for l in labels))
        self.assertTrue(any(l != "not measured" for l in labels))

    def test_cmd_tune_passes_max_new_and_prompt(self):
        import types
        import io

        class FakeRunner2:
            prompts = ["hello"]

            def __init__(self, *args, **kwargs):
                pass

            def __call__(self, overrides, rep):
                return {"tta_seconds": 2.0, "tok_per_s": 300.0,
                        "output_md5": "same", "engine_bin": "/bin/fake",
                        "engine_log": "log", "warmup_failed": False}

            def engine_binary(self):
                return "/bin/fake"

            def engine_version(self):
                return "fake-v1"

        args = types.SimpleNamespace(
            target="llamacpp", model="model.gguf", log_dir="logs",
            port=None, ctx_size=8192, reps=2, noise=0.02,
            knobs=None, include_output_changing=False, technical=False,
            json=False, dry_run=False, engine_bin=None,
            baseline_n_cpu_moe=None, vram_mib=None, cap_gib=None,
            max_new=128, prompt="hello")
        io_obj = types.SimpleNamespace(
            state_dir=tempfile.mkdtemp(prefix="lap-cli-maxnew-",
                                       dir=os.environ["TMPDIR"]))
        out = io.StringIO()
        rc = lap.cmd_tune(args, out=out, err=io.StringIO(),
                          runner=FakeRunner2(), io=io_obj,
                          os_sensor={"os": "linux",
                                     "features": {"llama_cpp_cuda": True,
                                                    "llama_cpp_metal": False}})
        self.assertEqual(rc, 0)
        self.assertIn("max_new 128", out.getvalue())


if __name__ == "__main__":
    unittest.main()


class TestRealRunnerCachePrompt(unittest.TestCase):
    """Every measurement request carries cache_prompt False (sweep7)."""

    def test_request_body_sends_cache_prompt_false(self):
        captured = []

        def post_json(req):
            captured.append(req.data)
            return ({"choices": [{"message": {"content": "answer"}}],
                      "usage": {"completion_tokens": 5}}, 1.0)

        argv_capture = []
        sdir = tempfile.mkdtemp(prefix="lap-cache-", dir=os.environ["TMPDIR"])
        import subprocess

        class FakeProc:
            def __init__(self):
                self.returncode = None

            def poll(self):
                return None

            def wait(self, timeout=None):
                return 0

            def terminate(self):
                pass

            def kill(self):
                pass

        def popen(argv, stdout=None, stderr=None):
            return FakeProc()

        runner = lap.RealRunner(
            "model.gguf", port=18080, ctx_size=8192,
            engine_bin="/bin/fake", log_dir=sdir,
            popen=popen, sleep=lambda s: None,
            version_fn=lambda b: "fake-v1",
            health_probe=lambda port: True,
            post_json=post_json)
        runner.__call__({}, 0)
        bodies = [json.loads(d.decode("utf-8")) for d in captured]
        self.assertTrue(bodies, "requests were not captured")
        for body in bodies:
            self.assertFalse(body.get("cache_prompt"))
        self.assertEqual(bodies[0].get("temperature"), 0)
        self.assertEqual(bodies[0].get("max_tokens"), runner.max_new)


class TestRealRunnerCrashReason(unittest.TestCase):
    """Server crash is recorded from exit code and log tail."""

    def test_oom_crash_recorded_from_exit_code_and_log(self):
        sdir = tempfile.mkdtemp(prefix="lap-crash-", dir=os.environ["TMPDIR"])

        class FakeProc:
            def __init__(self):
                self.returncode = None

            def poll(self):
                return None

            def wait(self, timeout=None):
                self.returncode = -6
                return -6

            def terminate(self):
                pass

            def kill(self):
                pass

        def popen(argv, stdout=None, stderr=None):
            if stdout is not None:
                stdout.write((
                    "CUDA error: out of memory\n"
                    "cudaMalloc failed: out of memory\n"
                    "ggml_abort: CUDA error\n").encode("utf-8"))
            return FakeProc()

        def post_json(req):
            raise RuntimeError(
                "generation request failed after 3 attempts: "
                "<urlopen error [Errno 111] Connection refused>")

        runner = lap.RealRunner(
            "model.gguf", port=18080, ctx_size=8192,
            engine_bin="/bin/fake", log_dir=sdir,
            popen=popen, sleep=lambda s: None,
            version_fn=lambda b: "fake-v1",
            health_probe=lambda port: True,
            post_json=post_json)
        with self.assertRaises(RuntimeError) as ctx:
            runner.__call__({}, 0)
        message = str(ctx.exception)
        self.assertIn("server crashed: CUDA out of memory", message)
        self.assertIn("exit -6", message)
        self.assertIn("SIGABRT", message)
        self.assertIn("out of memory", message)

    def test_crash_reason_returns_none_without_evidence(self):
        self.assertIsNone(lap._crash_reason(None, ""))
        self.assertIsNone(lap._crash_reason(None, "healthy server startup"))


class TestIdentityComparatorPairing(unittest.TestCase):
    """BUG 3: identity labels come from paired md5s, pre-sweep baseline."""

    def test_label_from_paired_reports_genuine_differences(self):
        label, _ = lap.label_from_paired(["base"], ["base"])
        self.assertEqual(label, lap.LOSSLESS)
        label, _ = lap.label_from_paired(["base"], ["other"])
        self.assertEqual(label, lap.CHANGES_OUTPUT)
        # different-length candidate md5 lists still compare by first
        label, _ = lap.label_from_paired(["base", "base"], ["base"])
        self.assertEqual(label, lap.LOSSLESS)
        # empty md5s are unmeasured, not a different output
        label, basis = lap.label_from_paired([], ["x"])
        self.assertEqual(label, lap.CHANGES_OUTPUT)

    def test_winner_identity_compared_to_baseline_before_sweep(self):
        class FakeRunner:
            def __call__(self, overrides, rep):
                md5 = "base" if not overrides else "cand"
                tta = 2.0 if not overrides else 1.0
                return {"tta_seconds": tta, "tok_per_s": 100.0,
                        "output_md5": md5, "engine_bin": "/bin/fake",
                        "engine_log": "log", "warmup_failed": False}

        proposal = lap.coordinate_descent(
            FakeRunner(), knobs=["gpu-layers"], reps=1)
        winner = proposal["winner"]
        self.assertEqual(winner["identity"], lap.CHANGES_OUTPUT)
        self.assertIn("cand", winner.get("output_md5s") or [])


class TestTailScanWidened(unittest.TestCase):
    def test_oom_line_above_last_20_lines_is_seen(self):
        sdir = tempfile.mkdtemp(prefix="lap-tail-", dir=os.environ["TMPDIR"])
        path = os.path.join(sdir, "trial.log")
        lines = ["0.13.077.317 E CUDA error: out of memory"] + [
            "filler line %d" % i for i in range(60)] + [
            "ggml_abort: CUDA error", "abort stack trace follows"]
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        tail = lap._read_log_tail(path)
        self.assertIn("out of memory", tail)
        reason = lap._crash_reason(-6, tail)
        self.assertEqual(reason, "server crashed: CUDA out of memory (exit -6 / SIGABRT)")

    def test_small_log_read_whole(self):
        sdir = tempfile.mkdtemp(prefix="lap-tail-", dir=os.environ["TMPDIR"])
        path = os.path.join(sdir, "trial.log")
        with open(path, "w", encoding="utf-8") as f:
            f.write("CUDA error: out of memory\nggml_abort: CUDA error\n")
        tail = lap._read_log_tail(path)
        self.assertIn("out of memory", tail)

    def test_abort_still_matched_when_no_oom(self):
        self.assertEqual(
            lap._crash_reason(-6, "ggml_abort: CUDA error\nstack"),
            "server crashed: abort (exit -6 / SIGABRT)")


class TestTriedMd5AndDivergence(unittest.TestCase):
    def test_tried_entries_store_md5s_and_divergence(self):
        class FakeRunner:
            def __call__(self, overrides, rep):
                if not overrides:
                    return {"tta_seconds": 2.0, "tok_per_s": 30.0,
                            "output_md5": "base"}
                return {"tta_seconds": 1.0, "tok_per_s": 40.0,
                        "output_md5": "cand"}
        proposal = lap.coordinate_descent(
            FakeRunner(), knobs=["batch-size"], reps=2)
        tried = [t for t in proposal["tried"] if t.get("knob") == "batch-size"]
        self.assertTrue(tried)
        for t in tried:
            self.assertEqual(t.get("output_md5s"), ["cand", "cand"])
            self.assertEqual(t.get("divergence"),
                             "candidate differs from the baseline")

    def test_baseline_rep_divergence_recorded(self):
        class FakeRunner:
            def __init__(self):
                self.calls = 0

            def __call__(self, overrides, rep):
                if not overrides:
                    self.calls += 1
                    return {"tta_seconds": 2.0, "tok_per_s": 30.0,
                            "output_md5": "a" if rep == 0 else "b"}
                return {"tta_seconds": 1.0, "tok_per_s": 40.0,
                        "output_md5": "a"}
        proposal = lap.coordinate_descent(
            FakeRunner(), knobs=["batch-size"], reps=2)
        tried = [t for t in proposal["tried"] if t.get("knob") == "batch-size"]
        self.assertTrue(tried)
        for t in tried:
            self.assertEqual(t.get("divergence"),
                             "baseline differs between its own reps")

    def test_report_shows_baseline_and_tried_md5s_with_technical(self):
        class FakeRunner:
            def __call__(self, overrides, rep):
                md5 = "base" if not overrides else "cand"
                tta = 2.0 if not overrides else 1.0
                return {"tta_seconds": tta, "tok_per_s": 100.0,
                        "output_md5": md5}
        proposal = lap.coordinate_descent(
            FakeRunner(), knobs=["batch-size"], reps=1)
        text = lap.render_proposal(proposal, technical=True)
        self.assertIn("baseline output md5s", text)
        self.assertIn("output md5s", text)
        self.assertIn("base", text)
        self.assertIn("cand", text)

    def test_report_without_technical_omits_tried_md5s_but_keeps_identity(self):
        class FakeRunner:
            def __call__(self, overrides, rep):
                md5 = "base" if not overrides else "cand"
                tta = 2.0 if not overrides else 1.0
                return {"tta_seconds": tta, "tok_per_s": 100.0,
                        "output_md5": md5}
        proposal = lap.coordinate_descent(
            FakeRunner(), knobs=["batch-size"], reps=1)
        text = lap.render_proposal(proposal)
        self.assertNotIn("baseline output md5s", text)
        self.assertIn("identity:", text)
