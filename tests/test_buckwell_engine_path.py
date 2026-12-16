import contextlib
import io
import json
import os
import subprocess
import unittest
from unittest import mock

from saint_observer import buckwell_cli, cli
from saint_observer.engines import buckwell


def _sensor(os_name="linux", basalt=True):
    return {"os": os_name, "features": {"basalt": basalt}}


QWEN4_STDOUT = """speculation              3 rounds of 10, drafts accepted 0 of 14 (0.000), 1.00 tokens per round
prompt  : 1 2 3
output  : 4 5 6
decode                   3 tokens in 367.4 ms  ->  8.17 tok/s
prefill                  2 tokens in 1054.3 ms  ->  1.90 tok/s  (time to first token 9828.9 ms)
"""


class BuckwellPathCase(unittest.TestCase):
    def setUp(self):
        patches = [
            mock.patch.dict(os.environ, {"SAINT_BUCKWELL_BIN": "/opt/buckwell"}),
            mock.patch.object(buckwell.os.path, "isfile", return_value=True),
            mock.patch.object(buckwell.os, "access", return_value=True),
        ]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)


class TestArgumentBuilding(BuckwellPathCase):
    def test_default_argv_stays_minimal_without_generate_or_serve(self):
        argv = buckwell.launch_command(
            model_path="~/packs/stock.basalt", tokens=[1, 2, 3]
        )
        expected_model = os.path.expanduser("~/packs/stock.basalt")
        self.assertEqual(
            argv,
            ["/opt/buckwell", "--model", expected_model, "--tokens", "1,2,3"],
        )

    def test_builds_longer_generation_and_sampling_arguments(self):
        argv = buckwell.launch_command(
            model_path="/packs/stock.basalt",
            tokens=[10, 20],
            max_new=128,
            max_context=8192,
            kv="int8",
            spec=8,
            stop_eos=True,
            eos_ids=[151645, 151643],
            seed=42,
            temperature=0.7,
            top_k=40,
            top_p=0.95,
            reproducible=True,
            extra_args=["--prefill", "auto:8192"],
        )
        self.assertEqual(
            argv,
            [
                "/opt/buckwell", "--model", "/packs/stock.basalt",
                "--tokens", "10,20",
                "--max-new", "128",
                "--max-context", "8192",
                "--kv", "int8",
                "--spec", "8",
                "--stop-eos",
                "--eos-ids", "151645,151643",
                "--seed", "42",
                "--temperature", "0.7",
                "--top-k", "40",
                "--top-p", "0.95",
                "--reproducible",
                "--prefill", "auto:8192",
            ],
        )

    def test_rejects_invalid_generation_arguments(self):
        cases = [
            ({"max_new": 0}, "--max-new"),
            ({"max_new": -4}, "--max-new"),
            ({"max_new": True}, "--max-new"),
            ({"max_new": buckwell.MAX_NEW_LIMIT + 1}, "--max-new"),
            ({"max_new": 64, "max_context": 32}, "--max-context"),
            ({"max_context": 2147483640}, "--max-context"),
            ({"kv": "fp8"}, "--kv"),
            ({"spec": -1}, "--spec"),
            ({"seed": -1}, "--seed"),
            ({"seed": 1 << 64}, "--seed"),
            ({"temperature": -0.1}, "--temperature"),
            ({"top_p": 0.0}, "--top-p"),
            ({"top_p": 1.1}, "--top-p"),
            ({"top_k": -1}, "--top-k"),
            ({"eos_ids": [-1]}, "non-negative integers"),
            ({"route_tail_skip": 0}, "--route-tail-skip"),
            ({"relaxed_drafting": 0.0}, "--relaxed-drafting"),
            ({"relaxed_drafting": 1.5}, "--relaxed-drafting"),
        ]
        for kwargs, message in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(RuntimeError, message):
                    buckwell.launch_command(
                        model_path="/packs/stock.basalt", tokens=[1, 2, 3], **kwargs
                    )

    def test_rejects_prompt_and_generation_exceeding_max_context(self):
        with self.assertRaisesRegex(RuntimeError, "leave room"):
            buckwell.launch_command(
                model_path="/packs/stock.basalt",
                tokens=[1, 2, 3],
                max_context=3,
            )
        with self.assertRaisesRegex(RuntimeError, "exceeds"):
            buckwell.launch_command(
                model_path="/packs/stock.basalt",
                tokens=[1, 2, 3],
                max_new=10,
                max_context=12,
            )

    def test_rejects_reserved_or_malformed_extra_args(self):
        for extras in (
            ["--model", "/other.basalt"],
            ["--tokens=1,2"],
            ["--serve"],
            ["serve"],
            ["generate"],
            ["--max-new", "99"],
            [""],
            [7],
            "--spec 8",
        ):
            with self.subTest(extras=extras):
                with self.assertRaises(RuntimeError):
                    buckwell.launch_command(
                        model_path="/packs/stock.basalt",
                        tokens=[1, 2, 3],
                        extra_args=extras,
                    )

    def test_lossy_flags_are_reported_in_plan(self):
        plan = buckwell.launch_plan(
            _sensor(),
            model_path="/packs/stock.basalt",
            tokens=[1, 2, 3],
            max_new=32,
            route_tail_skip=5,
            relaxed_drafting=0.5,
        )
        self.assertEqual(plan["lossy_flags"], ["--route-tail-skip", "--relaxed-drafting"])
        self.assertEqual(plan["label"], "changes output")
        self.assertIn("--route-tail-skip", plan["argv"])
        self.assertIn("--relaxed-drafting", plan["argv"])

    def test_plan_records_request_and_does_not_claim_cross_path_identity(self):
        plan = buckwell.launch_plan(
            _sensor(),
            model_path="/packs/stock.basalt",
            tokens=[1, 2, 3],
            max_new=24,
            seed=7,
            temperature=0.0,
        )
        self.assertEqual(
            plan["generation_request"],
            {
                "path": "one-shot",
                "prompt_tokens": [1, 2, 3],
                "max_new": 24,
                "sampling": {
                    "seed": 7,
                    "temperature": 0.0,
                    "top_k": None,
                    "top_p": None,
                },
            },
        )
        self.assertEqual(
            plan["path_identity"]["status"],
            "not-claimed-identical",
        )

    def test_matched_comparison_plan_shares_prompt_and_limit_and_records_reproducibility(self):
        plan = buckwell.launch_plan(
            _sensor(),
            model_path="/packs/stock.basalt",
            tokens=[1, 2, 3],
            max_new=24,
            seed=7,
            temperature=0.0,
            reproducible=True,
            matched_comparison=True,
        )
        comparison = plan["matched_comparison"]
        self.assertEqual(comparison["prompt_tokens"], [1, 2, 3])
        self.assertEqual(comparison["max_new"], 24)
        self.assertEqual(comparison["matched_fields"], ["prompt_token_ids", "max_new"])
        self.assertEqual(
            comparison["resident_gen_request"],
            "GEN 24 temperature=0.0 seed=7 1,2,3",
        )
        self.assertIn("--reproducible", comparison["one_shot_argv"])
        self.assertIn("--reproducible", comparison["resident_argv"])
        self.assertTrue(comparison["reproducible_requested"])
        self.assertEqual(comparison["path_identity"]["status"], "not-claimed-identical")
        self.assertTrue(comparison["advice_only"])

    def test_matched_comparison_requires_explicit_max_new_and_matched_generation_options(self):
        with self.assertRaisesRegex(RuntimeError, "explicit --max-new"):
            buckwell.launch_plan(
                _sensor(),
                model_path="/packs/stock.basalt",
                tokens=[1, 2, 3],
                matched_comparison=True,
            )
        with self.assertRaisesRegex(RuntimeError, "one-shot-only"):
            buckwell.launch_plan(
                _sensor(),
                model_path="/packs/stock.basalt",
                tokens=[1, 2, 3],
                max_new=24,
                stop_eos=True,
                matched_comparison=True,
            )

    def test_matched_comparison_records_reproducible_as_not_requested_by_default(self):
        plan = buckwell.launch_plan(
            _sensor(),
            model_path="/packs/stock.basalt",
            tokens=[4, 5],
            max_new=8,
            matched_comparison=True,
        )
        comparison = plan["matched_comparison"]
        self.assertFalse(comparison["reproducible_requested"])
        self.assertNotIn("--reproducible", comparison["one_shot_argv"])
        self.assertNotIn("--reproducible", comparison["resident_argv"])

    def test_serve_command_and_memory_cap_scope(self):
        argv = buckwell.serve_command(
            model_path="/packs/stock.basalt", max_context=4096, kv="int8"
        )
        self.assertEqual(
            argv,
            ["/opt/buckwell", "--model", "/packs/stock.basalt", "--serve",
             "--max-context", "4096", "--kv", "int8"],
        )
        scoped = buckwell.scoped_argv(
            argv, memory_cap_gib=14, environ={"TMPDIR": "/scratch"}
        )
        self.assertEqual(scoped[:4], ["systemd-run", "--user", "--scope", "-p"])
        self.assertIn("MemoryMax=14G", scoped)
        self.assertIn("--setenv=TMPDIR=/scratch", scoped)
        self.assertEqual(scoped[-len(argv):], argv)


class TestModelPathHandling(unittest.TestCase):
    def test_refuses_missing_or_unreadable_model_and_gguf(self):
        env = {"SAINT_BUCKWELL_BIN": "/opt/buckwell"}
        with mock.patch.dict(os.environ, env):
            with mock.patch.object(buckwell.os.path, "isfile", side_effect=[True, False]), \
                    mock.patch.object(buckwell.os, "access", return_value=True):
                with self.assertRaisesRegex(RuntimeError, "model file does not exist"):
                    buckwell.launch_command(model_path="/missing.basalt", tokens=[1])
            with mock.patch.object(buckwell.os.path, "isfile", return_value=True):
                with mock.patch.object(buckwell.os, "access", side_effect=[True, False]):
                    with self.assertRaisesRegex(RuntimeError, "not readable"):
                        buckwell.launch_command(model_path="/locked.basalt", tokens=[1])
                with mock.patch.object(buckwell.os, "access", return_value=True):
                    with self.assertRaisesRegex(RuntimeError, "not .*gguf"):
                        buckwell.launch_command(model_path="/model.gguf", tokens=[1])

    def test_refuses_non_executable_binary(self):
        with mock.patch.dict(os.environ, {"SAINT_BUCKWELL_BIN": "/opt/buckwell"}):
            with mock.patch.object(buckwell.os.path, "isfile", return_value=True):
                with mock.patch.object(buckwell.os, "access", return_value=False):
                    with self.assertRaisesRegex(RuntimeError, "not executable"):
                        buckwell.launch_command(model_path="/pack.basalt", tokens=[1])


class TestResponseParsing(unittest.TestCase):
    def test_parses_qwen4_output_block_and_timings(self):
        result = buckwell.parse_generation_output(QWEN4_STDOUT)
        self.assertEqual(result["prompt_tokens"], [1, 2, 3])
        self.assertEqual(result["tokens"], [4, 5, 6])
        self.assertEqual(result["n_generated"], 3)
        self.assertEqual(result["tokens_md5"], buckwell.tokens_md5([4, 5, 6]))
        self.assertEqual(result["decode_tps"], 8.17)
        self.assertEqual(result["prefill_tps"], 1.90)
        self.assertEqual(result["ttft_ms"], 9828.9)

    def test_parses_generic_token_lines(self):
        result = buckwell.parse_generation_output("T 11\nT 12\n", "decode 2 tokens in 50.0 ms -> 40.00 tok/s")
        self.assertEqual(result["tokens"], [11, 12])
        self.assertEqual(result["decode_tps"], 40.0)

    def test_rejects_disagreeing_stream_and_block_tokens(self):
        with self.assertRaisesRegex(buckwell.BuckwellError, "disagree"):
            buckwell.parse_generation_output("T 4\nT 5\noutput  : 4 6\n")

    def test_rejects_decode_count_mismatch(self):
        with self.assertRaisesRegex(buckwell.BuckwellError, "reported 4 tokens"):
            buckwell.parse_generation_output("T 4\nT 5\ndecode 4 tokens in 10.0 ms -> 400.00 tok/s\n")

    def test_serve_protocol_lines(self):
        self.assertEqual(buckwell.parse_serve_line("READY 8192 stop\n")[0], "ready")
        self.assertEqual(buckwell.parse_serve_line("T 42\n"), ("token", 42))
        kind, done = buckwell.parse_serve_line(
            "DONE 3 3 10.0 100.0 length 2 4 0 5 5 0 0 0.0 3 0 2\n"
        )
        self.assertEqual(kind, "done")
        self.assertEqual(done["finish"], "length")
        self.assertEqual(done["drafts_accepted"], 2)
        self.assertEqual(buckwell.parse_serve_line("ERR out of memory\n"), ("error", "out of memory"))


class TestExplicitInvocation(BuckwellPathCase):
    def _completed(self, returncode=0, stdout=QWEN4_STDOUT, stderr=""):
        return subprocess.CompletedProcess([], returncode, stdout=stdout, stderr=stderr)

    def test_run_generation_executes_once_and_parses_result(self):
        calls = []

        def fake_runner(argv, **kwargs):
            calls.append((argv, kwargs))
            return self._completed()

        plan = buckwell.launch_plan(
            _sensor(), model_path="/packs/stock.basalt", tokens=[1, 2, 3], max_new=3
        )
        self.assertEqual(calls, [])
        result = buckwell.run_generation(plan, timeout=45.0, runner=fake_runner)
        self.assertEqual(len(calls), 1)
        argv, kwargs = calls[0]
        self.assertEqual(argv, plan["argv"])
        self.assertEqual(kwargs["timeout"], 45.0)
        self.assertFalse(kwargs["check"])
        self.assertEqual(result["tokens"], [4, 5, 6])
        self.assertEqual(result["n_generated"], 3)
        self.assertEqual(result["decode_tps"], 8.17)
        self.assertEqual(result["speed_source"], "engine-reported")
        self.assertEqual(result["label"], "changes output")
        self.assertEqual(result["generation_request"]["max_new"], 3)
        self.assertEqual(
            result["path_identity"]["status"],
            "not-claimed-identical",
        )

    def test_run_generation_reports_nonzero_exit_and_stderr(self):
        def failing_runner(argv, **kwargs):
            return self._completed(returncode=2, stdout="", stderr="basalt: error: unknown argument: generate\n")

        with self.assertRaisesRegex(buckwell.BuckwellError, "status 2") as ctx:
            buckwell.run_generation(["/opt/buckwell", "generate"], runner=failing_runner)
        self.assertEqual(ctx.exception.exit_code, 2)
        self.assertIn("unknown argument", str(ctx.exception))

    def test_run_generation_handles_timeout_and_oserror(self):
        def timeout_runner(argv, **kwargs):
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

        with self.assertRaisesRegex(buckwell.BuckwellError, "timed out"):
            buckwell.run_generation(["/opt/buckwell"], runner=timeout_runner)

        def oserror_runner(argv, **kwargs):
            raise OSError("No such file or directory")

        with self.assertRaisesRegex(buckwell.BuckwellError, "failed to start"):
            buckwell.run_generation(["/opt/buckwell"], runner=oserror_runner)

    def test_run_generation_flags_error_on_empty_success(self):
        def error_runner(argv, **kwargs):
            return self._completed(returncode=0, stdout="", stderr="basalt: error: empty prompt\n")

        with self.assertRaisesRegex(buckwell.BuckwellError, "reported an error"):
            buckwell.run_generation(["/opt/buckwell"], runner=error_runner)


class _FakeStdin:
    def __init__(self, owner):
        self.owner = owner

    def write(self, text):
        self.owner.stdin_writes.append(text)
        return len(text)

    def flush(self):
        pass


class _FakeProc:
    def __init__(self, stdout_text, stderr_text="", returncode=None):
        self.stdout = io.StringIO(stdout_text)
        self.stderr = io.StringIO(stderr_text)
        self.stdin = _FakeStdin(self)
        self.stdin_writes = []
        self.returncode = returncode
        self.terminated = False
        self.killed = False

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        if self.returncode is None:
            self.returncode = 0
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = -15

    def kill(self):
        self.killed = True
        self.returncode = -9


class TestResidentSession(BuckwellPathCase):
    def test_generate_and_quit_over_line_protocol(self):
        proc = _FakeProc(
            "READY 8192 stop\n"
            "T 4\nT 5\nT 6\n"
            "DONE 3 3 10.0 100.0 length 2 4 0 5 5 0 0 0.0 3 0 2\n"
        )
        spawned = []

        def fake_popen(argv, **kwargs):
            spawned.append((argv, kwargs))
            return proc

        session = buckwell.BuckwellSession(
            ["/opt/buckwell", "--model", "/packs/stock.basalt", "--tokens", "1,2,3", "--max-new", "3"],
            popen=fake_popen,
        )
        with session:
            result = session.generate([1, 2, 3], 3, seed=7, temperature=0.0)
        self.assertEqual(result["tokens"], [4, 5, 6])
        self.assertEqual(result["prompt_tokens"], [1, 2, 3])
        self.assertEqual(
            result["generation_request"],
            {
                "path": "resident --serve",
                "prompt_tokens": [1, 2, 3],
                "max_new": 3,
                "sampling": {
                    "temperature": 0.0,
                    "top_k": None,
                    "top_p": None,
                    "seed": 7,
                },
            },
        )
        self.assertEqual(
            result["path_identity"]["status"],
            "not-claimed-identical",
        )
        self.assertEqual(result["finish"], "length")
        self.assertEqual(result["drafts_accepted"], 2)
        self.assertEqual(result["decode_tps"], 30.0)
        argv, kwargs = spawned[0]
        self.assertIn("--serve", argv)
        self.assertNotIn("--tokens", argv)
        self.assertNotIn("--max-new", argv)
        self.assertTrue(kwargs["text"])
        self.assertEqual(
            proc.stdin_writes,
            ["GEN 3 temperature=0.0 seed=7 1,2,3\n", "QUIT\n"],
        )

    def test_session_builds_gen_request_and_validates_it(self):
        self.assertEqual(
            buckwell.build_gen_request([1, 2, 3], 16, top_p=0.9, top_k=20),
            "GEN 16 top_k=20 top_p=0.9 1,2,3",
        )
        with self.assertRaises(RuntimeError):
            buckwell.build_gen_request([], 16)
        with self.assertRaises(RuntimeError):
            buckwell.build_gen_request([1], 0)

    def test_session_error_line_raises_and_quits(self):
        proc = _FakeProc("READY 8192 stop\nERR RAM guard stopped the request\n")
        session = buckwell.BuckwellSession(
            ["/opt/buckwell", "--model", "/packs/stock.basalt", "--serve"],
            popen=lambda *a, **kw: proc,
        )
        with session:
            with self.assertRaisesRegex(buckwell.BuckwellError, "RAM guard"):
                session.generate([1], 4)
        self.assertIn("QUIT\n", proc.stdin_writes)

    def test_session_exits_cleanly_if_engine_dies_before_ready(self):
        proc = _FakeProc("", "basalt: error: out of memory\n", returncode=1)
        with self.assertRaisesRegex(buckwell.BuckwellError, "before READY"):
            buckwell.BuckwellSession(
                ["/opt/buckwell", "--model", "/packs/stock.basalt", "--serve"],
                popen=lambda *a, **kw: proc,
            ).start()

    def test_session_done_count_mismatch_raises(self):
        proc = _FakeProc("READY 8192 stop\nT 4\nDONE 2 3 10.0 50.0 length 0 0 0 0 0 0 0 0.0 3 0 1\n")
        with buckwell.BuckwellSession(
            ["/opt/buckwell", "--model", "/packs/stock.basalt", "--serve"],
            popen=lambda *a, **kw: proc,
        ) as session:
            with self.assertRaisesRegex(buckwell.BuckwellError, "DONE reported 2"):
                session.generate([1], 2)


class TestCliEnginePath(unittest.TestCase):
    def _run_cli(self, args, runner=None):
        out = io.StringIO()
        run_mock = mock.Mock(
            side_effect=runner
            or (lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, stdout=QWEN4_STDOUT, stderr=""))
        )
        with mock.patch("saint_observer.oslayer.detect", return_value=_sensor()), \
                mock.patch.dict(os.environ, {"SAINT_BUCKWELL_BIN": "/opt/buckwell"}), \
                mock.patch.object(buckwell.os.path, "isfile", return_value=True), \
                mock.patch.object(buckwell.os, "access", return_value=True), \
                mock.patch.object(buckwell.subprocess, "run", run_mock), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            rc = cli.main(args)
        return rc, out.getvalue(), run_mock

    def test_advice_plan_does_not_run_even_with_new_flags(self):
        rc, text, subproc = self._run_cli([
            "buckwell", "--model", "/packs/stock.basalt", "--tokens", "1,2,3",
            "--max-new", "32", "--kv", "int8", "--seed", "7",
        ])
        self.assertEqual(rc, 0)
        self.assertIn("--max-new 32 --kv int8 --seed 7", text)
        self.assertIn("Path identity: not-claimed-identical", text)
        subproc.assert_not_called()

    def test_matched_plan_is_read_only_and_shares_both_request_inputs(self):
        rc, text, subproc = self._run_cli([
            "buckwell", "--model", "/packs/stock.basalt", "--tokens", "1,2,3",
            "--max-new", "24", "--matched-plan", "--reproducible", "--json",
        ])
        self.assertEqual(rc, 0)
        data = json.loads(text)
        comparison = data["plan"]["matched_comparison"]
        self.assertEqual(comparison["prompt_tokens"], [1, 2, 3])
        self.assertEqual(comparison["max_new"], 24)
        self.assertEqual(comparison["resident_gen_request"], "GEN 24 1,2,3")
        self.assertTrue(comparison["reproducible_requested"])
        self.assertIn("--reproducible", comparison["one_shot_argv"])
        self.assertIn("--reproducible", comparison["resident_argv"])
        self.assertEqual(comparison["path_identity"]["status"], "not-claimed-identical")
        self.assertTrue(comparison["advice_only"])
        subproc.assert_not_called()

    def test_matched_plan_text_shows_both_paths_without_starting_them(self):
        rc, text, subproc = self._run_cli([
            "buckwell", "--model", "/packs/stock.basalt", "--tokens", "7,42",
            "--max-new", "8", "--matched-plan",
        ])
        self.assertEqual(rc, 0)
        self.assertIn("One-shot argv: /opt/buckwell --model /packs/stock.basalt "
                      "--tokens 7,42 --max-new 8", text)
        self.assertIn("Resident GEN request: GEN 8 7,42", text)
        self.assertIn("Reproducible requested for both launches: no", text)
        self.assertIn("Path identity: not-claimed-identical", text)
        self.assertIn("nothing is executed", text)
        subproc.assert_not_called()

    def test_matched_plan_cannot_be_combined_with_run(self):
        with self.assertRaises(SystemExit) as raised:
            cli.main([
                "buckwell", "--model", "/packs/stock.basalt", "--tokens", "1,2,3",
                "--max-new", "24", "--matched-plan", "--run",
            ])
        self.assertEqual(raised.exception.code, 2)

    def test_explicit_run_flag_executes_once_and_prints_tokens(self):
        rc, text, subproc = self._run_cli([
            "buckwell", "--model", "/packs/stock.basalt", "--tokens", "1,2,3",
            "--max-new", "3", "--run",
        ])
        self.assertEqual(rc, 0)
        subproc.assert_called_once()
        self.assertIn("Generated token IDs: 4 5 6", text)
        self.assertIn("Path identity: not-claimed-identical", text)
        self.assertIn("Decode tok/s: 8.17 (engine-reported)", text)
        self.assertIn("not a Saint speedup or output-identity result", text)

    def test_run_failure_returns_exit_code_1(self):
        def fail(argv, **kwargs):
            return subprocess.CompletedProcess(argv, 2, stdout="", stderr="basalt: error: bad flag\n")

        rc, text, _subproc = self._run_cli([
            "buckwell", "--model", "/packs/stock.basalt", "--tokens", "1,2,3", "--run",
        ], runner=fail)
        self.assertEqual(rc, 1)
        self.assertIn("Buckwell generation failed", text)

    def test_json_plan_and_json_run(self):
        rc, text, _subproc = self._run_cli([
            "buckwell", "--model", "/packs/stock.basalt", "--tokens", "1,2,3", "--max-new", "5", "--json",
        ])
        self.assertEqual(rc, 0)
        data = json.loads(text)
        self.assertIn("--max-new", data["plan"]["argv"])
        self.assertNotIn("result", data)

        rc, text, _subproc = self._run_cli([
            "buckwell", "--model", "/packs/stock.basalt", "--tokens", "1,2,3", "--run", "--json",
        ])
        self.assertEqual(rc, 0)
        data = json.loads(text)
        self.assertEqual(data["result"]["tokens"], [4, 5, 6])
        self.assertEqual(
            data["result"]["path_identity"]["status"],
            "not-claimed-identical",
        )
        self.assertEqual(data["result"]["generation_request"]["prompt_tokens"], [1, 2, 3])
        self.assertEqual(data["label"], "changes output")

    def test_usage_errors_on_invalid_new_flags(self):
        for flag_args in (["--max-new", "0"], ["--kv", "fp8"], ["--top-p", "0"]):
            with self.subTest(flag_args=flag_args):
                err = io.StringIO()
                with mock.patch("saint_observer.oslayer.detect", return_value=_sensor("unknown", "unknown")), \
                        contextlib.redirect_stderr(err), \
                        self.assertRaises(SystemExit) as raised:
                    cli.main(["buckwell", "--model", "/packs/stock.basalt", "--tokens", "1", *flag_args])
                self.assertEqual(raised.exception.code, 2)
                self.assertIn("Saint could not confirm support", err.getvalue())


if __name__ == "__main__":
    unittest.main()
