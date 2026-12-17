"""Read-only restart-manager CLI."""
import io
import json
import os
import socket
import sys
import tempfile
import unittest
from types import SimpleNamespace

from saint_observer import cli, restart_manager_cli
from saint_observer.oslayer import UNKNOWN_PHRASE


class FakeHandle(object):
    def __init__(self, pid, port, log_path):
        self.pid = pid
        self.url = "http://127.0.0.1:%d" % port
        self.log_path = log_path


class FakeManager(object):
    def __init__(self, run_dir, approve, log_text="", journal_acceptance=None):
        self.run_dir = run_dir
        self.approve = approve
        self.journal = os.path.join(run_dir, "restarts.jsonl")
        self.log_text = log_text
        self.acceptance = journal_acceptance
        self.recorded_acceptance = []
        self.starts = []
        self.restarts = []
        self.restart_attempts = []
        self.stops = []

    def start(self, argv, env, port, label, reason):
        if not self.approve("Saint wants to START the test server"):
            raise AssertionError("start was not approved")
        self.starts.append((argv, env, port, label, reason))
        log_path = os.path.join(self.run_dir, "managed.server.log")
        with open(log_path, "x", encoding="utf-8") as handle:
            handle.write(self.log_text)
        return FakeHandle(1101, port, log_path)

    def restart(self, handle, argv, env, reason):
        self.restart_attempts.append((handle, argv, env, reason))
        if not self.approve("Saint wants to RESTART the test server"):
            return None
        self.restarts.append((handle, argv, env, reason))
        return FakeHandle(1102, int(argv[argv.index("--port") + 1]),
                          os.path.join(self.run_dir, "managed.server.log"))

    def stop(self, handle):
        self.stops.append(handle)

    def record_acceptance(self, acceptance_rate, source, **fields):
        self.recorded_acceptance.append({
            "acceptance_rate": acceptance_rate, "source": source, **fields})
        self.acceptance = {"acceptance_rate": acceptance_rate, "source": "journal",
                           "measurement_source": source}

    def latest_acceptance(self):
        return self.acceptance


class RestartManagerCliTests(unittest.TestCase):
    def run_cmd(self, argv, sensor=None):
        out = io.StringIO()
        err = io.StringIO()
        args = cli.build_parser().parse_args(argv) if hasattr(cli, "build_parser") else None
        return args

    def test_rules_do_not_start_a_server(self):
        out = io.StringIO()
        err = io.StringIO()
        args = type("A", (), {"journal": None, "json": False})()
        code = restart_manager_cli.cmd_restart_manager(
            args, os_sensor={"os": "linux"}, out=out, err=err)
        text = out.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("only llama-server processes that Saint started itself", text)
        self.assertIn("Every start or restart needs explicit approval.", text)
        self.assertIn("does not start, stop, or restart a server", text)
        self.assertIn("Saint detected Linux.", text)
        self.assertEqual(err.getvalue(), "")

    def test_unknown_os_prints_exact_phrase_and_withholds(self):
        text = restart_manager_cli.os_explanation({"os": "unknown"})
        self.assertIn(UNKNOWN_PHRASE, text)
        self.assertIn("will not recommend a restart", text)

    def test_windows_and_macos_explain_missing_proc(self):
        for name in ("windows", "macos"):
            text = restart_manager_cli.os_explanation({"os": name})
            self.assertIn("/proc/<pid>/stat", text)
            self.assertIn("not confirmed", text)

    def test_journal_summary(self):
        folder = tempfile.mkdtemp(prefix="restart-manager-journal-",
                                  dir=os.environ.get("TMPDIR"))
        path = os.path.join(folder, "restarts.jsonl")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"event": "started"}) + "\n")
            handle.write(json.dumps({"event": "stopped"}) + "\n")
            handle.write(json.dumps({"event": "started"}) + "\n")
        print("kept test journal: " + path, file=sys.stderr)
        out = io.StringIO()
        err = io.StringIO()
        args = type("A", (), {"journal": path, "json": False})()
        code = restart_manager_cli.cmd_restart_manager(
            args, os_sensor={"os": "linux"}, out=out, err=err)
        self.assertEqual(code, 0)
        self.assertIn("started: 2", out.getvalue())
        self.assertIn("stopped: 1", out.getvalue())

    def test_missing_journal_exits_2_with_os_notes(self):
        folder = tempfile.mkdtemp(prefix="restart-manager-missing-journal-",
                                  dir=os.environ.get("TMPDIR"))
        print("kept test directory: " + folder, file=sys.stderr)
        out = io.StringIO()
        err = io.StringIO()
        args = type("A", (), {
            "journal": os.path.join(folder, "missing.jsonl"), "json": False})()
        code = restart_manager_cli.cmd_restart_manager(
            args, os_sensor={"os": "linux"}, out=out, err=err)
        self.assertEqual(code, 2)
        self.assertIn("could not read journal", err.getvalue())
        self.assertIn("Linux", err.getvalue())

    def test_manage_mode_restarts_only_its_server_with_confirmation(self):
        folder = tempfile.mkdtemp(prefix="restart-manager-managed-",
                                  dir=os.environ.get("TMPDIR"))
        model = os.path.join(folder, "model.gguf")
        with open(model, "xb") as handle:
            handle.write(b"test model placeholder")
        run_dir = os.path.join(folder, "run")
        os.mkdir(run_dir)
        managers = []

        def make_manager(path, approve):
            manager = FakeManager(path, approve)
            managers.append(manager)
            return manager

        commands = iter(("restart 7\n", "y\n", "quit\n", "y\n"))
        out = io.StringIO()
        err = io.StringIO()
        args = SimpleNamespace(
            manage=True, approve_start=True, model=model, port=18190,
            draft_length=4, run_dir=run_dir,
            input_fn=lambda: next(commands),
            manager_factory=make_manager)
        print("kept managed CLI test directory: " + folder, file=sys.stderr)
        code = restart_manager_cli.cmd_restart_manager(
            args, os_sensor={"os": "linux"}, out=out, err=err)
        manager = managers[0]
        self.assertEqual(code, 0)
        self.assertEqual(err.getvalue(), "")
        self.assertIn("--spec-draft-n-max", manager.starts[0][0])
        self.assertEqual(manager.starts[0][0][
            manager.starts[0][0].index("--spec-draft-n-max") + 1], "4")
        self.assertEqual(manager.restarts[0][1][
            manager.restarts[0][1].index("--spec-draft-n-max") + 1], "7")
        self.assertIn("Approve this restart?", out.getvalue())
        self.assertIn("Managed server stopped.", out.getvalue())
        self.assertEqual(manager.stops[0].pid, 1102)

    def _run_auto(self, folder, metrics_text, log_text="", journal_acceptance=None,
                  restart_approval="y"):
        model = os.path.join(folder, "model.gguf")
        with open(model, "xb") as handle:
            handle.write(b"test model placeholder")
        draft_model = os.path.join(folder, "draft.gguf")
        with open(draft_model, "xb") as handle:
            handle.write(b"test draft placeholder")
        run_dir = os.path.join(folder, "run")
        os.mkdir(run_dir)
        managers = []

        def make_manager(path, approve):
            manager = FakeManager(path, approve, log_text, journal_acceptance)
            managers.append(manager)
            return manager

        urls = []

        def fetch(url):
            urls.append(url)
            return metrics_text

        commands = iter(("restart auto\n", restart_approval + "\n", "quit\n", "y\n"))
        out, err = io.StringIO(), io.StringIO()
        args = SimpleNamespace(
            manage=True, approve_start=True, model=model, port=18190,
            draft_length=4, gpu_layers=0, gpu_layers_draft=0, run_dir=run_dir, spec_type="draft-mtp",
            draft_model=draft_model, input_fn=lambda: next(commands),
            manager_factory=make_manager, metrics_fetch=fetch)
        code = restart_manager_cli.cmd_restart_manager(
            args, os_sensor={"os": "linux"}, out=out, err=err)
        return code, out.getvalue(), err.getvalue(), managers[0], urls

    def test_restart_auto_uses_fresh_prometheus_and_supersedes_journal(self):
        folder = tempfile.mkdtemp(prefix="restart-manager-auto-prom-",
                                  dir=os.environ.get("TMPDIR"))
        print("kept auto Prometheus test directory: " + folder, file=sys.stderr)
        metrics = ("llamacpp:spec_decode_num_draft_tokens_total 100\n"
                   "llamacpp:spec_decode_num_accepted_tokens_total 90\n")
        old = {"acceptance_rate": 0.1, "source": "journal",
               "measurement_source": "timing log"}
        code, output, error, manager, urls = self._run_auto(
            folder, metrics, journal_acceptance=old)
        self.assertEqual(code, 0)
        self.assertEqual(error, "")
        self.assertEqual(urls, ["http://127.0.0.1:18190/metrics"])
        self.assertIn("--metrics", manager.starts[0][0])
        self.assertEqual(manager.starts[0][0][
            manager.starts[0][0].index("--gpu-layers") + 1], "0")
        self.assertEqual(manager.starts[0][0][
            manager.starts[0][0].index("--gpu-layers-draft") + 1], "0")
        self.assertEqual(manager.recorded_acceptance[0]["source"], "prometheus")
        self.assertEqual(manager.recorded_acceptance[0]["acceptance_rate"], 0.9)
        self.assertIn("Measured draft acceptance 0.900 from prometheus", output)
        self.assertEqual(manager.restarts[0][1][
            manager.restarts[0][1].index("--spec-draft-n-max") + 1], "7")
        self.assertIn("--metrics", manager.restarts[0][1])
        self.assertEqual(manager.restarts[0][1][
            manager.restarts[0][1].index("--gpu-layers") + 1], "0")
        self.assertEqual(manager.restarts[0][1][
            manager.restarts[0][1].index("--gpu-layers-draft") + 1], "0")
        self.assertIn("changes output", manager.restarts[0][3])
        self.assertIn("Approve this restart?", output)

    def test_restart_auto_falls_back_to_managed_timing_log(self):
        folder = tempfile.mkdtemp(prefix="restart-manager-auto-log-",
                                  dir=os.environ.get("TMPDIR"))
        print("kept auto timing-log test directory: " + folder, file=sys.stderr)
        old = {"acceptance_rate": 0.1, "source": "journal",
               "measurement_source": "prometheus"}
        log = ("slot print_timing: draft acceptance = 0.36164 "
               "( 132 accepted / 365 generated), mean len = 2.08\n")
        code, output, error, manager, _ = self._run_auto(
            folder, None, log_text=log, journal_acceptance=old)
        self.assertEqual(code, 0)
        self.assertEqual(error, "")
        self.assertEqual(manager.recorded_acceptance[0]["source"], "timing log")
        self.assertAlmostEqual(manager.recorded_acceptance[0]["acceptance_rate"],
                               132 / 365.0)
        self.assertIn("from timing log", output)
        self.assertEqual(manager.restarts[0][1][
            manager.restarts[0][1].index("--spec-draft-n-max") + 1], "1")

    def test_restart_auto_uses_journal_then_explains_manual_fallback(self):
        journal_folder = tempfile.mkdtemp(prefix="restart-manager-auto-journal-",
                                          dir=os.environ.get("TMPDIR"))
        print("kept auto journal test directory: " + journal_folder, file=sys.stderr)
        old = {"acceptance_rate": 0.5, "source": "journal",
               "measurement_source": "prometheus"}
        code, output, error, manager, _ = self._run_auto(
            journal_folder, None, journal_acceptance=old)
        self.assertEqual(code, 0)
        self.assertEqual(error, "")
        self.assertEqual(manager.recorded_acceptance, [])
        self.assertIn("Measured draft acceptance 0.500 from journal", output)
        self.assertEqual(manager.restarts[0][1][
            manager.restarts[0][1].index("--spec-draft-n-max") + 1], "2")

        empty_folder = tempfile.mkdtemp(prefix="restart-manager-auto-empty-",
                                        dir=os.environ.get("TMPDIR"))
        print("kept auto no-measurement test directory: " + empty_folder, file=sys.stderr)
        code, output, error, manager, _ = self._run_auto(empty_folder, None)
        self.assertEqual(code, 0)
        self.assertEqual(error, "")
        self.assertEqual(manager.restarts, [])
        self.assertIn("Auto fallback: enter 'restart N'", output)
        self.assertIn("no restart was attempted", output)

    def test_restart_auto_change_still_requires_yes_no_approval(self):
        folder = tempfile.mkdtemp(prefix="restart-manager-auto-decline-",
                                  dir=os.environ.get("TMPDIR"))
        print("kept auto declined-restart test directory: " + folder, file=sys.stderr)
        metrics = ("llamacpp:spec_decode_num_draft_tokens 100\n"
                   "llamacpp:spec_decode_num_accepted_tokens 90\n")
        code, output, error, manager, _ = self._run_auto(
            folder, metrics, restart_approval="n")
        self.assertEqual(code, 0)
        self.assertEqual(error, "")
        self.assertEqual(manager.restarts, [])
        self.assertIn("changes output", manager.restart_attempts[0][3])
        self.assertIn("Approve this restart?", output)
        self.assertIn("Restart was skipped; the current server remains running.", output)
        self.assertEqual(manager.stops[0].pid, 1101)

    def test_manage_requires_start_approval_and_never_uses_port_8080(self):
        folder = tempfile.mkdtemp(prefix="restart-manager-refusal-",
                                  dir=os.environ.get("TMPDIR"))
        model = os.path.join(folder, "model.gguf")
        with open(model, "xb") as handle:
            handle.write(b"test model placeholder")
        manager_created = []
        base = {
            "manage": True, "model": model, "port": 18190,
            "draft_length": 4, "run_dir": os.path.join(folder, "run"),
            "input_fn": lambda: "", "manager_factory": lambda *args: manager_created.append(args),
        }
        out, err = io.StringIO(), io.StringIO()
        args = type("A", (), dict(base, approve_start=False))()
        code = restart_manager_cli.cmd_restart_manager(
            args, os_sensor={"os": "linux"}, out=out, err=err)
        self.assertEqual(code, 2)
        self.assertIn("--approve-start", err.getvalue())
        self.assertEqual(manager_created, [])

        args = type("A", (), dict(base, approve_start=True, port=8080))()
        err = io.StringIO()
        code = restart_manager_cli.cmd_restart_manager(
            args, os_sensor={"os": "linux"}, out=io.StringIO(), err=err)
        self.assertEqual(code, 2)
        self.assertIn("cannot be 8080", err.getvalue())
        self.assertEqual(manager_created, [])

    def test_manage_requires_linux_ownership_support(self):
        args = type("A", (), {
            "manage": True, "approve_start": True, "model": "/not/read",
            "port": 18190, "draft_length": 4, "run_dir": "fresh",
        })()
        err = io.StringIO()
        code = restart_manager_cli.cmd_restart_manager(
            args, os_sensor={"os": "macos"}, out=io.StringIO(), err=err)
        self.assertEqual(code, 2)
        self.assertIn("confirmed Linux", err.getvalue())

    def test_manage_refuses_noninteractive_start_before_creating_manager(self):
        manager_created = []
        args = SimpleNamespace(
            manage=True, approve_start=True,
            manager_factory=lambda *values: manager_created.append(values))
        original_stdin = restart_manager_cli.sys.stdin
        restart_manager_cli.sys.stdin = io.StringIO()
        try:
            err = io.StringIO()
            code = restart_manager_cli.cmd_restart_manager(
                args, os_sensor={"os": "linux"}, out=io.StringIO(), err=err)
        finally:
            restart_manager_cli.sys.stdin = original_stdin
        self.assertEqual(code, 2)
        self.assertIn("interactive terminal", err.getvalue())
        self.assertEqual(manager_created, [])

    def test_manage_refuses_an_occupied_port_without_contacting_it(self):
        folder = tempfile.mkdtemp(prefix="restart-manager-busy-port-",
                                  dir=os.environ.get("TMPDIR"))
        model = os.path.join(folder, "model.gguf")
        with open(model, "xb") as handle:
            handle.write(b"test model placeholder")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
            args = SimpleNamespace(
                manage=True, approve_start=True, model=model, port=port,
                draft_length=4, run_dir=os.path.join(folder, "run"),
                input_fn=lambda: "")
            err = io.StringIO()
            print("kept busy-port test directory: " + folder, file=sys.stderr)
            code = restart_manager_cli.cmd_restart_manager(
                args, os_sensor={"os": "linux"}, out=io.StringIO(), err=err)
        self.assertEqual(code, 2)
        self.assertIn("already in use", err.getvalue())

    def test_cli_command_runs(self):
        code = cli.main(["restart-manager"])
        self.assertEqual(code, 0)

    def test_parser_exposes_separate_opt_in_managed_mode(self):
        args = cli.build_parser().parse_args([
            "restart-manager", "--manage", "--approve-start", "--model", "model.gguf",
            "--port", "18190", "--draft-length", "4", "--gpu-layers", "0",
            "--gpu-layers-draft", "0", "--spec-type",
            "draft-dflash2", "--draft-model", "draft.gguf",
            "--run-dir", "fresh-run"])
        self.assertTrue(args.manage)
        self.assertTrue(args.approve_start)
        self.assertEqual(args.draft_length, 4)
        self.assertEqual(args.gpu_layers, 0)
        self.assertEqual(args.gpu_layers_draft, 0)
        self.assertEqual(args.spec_type, "draft-dflash2")
        self.assertEqual(args.draft_model, "draft.gguf")

    def test_parser_defaults_speculative_type_to_none(self):
        args = cli.build_parser().parse_args(["restart-manager"])
        self.assertEqual(args.spec_type, "none")
        self.assertIsNone(args.draft_model)

    def test_usage_error_includes_os_notes(self):
        with self.assertRaises(SystemExit) as caught:
            cli.main(["restart-manager", "--not-a-flag"])
        self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
