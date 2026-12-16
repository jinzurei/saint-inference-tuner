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
    def __init__(self, pid, port):
        self.pid = pid
        self.url = "http://127.0.0.1:%d" % port


class FakeManager(object):
    def __init__(self, run_dir, approve):
        self.run_dir = run_dir
        self.approve = approve
        self.journal = os.path.join(run_dir, "restarts.jsonl")
        self.starts = []
        self.restarts = []
        self.stops = []

    def start(self, argv, env, port, label, reason):
        if not self.approve("Saint wants to START the test server"):
            raise AssertionError("start was not approved")
        self.starts.append((argv, env, port, label, reason))
        return FakeHandle(1101, port)

    def restart(self, handle, argv, env, reason):
        if not self.approve("Saint wants to RESTART the test server"):
            return None
        self.restarts.append((handle, argv, env, reason))
        return FakeHandle(1102, int(argv[argv.index("--port") + 1]))

    def stop(self, handle):
        self.stops.append(handle)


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
        self.assertEqual(manager.starts[0][0][-1], "4")
        self.assertEqual(manager.restarts[0][1][-1], "7")
        self.assertIn("Approve this restart?", out.getvalue())
        self.assertIn("Managed server stopped.", out.getvalue())
        self.assertEqual(manager.stops[0].pid, 1102)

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
            "--port", "18190", "--draft-length", "4", "--spec-type",
            "draft-dflash2", "--draft-model", "draft.gguf",
            "--run-dir", "fresh-run"])
        self.assertTrue(args.manage)
        self.assertTrue(args.approve_start)
        self.assertEqual(args.draft_length, 4)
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
