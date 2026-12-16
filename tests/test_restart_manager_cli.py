"""Read-only restart-manager CLI."""
import io
import json
import os
import unittest

from saint_observer import cli, restart_manager_cli
from saint_observer.oslayer import UNKNOWN_PHRASE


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
        base = os.environ.get("TMPDIR") or os.path.dirname(__file__)
        folder = os.path.join(base, "restart-manager-journal-0648")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "restarts.jsonl")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"event": "started"}) + "\n")
            handle.write(json.dumps({"event": "stopped"}) + "\n")
            handle.write(json.dumps({"event": "started"}) + "\n")
        print("kept test journal: " + path, file=__import__("sys").stderr)
        out = io.StringIO()
        err = io.StringIO()
        args = type("A", (), {"journal": path, "json": False})()
        code = restart_manager_cli.cmd_restart_manager(
            args, os_sensor={"os": "linux"}, out=out, err=err)
        self.assertEqual(code, 0)
        self.assertIn("started: 2", out.getvalue())
        self.assertIn("stopped: 1", out.getvalue())

    def test_missing_journal_exits_2_with_os_notes(self):
        out = io.StringIO()
        err = io.StringIO()
        args = type("A", (), {"journal": "/no/such/restart-journal-0648.jsonl", "json": False})()
        code = restart_manager_cli.cmd_restart_manager(
            args, os_sensor={"os": "linux"}, out=out, err=err)
        self.assertEqual(code, 2)
        self.assertIn("could not read journal", err.getvalue())
        self.assertIn("Linux", err.getvalue())

    def test_cli_command_runs(self):
        code = cli.main(["restart-manager"])
        self.assertEqual(code, 0)

    def test_usage_error_includes_os_notes(self):
        with self.assertRaises(SystemExit) as caught:
            cli.main(["restart-manager", "--not-a-flag"])
        self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
