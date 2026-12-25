"""Expert menu entries for saint-tuner check and saint-tuner report in cli-ui.

Uses injected terminal streams (StringIO) and simulated OS sensors so no test
waits on a real terminal. The check test serves canned responses on an
ephemeral 127.0.0.1 port; the report test reads a fixture day file and
verifies that no existing report file is overwritten or modified. All
scratch folders are created under TMPDIR and left in place.
"""
import http.server
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_tmproot  # noqa: F401,E402  keeps all temp folders under TMPDIR
from saint_observer import cli, cli_ui, oslayer  # noqa: E402

DATE = "2026-12-07"
LLAMA_METRICS = (
    "# HELP llamacpp:requests_processing x\n"
    "llamacpp:prompt_tokens_total 100\n"
    "llamacpp:tokens_predicted_total 50\n"
    "llamacpp:requests_processing 0\n"
    "llamacpp:requests_deferred 0\n"
)
LLAMA_LOG = (
    "prompt eval time =     100.00 ms /    10 tokens (   10.00 ms per token,   100.00 tokens per second)\n"
    "       eval time =     200.00 ms /    20 tokens (   10.00 ms per token,   100.00 tokens per second)\n"
    "      total time =     300.00 ms /    30 tokens\n"
)
SLOT = {"id": 0, "n_ctx": 4096, "is_processing": False,
        "next_token": [{"n_decoded": 3, "n_remain": 5}]}
ADAPTER_ENV = (
    "SAINT_ADAPTER_CONF", "SAINT_BACKEND", "SAINT_UNIT", "SAINT_LOG_SOURCE",
    "SAINT_METRICS_PATH", "SAINT_EXTRA_SKIP_PATHS", "SAINT_METRIC_MAP",
)


def simulate(name):
    plat = {"linux": "Linux", "windows": "Windows", "macos": "Darwin",
            "unknown": "Plan9"}[name]
    return oslayer.detect(
        platform_system=plat,
        machine="arm64" if name == "macos" else "x86_64",
        env={}, which=lambda n: None, run=lambda a: None,
        read_text=lambda p: None)


SENSORS = {name: simulate(name) for name in ("linux", "windows", "macos", "unknown")}
EXPECTED_PHRASE = {
    "linux": "Saint detected Linux.",
    "windows": "Saint detected Windows.",
    "macos": "Saint detected macOS on Apple Silicon.",
    "unknown": oslayer.UNKNOWN_PHRASE,
}


def kept_dir(prefix):
    return tempfile.mkdtemp(prefix=prefix, dir=os.environ.get("TMPDIR"))


def menu_number(fid):
    return str(next(i for i, (name, _) in enumerate(cli_ui.EXPERT_FEATURES, 1)
                    if name == fid))


def back_number():
    return str(len(cli_ui.EXPERT_FEATURES) + 1)


def run_ui(inputs, deps, tty=True):
    out, err = io.StringIO(), io.StringIO()
    stdin = io.StringIO("".join(line + "\n" for line in inputs))
    ui = cli_ui.CliUi(stdin=stdin, stdout=out, stderr=err, deps=deps,
                      is_tty=lambda: tty)
    rc = ui.run()
    return rc, out.getvalue(), err.getvalue()


def make_deps(sensor):
    plan = {
        "hardware": {}, "cpu": {}, "memory": {}, "models_found": 0,
        "chosen_model": {}, "actions": [], "notes": [],
        "os_notes": oslayer.engine_notes(sensor, ("hard_memory_cap",)),
    }
    return cli_ui.CliUiDeps(plan_fn=lambda: plan, os_sensor=sensor)


def snapshot_tree(root):
    tree = {}
    for base, dirs, files in os.walk(root):
        dirs.sort()
        for name in sorted(files):
            p = os.path.join(base, name)
            with open(p, "rb") as f:
                tree[os.path.relpath(p, root)] = f.read()
    return tree


class FakeServer:
    def __init__(self):
        self.requests = []
        outer = self
        routes = {
            "/health": (200, {"status": "ok"}),
            "/slots": (200, [SLOT]),
            "/metrics": (200, LLAMA_METRICS),
        }

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                outer.requests.append((self.command, self.path))
                status, body = routes.get(self.path, (404, {"error": "not found"}))
                data = (body if isinstance(body, str) else json.dumps(body)).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_POST = do_GET
            do_PUT = do_GET
            do_DELETE = do_GET

            def log_message(self, *args):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        self.url = "http://127.0.0.1:%d" % self.httpd.server_address[1]
        return self

    def __exit__(self, *args):
        self.httpd.shutdown()
        self.httpd.server_close()


class CliUiCheckReportTests(unittest.TestCase):
    def setUp(self):
        env = {k: v for k, v in os.environ.items() if k not in ADAPTER_ENV}
        env["SAINT_STATE_DIR"] = os.path.join(kept_dir("saint-cliui-cr-state-"), "state")
        p = mock.patch.dict(os.environ, env, clear=True)
        p.start()
        self.addCleanup(p.stop)

    def test_expert_menu_offers_check_and_report_only(self):
        fids = [fid for fid, _ in cli_ui.EXPERT_FEATURES]
        self.assertIn("check", fids)
        self.assertIn("report", fids)
        self.assertIn("find-models", fids)
        self.assertIn("rotate-logs", fids)
        for excluded in ("apply", "rollback"):
            self.assertNotIn(excluded, fids)
        rc, out, _ = run_ui(["1", back_number(), "4"], make_deps(SENSORS["linux"]))
        self.assertEqual(rc, 0)
        self.assertIn(
            "%s. Server adapter contract check (read-only GETs, PASS/FAIL report)"
            % menu_number("check"), out)
        self.assertIn(
            "%s. Daily observer report (Markdown preview, optional unique save)"
            % menu_number("report"), out)
        self.assertIn("%s. Back to simple view" % back_number(), out)
        self.assertNotIn("\u2014", out)
        self.assertNotIn("\u2013", out)

    def test_check_prints_os_notes_and_read_only_pass_report(self):
        root = kept_dir("saint-cliui-cr-check-")
        log_path = os.path.join(root, "engine.log")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(LLAMA_LOG)
        state_dir = os.environ["SAINT_STATE_DIR"]
        with FakeServer() as srv:
            for name, sensor in SENSORS.items():
                with self.subTest(platform=name):
                    srv.requests.clear()
                    rc, out, _ = run_ui(
                        ["1", menu_number("check"), srv.url, log_path,
                         back_number(), "4"], make_deps(sensor))
                    self.assertEqual(rc, 0)
                    self.assertIn(EXPECTED_PHRASE[name], out)
                    self.assertIn("Engine timing from the systemd journal", out)
                    self.assertIn("health, slots, metrics and skip_list", out)
                    self.assertIn("Result: 5/5 requirements passed", out)
                    for req in ("health", "slots", "metrics", "timing", "skip_list"):
                        self.assertIn("PASS %-9s" % req, out)
                    self.assertIn("Read-only report: only the observer GETs were sent", out)
                    self.assertIn("no check-log.jsonl history line was written", out)
                    self.assertEqual(
                        srv.requests,
                        [("GET", "/health"), ("GET", "/slots"), ("GET", "/metrics")])
                    self.assertFalse(os.path.exists(os.path.join(state_dir, "check-log.jsonl")))
                    self.assertNotIn("\u2014", out)
                    self.assertNotIn("\u2013", out)

    def test_check_unreachable_server_still_prints_os_notes_without_hanging(self):
        rc, out, _ = run_ui(
            ["1", menu_number("check"), "http://127.0.0.1:9", "",
             back_number(), "4"], make_deps(SENSORS["windows"]))
        self.assertEqual(rc, 0)
        self.assertIn("Saint detected Windows.", out)
        self.assertIn("FAIL health", out)
        self.assertIn("Read-only report:", out)

    def test_report_prints_os_notes_and_preview_without_overwriting(self):
        root = kept_dir("saint-cliui-cr-report-")
        data_dir = os.path.join(root, "data")
        out_dir = os.path.join(root, "reports")
        os.makedirs(data_dir)
        os.makedirs(out_dir)
        day_file = os.path.join(data_dir, "observer-%s.jsonl" % DATE)
        with open(day_file, "w", encoding="utf-8") as f:
            f.write(json.dumps({"type": "ident", "t": 1765000000.0,
                                "identity_hash": "h1", "key_flags": {"-c": "8192"}}) + "\n")
            f.write(json.dumps({"type": "regime", "t": 1765000000.0,
                                "machine_use": "inference", "zram": "green",
                                "contaminated": False}) + "\n")
            f.write(json.dumps({"type": "regime", "t": 1765000060.0,
                                "machine_use": "inference", "zram": "green",
                                "contaminated": False}) + "\n")
        profiles_path = os.path.join(root, "profiles.json")
        with open(profiles_path, "w", encoding="utf-8") as f:
            json.dump({"schema_version": 1, "profiles": []}, f)
        for ext in ("md", "json"):
            with open(os.path.join(out_dir, "report-%s.%s" % (DATE, ext)),
                      "w", encoding="utf-8") as f:
                f.write("KEEP EXISTING REPORT")
        before = snapshot_tree(root)
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                rc, out, _ = run_ui(
                    ["1", menu_number("report"), DATE, data_dir, profiles_path,
                     "no",
                     back_number(), "4"], make_deps(sensor))
                self.assertEqual(rc, 0)
                self.assertIn(EXPECTED_PHRASE[name], out)
                self.assertIn("## 1. Header", out)
                self.assertIn("## 7. OS support notes", out)
                self.assertIn("observer-YYYY-MM-DD.jsonl", out)
                self.assertIn("exclusive creation", out)
                self.assertIn(
                    "Save uniquely named report files to reports/? [yes/no]: ", out)
                self.assertIn("Preview only: no report files were written or overwritten.", out)
                self.assertNotIn("To save uniquely named report files, run", out)
                self.assertEqual(snapshot_tree(root), before)
                self.assertNotIn("\u2014", out)
                self.assertNotIn("\u2013", out)

    def test_report_yes_saves_new_unique_files_without_overwriting(self):
        root = kept_dir("saint-cliui-cr-report-save-")
        data_dir = os.path.join(root, "data")
        out_dir = os.path.join(root, "reports")
        os.makedirs(data_dir)
        os.makedirs(out_dir)
        day_file = os.path.join(data_dir, "observer-%s.jsonl" % DATE)
        with open(day_file, "w", encoding="utf-8") as f:
            f.write(json.dumps({"type": "ident", "t": 1765000000.0,
                                "identity_hash": "h1", "key_flags": {"-c": "8192"}}) + "\n")
            f.write(json.dumps({"type": "regime", "t": 1765000000.0,
                                "machine_use": "inference", "zram": "green",
                                "contaminated": False}) + "\n")
        profiles_path = os.path.join(root, "profiles.json")
        with open(profiles_path, "w", encoding="utf-8") as f:
            json.dump({"schema_version": 1, "profiles": []}, f)
        for ext in ("md", "json"):
            with open(os.path.join(out_dir, "report-%s.%s" % (DATE, ext)),
                      "w", encoding="utf-8") as f:
                f.write("KEEP EXISTING REPORT")

        old_cwd = os.getcwd()
        try:
            os.chdir(root)
            rc, out, _ = run_ui(
                ["1", menu_number("report"), DATE, data_dir, profiles_path,
                 "yes", back_number(), "4"], make_deps(SENSORS["linux"]))
        finally:
            os.chdir(old_cwd)

        self.assertEqual(rc, 0)
        self.assertIn("## 1. Header", out)
        self.assertIn("Saved uniquely named report files: "
                      "reports/report-%s-1.md and reports/report-%s-1.json"
                      % (DATE, DATE), out)
        self.assertNotIn("To save uniquely named report files, run", out)
        for ext in ("md", "json"):
            with open(os.path.join(out_dir, "report-%s.%s" % (DATE, ext)),
                      encoding="utf-8") as f:
                self.assertEqual(f.read(), "KEEP EXISTING REPORT")
        with open(os.path.join(out_dir, "report-%s-1.md" % DATE),
                  encoding="utf-8") as f:
            self.assertIn("## 1. Header", f.read())
        with open(os.path.join(out_dir, "report-%s-1.json" % DATE),
                  encoding="utf-8") as f:
            self.assertEqual(json.load(f)["date"], DATE)

    def test_report_missing_day_prints_os_notes_and_error_without_writing(self):
        root = kept_dir("saint-cliui-cr-missing-")
        before = snapshot_tree(root)
        rc, out, _ = run_ui(
            ["1", menu_number("report"), "2000-01-01", root, "",
             back_number(), "4"], make_deps(SENSORS["unknown"]))
        self.assertEqual(rc, 0)
        self.assertIn(oslayer.UNKNOWN_PHRASE, out)
        self.assertIn("error: no data for 2000-01-01", out)
        self.assertEqual(snapshot_tree(root), before)

    def test_non_terminal_stdin_never_waits_for_menu_input(self):
        out = io.StringIO()
        with mock.patch.object(sys.stdin, "isatty", return_value=False), \
                mock.patch.object(sys, "stdout", out):
            rc = cli.main(["cli-ui", "--model", "/nonexistent/model.gguf"])
        text = out.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn("Standard input is not a terminal", text)
        self.assertNotIn("Enter a number", text)


if __name__ == "__main__":
    unittest.main()
