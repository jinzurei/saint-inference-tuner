"""Cross-OS tests for the eight Update 1 commands: run, once, report, check, rotate-logs, apply,
rollback and describe. Each is run on simulated Linux, Windows, macOS and an unknown OS.

/proc is hidden on the non-Linux simulations and systemctl, journalctl and nvidia-smi are missing,
so the once and run tests fail if those Linux-only readings raise instead of being skipped. No real
hardware, GPU, model or network is touched. Simulated platforms only; this file does not claim that
Windows or macOS was tested on a real machine.
"""
import contextlib
import dataclasses
import io
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import adapters, apply as ap, apply_portable, check, cli, observer, oslayer


PLATFORMS = ("linux", "windows", "macos", "unknown")
SYSPLAT = {"linux": "linux", "windows": "win32", "macos": "darwin", "unknown": "plan9"}
EXPECT = {
    "linux": "Saint detected Linux.",
    "windows": "Saint detected Windows.",
    "macos": "Saint detected macOS on Apple Silicon.",
    "unknown": "Saint could not confirm support on this machine, so it will not recommend this.",
}


class _Result:
    def __init__(self, returncode=0, stdout=""):
        self.returncode, self.stdout, self.stderr = returncode, stdout, ""


def sensor_for(name):
    """A sensor dict built through oslayer.detect with injected callables (no real hardware)."""
    system = {"linux": "Linux", "windows": "Windows", "macos": "Darwin", "unknown": "Plan9"}[name]
    machine = "arm64" if name == "macos" else "x86_64"
    return oslayer.detect(platform_system=system, machine=machine, env={},
                          which=lambda n: None, run=lambda a: _Result(127, ""),
                          read_text=lambda p: None)


SENSORS = {name: sensor_for(name) for name in PLATFORMS}


@contextlib.contextmanager
def simulated(name):
    """Patch the OS views: sys.platform, oslayer.detect, and a machine with no systemctl, no
    journalctl and, off Linux, no /proc. The real listdir/run are kept for every other path."""
    real_listdir, real_run = os.listdir, observer.subprocess.run

    def listdir(path="."):
        if name != "linux" and (path == "/proc" or os.path.abspath(path) == "/proc"):
            raise FileNotFoundError(2, "No such file or directory", "/proc")
        return real_listdir(path)

    def run(argv, *a, **k):
        if argv and os.path.basename(str(argv[0])) in ("systemctl", "journalctl", "nvidia-smi"):
            raise FileNotFoundError(2, "No such file or directory", str(argv[0]))
        return real_run(argv, *a, **k)

    with mock.patch("sys.platform", SYSPLAT[name]), \
            mock.patch.object(oslayer, "detect", lambda *a, **k: SENSORS[name]), \
            mock.patch.object(observer.os, "listdir", side_effect=listdir), \
            mock.patch.object(observer.subprocess, "run", side_effect=run):
        yield SENSORS[name]


def observer_args(**kw):
    base = dict(adapter_config=None, backend=None, unit=None, log_source=None,
                metrics_path=None, extra_skip_path=None, interval=0.01, duration=0.01,
                gpu=False)
    base.update(kw)
    return types.SimpleNamespace(**base)


TEMP_LOG = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "docs", "notes", "scratch", "crossos-temp-dirs-20261215-1349.log",
)


def kept_temp_dir():
    """Create a unique temp directory and leave it in place. Log the path. Do not delete it."""
    parent = os.environ.get("TMPDIR") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = tempfile.mkdtemp(prefix="saint-crossos-", dir=parent)
    with open(TEMP_LOG, "a", encoding="utf-8") as log:
        log.write(path + "\n")
    return path


def write_adapter_conf(tmp, extra=""):
    path = os.path.join(tmp, "adapter.conf")
    with open(path, "w", encoding="utf-8") as f:
        f.write("[adapter]\n" + extra)
    return path


class OnceCommandTests(unittest.TestCase):
    def test_once_completes_on_every_platform(self):
        for name in PLATFORMS:
            with self.subTest(platform=name):
                with simulated(name), contextlib.nullcontext(kept_temp_dir()) as tmp:
                    environ = {"SAINT_STATE_DIR": tmp, "SAINT_ADAPTER_CONF": ""}
                    out = io.StringIO()
                    with mock.patch.dict(os.environ, environ), contextlib.redirect_stdout(out):
                        observer.once(observer_args(adapter_config=write_adapter_conf(tmp)))
                    text = out.getvalue()
                    self.assertTrue(text.strip())
                    self.assertIn(EXPECT[name], text)
                    self.assertIn("Linux:", text)
                    self.assertIn("Windows:", text)
                    self.assertIn("macOS:", text)
                    self.assertNotIn("\u2014", text)
                    self.assertNotIn("\u2013", text)
                    if name == "unknown":
                        self.assertIn(oslayer.UNKNOWN_PHRASE, text)
                    elif name != "linux":
                        self.assertIn("Game detection:", text)
                        self.assertIn("Engine timing from the systemd journal:", text)


class RunCommandTests(unittest.TestCase):
    def test_run_completes_on_every_platform_without_sample_errors(self):
        for name in PLATFORMS:
            with self.subTest(platform=name):
                with simulated(name), contextlib.nullcontext(kept_temp_dir()) as tmp:
                    records = []
                    environ = {"SAINT_STATE_DIR": tmp, "SAINT_ADAPTER_CONF": ""}
                    with mock.patch.dict(os.environ, environ), \
                            mock.patch.object(observer, "emit",
                                              lambda rec, *a, **k: records.append(dict(rec))), \
                            mock.patch.object(observer, "DATA", tmp), \
                            mock.patch.object(observer.time, "sleep", lambda s: None):
                        observer.run(observer_args(adapter_config=write_adapter_conf(tmp),
                                                   duration=0.001))
                    errors = [r for r in records if r.get("msg") == "sample error"]
                    self.assertEqual(errors, [])
                    self.assertTrue(any(r.get("type") == "os" for r in records))
                    os_record = next(r for r in records if r.get("type") == "os")
                    self.assertIsInstance(os_record.get("os_notes"), list)
                    self.assertIn(EXPECT[name], json.dumps(records))
                    self.assertIn("Linux:", json.dumps(records))
                    self.assertIn("Windows:", json.dumps(records))
                    self.assertIn("macOS:", json.dumps(records))
                    if name == "unknown":
                        self.assertIn(oslayer.UNKNOWN_PHRASE, json.dumps(records))


class JournalFallbackTests(unittest.TestCase):
    def test_linux_journal_explains_all_platforms(self):
        line = ("prompt eval time =     100.00 ms /    10 tokens "
                "(   10.00 ms per token,   100.00 tokens per second)\n")
        ad = dataclasses.replace(adapters.default_adapter(), log_source="journal")
        with simulated("linux"), \
                mock.patch.object(adapters, "read_journal", return_value=line):
            result = check.check_timing(ad)
        self.assertTrue(result["passed"], result["detail"])
        self.assertIn("Saint detected Linux.", result["detail"])
        for system in ("Linux:", "Windows:", "macOS:"):
            self.assertIn(system, result["detail"])

    def test_journal_source_uses_a_log_file_on_windows(self):
        with simulated("windows"), contextlib.nullcontext(kept_temp_dir()) as tmp:
            log = os.path.join(tmp, "qwen4.llama.log")
            with open(log, "w", encoding="utf-8") as f:
                f.write("engine log\n")
            ad = dataclasses.replace(adapters.default_adapter(), log_source="journal")
            with mock.patch.object(observer, "LOG_FILE", log):
                tail, kind, where = observer.make_tail(ad)
            self.assertEqual((kind, where), ("file", log))
            self.assertIsInstance(tail, observer.LogTail)

    def test_check_explains_that_the_journal_is_linux_only(self):
        for name in ("windows", "macos", "unknown"):
            with self.subTest(platform=name):
                with simulated(name), contextlib.nullcontext(kept_temp_dir()) as tmp:
                    args = types.SimpleNamespace(
                        json=True, adapter_config=write_adapter_conf(tmp),
                        backend="http://127.0.0.1:9", unit=None, log_source="journal",
                        metrics_path=None, extra_skip_path=None)
                    out = io.StringIO()
                    with mock.patch.dict(os.environ, {"SAINT_STATE_DIR": tmp}), \
                            mock.patch.object(check.observer, "http_get", lambda *a, **k: (None, None)), \
                            mock.patch.object(adapters, "read_journal",
                                              side_effect=AssertionError("must not read a journal here")), \
                            contextlib.redirect_stdout(out):
                        code = check.main(args)
                    self.assertEqual(code, adapters.EXIT_CHECK_FAILED)
                    data = json.loads(out.getvalue())
                    timing = next(r for r in data["results"] if r["requirement"] == "timing")
                    self.assertFalse(timing["passed"])
                    self.assertIn("Linux only", timing["detail"])
                    for system in ("Linux:", "Windows:", "macOS:"):
                        self.assertIn(system, timing["detail"])
                    if name == "unknown":
                        self.assertIn(oslayer.UNKNOWN_PHRASE, timing["detail"])


class CheckCommandTests(unittest.TestCase):
    def test_check_completes_with_a_log_file_on_every_platform(self):
        timing_line = ("prompt eval time =     100.00 ms /    10 tokens "
                       "(   10.00 ms per token,   100.00 tokens per second)\n")
        for name in PLATFORMS:
            with self.subTest(platform=name):
                with simulated(name), contextlib.nullcontext(kept_temp_dir()) as tmp:
                    log = os.path.join(tmp, "engine.log")
                    with open(log, "w", encoding="utf-8") as f:
                        f.write(timing_line)
                    args = types.SimpleNamespace(
                        json=True, adapter_config=write_adapter_conf(tmp),
                        backend="http://127.0.0.1:9", unit=None, log_source="file:" + log,
                        metrics_path=None, extra_skip_path=None)
                    out = io.StringIO()
                    with mock.patch.dict(os.environ, {"SAINT_STATE_DIR": tmp}), \
                            mock.patch.object(check.observer, "http_get", lambda *a, **k: (None, None)), \
                            contextlib.redirect_stdout(out):
                        code = check.main(args)
                    self.assertEqual(code, adapters.EXIT_CHECK_FAILED)
                    data = json.loads(out.getvalue())
                    self.assertEqual(len(data["results"]), 5)
                    timing = next(r for r in data["results"] if r["requirement"] == "timing")
                    self.assertTrue(timing["passed"], timing["detail"])


class ReportCommandTests(unittest.TestCase):
    def test_report_completes_on_every_platform(self):
        for name in PLATFORMS:
            with self.subTest(platform=name):
                with simulated(name), contextlib.nullcontext(kept_temp_dir()) as tmp:
                    data_dir = os.path.join(tmp, "data")
                    os.makedirs(data_dir)
                    date = "2026-12-15"
                    with open(os.path.join(data_dir, "observer-%s.jsonl" % date), "w") as f:
                        f.write(json.dumps({"type": "ident", "t": 1765000000.0,
                                            "identity_hash": "h", "unit_md5": "m",
                                            "unit_active": "inactive", "key_flags": {}}) + "\n")
                        f.write(json.dumps({"type": "regime", "t": 1765000060.0,
                                            "machine_use": "idle", "zram": "green",
                                            "contaminated": False}) + "\n")
                    profiles = os.path.join(tmp, "profiles.json")
                    with open(profiles, "w") as f:
                        json.dump({"schema_version": 1, "profiles": []}, f)
                    out_dir = os.path.join(tmp, "reports")
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out):
                        code = cli.main(["report", "--date", date, "--data-dir", data_dir,
                                         "--profiles", profiles, "--out-dir", out_dir])
                    self.assertEqual(code, 0)
                    self.assertTrue(os.path.isdir(out_dir))
                    self.assertTrue(os.listdir(out_dir))


class RotateLogsCommandTests(unittest.TestCase):
    def test_rotate_logs_completes_on_every_platform(self):
        for name in PLATFORMS:
            with self.subTest(platform=name):
                with simulated(name), contextlib.nullcontext(kept_temp_dir()) as tmp:
                    logs = os.path.join(tmp, "logs")
                    archive = os.path.join(tmp, "archive")
                    os.makedirs(logs)
                    os.makedirs(archive)
                    with open(os.path.join(logs, "qwen4.llama.log"), "w") as f:
                        f.write("live\n")
                    with open(os.path.join(logs, "qwen4.llama.log.1.prev"), "w") as f:
                        f.write("old\n")
                    conf = os.path.join(tmp, "rotate-logs.conf")
                    with open(conf, "w") as f:
                        f.write("")
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out):
                        code = cli.main(["rotate-logs", "--log-dir", logs,
                                         "--archive-dir", archive, "--no-mount-check",
                                         "--dry-run", "--json", "--config", conf])
                    self.assertEqual(code, 0)
                    result = json.loads(out.getvalue())
                    self.assertFalse(result["alert"])


class ApplyRollbackCommandTests(unittest.TestCase):
    def test_apply_and_rollback_complete_on_every_platform(self):
        for name in PLATFORMS:
            for command in ("apply", "rollback"):
                with self.subTest(platform=name, command=command):
                    with simulated(name), contextlib.nullcontext(kept_temp_dir()) as tmp:
                        args = types.SimpleNamespace(
                            adapter_config=write_adapter_conf(tmp), backend=None, unit=None,
                            log_source=None, metrics_path=None, extra_skip_path=None,
                            timeout=0.1, id=None)
                        err, out = io.StringIO(), io.StringIO()
                        with mock.patch.dict(os.environ, {"SAINT_STATE_DIR": tmp}), \
                                mock.patch.object(ap, "_open_tty", lambda: None), \
                                mock.patch.object(apply_portable, "open_console", lambda p: None), \
                                contextlib.redirect_stderr(err), contextlib.redirect_stdout(out):
                            code = ap.main(args, command)
                        self.assertIsInstance(code, int)
                        if name == "unknown":
                            self.assertEqual(code, ap.EXIT_REFUSED)
                            self.assertIn(oslayer.UNKNOWN_PHRASE, err.getvalue())
                            self.assertIn("Linux:", err.getvalue())
                            self.assertIn("Windows:", err.getvalue())
                            self.assertIn("macOS:", err.getvalue())
                        else:
                            self.assertEqual(code, ap.EXIT_DECLINED)


class DescribeCommandTests(unittest.TestCase):
    def test_describe_completes_on_every_platform(self):
        for name in PLATFORMS:
            with self.subTest(platform=name):
                with simulated(name):
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out):
                        code = cli.main(["describe"])
                    self.assertEqual(code, 0)
                    data = json.loads(out.getvalue())
                    self.assertEqual(data["schema_version"], 1)
                    self.assertIn("safety", data)
                    self.assertIn("apply", [s["name"] for s in data["subcommands"]])


class LinuxOnlyReadingsAreSkippedTests(unittest.TestCase):
    def test_game_running_returns_false_without_proc(self):
        with mock.patch.object(observer.os, "listdir", side_effect=FileNotFoundError(2, "no /proc", "/proc")):
            self.assertFalse(observer.game_running())

    def test_cgroup_dir_returns_none_without_getuid(self):
        with mock.patch("sys.platform", "win32"), \
                mock.patch.object(observer.os, "getuid", create=True,
                                  side_effect=AttributeError("no getuid")):
            self.assertIsNone(observer.cgroup_dir())


if __name__ == "__main__":
    unittest.main()
