"""saint-tuner apply and rollback, with fixtures only: a fake engine on 127.0.0.1 (ephemeral port), a fake
systemctl (a recording function, never the real one), a fake terminal and temporary directories for
XDG_CONFIG_HOME and XDG_STATE_HOME. No test touches a real service, the real ~/.config/systemd or a real engine.
Temporary directories are left in place (never deleted); the OS reaps /tmp."""
import ast
import contextlib
import ctypes
import dataclasses
import errno
import fcntl
import hashlib
import http.server
import io
import json
import os
import re
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import warnings
from typing import ClassVar
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)
from saint_observer import adapters, apply, cli, statelog


def timeout_scale():
    """Multiplier for the test deadlines, from SAINT_TEST_TIMEOUT_SCALE (default 1). Under heavy parallel load
    (8 suites at once on 8 cores) the pty tests can be slow to get output, so raise it, for example to 4."""
    try:
        v = float(os.environ.get("SAINT_TEST_TIMEOUT_SCALE", "1"))
    except ValueError:
        return 1.0
    return v if v > 0 else 1.0


TIMEOUT_SCALE = timeout_scale()
TEST_TIMEOUT = int(90 * TIMEOUT_SCALE)       # seconds; a test that hangs fails (SIGALRM) instead of orphaning a process
PTY_WAIT = 60 * TIMEOUT_SCALE                # seconds a pty test waits for output or for the program to finish


class Timed(unittest.TestCase):
    """Every test in this module gets a deadline, so a hanging test fails fast."""
    def setUp(self):
        super().setUp()
        old = signal.signal(signal.SIGALRM, self._on_alarm)
        signal.alarm(TEST_TIMEOUT)
        self.addCleanup(self._clear_alarm, old)

    @staticmethod
    def _on_alarm(signum, frame):
        raise AssertionError(f"the test did not finish within {TEST_TIMEOUT} s")

    @staticmethod
    def _clear_alarm(old):
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)

UNIT = "fake-engine.service"
TOKENS_A = [101, 202, 303, 404]
TOKENS_B = [101, 202, 303, 405]


def log_line(mapped, avail, state, forced):
    return (f"llama_moe_cache: {mapped:.2f} GiB of mmap'd host experts, {avail:.2f} GiB of memory available, "
            f"direct I/O {state}{' (LLAMA_MOE_CACHE_DIRECT_IO)' if forced else ''}\n")


OFF_LINE = log_line(22.15, 8.74, "off", True)      # ratio 2.53, the bundle's mmap arm


class Engine:
    """A fake llama-server: /health, /slots and /completion with canned token ids."""
    def __init__(self):
        self.tokens = list(TOKENS_A)
        self.healthy = True
        self.busy = False
        self.alternate = False
        self.differ_on = set()          # completion numbers (1-based) that answer with different token ids
        self.no_tokens = False
        self.calls = []
        self.bodies = []
        self.completions = 0
        engine = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj):
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                engine.calls.append(("GET", self.path))
                if self.path == "/health":
                    return self._send(200 if engine.healthy else 503, {"status": "ok"})
                if self.path == "/slots":
                    return self._send(200, [{"id": 0, "is_processing": engine.busy}])
                return self._send(404, {})

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n))
                engine.calls.append(("POST", self.path))
                engine.bodies.append(body)
                if self.path != "/completion":
                    return self._send(404, {})
                engine.completions += 1
                toks = list(engine.tokens)
                if engine.alternate and engine.completions % 2 == 0:
                    toks.append(9)
                if engine.completions in engine.differ_on:
                    toks.append(7)
                return self._send(200, {"content": "SECRET GENERATED TEXT", "tokens": None if engine.no_tokens else toks})

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class FakeSystemd:
    """Stands in for systemctl. A restart re-reads the drop-in like systemd would and makes the fake engine log
    the line a real llama-server would print for that environment."""
    def __init__(self, engine, log_file, active=True, loaded=True, honors_var=True, tokens_after=None,
                 unhealthy_after=False, fail_restart=False, fail_reload=False, log_forced=True, precedence=None,
                 precedence_rc=0):
        self.engine, self.log_file = engine, log_file
        self.active, self.loaded, self.honors_var = active, loaded, honors_var
        self.tokens_after, self.unhealthy_after, self.fail_restart = tokens_after, unhealthy_after, fail_restart
        self.fail_reload, self.log_forced = fail_reload, log_forced
        self.precedence = dict({"Environment": "PATH=/usr/bin", "EnvironmentFiles": "", "DropInPaths": "",
                                "ExecStart": "{ path=/usr/bin/llama-server ; argv[]=/usr/bin/llama-server -m x ; }"},
                               **(precedence or {}))
        self.precedence_rc = precedence_rc
        self.calls = []
        self.process_env_on = False

    def __call__(self, argv, timeout):
        self.calls.append(list(argv))
        verb = argv[2]
        if verb == "show" and argv[3:4] == ["-p"] and argv[4] == apply.PRECEDENCE_PROPS:
            return self.precedence_rc, "".join(f"{k}={v}\n" for k, v in self.precedence.items()), ""
        if verb == "show":
            return 0, (f"LoadState={'loaded' if self.loaded else 'not-found'}\n"
                       f"ActiveState={'active' if self.active else 'inactive'}\n"), ""
        if verb == "daemon-reload":
            return (1, "", "failed") if self.fail_reload else (0, "", "")
        if verb == "restart":
            if self.fail_restart:
                self.fail_restart = False
                return 1, "", "failed"
            self.restart()
            return 0, "", ""
        raise AssertionError(argv)

    def setting_on(self):
        p = apply.dropin_path(UNIT)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                return "Environment=LLAMA_MOE_CACHE_DIRECT_IO=1" in f.read()
        return self.process_env_on

    def restart(self):
        on = self.honors_var and self.setting_on()
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write("llama_server: starting\n")
            f.write(log_line(22.15, 8.74, "on", self.log_forced) if on else log_line(22.15, 8.74, "off", False))
        if self.setting_on():
            if self.tokens_after is not None:
                self.engine.tokens = list(self.tokens_after)
            if self.unhealthy_after:
                self.engine.healthy = False
        else:
            self.engine.tokens = list(TOKENS_A)
            self.engine.healthy = True

    def verbs(self):
        return [c[2] for c in self.calls]


class FakeTty:
    def __init__(self, answers, on_wait=None, wait_script=None):
        self.answers = list(answers)
        self.prompts = []
        self.on_wait = on_wait
        self.wait_script = list(wait_script or [])      # one callable per wait: returns the answer or raises

    def ask(self, text):
        self.prompts.append(text)
        return self.answers.pop(0) if self.answers else None

    def wait(self, text):
        self.prompts.append(text)
        if self.wait_script:
            return self.wait_script.pop(0)()
        if self.on_wait:
            self.on_wait()
        return "\n"


def tree(base):
    """{relative path: sha256} of every file under base."""
    out = {}
    for d, _, files in os.walk(base):
        for n in files:
            p = os.path.join(d, n)
            with open(p, "rb") as f:
                out[os.path.relpath(p, base)] = hashlib.sha256(f.read()).hexdigest()
    return out


HOWS = ("KeyboardInterrupt", "SIGINT", "SIGTERM", "SIGHUP")


def fire(how):
    """Deliver an interrupt to this process the way the OS or the terminal would."""
    if how == "KeyboardInterrupt":
        raise KeyboardInterrupt
    send(getattr(signal, how))
    time.sleep(5)                                # the handler raises before this returns
    raise AssertionError(f"{how} was not turned into an exception")


def send(signum):
    """Send signum to this process, but only when Saint's handler is installed for it. Without one the signal
    would end the whole test run, so the missing handler is reported as a failed assertion in the calling test."""
    handler = signal.getsignal(signum)
    if handler in (signal.SIG_DFL, signal.SIG_IGN, signal.default_int_handler):
        raise AssertionError(f"no Saint handler is installed for {signal.Signals(signum).name}, so the signal "
                             "would end the test run")
    os.kill(os.getpid(), signum)


class Fixture(Timed):
    def setUp(self):
        super().setUp()
        self.tmp = tempfile.mkdtemp(prefix="saint-apply-test-")
        self.config = os.path.join(self.tmp, "config")
        self.state = os.path.join(self.tmp, "state")
        os.makedirs(self.config)
        self.log = os.path.join(self.tmp, "engine.log")
        with open(self.log, "w", encoding="utf-8") as f:
            f.write("llama_server: starting\n" + OFF_LINE)
        env = {"XDG_CONFIG_HOME": self.config, "SAINT_STATE_DIR": self.state}
        self.env = mock.patch.dict(os.environ, env)
        self.env.start()
        for k in ("SAINT_ADAPTER_CONF", "SAINT_UNIT", "SAINT_BACKEND", "SAINT_LOG_SOURCE"):
            os.environ.pop(k, None)
        self.engine = Engine()
        # Guard: everything apply could write is inside this test's temp dir.
        self.assertTrue(apply.systemd_user_dir().startswith(self.tmp))
        self.assertTrue(apply.state_dir().startswith(self.tmp))

    def tearDown(self):
        self.engine.close()
        self.env.stop()

    def adapter(self, mode="saint", enabled=True, unit=UNIT):
        return dataclasses.replace(adapters.default_adapter(), backend=self.engine.url, unit=unit,
                                   log_source="file:" + self.log, apply_enabled=enabled, apply_restart=mode)

    def make(self, answers, mode="saint", enabled=True, unit=UNIT, **fake):
        self.fake = FakeSystemd(self.engine, self.log, **fake)
        on_wait = None
        if mode == "user":
            on_wait = self.fake.restart
        elif mode == "process":
            def on_wait():
                self.fake.process_env_on = not self.fake.process_env_on
                self.fake.restart()
        self.tty = FakeTty(answers, on_wait)
        self.out, self.err = io.StringIO(), io.StringIO()
        return apply.Run(self.adapter(mode, enabled, unit), self.tty, apply.Systemctl(unit, run=self.fake),
                         out=self.out, err=self.err, timeout=0.3, sleep=lambda s: None)

    def snapshot(self):
        return tree(self.config), tree(self.state) if os.path.isdir(self.state) else {}

    def events(self):
        return [e["event"] for e in apply.read_log()]


class ApplyTests(Fixture):
    def test_no_approval_means_no_write(self):
        for answer in ("n", "", "yes", "Y please", "yy", "  ", None):
            with self.subTest(answer=answer):
                before = self.snapshot()
                done = self.engine.completions
                r = self.make([answer])
                self.assertEqual(r.apply(), apply.EXIT_DECLINED)
                self.assertEqual(self.snapshot(), before)
                self.assertFalse(os.path.exists(self.state))
                self.assertEqual(self.engine.completions, done)          # no inference request before y
                self.assertEqual(self.fake.verbs(), ["show", "show"])       # the unit state, then its precedence
                self.assertIn("Nothing was written", self.out.getvalue())

    def test_default_off_refuses_before_any_request(self):
        r = self.make(["y"], enabled=False)
        with self.assertRaises(apply.Refused) as cm:
            r.apply()
        self.assertIn("apply = enabled", str(cm.exception))
        self.assertEqual(self.engine.calls, [])
        self.assertEqual(self.fake.calls, [])
        self.assertEqual(self.tty.prompts, [])
        self.assertEqual(self.snapshot(), (tree(self.config), {}))
        self.assertFalse(adapters.default_adapter().apply_enabled)
        self.assertEqual(adapters.default_adapter().apply_restart, "user")

    def test_config_file_keys(self):
        conf = os.path.join(self.tmp, "a.conf")
        for text, enabled, mode in (("[adapter]\n", False, "user"), ("[adapter]\napply = disabled\n", False, "user"),
                                    ("[adapter]\napply = enabled\napply_restart = saint\n", True, "saint"),
                                    ("[adapter]\napply = enabled\napply_restart = process\n", True, "process")):
            with open(conf, "w", encoding="utf-8") as f:
                f.write(text)
            ad = adapters.load(type("A", (), {"adapter_config": conf})())
            self.assertEqual((ad.apply_enabled, ad.apply_restart), (enabled, mode))
        for bad in ("apply = yes", "apply = true", "apply = 1", "apply_restart = auto", "apply_restart = silent"):
            with open(conf, "w", encoding="utf-8") as f:
                f.write("[adapter]\n" + bad + "\n")
            with self.assertRaises(ValueError):
                adapters.load(type("A", (), {"adapter_config": conf})())

    def test_apply_saint_mode_writes_snapshot_then_dropin_and_verifies(self):
        r = self.make(["y"])
        self.assertEqual(r.apply(), apply.EXIT_OK, self.err.getvalue())
        path = apply.dropin_path(UNIT)
        with open(path, encoding="utf-8") as f:
            text = f.read()
        body = [ln for ln in text.splitlines() if not ln.startswith("#")]
        self.assertEqual(body, ["[Service]", "Environment=LLAMA_MOE_CACHE_DIRECT_IO=1"])
        self.assertEqual(self.fake.verbs(), ["show", "show", "daemon-reload", "restart"])
        self.assertEqual(self.events(), ["approved", "written", "restarted", "gate", "verified"])
        recs = apply.rollback_records()
        self.assertEqual(len(recs), 1)
        rec = recs[0]
        self.assertEqual(stat.S_IMODE(os.stat(rec["_file"]).st_mode), 0o600)
        self.assertFalse(rec["prior"]["existed"])
        self.assertEqual(rec["applied"]["text"], text)
        self.assertEqual(self.engine.completions, 4)
        for body in self.engine.bodies:
            for k, v in apply.GATE_BODY.items():
                self.assertEqual(body[k], v)
        for p in (rec["_file"], apply.log_path()):
            with open(p, encoding="utf-8") as f:
                self.assertNotIn("SECRET", f.read())                     # only hashes are kept

    def test_the_proof_and_the_snapshot_come_before_the_rename_that_goes_live(self):
        order = []
        real_write, real_rename = apply.write_new, apply.rename_noreplace

        def write_spy(path, text, mode=0o644):
            order.append(("write", os.path.basename(path)))
            return real_write(path, text, mode)

        def rename_spy(src, dst):
            order.append(("rename", os.path.basename(dst)))
            return real_rename(src, dst)
        with mock.patch.object(apply, "write_new", write_spy), mock.patch.object(apply, "rename_noreplace", rename_spy):
            self.assertEqual(self.make(["y"]).apply(), apply.EXIT_OK)
        self.assertNotIn(("write", apply.DROPIN_NAME), order)           # the drop-in is never written in place
        names = [n for _, n in order[:order.index(("rename", apply.DROPIN_NAME))]]
        proof = next(i for i, n in enumerate(names) if ".staged-" in n)
        snapshot = next(i for i, n in enumerate(names) if n.startswith("rollback-"))
        self.assertLess(proof, snapshot)

    def test_apply_user_mode_prints_the_command_and_runs_nothing(self):
        r = self.make(["y"], mode="user")
        self.assertEqual(r.apply(), apply.EXIT_OK, self.err.getvalue())
        self.assertEqual(self.fake.verbs(), ["show", "show"])
        self.assertIn(f"systemctl --user daemon-reload && systemctl --user restart {UNIT}", self.out.getvalue())

    def test_prompt_shows_the_exact_diff(self):
        r = self.make(["n"])
        r.apply()
        p = self.tty.prompts[0]
        self.assertIn(apply.dropin_path(UNIT), p)
        self.assertIn("+[Service]", p)
        self.assertIn("+Environment=LLAMA_MOE_CACHE_DIRECT_IO=1", p)
        self.assertIn("ratio 2.53", p)
        self.assertIn("Rollback file: ", p)
        self.assertTrue(p.endswith("Apply? [y/N] "))

    def assert_rolled_back(self, reason):
        path = apply.dropin_path(UNIT)
        self.assertFalse(os.path.exists(path))
        asides = [n for n in os.listdir(os.path.dirname(path)) if ".rolled-back-" in n]
        self.assertEqual(len(asides), 1)
        with open(os.path.join(os.path.dirname(path), asides[0]), encoding="utf-8") as f:
            self.assertIn("Environment=LLAMA_MOE_CACHE_DIRECT_IO=1", f.read())   # kept, not deleted
        ev = self.events()
        self.assertIn("failed", ev)
        self.assertIn("rolled_back", ev)
        self.assertNotIn("verified", ev)
        self.assertIn("SAINT APPLY: FAILED", self.err.getvalue())
        self.assertIn(reason, self.err.getvalue())

    def test_hash_mismatch_rolls_back(self):
        r = self.make(["y"], tokens_after=TOKENS_B)
        self.assertEqual(r.apply(), apply.EXIT_FAILED)
        self.assert_rolled_back("output changed")
        self.assertEqual(self.fake.verbs(), ["show", "show", "daemon-reload", "restart", "daemon-reload", "restart"])
        self.assertIn("matches the pre-change baseline", self.err.getvalue())

    def test_missing_direct_io_line_rolls_back(self):
        r = self.make(["y"], honors_var=False)
        self.assertEqual(r.apply(), apply.EXIT_FAILED)
        self.assert_rolled_back("direct I/O on (LLAMA_MOE_CACHE_DIRECT_IO)")

    def test_health_timeout_rolls_back(self):
        r = self.make(["y"], unhealthy_after=True)
        self.assertEqual(r.apply(), apply.EXIT_FAILED)
        self.assert_rolled_back("health did not answer 200")

    def test_failed_restart_rolls_back(self):
        r = self.make(["y"], fail_restart=True)
        self.assertEqual(r.apply(), apply.EXIT_FAILED)
        self.assert_rolled_back("restart")

    def test_nondeterministic_baseline_refuses_and_writes_nothing(self):
        self.engine.alternate = True
        before = self.snapshot()
        r = self.make(["y"])
        with self.assertRaises(apply.Refused):
            r.apply()
        self.assertEqual(self.snapshot(), before)
        self.assertEqual(self.fake.verbs(), ["show", "show"])

    def test_missing_token_ids_refuses(self):
        self.engine.no_tokens = True
        with self.assertRaises(apply.Refused):
            self.make(["y"]).apply()
        self.assertFalse(os.path.exists(self.state))

    def test_ineligible_means_no_change_proposed(self):
        cases = {"ratio below 1.40": log_line(12.5, 10.0, "off", True),
                 "already on": log_line(22.15, 8.74, "on", False),
                 "already forced on": log_line(22.15, 8.74, "on", True),
                 "no expert cache line": "llama_server: starting\n"}
        for name, line in cases.items():
            with self.subTest(name):
                with open(self.log, "w", encoding="utf-8") as f:
                    f.write(line)
                before = self.snapshot()
                done = self.engine.completions
                r = self.make(["y"])
                self.assertEqual(r.apply(), apply.EXIT_OK)
                self.assertIn("no change proposed", self.out.getvalue())
                self.assertEqual(self.tty.prompts, [])
                self.assertEqual(self.engine.completions, done)
                self.assertEqual(self.snapshot(), before)
        self.assertIn("expert cache", self.out.getvalue())
        self.assertIn("never changes the cache size", self.out.getvalue())

    def test_ratio_of_exactly_1_40_is_proposed(self):
        with open(self.log, "w", encoding="utf-8") as f:
            f.write(log_line(14.0, 10.0, "off", False))
        r = self.make(["n"])
        self.assertEqual(r.apply(), apply.EXIT_DECLINED)
        self.assertIn("ratio 1.4", self.tty.prompts[0])

    def test_refusals_write_nothing(self):
        cases = {"engine down": {}, "busy slot": {}, "unit not loaded": {"loaded": False},
                 "saint mode never starts a stopped unit": {"active": False}, "bad unit name": {}}
        for name, fake in cases.items():
            with self.subTest(name):
                self.engine.healthy = name != "engine down"
                self.engine.busy = name == "busy slot"
                unit = "../../evil.service" if name == "bad unit name" else UNIT
                r = self.make(["y"], unit=unit, **fake)
                with self.assertRaises(apply.Refused):
                    r.apply()
                self.assertFalse(os.path.exists(self.state))
                self.assertNotIn("restart", self.fake.verbs())
        self.engine.healthy, self.engine.busy = True, False

    def test_process_mode_writes_no_dropin_and_runs_no_systemctl(self):
        r = self.make(["y"], mode="process")
        self.assertEqual(r.apply(), apply.EXIT_OK, self.err.getvalue())
        self.assertEqual(tree(self.config), {})
        self.assertEqual(self.fake.calls, [])
        self.assertEqual(len(apply.rollback_records()), 1)
        self.assertIn("LLAMA_MOE_CACHE_DIRECT_IO=1 <your usual command>", self.out.getvalue())


class RollbackTests(Fixture):
    def effective(self):
        """What systemd would load from the drop-in dir: *.conf files and their content."""
        d = os.path.dirname(apply.dropin_path(UNIT))
        if not os.path.isdir(d):
            return {}
        return {k: v for k, v in tree(d).items() if k.endswith(".conf")}

    def test_rollback_restores_the_snapshot_and_deletes_nothing(self):
        before = self.effective()
        self.assertEqual(self.make(["y"]).apply(), apply.EXIT_OK)
        applied = set(tree(self.config).values())
        r = self.make(["y"])
        self.assertEqual(r.rollback(), apply.EXIT_OK)
        self.assertEqual(self.effective(), before)
        self.assertTrue(applied <= set(tree(self.config).values()))      # every file still exists somewhere
        self.assertEqual(self.fake.verbs(), ["show", "daemon-reload", "restart"])
        self.assertEqual(self.events()[-1], "rolled_back")
        r = self.make(["y"])
        self.assertEqual(r.rollback(), apply.EXIT_OK)
        self.assertIn("Nothing to roll back", self.out.getvalue())

    def test_rollback_rewrites_a_prior_same_named_dropin(self):
        path = apply.dropin_path(UNIT)
        os.makedirs(os.path.dirname(path))
        prior = "[Service]\nEnvironment=LLAMA_MOE_CACHE_DIRECT_IO=0\n"
        with open(path, "w", encoding="utf-8") as f:
            f.write(prior)
        before = self.effective()
        r = self.make(["y"])
        self.assertEqual(r.apply(), apply.EXIT_OK, self.err.getvalue())
        self.assertIn("renamed aside", self.tty.prompts[0])
        self.assertIn("-Environment=LLAMA_MOE_CACHE_DIRECT_IO=0", self.tty.prompts[0])
        names = os.listdir(os.path.dirname(path))
        replaced = [n for n in names if ".replaced-" in n]
        self.assertEqual(len(replaced), 1)
        self.assertEqual(self.make(["y"]).rollback(), apply.EXIT_OK)
        with open(path, encoding="utf-8") as f:
            self.assertEqual(f.read(), prior)
        self.assertEqual(self.effective(), before)
        names = os.listdir(os.path.dirname(path))
        self.assertIn(replaced[0], names)
        self.assertEqual(len([n for n in names if ".rolled-back-" in n]), 1)

    def test_rollback_declined_writes_nothing(self):
        self.assertEqual(self.make(["y"]).apply(), apply.EXIT_OK)
        for answer in ("n", "", None):
            before = self.snapshot()
            r = self.make([answer])
            self.assertEqual(r.rollback(), apply.EXIT_DECLINED)
            self.assertEqual(self.snapshot(), before)
            self.assertEqual(self.fake.calls, [])

    def test_rollback_needs_a_terminal(self):
        r = self.make([])
        r.tty = None
        with self.assertRaises(apply.Refused):
            r.rollback()


class PromptCannotBeBypassedTests(Fixture):
    def cli(self, *args, stdin="y\n"):
        conf = os.path.join(self.tmp, "adapter.conf")
        with open(conf, "w", encoding="utf-8") as f:
            f.write(f"[adapter]\napply = enabled\napply_restart = saint\nunit = {UNIT}\nbackend = {self.engine.url}\n"
                    f"log_source = file:{self.log}\n")
        env = dict(os.environ, PYTHONPATH=SRC, PYTHONDONTWRITEBYTECODE="1", XDG_CONFIG_HOME=self.config,
                   XDG_STATE_HOME=self.state, PATH=os.path.join(self.tmp, "nobin"))
        return subprocess.run([sys.executable, "-m", "saint_observer.cli", *args, "--adapter-config", conf],
                              input=stdin, capture_output=True, text=True, env=env, timeout=60, check=False,
                              start_new_session=True)       # no controlling terminal, so no /dev/tty

    def test_a_piped_y_without_a_terminal_writes_nothing(self):
        for cmd in ("apply", "rollback"):
            with self.subTest(cmd):
                before = self.snapshot()
                p = self.cli(cmd)
                self.assertEqual(p.returncode, apply.EXIT_DECLINED, p.stderr)
                self.assertIn("needs an interactive terminal", p.stderr)
                self.assertEqual(self.snapshot(), before)
                self.assertEqual(self.engine.calls, [])

    @unittest.skipUnless(sys.platform.startswith("linux"), "pty test needs Linux")
    def test_the_question_is_asked_on_the_terminal(self):
        import pty
        import select
        bindir = os.path.join(self.tmp, "bin")
        os.makedirs(bindir)
        fake = os.path.join(bindir, "systemctl")
        with open(fake, "w", encoding="utf-8") as f:
            f.write("#!/bin/sh\nprintf 'LoadState=loaded\\nActiveState=active\\n'\n")
        os.chmod(fake, 0o755)
        conf = os.path.join(self.tmp, "pty.conf")
        with open(conf, "w", encoding="utf-8") as f:
            f.write(f"[adapter]\napply = enabled\napply_restart = user\nunit = {UNIT}\nbackend = {self.engine.url}\n"
                    f"log_source = file:{self.log}\n")
        env = dict(os.environ, PYTHONPATH=SRC, PYTHONDONTWRITEBYTECODE="1", PATH=bindir)
        before = self.snapshot()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)   # the child execs at once; the fake engine thread stays here
            pid, fd = pty.fork()
        if pid == 0:
            os.execve(sys.executable, [sys.executable, "-m", "saint_observer.cli", "apply", "--adapter-config", conf], env)
        seen = b""
        while b"Apply? [y/N]" not in seen:
            r, _, _ = select.select([fd], [], [], PTY_WAIT)
            self.assertTrue(r, seen)
            try:
                seen += os.read(fd, 4096)
            except OSError:
                self.fail(seen.decode("utf-8", "replace"))
        os.write(fd, b"n\n")
        while True:
            r, _, _ = select.select([fd], [], [], PTY_WAIT)
            try:
                chunk = os.read(fd, 4096) if r else b""
            except OSError:
                chunk = b""
            if not chunk:
                break
            seen += chunk
        _, status = os.waitpid(pid, 0)
        os.close(fd)
        self.assertEqual(os.WEXITSTATUS(status), apply.EXIT_DECLINED, seen)
        self.assertIn(b"+Environment=LLAMA_MOE_CACHE_DIRECT_IO=1", seen)
        self.assertEqual(self.snapshot(), before)
        self.assertEqual(self.engine.completions, 0)

    def pty_run(self, args, env, steps, typeahead=b"", stdin_text=None):
        """Run the CLI on a pseudo-terminal. steps: (text to wait for, callable or None, bytes to type). typeahead is
        typed before the program has drawn anything; stdin_text, if given, is piped to the program's stdin while the
        terminal stays its controlling terminal. A child that does not finish is killed."""
        import pty
        import select
        r_fd = None
        if stdin_text is not None:
            r_fd, w_fd = os.pipe()
            os.write(w_fd, stdin_text.encode())
            os.close(w_fd)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)   # the child execs at once; the fake engine thread stays here
            pid, fd = pty.fork()
        if pid == 0:
            if r_fd is not None:
                os.dup2(r_fd, 0)
            os.execve(sys.executable, [sys.executable, "-m", "saint_observer.cli", *args], env)
        if r_fd is not None:
            os.close(r_fd)
        reaped = {"done": False}

        def reap():
            if not reaped["done"]:
                try:
                    os.kill(pid, signal.SIGKILL)
                    os.waitpid(pid, 0)
                except OSError:
                    pass
        self.addCleanup(reap)
        if typeahead:
            os.write(fd, typeahead)
        seen = b""
        for want, action, typed in steps:
            while want.encode() not in seen:
                r, _, _ = select.select([fd], [], [], PTY_WAIT)
                self.assertTrue(r, seen)
                try:
                    seen += os.read(fd, 4096)
                except OSError:
                    self.fail(seen.decode("utf-8", "replace"))
            seen = seen.replace(want.encode(), b"<seen>", 1)
            if action:
                action()
            os.write(fd, typed)
        timed_out = False
        while True:
            r, _, _ = select.select([fd], [], [], PTY_WAIT)
            if not r:
                timed_out = True
                break
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                chunk = b""
            if not chunk:
                break
            seen += chunk
        if timed_out:
            reap()
            reaped["done"] = True
            os.close(fd)
            self.fail("the program did not finish: " + seen.decode("utf-8", "replace"))
        _, status = os.waitpid(pid, 0)
        reaped["done"] = True
        os.close(fd)
        return os.WEXITSTATUS(status), seen.decode("utf-8", "replace")

    def process_conf(self):
        conf = os.path.join(self.tmp, "process.conf")
        with open(conf, "w", encoding="utf-8") as f:
            f.write(f"[adapter]\napply = enabled\napply_restart = process\nbackend = {self.engine.url}\n"
                    f"log_source = file:{self.log}\n")
        return conf

    def pty_env(self):
        return dict(os.environ, PYTHONPATH=SRC, PYTHONDONTWRITEBYTECODE="1", PATH=os.path.join(self.tmp, "nobin"))

    def assert_declined_and_untouched(self, code, out):
        self.assertEqual(code, apply.EXIT_DECLINED, out)
        self.assertEqual(self.engine.completions, 0, out)           # no inference request
        self.assertEqual(tree(self.config), {})
        self.assertFalse(os.path.exists(self.state), out)           # no rollback file, no log, no lock

    @unittest.skipUnless(sys.platform.startswith("linux"), "pty test needs Linux")
    def test_input_typed_before_the_question_is_discarded(self):
        conf = self.process_conf()
        code, out = self.pty_run(["apply", "--adapter-config", conf], self.pty_env(),
                                 [("Apply? [y/N]", None, b"n\n")], typeahead=b"y\n")
        self.assert_declined_and_untouched(code, out)

    @unittest.skipUnless(sys.platform.startswith("linux"), "pty test needs Linux")
    def test_a_y_on_stdin_is_ignored_when_a_terminal_exists(self):
        conf = self.process_conf()
        code, out = self.pty_run(["apply", "--adapter-config", conf], self.pty_env(),
                                 [("Apply? [y/N]", None, b"n\n")], stdin_text="y\ny\ny\n")
        self.assert_declined_and_untouched(code, out)

    @unittest.skipUnless(sys.platform.startswith("linux"), "pty test needs Linux")
    def test_end_of_input_on_the_terminal_is_not_approval(self):
        conf = self.process_conf()
        code, out = self.pty_run(["apply", "--adapter-config", conf], self.pty_env(),
                                 [("Apply? [y/N]", None, b"\x04")])
        self.assert_declined_and_untouched(code, out)
        self.assertIn("Not applied", out)

    @unittest.skipUnless(sys.platform.startswith("linux"), "pty test needs Linux")
    def test_a_capital_y_and_a_padded_y_on_the_terminal_do_not_approve(self):
        conf = self.process_conf()
        for typed in (b"Y\n", b" y\n", b"yes\n", b"y \n"):
            with self.subTest(typed=typed):
                code, out = self.pty_run(["apply", "--adapter-config", conf], self.pty_env(),
                                         [("Apply? [y/N]", None, typed)])
                self.assert_declined_and_untouched(code, out)

    def test_the_prompt_flushes_typed_ahead_input_before_it_reads(self):
        import inspect
        import termios
        src = inspect.getsource(apply.Tty.ask)
        self.assertLess(src.index("flush_pending_input"), src.index("readline"))
        with mock.patch.object(apply.termios, "tcflush") as m:
            apply.flush_pending_input(7)
        m.assert_called_once_with(7, termios.TCIFLUSH)

    @unittest.skipUnless(sys.platform.startswith("linux"), "pty test needs Linux")
    def own_pty(self):
        master, slave = os.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        patcher = mock.patch.object(apply.Tty, "PATH", os.ttyname(slave))
        patcher.start()
        self.addCleanup(patcher.stop)
        return master, apply.Tty()

    def test_an_answer_typed_right_after_the_prompt_appears_is_read_not_flushed(self):
        # The prompt is drawn only after the input queue was discarded, so an answer typed as soon as the prompt
        # shows up must be kept. Before the fix the flush came after the prompt and could throw this answer away.
        import select
        master, tty = self.own_pty()
        result = {}
        real_flush = apply.flush_pending_input

        def slow_flush(fd):
            # Widen the gap around the flush so the race is deterministic: with the flush after the prompt, the
            # answer typed when the prompt appears lands inside this gap and is thrown away.
            time.sleep(1.0)
            real_flush(fd)
        patcher = mock.patch.object(apply, "flush_pending_input", slow_flush)
        patcher.start()
        self.addCleanup(patcher.stop)

        def ask():
            result["answer"] = tty.ask("Apply? [y/N] ")
        t = threading.Thread(target=ask, daemon=True)
        t.start()
        seen = b""
        while b"Apply? [y/N]" not in seen:
            r, _, _ = select.select([master], [], [], PTY_WAIT)
            self.assertTrue(r, "the prompt was not drawn")
            seen += os.read(master, 4096)
        os.write(master, b"y\n")                     # typed the moment the prompt is visible
        t.join(PTY_WAIT)
        self.assertFalse(t.is_alive(), "the answer typed right after the prompt was lost")
        self.assertEqual(result.get("answer"), "y\n")
        self.assertTrue(apply.approved(result.get("answer")))

    @unittest.skipUnless(sys.platform.startswith("linux"), "pty test needs Linux")
    def test_input_typed_before_the_prompt_is_drawn_is_still_discarded(self):
        master, tty = self.own_pty()
        os.write(master, b"y\n")                     # typed ahead, before the prompt exists
        result = {}

        def ask():
            result["answer"] = tty.ask("Apply? [y/N] ")
        t = threading.Thread(target=ask, daemon=True)
        t.start()
        t.join(2 * TIMEOUT_SCALE)
        self.assertTrue(t.is_alive(), "typed-ahead input was taken as the answer")
        os.write(master, b"n\n")
        t.join(PTY_WAIT)
        self.assertEqual(result.get("answer"), "n\n")

    def test_the_flush_comes_before_the_prompt_is_written(self):
        import inspect
        src = inspect.getsource(apply.Tty.ask)
        self.assertLess(src.index("flush_pending_input"), src.index("out.write(text)"))
        self.assertLess(src.index("out.write(text)"), src.index("readline"))

    @unittest.skipUnless(sys.platform.startswith("linux"), "pty test needs Linux")
    def test_end_to_end_on_a_terminal_process_mode_apply_then_rollback(self):
        conf = os.path.join(self.tmp, "process.conf")
        with open(conf, "w", encoding="utf-8") as f:
            f.write(f"[adapter]\napply = enabled\napply_restart = process\nbackend = {self.engine.url}\n"
                    f"log_source = file:{self.log}\n")
        env = dict(os.environ, PYTHONPATH=SRC, PYTHONDONTWRITEBYTECODE="1", PATH=os.path.join(self.tmp, "nobin"))

        def user_restarts_with_the_setting():
            with open(self.log, "a", encoding="utf-8") as f:
                f.write(log_line(22.15, 8.74, "on", True))
        code, out = self.pty_run(["apply", "--adapter-config", conf], env,
                                 [("Apply? [y/N]", None, b"y\n"),
                                  ("Press Enter", user_restarts_with_the_setting, b"\n")])
        self.assertEqual(code, apply.EXIT_OK, out)
        self.assertIn("Applied and verified", out)
        self.assertEqual(self.engine.completions, 4)
        self.assertEqual(tree(self.config), {})                     # process mode writes no drop-in
        code, out = self.pty_run(["rollback", "--adapter-config", conf], env, [("Roll back? [y/N]", None, b"y\n")])
        self.assertEqual(code, apply.EXIT_OK, out)
        self.assertIn("Rolled back", out)
        self.assertEqual(self.events(), ["approved", "restarted", "gate", "verified", "rolled_back"])

    @unittest.skipUnless(sys.platform.startswith("linux"), "pty test needs Linux")
    def test_a_real_terminal_hangup_rolls_back_and_exits_129(self):
        import pty
        import select
        conf = self.process_conf()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            pid, fd = pty.fork()
        if pid == 0:
            os.execve(sys.executable, [sys.executable, "-m", "saint_observer.cli", "apply", "--adapter-config", conf],
                      self.pty_env())
        state = {"fd": fd, "done": False}

        def reap():
            if not state["done"]:
                try:
                    os.kill(pid, signal.SIGKILL)
                    os.waitpid(pid, 0)
                except OSError:
                    pass
        self.addCleanup(reap)
        seen = b""

        def wait_for(text):
            nonlocal seen
            while text.encode() not in seen:
                r, _, _ = select.select([fd], [], [], PTY_WAIT)
                self.assertTrue(r, seen)
                seen += os.read(fd, 4096)
        wait_for("Apply? [y/N]")
        os.write(fd, b"y\n")
        wait_for("Press Enter")
        os.close(fd)                                 # the terminal hangs up: the program gets SIGHUP
        status, deadline = None, time.time() + PTY_WAIT
        while status is None and time.time() < deadline:
            done, st = os.waitpid(pid, os.WNOHANG)
            if done:
                status = st
            else:
                time.sleep(0.1)
        state["done"] = status is not None
        self.assertIsNotNone(status, "the program did not exit after the hangup")
        self.assertTrue(os.WIFEXITED(status), status)
        self.assertEqual(os.WEXITSTATUS(status), 129)
        self.assertIn("rolled_back", self.events())
        self.assertIn("failed", self.events())

    def test_no_flag_skips_the_prompt(self):
        subs = cli._subparser_map(cli.build_parser("saint-tuner"))
        adapter_flags = {"-h", "--help", "--adapter-config", "--backend", "--unit", "--log-source", "--metrics-path",
                         "--extra-skip-path"}
        for name, extra in (("apply", {"--timeout"}), ("rollback", {"--timeout", "--id"})):
            flags = {o for a in subs[name]._actions for o in a.option_strings}
            # --technical only shows the technical detail of the explanation; it skips no prompt.
            self.assertEqual(flags - {"--technical"}, adapter_flags | extra, name)

    def test_no_environment_variable_or_config_key_skips_the_prompt(self):
        with open(apply.__file__, encoding="utf-8") as f:
            tree_ = ast.parse(f.read())
        names = set()
        sources = [tree_]
        with open(statelog.__file__, encoding="utf-8") as f:           # the state directory lookup lives here
            sources.append(ast.parse(f.read()))
        for node in (n for t_ in sources for n in ast.walk(t_)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("get", "getenv"):
                v = node.func.value
                if (isinstance(v, ast.Attribute) and v.attr == "environ") or (isinstance(v, ast.Name) and v.id == "os"):
                    names.add(node.args[0].value)
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == "environ":
                names.add("subscript")
        self.assertEqual(names, {"SAINT_STATE_DIR", "XDG_STATE_HOME", "XDG_CONFIG_HOME"})
        self.assertEqual(set(adapters.CONF_KEYS) - {"unit", "backend", "health_path", "slots_path", "metrics_path",
                                                    "extra_skip_paths", "log_source", "timing_pattern",
                                                    "timing_builtin", "required_metrics"}, {"apply", "apply_restart"})
        self.assertEqual(adapters.APPLY_RESTART_MODES, ("user", "saint", "process"))

    def test_only_y_approves(self):
        for a in ("y", "y\n"):
            self.assertTrue(apply.approved(a))
        for a in (None, "", "\n", "n", "yes", "yy", "ok", "1", "true", "Y", "Y\n", " y", " y\n", "y ", "y\t", "y\r\n",
                  "y\n\n", "\ny", "y\ny"):
            self.assertFalse(apply.approved(a), repr(a))

    def test_apply_needs_a_terminal(self):
        r = self.make([])
        r.tty = None
        with self.assertRaises(apply.Refused):
            r.apply()
        self.assertEqual(self.engine.calls, [])

    def test_systemctl_allowlist(self):
        ok = (["systemctl", "--user", "daemon-reload"], ["systemctl", "--user", "restart", UNIT],
              ["systemctl", "--user", "show", "-p", "LoadState", "-p", "ActiveState", UNIT])
        for argv in ok:
            apply.assert_allowed(argv, UNIT)
        bad = (["systemctl", "--user", "start", UNIT], ["systemctl", "--user", "stop", UNIT],
               ["systemctl", "--user", "enable", UNIT], ["systemctl", "--user", "restart", "other.service"],
               ["systemctl", "daemon-reload"], ["systemctl", "--user", "daemon-reload", UNIT],
               ["sudo", "systemctl", "--user", "restart", UNIT], ["sh", "-c", "systemctl --user restart x"],
               ["systemctl", "--user", "edit", UNIT], ["systemctl", "--user", "restart", UNIT, "extra.service"])
        for argv in bad:
            with self.assertRaises(RuntimeError):
                apply.assert_allowed(argv, UNIT)


class InferenceBoundaryTests(Timed):
    def test_observer_check_and_report_never_send_inference(self):
        for name in ("observer.py", "check.py", "report.py", "logrotate.py", "adapters.py", "describe.py"):
            with open(os.path.join(SRC, "saint_observer", name), encoding="utf-8") as f:
                src = f.read()
            self.assertNotIn("POST", src.replace("(POST|GET)", ""), name)
            self.assertNotRegex(src, r"from \. import[^\n]*\bapply\b|from \.apply import|import apply", name)
        self.assertTrue(adapters.is_skipped(adapters.default_adapter(), apply.GATE_PATH))
        with self.assertRaises(ValueError):
            adapters.assert_not_skipped(adapters.default_adapter(), apply.GATE_PATH)

    def test_gate_is_the_bundle_request(self):
        with open(os.path.join(ROOT, "evidence", "crossover", "tool", "prompt_r1.txt"), encoding="utf-8") as f:
            self.assertEqual(apply.GATE_PROMPT, f.read())
        with open(os.path.join(ROOT, "evidence", "crossover", "tool", "xover.py"), encoding="utf-8") as f:
            xover = f.read()
        self.assertIn('"temperature": 0, "top_k": 1, "seed": 1234, "cache_prompt": False', xover)
        self.assertIn('"ignore_eos": True, "return_tokens": True', xover)
        self.assertIn('spec.get("n1", 64)', xover)
        self.assertEqual(apply.GATE_BODY["n_predict"], 64)

    def test_min_ratio_is_the_lowest_measured_ratio(self):
        import csv
        with open(os.path.join(ROOT, "figures", "data", "crossover.csv"), newline="", encoding="utf-8") as f:
            ratios = [float(r["logged_ratio"]) for r in csv.DictReader(f)]
        self.assertEqual(apply.MIN_RATIO, min(ratios))
        self.assertEqual(apply.MAX_MEASURED_RATIO, max(ratios))

    def test_log_line_parser_matches_the_server_format(self):
        line = "0.16.757.887 I impl: 22.15 GiB of mmap'd host experts, 8.74 GiB of memory available, direct I/O off (LLAMA_MOE_CACHE_DIRECT_IO)"
        got = apply.parse_log_line(line)
        self.assertEqual(got, {"mapped_gib": 22.15, "avail_gib": 8.74, "ratio": 2.53, "direct_io": "off", "forced": True})
        self.assertIsNone(apply.parse_log_line("nothing here"))


class HardeningTests(Fixture):
    assert_rolled_back = ApplyTests.assert_rolled_back

    def effective(self):
        d = os.path.dirname(apply.dropin_path(UNIT))
        return {k: v for k, v in tree(d).items() if k.endswith(".conf")} if os.path.isdir(d) else {}

    def prior_dropin(self, text="[Service]\nEnvironment=LLAMA_MOE_CACHE_DIRECT_IO=0\n"):
        path = apply.dropin_path(UNIT)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path, text

    def event_records(self, name):
        return [e for e in apply.read_log() if e["event"] == name]

    # ---- the shown diff is what is written ----
    def shown_new_text(self, prompt):
        lines = prompt.splitlines()
        start = next(i for i, x in enumerate(lines) if x.startswith("+++ "))
        end = next(i for i, x in enumerate(lines) if i > start and x.startswith(("Then:", "WARNING", "NOTE")))
        return [x[1:] for x in lines[start + 1:end] if x[:1] in ("+", " ")]

    def check_shown_diff(self):
        r = self.make(["y"])
        self.assertEqual(r.apply(), apply.EXIT_OK, self.err.getvalue())
        with open(apply.dropin_path(UNIT), encoding="utf-8") as f:
            written = f.read()
        self.assertEqual(self.shown_new_text(self.tty.prompts[0]), written.splitlines())
        rec = apply.rollback_records()[-1]
        self.assertEqual(rec["applied"]["text"], written)
        self.assertEqual(rec["applied"]["sha256"], hashlib.sha256(written.encode()).hexdigest())

    def test_the_diff_shown_is_exactly_the_text_written(self):
        self.check_shown_diff()

    def test_the_diff_shown_is_exactly_the_text_written_over_a_prior_file(self):
        self.prior_dropin()
        self.check_shown_diff()

    def test_a_drop_in_that_changed_while_the_question_was_open_is_refused(self):
        path, _ = self.prior_dropin()
        r = self.make(["y"])
        real_ask = self.tty.ask

        def ask_then_change(text):
            ans = real_ask(text)
            with open(path, "a", encoding="utf-8") as f:
                f.write("# edited by someone else\n")
            return ans
        self.tty.ask = ask_then_change
        with self.assertRaises(apply.Refused) as cm:
            r.apply()
        self.assertIn("stale", str(cm.exception))
        self.assertEqual(cm.exception.note, apply.STALE_NOTE)
        self.assertEqual(sorted(tree(self.state)), [apply.LOCK_NAME])
        self.assertEqual(self.engine.completions, 2)                    # only the baseline; nothing was changed

    # ---- interrupts ----
    def interrupt_test(how, mode, where):
        def test(self):
            sigs = (signal.SIGHUP, signal.SIGTERM, signal.SIGINT)
            before = {s: signal.getsignal(s) for s in sigs}
            r = self.make(["y"], mode=mode)
            patches = []
            if where == "enter":
                self.tty.wait_script = [lambda: fire(how)]
            else:
                real = apply.wait_health
                seen = {"n": 0}

                def once(*a, **k):
                    seen["n"] += 1
                    if seen["n"] == 1:
                        fire(how)
                    return real(*a, **k)
                patches.append(mock.patch.object(apply, "wait_health", once))
            exc = KeyboardInterrupt if how in ("KeyboardInterrupt", "SIGINT") else apply.SignalExit
            with contextlib.ExitStack() as stack:
                for p in patches:
                    stack.enter_context(p)
                with self.assertRaises(exc):
                    r.apply()
            self.assertEqual({s: signal.getsignal(s) for s in sigs}, before)      # the old handlers are back
            self.assert_rolled_back("interrupted" if exc is KeyboardInterrupt else f"terminated by {how}")
            want = ["approved", "written", "failed", "rolled_back", "gate"] if where == "enter" else \
                   ["approved", "written", "restarted", "failed", "rolled_back", "gate"]
            self.assertEqual(self.events(), want)
            self.assertEqual(self.effective(), {})                                # the setting is gone
        return test

    def test_a_signal_during_the_restore_is_held_until_the_restore_finished(self):
        r = self.make(["y"], tokens_after=TOKENS_B)
        real = apply.Run.restore

        def restore_after_sigterm(self_, rec):
            send(signal.SIGTERM)
            time.sleep(0.05)                       # the handler only records it while the restore runs
            return real(self_, rec)
        with mock.patch.object(apply.Run, "restore", restore_after_sigterm), self.assertRaises(apply.SignalExit):
            r.apply()
        self.assertEqual(self.effective(), {})
        self.assertIn("rolled_back", self.events())
        self.assertIn("already restored", self.err.getvalue())

    def test_main_turns_interrupts_into_exit_codes(self):
        import types
        a = types.SimpleNamespace(timeout=1.0, id=None)
        for exc, code in ((KeyboardInterrupt(), 130), (apply.SignalExit(signal.SIGTERM), 143),
                          (apply.SignalExit(signal.SIGHUP), 129), (OSError("disk"), apply.EXIT_FAILED)):
            exits = []
            with self.subTest(exc=exc), mock.patch.object(apply.adapters, "load", return_value=self.adapter()), \
                    mock.patch.object(apply, "_open_tty", return_value=FakeTty([])), \
                    mock.patch.object(apply.Run, "apply", side_effect=exc), \
                    mock.patch.object(apply, "_EXIT", exits.append), \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(apply.main(a, "apply"), code)
                self.assertEqual(exits, [code] if isinstance(exc, apply.SignalExit) else [])

    # ---- abort ----
    def test_abort_at_the_restart_step_rolls_back_and_says_the_file_is_already_restored(self):
        r = self.make(["y"], mode="user")
        self.tty.wait_script = [lambda: (self.fake.restart(), "abort")[1], lambda: "abort"]
        self.assertEqual(r.apply(), apply.EXIT_FAILED)
        err = self.err.getvalue()
        self.assertIn("the restart was not confirmed", err)
        self.assertIn("already restored", err)
        self.assertNotIn("Restore by hand", err)
        self.assertNotIn("saint-tuner rollback --id", err)
        self.assertEqual(self.effective(), {})
        self.assertEqual(self.engine.completions, 2)                  # nothing was verified after the abort
        self.assertEqual(self.events(), ["approved", "written", "failed", "rolled_back"])

    # ---- the OSError path, restore, renames ----
    def failed_write(self):
        real = apply.rename_noreplace

        def failing(src, dst):
            if os.path.basename(dst) == apply.DROPIN_NAME:              # the go-live rename
                raise OSError(errno.ENOSPC, "No space left on device")
            return real(src, dst)
        r = self.make(["y"])
        with mock.patch.object(apply, "rename_noreplace", failing):
            self.assertEqual(r.apply(), apply.EXIT_FAILED)
        self.assertIn("No space left", self.err.getvalue())
        self.assertIn("failed", self.events())
        self.assertIn("rolled_back", self.events())

    def test_a_failed_write_of_the_drop_in_is_rolled_back(self):
        self.failed_write()
        self.assertEqual(self.effective(), {})

    def test_a_failed_write_over_a_prior_file_puts_the_prior_file_back(self):
        path, prior = self.prior_dropin()
        self.failed_write()
        with open(path, encoding="utf-8") as f:
            self.assertEqual(f.read(), prior)
        self.assertTrue([n for n in os.listdir(os.path.dirname(path)) if ".replaced-" in n])      # kept, not deleted

    def test_rename_noreplace_never_overwrites(self):
        d = tempfile.mkdtemp(prefix="saint-rename-test-")
        a, b, c = (os.path.join(d, n) for n in "abc")
        for p, text in ((a, "A"), (b, "B")):
            with open(p, "w", encoding="utf-8") as f:
                f.write(text)
        with self.assertRaises(FileExistsError):
            apply.rename_noreplace(a, b)
        with open(a, encoding="utf-8") as f1, open(b, encoding="utf-8") as f2:
            self.assertEqual((f1.read(), f2.read()), ("A", "B"))
        apply.rename_noreplace(a, c)
        self.assertFalse(os.path.exists(a))
        with open(c, encoding="utf-8") as f:
            self.assertEqual(f.read(), "A")

    def test_without_renameat2_it_refuses_instead_of_risking_an_overwrite(self):
        d = tempfile.mkdtemp(prefix="saint-rename-test-")
        a, b = os.path.join(d, "a"), os.path.join(d, "b")
        for p, text in ((a, "A"), (b, "B")):
            with open(p, "w", encoding="utf-8") as f:
                f.write(text)
        with mock.patch.object(apply, "_RENAMEAT2", None):
            self.assertFalse(apply.no_replace_available())
            with self.assertRaises(OSError) as cm:
                apply.rename_noreplace(a, b)
            self.assertEqual(cm.exception.errno, errno.ENOSYS)
            r = self.make(["y"])
            with self.assertRaises(apply.Refused) as rc:
                r.apply()
            self.assertIn("RENAME_NOREPLACE", str(rc.exception))
            self.assertEqual(self.tty.prompts, [])                      # refused before the question
            self.assertFalse(os.path.exists(self.state))
            self.assertEqual(self.engine.completions, 0)
        with open(a, encoding="utf-8") as f1, open(b, encoding="utf-8") as f2:
            self.assertEqual((f1.read(), f2.read()), ("A", "B"))

    def test_a_file_system_without_noreplace_support_is_an_error_not_a_plain_rename(self):
        def einval(*args):
            ctypes.set_errno(errno.EINVAL)
            return -1
        d = tempfile.mkdtemp(prefix="saint-rename-test-")
        a = os.path.join(d, "a")
        with open(a, "w", encoding="utf-8") as f:
            f.write("A")
        with mock.patch.object(apply, "_RENAMEAT2", einval), self.assertRaises(OSError) as cm:
            apply.rename_noreplace(a, os.path.join(d, "b"))
        self.assertIn("cannot rename without overwriting", str(cm.exception))
        self.assertTrue(os.path.exists(a))

    def test_move_aside_picks_a_free_name(self):
        d = tempfile.mkdtemp(prefix="saint-rename-test-")
        src, base = os.path.join(d, "src"), os.path.join(d, "base")
        for p in (src, base, base + "-1"):
            with open(p, "w", encoding="utf-8") as f:
                f.write(os.path.basename(p))
        self.assertEqual(apply.move_aside(src, base), base + "-2")
        with open(base, encoding="utf-8") as f1, open(base + "-1", encoding="utf-8") as f2:
            self.assertEqual((f1.read(), f2.read()), ("base", "base-1"))

    def test_a_file_that_appears_at_the_aside_name_is_never_overwritten(self):
        path, prior = self.prior_dropin()
        intruder = path + ".replaced-RACE"
        with open(intruder, "w", encoding="utf-8") as f:
            f.write("intruder")
        r = self.make(["y"])
        with mock.patch.object(apply, "unused_name", lambda p: intruder):      # it was free when checked
            self.assertEqual(r.apply(), apply.EXIT_FAILED)
        with open(intruder, encoding="utf-8") as f:
            self.assertEqual(f.read(), "intruder")
        with open(path, encoding="utf-8") as f:
            self.assertEqual(f.read(), prior)
        self.assertIn("refusing to overwrite", self.err.getvalue())
        self.assertIn("rolled_back", self.events())
        self.assertEqual([n for n in os.listdir(os.path.dirname(path)) if ".rolled-back-" in n], [])

    def test_restore_never_overwrites_a_file_that_appears_while_it_runs(self):
        path, _prior = self.prior_dropin()
        self.assertEqual(self.make(["y"]).apply(), apply.EXIT_OK)
        real = apply.rename_noreplace

        def rename_then_intrude(src, dst):
            real(src, dst)
            with open(src, "w", encoding="utf-8") as f:
                f.write("intruder")
        with mock.patch.object(apply, "rename_noreplace", rename_then_intrude), self.assertRaises(apply.Refused) as cm:
            self.make(["y"]).rollback()          # rc11: an OSError in the file work is a refusal (exit 6), not a raw error
        self.assertIn("rollback did not finish", str(cm.exception))
        with open(path, encoding="utf-8") as f:
            self.assertEqual(f.read(), "intruder")

    def test_restore_after_a_half_finished_apply_is_state_based(self):
        path, prior = self.prior_dropin()
        self.assertEqual(self.make(["y"], honors_var=False).apply(), apply.EXIT_FAILED)
        rec = apply.rollback_records()[-1]
        os.rename(path, path + ".by-hand")           # the state of an interrupt between the rename and the write
        r = self.make([])
        r.restore(rec)
        with open(path, encoding="utf-8") as f:
            self.assertEqual(f.read(), prior)

    # ---- the lock ----
    def hold_lock(self):
        os.makedirs(apply.state_dir(), exist_ok=True)
        fd = os.open(os.path.join(apply.state_dir(), apply.LOCK_NAME), os.O_RDWR | os.O_CREAT, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX)
        return fd

    def test_a_second_apply_refuses_while_the_lock_is_held(self):
        fd = self.hold_lock()
        before = self.snapshot()
        with self.assertRaises(apply.Refused) as cm:
            self.make(["y"]).apply()
        self.assertIn("another saint-tuner", str(cm.exception))
        self.assertEqual(self.snapshot(), before)
        self.assertEqual(self.effective(), {})
        os.close(fd)
        self.assertEqual(self.make(["y"]).apply(), apply.EXIT_OK)           # free again

    def test_rollback_refuses_while_the_lock_is_held(self):
        self.assertEqual(self.make(["y"]).apply(), apply.EXIT_OK)
        fd = self.hold_lock()
        before = self.snapshot()
        with self.assertRaises(apply.Refused):
            self.make(["y"]).rollback()
        self.assertEqual(self.snapshot(), before)
        os.close(fd)
        self.assertEqual(self.make(["y"]).rollback(), apply.EXIT_OK)

    # ---- rollback outcomes ----
    def test_rollback_reports_a_failed_restart_and_exits_nonzero(self):
        self.assertEqual(self.make(["y"]).apply(), apply.EXIT_OK)
        r = self.make(["y"], fail_restart=True)
        self.assertEqual(r.rollback(), apply.EXIT_FAILED)
        self.assertNotIn("Restarted", self.out.getvalue())
        self.assertIn("restart", self.err.getvalue())
        self.assertIn("failed", self.err.getvalue())
        self.assertEqual(self.effective(), {})                              # the file is restored regardless

    def test_rollback_reports_a_failed_daemon_reload_and_does_not_restart(self):
        self.assertEqual(self.make(["y"]).apply(), apply.EXIT_OK)
        r = self.make(["y"], fail_reload=True)
        self.assertEqual(r.rollback(), apply.EXIT_FAILED)
        self.assertEqual(self.fake.verbs(), ["show", "daemon-reload"])
        self.assertIn("daemon-reload failed", self.err.getvalue())

    def test_rollback_does_not_restart_a_unit_that_is_not_running(self):
        self.assertEqual(self.make(["y"]).apply(), apply.EXIT_OK)
        r = self.make(["y"], active=False)
        self.assertEqual(r.rollback(), apply.EXIT_OK)
        self.assertEqual(self.fake.verbs(), ["show", "daemon-reload"])
        self.assertIn("not running", self.out.getvalue())

    def test_rollback_takes_the_newest_record_even_within_one_second(self):
        with mock.patch.object(apply, "utc_stamp", lambda: "20261209T000000Z"):
            self.assertEqual(self.make(["y"]).apply(), apply.EXIT_OK)
            with open(self.log, "w", encoding="utf-8") as f:
                f.write("llama_server: starting\n" + OFF_LINE)
            self.assertEqual(self.make(["y"]).apply(), apply.EXIT_OK)
            recs = apply.rollback_records()
            self.assertEqual(len(recs), 2)
            older, newer = recs
            self.assertFalse(older["id"].endswith("-1"))
            self.assertTrue(newer["id"].endswith("-1"))
            r = self.make(["y"])
            self.assertEqual(r.rollback(), apply.EXIT_OK)
            self.assertIn(newer["id"], self.tty.prompts[0])
            ev = {x["id"]: x for x in apply.rollback_records()}
            self.assertIn("rolled_back", ev[newer["id"]]["_events"])
            self.assertNotIn("rolled_back", ev[older["id"]]["_events"])
            self.assertEqual(self.make(["y"]).rollback(), apply.EXIT_OK)
            self.assertIn("rolled_back", {x["id"]: x for x in apply.rollback_records()}[older["id"]]["_events"])
            self.make(["y"]).rollback()
            self.assertEqual(self.effective(), {})

    # ---- the gate ----
    def test_verify_requires_the_forced_log_line(self):
        r = self.make(["y"], log_forced=False)
        self.assertEqual(r.apply(), apply.EXIT_FAILED)
        self.assert_rolled_back("direct I/O on (LLAMA_MOE_CACHE_DIRECT_IO)")

    def test_verify_compares_the_first_hash_after_the_restart(self):
        self.engine.differ_on = {3}
        self.assertEqual(self.make(["y"]).apply(), apply.EXIT_FAILED)
        self.assert_rolled_back("output changed")

    def test_verify_compares_the_second_hash_after_the_restart(self):
        self.engine.differ_on = {4}
        self.assertEqual(self.make(["y"]).apply(), apply.EXIT_FAILED)
        self.assert_rolled_back("output changed")

    def test_every_gate_verdict_is_in_the_apply_log(self):
        self.assertEqual(self.make(["y"]).apply(), apply.EXIT_OK)
        gates = self.event_records("gate")
        self.assertEqual(len(gates), 1)
        g = gates[0]
        self.assertEqual((g["verdict"], g["phase"]), ("pass", "apply"))
        self.assertEqual(len(g["after_sha256"]), 2)
        self.assertEqual(set(g["after_sha256"]), {g["baseline_sha256"]})
        self.assertEqual(self.events()[-2:], ["gate", "verified"])
        with open(apply.log_path(), encoding="utf-8") as f:
            self.assertNotIn("SECRET", f.read())

    def test_a_failed_gate_and_the_rollback_check_are_logged(self):
        self.assertEqual(self.make(["y"], tokens_after=TOKENS_B).apply(), apply.EXIT_FAILED)
        gates = self.event_records("gate")
        self.assertEqual([(g["verdict"], g["phase"]) for g in gates], [("fail", "apply"), ("pass", "rollback")])
        self.assertIn("output changed", gates[0]["reason"])
        self.assertEqual(self.events(), ["approved", "written", "restarted", "gate", "failed", "rolled_back", "gate"])

    def test_the_apply_log_is_only_ever_appended_to(self):
        os.makedirs(apply.state_dir())
        with open(apply.log_path(), "w", encoding="utf-8") as f:
            f.write('{"old": true}\n')
        self.assertEqual(self.make(["n"]).apply(), apply.EXIT_DECLINED)
        self.assertEqual(self.make(["y"]).apply(), apply.EXIT_OK)
        with open(apply.log_path(), encoding="utf-8") as f:
            first = f.readline()
        self.assertEqual(first, '{"old": true}\n')
        flags = []
        real = os.open
        with mock.patch.object(statelog.os, "open", lambda p, fl, *a: (flags.append(fl), real(p, fl, *a))[1]):
            apply.append_log("note", "x")
        self.assertTrue(flags[0] & os.O_APPEND)
        self.assertFalse(flags[0] & os.O_TRUNC)

    # ---- records that were never finished ----
    def seed_unfinished(self, events=("approved", "written")):
        for e in events:
            apply.append_log(e, "20261209T010101Z-fake-engine.service")

    def test_unfinished_records_are_warned_about_by_apply_rollback_and_check(self):
        self.seed_unfinished()
        r = self.make(["n"])
        r.apply()
        self.assertIn("20261209T010101Z-fake-engine.service", self.err.getvalue())
        self.assertIn("never verified or rolled back", self.err.getvalue())
        r = self.make(["n"])
        r.rollback()
        self.assertIn("never verified or rolled back", self.err.getvalue())
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(err):
            cli.main(["check", "--backend", self.engine.url, "--log-source", "file:" + self.log])
        self.assertIn("never verified or rolled back", err.getvalue())
        self.assertNotIn("WARNING", out.getvalue())

    def test_finished_records_are_not_warned_about(self):
        self.seed_unfinished(("approved", "verified"))
        apply.append_log("approved", "B")
        apply.append_log("rolled_back", "B")
        self.assertEqual(statelog.warning_lines(), [])
        with open(apply.log_path(), "a", encoding="utf-8") as f:
            f.write("{not json\n")
        self.assertEqual(statelog.warning_lines(), [])

    # ---- systemd precedence ----
    def test_precedence_that_could_override_the_setting_is_warned_about_in_the_prompt(self):
        cases = {
            "EnvironmentFile": ({"EnvironmentFiles": "/etc/llama.env (ignore_errors=no)"}, "EnvironmentFile /etc/llama.env"),
            "later drop-in": ({"DropInPaths": "/x/10-a.conf /x/zz-late.conf"}, "zz-late.conf"),
            "Environment": ({"Environment": "PATH=/usr/bin LLAMA_MOE_CACHE_DIRECT_IO=0"},
                            "already sets LLAMA_MOE_CACHE_DIRECT_IO=0"),
            "ExecStart": ({"ExecStart": "{ path=/usr/bin/env ; argv[]=/usr/bin/env LLAMA_MOE_CACHE_DIRECT_IO=0 x ; }"},
                          "ExecStart mentions"),
        }
        for name, (props, want) in cases.items():
            with self.subTest(name):
                r = self.make(["n"], precedence=props)
                self.assertEqual(r.apply(), apply.EXIT_DECLINED)
                p = self.tty.prompts[0]
                self.assertIn("WARNING", p)
                self.assertIn(want, p)
                self.assertTrue(p.endswith("Apply? [y/N] "))
                self.assertIn(["systemctl", "--user", "show", "-p", apply.PRECEDENCE_PROPS, UNIT], self.fake.calls)

    def test_no_warning_without_a_possible_override(self):
        r = self.make(["n"], precedence={"DropInPaths": f"/x/10-a.conf {apply.dropin_path(UNIT)}"})
        r.apply()
        self.assertNotIn("WARNING", self.tty.prompts[0])
        self.assertNotIn("NOTE", self.tty.prompts[0])

    def test_unreadable_precedence_is_noted(self):
        r = self.make(["n"], precedence_rc=1, precedence={})
        r.apply()
        self.assertIn("NOTE: could not read the unit's environment precedence", self.tty.prompts[0])

    def test_an_override_the_warning_missed_is_still_caught_by_the_log_line_gate(self):
        r = self.make(["y"], precedence={"EnvironmentFiles": "/etc/x.env (ignore_errors=no)"}, honors_var=False)
        self.assertEqual(r.apply(), apply.EXIT_FAILED)
        self.assertIn("EnvironmentFile", self.tty.prompts[0])
        self.assert_rolled_back("direct I/O on (LLAMA_MOE_CACHE_DIRECT_IO)")

    def test_the_systemctl_allowlist_takes_the_precedence_call(self):
        apply.assert_allowed(["systemctl", "--user", "show", "-p", apply.PRECEDENCE_PROPS, UNIT], UNIT)
        with self.assertRaises(RuntimeError):
            apply.assert_allowed(["systemctl", "--user", "show", "-p", "Environment;rm", UNIT], UNIT)

    # ---- the answer ----
    def test_an_approving_answer_must_be_exactly_y(self):
        for answer in ("Y\n", " y\n", "y \n", "yes\n", "\n", "y\r\n"):
            with self.subTest(answer=answer):
                self.assertEqual(self.make([answer]).apply(), apply.EXIT_DECLINED)
        self.assertEqual(self.engine.completions, 0)
        self.assertEqual(self.make(["y\n"]).apply(), apply.EXIT_OK)

    def test_end_of_input_is_never_approval(self):
        r = self.make([])                    # FakeTty answers None, the end of input
        self.assertEqual(r.apply(), apply.EXIT_DECLINED)
        self.assertEqual(self.engine.completions, 0)
        self.assertFalse(os.path.exists(self.state))

    def test_the_prompt_is_not_read_from_stdin(self):
        with mock.patch.object(sys, "stdin", io.StringIO("y\ny\ny\n")), mock.patch("builtins.input", return_value="y"):
            r = self.make(["n"])
            self.assertEqual(r.apply(), apply.EXIT_DECLINED)
        self.assertEqual(self.engine.completions, 0)


for _how in ("KeyboardInterrupt", "SIGINT", "SIGTERM", "SIGHUP"):
    for _mode, _where in (("user", "enter"), ("user", "verify"), ("saint", "verify")):
        setattr(HardeningTests, f"test_{_how}_{_mode}_{_where}_rolls_back_and_logs",
                HardeningTests.interrupt_test(_how, _mode, _where))


class CheckHistoryTests(Fixture):
    def run_check(self, *extra):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["check", "--backend", self.engine.url, "--log-source", "file:" + self.log, *extra])
        return code, out.getvalue(), err.getvalue()

    def lines(self):
        with open(statelog.check_log_path(), encoding="utf-8") as f:
            return f.read().splitlines()

    def test_each_check_run_appends_one_line_and_never_rewrites(self):
        os.makedirs(apply.state_dir())
        with open(statelog.check_log_path(), "w", encoding="utf-8") as f:
            f.write('{"older": "entry"}\n')
        code1, _, _ = self.run_check()
        first = self.lines()
        self.assertEqual(len(first), 2)
        code2, _, _ = self.run_check("--json")
        lines = self.lines()
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[:2], first)                       # earlier lines are untouched
        self.assertEqual(lines[0], '{"older": "entry"}')
        rec = json.loads(lines[1])
        self.assertEqual(rec["exit_code"], code1)
        self.assertEqual(json.loads(lines[2])["exit_code"], code2)
        self.assertEqual(rec["adapter"], adapters.default_adapter().name)
        self.assertEqual([r["requirement"] for r in rec["results"]],
                         ["health", "slots", "metrics", "timing", "skip_list"])
        for r in rec["results"]:
            self.assertEqual(set(r), {"requirement", "passed", "detail"})
        self.assertRegex(rec["ts"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
        self.assertEqual(rec["schema"], 1)

    def test_the_history_is_opened_for_append_only(self):
        flags = []
        real = os.open
        with mock.patch.object(statelog.os, "open", lambda p, fl, *a: (flags.append(fl), real(p, fl, *a))[1]):
            self.run_check()
        self.assertEqual(len(flags), 1)
        self.assertTrue(flags[0] & os.O_APPEND)
        self.assertFalse(flags[0] & (os.O_TRUNC))

    def test_a_history_that_cannot_be_written_does_not_change_the_result(self):
        code, out, _ = self.run_check()
        blocker = os.path.join(self.tmp, "a-file")
        with open(blocker, "w", encoding="utf-8") as f:
            f.write("x")
        with mock.patch.dict(os.environ, {"SAINT_STATE_DIR": blocker}):
            code2, out2, err2 = self.run_check()
        self.assertEqual((code2, out2), (code, out))
        self.assertIn("could not be appended", err2)

    def test_state_files_are_never_opened_for_truncation_in_the_source(self):
        with open(statelog.__file__, encoding="utf-8") as f:
            tree_ = ast.parse(f.read())
        modes = [n.args[1].value for n in ast.walk(tree_) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id == "open" and len(n.args) > 1 and isinstance(n.args[1], ast.Constant)]
        modes += [n.args[1].value for n in ast.walk(tree_) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                  and n.func.attr == "fdopen" and len(n.args) > 1]
        self.assertEqual(sorted(set(modes)), ["a"])


# ---------------- rc10: the file system proof, interrupts at the start of fail(), and the review's mutants ----------------
def einval_on_real_paths(olddirfd, old, newdirfd, new, flags):
    """A file system that answers EINVAL to RENAME_NOREPLACE (NFS, CIFS). The libc probe paths answer ENOENT."""
    ctypes.set_errno(errno.ENOENT if old.startswith(b"/nonexistent-saint-probe") else errno.EINVAL)
    return -1


def overwriting_renameat2(olddirfd, old, newdirfd, new, flags):
    """A file system that ignores RENAME_NOREPLACE and renames over an existing file."""
    if old.startswith(b"/nonexistent-saint-probe"):
        ctypes.set_errno(errno.ENOENT)
        return -1
    os.rename(old, new)
    return 0


class GoLiveProofTests(Fixture):
    effective = HardeningTests.effective
    prior_dropin = HardeningTests.prior_dropin

    def dropin_dir(self):
        return os.path.dirname(apply.dropin_path(UNIT))

    def refused_with_nothing_changed(self, stub, prior_text=None, fragment="did not prove"):
        prior_path = self.prior_dropin(prior_text)[0] if prior_text is not None else None
        before_conf = self.effective()
        r = self.make(["y"], honors_var=False)             # the gate would fail, if anything went live
        with mock.patch.object(apply, "_RENAMEAT2", stub), self.assertRaises(apply.Refused) as cm:
            r.apply()
        e = cm.exception
        self.assertIn(fragment, str(e))
        self.assertIn("No setting was changed", e.note)
        self.assertEqual(self.effective(), before_conf)                   # no live drop-in; a prior one is untouched
        if prior_path:
            with open(prior_path, encoding="utf-8") as f:
                self.assertEqual(f.read(), prior_text)
        d = self.dropin_dir()
        left = sorted(n for n in os.listdir(d) if not n.endswith(".conf"))
        self.assertTrue(left)
        for n in left:
            self.assertRegex(n, r"^saint-direct-io\.conf\.(staged|spare|ready)-")     # inert: not .conf
            self.assertIn(os.path.join(d, n), e.note)                                 # and named in the report
        self.assertEqual([n for n in os.listdir(apply.state_dir()) if n.startswith("rollback-")], [])
        self.assertEqual(self.events(), [])
        self.assertTrue(set(self.fake.verbs()) <= {"show"})               # no daemon-reload, no restart
        self.assertEqual(self.engine.completions, 2)                      # only the baseline

    def test_a_file_system_that_answers_einval_is_refused_with_nothing_changed(self):
        self.refused_with_nothing_changed(einval_on_real_paths)

    def test_the_same_over_a_prior_drop_in_leaves_the_prior_file_alone(self):
        self.refused_with_nothing_changed(einval_on_real_paths, prior_text="[Service]\nEnvironment=A=1\n")

    def test_a_file_system_that_ignores_the_flag_is_refused(self):
        self.refused_with_nothing_changed(overwriting_renameat2, fragment="renamed a file over an existing one")

    def test_a_working_file_system_goes_live_by_rename_and_leaves_one_inert_probe(self):
        r = self.make(["y"])
        self.assertEqual(r.apply(), apply.EXIT_OK, self.err.getvalue())
        d = self.dropin_dir()
        names = sorted(os.listdir(d))
        self.assertEqual([n for n in names if n.endswith(".conf")], [apply.DROPIN_NAME])
        others = [n for n in names if not n.endswith(".conf")]
        self.assertEqual(len(others), 1)
        self.assertIn(".spare-", others[0])
        self.assertEqual(os.path.getsize(os.path.join(d, others[0])), 0)
        self.assertIn("Left in place, inert", self.out.getvalue())
        self.assertIn(others[0], self.out.getvalue())
        written = [e for e in apply.read_log() if e["event"] == "written"]
        self.assertTrue(written[0]["probe_left"].endswith(others[0]))

    def test_prove_noreplace_picks_fresh_names_and_reports_what_it_left(self):
        d = tempfile.mkdtemp(prefix="saint-proof-test-")
        ready1, spare1 = apply.prove_noreplace(d, "T", "text")
        ready2, spare2 = apply.prove_noreplace(d, "T", "more")
        self.assertNotEqual((ready1, spare1), (ready2, spare2))
        with open(ready1, encoding="utf-8") as f1, open(ready2, encoding="utf-8") as f2:
            self.assertEqual((f1.read(), f2.read()), ("text", "more"))
        with mock.patch.object(apply, "_RENAMEAT2", einval_on_real_paths), self.assertRaises(apply.Unproven) as cm:
            apply.prove_noreplace(d, "U")
        self.assertEqual(len(cm.exception.leftovers), 2)
        self.assertTrue(all(os.path.exists(p) for p in cm.exception.leftovers))

    def test_rollback_on_such_a_file_system_refuses_and_says_how_to_undo_it_by_hand(self):
        self.assertEqual(self.make(["y"]).apply(), apply.EXIT_OK)
        path = apply.dropin_path(UNIT)
        with open(path, encoding="utf-8") as f:
            applied = f.read()
        rid = apply.rollback_records()[-1]["id"]
        for call in (lambda r: r.rollback(), lambda r: r.rollback(rid)):          # the latest, and --id
            r = self.make(["y"])
            with mock.patch.object(apply, "_RENAMEAT2", einval_on_real_paths), self.assertRaises(apply.Refused) as cm:
                call(r)
            self.assertIn("still in place", str(cm.exception))
            self.assertIn("by hand", str(cm.exception))
            self.assertIn(path, str(cm.exception))
            self.assertIn("No file was changed", cm.exception.note)
            self.assertEqual(r.sc._run.calls, [])                              # no reload, no restart
            with open(path, encoding="utf-8") as f:
                self.assertEqual(f.read(), applied)                            # still live, and said so
            self.assertNotIn("rolled_back", self.events())
        self.assertEqual(self.make(["y"]).rollback(rid), apply.EXIT_OK)         # a working file system rolls back
        self.assertFalse(os.path.exists(path))
        self.assertIn("rolled_back", self.events())

    def test_main_prints_the_reason_and_the_note(self):
        import types
        a = types.SimpleNamespace(timeout=1.0, id=None)
        err = io.StringIO()
        exc = apply.Refused("the drop-in changed", apply.STALE_NOTE)
        with mock.patch.object(apply.adapters, "load", return_value=self.adapter()), \
                mock.patch.object(apply, "_open_tty", return_value=FakeTty([])), \
                mock.patch.object(apply.Run, "apply", side_effect=exc), contextlib.redirect_stderr(err):
            self.assertEqual(apply.main(a, "apply"), apply.EXIT_REFUSED)
        text = err.getvalue().strip()
        self.assertTrue(text.startswith("saint-tuner apply: refused: the drop-in changed. No setting was "
                                        "changed (at most the empty lock file apply.lock was created)."))
        self.assertIn("OS notes (Saint detected: Linux)", text)
        self.assertIn("Windows: There is no systemd here", text)
        self.assertIn("macOS: There is no systemd here", text)



# ---------------- rc11: by-hand steps, a rollback whose rename aside fails, leftover probe files ----------------
def einval_on_rolled_back_names(olddirfd, old, newdirfd, new, flags):
    """The proof passes, but a rename to a .rolled-back- name (the aside step of rollback) answers EINVAL."""
    if b".rolled-back-" in new:
        ctypes.set_errno(errno.EINVAL)
        return -1
    return apply._REAL_RENAMEAT2_FOR_TEST(olddirfd, old, newdirfd, new, flags)


class Rc11RollbackTests(Fixture):
    prior_dropin = HardeningTests.prior_dropin

    def applied(self, prior_text=None):
        if prior_text is not None:
            self.prior_dropin(prior_text)
        self.assertEqual(self.make(["y"]).apply(), apply.EXIT_OK)
        rec = apply.rollback_records()[-1]
        return apply.dropin_path(UNIT), rec

    def by_hand_text(self, call, stub):
        r = self.make(["y"])
        with mock.patch.object(apply, "_RENAMEAT2", stub), self.assertRaises(apply.Refused) as cm:
            call(r)
        return str(cm.exception) + " " + cm.exception.note, r

    def test_the_by_hand_steps_include_the_prior_drop_in_and_use_mv_n(self):
        path, rec = self.applied(prior_text="[Service]\nEnvironment=A=1\n")
        moved = rec["prior"]["moved_to"]
        self.assertTrue(os.path.exists(moved))
        text, _ = self.by_hand_text(lambda r: r.rollback(), einval_on_real_paths)
        self.assertIn(f"(1) mv -n {path} {path}.rolled-back-by-hand", text)
        self.assertIn(f"(2) mv -n {moved} {path}", text)
        self.assertNotIn("rename " + path + " to a name", text)

    def test_without_a_prior_drop_in_there_is_one_mv_n_step(self):
        path, _ = self.applied()
        text, _ = self.by_hand_text(lambda r: r.rollback(), einval_on_real_paths)
        self.assertIn(f"mv -n {path} {path}.rolled-back-by-hand", text)
        self.assertNotIn("(2)", text)

    def test_current_in_place_false_leaves_out_the_move_the_applied_drop_in_aside_step(self):
        # T6 of the rc12 review: when the applied drop-in was already renamed aside, the by-hand steps must only
        # put the prior drop-in back, never tell the person to move an applied drop-in that is not there.
        path, rec = self.applied(prior_text="[Service]\nEnvironment=A=1\n")
        moved = rec["prior"]["moved_to"]
        text = apply.by_hand_steps(rec, path, "restart-hint", current_in_place=False)
        self.assertNotIn(f"mv -n {path} ", text)
        self.assertNotIn(".rolled-back-by-hand", text)
        self.assertIn(f"mv -n {moved} {path}", text)
        self.assertNotIn("(2)", text)
        both = apply.by_hand_steps(rec, path, "restart-hint")
        self.assertIn(f"(1) mv -n {path} ", both)
        self.assertIn("(2)", both)

    def aside_name_in(self, text, path):
        m = re.search(re.escape(f"mv -n {path} ") + r"([^\s,;]+)", text)
        self.assertIsNotNone(m, text)
        return m.group(1)

    def test_two_by_hand_undos_in_a_row_get_different_names(self):
        path, rec = self.applied()
        first, _ = self.by_hand_text(lambda r: r.rollback(), einval_on_real_paths)
        name1 = self.aside_name_in(first, path)
        self.assertRegex(os.path.basename(name1), r"^saint-direct-io\.conf\.rolled-back-by-hand-\d{8}T\d{6}Z-" + re.escape(rec["id"]) + r"(\-\d+)?$")
        self.assertFalse(name1.endswith(".conf"))
        with open(name1, "w", encoding="utf-8") as f:          # the person ran the first by-hand undo
            f.write("moved aside by hand")
        second, _ = self.by_hand_text(lambda r: r.rollback(rec["id"]), einval_on_real_paths)
        name2 = self.aside_name_in(second, path)
        self.assertNotEqual(name1, name2)
        self.assertFalse(os.path.exists(name2))
        with open(name1, encoding="utf-8") as f:
            self.assertEqual(f.read(), "moved aside by hand")

    def aside_fails(self, prior_text=None):
        path, rec = self.applied(prior_text)
        with open(path, encoding="utf-8") as f:
            live = f.read()
        apply._REAL_RENAMEAT2_FOR_TEST = apply._RENAMEAT2
        r = self.make(["y"])
        with mock.patch.object(apply, "_RENAMEAT2", einval_on_rolled_back_names), self.assertRaises(apply.Refused) as cm:
            r.rollback()
        e = cm.exception
        self.assertIn("could not rename", str(e))
        self.assertIn("still in place", str(e))
        self.assertIn("mv -n", str(e))
        self.assertIn("No setting was changed", e.note)
        with open(path, encoding="utf-8") as f:
            self.assertEqual(f.read(), live)                          # still live
        self.assertNotIn("rolled_back", self.events())
        self.assertEqual(r.sc._run.calls, [])                          # no reload, no restart
        return path, rec, e

    def test_an_aside_rename_that_fails_after_the_proof_is_a_refusal_with_by_hand_steps(self):
        self.aside_fails()

    def test_the_same_with_a_prior_drop_in_names_both_mv_steps(self):
        path, rec, e = self.aside_fails(prior_text="[Service]\nEnvironment=A=1\n")
        self.assertIn(f"(2) mv -n {rec['prior']['moved_to']} {path}", str(e))

    def test_main_turns_that_refusal_into_exit_6(self):
        import types
        self.applied()
        apply._REAL_RENAMEAT2_FOR_TEST = apply._RENAMEAT2
        a = types.SimpleNamespace(timeout=1.0, id=None)
        err = io.StringIO()
        with mock.patch.object(apply, "_RENAMEAT2", einval_on_rolled_back_names), \
                mock.patch.object(apply.adapters, "load", return_value=self.adapter()), \
                mock.patch.object(apply, "_open_tty", return_value=FakeTty(["y"])), contextlib.redirect_stderr(err):
            self.assertEqual(apply.main(a, "rollback"), apply.EXIT_REFUSED)
        self.assertIn("refused:", err.getvalue())
        self.assertIn("mv -n", err.getvalue())

    def probes_in(self, path):
        d = os.path.dirname(path)
        return sorted(n for n in os.listdir(d) if re.search(r"\.(staged|spare|ready)-", n))

    def test_a_successful_rollback_names_its_two_leftover_probe_files(self):
        path, _ = self.applied()
        r = self.make(["y"])
        self.assertEqual(r.rollback(), apply.EXIT_OK)
        out = self.out.getvalue()
        left = [n for n in self.probes_in(path) if "-rollback" in n]
        self.assertEqual(len(left), 2)
        self.assertTrue(any(".ready-" in n for n in left) and any(".spare-" in n for n in left))
        self.assertIn("Left in place, inert", out)
        for n in left:
            self.assertIn(n, out)

    def test_a_failed_go_live_names_the_ready_and_spare_probe_files(self):
        real = apply.rename_noreplace

        def fail_go_live(src, dst):
            if os.path.basename(dst) == apply.DROPIN_NAME and ".ready-" in os.path.basename(src):
                raise OSError(errno.EIO, "injected go-live failure")
            return real(src, dst)
        with mock.patch.object(apply, "rename_noreplace", fail_go_live):
            self.assertEqual(self.make(["y"]).apply(), apply.EXIT_FAILED)
        path = apply.dropin_path(UNIT)
        left = self.probes_in(path)
        self.assertTrue(any(".ready-" in n for n in left), left)
        self.assertTrue(any(".spare-" in n for n in left), left)
        text = self.err.getvalue()
        self.assertIn("Left in place, inert", text)
        for n in left:
            self.assertIn(n, text)

class ReviewFixTests(Fixture):
    effective = HardeningTests.effective

    # ---- fail() holds signals from its first line ----
    def second_interrupt(self, target):
        r = self.make(["y"], tokens_after=TOKENS_B)                 # the gate fails on the changed output
        if target == "loud":
            real = apply.Run.loud
            seen = {"n": 0}

            def loud(self_, text):
                seen["n"] += 1
                if seen["n"] == 1:
                    send(signal.SIGINT)
                    time.sleep(0.05)
                return real(self_, text)
            patcher = mock.patch.object(apply.Run, "loud", loud)
        else:
            real = apply.append_log

            def append_log(event, apply_id, **fields):
                if event == "failed":
                    send(signal.SIGINT)
                    time.sleep(0.05)
                return real(event, apply_id, **fields)
            patcher = mock.patch.object(apply, "append_log", append_log)
        with patcher, self.assertRaises(KeyboardInterrupt):
            r.apply()
        self.assertEqual(self.effective(), {})                      # rolled back anyway
        ev = self.events()
        self.assertIn("failed", ev)
        self.assertIn("rolled_back", ev)
        self.assertIn("already restored", self.err.getvalue())

    def test_a_second_interrupt_inside_the_failure_report_does_not_skip_the_rollback(self):
        self.second_interrupt("loud")

    def test_a_second_interrupt_while_logging_the_failure_does_not_skip_the_rollback(self):
        self.second_interrupt("append_log")

    def test_handlers_are_installed_while_apply_runs_and_the_old_ones_return(self):
        sigs = (signal.SIGHUP, signal.SIGTERM, signal.SIGINT)
        before = {s: signal.getsignal(s) for s in sigs}
        seen = {}
        r = self.make(["y"], mode="user")
        restart = self.tty.on_wait

        def look_then_restart():
            for s in sigs:
                seen[s] = signal.getsignal(s)
            restart()
        self.tty.on_wait = look_then_restart
        self.assertEqual(r.apply(), apply.EXIT_OK)
        for s in sigs:
            self.assertTrue(callable(seen[s]), s)
            self.assertNotIn(seen[s], (signal.SIG_DFL, signal.SIG_IGN, before[s]), s)
            self.assertEqual(signal.getsignal(s), before[s])

    def test_the_test_helper_refuses_to_send_a_signal_nothing_handles(self):
        with self.assertRaises(AssertionError):
            fire("SIGTERM")                  # outside apply, SIGTERM would kill the run, so fire refuses

    # ---- precedence ----
    def test_unset_environment_naming_the_variable_is_warned_about(self):
        ours = "/x/saint-direct-io.conf"
        for val in ("LLAMA_MOE_CACHE_DIRECT_IO", "A LLAMA_MOE_CACHE_DIRECT_IO=0", "'LLAMA_MOE_CACHE_DIRECT_IO'"):
            with self.subTest(val):
                w = apply.precedence_warnings({"UnsetEnvironment": val}, ours)
                self.assertTrue(any("UnsetEnvironment" in x for x in w), w)
        self.assertEqual(apply.precedence_warnings({"UnsetEnvironment": "FOO BAR"}, ours), [])
        self.assertIn("UnsetEnvironment", apply.PRECEDENCE_PROPS.split(","))

    def test_unset_environment_is_warned_about_in_the_prompt(self):
        r = self.make(["n"], precedence={"UnsetEnvironment": "LLAMA_MOE_CACHE_DIRECT_IO"})
        self.assertEqual(r.apply(), apply.EXIT_DECLINED)
        self.assertIn("UnsetEnvironment", self.tty.prompts[0])
        self.assertIn(["systemctl", "--user", "show", "-p", apply.PRECEDENCE_PROPS, UNIT], self.fake.calls)

    # ---- the three mutants that survived the rc9 review ----
    def test_a_failed_record_that_was_never_rolled_back_is_still_unfinished(self):
        for e in ("approved", "written", "failed"):
            apply.append_log(e, "20261209T020202Z-fake-engine.service")
        self.assertEqual([i for i, _ in statelog.unfinished()], ["20261209T020202Z-fake-engine.service"])
        self.assertIn("20261209T020202Z-fake-engine.service", "\n".join(statelog.warning_lines()))
        apply.append_log("rolled_back", "20261209T020202Z-fake-engine.service")
        self.assertEqual(statelog.unfinished(), [])

    def pty_tty(self):
        master, slave = os.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        patcher = mock.patch.object(apply.Tty, "PATH", os.ttyname(slave))
        patcher.start()
        self.addCleanup(patcher.stop)
        return master, apply.Tty()

    @unittest.skipUnless(sys.platform.startswith("linux"), "pty test needs Linux")
    def test_a_terminal_error_is_a_decline_never_a_y(self):
        import termios
        master, tty = self.pty_tty()
        os.write(master, b"y\n")
        with mock.patch.object(apply, "flush_pending_input", lambda fd: None):          # control: an answer is read
            self.assertEqual(tty.ask("q? "), "y\n")
        for exc in (OSError(errno.EIO, "gone"), termios.error(errno.EIO, "gone"), ValueError("closed")):
            os.write(master, b"y\n")
            with self.subTest(exc=exc), mock.patch.object(apply, "flush_pending_input", side_effect=exc):
                answer = tty.ask("q? ")
                self.assertIsNone(answer)
                self.assertFalse(apply.approved(answer))

    def test_rollback_refuses_a_stale_diff(self):
        self.assertEqual(self.make(["y"]).apply(), apply.EXIT_OK)
        path = apply.dropin_path(UNIT)
        r = self.make(["y"])
        real_ask = self.tty.ask

        def ask_then_change(text):
            ans = real_ask(text)
            with open(path, "a", encoding="utf-8") as f:
                f.write("# edited by someone else\n")
            return ans
        self.tty.ask = ask_then_change
        with self.assertRaises(apply.Refused) as cm:
            r.rollback()
        self.assertIn("stale", str(cm.exception))
        self.assertEqual(cm.exception.note, apply.STALE_NOTE)
        self.assertEqual(self.fake.calls, [])
        self.assertNotIn("rolled_back", self.events())
        with open(path, encoding="utf-8") as f:
            self.assertTrue(f.read().endswith("# edited by someone else\n"))
        self.assertEqual(apply.STALE_NOTE, "No setting was changed (at most the empty lock file apply.lock was created).")

    # ---- exit code on a hangup ----
    def test_a_hangup_exits_through_the_hard_exit_after_the_flush(self):
        import types
        a = types.SimpleNamespace(timeout=1.0, id=None)
        order = []

        class Stream(io.StringIO):
            def flush(self):
                order.append("flush")
                super().flush()
        with mock.patch.object(apply.adapters, "load", return_value=self.adapter()), \
                mock.patch.object(apply, "_open_tty", return_value=FakeTty([])), \
                mock.patch.object(apply.Run, "apply", side_effect=apply.SignalExit(signal.SIGHUP)), \
                mock.patch.object(apply, "_EXIT", lambda code: order.append(("exit", code))), \
                mock.patch.object(sys, "stdout", Stream()), mock.patch.object(sys, "stderr", Stream()):
            apply.main(a, "apply")
        self.assertEqual(order, ["flush", "flush", ("exit", 129)])

    def test_a_terminal_that_has_gone_away_does_not_break_the_report(self):
        import types

        class Dead:
            def write(self, text):
                raise OSError(errno.EIO, "gone")

            def flush(self):
                raise OSError(errno.EIO, "gone")
        a = types.SimpleNamespace(timeout=1.0, id=None)
        exits = []
        with mock.patch.object(apply.adapters, "load", return_value=self.adapter()), \
                mock.patch.object(apply, "_open_tty", return_value=FakeTty([])), \
                mock.patch.object(apply.Run, "apply", side_effect=apply.SignalExit(signal.SIGHUP)), \
                mock.patch.object(apply, "_EXIT", exits.append), \
                mock.patch.object(sys, "stdout", Dead()), mock.patch.object(sys, "stderr", Dead()):
            apply.main(a, "apply")
        self.assertEqual(exits, [129])



# ---------------- the no-delete, no-overwrite, no-truncate scan ----------------
DENY_ATTRS = {"unlink", "unlinkat", "rmtree", "rmdir", "removedirs", "remove", "rename", "renames", "truncate",
              "ftruncate", "write_text", "write_bytes", "move", "system", "popen", "shred", "extractall",
              "methodcaller", "renameat", "syscall"}
COPY_NAMES = {"copy", "copyfile", "copy2"}               # shutil: each can overwrite an existing name
RISKY_LITERALS = DENY_ATTRS | COPY_NAMES | {"replace", "open", "fdopen", "O_TRUNC", "run", "Popen", "call",
                                            "check_call", "check_output", "renameat2", "extract", "FileIO"}
SCAN_MODULES = {"os", "shutil", "pathlib", "subprocess", "io", "gzip", "ctypes", "operator", "tarfile", "zipfile"}
RM_WORD = re.compile(r"(^|[\s;|&(/])(rm|unlink|rmdir|shred|mv|truncate)(\s|$)")
FIND_DELETE = re.compile(r"(^|\s)-delete(\s|$)")
REDIRECT = re.compile(r"(^|[\s0-9])>(?!>)\s*[^\s&|]")      # "> file" truncates; ">> file" appends and is allowed
WRITE_MODE_CHARS = set("wx+")


class Scan(ast.NodeVisitor):
    """Findings of (scope, kind) for everything that could delete, overwrite, rename over or truncate a file,
    whatever the module and however it is aliased: any attribute named like a destructive call, from-imports and
    plain assignments that alias one, getattr with a literal name or on a module, replace with one argument,
    open or fdopen in a write or truncate mode, O_TRUNC, a shell or exec call whose strings name rm, and the string
    /bin/rm. Also: shutil.copy, copyfile and copy2, os.open for writing without O_EXCL or O_APPEND (or with computed
    flags), io.FileIO in a write mode, os.__dict__, vars(os) and sys.modules, shell or exec strings (also through a
    variable) naming mv, truncate, find -delete or a > redirect, tarfile and zipfile extraction, operator.methodcaller,
    ctypes renameat and syscall, and renameat2 with flags other than RENAME_NOREPLACE. Opening for append is allowed."""
    def __init__(self, source):
        self.tree = ast.parse(source)
        self.found = []
        self.scope = []
        self.alias = {}
        self.strings = {}
        for _ in range(2):
            for node in ast.walk(self.tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        self.alias[(a.asname or a.name).split(".")[0]] = a.name.split(".")[0]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    for a in node.names:
                        self.alias[a.asname or a.name] = f"{node.module}.{a.name}"
                elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        self.strings[node.targets[0].id] = node.value.value
                    d = self.resolve(node.value)
                    if d and d.split(".")[0] in SCAN_MODULES:
                        self.alias[node.targets[0].id] = d
        self.visit(self.tree)

    def resolve(self, node):
        if isinstance(node, ast.Name):
            return self.alias.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            base = self.resolve(node.value)
            return f"{base}.{node.attr}" if base else None
        if isinstance(node, ast.Call):
            base = self.resolve(node.func)
            return f"{base}()" if base else None
        return None

    def add(self, kind):
        self.found.append((".".join(self.scope) or "<module>", kind))

    def _scoped(self, node):
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _scoped

    def visit_ImportFrom(self, node):
        if node.module and node.module.split(".")[0] in SCAN_MODULES:
            for a in node.names:
                if a.name in DENY_ATTRS | {"replace", "O_TRUNC"}:
                    self.add(f"import {node.module}.{a.name}")

    def visit_Attribute(self, node):
        if node.attr in DENY_ATTRS or node.attr == "O_TRUNC":
            self.add(f"attr {node.attr}")
        base = self.resolve(node.value) or ""
        if node.attr == "__dict__" and base.split(".")[0] in SCAN_MODULES:
            self.add("attr __dict__ of a module")
        if node.attr == "modules" and base == "sys":
            self.add("attr sys.modules")
        self.generic_visit(node)

    def visit_Name(self, node):
        d = self.alias.get(node.id)
        if isinstance(node.ctx, ast.Load) and d and "." in d and d.split(".")[0] in SCAN_MODULES \
                and d.rsplit(".", 1)[1] in DENY_ATTRS | {"replace", "O_TRUNC"}:
            self.add(f"name {d}")
        if node.id == "O_TRUNC":
            self.add("attr O_TRUNC")

    def visit_Constant(self, node):
        if node.value in ("/bin/rm", "/usr/bin/rm"):
            self.add(f"string {node.value}")

    def visit_Call(self, node):
        d = self.resolve(node.func) or ""
        last = d.rsplit(".", 1)[-1] if d else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
        if isinstance(node.func, ast.Attribute):
            last = node.func.attr
        root = d.split(".")[0]
        if last == "replace" and (root in SCAN_MODULES or (len(node.args) == 1 and not node.keywords)):
            self.add("call replace")
        if root == "shutil" and last in COPY_NAMES:
            self.add(f"call shutil.{last}")
        if root in ("tarfile", "zipfile") and last in ("extract", "extractall"):
            self.add(f"call {root} {last}")
        if isinstance(node.func, ast.Name) and node.func.id == "vars" and node.args \
                and (self.resolve(node.args[0]) or "").split(".")[0] in SCAN_MODULES:
            self.add("vars of a module")
        if d == "os.open":
            flags = node.args[1] if len(node.args) > 1 else next((k.value for k in node.keywords if k.arg == "flags"), None)
            names = {n.attr if isinstance(n, ast.Attribute) else n.id for n in ast.walk(flags)
                     if isinstance(n, (ast.Attribute, ast.Name))} if flags is not None else set()
            if flags is None or (isinstance(flags, ast.Name) and not names & {"O_RDONLY"}):
                self.add("os.open with computed flags")
            elif names & {"O_WRONLY", "O_RDWR"} and not names & {"O_EXCL", "O_APPEND"}:
                self.add("os.open for writing without O_EXCL or O_APPEND")
        if isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 2:
            first, second = node.args[0], node.args[1]
            root = (self.resolve(first) or "").split(".")[0]
            if isinstance(second, ast.Constant) and isinstance(second.value, str):
                if second.value in RISKY_LITERALS:
                    self.add(f"getattr {second.value}")
            elif root in SCAN_MODULES:
                self.add("getattr on a module with a computed name")
        if ast.unparse(node.func).lstrip("_").lower().split(".")[-1] == "renameat2":
            self.add("call renameat2")
            fl = node.args[4] if len(node.args) >= 5 else next((k.value for k in node.keywords if k.arg == "flags"), None)
            if not (isinstance(fl, ast.Name) and fl.id in ("_RENAME_NOREPLACE", "RENAME_NOREPLACE")):
                self.add("renameat2 without RENAME_NOREPLACE")
        if last in ("open", "fdopen", "FileIO") and d != "os.open":
            mode = next((k.value for k in node.keywords if k.arg == "mode"), None)
            if mode is None and len(node.args) > 1:
                mode = node.args[1]
            if mode is None and isinstance(node.func, ast.Attribute) and node.args and last == "open" \
                    and not d.startswith(("io.", "gzip.", "os.", "codecs.")):
                mode = node.args[0]                              # Path.open(mode)
            if mode is not None:
                if not (isinstance(mode, ast.Constant) and isinstance(mode.value, str)):
                    self.add(f"{last} with a computed mode")
                elif WRITE_MODE_CHARS & set(mode.value):
                    self.add(f"{last} write mode {mode.value}")
        if d.split(".")[0] == "subprocess" or d in ("os.system", "os.popen") or last.startswith(("exec", "spawn")):
            for sub in ast.walk(node):
                text = sub.value if isinstance(sub, ast.Constant) and isinstance(sub.value, str) else \
                    self.strings.get(sub.id) if isinstance(sub, ast.Name) else None
                if text is None:
                    continue
                if RM_WORD.search(text):
                    self.add("exec of rm, mv or truncate")
                    break
                if FIND_DELETE.search(text):
                    self.add("exec of find -delete")
                    break
                if REDIRECT.search(text):
                    self.add("exec of a > redirect")
                    break
        self.generic_visit(node)


def scan(source):
    return Scan(source).found


# The reviewed uses in product code, each named by file, function and kind. Everything else must scan clean.
#   logrotate.py: os.remove of the verified local copies, only with the opt-in --remove-verified (2 calls, pre-existing).
#   observer.py: os.replace of the tailer's own temporary state file onto its state file (1 call, pre-existing), and
#     the open of that temporary file for writing (fixed name per process).
#   logrotate.py and report.py: writes of fresh names, opened exclusively ("x" or "xb", so a file that appears after the
#     name was chosen makes the open fail instead of being truncated): a .partial name, a report name.
#   apply.py: write_new (a file created with O_EXCL, then written), the terminal prompt (/dev/tty, a device), the
#     two renameat2 calls (the RENAME_NOREPLACE probe on paths that do not exist, and the rename itself), and the
#     open of the empty lock file apply.lock (O_RDWR | O_CREAT, never written, only flock'ed).
#   basalt_tune.py: write_proposal (same reviewed pattern as apply.py write_new: a fresh proposal name created
#     with O_EXCL, then written), and RealRunner's popen (the real sweep runner launches basalt serve under the
#     memory cap scope, one trial at a time, and stops it again; injectable, like restart_manager's popen).
#   llama_cpp_tune.py: write_proposal (same reviewed pattern as apply.py write_new), and RealRunner's popen (the real
#     sweep runner launches llama-server under the memory cap scope, one trial at a time, and stops it again;
#     injectable, like restart_manager's popen).
#   ascend.py: _write_profile rewrites the Tier 1 profile in place with a timestamped backup of the existing copy
#     (and appends one audit line), so the overwrite is reviewed and logged, not an in-place truncate of a log.
#   ascend.py: _write_profile also makes a timestamped copy of the existing profile before rewriting it (shutil.copy2
#     of the existing file to a fresh backup name).
# Every file Saint writes is a fresh name, an exclusive create, or an append, with one reviewed exception: the log
# tailer's own per-process temporary state file (observer.py _save_state), which holds only the tailer's offset
# and is renamed onto the tailer's state file by that same save. No log, report, record or measurement file is ever
# truncated or rewritten in place.
ALLOWED = {
    ("restart_manager.py", "RestartManager.__init__", "attr popen"): 1,
    ("restart_manager.py", "RestartManager.start", "attr popen"): 1,
    ("restart_manager.py", "RestartManager.start", "open write mode xb"): 1,
    ("apply.py", "Tty.ask", "open write mode w"): 1,
    ("apply.py", "write_new", "fdopen write mode w"): 1,
    ("apply.py", "rename_noreplace", "call renameat2"): 1,
    ("apply.py", "no_replace_available", "call renameat2"): 1,
    ("apply.py", "StateLock.__enter__", "os.open for writing without O_EXCL or O_APPEND"): 1,
    # osport.py is the cross-OS port layer: its writes are the deliberate, safe ones Jin approved.
    ("osport.py", "atomic_replace", "call replace"): 1,  # atomic publish via os.replace (never truncates in place)
    ("osport.py", "rename_noreplace", "call renameat2"): 1,  # Linux path, RENAME_NOREPLACE only (never overwrites)
    ("osport.py", "FileLock.__enter__", "os.open for writing without O_EXCL or O_APPEND"): 1,  # lock file is never written to
    ("osport.py", "_tty", "open write mode w+"): 1,  # prompt echo only, same as apply.py Tty.ask
    ("osport.py", "move_noreplace", "attr rename"): 1,  # Windows only: os.rename never replaces an existing destination there
    ("apply_portable.py", "Console.ask", "open write mode w"): 1,  # prompt echo to CONOUT$ or /dev/tty, same as apply.py Tty.ask
    ("logrotate.py", "copy_verified", "open write mode xb"): 1,
    ("logrotate.py", "make_gz", "open write mode xb"): 1,
    ("logrotate.py", "run_rotation", "attr remove"): 2,
    ("observer.py", "LogTail._save_state", "call replace"): 1,
    ("observer.py", "LogTail._save_state", "open write mode w"): 1,
    ("report.py", "write_reports", "open write mode x"): 2,
    # weight_tune.py writes a fresh output and a fresh audit file, each opened exclusively.
    ("weight_tune.py", "tune_weights", "open write mode x"): 1,
    ("weight_tune.py", "tune_weights", "open write mode xb"): 1,
    ("basalt_tune.py", "write_proposal", "fdopen write mode w"): 1,
    ("basalt_tune.py", "RealRunner.__init__", "attr popen"): 1,
    ("basalt_tune.py", "RealRunner.__call__", "attr popen"): 1,
    ("llama_cpp_tune.py", "write_proposal", "fdopen write mode w"): 1,
    ("llama_cpp_tune.py", "RealRunner.__init__", "attr popen"): 1,
    ("llama_cpp_tune.py", "RealRunner.__call__", "attr popen"): 1,
    ("ascend.py", "_write_profile", "open write mode w"): 1,
    ("ascend.py", "_write_profile", "call shutil.copy2"): 1,
    # Explicit engine update cache only: the task requires overwriting the fixed
    # local cache file in place on refresh (never logs, reports or measurements).
    ("engine_updates.py", "_write_cache", "open write mode w"): 1,
    # share_card.py: the opt-in `saint share --card` PNG is written with exclusive
    # create ("xb"), and the CLI refuses an existing --card-out path, so it never overwrites.
    ("share_card.py", "write_share_card", "open write mode xb"): 1,
    # cache_hillclimb_cli.py: --write-card writes a new descriptive JSON with exclusive create and never overwrites.
    ("cache_hillclimb_cli.py", "_write_descriptive_card", "open write mode x"): 1,
}


class NoDeleteScanTests(Timed):
    def counts(self):
        c = {}
        for d, _, files in os.walk(os.path.join(SRC, "saint_observer")):
            for n in sorted(files):
                if n.endswith(".py"):
                    with open(os.path.join(d, n), encoding="utf-8") as f:
                        for scope, kind in scan(f.read()):
                            c[(n, scope, kind)] = c.get((n, scope, kind), 0) + 1
        return c

    def test_product_code_has_only_the_reviewed_destructive_calls(self):
        self.assertEqual(self.counts(), ALLOWED)

    def test_the_three_pre_existing_delete_calls_are_the_only_deletes(self):
        deletes = {k: v for k, v in self.counts().items() if any(w in k[2] for w in ("remove", "unlink", "rmtree", "rmdir"))}
        self.assertEqual(deletes, {("logrotate.py", "run_rotation", "attr remove"): 2})

    def test_no_rm_in_shipped_scripts(self):
        for n in os.listdir(os.path.join(ROOT, "bin")):
            with open(os.path.join(ROOT, "bin", n), encoding="utf-8") as f:
                src = f.read()
            self.assertNotRegex(src, r"(^|[\s;|&(])(rm|unlink|rmdir|shred)\s", n)

    MUTANTS: ClassVar[dict] = {
        "os.remove": "import os\nos.remove('a')\n",
        "os alias": "import os as o\no.unlink('a')\n",
        "from-import alias": "from os import remove as rm\nrm('a')\n",
        "assigned alias": "import os\nf = os.remove\nf('a')\n",
        "getattr literal": "import os\ngetattr(os, 'remove')('a')\n",
        "getattr on a module, computed name": "import os\nn = 'x'\ngetattr(os, n)('a')\n",
        "shutil.move": "import shutil\nshutil.move('a', 'b')\n",
        "shutil alias rmtree": "import shutil as s\ns.rmtree('a')\n",
        "os.rename": "import os\nos.rename('a', 'b')\n",
        "os.replace": "import os\nos.replace('a', 'b')\n",
        "Path.replace": "from pathlib import Path\nPath('a').replace('b')\n",
        "Path.unlink": "from pathlib import Path\nPath('a').unlink()\n",
        "open w": "open('a', 'w').write('x')\n",
        "open mode keyword": "open('a', mode='wb')\n",
        "open computed mode": "m = 'w'\nopen('a', m)\n",
        "gzip.open wb": "import gzip\ngzip.open('a', 'wb')\n",
        "os.fdopen w": "import os\nos.fdopen(3, 'w')\n",
        "Path.open w": "from pathlib import Path\nPath('a').open('w')\n",
        "write_text": "from pathlib import Path\nPath('a').write_text('x')\n",
        "write_bytes": "from pathlib import Path\nPath('a').write_bytes(b'x')\n",
        "os.truncate": "import os\nos.truncate('a', 0)\n",
        "ftruncate": "import os\nos.ftruncate(3, 0)\n",
        "O_TRUNC": "import os\nos.open('a', os.O_WRONLY | os.O_TRUNC)\n",
        "O_TRUNC import": "from os import O_TRUNC\nx = O_TRUNC\n",
        "shell rm": "import subprocess\nsubprocess.run('rm -f a', shell=True)\n",
        "argv rm": "import subprocess\nsubprocess.run(['rm', 'a'])\n",
        "/bin/rm": "import subprocess\nsubprocess.run(['/bin/rm', 'a'])\n",
        "/bin/rm string": "p = '/bin/rm'\n",
        "os.system": "import os\nos.system('echo hi')\n",
        "os.popen": "import os\nos.popen('echo hi')\n",
        "os.system with rm": "import os\nos.system('rm a')\n",
        "shutil.copy": "import shutil\nshutil.copy('a', 'b')\n",
        "shutil.copyfile from-import alias": "from shutil import copyfile as cp\ncp('a', 'b')\n",
        "shutil.copy2 alias": "import shutil as s\ns.copy2('a', 'b')\n",
        "os.open for writing, no O_EXCL": "import os\nos.open('a', os.O_WRONLY | os.O_CREAT)\n",
        "os.open O_RDWR": "import os\nos.open('a', os.O_RDWR)\n",
        "os.open computed flags": "import os\nf = 1\nos.open('a', f)\n",
        "io.FileIO w": "import io\nio.FileIO('a', 'w')\n",
        "FileIO r+ from-import": "from io import FileIO\nFileIO('a', 'r+')\n",
        "os.__dict__ subscript": "import os\nos.__dict__['remove']('a')\n",
        "vars(os) subscript": "import os\nvars(os)['remove']('a')\n",
        "sys.modules": "import sys\nm = sys.modules['os']\n",
        "subprocess mv": "import subprocess\nsubprocess.run(['mv', 'a', 'b'])\n",
        "find -delete": "import subprocess\nsubprocess.run(['find', '.', '-delete'])\n",
        "truncate command": "import os\nos.system('truncate -s 0 a')\n",
        "> redirect": "import subprocess\nsubprocess.run('echo hi > a', shell=True)\n",
        "command string held in a variable": "import os\ncmd = 'rm a'\nos.system(cmd)\n",
        "tarfile extractall": "import tarfile\ntarfile.open('a.tgz').extractall('.')\n",
        "tarfile extract through a variable": "import tarfile\nt = tarfile.open('a.tgz')\nt.extract('x')\n",
        "zipfile extractall": "import zipfile\nzipfile.ZipFile('a.zip').extractall('.')\n",
        "operator.methodcaller": "import operator\noperator.methodcaller('unlink')(p)\n",
        "methodcaller from-import": "from operator import methodcaller\nmethodcaller('replace', 'b')\n",
        "ctypes renameat with flags 0": "import ctypes\nlibc = ctypes.CDLL(None)\nlibc.renameat(-100, b'a', -100, b'b')\n",
        "ctypes renameat2 with flags 0": "import ctypes\nlibc = ctypes.CDLL(None)\nlibc.renameat2(-100, b'a', -100, b'b', 0)\n",
        "ctypes syscall": "import ctypes\nctypes.CDLL(None).syscall(316, 0)\n",
    }
    CLEAN: ClassVar[dict] = {
        "str.replace": "'a b'.replace('a', 'c')\n",
        "open read": "open('a')\nopen('a', 'rb')\nopen('a', encoding='utf-8')\n",
        "open append": "open('a', 'a')\nopen('a', 'ab')\n",
        "os.open exclusive": "import os\nos.open('a', os.O_WRONLY | os.O_CREAT | os.O_EXCL)\nos.open('a', os.O_WRONLY | os.O_CREAT | os.O_APPEND)\n",
        "getattr plain": "getattr(obj, 'commit', None)\ngetattr(obj, name)\n",
        "link": "import os\nos.link('a', 'b')\n",
        "run list": "import subprocess\nsubprocess.run(['systemctl', '--user', 'show', 'x'])\n",
        "copy of a dict and of an object": "import copy\nd = {}\nd.copy()\ncopy.copy(d)\n",
        "os.open for reading": "import os\nos.open('a', os.O_RDONLY)\n",
        "append redirect": "import subprocess\nsubprocess.run('echo hi >> log', shell=True)\nsubprocess.run('echo hi 2>&1', shell=True)\n",
        "a redirect in text that is not run": "x = 'a > b'\n",
    }

    def test_the_scan_catches_every_destructive_variant(self):
        for name, src in self.MUTANTS.items():
            with self.subTest(name):
                self.assertTrue(scan(src), f"the scan missed: {name}")

    def test_the_scan_does_not_flag_safe_code(self):
        for name, src in self.CLEAN.items():
            with self.subTest(name):
                self.assertEqual(scan(src), [], name)

    def test_mutants_of_the_real_apply_py_are_caught(self):
        with open(apply.__file__, encoding="utf-8") as f:
            src = f.read()
        base = scan(src)
        mutants = {
            "restore via open('w')": ("write_new(path, want)", "open(path, 'w').write(want)"),
            "restore via shutil.move": ('move_aside(path, f"{path}.rolled-back-{utc_stamp()}")',
                                        'shutil.move(path, f"{path}.x")'),
            "plain os.rename": ("rename_noreplace(path, moved)", "os.rename(path, moved)"),
            "Path.replace": ("rename_noreplace(path, moved)", "pathlib.Path(path).replace(moved)"),
            "write_text": ("rename_noreplace(ready, path)", "pathlib.Path(path).write_text(new)"),
            "shutil.copy over the drop-in": ("rename_noreplace(ready, path)", "shutil.copy(ready, path)"),
            "renameat2 with flags 0": ("os.fsencode(dst), _RENAME_NOREPLACE) == 0", "os.fsencode(dst), 0) == 0"),
            "os.open for writing without O_EXCL": ("os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)",
                                                   "os.open(path, os.O_WRONLY | os.O_CREAT, mode)"),
            "mv in a subprocess": ("rename_noreplace(path, moved)", "subprocess.run(['mv', path, moved])"),
            "unlink": ("rename_noreplace(path, moved)", "os.unlink(path)"),
            "O_TRUNC": ("os.O_WRONLY | os.O_CREAT | os.O_EXCL", "os.O_WRONLY | os.O_CREAT | os.O_TRUNC"),
        }
        for name, (old, new) in mutants.items():
            with self.subTest(name):
                self.assertIn(old, src)
                self.assertGreater(len(scan(src.replace(old, new, 1))), len(base), name)


if __name__ == "__main__":
    unittest.main()
