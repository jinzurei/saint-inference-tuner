"""The setting file path of apply and rollback on simulated Windows and macOS: an injected platform, a state dir
under TMPDIR (never deleted), a fake engine (health, slots, gate hashes patched in), an engine log file and a fake
console. Simulated platforms only; not run on a real Windows or macOS machine. No test deletes anything."""
import hashlib
import json
import os
import tempfile
import types
import unittest
from unittest import mock

from saint_observer import apply as ap, apply_portable as pp


def log_line(state, forced=True):
    return (f"llama_moe_cache: 22.15 GiB of mmap'd host experts, 8.74 GiB of memory available, "
            f"direct I/O {state}{' (LLAMA_MOE_CACHE_DIRECT_IO)' if forced else ''}\n")


class FakeEngine:
    def __init__(self):
        self.tokens = [1, 2, 3]
        self.healthy = True
        self.busy = False
        self.gate_calls = 0
        self.after_restart_tokens = None

    def gate_hash(self, backend, timeout=600.0):
        self.gate_calls += 1
        return hashlib.sha256(json.dumps(self.tokens).encode()).hexdigest()


def _no_overwrite_rename(src, dst):
    """Simulated Windows os.rename / macOS RENAME_EXCL: refuse an existing destination."""
    if os.path.lexists(dst):
        raise FileExistsError(17, "destination exists", dst)
    os.rename(src, dst)


class FakeConsole:
    """Answers questions from a list; each restart wait makes the engine log the line for the setting file state."""
    def __init__(self, case, answers=("y\n",), on_wait=None):
        self.case = case
        self.answers = list(answers)
        self.asked = []
        self.waits = 0
        self.on_wait = on_wait

    def ask(self, text):
        self.asked.append(text)
        return self.answers.pop(0) if self.answers else None

    def wait(self, text):
        self.waits += 1
        if self.on_wait is not None:
            r = self.on_wait(self.waits)
            if r is not None:
                return r
        self.case.engine_restart()
        return "\n"


class Base(unittest.TestCase):
    PLATFORM = "windows"

    def setUp(self):
        root = tempfile.mkdtemp(prefix="saint-portable-")      # under TMPDIR, left in place
        self.state = os.path.join(root, "state")
        self.logfile = os.path.join(root, "engine.log")
        with open(self.logfile, "a", encoding="utf-8") as f:
            f.write(log_line("off"))
        self.engine = FakeEngine()
        self.ad = types.SimpleNamespace(apply_enabled=True, backend="http://127.0.0.1:9", unit="engine.service",
                                        apply_restart="user", log_source="file:" + self.logfile,
                                        slots_path="/slots")
        patches = [mock.patch.dict(os.environ, {"SAINT_STATE_DIR": self.state}),
                   mock.patch.object(ap, "health_ok", lambda ad: self.engine.healthy),
                   mock.patch.object(ap, "slots_idle", lambda ad: not self.engine.busy),
                   mock.patch.object(ap, "gate_hash", self.engine.gate_hash)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def engine_restart(self):
        on = ap.read_text(self.run_.setting_path()) is not None
        if on and self.engine.after_restart_tokens is not None:
            self.engine.tokens = self.engine.after_restart_tokens
        if not on:
            self.engine.tokens = [1, 2, 3]
        with open(self.logfile, "a", encoding="utf-8") as f:
            f.write(log_line("on" if on else "off", forced=True))

    def make(self, console):
        self.run_ = pp.PortableRun(self.ad, console, self.PLATFORM, rename_fn=_no_overwrite_rename,
                                   sleep=lambda s: None, timeout=1.0)
        return self.run_

    def contents(self):
        """Every file text under the state dir; a rename aside keeps the text, so nothing may vanish."""
        out = []
        for d, _, files in os.walk(self.state):
            for n in files:
                if n.endswith(".jsonl"):        # the apply log only grows; it is checked through its events
                    continue
                with open(os.path.join(d, n), encoding="utf-8") as f:
                    out.append(f.read())
        return out

    def listing(self):
        out = []
        for d, _, files in os.walk(self.state):
            out += [os.path.relpath(os.path.join(d, n), self.state) for n in files]
        return sorted(out)

    def setting_files(self):
        d = os.path.join(self.state, pp.SETTING_DIR)
        return sorted(os.listdir(d)) if os.path.isdir(d) else []

    def events(self):
        return [e["event"] for e in ap.read_log()]


class WindowsFlow(Base):
    PLATFORM = "windows"
    LAUNCHER = "saint-direct-io.ps1"
    LINE = "$env:LLAMA_MOE_CACHE_DIRECT_IO = '1'"

    def test_apply_writes_setting_and_launcher_with_diff_and_gate_twice_each_side(self):
        c = FakeConsole(self)
        r = self.make(c)
        self.assertEqual(r.apply(), ap.EXIT_OK)
        self.assertEqual(self.setting_files(), sorted([pp.SETTING_NAME, self.LAUNCHER]))
        env = ap.read_text(r.setting_path())
        self.assertTrue(env.startswith("# Written by saint-tuner apply, id "))
        self.assertIn("LLAMA_MOE_CACHE_DIRECT_IO=1\n", env)
        self.assertIn(self.LINE, ap.read_text(r.launcher_path()))
        prompt = c.asked[0]
        self.assertIn("+LLAMA_MOE_CACHE_DIRECT_IO=1", prompt)
        self.assertIn(r.setting_path(), prompt)
        self.assertIn(pp.NO_PRECEDENCE, prompt)
        self.assertIn("Saint detected " + ("Windows" if self.PLATFORM == "windows" else "macOS") + ".", prompt)
        self.assertIn("Linux:", prompt)
        self.assertIn("Windows:", prompt)
        self.assertIn("macOS:", prompt)
        self.assertTrue(prompt.endswith("Apply? [y/N] "))
        self.assertEqual(self.engine.gate_calls, 4)
        self.assertEqual(self.events(), ["approved", "written", "restarted", "gate", "verified"])
        rec = ap.rollback_records()[-1]
        self.assertEqual(rec["platform"], self.PLATFORM)
        self.assertEqual(rec["setting_file"], r.setting_path())
        self.assertEqual(rec["dropin_path"], r.setting_path())
        self.assertEqual(rec["schema"], ap.SCHEMA_VERSION)
        for line in (prompt,):
            self.assertNotIn("\u2014", line)
            self.assertNotIn("\u2013", line)
        self.assertNotIn("systemctl", prompt)

    def test_launch_line_is_named_in_the_prompt(self):
        c = FakeConsole(self)
        self.make(c).apply()
        self.assertIn(self.LAUNCHER, c.asked[0])

    def test_only_exact_y_approves_and_declining_writes_nothing(self):
        for answer in ("n\n", "Y\n", "yes\n", None):
            c = FakeConsole(self, answers=[answer])
            self.assertEqual(self.make(c).apply(), ap.EXIT_DECLINED)
            self.assertEqual(self.setting_files(), [])
            self.assertEqual(self.engine.gate_calls, 0)
            self.assertFalse(os.path.exists(os.path.join(self.state, "apply-log.jsonl")))

    def test_gate_mismatch_rolls_back_and_exits_5(self):
        self.engine.after_restart_tokens = [9, 9, 9]
        c = FakeConsole(self)
        r = self.make(c)
        self.assertEqual(r.apply(), ap.EXIT_FAILED)
        self.assertIsNone(ap.read_text(r.setting_path()))
        kept = self.setting_files()
        self.assertTrue(any(n.startswith(pp.SETTING_NAME + ".rolled-back-") for n in kept), kept)
        self.assertTrue(any(n.startswith(self.LAUNCHER + ".rolled-back-") for n in kept), kept)
        ev = self.events()
        self.assertIn("failed", ev)
        self.assertIn("rolled_back", ev)
        self.assertEqual(c.waits, 2)

    def test_rollback_restores_prior_setting_file_nothing_overwritten_or_deleted(self):
        os.makedirs(os.path.join(self.state, pp.SETTING_DIR))
        prior = "# my own\nLLAMA_MOE_CACHE_DIRECT_IO=0\n"
        r = self.make(FakeConsole(self))
        with open(r.setting_path(), "x", encoding="utf-8") as f:
            f.write(prior)
        self.assertEqual(r.apply(), ap.EXIT_OK)
        after_apply = self.contents()
        replaced = [n for n in self.setting_files() if n.startswith(pp.SETTING_NAME + ".replaced-")]
        self.assertEqual(len(replaced), 1)
        self.assertEqual(ap.read_text(os.path.join(self.state, pp.SETTING_DIR, replaced[0])), prior)
        c = FakeConsole(self)
        r2 = self.make(c)
        self.assertEqual(r2.rollback(), ap.EXIT_OK)
        self.assertIn("Roll back? [y/N] ", c.asked[0])
        self.assertEqual(ap.read_text(r2.setting_path()), prior)
        now = self.contents()
        self.assertTrue(all(now.count(t) >= after_apply.count(t) for t in after_apply))   # renamed, never deleted
        self.assertTrue(any(n.startswith(pp.SETTING_NAME + ".rolled-back-") for n in self.setting_files()))
        self.assertIsNone(ap.read_text(r2.launcher_path()))
        self.assertEqual(self.events()[-1], "rolled_back")
        c3 = FakeConsole(self)
        self.assertEqual(self.make(c3).rollback(), ap.EXIT_OK)        # nothing left to roll back
        self.assertEqual(c3.asked, [])

    def test_partial_rollback_prints_undo_commands_and_kept_files(self):
        os.makedirs(os.path.join(self.state, pp.SETTING_DIR))
        prior_setting = "# prior setting\nLLAMA_MOE_CACHE_DIRECT_IO=0\n"
        prior_launcher = "# prior launcher\n"
        r = self.make(FakeConsole(self))
        with open(r.setting_path(), "x", encoding="utf-8") as f:
            f.write(prior_setting)
        with open(r.launcher_path(), "x", encoding="utf-8") as f:
            f.write(prior_launcher)
        self.assertEqual(r.apply(), ap.EXIT_OK)
        rollback = self.make(FakeConsole(self))
        atomic_write_new = pp.osport.atomic_write_new

        def fail_launcher(path, data):
            if path == rollback.launcher_path() and data == prior_launcher:
                raise OSError("simulated write failure")
            return atomic_write_new(path, data)

        with mock.patch.object(pp.osport, "atomic_write_new", side_effect=fail_launcher):
            with self.assertRaises(ap.Refused) as cm:
                rollback.rollback()
        note = cm.exception.note
        self.assertIn("Partial rollback", note)
        self.assertIn(f"detected {self.PLATFORM}", note)
        self.assertIn(f"engine-settings/{pp.SETTING_NAME}", note)
        self.assertIn("Linux uses a systemd drop-in", note)
        self.assertIn("do not delete or overwrite any file", note)
        self.assertIn(r.setting_path() + ".replaced-", note)
        self.assertIn(r.launcher_path() + ".rolled-back-", note)
        if self.PLATFORM == "windows":
            self.assertIn("Copy-Item", note)
            self.assertIn("Move-Item", note)
        else:
            self.assertIn("cp -n", note)
            self.assertIn("mv -n", note)
        self.assertEqual(ap.read_text(rollback.setting_path()), prior_setting)
        self.assertTrue(any(name.startswith(pp.SETTING_NAME + ".rolled-back-") for name in self.setting_files()))

    def test_rollback_declined_writes_nothing(self):
        self.make(FakeConsole(self)).apply()
        before = self.listing()
        c = FakeConsole(self, answers=["n\n"])
        self.assertEqual(self.make(c).rollback(), ap.EXIT_DECLINED)
        self.assertEqual(self.listing(), before)

    def test_second_apply_while_locked_refuses(self):
        os.makedirs(self.state, exist_ok=True)
        with pp.PortableLock():
            with self.assertRaises(ap.Refused) as cm:
                self.make(FakeConsole(self)).apply()
        self.assertIn("another saint-tuner apply or rollback is running", str(cm.exception))
        self.assertEqual(self.setting_files(), [])

    def test_interrupt_rolls_back(self):
        def on_wait(n):
            if n == 1:
                raise KeyboardInterrupt
            return None
        c = FakeConsole(self, on_wait=on_wait)
        r = self.make(c)
        with self.assertRaises(KeyboardInterrupt):
            r.apply()
        self.assertIsNone(ap.read_text(r.setting_path()))
        self.assertIn("rolled_back", self.events())
        self.assertTrue(any(n.startswith(pp.SETTING_NAME + ".rolled-back-") for n in self.setting_files()))

    def test_apply_off_refuses(self):
        self.ad.apply_enabled = False
        with self.assertRaises(ap.Refused) as cm:
            self.make(FakeConsole(self)).apply()
        self.assertIn("apply is off", str(cm.exception))
        self.assertEqual(self.setting_files(), [])

    def test_non_file_log_source_refuses_with_message(self):
        for spec in ("journal", ""):
            self.ad.log_source = spec
            with self.assertRaises(ap.Refused) as cm:
                self.make(FakeConsole(self)).apply()
            self.assertIn("log_source = file:PATH", str(cm.exception))
            self.assertEqual(cm.exception.note, "Nothing was written.")
            self.assertEqual(self.setting_files(), [])

    def test_direct_io_already_on_proposes_no_change(self):
        with open(self.logfile, "a", encoding="utf-8") as f:
            f.write(log_line("on"))
        c = FakeConsole(self)
        out = []
        r = self.make(c)
        r.say = out.append
        self.assertEqual(r.apply(), ap.EXIT_OK)
        self.assertIn(ap.NO_CHANGE, out[0])
        self.assertEqual(c.asked, [])
        self.assertEqual(self.setting_files(), [])

    def test_no_service_manager_is_ever_called(self):
        r = self.make(FakeConsole(self))
        with mock.patch.object(ap.subprocess, "run", side_effect=AssertionError("no subprocess")):
            self.assertEqual(r.apply(), ap.EXIT_OK)
        with self.assertRaises(RuntimeError):
            r.sc.restart(1.0)


class MacFlow(WindowsFlow):
    PLATFORM = "macos"
    LAUNCHER = "saint-direct-io.sh"
    LINE = "export LLAMA_MOE_CACHE_DIRECT_IO=1"

    def test_launchd_users_are_told_about_the_plist(self):
        c = FakeConsole(self)
        self.make(c).apply()
        self.assertIn("EnvironmentVariables", c.asked[0])
        self.assertIn("source '", c.asked[0])


class MoveNoReplaceTests(unittest.TestCase):
    def test_moves_and_never_overwrites(self):
        from saint_observer import osport
        d = tempfile.mkdtemp(prefix="saint-move-")
        a, b = os.path.join(d, "a"), os.path.join(d, "b")
        for p, t in ((a, "A"), (b, "B")):
            with open(p, "x", encoding="utf-8") as f:
                f.write(t)
        with self.assertRaises(FileExistsError):
            osport.move_noreplace(a, b)
        self.assertEqual(ap.read_text(b), "B")
        c = os.path.join(d, "c")
        osport.move_noreplace(a, c)
        self.assertFalse(os.path.exists(a))
        self.assertEqual(ap.read_text(c), "A")


if __name__ == "__main__":
    unittest.main()
