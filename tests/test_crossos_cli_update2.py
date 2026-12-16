"""Focused Update 2 cross-OS CLI tests: check, report, apply, rollback, start and cli-ui on
simulated Windows and simulated macOS, plus unknown OS.

The simulated platform is patched at sys.platform and oslayer.detect, and the Windows/macOS
no-overwrite rename is exercised through an injected rename_fn (never Linux renameat2).
Every scratch directory is created with tempfile.mkdtemp under TMPDIR and left in place;
nothing is deleted. Real Windows and macOS machines were not tested.
"""
import contextlib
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

from saint_observer import apply as ap, apply_portable as pp, cli, cli_ui, find_models
from saint_observer import memory_cap, oslayer, osport

UNKNOWN_PHRASE = "Saint could not confirm support on this machine, so it will not recommend this."
LOG_OFF = ("llama_moe_cache: 22.15 GiB of mmap'd host experts, 8.74 GiB of memory available, "
           "direct I/O off\n")
LOG_ON = ("llama_moe_cache: 22.15 GiB of mmap'd host experts, 8.74 GiB of memory available, "
          "direct I/O on (LLAMA_MOE_CACHE_DIRECT_IO)\n")
TIMING = "prompt eval time =     100.00 ms /    10 tokens (   10.00 ms per token,   100.00 tokens per second)\n"


def kept_dir():
    parent = os.environ.get("TMPDIR")
    return tempfile.mkdtemp(prefix="saint-crossos-cli2-", dir=parent)


def make_sensor(name):
    system = {"windows": "Windows", "macos": "Darwin", "linux": "Linux", "unknown": "Plan9"}[name]
    machine = "arm64" if name == "macos" else "x86_64"
    return oslayer.detect(platform_system=system, machine=machine, env={},
                          which=lambda n: None, run=lambda a: None,
                          read_text=lambda p: None)


def strict_rename(src, dst):
    """Simulated Windows os.rename / macOS RENAME_EXCL semantics: never overwrite an existing dst."""
    if os.path.lexists(dst):
        raise FileExistsError(17, "destination exists", dst)
    os.rename(src, dst)


class FakeConsole:
    def __init__(self, on_wait=None, answers=("y\n",)):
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
            self.on_wait()
        return "\n"


class MoveNoReplaceSimulatedOSTests(unittest.TestCase):
    def test_windows_and_macos_rename_paths_never_overwrite(self):
        for plat in ("windows", "macos"):
            with self.subTest(platform=plat):
                d = kept_dir()
                src = os.path.join(d, "src.env")
                dst = os.path.join(d, "dst.env")
                with open(src, "x", encoding="utf-8") as f:
                    f.write("A")
                with open(dst, "x", encoding="utf-8") as f:
                    f.write("B")
                with self.assertRaises(FileExistsError):
                    osport.move_noreplace(src, dst, platform=plat, rename_fn=strict_rename)
                self.assertEqual(ap.read_text(dst), "B")
                self.assertEqual(ap.read_text(src), "A")
                moved = os.path.join(d, "moved.env")
                osport.move_noreplace(src, moved, platform=plat, rename_fn=strict_rename)
                self.assertFalse(os.path.lexists(src))
                self.assertEqual(ap.read_text(moved), "A")

    def test_macos_without_renamex_np_refuses_instead_of_using_linux_renameat2(self):
        d = kept_dir()
        src = os.path.join(d, "a")
        dst = os.path.join(d, "b")
        with open(src, "x") as f:
            f.write("x")
        with mock.patch("sys.platform", "darwin"), \
                mock.patch.object(osport, "_renameat2_available", side_effect=AssertionError("no linux rename")):
            with self.assertRaises(OSError) as cm:
                osport.move_noreplace(src, dst)
        self.assertEqual(cm.exception.errno, osport.errno.ENOSYS)
        self.assertTrue(os.path.lexists(src))

    def test_unknown_os_refuses(self):
        d = kept_dir()
        src = os.path.join(d, "a")
        with open(src, "x") as f:
            f.write("x")
        with self.assertRaises(OSError) as cm:
            osport.move_noreplace(src, os.path.join(d, "b"), platform="unknown", rename_fn=strict_rename)
        self.assertEqual(cm.exception.errno, osport.errno.ENOSYS)


class CrossOsHardwareAndMemoryTests(unittest.TestCase):
    def test_detect_hardware_uses_osport_off_linux(self):
        mi = {"total": 16 * (1 << 30), "available": 8 * (1 << 30),
              "swap_total": 4 * (1 << 30), "swap_used": 1 * (1 << 30),
              "source": "simulated", "missing": []}
        for name, sysplat in (("windows", "win32"), ("macos", "darwin")):
            with self.subTest(platform=name), mock.patch("sys.platform", sysplat), \
                    mock.patch.object(osport, "memory_info", return_value=mi):
                hw = find_models.detect_hardware(nvidia_smi=lambda argv: None, tmpfs_fn=lambda: None)
                self.assertEqual(hw["ram_total_mib"], 16384.0)
                self.assertEqual(hw["ram_free_mib"], 8192.0)
                snap = memory_cap.machine_memory(tmpfs_used_bytes=0, vram_total_mib=None,
                                                 vram_used_mib=None)
                self.assertEqual(snap["total_gib"], 16.0)
                self.assertEqual(snap["available_gib"], 8.0)

    def test_linux_still_reads_proc_meminfo(self):
        text = "MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n"
        with mock.patch("sys.platform", "linux"), \
                mock.patch.object(osport, "memory_info", side_effect=AssertionError("no osport on linux")), \
                mock.patch("builtins.open", mock.mock_open(read_data=text)):
            hw = find_models.detect_hardware(nvidia_smi=lambda argv: None, tmpfs_fn=lambda: None)
        self.assertEqual(hw["ram_total_mib"], 8192.0)


class CliUiOsExplanationTests(unittest.TestCase):
    def _ui(self, sensor):
        plan = types.SimpleNamespace(
            to_dict=lambda: {"hardware": {}, "cpu": {}, "memory": {}, "models_found": 0,
                             "chosen_model": {}, "actions": [], "notes": [],
                             "os_notes": oslayer.engine_notes(sensor, ("hard_memory_cap", "systemd_dropin_settings"))})
        out, err = io.StringIO(), io.StringIO()
        back = str(len(cli_ui.EXPERT_FEATURES) + 1)
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan, os_sensor=sensor)
        ui = cli_ui.CliUi(stdin=io.StringIO("1\n1\n" + back + "\n4\n"),
                          stdout=out, stderr=err, deps=deps, is_tty=True)
        rc = ui.run()
        return rc, out.getvalue() + err.getvalue()

    def test_cli_ui_explains_detected_os_and_apply_rollback_without_running_them(self):
        for name, phrase in (("windows", "Saint detected Windows."),
                             ("macos", "Saint detected macOS on Apple Silicon."),
                             ("unknown", UNKNOWN_PHRASE)):
            with self.subTest(platform=name):
                rc, text = self._ui(make_sensor(name))
                self.assertEqual(rc, 0)
                self.assertIn(phrase, text)
                self.assertIn("Linux:", text)
                self.assertIn("Windows:", text)
                self.assertIn("macOS:", text)
                self.assertIn("never runs apply or rollback, so it never restarts a service", text)
                self.assertIn("saint-direct-io.ps1", text)
                self.assertIn("saint-direct-io.sh", text)
                self.assertFalse(any(fid in ("apply", "rollback") for fid, _ in cli_ui.EXPERT_FEATURES))
                self.assertNotIn("\u2014", text)
                self.assertNotIn("\u2013", text)


class CliCommandSimulationTests(unittest.TestCase):
    def _run_cli(self, argv, sensor, sysplat, state, console=None, engine_on=None, hashes=None):
        out, err = io.StringIO(), io.StringIO()
        hash_list = list(hashes or ["a" * 64] * 4)

        def fake_http(base, path, *a, **k):
            if path.endswith("health"):
                return 200, {}
            if "slots" in path:
                return 200, [{"id": 0, "is_processing": False}]
            return 200, ("llamacpp:requests_processing 0\n"
                         "llamacpp:prompt_tokens_total 10\n"
                         "llamacpp:tokens_predicted_total 20\n")

        def fake_log(ad, unit, since=None):
            return LOG_ON if (engine_on and engine_on["on"]) else LOG_OFF

        real_run = pp.PortableRun

        class SimPortableRun(real_run):
            def __init__(self, *a, **k):
                k.setdefault("rename_fn", strict_rename)
                super().__init__(*a, **k)

        with mock.patch.dict(os.environ, {"SAINT_STATE_DIR": state, "SAINT_ADAPTER_CONF": ""}), \
                mock.patch("sys.platform", sysplat), \
                mock.patch.object(oslayer, "detect", return_value=sensor), \
                mock.patch.object(ap, "health_ok", return_value=True), \
                mock.patch.object(ap, "gate_hash", side_effect=lambda *a, **k: hash_list.pop(0)), \
                mock.patch.object(ap.observer, "http_get", side_effect=fake_http), \
                mock.patch.object(ap, "read_engine_log", side_effect=fake_log), \
                mock.patch.object(pp, "open_console", return_value=console), \
                mock.patch.object(pp, "PortableRun", SimPortableRun), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.main(argv)
        self.assertNotIn("\u2014", out.getvalue())
        self.assertNotIn("\u2013", out.getvalue())
        return rc, out.getvalue(), err.getvalue()

    def test_check_report_start_and_full_apply_rollback_cycle(self):
        for name, sysplat in (("windows", "win32"), ("macos", "darwin")):
            with self.subTest(platform=name):
                root = kept_dir()
                state = os.path.join(root, "state")
                log = os.path.join(root, "engine.log")
                with open(log, "w", encoding="utf-8") as f:
                    f.write(LOG_OFF + TIMING)
                conf = os.path.join(root, "adapter.conf")
                with open(conf, "w", encoding="utf-8") as f:
                    f.write("[adapter]\napply = enabled\n")
                sensor = make_sensor(name)

                rc, out, _ = self._run_cli(
                    ["check", "--adapter-config", conf, "--backend", "http://127.0.0.1:9",
                     "--log-source", "file:" + log, "--json"], sensor, sysplat, state)
                self.assertEqual(rc, 0, out)
                data = json.loads(out)
                self.assertTrue(all(r["passed"] for r in data["results"]))

                data_dir = os.path.join(root, "data")
                os.makedirs(data_dir)
                with open(os.path.join(data_dir, "observer-2026-12-15.jsonl"), "w") as f:
                    f.write(json.dumps({"type": "ident", "t": 1765000000.0, "identity_hash": "h",
                                        "unit_md5": "m", "unit_active": "inactive", "key_flags": {}}) + "\n")
                    f.write(json.dumps({"type": "regime", "t": 1765000060.0, "machine_use": "idle",
                                        "zram": "green", "contaminated": False}) + "\n")
                prof = os.path.join(root, "profiles.json")
                with open(prof, "w") as f:
                    json.dump({"schema_version": 1, "profiles": []}, f)
                rc, _, _ = self._run_cli(
                    ["report", "--date", "2026-12-15", "--data-dir", data_dir,
                     "--profiles", prof, "--out-dir", os.path.join(root, "reports")], sensor, sysplat, state)
                self.assertEqual(rc, 0)

                mi = {"total": 16 * (1 << 30), "available": 8 * (1 << 30),
                      "swap_total": None, "swap_used": None, "source": "simulated", "missing": []}
                with mock.patch.object(osport, "memory_info", return_value=mi):
                    rc, out, err = self._run_cli(["start", "--state-dir", state], sensor, sysplat, state)
                self.assertEqual(rc, 0, err)
                self.assertIn("16.0 GiB total", out)
                self.assertIn("What this OS supports", out)
                self.assertIn("Linux:", out)
                self.assertIn("Windows:", out)
                self.assertIn("macOS:", out)

                setting_dir = os.path.join(state, pp.SETTING_DIR)
                prior_text = "# prior\nLLAMA_MOE_CACHE_DIRECT_IO=0\n"
                os.makedirs(setting_dir)
                with open(os.path.join(setting_dir, pp.SETTING_NAME), "x", encoding="utf-8") as f:
                    f.write(prior_text)

                declined = FakeConsole(answers=("n\n",))
                rc, _, _ = self._run_cli(
                    ["apply", "--adapter-config", conf, "--backend", "http://127.0.0.1:9",
                     "--log-source", "file:" + log], sensor, sysplat, state, console=declined)
                self.assertEqual(rc, ap.EXIT_DECLINED)
                self.assertEqual(ap.read_text(os.path.join(setting_dir, pp.SETTING_NAME)), prior_text)

                engine_on = {"on": False}
                approved = FakeConsole(answers=("y\n",),
                                       on_wait=lambda: engine_on.update(on=True))
                rc, _, err = self._run_cli(
                    ["apply", "--adapter-config", conf, "--backend", "http://127.0.0.1:9",
                     "--log-source", "file:" + log], sensor, sysplat, state,
                    console=approved, engine_on=engine_on)
                self.assertEqual(rc, ap.EXIT_OK, err)
                self.assertIn("LLAMA_MOE_CACHE_DIRECT_IO=1", ap.read_text(os.path.join(setting_dir, pp.SETTING_NAME)))
                with mock.patch.dict(os.environ, {"SAINT_STATE_DIR": state}):
                    rec = ap.rollback_records()[-1]
                self.assertEqual(rec["platform"], name)
                self.assertIn("verified", rec["_events"])

                engine_on["on"] = False
                rb_console = FakeConsole(answers=("y\n",))
                rc, _, err = self._run_cli(
                    ["rollback", "--adapter-config", conf, "--backend", "http://127.0.0.1:9",
                     "--log-source", "file:" + log], sensor, sysplat, state, console=rb_console)
                self.assertEqual(rc, ap.EXIT_OK, err)
                self.assertEqual(ap.read_text(os.path.join(setting_dir, pp.SETTING_NAME)), prior_text)
                kept = sorted(os.listdir(setting_dir))
                self.assertTrue(any(n.startswith(pp.SETTING_NAME + ".replaced-") for n in kept))
                self.assertTrue(any(n.startswith(pp.SETTING_NAME + ".rolled-back-") for n in kept))

                engine_on["on"] = False
                mismatch_console = FakeConsole(
                    answers=("y\n",), on_wait=lambda: engine_on.update(on=True))
                rc, _, err = self._run_cli(
                    ["apply", "--adapter-config", conf, "--backend", "http://127.0.0.1:9",
                     "--log-source", "file:" + log], sensor, sysplat, state,
                    console=mismatch_console, engine_on=engine_on,
                    hashes=["a" * 64, "a" * 64, "b" * 64, "b" * 64, "a" * 64])
                self.assertEqual(rc, ap.EXIT_FAILED)
                self.assertEqual(ap.read_text(os.path.join(setting_dir, pp.SETTING_NAME)), prior_text)
                with mock.patch.dict(os.environ, {"SAINT_STATE_DIR": state}):
                    self.assertIn("rolled_back", [e["event"] for e in ap.read_log()])


if __name__ == "__main__":
    unittest.main()
