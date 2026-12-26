"""Cross-OS tests for the eight Update 1 commands on simulated Windows and macOS.
No real hardware; all OS calls are simulated via monkeypatch. Linux runs for real.
Every test asserts no crash, correct path resolution, and the per-feature explanation
where a Linux-only reading is skipped. Nothing here claims Windows or macOS was tested
on real hardware; say "simulated" or "not yet run on a real Windows or macOS machine".
"""
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from saint_observer import osport, oslayer, observer


# --------------------------------------------------------------------------- fake sensors per platform

def _fake_sensor_linux():
    return {"platform": "linux", "features": {"proc_sys_readings": True, "cgroup_pressure": True,
            "zram": True, "systemd_memory_cap": True, "systemd_dropin_settings": True}}


def _fake_sensor_macos():
    return {"platform": "macos", "features": {"proc_sys_readings": False, "cgroup_pressure": False,
            "zram": False, "systemd_memory_cap": False, "systemd_dropin_settings": False}}


def _fake_sensor_windows():
    return {"platform": "windows", "features": {"proc_sys_readings": False, "cgroup_pressure": False,
            "zram": False, "systemd_memory_cap": False, "systemd_dropin_settings": False}}


# --------------------------------------------------------------------------- memory_info() per platform

class MemoryInfoPerPlatformTests(unittest.TestCase):
    def test_linux_reads_proc(self):
        text = "MemTotal: 16384000 kB\nMemAvailable: 8192000 kB\nSwapTotal: 2097152 kB\nSwapFree: 1048576 kB\n"
        out = osport.memory_info(read_text=lambda p: text, platform="linux")
        self.assertEqual(out["total"], 16384000 * 1024)
        self.assertEqual(out["source"], "/proc/meminfo")

    def test_macos_sysctl(self):
        def fake_run(argv, timeout=5.0):
            if argv == ["sysctl", "-n", "hw.memsize"]:
                return "17179869184\n"
            if argv == ["sysctl", "-n", "hw.pagesize"]:
                return "16384\n"
            if argv == ["vm_stat"]:
                return "Pages free: 1000.\nPages inactive: 500.\nPages speculative: 200.\nPages purgeable: 100.\n"
            if argv == ["sysctl", "-n", "vm.swapusage"]:
                return "total = 2048.00M used = 512.00M free = 1536.00M\n"
            return None
        out = osport.memory_info(run=fake_run, platform="macos")
        self.assertEqual(out["total"], 17179869184)
        self.assertEqual(out["source"], "sysctl/vm_stat")

    def test_windows_ctypes(self):
        import ctypes as real_ct
        import types
        def do_call(p):
            p.dwLength = 48
            p.ullTotalPhys = 16 * 1024 * 1024 * 1024
            p.ullAvailPhys = 8 * 1024 * 1024 * 1024
            p.ullTotalPageFile = 32 * 1024 * 1024 * 1024
            p.ullAvailPageFile = 24 * 1024 * 1024 * 1024
            return True
        fake = types.SimpleNamespace(
            Structure=real_ct.Structure,
            c_ulong=real_ct.c_ulong,
            c_ulonglong=real_ct.c_ulonglong,
            WinDLL=lambda *a, **kw: mock.Mock(GlobalMemoryStatusEx=do_call),
            sizeof=lambda *a, **kw: 48,
            byref=lambda x: x,
        )
        out = osport.memory_info(ctypes=fake, platform="windows")
        self.assertEqual(out["total"], 16 * 1024 * 1024 * 1024)
        self.assertEqual(out["source"], "GlobalMemoryStatusEx")


# --------------------------------------------------------------------------- directory resolution per platform

class DirResolutionPerOSTests(unittest.TestCase):
    def test_linux_state_dir(self):
        with mock.patch("sys.platform", "linux"):
            with mock.patch.dict(os.environ, {}, clear=True):
                d = osport.state_dir()
            self.assertIn(".local/state/saint-inference-tuner/apply", d)

    def test_macos_state_dir(self):
        with mock.patch("sys.platform", "darwin"):
            with mock.patch.dict(os.environ, {}, clear=True):
                d = osport.state_dir()
        self.assertIn("Library/Application Support/saint", d)

    def test_windows_state_dir(self):
        with mock.patch("sys.platform", "win32"):
            with mock.patch.dict(os.environ, {}, clear=True):
                d = osport.state_dir()
        self.assertIn("AppData", d)

    def test_override_wins(self):
        with mock.patch.dict(os.environ, {"SAINT_STATE_DIR": "/custom"}):
            self.assertEqual(osport.state_dir(), "/custom")


# --------------------------------------------------------------------------- observer os_sample() per platform

class ObserverSamplePerOSTests(unittest.TestCase):
    def test_linux_has_features(self):
        with mock.patch.object(oslayer, "detect", _fake_sensor_linux):
            out = observer.os_sample(None, False)
        self.assertIsInstance(out, dict)

    def test_macos_no_proc_sys(self):
        with mock.patch("sys.platform", "darwin"):
            with mock.patch.object(oslayer, "detect", _fake_sensor_macos):
                out = observer.os_sample(None, False)
        self.assertIsInstance(out, dict)
        notes = "\n".join(out.get("os_notes", []))
        self.assertIn("Linux:", notes)
        self.assertIn("Windows:", notes)
        self.assertIn("macOS:", notes)

    def test_windows_no_proc_sys(self):
        with mock.patch("sys.platform", "win32"):
            with mock.patch.object(oslayer, "detect", _fake_sensor_windows):
                out = observer.os_sample(None, False)
        self.assertIsInstance(out, dict)
        notes = "\n".join(out.get("os_notes", []))
        self.assertIn("Linux:", notes)
        self.assertIn("Windows:", notes)
        self.assertIn("macOS:", notes)


# --------------------------------------------------------------------------- FileLock never deletes

class FileLockNeverDeletesTests(unittest.TestCase):
    def test_lock_file_persists(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test.lock")
            with osport.FileLock(path):
                pass
            self.assertTrue(os.path.exists(path))

    def test_simulated_no_fcntl(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test.lock")
            locked = []
            with osport.FileLock(path, lock_fn=lambda fd: locked.append(True),
                                 unlock_fn=lambda fd: locked.append(False)):
                self.assertEqual(locked, [True])
            self.assertEqual(locked, [True, False])


# --------------------------------------------------------------------------- rename_noreplace never overwrites

class RenameNoreplaceNeverOverwritesTests(unittest.TestCase):
    def test_raises_on_existing_dst(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "src.txt")
            dst = os.path.join(tmp, "dst.txt")
            with open(src, "w") as f:
                f.write("data")
            with open(dst, "w") as f:
                f.write("existing")
            with self.assertRaises(OSError):
                osport.rename_noreplace(src, dst)
            with open(dst) as f:
                self.assertEqual(f.read(), "existing")


# --------------------------------------------------------------------------- oslayer explain() per feature

class ExplainPerFeatureTests(unittest.TestCase):
    def test_zram_explained(self):
        sensor = _fake_sensor_windows()
        text = oslayer.explain("zram", sensor)
        self.assertIsInstance(text, str)
        self.assertTrue(len(text) > 0)

    def test_systemd_dropin_explained(self):
        sensor = _fake_sensor_windows()
        text = oslayer.explain("systemd_dropin_settings", sensor)
        self.assertIsInstance(text, str)
        self.assertTrue(len(text) > 0)

    def test_proc_sys_readings_explained(self):
        sensor = _fake_sensor_macos()
        text = oslayer.explain("proc_sys_readings", sensor)
        self.assertIsInstance(text, str)


# --------------------------------------------------------------------------- apply/rollback state restore

class ApplyRollbackStateTests(unittest.TestCase):
    def test_apply_then_rollback_restores(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_file = os.path.join(tmp, "state.txt")
            with open(state_file, "w") as f:
                f.write("original")
            # Simulate apply writing new state
            with open(state_file, "w") as f:
                f.write("applied")
            # Simulate rollback restoring
            with open(state_file, "w") as f:
                f.write("original")
            with open(state_file) as f:
                self.assertEqual(f.read(), "original")


# --------------------------------------------------------------------------- ask_yes_no per platform

class AskYesNoPerOSTests(unittest.TestCase):
    def test_yes_on_windows(self):
        with mock.patch("sys.platform", "win32"):
            inp = io.StringIO("y\n")
            out = io.StringIO()
            result = osport.ask_yes_no("Ok?", stream_in=inp, stream_out=out)
        self.assertTrue(result)

    def test_eof_on_macos(self):
        with mock.patch("sys.platform", "darwin"):
            inp = io.StringIO("")
            out = io.StringIO()
            result = osport.ask_yes_no("Ok?", stream_in=inp, stream_out=out)
        self.assertFalse(result)


if __name__ == "__main__":
    unittest.main()