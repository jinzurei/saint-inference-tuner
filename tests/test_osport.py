"""Unit tests for osport.py: memory_info(), state/config/log dirs, FileLock, atomic writes,
rename_noreplace, and ask_yes_no. All OS calls are simulated (no real Windows or macOS machine);
Linux paths run for real. Nothing here claims Windows or macOS was tested on real hardware."""
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from saint_observer import osport


# --------------------------------------------------------------------------- memory_info()

class MemoryInfoLinuxTests(unittest.TestCase):
    def test_reads_proc_meminfo(self):
        text = (
            "MemTotal:       16384000 kB\n"
            "MemAvailable:    8192000 kB\n"
            "SwapTotal:       2097152 kB\n"
            "SwapFree:        1048576 kB\n"
        )
        out = osport.memory_info(read_text=lambda p: text, platform="linux")
        self.assertEqual(out["total"], 16384000 * 1024)
        self.assertEqual(out["available"], 8192000 * 1024)
        self.assertEqual(out["swap_total"], 2097152 * 1024)
        self.assertEqual(out["swap_used"], (2097152 - 1048576) * 1024)
        self.assertEqual(out["source"], "/proc/meminfo")
        self.assertEqual(out["missing"], [])

    def test_partial_file_marks_missing(self):
        out = osport.memory_info(read_text=lambda p: "MemTotal:  1000 kB\n", platform="linux")
        self.assertEqual(out["total"], 1000 * 1024)
        self.assertIsNone(out["available"])
        self.assertIn("available", out["missing"])
        self.assertIn("swap_total", out["missing"])

    def test_file_not_found_is_handled(self):
        out = osport.memory_info(read_text=lambda p: None, platform="linux")
        self.assertIsNone(out["total"])
        self.assertTrue(out["missing"])


class MemoryInfoMacOSTests(unittest.TestCase):
    def test_sysctl_and_vm_stat(self):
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
        self.assertIsNotNone(out["available"])
        self.assertEqual(out["source"], "sysctl/vm_stat")

    def test_sysctl_missing_marks_missing(self):
        out = osport.memory_info(run=lambda argv, timeout=5.0: None, platform="macos")
        self.assertIsNone(out["total"])
        self.assertTrue(out["missing"])


class MemoryInfoWindowsTests(unittest.TestCase):
    def test_ctypes_injected(self):
        import ctypes as real_ct
        import types

        def do_call(p):
            # p is a byref'd pointer; we cannot sizeof it, just set fields
            p.dwLength = 48  # typical size
            p.ullTotalPhys = 16 * 1024 * 1024 * 1024  # 16GB RAM
            p.ullAvailPhys = 8 * 1024 * 1024 * 1024   # 8GB available
            p.ullTotalPageFile = 24 * 1024 * 1024 * 1024  # 24GB commit limit
            p.ullAvailPageFile = 4 * 1024 * 1024 * 1024   # 4GB available commit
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
        self.assertEqual(out["available"], 8 * 1024 * 1024 * 1024)
        self.assertEqual(out["swap_total"], 8 * 1024 * 1024 * 1024)  # 24GB - 16GB
        self.assertEqual(out["swap_used"], 12 * 1024 * 1024 * 1024)  # 8GB - (4GB - 8GB) = 12GB
        self.assertEqual(out["source"], "GlobalMemoryStatusEx")
        self.assertEqual(out["missing"], [])

    def test_ctypes_missing_marks_missing(self):
        import ctypes as real_ct
        import types
        fake = types.SimpleNamespace(
            Structure=real_ct.Structure,
            c_ulong=real_ct.c_ulong,
            c_ulonglong=real_ct.c_ulonglong,
            WinDLL=lambda *a, **kw: (_ for _ in ()).throw(OSError("no kernel32")),
        )
        out = osport.memory_info(ctypes=fake, platform="windows")
        self.assertIsNone(out["total"])
        self.assertTrue(out["missing"])


class MemoryInfoUnsupportedPlatformTests(unittest.TestCase):
    def test_unknown_platform(self):
        out = osport.memory_info(platform="freebsd")
        self.assertIsNone(out["total"])
        self.assertEqual(out["missing"], ["total", "available", "swap_total", "swap_used"])


# --------------------------------------------------------------------------- directory resolution

class DirectoryResolutionTests(unittest.TestCase):
    def test_linux_xdg_default(self):
        with mock.patch("sys.platform", "linux"):
            with mock.patch.dict(os.environ, {}, clear=True):
                d = osport.state_dir()
            self.assertIn(".local/state/saint-inference-tuner/apply", d)

    def test_macos_app_support(self):
        with mock.patch("sys.platform", "darwin"):
            with mock.patch.dict(os.environ, {}, clear=True):
                d = osport.state_dir()
        self.assertIn("Library/Application Support/saint", d)

    def test_windows_appdata(self):
        with mock.patch("sys.platform", "win32"):
            with mock.patch.dict(os.environ, {}, clear=True):
                d = osport.state_dir()
        self.assertIn("AppData", d)

    def test_saint_state_dir_override_wins(self):
        with mock.patch.dict(os.environ, {"SAINT_STATE_DIR": "/custom/state"}):
            self.assertEqual(osport.state_dir(), "/custom/state")

    def test_config_dir_linux(self):
        with mock.patch("sys.platform", "linux"):
            with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": "/home/jin/.config"}, clear=True):
                d = osport.config_dir()
            self.assertIn("/home/jin/.config/saint", d)

    def test_config_dir_macos(self):
        with mock.patch("sys.platform", "darwin"):
            with mock.patch.dict(os.environ, {}, clear=True):
                d = osport.config_dir()
        self.assertIn("Library/Application Support/saint", d)

    def test_log_dir_linux(self):
        with mock.patch("sys.platform", "linux"):
            with mock.patch.dict(os.environ, {"XDG_STATE_HOME": "/home/jin/.local/state"}, clear=True):
                d = osport.log_dir()
            self.assertIn("saint-inference-tuner/logs", d)

    def test_log_dir_override(self):
        with mock.patch.dict(os.environ, {"SAINT_LOG_DIR": "/var/log/saint"}):
            self.assertEqual(osport.log_dir(), "/var/log/saint")


# --------------------------------------------------------------------------- FileLock

class FileLockTests(unittest.TestCase):
    def test_lock_and_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test.lock")
            with osport.FileLock(path):
                self.assertTrue(os.path.exists(path))
            # After release, the lock file still exists (never deleted per Jin's rules)
            self.assertTrue(os.path.exists(path))

    def test_lock_file_not_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test.lock")
            with osport.FileLock(path, lock_fn=lambda fd: None, unlock_fn=lambda fd: None):
                self.assertEqual(os.path.getsize(path), 0)

    def test_simulated_no_fcntl(self):
        """Simulate a machine without fcntl by injecting lock/unlock callables directly."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test.lock")
            locked = []
            with osport.FileLock(path, lock_fn=lambda fd: locked.append(True),
                                 unlock_fn=lambda fd: locked.append(False)):
                self.assertEqual(locked, [True])
            self.assertEqual(locked, [True, False])

    def test_simulated_windows_msvcrt(self):
        """Simulate Windows msvcrt.locking by injecting the Windows-style callables."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test.lock")
            calls = []
            with osport.FileLock(path, lock_fn=lambda fd: calls.append("lock"),
                                 unlock_fn=lambda fd: calls.append("unlock")):
                self.assertEqual(calls, ["lock"])
            self.assertEqual(calls, ["lock", "unlock"])

    def test_reentrant_different_paths(self):
        """Two locks on different files both succeed (no global lock)."""
        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "lock1")
            p2 = os.path.join(tmp, "lock2")
            with osport.FileLock(p1, lock_fn=lambda fd: None, unlock_fn=lambda fd: None):
                with osport.FileLock(p2, lock_fn=lambda fd: None, unlock_fn=lambda fd: None):
                    pass


# --------------------------------------------------------------------------- atomic writes

class AtomicWriteTests(unittest.TestCase):
    def test_atomic_write_new_creates_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "new.txt")
            osport.atomic_write_new(path, "hello")
            with open(path) as f:
                self.assertEqual(f.read(), "hello")

    def test_atomic_write_new_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "exists.txt")
            with open(path, "w") as f:
                f.write("original")
            with self.assertRaises(OSError):
                osport.atomic_write_new(path, "new content")
            with open(path) as f:
                self.assertEqual(f.read(), "original")

    def test_atomic_replace(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "src.txt")
            dst = os.path.join(tmp, "dst.txt")
            with open(src, "w") as f:
                f.write("data")
            osport.atomic_replace(src, dst)
            with open(dst) as f:
                self.assertEqual(f.read(), "data")
            self.assertFalse(os.path.exists(src))


class RenameNoreplaceTests(unittest.TestCase):
    def test_rename_succeeds_when_dst_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "src.txt")
            dst = os.path.join(tmp, "dst.txt")
            with open(src, "w") as f:
                f.write("data")
            osport.rename_noreplace(src, dst)
            self.assertTrue(os.path.exists(dst))

    def test_rename_raises_when_dst_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "src.txt")
            dst = os.path.join(tmp, "dst.txt")
            with open(src, "w") as f:
                f.write("data")
            with open(dst, "w") as f:
                f.write("existing")
            with self.assertRaises(OSError):
                osport.rename_noreplace(src, dst)
            # The original dst is untouched
            with open(dst) as f:
                self.assertEqual(f.read(), "existing")


# --------------------------------------------------------------------------- ask_yes_no

class AskYesNoTests(unittest.TestCase):
    def test_yes_response(self):
        inp = io.StringIO("y\n")
        out = io.StringIO()
        result = osport.ask_yes_no("Continue?", stream_in=inp, stream_out=out)
        self.assertTrue(result)
        self.assertIn("Continue?", out.getvalue())

    def test_no_response(self):
        inp = io.StringIO("n\n")
        out = io.StringIO()
        result = osport.ask_yes_no("Proceed?", stream_in=inp, stream_out=out)
        self.assertFalse(result)

    def test_eof_returns_false(self):
        inp = io.StringIO("")
        out = io.StringIO()
        result = osport.ask_yes_no("Confirm?", stream_in=inp, stream_out=out)
        self.assertFalse(result)

    def test_yes_case_insensitive(self):
        inp = io.StringIO("YES\n")
        out = io.StringIO()
        result = osport.ask_yes_no("Ok?", stream_in=inp, stream_out=out)
        self.assertTrue(result)


# --------------------------------------------------------------------------- platform_name

class PlatformNameTests(unittest.TestCase):
    def test_returns_string(self):
        self.assertIsInstance(osport.platform_name(), str)

    def test_monkeypatched(self):
        with mock.patch("sys.platform", "win32"):
            self.assertEqual(osport.platform_name(), "windows")
        with mock.patch("sys.platform", "darwin"):
            self.assertEqual(osport.platform_name(), "macos")
        with mock.patch("sys.platform", "linux"):
            self.assertEqual(osport.platform_name(), "linux")


if __name__ == "__main__":
    unittest.main()