"""CUDA runtime mismatch check: parsing, bundling, and status logic."""
import io
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from saint_observer import cuda_runtime, cuda_runtime_cli

FAKE_ENGINE = "/tmp/fake-engine/llama-server"
FAKE_BACKEND = "/tmp/fake-engine/libggml-cuda.so"

LIST_DEVICES = (
    "Available devices:\n"
    "CUDA0: NVIDIA GeForce RTX 5060 Ti (15901 MiB, 1111 MiB free)\n"
    "CUDA1: NVIDIA RTX A6000 (24000 MiB, 800 MiB free)\n"
)

LDD_TEXT = (
    "linux-vdso.so.1 (0x00007f27c773a000)\n"
    "libggml-base.so.1 => /home/jin/llama.cpp/opt/llama-b12977/libggml-base.so.1\n"
    "libcudart.so.12 => not found\n"
    "libcuda.so.1 => /usr/lib/libcuda.so.1\n"
)


def fake_runner(device_output, ldd_output=None, devices_with_lib=True,
               driver_output="620.85.02"):
    def runner(argv, env=None, timeout=60):
        if argv and argv[0] == "ldd":
            if ldd_output is not None:
                return 0, ldd_output
            return 0, LDD_TEXT
        if argv and argv[0] == "nvidia-smi":
            return 0, driver_output
        if argv and argv[0] == FAKE_ENGINE:
            env_lib = (env or {}).get("LD_LIBRARY_PATH")
            if env_lib and devices_with_lib:
                return 0, LIST_DEVICES
            return 0, device_output
        return 0, ""
    return runner


class Parsing(unittest.TestCase):
    def test_parse_devices(self):
        devs = cuda_runtime.parse_devices(LIST_DEVICES)
        self.assertEqual(len(devs), 2)
        self.assertEqual(devs[0]["id"], "CUDA0")
        self.assertEqual(devs[0]["total_mib"], 15901)
        self.assertEqual(devs[0]["free_mib"], 1111)

    def test_parse_devices_none(self):
        self.assertEqual(cuda_runtime.parse_devices("Available devices:\n(none)\n"), [])

    def test_cudart_from_ldd_not_found(self):
        parsed = cuda_runtime.cudart_from_ldd(LDD_TEXT)
        self.assertEqual(parsed["soname"], "libcudart.so.12")
        self.assertIsNone(parsed["path"])

    def test_cudart_from_ldd_found(self):
        text = "libcudart.so.12 => /lib/libcudart.so.12\n"
        parsed = cuda_runtime.cudart_from_ldd(text)
        self.assertEqual(parsed["path"], "/lib/libcudart.so.12")

    def test_runtime_version(self):
        self.assertEqual(cuda_runtime.runtime_version("/x/libcudart.so.12"), "12")
        self.assertEqual(cuda_runtime.runtime_version("/x/libcudart.so.13.0"), "13.0")
        self.assertIsNone(cuda_runtime.runtime_version("/x/other.so"))
        self.assertIsNone(cuda_runtime.runtime_version(None))

    def test_bundled_cudart_nonexistent_dir(self):
        self.assertEqual(cuda_runtime.bundled_cudart("/tmp/no-such-dir"), [])

    def test_find_bundled_dirs_auto_detection(self):
        import tempfile
        root = tempfile.mkdtemp(prefix="cuda-bundled-dirs-",
                                dir=os.environ.get("TMPDIR"))
        opt = os.path.join(root, "opt")
        engine_dir = os.path.join(opt, "cuda-stub")
        os.makedirs(engine_dir)
        with open(os.path.join(engine_dir, "libcudart.so.12"), "x",
                  encoding="utf-8") as f:
            f.write("fake libcudart stub\n")
        other_dir = os.path.join(opt, "cuda-other")
        os.makedirs(other_dir)
        with open(os.path.join(other_dir, "libcudart.so.12"), "x",
                  encoding="utf-8") as f:
            f.write("fake libcudart stub\n")
        engine = os.path.join(engine_dir, "llama-server")
        with open(engine, "x", encoding="utf-8") as f:
            f.write("fake engine stub\n")
        dirs = cuda_runtime.find_bundled_dirs(engine)
        self.assertIn(engine_dir, dirs)
        self.assertIn(other_dir, dirs)
        self.assertEqual(dirs.count(engine_dir), 1)
        dirs_explicit = cuda_runtime.find_bundled_dirs(engine, engine_dir)
        self.assertEqual(dirs_explicit[0], engine_dir)
        self.assertEqual(dirs_explicit.count(engine_dir), 1)


class CheckStatus(unittest.TestCase):
    def test_ok_when_engine_lists_devices(self):
        result = cuda_runtime.check(
            FAKE_ENGINE, alt_lib_dirs=[],
            runner=fake_runner(LIST_DEVICES), env={},
        )
        self.assertEqual(result["status"], "ok")
        self.assertEqual(len(result["devices"]), 2)

    def test_mismatch_with_fallback(self):
        monkey = cuda_runtime.bundled_cudart
        try:
            cuda_runtime.bundled_cudart = lambda dir_path: [
                {"file": "libcudart.so.12",
                 "path": dir_path + "/libcudart.so.12",
                 "version": "12"}
            ]
            result = cuda_runtime.check(
                FAKE_ENGINE, alt_lib_dirs=["/tmp/fake-bundled"],
                runner=fake_runner("Available devices:\n(none)\n"), env={},
            )
        finally:
            cuda_runtime.bundled_cudart = monkey
        self.assertEqual(result["status"], "mismatch")
        self.assertEqual(result["fallback"]["lib_dir"], "/tmp/fake-bundled")
        self.assertEqual(result["fallback"]["runtime_version"], "12")
        self.assertEqual(len(result["fallback"]["devices"]), 2)

    def test_no_gpu_when_no_bundled_dir(self):
        result = cuda_runtime.check(
            FAKE_ENGINE, alt_lib_dirs=[],
            runner=fake_runner("Available devices:\n(none)\n"), env={},
        )
        self.assertEqual(result["status"], "no_gpu")

    def test_unknown_for_missing_engine(self):
        result = cuda_runtime.check(
            "", alt_lib_dirs=[], runner=fake_runner(""), env={},
        )
        self.assertEqual(result["status"], "unknown")


class RenderText(unittest.TestCase):
    def test_ok_render(self):
        result = {"status": "ok", "engine": "fake",
                  "devices": [{"id": "CUDA0", "name": "Fake GPU",
                               "total_mib": 16, "free_mib": 1}],
                  "system_cudart": None, "driver_version": "620.85.02",
                  "bundled": [], "fallback": None}
        text = cuda_runtime_cli.render_text(result)
        self.assertIn("the engine lists 1 CUDA device", text)
        self.assertIn("No runtime mismatch", text)

    def test_mismatch_render(self):
        result = {"status": "mismatch", "engine": "fake",
                  "system_runtime_version": "12",
                  "fallback": {"lib_dir": "/tmp/bundled",
                               "runtime_version": "12",
                               "devices": [{"id": "CUDA0", "name": "Fake",
                                              "total_mib": 16, "free_mib": 1}]},
                  "system_cudart": {"soname": "libcudart.so.12", "path": None},
                  "driver_version": "620.85.02", "bundled": []}
        text = cuda_runtime_cli.render_text(result)
        self.assertIn("does not see any CUDA device", text)
        self.assertIn("LD_LIBRARY_PATH", text)
        self.assertIn("bundled CUDA runtime directory", text)

    def test_no_gpu_render(self):
        result = {"status": "no_gpu", "engine": "fake", "devices": [],
                  "system_cudart": None, "driver_version": None,
                  "bundled": [], "fallback": None}
        text = cuda_runtime_cli.render_text(result)
        self.assertIn("does not list any CUDA device", text)


class CmdPath(unittest.TestCase):
    def test_missing_engine_rc2(self):
        args = types.SimpleNamespace(engine=None, bundled=None, technical=False)
        out = io.StringIO()
        err = io.StringIO()
        rc = cuda_runtime_cli.cmd_cuda_runtime_check(args, sensor=self._linux(),
                                                     out=out, err=err)
        self.assertEqual(rc, 2)

    def test_missing_file_rc2(self):
        args = types.SimpleNamespace(engine="/tmp/missing/llama-server",
                                     bundled=None, technical=False)
        out = io.StringIO()
        err = io.StringIO()
        rc = cuda_runtime_cli.cmd_cuda_runtime_check(args, sensor=self._linux(),
                                                     out=out, err=err)
        self.assertEqual(rc, 2)

    def test_unknown_os_withheld(self):
        args = types.SimpleNamespace(engine=__file__,
                                     bundled=None, technical=False)
        out = io.StringIO()
        err = io.StringIO()
        rc = cuda_runtime_cli.cmd_cuda_runtime_check(args,
                                                     sensor={"os": "unknown",
                                                              "features": {}},
                                                     out=out, err=err)
        self.assertEqual(rc, 0)
        self.assertIn("Saint could not confirm support on this machine",
                      out.getvalue())

    def _linux(self):
        return {"os": "linux", "features": {"linux": True}}


if __name__ == "__main__":
    unittest.main()
