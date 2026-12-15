"""P31 tests: the Basalt engine adapter (verified CLI, support matrix,
pack registry, checksums, build detection, the capped launch plan)."""
import hashlib
import os
import tempfile
import unittest

from saint_observer.engines import basalt

MOUNTS_DISK = "/dev/nvme0n1p2 / ext4 rw,relatime 0 0\n"
MOUNTS_TMP = MOUNTS_DISK + "tmpfs /tmp tmpfs rw,relatime 0 0\n"


class TestBuildArgv(unittest.TestCase):
    def test_verified_serve_cli(self):
        argv = basalt.build_argv("/models/m.basalt", port=18283,
                                 python="/venv/bin/python")
        self.assertEqual(argv[:3], ["basalt", "serve", "/models/m.basalt"])
        self.assertEqual(argv[3:5], ["--python", "/venv/bin/python"])
        self.assertEqual(argv[argv.index("--kv") + 1], "int8")
        self.assertEqual(argv[argv.index("--max-context") + 1], "8192")
        self.assertEqual(argv[argv.index("--ple-io") + 1], "direct")
        self.assertEqual(argv[argv.index("--vram-reserve-mib") + 1], "256")
        self.assertEqual(argv[argv.index("--ram-reserve-mib") + 1], "1024")
        self.assertEqual(argv[argv.index("--host") + 1], "127.0.0.1")
        self.assertEqual(argv[argv.index("--port") + 1], "18283")

    def test_no_python_flag_when_not_given(self):
        argv = basalt.build_argv("/models/m.basalt")
        self.assertNotIn("--python", argv)
        self.assertEqual(argv[2], "/models/m.basalt")

    def test_build_dir_binary(self):
        argv = basalt.build_argv("/models/m.basalt",
                                 binary="/build/bin/basalt")
        self.assertEqual(argv[0], "/build/bin/basalt")


class TestSupports(unittest.TestCase):
    PACK = {"format": "basalt", "file_name": "Qwen4-35B-A3B-NVFP4.basalt"}

    def test_blackwell_linux_yes(self):
        verdict, _ = basalt.supports(self.PACK, {"compute_cap": "12.0",
                                                 "platform": "linux"})
        self.assertEqual(verdict, "yes")

    def test_gguf_is_no(self):
        verdict, reason = basalt.supports({"format": "gguf"},
                                          {"compute_cap": "12.0",
                                           "platform": "linux"})
        self.assertEqual(verdict, "no")
        self.assertIn(".basalt", reason)

    def test_older_gpu_is_no(self):
        verdict, _ = basalt.supports(self.PACK, {"compute_cap": "8.9",
                                                 "platform": "linux"})
        self.assertEqual(verdict, "no")

    def test_unknown_cc_is_unknown(self):
        verdict, _ = basalt.supports(self.PACK, {"compute_cap": None,
                                                 "platform": "linux"})
        self.assertEqual(verdict, "unknown")

    def test_non_linux_is_no(self):
        verdict, _ = basalt.supports(self.PACK, {"compute_cap": "12.0",
                                                 "platform": "win32"})
        self.assertEqual(verdict, "no")


class TestPackRegistry(unittest.TestCase):
    def test_three_packs_all_change_output(self):
        self.assertEqual(len(basalt.PACKS), 3)
        for pack in basalt.PACKS:
            self.assertEqual(pack["label"], "changes output")
            self.assertTrue(pack["sha256"])
            self.assertTrue(pack["hf_repo"])
            self.assertGreater(pack["top1_pct"], 0)

    def test_pack_for_file(self):
        pack = basalt.pack_for_file("/x/Qwen4-35B-A3B-NVFP4.basalt")
        self.assertIsNotNone(pack)
        self.assertEqual(pack["id"], "qwen4-35b-a3b-nvfp4")
        self.assertEqual(pack["size_bytes"], 34384266513)
        self.assertIsNone(basalt.pack_for_file("/x/other.basalt"))

    def test_registry_checksums_match_the_brief(self):
        by_id = {p["id"]: p for p in basalt.PACKS}
        self.assertEqual(
            by_id["qwen4-35b-a3b-nvfp4"]["sha256"],
            "09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0")
        self.assertEqual(
            by_id["qwen4-35b-a3b-stq-3.0"]["sha256"],
            "68764eee99973f03d2e5a1a52f89d29207b8abf6f7c2b84c7f9f8319d48b8703")
        self.assertEqual(
            by_id["qwen4-35b-a3b-stq-2.75"]["sha256"],
            "67dd7dce59991038cd34e52a46a12ef51cebe9f1c5863a7328b127237de2518b")


class TestSha256(unittest.TestCase):
    def test_sha256_file_streaming(self):
        d = tempfile.mkdtemp()
        path = os.path.join(d, "blob.bin")
        payload = b"saint-p31" * 10000
        with open(path, "wb") as f:
            f.write(payload)
        self.assertEqual(basalt.sha256_file(path, chunk_size=1024),
                         hashlib.sha256(payload).hexdigest())

    def test_verify_pack_match_mismatch_unknown(self):
        d = tempfile.mkdtemp()
        path = os.path.join(d, "Qwen4-35B-A3B-NVFP4.basalt")
        with open(path, "wb") as f:
            f.write(b"not the real pack")
        expected = basalt.PACKS[0]["sha256"]
        ok = basalt.verify_pack(path, hash_fn=lambda p: expected)
        self.assertEqual(ok["status"], "match")
        bad = basalt.verify_pack(path)  # real hash of the fake content
        self.assertEqual(bad["status"], "mismatch")
        unknown = basalt.verify_pack(os.path.join(d, "random.basalt"))
        self.assertEqual(unknown["status"], "unknown pack")

    def test_verify_pack_unreadable(self):
        d = tempfile.mkdtemp()
        path = os.path.join(d, "Qwen4-35B-A3B-NVFP4.basalt")
        out = basalt.verify_pack(path)  # file does not exist
        self.assertEqual(out["status"], "unreadable")


class TestFindBuildsAndDetect(unittest.TestCase):
    def test_find_builds_direct_and_child(self):
        root = tempfile.mkdtemp()
        direct = os.path.join(root, "bin")
        os.makedirs(direct)
        with open(os.path.join(direct, "basalt"), "w") as f:
            f.write("#!/bin/sh\n")
        child_bin = os.path.join(root, "basalt-build", "bin")
        os.makedirs(child_bin)
        with open(os.path.join(child_bin, "basalt"), "w") as f:
            f.write("#!/bin/sh\n")
        found = basalt.find_builds([root, "/definitely-not-here-p31"])
        self.assertEqual(len(found), 2)
        self.assertIn(root, found)
        self.assertIn(os.path.join(root, "basalt-build"), found)

    def test_detect_finds_build_dir(self):
        root = tempfile.mkdtemp()
        os.makedirs(os.path.join(root, "bin"))
        with open(os.path.join(root, "bin", "basalt"), "w") as f:
            f.write("#!/bin/sh\n")
        status = basalt.detect(which=lambda name: None,
                               find_spec=lambda name: None,
                               search_dirs=[root])
        self.assertTrue(status["installed"])
        self.assertEqual(status["source"], "binary")
        self.assertIsNone(status["install_hint"])

    def test_detect_nothing_found(self):
        status = basalt.detect(which=lambda name: None,
                               find_spec=lambda name: None,
                               search_dirs=["/definitely-not-here-p31"])
        self.assertFalse(status["installed"])
        self.assertIsNotNone(status["install_hint"])


class TestLaunchPlan(unittest.TestCase):
    def test_cap_and_log_and_approval(self):
        plan = basalt.launch_plan("/models/m.basalt", port=18283,
                                  log_dir="/var/log/saint-p31",
                                  mounts_text=MOUNTS_DISK,
                                  total_ram_mib=15078)
        argv = plan["argv"]
        self.assertEqual(argv[:3], ["systemd-run", "--user", "--scope"])
        # 15078 MiB (14.72 GiB) minus the 1.5 GiB desktop reserve,
        # rounded down: 13 GiB (the Dec 14 verified size)
        self.assertIn("MemoryMax=13G", argv)
        self.assertIn("ManagedOOMMemoryPressure=kill", argv)
        self.assertIn("ManagedOOMSwap=kill", argv)
        self.assertNotIn("MemoryHigh", " ".join(argv))
        idx = argv.index("serve")
        self.assertEqual(argv[idx + 1], "/models/m.basalt")
        self.assertTrue(plan["stdout_log"].startswith("/var/log/saint-p31"))
        self.assertIn("approval", plan["approval"])
        self.assertEqual(plan["label"], "changes output")
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["cap_gib"], 13)
        self.assertIn("13 GiB memory cap", plan["cap"])

    def test_ram_backed_log_dir_refused(self):
        with self.assertRaises(ValueError):
            basalt.launch_plan("/models/m.basalt", log_dir="/tmp/p31-x",
                               mounts_text=MOUNTS_TMP)

    def test_log_dir_required(self):
        with self.assertRaises(ValueError):
            basalt.launch_plan("/models/m.basalt",
                               mounts_text=MOUNTS_DISK)

    def test_checksum_mismatch_refuses(self):
        d = tempfile.mkdtemp()
        path = os.path.join(d, "Qwen4-35B-A3B-NVFP4.basalt")
        with open(path, "wb") as f:
            f.write(b"not the real pack")
        plan = basalt.launch_plan(path, log_dir=d, verify=True,
                                  mounts_text=MOUNTS_DISK)
        self.assertFalse(plan["ok"])
        self.assertEqual(plan["checksum"]["status"], "mismatch")

    def test_checksum_match_ok(self):
        d = tempfile.mkdtemp()
        path = os.path.join(d, "Qwen4-35B-A3B-NVFP4.basalt")
        with open(path, "wb") as f:
            f.write(b"fake content")
        expected = basalt.PACKS[0]["sha256"]
        plan = basalt.launch_plan(path, log_dir=d, verify=True,
                                  hash_fn=lambda p: expected,
                                  mounts_text=MOUNTS_DISK)
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["checksum"]["status"], "match")


if __name__ == "__main__":
    unittest.main()
