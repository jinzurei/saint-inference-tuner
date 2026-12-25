"""P31 tests: extended hardware detection (GPU details, tmpfs RAM, CPU
model and SIMD flags, RAM available) with fake command outputs only."""
import os
import unittest

from saint_observer import silicon_probe as sp
from saint_observer import cpu_topology, find_models

NVIDIA_DETAIL_CSV = (
    "NVIDIA GeForce RTX 5060 Ti, 16311, 00000000:01:00.0, 12.0, 180.00, "
    "180.00, 4, 8\n"
)

CPUINFO = (
    "processor\t: 0\n"
    "model name\t: AMD Ryzen 7 9700X 8-Core Processor\n"
    "flags\t\t: fpu vme avx avx2 avx512f avx512_vnni bmi2\n"
)


class TestArchName(unittest.TestCase):
    def test_blackwell(self):
        self.assertEqual(sp.arch_name("12.0"), "Blackwell")
        self.assertEqual(sp.arch_name("12.1"), "Blackwell")

    def test_other_arches(self):
        self.assertEqual(sp.arch_name("9.0"), "Hopper")
        self.assertEqual(sp.arch_name("10.0"), "Blackwell")

    def test_unknown_and_bad_input(self):
        self.assertIsNone(sp.arch_name(None))
        self.assertIsNone(sp.arch_name(""))
        self.assertIsNone(sp.arch_name("not-a-number"))
        self.assertIsNone(sp.arch_name("6.1"))


class TestParseNvidiaSmiDetails(unittest.TestCase):
    def test_full_row(self):
        rows = sp.parse_nvidia_smi_details(NVIDIA_DETAIL_CSV)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["name"], "NVIDIA GeForce RTX 5060 Ti")
        self.assertEqual(row["memory_mib"], 16311)
        self.assertEqual(row["compute_cap"], "12.0")
        self.assertEqual(row["arch"], "Blackwell")
        self.assertEqual(row["power_limit_w"], 180.0)
        self.assertEqual(row["power_default_limit_w"], 180.0)
        self.assertEqual(row["pcie_gen"], 4)
        self.assertEqual(row["pcie_width"], 8)

    def test_legacy_three_field_row_degrades(self):
        rows = sp.parse_nvidia_smi_details(
            "NVIDIA GeForce RTX 3090, 24576, 00000000:03:00.0\n")
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["memory_mib"], 24576)
        self.assertIsNone(row["compute_cap"])
        self.assertIsNone(row["arch"])
        self.assertIsNone(row["power_limit_w"])
        self.assertIsNone(row["pcie_gen"])

    def test_none_and_empty(self):
        self.assertEqual(sp.parse_nvidia_smi_details(None), [])
        self.assertEqual(sp.parse_nvidia_smi_details("\n"), [])

    def test_detail_line(self):
        line = sp.gpu_detail_line(sp.parse_nvidia_smi_details(
            NVIDIA_DETAIL_CSV)[0])
        self.assertIn("Blackwell", line)
        self.assertIn("compute capability 12.0", line)
        self.assertIn("sm_120", line)
        self.assertIn("180 W", line)
        self.assertIn("PCIe gen 4 x8", line)
        self.assertIn("15.9 GiB VRAM", line)


class TestTmpfs(unittest.TestCase):
    def test_parse_findmnt_targets(self):
        text = "/dev/shm\n/run\n/run/user/1000\n/tmp\n"
        self.assertEqual(sp.parse_findmnt_targets(text),
                         ["/dev/shm", "/run", "/run/user/1000", "/tmp"])
        self.assertEqual(sp.parse_findmnt_targets(None), [])
        self.assertEqual(sp.parse_findmnt_targets(""), [])

    def test_tmpfs_usage_with_fake_statvfs(self):
        class FakeStat:
            def __init__(self, blocks, bfree, frsize=4096):
                self.f_blocks = blocks
                self.f_bfree = bfree
                self.f_frsize = frsize

        def fake_statvfs(path):
            if path == "/tmp":
                return FakeStat(2000, 500)       # 1500 blocks used
            if path == "/run":
                return FakeStat(1000, 1000)      # nothing used
            raise OSError("gone")

        info = sp.tmpfs_usage(["/tmp", "/run", "/missing"],
                              statvfs_fn=fake_statvfs)
        self.assertEqual(info["used_bytes"], 1500 * 4096)
        self.assertEqual(len(info["entries"]), 2)

    def test_tmpfs_probe_without_findmnt(self):
        self.assertIsNone(sp.tmpfs_probe(runner=lambda argv: None))

    def test_explanation_threshold_render(self):
        probe_result = {
            "disks": [], "gpus": [], "notes": [],
            "nvidia_details": [],
            "tmpfs": {"entries": [], "used_bytes": 6 * (1 << 30)},
        }
        lines = sp.render_lines(probe_result, [])
        tmpfs_lines = [l for l in lines if l.startswith("tmpfs:")]
        self.assertEqual(len(tmpfs_lines), 1)
        self.assertIn("6.0 GiB", tmpfs_lines[0])
        self.assertIn("frees on reboot", tmpfs_lines[0])
        # below the threshold nothing is shown
        probe_result["tmpfs"]["used_bytes"] = 100
        lines = sp.render_lines(probe_result, [])
        self.assertEqual([l for l in lines if l.startswith("tmpfs:")], [])


class TestProbeExtended(unittest.TestCase):
    def test_probe_collects_details_and_tmpfs(self):
        def runner(argv):
            text = " ".join(argv)
            if "lsblk" in text:
                return '{"blockdevices": []}'
            if "nvidia-smi" in text:
                if "compute_cap" in text:
                    return NVIDIA_DETAIL_CSV
                return "NVIDIA GeForce RTX 5060 Ti, 16311, 00000000:01:00.0\n"
            if "findmnt" in text:
                return "/definitely-not-here-p31\n"
            return None

        result = sp.probe(sys_root="/definitely-not-here-p31",
                          proc_root="/definitely-not-here-p31",
                          runner=runner, platform="linux")
        self.assertEqual(result["nvidia_details"][0]["compute_cap"], "12.0")
        self.assertEqual(result["gpus"], [])
        self.assertIn("tmpfs", result)

    def test_probe_survives_legacy_driver(self):
        def runner(argv):
            text = " ".join(argv)
            if "nvidia-smi" in text:
                if "compute_cap" in text:
                    return None  # old driver rejects the extended query
                return "NVIDIA GeForce RTX 3090, 24576, 00000000:03:00.0\n"
            if "lsblk" in text:
                return '{"blockdevices": []}'
            if "findmnt" in text:
                return None
            return None

        result = sp.probe(sys_root="/definitely-not-here-p31",
                          proc_root="/definitely-not-here-p31",
                          runner=runner, platform="linux")
        self.assertEqual(result["nvidia_details"][0]["name"],
                         "NVIDIA GeForce RTX 3090")
        self.assertIsNone(result["nvidia_details"][0]["compute_cap"])


class TestCpuTopologyDetails(unittest.TestCase):
    def test_parse_cpuinfo_details(self):
        d = cpu_topology.parse_cpuinfo_details(CPUINFO)
        self.assertEqual(d["model_name"], "AMD Ryzen 7 9700X 8-Core Processor")
        self.assertTrue(d["avx512"])
        self.assertTrue(d["avx512_vnni"])
        self.assertTrue(d["avx2"])

    def test_parse_cpuinfo_missing(self):
        d = cpu_topology.parse_cpuinfo_details(None)
        self.assertIsNone(d["model_name"])
        self.assertIsNone(d["avx512"])

    def test_detect_reads_cpuinfo(self):
        import tempfile
        root = tempfile.mkdtemp()
        cpu_dir = os.path.join(root, "sys", "devices", "system", "cpu")
        for cid in range(4):
            topo = os.path.join(cpu_dir, "cpu%d" % cid, "topology")
            os.makedirs(topo)
            with open(os.path.join(topo, "thread_siblings_list"), "w") as f:
                f.write("%d-%d" % (cid - cid % 2, cid - cid % 2 + 1))
        os.makedirs(os.path.join(root, "proc"))
        with open(os.path.join(root, "proc", "cpuinfo"), "w") as f:
            f.write(CPUINFO)
        result = cpu_topology.detect(root=root)
        self.assertEqual(result["model_name"],
                         "AMD Ryzen 7 9700X 8-Core Processor")
        self.assertTrue(result["avx512"])
        self.assertTrue(result["avx512_vnni"])
        self.assertEqual(result["logical_cpus"], 4)
        self.assertEqual(result["physical_cores"], 2)


class TestFindModelsHardware(unittest.TestCase):
    def test_extended_gpu_fields(self):
        def fake_smi(argv):
            self.assertIn("compute_cap", " ".join(argv))
            return ("NVIDIA GeForce RTX 5060 Ti, 16311, 16000, 12.0, "
                    "180.00, 180.00, 4, 8\n")

        hw = find_models.detect_hardware(
            nvidia_smi=fake_smi,
            meminfo_path="/definitely-not-here-p31",
            tmpfs_fn=lambda: 6 * (1 << 30))
        self.assertEqual(hw["compute_cap"], "12.0")
        self.assertEqual(hw["gpu_arch"], "Blackwell")
        self.assertEqual(hw["power_limit_w"], 180.0)
        self.assertEqual(hw["power_default_limit_w"], 180.0)
        self.assertEqual(hw["pcie_gen"], 4)
        self.assertEqual(hw["pcie_width"], 8)
        self.assertEqual(hw["tmpfs_ram_bytes"], 6 * (1 << 30))

    def test_legacy_three_field_answer_degrades(self):
        def fake_smi(argv):
            return "NVIDIA GeForce RTX 3090, 24576, 20000\n"

        hw = find_models.detect_hardware(
            nvidia_smi=fake_smi,
            meminfo_path="/definitely-not-here-p31",
            tmpfs_fn=lambda: None)
        self.assertEqual(hw["gpu_name"], "NVIDIA GeForce RTX 3090")
        self.assertIsNone(hw["compute_cap"])
        self.assertIsNone(hw["gpu_arch"])
        self.assertIsNone(hw["tmpfs_ram_bytes"])

    def test_tmpfs_fn_failure_never_breaks(self):
        def boom():
            raise RuntimeError("probe blew up")

        hw = find_models.detect_hardware(
            nvidia_smi=lambda argv: None,
            meminfo_path="/definitely-not-here-p31",
            tmpfs_fn=boom)
        self.assertIsNone(hw["tmpfs_ram_bytes"])

    def test_hardware_lines(self):
        hw = {
            "gpu_name": "NVIDIA GeForce RTX 5060 Ti",
            "vram_total_mib": 16311.0,
            "compute_cap": "12.0", "gpu_arch": "Blackwell",
            "power_limit_w": 180.0, "power_default_limit_w": 180.0,
            "pcie_gen": 4, "pcie_width": 8,
            "ram_total_mib": 15000.0, "ram_free_mib": 9000.0,
            "tmpfs_ram_bytes": 6 * (1 << 30),
        }
        text = "\n".join(find_models.hardware_lines(hw))
        self.assertIn("Blackwell (compute capability 12.0, sm_120)", text)
        self.assertIn("power limit 180 W (default 180 W)", text)
        self.assertIn("PCIe gen 4 x8", text)
        self.assertIn("14.6 GiB total, 8.8 GiB available", text)
        self.assertIn("RAM disk:", text)
        self.assertIn("frees on reboot", text)

    def test_hardware_lines_minimal(self):
        lines = find_models.hardware_lines({"gpu_name": None,
                                            "ram_total_mib": None})
        text = "\n".join(lines)
        self.assertIn("no NVIDIA GPU data", text)
        self.assertIn("RAM: unknown", text)


if __name__ == "__main__":
    unittest.main()
