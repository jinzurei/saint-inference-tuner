"""Tests for saint_observer.silicon_probe module."""

import unittest
import json
import os
import tempfile

from saint_observer import silicon_probe as sp


def _make_lsblk_json():
    """Build a realistic lsblk JSON string for the fixture machine."""
    data = {
        "blockdevices": [
            {"name": "sda", "model": "Samsung SSD 870 EVO 2TB", "size": 2000000000000, "rota": False, "tran": "sata"},
            {"name": "sdb", "model": "ST9750420AS", "size": 750000000000, "rota": True, "tran": "sata"},
            {"name": "zram0", "model": None, "size": 8000000000, "rota": False, "tran": None},
            {"name": "nvme3n1", "model": "KXG60ZNV1T02 NVMe KIOXIA 1024GB", "size": 1024000000000, "rota": False, "tran": "nvme"},
            {"name": "nvme4n1", "model": "INTEL MEMPEK1J016GAD", "size": 14403239936, "rota": False, "tran": "nvme"},
            {"name": "nvme2n1", "model": "INTEL MEMPEK1J016GAD", "size": 14403239936, "rota": False, "tran": "nvme"},
            {"name": "nvme1n1", "model": "INTEL MEMPEK1J016GAD", "size": 14403239936, "rota": False, "tran": "nvme"},
            {"name": "nvme0n1", "model": "Patriot P400L 1000GB", "size": 1000000000000, "rota": False, "tran": "nvme"},
        ]
    }
    return json.dumps(data)


def _make_swaps_text():
    """Build a realistic /proc/swaps text for the fixture machine."""
    return (
        "Filename\t\t\t\tType\t\tSize\t\tUsed\tPriority\n"
        "/swap/swapfile\t\t\t\tfile\t\t15400000\t1000000\t0\n"
        "/dev/zram0\t\t\t\tpartition\t7700000\t7500000\t100\n"
    )


def _make_nvidia_smi_text():
    """Build a realistic nvidia-smi CSV output for the fixture machine."""
    return "NVIDIA GeForce RTX 5060 Ti, 16311, 00000000:01:00.0\n"


def _build_fake_sysfs(base_dir, cards_spec):
    """
    Build a fake sysfs tree under base_dir/class/drm.

    cards_spec is a list of dicts with keys:
        card_name, driver, vendor, device
    Each card gets a device/ subdirectory with vendor and device files,
    and a driver symlink pointing to a fake bus/drivers/<driver> directory.
    """
    drm_dir = os.path.join(base_dir, "class", "drm")
    os.makedirs(drm_dir, exist_ok=True)

    # Create the fake bus/drivers directory
    bus_drivers_dir = os.path.join(base_dir, "bus", "drivers")
    os.makedirs(bus_drivers_dir, exist_ok=True)

    for spec in cards_spec:
        card_name = spec["card_name"]
        driver = spec["driver"]
        vendor = spec["vendor"]
        device = spec["device"]

        card_path = os.path.join(drm_dir, card_name)
        device_dir = os.path.join(card_path, "device")
        os.makedirs(device_dir, exist_ok=True)

        # Write vendor and device files
        with open(os.path.join(device_dir, "vendor"), "w") as f:
            f.write(vendor + "\n")
        with open(os.path.join(device_dir, "device"), "w") as f:
            f.write(device + "\n")

        # Create driver symlink
        driver_target = os.path.join(bus_drivers_dir, driver)
        os.makedirs(driver_target, exist_ok=True)
        driver_link = os.path.join(device_dir, "driver")
        if not os.path.exists(driver_link):
            os.symlink(driver_target, driver_link)

    # Create a non-card directory that must be ignored
    ignore_dir = os.path.join(drm_dir, "card1-DP-1")
    os.makedirs(ignore_dir, exist_ok=True)

    return base_dir


def _build_fake_proc(base_dir, swaps_text):
    """Build a fake /proc directory with a swaps file."""
    proc_dir = base_dir  # probe() reads <proc_root>/swaps, so the file sits directly under the fake proc root
    os.makedirs(proc_dir, exist_ok=True)
    swaps_path = os.path.join(proc_dir, "swaps")
    with open(swaps_path, "w") as f:
        f.write(swaps_text)
    return base_dir


def _make_runner(lsblk_text=None, nvidia_text=None):
    """Return a fake runner function that returns canned text based on argv."""
    def runner(argv):
        argv_str = " ".join(argv)
        if "lsblk" in argv_str:
            return lsblk_text
        if "nvidia-smi" in argv_str:
            return nvidia_text
        return None
    return runner


def _make_full_probe(sys_root, proc_root, runner):
    """Run probe with given roots and runner."""
    return sp.probe(sys_root=sys_root, proc_root=proc_root, runner=runner, platform="linux")


class TestTierLay(unittest.TestCase):
    """Test 1: TIER_LAY has exactly four tiers with correct structure."""

    def test_tier_lay_keys(self):
        expected_tiers = {"optane_cold_experts", "nvme_cold_experts", "igpu_draft", "second_gpu_draft_kv"}
        self.assertEqual(set(sp.TIER_LAY.keys()), expected_tiers)

    def test_tier_lay_structure(self):
        for tier_name, tier_dict in sp.TIER_LAY.items():
            self.assertEqual(set(tier_dict.keys()), {"what", "pros", "cons", "who"},
                             msg="Tier {} has wrong keys".format(tier_name))
            for key in ("what", "pros", "cons", "who"):
                val = tier_dict[key]
                self.assertIsInstance(val, str, msg="Tier {} key {} is not a string".format(tier_name, key))
                self.assertGreaterEqual(len(val), 40,
                                        msg="Tier {} key {} is shorter than 40 chars".format(tier_name, key))
                # No em dashes or en dashes
                self.assertNotIn("\u2014", val, msg="Tier {} key {} contains em dash".format(tier_name, key))
                self.assertNotIn("\u2013", val, msg="Tier {} key {} contains en dash".format(tier_name, key))


class TestRecommendLayDict(unittest.TestCase):
    """Test 2: Every recommendation has a lay dict with correct keys."""

    def setUp(self):
        self.sys_root = tempfile.mkdtemp()
        self.proc_root = tempfile.mkdtemp()
        cards_spec = [
            {"card_name": "card0", "driver": "amdgpu", "vendor": "0x1002", "device": "0x13c0"},
            {"card_name": "card1", "driver": "nvidia", "vendor": "0x10de", "device": "0x2d04"},
        ]
        _build_fake_sysfs(self.sys_root, cards_spec)
        _build_fake_proc(self.proc_root, _make_swaps_text())
        runner = _make_runner(lsblk_text=_make_lsblk_json(), nvidia_text=_make_nvidia_smi_text())
        self.probe_result = _make_full_probe(self.sys_root, self.proc_root, runner)
        self.recs = sp.recommend(self.probe_result, cpu_offload_experts=True)

    def test_every_rec_has_lay_dict(self):
        self.assertGreater(len(self.recs), 0, "Expected at least one recommendation")
        for rec in self.recs:
            lay = rec.get("lay")
            self.assertIsInstance(lay, dict, msg="Rec for {} missing lay dict".format(rec.get("device")))
            self.assertEqual(set(lay.keys()), {"what", "pros", "cons", "who"})
            for key in ("what", "pros", "cons", "who"):
                self.assertIsInstance(lay[key], str)
                self.assertGreater(len(lay[key]), 0, msg="lay.{} is empty".format(key))


class TestClassifyDisk(unittest.TestCase):
    """Test 3: Fixture detects 3 optane, 2 other nvme, zram0 skipped, sdb hdd, sda sata_ssd."""

    def setUp(self):
        self.sys_root = tempfile.mkdtemp()
        self.proc_root = tempfile.mkdtemp()
        cards_spec = [
            {"card_name": "card0", "driver": "amdgpu", "vendor": "0x1002", "device": "0x13c0"},
            {"card_name": "card1", "driver": "nvidia", "vendor": "0x10de", "device": "0x2d04"},
        ]
        _build_fake_sysfs(self.sys_root, cards_spec)
        _build_fake_proc(self.proc_root, _make_swaps_text())
        runner = _make_runner(lsblk_text=_make_lsblk_json(), nvidia_text=_make_nvidia_smi_text())
        self.probe_result = _make_full_probe(self.sys_root, self.proc_root, runner)

    def test_disk_classifications(self):
        disks = self.probe_result["disks"]
        disk_map = {d["name"]: d for d in disks}

        # zram0 should be skipped entirely
        self.assertNotIn("zram0", disk_map)

        # sda is sata_ssd
        self.assertIn("sda", disk_map)
        self.assertEqual(disk_map["sda"]["class"], "sata_ssd")

        # sdb is hdd
        self.assertIn("sdb", disk_map)
        self.assertEqual(disk_map["sdb"]["class"], "hdd")

        # 3 optane drives: nvme4n1, nvme2n1, nvme1n1 (all MEMPEK)
        optane_names = [d["name"] for d in disks if d["class"] == "optane"]
        self.assertEqual(len(optane_names), 3)
        self.assertIn("nvme4n1", optane_names)
        self.assertIn("nvme2n1", optane_names)
        self.assertIn("nvme1n1", optane_names)

        # 2 other nvme: nvme3n1 (KIOXIA), nvme0n1 (Patriot)
        nvme_names = [d["name"] for d in disks if d["class"] == "nvme"]
        self.assertEqual(len(nvme_names), 2)
        self.assertIn("nvme3n1", nvme_names)
        self.assertIn("nvme0n1", nvme_names)


class TestClassifyGpus(unittest.TestCase):
    """Test 4: classify_gpus marks card0 integrated amd and card1 discrete nvidia."""

    def setUp(self):
        self.sys_root = tempfile.mkdtemp()
        self.proc_root = tempfile.mkdtemp()
        cards_spec = [
            {"card_name": "card0", "driver": "amdgpu", "vendor": "0x1002", "device": "0x13c0"},
            {"card_name": "card1", "driver": "nvidia", "vendor": "0x10de", "device": "0x2d04"},
        ]
        _build_fake_sysfs(self.sys_root, cards_spec)
        _build_fake_proc(self.proc_root, _make_swaps_text())
        runner = _make_runner(lsblk_text=_make_lsblk_json(), nvidia_text=_make_nvidia_smi_text())
        self.probe_result = _make_full_probe(self.sys_root, self.proc_root, runner)

    def test_gpu_classification(self):
        gpus = self.probe_result["gpus"]
        self.assertEqual(len(gpus), 2, "Expected 2 GPUs, got {}".format(len(gpus)))

        card0_gpu = None
        card1_gpu = None
        for g in gpus:
            if g["card"] == "card0":
                card0_gpu = g
            elif g["card"] == "card1":
                card1_gpu = g

        self.assertIsNotNone(card0_gpu, "card0 not found in gpus")
        self.assertIsNotNone(card1_gpu, "card1 not found in gpus")

        # card0 is integrated AMD with name containing "610M"
        self.assertEqual(card0_gpu["kind"], "integrated")
        self.assertEqual(card0_gpu["vendor"], "amd")
        self.assertIn("610M", card0_gpu["name"])

        # card1 is discrete nvidia named "NVIDIA GeForce RTX 5060 Ti"
        self.assertEqual(card1_gpu["kind"], "discrete")
        self.assertEqual(card1_gpu["vendor"], "nvidia")
        self.assertEqual(card1_gpu["name"], "NVIDIA GeForce RTX 5060 Ti")

    def test_card1_dp1_ignored(self):
        """The card1-DP-1 directory must be ignored."""
        gpus = self.probe_result["gpus"]
        card_names = [g["card"] for g in gpus]
        for name in card_names:
            self.assertNotIn("card1-DP-1", name)


class TestIgpuDraftWarning(unittest.TestCase):
    """Test 5: igpu_draft warning mentions DDR when cpu_offload_experts True, empty when False."""

    def setUp(self):
        self.sys_root = tempfile.mkdtemp()
        self.proc_root = tempfile.mkdtemp()
        cards_spec = [
            {"card_name": "card0", "driver": "amdgpu", "vendor": "0x1002", "device": "0x13c0"},
            {"card_name": "card1", "driver": "nvidia", "vendor": "0x10de", "device": "0x2d04"},
        ]
        _build_fake_sysfs(self.sys_root, cards_spec)
        _build_fake_proc(self.proc_root, _make_swaps_text())
        runner = _make_runner(lsblk_text=_make_lsblk_json(), nvidia_text=_make_nvidia_smi_text())
        self.probe_result = _make_full_probe(self.sys_root, self.proc_root, runner)

    def test_igpu_draft_warning_with_offload(self):
        recs = sp.recommend(self.probe_result, cpu_offload_experts=True)
        igpu_recs = [r for r in recs if r["tier"] == "igpu_draft"]
        self.assertGreater(len(igpu_recs), 0, "Expected at least one igpu_draft rec")
        for rec in igpu_recs:
            self.assertIn("DDR", rec["warning"], msg="Warning should mention DDR when cpu_offload_experts is True")

    def test_igpu_draft_warning_without_offload(self):
        recs = sp.recommend(self.probe_result, cpu_offload_experts=False)
        igpu_recs = [r for r in recs if r["tier"] == "igpu_draft"]
        self.assertGreater(len(igpu_recs), 0, "Expected at least one igpu_draft rec")
        for rec in igpu_recs:
            self.assertEqual(rec["warning"], "", msg="Warning should be empty when cpu_offload_experts is False")


class TestSecondGpuDraftKv(unittest.TestCase):
    """Test 6: No second_gpu_draft_kv with one discrete GPU; with two NVIDIA cards exactly one."""

    def setUp(self):
        self.sys_root = tempfile.mkdtemp()
        self.proc_root = tempfile.mkdtemp()
        cards_spec = [
            {"card_name": "card0", "driver": "amdgpu", "vendor": "0x1002", "device": "0x13c0"},
            {"card_name": "card1", "driver": "nvidia", "vendor": "0x10de", "device": "0x2d04"},
        ]
        _build_fake_sysfs(self.sys_root, cards_spec)
        _build_fake_proc(self.proc_root, _make_swaps_text())
        runner = _make_runner(lsblk_text=_make_lsblk_json(), nvidia_text=_make_nvidia_smi_text())
        self.probe_result = _make_full_probe(self.sys_root, self.proc_root, runner)

    def test_no_second_gpu_with_one_discrete(self):
        recs = sp.recommend(self.probe_result, cpu_offload_experts=True)
        second_gpu_recs = [r for r in recs if r["tier"] == "second_gpu_draft_kv"]
        self.assertEqual(len(second_gpu_recs), 0,
                         "Should have no second_gpu_draft_kv with only one discrete GPU")

    def test_one_second_gpu_with_two_nvidia(self):
        # Add card2 as nvidia
        sys_root2 = tempfile.mkdtemp()
        proc_root2 = tempfile.mkdtemp()
        cards_spec2 = [
            {"card_name": "card0", "driver": "amdgpu", "vendor": "0x1002", "device": "0x13c0"},
            {"card_name": "card1", "driver": "nvidia", "vendor": "0x10de", "device": "0x2d04"},
            {"card_name": "card2", "driver": "nvidia", "vendor": "0x10de", "device": "0x2d04"},
        ]
        _build_fake_sysfs(sys_root2, cards_spec2)
        _build_fake_proc(proc_root2, _make_swaps_text())
        nvidia_text = (
            "NVIDIA GeForce RTX 5060 Ti, 16311, 00000000:01:00.0\n"
            "NVIDIA GeForce RTX 3090, 24576, 00000000:03:00.0\n"
        )
        runner2 = _make_runner(lsblk_text=_make_lsblk_json(), nvidia_text=nvidia_text)
        probe_result2 = _make_full_probe(sys_root2, proc_root2, runner2)
        recs2 = sp.recommend(probe_result2, cpu_offload_experts=True)
        second_gpu_recs = [r for r in recs2 if r["tier"] == "second_gpu_draft_kv"]
        self.assertEqual(len(second_gpu_recs), 1,
                         "Should have exactly one second_gpu_draft_kv with two NVIDIA cards")


class TestOptaneInSwap(unittest.TestCase):
    """Test 7: An Optane drive listed in swaps gets in_swap True and warning containing swap."""

    def test_optane_in_swap(self):
        sys_root = tempfile.mkdtemp()
        proc_root = tempfile.mkdtemp()
        cards_spec = [
            {"card_name": "card0", "driver": "amdgpu", "vendor": "0x1002", "device": "0x13c0"},
            {"card_name": "card1", "driver": "nvidia", "vendor": "0x10de", "device": "0x2d04"},
        ]
        _build_fake_sysfs(sys_root, cards_spec)

        # Swaps text that includes /dev/nvme1n1
        swaps_text = (
            "Filename\t\t\t\tType\t\tSize\t\tUsed\tPriority\n"
            "/swap/swapfile\t\t\t\tfile\t\t15400000\t1000000\t0\n"
            "/dev/zram0\t\t\t\tpartition\t7700000\t7500000\t100\n"
            "/dev/nvme1n1\t\t\t\tpartition\t14403239936\t5000000\t50\n"
        )
        _build_fake_proc(proc_root, swaps_text)
        runner = _make_runner(lsblk_text=_make_lsblk_json(), nvidia_text=_make_nvidia_smi_text())
        probe_result = _make_full_probe(sys_root, proc_root, runner)

        disks = probe_result["disks"]
        disk_map = {d["name"]: d for d in disks}

        # nvme1n1 should be in_swap True
        self.assertIn("nvme1n1", disk_map)
        self.assertTrue(disk_map["nvme1n1"]["in_swap"],
                        msg="nvme1n1 should be in_swap True when listed in /proc/swaps")

        # Other optane drives should be in_swap False
        self.assertFalse(disk_map["nvme4n1"]["in_swap"],
                         msg="nvme4n1 should be in_swap False")
        self.assertFalse(disk_map["nvme2n1"]["in_swap"],
                         msg="nvme2n1 should be in_swap False")

        # Check that the recommendation for nvme1n1 has a warning containing "swap"
        recs = sp.recommend(probe_result, cpu_offload_experts=True)
        optane_recs = [r for r in recs if r["tier"] == "optane_cold_experts"]
        nvme1_rec = None
        for r in optane_recs:
            if "nvme1n1" in r["device"]:
                nvme1_rec = r
                break
        self.assertIsNotNone(nvme1_rec, "Expected a recommendation for nvme1n1")
        self.assertIn("swap", nvme1_rec["warning"].lower(),
                      msg="Warning for nvme1n1 should contain 'swap'")


class TestProbePlatformAndFallback(unittest.TestCase):
    """Test 8: probe on darwin returns empty; probe with failing runner returns empty lists."""

    def test_darwin_platform(self):
        result = sp.probe(platform="darwin")
        self.assertEqual(result["disks"], [])
        self.assertEqual(result["gpus"], [])
        self.assertTrue(any("Linux" in note for note in result["notes"]),
                        msg="Notes should contain 'Linux' on non-Linux platform")

    def test_failing_runner_and_missing_sys_root(self):
        def failing_runner(argv):
            return None

        result = sp.probe(
            sys_root="/nonexistent/path/that/does/not/exist",
            proc_root="/nonexistent/path/that/does/not/exist",
            runner=failing_runner,
            platform="linux"
        )
        self.assertEqual(result["disks"], [])
        self.assertEqual(result["gpus"], [])
        # Should have notes about lsblk and nvidia-smi not available
        notes_text = " ".join(result["notes"])
        self.assertIn("lsblk", notes_text)
        self.assertIn("nvidia-smi", notes_text)


class TestParseEdgeCases(unittest.TestCase):
    """Test 9: parse_lsblk_json with bad input, parse_swaps(None), parse_nvidia_smi(None)."""

    def test_parse_lsblk_json_bad_input(self):
        self.assertEqual(sp.parse_lsblk_json("not json"), [])

    def test_parse_swaps_none(self):
        self.assertEqual(sp.parse_swaps(None), [])

    def test_parse_nvidia_smi_none(self):
        self.assertEqual(sp.parse_nvidia_smi(None), [])


class TestSummarize(unittest.TestCase):
    """Test 10: summarize on fixture returns expected counts."""

    def setUp(self):
        self.sys_root = tempfile.mkdtemp()
        self.proc_root = tempfile.mkdtemp()
        cards_spec = [
            {"card_name": "card0", "driver": "amdgpu", "vendor": "0x1002", "device": "0x13c0"},
            {"card_name": "card1", "driver": "nvidia", "vendor": "0x10de", "device": "0x2d04"},
        ]
        _build_fake_sysfs(self.sys_root, cards_spec)
        _build_fake_proc(self.proc_root, _make_swaps_text())
        runner = _make_runner(lsblk_text=_make_lsblk_json(), nvidia_text=_make_nvidia_smi_text())
        self.probe_result = _make_full_probe(self.sys_root, self.proc_root, runner)

    def test_summarize_counts(self):
        summary = sp.summarize(self.probe_result)
        self.assertEqual(summary, {
            "discrete_gpus": 1,
            "integrated_gpus": 1,
            "optane_drives": 3,
            "nvme_drives": 2,
            "optane_in_swap": 0,
        })


class TestRenderLines(unittest.TestCase):
    """Test 11: render_lines contains expected header and 'what:' lines."""

    def setUp(self):
        self.sys_root = tempfile.mkdtemp()
        self.proc_root = tempfile.mkdtemp()
        cards_spec = [
            {"card_name": "card0", "driver": "amdgpu", "vendor": "0x1002", "device": "0x13c0"},
            {"card_name": "card1", "driver": "nvidia", "vendor": "0x10de", "device": "0x2d04"},
        ]
        _build_fake_sysfs(self.sys_root, cards_spec)
        _build_fake_proc(self.proc_root, _make_swaps_text())
        runner = _make_runner(lsblk_text=_make_lsblk_json(), nvidia_text=_make_nvidia_smi_text())
        self.probe_result = _make_full_probe(self.sys_root, self.proc_root, runner)
        self.recs = sp.recommend(self.probe_result, cpu_offload_experts=True)
        self.lines = sp.render_lines(self.probe_result, self.recs)

    def test_header_line(self):
        expected_prefix = "silicon: 1 discrete GPU(s), 1 integrated GPU(s), 3 Optane drive(s), 2 other NVMe drive(s)"
        header_lines = [l for l in self.lines if l.startswith("silicon:")]
        self.assertGreater(len(header_lines), 0, "Expected a header line starting with 'silicon:'")
        self.assertEqual(header_lines[0], expected_prefix)

    def test_what_lines_present(self):
        what_lines = [l for l in self.lines if "what:" in l]
        self.assertGreater(len(what_lines), 0, "Expected at least one 'what:' line in rendered output")


class TestIntelGpuClassification(unittest.TestCase):
    """Test 12: Intel i915 card with device id 0x56a0 is discrete, 0xa780 is integrated."""

    def test_intel_discrete(self):
        sys_root = tempfile.mkdtemp()
        cards_spec = [
            {"card_name": "card0", "driver": "i915", "vendor": "0x8086", "device": "0x56a0"},
        ]
        _build_fake_sysfs(sys_root, cards_spec)
        cards = sp.read_drm_cards(sys_root)
        gpus = sp.classify_gpus(cards)
        self.assertEqual(len(gpus), 1)
        self.assertEqual(gpus[0]["kind"], "discrete")
        self.assertEqual(gpus[0]["vendor"], "intel")

    def test_intel_integrated(self):
        sys_root = tempfile.mkdtemp()
        cards_spec = [
            {"card_name": "card0", "driver": "i915", "vendor": "0x8086", "device": "0xa780"},
        ]
        _build_fake_sysfs(sys_root, cards_spec)
        cards = sp.read_drm_cards(sys_root)
        gpus = sp.classify_gpus(cards)
        self.assertEqual(len(gpus), 1)
        self.assertEqual(gpus[0]["kind"], "integrated")
        self.assertEqual(gpus[0]["vendor"], "intel")


if __name__ == "__main__":
    unittest.main()
