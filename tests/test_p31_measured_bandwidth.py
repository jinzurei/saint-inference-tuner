"""P31 tests: measured bandwidth inputs for roofline and bandwidth-pool
(flags and the measured-hardware JSON), with measured vs spec sheet
labels."""
import json
import os
import tempfile
import unittest

from saint_observer import gpu_bandwidth, roofline_cmd, bandwidth_pool


def _write_json(obj):
    d = tempfile.mkdtemp()
    path = os.path.join(d, "measured.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    return path


class TestReadMeasuredHardware(unittest.TestCase):
    def test_valid_file(self):
        path = _write_json({"ram_gbs": 55.3, "pcie_gbs": 14.2})
        out = gpu_bandwidth.read_measured_hardware(path)
        self.assertEqual(out, {"ram_gbs": 55.3, "pcie_gbs": 14.2})

    def test_unknown_key_rejected(self):
        path = _write_json({"ddr_gbs": 55.3})
        with self.assertRaises(ValueError):
            gpu_bandwidth.read_measured_hardware(path)

    def test_bad_value_rejected(self):
        for bad in ({"ram_gbs": -1}, {"ram_gbs": 0}, {"ram_gbs": "fast"},
                    {"ram_gbs": True}):
            path = _write_json(bad)
            with self.assertRaises(ValueError):
                gpu_bandwidth.read_measured_hardware(path)

    def test_missing_file_rejected(self):
        with self.assertRaises(ValueError):
            gpu_bandwidth.read_measured_hardware(
                "/definitely-not-here-p31/measured.json")


class TestRooflineMeasured(unittest.TestCase):
    def test_measured_hardware_labeled_measured(self):
        result = roofline_cmd.analyze(
            active_gib=2.0,
            gpu="NVIDIA GeForce RTX 5060 Ti",
            measured_hardware={"bandwidth_gbs": 400.0})
        self.assertEqual(result["ceiling"]["bandwidth_basis"],
                         "measured (supplied by you)")
        self.assertAlmostEqual(result["ceiling"]["ceiling_tps"],
                               400.0e9 / (2.0 * 2 ** 30), places=2)

    def test_flag_still_wins_over_file(self):
        result = roofline_cmd.analyze(
            active_gib=2.0, bandwidth_gbs=300.0,
            measured_hardware={"bandwidth_gbs": 400.0})
        self.assertEqual(result["ceiling"]["bandwidth_basis"],
                         "supplied by you")
        self.assertAlmostEqual(result["ceiling"]["ceiling_tps"],
                               300.0e9 / (2.0 * 2 ** 30), places=2)

    def test_spec_sheet_label_unchanged(self):
        result = roofline_cmd.analyze(
            active_gib=2.0, gpu="NVIDIA GeForce RTX 5060 Ti")
        self.assertEqual(result["ceiling"]["bandwidth_basis"],
                         "spec-sheet ceiling")


class TestBandwidthPoolMeasured(unittest.TestCase):
    def test_measured_pcie_and_ram_labeled(self):
        plan = bandwidth_pool.plan(pcie_gbs=14.2, ram_gbs=55.3,
                                   flags={"avx2"})
        links = plan.to_dict()["links"]
        self.assertEqual(links["pcie_gbs"], 14.2)
        self.assertEqual(links["pcie_basis"], "measured (supplied by you)")
        self.assertEqual(links["ram_gbs"], 55.3)
        self.assertEqual(links["ram_basis"], "measured (supplied by you)")
        self.assertEqual(links["vram_basis"], "spec sheet")
        text = bandwidth_pool.render_text(plan)
        self.assertIn("PCIe 14.20 GB/s (measured (supplied by you))", text)
        self.assertIn("spec sheet", text)

    def test_defaults_stay_spec_sheet(self):
        plan = bandwidth_pool.plan(flags={"avx2"})
        links = plan.to_dict()["links"]
        self.assertEqual(links["pcie_basis"], "spec sheet")
        self.assertEqual(links["ram_basis"], "spec sheet")
        self.assertEqual(links["ram_gbs"], 72.0)

    def test_measured_numbers_change_the_plan(self):
        spec = bandwidth_pool.plan(flags={"avx2"})
        meas = bandwidth_pool.plan(pcie_gbs=14.2, ram_gbs=55.3,
                                   flags={"avx2"})
        self.assertNotEqual(
            spec.to_dict()["bounds"]["cpu_compute"]["tok_per_s"],
            meas.to_dict()["bounds"]["cpu_compute"]["tok_per_s"])

    def test_bad_pcie_rejected(self):
        with self.assertRaises(ValueError):
            bandwidth_pool.plan(pcie_gbs=0, flags={"avx2"})


if __name__ == "__main__":
    unittest.main()
