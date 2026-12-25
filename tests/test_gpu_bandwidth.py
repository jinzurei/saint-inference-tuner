"""Tests for the known-GPU memory bandwidth table (gpu_bandwidth.py, P14).

Data-only checks: no GPU is queried; nvidia-smi name strings are supplied
by the test.
"""
import os
import sys
import unittest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import gpu_bandwidth as gb


class TestTableContents(unittest.TestCase):
    def test_the_required_cards_are_present_with_their_figures(self):
        expected = {
            "RTX 5060 Ti 16GB": 448.0,
            "RTX 5070 Ti Laptop GPU": 672.0,
            "RTX 5090": 1792.0,
            "RTX 4090": 1008.0,
            "RTX 3090": 936.0,
            "RTX 5070 Ti": 896.0,
            "RTX 5080": 960.0,
            "RTX 4080": 716.8,
            "RTX 3060 12GB": 360.0,
        }
        rows = {r[3]: r[4] for r in gb._ENTRIES}
        for name, gbs in expected.items():
            self.assertIn(name, rows)
            self.assertEqual(rows[name], gbs, name)

    def test_every_lookup_row_is_labeled_spec_sheet_ceiling(self):
        for _n, _ti, _lap, display, _gbs in gb._ENTRIES:
            row = gb.lookup(display)
            self.assertEqual(row["basis"], "spec-sheet ceiling", display)


class TestNameMatching(unittest.TestCase):
    def test_nvidia_smi_strings_match(self):
        cases = {
            "NVIDIA GeForce RTX 5090": 1792.0,
            "NVIDIA GeForce RTX 5070 Ti Laptop GPU": 672.0,
            "NVIDIA GeForce RTX 5070 Ti": 896.0,
            "NVIDIA GeForce RTX 5060 Ti": 448.0,
            "NVIDIA GeForce RTX 4090": 1008.0,
            "NVIDIA GeForce RTX 3090": 936.0,
            "NVIDIA GeForce RTX 4080": 716.8,
            "NVIDIA GeForce RTX 5080": 960.0,
            "NVIDIA GeForce RTX 3060": 360.0,
        }
        for smi, gbs in cases.items():
            row = gb.lookup(smi)
            self.assertIsNotNone(row, smi)
            self.assertEqual(row["bandwidth_gbs"], gbs, smi)
            self.assertEqual(row["bandwidth_bytes_per_s"], gbs * 1e9, smi)

    def test_desktop_and_laptop_variants_do_not_cross_match(self):
        self.assertEqual(gb.lookup("NVIDIA GeForce RTX 5070 Ti")["bandwidth_gbs"], 896.0)
        self.assertEqual(gb.lookup("NVIDIA GeForce RTX 5070 Ti Laptop GPU")["bandwidth_gbs"], 672.0)
        # a laptop variant with no table entry is unknown, not guessed
        self.assertIsNone(gb.lookup("NVIDIA GeForce RTX 5090 Laptop GPU"))

    def test_unknown_and_non_rtx_names_return_none(self):
        self.assertIsNone(gb.lookup("NVIDIA GeForce GTX 1080 Ti"))
        self.assertIsNone(gb.lookup("NVIDIA H100 80GB HBM3"))
        self.assertIsNone(gb.lookup("some other device"))

    def test_bad_input_is_rejected(self):
        for bad in (None, "", 5060, ["RTX 5090"]):
            with self.assertRaises(ValueError):
                gb.lookup(bad)


class TestMeasuredOverride(unittest.TestCase):
    def test_measured_bandwidth_wins_and_is_labeled_measured(self):
        row = gb.bandwidth_for("NVIDIA GeForce RTX 5060 Ti",
                               measured_bytes_per_s=410e9)
        self.assertEqual(row["basis"], "measured")
        self.assertEqual(row["bandwidth_bytes_per_s"], 410e9)
        self.assertEqual(row["gpu"], "RTX 5060 Ti 16GB")

    def test_measured_bandwidth_works_for_an_unknown_gpu(self):
        row = gb.bandwidth_for("NVIDIA H100 80GB HBM3",
                               measured_bytes_per_s=2000e9)
        self.assertEqual(row["basis"], "measured")
        self.assertEqual(row["gpu"], "NVIDIA H100 80GB HBM3")

    def test_bad_measured_values_are_rejected(self):
        for bad in (0, -1, float("nan"), "fast", True):
            with self.assertRaises(ValueError):
                gb.bandwidth_for("NVIDIA GeForce RTX 5090",
                                 measured_bytes_per_s=bad)


class TestRooflineInput(unittest.TestCase):
    def test_roofline_for_composes_the_build_ladder_input(self):
        r = gb.roofline_for("NVIDIA GeForce RTX 5090", 2.61 * (1 << 30))
        self.assertEqual(r["bandwidth_bytes_per_s"], 1792e9)
        self.assertEqual(r["bytes_per_token"], 2.61 * (1 << 30))
        self.assertEqual(r["bandwidth_basis"], "spec-sheet ceiling")
        self.assertEqual(r["gpu"], "RTX 5090")

    def test_roofline_for_unknown_gpu_is_none_unless_measured(self):
        self.assertIsNone(gb.roofline_for("NVIDIA H100 80GB HBM3", 1e9))
        r = gb.roofline_for("NVIDIA H100 80GB HBM3", 1e9,
                            measured_bytes_per_s=2000e9)
        self.assertEqual(r["bandwidth_basis"], "measured")


class TestAdviceOnlySourceScan(unittest.TestCase):
    def test_the_module_has_no_execution_or_delete_primitives(self):
        from saint_observer import guardrails
        path = os.path.join(SRC, "saint_observer", "gpu_bandwidth.py")
        with open(path, encoding="utf-8") as f:
            src = f.read()
        self.assertEqual(guardrails.python_delete_calls(src), [])
        for banned in ("subprocess", "os.system", "urllib", "socket"):
            self.assertNotIn(banned, src)


if __name__ == "__main__":
    unittest.main()
