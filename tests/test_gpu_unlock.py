"""
Tests for saint_observer.gpu_unlock module.

Uses tempfile.mkdtemp(dir=os.environ["TMPDIR"]) for any temp directory needs.
No pytest tmp_path. No network calls. No subprocess mutations.
"""

import os
import tempfile
import unittest

from saint_observer import gpu_unlock


class TestGpuUnlockLayDict(unittest.TestCase):
    """Tests for the GPU_UNLOCK_LAY constant."""

    def test_lay_dict_has_all_four_keys(self):
        """GPU_UNLOCK_LAY must have exactly the keys 'what', 'pros', 'cons', 'who'."""
        expected_keys = {"what", "pros", "cons", "who"}
        self.assertEqual(set(gpu_unlock.GPU_UNLOCK_LAY.keys()), expected_keys)

    def test_lay_dict_values_are_non_empty(self):
        """All values in GPU_UNLOCK_LAY must be non-empty strings."""
        for key, value in gpu_unlock.GPU_UNLOCK_LAY.items():
            self.assertIsInstance(value, str, f"Value for key '{key}' is not a string")
            self.assertGreater(len(value.strip()), 0, f"Value for key '{key}' is empty")

    def test_lay_dict_no_em_or_en_dashes(self):
        """No em dashes or en dashes anywhere in GPU_UNLOCK_LAY values."""
        for key, value in gpu_unlock.GPU_UNLOCK_LAY.items():
            self.assertNotIn("\u2014", value, f"Em dash found in key '{key}'")
            self.assertNotIn("\u2013", value, f"En dash found in key '{key}'")


class TestWarningBanner(unittest.TestCase):
    """Tests for the WARNING_BANNER constant."""

    def test_banner_contains_ansi_red_bold(self):
        """Banner must start with bold red ANSI code."""
        self.assertTrue(gpu_unlock.WARNING_BANNER.startswith("\033[1;31m"))

    def test_banner_contains_reset_code(self):
        """Banner must end with ANSI reset code."""
        self.assertTrue(gpu_unlock.WARNING_BANNER.endswith("\033[0m"))

    def test_banner_mentions_key_risks(self):
        """Banner must mention crash, overheat, warranty, and rollback."""
        banner_lower = gpu_unlock.WARNING_BANNER.lower()
        self.assertIn("crash", banner_lower)
        self.assertIn("overheat", banner_lower)
        self.assertIn("warranty", banner_lower)
        self.assertIn("rollback", banner_lower)


class TestPreflight(unittest.TestCase):
    """Tests for the preflight function."""

    def test_preflight_missing_tool(self):
        """When run callable returns None, preflight reports failure."""
        def fake_run(cmd):
            return None

        result = gpu_unlock.preflight(run=fake_run)
        self.assertFalse(result["ok"])
        self.assertIn("reason", result)

    def test_preflight_unparsable_output(self):
        """When output has too few fields, preflight reports failure."""
        def fake_run(cmd):
            return "SomeGPU, 1.0, 100"

        result = gpu_unlock.preflight(run=fake_run)
        self.assertFalse(result["ok"])
        self.assertIn("reason", result)

    def test_preflight_empty_output(self):
        """When output is empty string, preflight reports failure."""
        def fake_run(cmd):
            return ""

        result = gpu_unlock.preflight(run=fake_run)
        self.assertFalse(result["ok"])
        self.assertIn("reason", result)

    def test_preflight_valid_output(self):
        """When output is valid CSV, preflight returns parsed dict."""
        def fake_run(cmd):
            return "NVIDIA GeForce RTX 3090, 535.129.03, 280, 280, 350, 1860, 9751"

        result = gpu_unlock.preflight(run=fake_run)
        self.assertTrue(result["ok"])
        self.assertEqual(result["name"], "NVIDIA GeForce RTX 3090")
        self.assertEqual(result["driver_version"], "535.129.03")
        self.assertAlmostEqual(result["power_limit_w"], 280.0)
        self.assertAlmostEqual(result["power_default_limit_w"], 280.0)
        self.assertAlmostEqual(result["power_max_limit_w"], 350.0)
        self.assertAlmostEqual(result["clocks_max_sm_mhz"], 1860.0)
        self.assertAlmostEqual(result["clocks_max_mem_mhz"], 9751.0)


class TestPlan(unittest.TestCase):
    """Tests for the plan function."""

    def _valid_info(self):
        return {
            "ok": True,
            "name": "NVIDIA GeForce RTX 3090",
            "driver_version": "535.129.03",
            "power_limit_w": 280.0,
            "power_default_limit_w": 280.0,
            "power_max_limit_w": 350.0,
            "clocks_max_sm_mhz": 1860.0,
            "clocks_max_mem_mhz": 9751.0,
        }

    def test_plan_invalid_preflight_info(self):
        """Plan returns failure when preflight_info is not ok."""
        result = gpu_unlock.plan({"ok": False, "reason": "no gpu"})
        self.assertFalse(result["ok"])

    def test_plan_power_limit_too_low(self):
        """Power limit below 50% of default is rejected."""
        info = self._valid_info()
        result = gpu_unlock.plan(info, power_limit_w=100.0)
        self.assertFalse(result["ok"])
        self.assertIn("below the minimum", result["reason"])

    def test_plan_power_limit_too_high(self):
        """Power limit above max is rejected."""
        info = self._valid_info()
        result = gpu_unlock.plan(info, power_limit_w=400.0)
        self.assertFalse(result["ok"])
        self.assertIn("exceeds the maximum", result["reason"])

    def test_plan_power_limit_valid(self):
        """Valid power limit produces correct apply and rollback commands."""
        info = self._valid_info()
        result = gpu_unlock.plan(info, power_limit_w=320.0)
        self.assertTrue(result["ok"])
        self.assertIn("sudo nvidia-smi -pl 320.0", result["apply"])
        self.assertIn("sudo nvidia-smi -pl 280.0", result["rollback"])

    def test_plan_clock_lock_too_high(self):
        """Clock lock above max SM is rejected."""
        info = self._valid_info()
        result = gpu_unlock.plan(info, lock_sm_mhz=2000.0)
        self.assertFalse(result["ok"])
        self.assertIn("exceeds the maximum", result["reason"])

    def test_plan_clock_lock_valid(self):
        """Valid clock lock produces correct apply and rollback commands."""
        info = self._valid_info()
        result = gpu_unlock.plan(info, lock_sm_mhz=1800.0)
        self.assertTrue(result["ok"])
        self.assertIn("sudo nvidia-smi -lgc 0,1800.0", result["apply"])
        self.assertIn("sudo nvidia-smi -rgc", result["rollback"])

    def test_plan_both_params_valid(self):
        """Both power and clock params produce combined commands."""
        info = self._valid_info()
        result = gpu_unlock.plan(info, power_limit_w=300.0, lock_sm_mhz=1700.0)
        self.assertTrue(result["ok"])
        self.assertEqual(len(result["apply"]), 2)
        self.assertEqual(len(result["rollback"]), 2)


class TestMainFlow(unittest.TestCase):
    """Tests for the main_flow function."""

    def _valid_info(self):
        return {
            "ok": True,
            "name": "NVIDIA GeForce RTX 3090",
            "driver_version": "535.129.03",
            "power_limit_w": 280.0,
            "power_default_limit_w": 280.0,
            "power_max_limit_w": 350.0,
            "clocks_max_sm_mhz": 1860.0,
            "clocks_max_mem_mhz": 9751.0,
        }

    def test_main_flow_not_accepted(self):
        """When not accepted, returns banner plus re-run message."""
        info = self._valid_info()
        result = gpu_unlock.main_flow(False, info)
        self.assertIn(gpu_unlock.WARNING_BANNER, result)
        self.assertIn("--i-accept-the-risk", result)
        self.assertIn("Nothing was changed.", result)

    def test_main_flow_accepted_with_valid_plan(self):
        """When accepted with valid params, returns commands and disclaimer."""
        info = self._valid_info()
        result = gpu_unlock.main_flow(True, info, power_limit_w=300.0)
        self.assertIn(gpu_unlock.WARNING_BANNER, result)
        self.assertIn("sudo nvidia-smi -pl 300.0", result)
        self.assertIn("Saint did not run any of these.", result)

    def test_main_flow_accepted_with_invalid_preflight(self):
        """When accepted but preflight info is bad, reports error."""
        info = {"ok": False, "reason": "no gpu found"}
        result = gpu_unlock.main_flow(True, info)
        self.assertIn(gpu_unlock.WARNING_BANNER, result)
        self.assertIn("no gpu found", result)

    def test_main_flow_accepted_with_invalid_plan(self):
        """When accepted but plan params are invalid, reports error."""
        info = self._valid_info()
        result = gpu_unlock.main_flow(True, info, power_limit_w=999.0)
        self.assertIn(gpu_unlock.WARNING_BANNER, result)
        self.assertIn("exceeds the maximum", result)


if __name__ == "__main__":
    unittest.main()
