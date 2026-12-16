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

        result = gpu_unlock.preflight(run=fake_run, cards=[])
        self.assertFalse(result["ok"])
        self.assertIn("reason", result)

    def test_preflight_unparsable_output(self):
        """When output has too few fields, preflight reports failure."""
        def fake_run(cmd):
            return "SomeGPU, 1.0, 100"

        result = gpu_unlock.preflight(run=fake_run, cards=[])
        self.assertFalse(result["ok"])
        self.assertIn("reason", result)

    def test_preflight_empty_output(self):
        """When output is empty string, preflight reports failure."""
        def fake_run(cmd):
            return ""

        result = gpu_unlock.preflight(run=fake_run, cards=[])
        self.assertFalse(result["ok"])
        self.assertIn("reason", result)

    def test_preflight_valid_output(self):
        """When output is valid CSV, preflight returns parsed dict."""
        def fake_run(cmd):
            return "NVIDIA GeForce RTX 3090, 535.129.03, 280, 280, 350, 1860, 9751"

        result = gpu_unlock.preflight(run=fake_run, cards=[])
        self.assertTrue(result["ok"])
        self.assertEqual(result["name"], "NVIDIA GeForce RTX 3090")
        self.assertEqual(result["driver_version"], "535.129.03")
        self.assertAlmostEqual(result["power_limit_w"], 280.0)
        self.assertAlmostEqual(result["power_default_limit_w"], 280.0)
        self.assertAlmostEqual(result["power_max_limit_w"], 350.0)
        self.assertAlmostEqual(result["clocks_max_sm_mhz"], 1860.0)
        self.assertAlmostEqual(result["clocks_max_mem_mhz"], 9751.0)

    def test_preflight_parses_every_nvidia_line(self):
        """Every nvidia-smi GPU line becomes a gpus entry, not only the first."""
        def fake_run(cmd):
            return ("NVIDIA GeForce RTX 5060 Ti, 570.00, 180, 180, 216, 3120, 14001\n"
                    "NVIDIA GeForce RTX 3090, 535.129.03, 280, 280, 350, 1860, 9751")

        result = gpu_unlock.preflight(run=fake_run, cards=[])
        self.assertTrue(result["ok"])
        self.assertEqual(result["nvidia_count"], 2)
        self.assertEqual(len(result["gpus"]), 2)
        self.assertEqual(result["gpus"][0]["name"], "NVIDIA GeForce RTX 5060 Ti")
        self.assertEqual(result["gpus"][1]["name"], "NVIDIA GeForce RTX 3090")
        self.assertTrue(all(g["tunable"] for g in result["gpus"]))
        # Flat first-GPU keys stay for existing callers like plan().
        self.assertEqual(result["name"], "NVIDIA GeForce RTX 5060 Ti")
        self.assertAlmostEqual(result["power_max_limit_w"], 216.0)

    def test_preflight_includes_non_nvidia_card_as_not_tunable(self):
        """A DRM card that is not NVIDIA is listed and marked not tunable."""
        def fake_run(cmd):
            return "NVIDIA GeForce RTX 5060 Ti, 570.00, 180, 180, 216, 3120, 14001"

        cards = [{"card": "card1", "driver": "amdgpu", "vendor": "amd",
                  "kind": "integrated",
                  "name": "AMD Radeon 610M (Granite Ridge iGPU)",
                  "device_id": "13c0"}]
        result = gpu_unlock.preflight(run=fake_run, cards=cards)
        self.assertTrue(result["ok"])
        self.assertEqual(len(result["gpus"]), 2)
        amd = result["gpus"][1]
        self.assertFalse(amd["tunable"])
        self.assertEqual(amd["vendor"], "amd")
        self.assertEqual(amd["kind"], "integrated")
        self.assertIn("AMD Radeon 610M", amd["name"])
        # NVIDIA cards from DRM are not duplicated in the extra list.
        self.assertEqual(result["nvidia_count"], 1)


class TestHeadroom(unittest.TestCase):
    """Tests for the power-limit headroom percentage."""

    def test_headroom_percent(self):
        self.assertEqual(gpu_unlock.power_limit_headroom_pct(180.0, 216.0), 20.0)
        self.assertEqual(gpu_unlock.power_limit_headroom_pct(280.0, 350.0), 25.0)

    def test_no_headroom_when_max_not_above_current(self):
        self.assertIsNone(gpu_unlock.power_limit_headroom_pct(180.0, 180.0))
        self.assertIsNone(gpu_unlock.power_limit_headroom_pct(180.0, 150.0))

    def test_headroom_missing_or_bad_values(self):
        self.assertIsNone(gpu_unlock.power_limit_headroom_pct(None, 216.0))
        self.assertIsNone(gpu_unlock.power_limit_headroom_pct("n/a", 216.0))
        self.assertIsNone(gpu_unlock.power_limit_headroom_pct(0.0, 216.0))


class TestGpuListing(unittest.TestCase):
    """Tests for the all-GPU listing renderer."""

    def _info(self):
        def fake_run(cmd):
            return "NVIDIA GeForce RTX 5060 Ti, 570.00, 180, 180, 216, 3120, 14001"

        cards = [{"card": "card1", "driver": "amdgpu", "vendor": "amd",
                  "kind": "integrated",
                  "name": "AMD Radeon 610M (Granite Ridge iGPU)",
                  "device_id": "13c0"}]
        return gpu_unlock.preflight(run=fake_run, cards=cards)

    def test_lists_every_gpu(self):
        lines = gpu_unlock.render_gpu_lines(self._info())
        text = "\n".join(lines)
        self.assertIn("GPUs detected on this machine: 2", text)
        self.assertIn("NVIDIA GeForce RTX 5060 Ti", text)
        self.assertIn("AMD Radeon 610M", text)

    def test_nvidia_entry_shows_limits_and_headroom(self):
        lines = gpu_unlock.render_gpu_lines(self._info())
        text = "\n".join(lines)
        self.assertIn("power limit: current 180 W, default 180 W, maximum 216 W", text)
        self.assertIn("power-limit headroom: 20.0%", text)
        self.assertIn("not a measured speed gain", text)

    def test_no_invented_speed_percentage(self):
        lines = gpu_unlock.render_gpu_lines(self._info())
        text = "\n".join(lines)
        self.assertIsNone(gpu_unlock.measured_speed_gain_pct({}))
        self.assertIn(gpu_unlock.NO_SPEED_MEASUREMENT, text)
        # The only percentage allowed in the listing is the power-limit
        # headroom figure; no speed percentage is printed.
        for line in lines:
            if "%" in line:
                self.assertIn("power-limit headroom", line,
                              "percentage outside headroom leaked: " + line)

    def test_non_nvidia_gpu_says_unlock_does_not_apply(self):
        text = "\n".join(gpu_unlock.render_gpu_lines(self._info()))
        self.assertIn("gpu-unlock does not apply to this GPU", text)
        self.assertIn("nvidia-smi cannot tune it", text)
        self.assertIn("No speed percentage is given.", text)

    def test_no_headroom_reported_as_none(self):
        def fake_run(cmd):
            return "NVIDIA GeForce RTX 3090, 535.129.03, 350, 280, 350, 1860, 9751"

        info = gpu_unlock.preflight(run=fake_run, cards=[])
        self.assertIsNone(info["gpus"][0]["power_limit_headroom_pct"])
        text = "\n".join(gpu_unlock.render_gpu_lines(info))
        self.assertIn("none reported above the current limit", text)
        self.assertNotIn("power-limit headroom: 0.0%", text)

    def test_flat_dict_without_gpus_list_still_renders(self):
        info = {"ok": True, "name": "NVIDIA GeForce RTX 3090",
                "driver_version": "535.129.03", "power_limit_w": 280.0,
                "power_default_limit_w": 280.0, "power_max_limit_w": 350.0,
                "clocks_max_sm_mhz": 1860.0, "clocks_max_mem_mhz": 9751.0}
        text = "\n".join(gpu_unlock.render_gpu_lines(info))
        self.assertIn("GPUs detected on this machine: 1", text)
        self.assertIn("power-limit headroom: 25.0%", text)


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

    def test_main_flow_lists_all_detected_gpus(self):
        """Accepted output lists every GPU with headroom and no speed percentage."""
        def fake_run(cmd):
            return "NVIDIA GeForce RTX 5060 Ti, 570.00, 180, 180, 216, 3120, 14001"

        cards = [{"card": "card1", "driver": "amdgpu", "vendor": "amd",
                  "kind": "integrated",
                  "name": "AMD Radeon 610M (Granite Ridge iGPU)",
                  "device_id": "13c0"}]
        info = gpu_unlock.preflight(run=fake_run, cards=cards)
        result = gpu_unlock.main_flow(True, info, power_limit_w=200.0)
        self.assertIn("GPUs detected on this machine: 2", result)
        self.assertIn("power-limit headroom: 20.0%", result)
        self.assertIn(gpu_unlock.NO_SPEED_MEASUREMENT, result)
        self.assertIn("gpu-unlock does not apply to this GPU", result)
        self.assertIn("sudo nvidia-smi -pl 200.0", result)
        self.assertNotIn("nvidia-smi -i", result)


if __name__ == "__main__":
    unittest.main()
