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

    def test_partial_telemetry_keeps_gpu_but_withholds_affected_changes(self):
        result = gpu_unlock.preflight(
            run=lambda cmd: "NVIDIA GPU, 570.00, N/A, 180, 216, N/A, 14001",
            cards=[])

        self.assertTrue(result["ok"])
        self.assertEqual(result["nvidia_count"], 1)
        gpu = result["gpus"][0]
        self.assertTrue(gpu["tunable"])
        self.assertIsNone(gpu["power_limit_w"])
        self.assertEqual(gpu["power_default_limit_w"], 180.0)
        self.assertIsNone(gpu["clocks_max_sm_mhz"])
        self.assertEqual(gpu["clocks_max_mem_mhz"], 14001.0)
        self.assertFalse(gpu_unlock.plan(result, power_limit_w=216)["ok"])
        self.assertFalse(gpu_unlock.plan(result, lock_sm_mhz=3000)["ok"])
        text = "\n".join(gpu_unlock.render_per_gpu_components(result))
        self.assertIn("will not recommend a power-limit change", text)
        self.assertIn("will not recommend a core-clock lock", text)
        self.assertIn("Saint does not change the memory clock", text)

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
        # Percentages are either power-limit headroom or sourced published
        # results; no unsourced speed percentage is printed.
        for line in lines:
            if "%" in line:
                self.assertTrue(
                    "power-limit headroom" in line or "Source: http" in line,
                    "unsourced percentage leaked: " + line)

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


class TestPublishedSpeedResults(unittest.TestCase):
    """Tests for the cited published GPU power-limit catalog."""

    def test_catalog_covers_five_entries_with_sources(self):
        text = "\n".join(gpu_unlock.render_published_catalog())
        for url in (
            "https://www.inventivehq.com/blog/gpu-power-limit-tokens-per-watt",
            "https://labo.ivyxon.com/rtx5060ti-power-limit",
            "https://calebcoffie.com/blog/how-much-do-power-limits-affect-llm-benchmark-tok-s",
            "https://ai.rqlabs.space/blog/benchmark-rtx4090-rtx5090",
            "https://gpuwerk.com/blog/rtx-5090-power-limit-llm/",
        ):
            self.assertIn(url, text)
        for pct in ("under 1% loss", "-0.4% to -1.2%", "-2.6%", "+83%",
                    "+0.03%", "-1.4%", "-13.8%"):
            self.assertIn(pct, text)

    def test_rtx_5060_ti_raise_says_tests_only_lowered_the_limit(self):
        def fake_run(cmd):
            return "NVIDIA GeForce RTX 5060 Ti, 570.00, 180, 180, 216, 3120, 14001"

        info = gpu_unlock.preflight(run=fake_run, cards=[])
        text = "\n".join(gpu_unlock.render_gpu_lines(info))
        self.assertIn("power-limit headroom: 20.0%", text)
        self.assertIn("not a measured speed gain", text)
        self.assertIn("InventiveHQ", text)
        self.assertIn("IVYXON Labo", text)
        self.assertIn("do not measure raising it from 180 W toward 216 W", text)
        self.assertIn(gpu_unlock.NO_SPEED_MEASUREMENT, text)

    def test_rtx_3090_restoring_reduced_cap_labels_restore(self):
        def fake_run(cmd):
            return "NVIDIA GeForce RTX 3090, 535.129.03, 200, 450, 450, 1860, 9751"

        info = gpu_unlock.preflight(run=fake_run, cards=[])
        text = "\n".join(gpu_unlock.render_gpu_lines(info))
        self.assertIn("restores a reduced cap toward the default", text)
        self.assertIn("not a gain from raising a card that is already at its default", text)
        self.assertIn("Caleb Coffie", text)
        self.assertNotIn(gpu_unlock.NO_SPEED_MEASUREMENT, text.split(
            "Published GPU power-limit results")[0])

    def test_unknown_nvidia_gpu_says_no_published_percentage(self):
        def fake_run(cmd):
            return "NVIDIA GeForce RTX 5070, 570.00, 250, 250, 300, 3000, 14001"

        info = gpu_unlock.preflight(run=fake_run, cards=[])
        text = "\n".join(gpu_unlock.render_gpu_lines(info))
        self.assertIn("No published speed percentage was found", text)

    def test_name_matching_ignores_vendor_prefix_not_ti_suffix(self):
        self.assertEqual(len(gpu_unlock.match_published_results(
            "NVIDIA GeForce RTX 5060 Ti")), 2)
        self.assertEqual(gpu_unlock.match_published_results("RTX 5060"), [])

    def test_catalog_includes_published_clock_results_with_sources(self):
        text = "\n".join(gpu_unlock.render_published_catalog())
        self.assertIn("not measured by Saint; not power-limit gains", text)
        for url in (
            "https://github.com/KimDaeHwan99/basalt-nvfp4-2x5060ti",
            "https://github.com/MaciejCwalina/home-llm-server",
            "https://gist.github.com/thisisspartan/b1d398bd4c3898cc99a96a44d5af1b4c",
            "https://git.nkp.pet/okami.mom/strata/ref/main/blob/bench/results/2026-10-02-community-2x5060ti/README.md",
        ):
            self.assertIn(url, text)
        for needle in ("+2.1%", "+0.4% prefill", "about +10% at 3 sessions",
                       "identical 6/6", "66 to 91.5 tok/s", "8-10% faster",
                       "draft acceptance was also higher"):
            self.assertIn(needle, text)
        self.assertEqual(len(gpu_unlock.match_published_clock_results(
            "NVIDIA GeForce RTX 5060 Ti")), 4)
        self.assertEqual(gpu_unlock.match_published_clock_results("RTX 5060"), [])

    def test_clock_gains_listed_separately_from_power_limit(self):
        def fake_run(cmd):
            return "NVIDIA GeForce RTX 5060 Ti, 570.00, 180, 180, 216, 3120, 14001"

        info = gpu_unlock.preflight(run=fake_run, cards=[])
        text = "\n".join(gpu_unlock.render_gpu_lines(info))
        listing = text.split("Published GPU power-limit results")[0]
        # The 180 W to 216 W power-limit case still has no published percentage.
        self.assertIn("do not measure raising it from 180 W toward 216 W", listing)
        self.assertIn(gpu_unlock.NO_SPEED_MEASUREMENT, listing)
        # Published memory and core clock results are shown with their changes.
        for line in listing.splitlines():
            if line.startswith("  published memory clock"):
                self.assertIn("memory clock", line)
                self.assertIn("Source: https://", line)
                self.assertNotIn("from 180 W toward 216 W", line)
        for needle in (
            "Basalt 2x RTX 5060 Ti",
            "14001 to 14376 MHz",
            "decode +2.1% (118.6 to 121.1 tok/s)",
            "Korean text +2.3%",
            "40/40",
            "5/5",
            "Raising the power limit to 198 W gave only +0.4% prefill",
            "MaciejCwalina home-llm-server",
            "16501 MHz ran 267 and 613 tok/s",
            "about +10% at 3 sessions",
            "greedy output identical 6/6",
            "offset +6000 at 17001 MHz ran 276 and 569 tok/s",
            "thisisspartan NVML overclock gist",
            "core (GPC) clock offset +450 MHz",
            "power limit 182 W",
            "reasoning/thinking 66 to 91.5 tok/s",
            "not a power-limit-only percentage",
            "Strata community 2x RTX 5060 Ti benchmark",
            "14001 to 15302 MHz",
            "power limit 90% (162 W)",
            "decode 8-10% faster",
            "prompt reading within about 2%",
            "draft acceptance was also higher",
            "run-to-run variation",
        ):
            self.assertIn(needle, listing)

    def test_missing_power_limit_values_say_unknown_not_180_or_216(self):
        for current, default, maximum, expected in (
            (None, None, None, "from unknown W toward unknown W"),
            (180.0, 180.0, None, "from 180 W toward unknown W"),
            (None, 180.0, 216.0, "from unknown W toward 216 W"),
        ):
            info = {
                "ok": True,
                "name": "NVIDIA GeForce RTX 5060 Ti",
                "driver_version": "570.00",
                "power_limit_w": current,
                "power_default_limit_w": default,
                "power_max_limit_w": maximum,
                "clocks_max_sm_mhz": 3120.0,
                "clocks_max_mem_mhz": 14001.0,
            }
            text = "\n".join(gpu_unlock.render_gpu_lines(info))
            self.assertIn(expected, text)
            if maximum is None:
                self.assertNotIn("from 180 W toward 216 W", text)
            if current is None:
                self.assertNotIn("from 180 W toward", text)

    def test_published_clock_results_have_no_em_or_en_dashes(self):
        for entry in gpu_unlock.PUBLISHED_CLOCK_RESULTS:
            for value in entry.values():
                self.assertNotIn("\u2014", value)
                self.assertNotIn("\u2013", value)
        catalog = "\n".join(gpu_unlock.render_published_catalog())
        self.assertNotIn("\u2014", catalog)
        self.assertNotIn("\u2013", catalog)

    def test_accepted_main_flow_explains_os(self):
        from saint_observer import oslayer
        sensor = oslayer.detect(
            platform_system="Linux", machine="x86_64",
            env={}, which=lambda n: "/usr/bin/nvidia-smi",
            read_text=lambda p: "",
            run=lambda argv: type("R", (), {
                "returncode": 0, "stdout": "NVIDIA GeForce RTX 5060 Ti"})())
        info = {"ok": True, "name": "NVIDIA GeForce RTX 5060 Ti",
                "driver_version": "570.00", "power_limit_w": 180.0,
                "power_default_limit_w": 180.0, "power_max_limit_w": 216.0,
                "clocks_max_sm_mhz": 3120.0, "clocks_max_mem_mhz": 14001.0}
        out = gpu_unlock.main_flow(True, info, sensor=sensor, power_limit_w=200.0)
        self.assertIn("Saint detected Linux.", out)
        self.assertIn("simulated only", out)
        self.assertIn("Command-line request: --power-limit 200 W", out)
        self.assertIn("Undo: after a yes that changes the power limit", out)
        self.assertNotIn("To apply changes, run:", out)
        self.assertNotIn("sudo nvidia-smi", out)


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

    def test_plan_rejects_non_finite_requests(self):
        info = self._valid_info()
        power = gpu_unlock.plan(info, power_limit_w=float("nan"))
        clock = gpu_unlock.plan(info, lock_sm_mhz=float("inf"))
        self.assertFalse(power["ok"])
        self.assertFalse(clock["ok"])
        self.assertIn("finite number", power["reason"])
        self.assertIn("finite number", clock["reason"])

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
        """When not accepted, points to the yes-or-no flow without a command."""
        info = self._valid_info()
        result = gpu_unlock.main_flow(False, info)
        self.assertIn(gpu_unlock.WARNING_BANNER, result)
        self.assertIn("Open `saint-tuner cli-ui` and choose GPU unlock.", result)
        self.assertIn("yes or no for each GPU", result)
        self.assertIn("power limit, core clock, and memory clock.", result)
        self.assertNotIn("--i-accept-the-risk", result)
        self.assertNotIn("Re-run", result)
        self.assertIn("Nothing was changed.", result)

    def test_unaccepted_warning_includes_simulated_os_notes(self):
        from saint_observer import oslayer

        systems = {
            "linux": ("Linux", "/usr/bin/nvidia-smi"),
            "windows": ("Windows", None),
            "macos": ("Darwin", None),
            "unknown": ("Haiku", None),
        }
        for os_name, (platform_system, nvidia_smi) in systems.items():
            with self.subTest(os=os_name):
                def fake_run(argv):
                    if nvidia_smi is None:
                        return None
                    return type("R", (), {
                        "returncode": 0,
                        "stdout": "NVIDIA GeForce RTX 3090",
                    })()

                sensor = oslayer.detect(
                    platform_system=platform_system,
                    machine="x86_64",
                    env={},
                    which=lambda name: nvidia_smi,
                    read_text=lambda path: "",
                    run=fake_run)
                result = gpu_unlock.main_flow(False, self._valid_info(), sensor=sensor)
                self.assertIn(gpu_unlock.WARNING_BANNER, result)
                self.assertIn("OS notes (Saint detected:", result)
                self.assertIn("Linux: gpu-unlock runs only on Linux with an NVIDIA GPU", result)
                self.assertIn("Windows: gpu-unlock is Linux only", result)
                self.assertIn("macOS: gpu-unlock is Linux only", result)
                self.assertNotIn("nvidia-smi -pl", result)
                self.assertNotIn("sudo", result)
                if os_name == "linux":
                    self.assertIn("Saint detected Linux.", result)
                    flow = "Open `saint-tuner cli-ui` and choose GPU unlock."
                    self.assertIn(flow, result)
                    self.assertLess(result.index("OS notes"), result.index(flow))
                elif os_name == "windows":
                    self.assertIn("Saint detected Windows.", result)
                    self.assertIn("Windows was simulated only.", result)
                elif os_name == "macos":
                    self.assertIn("Saint detected macOS on Intel.", result)
                    self.assertIn("macOS was simulated only.", result)
                else:
                    self.assertIn(oslayer.UNKNOWN_PHRASE, result)

    def test_main_flow_accepted_with_valid_plan(self):
        """When accepted with valid params, returns component details and disclaimer."""
        info = self._valid_info()
        result = gpu_unlock.main_flow(True, info, power_limit_w=300.0)
        self.assertIn(gpu_unlock.WARNING_BANNER, result)
        self.assertIn("Command-line request: --power-limit 300 W", result)
        self.assertIn("Per-GPU, per-component update details:", result)
        self.assertNotIn("To apply changes, run:", result)
        self.assertNotIn("sudo nvidia-smi", result)
        self.assertIn("Saint did not run any power or clock change", result)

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
        self.assertIn("GPU 1: NVIDIA GeForce RTX 5060 Ti", result)
        self.assertIn("GPU 2: AMD Radeon 610M", result)
        self.assertIn("Command-line request: --power-limit 200 W", result)
        self.assertNotIn("To apply changes, run:", result)
        self.assertNotIn("sudo nvidia-smi", result)
        self.assertNotIn("nvidia-smi -i", result)


    def test_accepted_listing_shows_fallback_when_hardware_change_fails(self):
        def fake_run(cmd):
            return "NVIDIA GeForce RTX 5060 Ti, 570.00, 180, 180, 216, 3120, 14001"

        info = gpu_unlock.preflight(run=fake_run, cards=[])
        result = gpu_unlock.main_flow(True, info)
        self.assertIn("Fallback if a hardware change does not work:", result)
        self.assertIn("Power-limit undo restores the reported default of 180 W.", result)
        self.assertIn("Core-clock undo resets the core clock lock", result)
        self.assertIn("This read-only command does not change GPU power limits, clocks, voltage, or firmware.", result)
        self.assertNotIn("To apply changes, run:", result)
        self.assertNotIn("sudo nvidia-smi", result)

    def test_fallback_qualifies_gpu_changes_by_command_and_component(self):
        text = "\n".join(gpu_unlock.fallback_lines({"ok": True, "power_default_limit_w": 180}))
        self.assertIn("In `saint-tuner cli-ui`, a yes for the power limit or the core clock on one GPU can change that part.", text)
        self.assertIn("Saint tries the change without administrator privileges.", text)
        self.assertIn("If permission is missing, Saint says the GPU was not changed.", text)
        self.assertIn("Saint never changes the memory clock, voltage, or firmware.", text)
        self.assertIn("Stop the workload that is using the GPU.", text)
        self.assertIn("answer yes to undo the changed part", text)
        self.assertIn("If the display or driver is unresponsive, reboot the machine", text)
        self.assertNotIn("Saint does not change GPU power limits, clocks", text)
        self.assertNotIn("Saint never changes GPU power limits, clocks", text)

    def test_fallback_does_not_invent_unknown_default_power(self):
        lines = gpu_unlock.fallback_lines({"ok": True, "power_default_limit_w": None})
        text = "\n".join(lines)
        self.assertIn("The default power limit is unknown", text)
        self.assertNotIn("sudo", text)
        self.assertNotIn("nvidia-smi -pl", text)
        self.assertNotIn("nvidia-smi -rgc", text)
        self.assertIn("Core-clock undo resets the core clock lock", text)


class TestAcceptedGpuUnlockReport(unittest.TestCase):
    """The plain accepted command reports per GPU and per component without commands."""

    def _multi_gpu_info(self):
        def fake_run(cmd):
            return ("NVIDIA GeForce RTX 5060 Ti, 570.00, 180, 180, 216, 3120, 14001\n"
                    "NVIDIA GeForce RTX 3090, 535.129.03, 200, 450, 450, 1860, 9751")

        cards = [{"card": "card1", "driver": "amdgpu", "vendor": "amd",
                  "kind": "integrated",
                  "name": "AMD Radeon 610M (Granite Ridge iGPU)",
                  "device_id": "13c0"}]
        return gpu_unlock.preflight(run=fake_run, cards=cards)

    def _assert_no_run_commands(self, text):
        self.assertNotIn("To apply changes, run:", text)
        self.assertNotIn("To rollback changes, run:", text)
        self.assertNotIn("sudo nvidia-smi", text)
        self.assertNotIn("sudo", text)
        self.assertNotIn("nvidia-smi -pl", text)
        self.assertNotIn("nvidia-smi -lgc", text)
        self.assertNotIn("nvidia-smi -rgc", text)
        self.assertNotIn("nvidia-smi -lmc", text)
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)

    def test_accepted_report_has_every_required_part_without_commands(self):
        out = gpu_unlock.main_flow(True, self._multi_gpu_info())
        self._assert_no_run_commands(out)
        # Warning, liability sentence, safety net, and headroom disclaimer.
        self.assertIn(gpu_unlock.WARNING_BANNER, out)
        self.assertIn(
            "You accept full responsibility for any hardware damage, overheating, crashes, "
            "data loss, or a voided warranty from a GPU power or clock change.",
            out)
        self.assertIn("safety net if the change does not work out:", out)
        self.assertIn("not a measured speed gain", out)
        self.assertIn(gpu_unlock.NO_MEASURED_SPEEDUP, out)
        # Every GPU, including the non-NVIDIA integrated GPU.
        self.assertIn("GPUs detected on this machine: 3", out)
        self.assertIn("GPU 1: NVIDIA GeForce RTX 5060 Ti", out)
        self.assertIn("GPU 2: NVIDIA GeForce RTX 3090", out)
        self.assertIn("GPU 3: AMD Radeon 610M (Granite Ridge iGPU)", out)
        self.assertIn("gpu-unlock does not apply to this GPU", out)
        # Interactive CLI UI yes/no flow for each part and undo.
        self.assertIn("`saint-tuner cli-ui`, expert GPU unlock", out)
        self.assertIn("asks yes or no for each GPU and for each updatable part: power limit, core clock, and memory clock.", out)
        self.assertIn("asks yes or no to undo that part", out)
        # Published percentages with sources.
        self.assertIn("+0.03%", out)
        self.assertIn("+83%", out)
        self.assertIn("decode +2.1% (118.6 to 121.1 tok/s)", out)
        self.assertIn("Source: https://ai.rqlabs.space/blog/benchmark-rtx4090-rtx5090", out)
        # Per-component sections appear once per tunable GPU.
        sections = out.split("Per-GPU, per-component update details:")[1]
        for gpu_header in ("GPU 1: NVIDIA GeForce RTX 5060 Ti", "GPU 2: NVIDIA GeForce RTX 3090"):
            block = sections.split(gpu_header)[1]
            if "GPU 2:" in gpu_header:
                block = block.split("GPU 2:")[0]
            else:
                block = block.split("GPU 3:")[0]
            self.assertIn("1. Power limit", block)
            self.assertIn("2. Core clock", block)
            self.assertIn("3. Memory clock", block)
            self.assertIn("Saint does not change the memory clock.", block)
            self.assertIn("Reported maximum memory clock:", block)
        self.assertIn("Reported maximum core (SM) clock: 3120 MHz.", sections)
        self.assertIn("Reported maximum core (SM) clock: 1860 MHz.", sections)

    def test_accepted_report_with_clock_request_and_unknown_values(self):
        info = self._multi_gpu_info()
        out = gpu_unlock.main_flow(True, info, lock_sm_mhz=3000)
        self._assert_no_run_commands(out)
        self.assertIn("Command-line request: --lock-sm 3000 MHz", out)
        partial = {"ok": True, "name": "NVIDIA GeForce RTX 5060 Ti",
                   "power_limit_w": 180.0, "power_default_limit_w": 180.0,
                   "power_max_limit_w": 216.0,
                   "clocks_max_sm_mhz": None, "clocks_max_mem_mhz": None}
        partial_out = gpu_unlock.main_flow(True, partial)
        self._assert_no_run_commands(partial_out)
        self.assertIn("Reported maximum core (SM) clock: not reported.", partial_out)
        self.assertIn("Reported maximum memory clock: not reported.", partial_out)
        self.assertIn("Saint does not change the memory clock.", partial_out)

    def test_cli_non_tty_accepted_does_not_wait_for_input_or_run_hardware(self):
        from unittest import mock
        from saint_observer import cli

        class NoReadStdin:
            def isatty(self):
                return False

            def read(self, *args, **kwargs):
                raise AssertionError("gpu-unlock must not read non-TTY stdin")

            def readline(self, *args, **kwargs):
                raise AssertionError("gpu-unlock must not read non-TTY stdin")

        import io
        from saint_observer import oslayer
        stdout = io.StringIO()
        info = self._multi_gpu_info()
        sensor = oslayer.detect(
            platform_system="Linux", machine="x86_64", env={},
            which=lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None,
            read_text=lambda path: "",
            run=lambda argv: type("R", (), {
                "returncode": 0,
                "stdout": "NVIDIA GeForce RTX 5060 Ti",
            })())
        with mock.patch.object(gpu_unlock, "preflight", return_value=info), \
                mock.patch.object(oslayer, "detect", return_value=sensor), \
                mock.patch.object(gpu_unlock, "try_power_limit",
                                  side_effect=AssertionError("must not touch power")), \
                mock.patch.object(gpu_unlock, "try_sm_clock",
                                  side_effect=AssertionError("must not touch clocks")), \
                mock.patch("sys.stdin", NoReadStdin()), \
                mock.patch("sys.stdout", stdout):
            rc = cli.main(["gpu-unlock", "--i-accept-the-risk", "--power-limit", "200"])
        self.assertEqual(rc, 0)
        out = stdout.getvalue()
        self._assert_no_run_commands(out)
        self.assertIn("Per-GPU, per-component update details:", out)
        self.assertIn("Command-line request: --power-limit 200 W", out)


if __name__ == "__main__":
    unittest.main()
