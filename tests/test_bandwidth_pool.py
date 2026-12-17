"""Tests for saint_observer.bandwidth_pool.

Pure computation only; the SIMD tests pass explicit CPU flags so nothing
depends on the host processor. Nothing is deleted.
"""
import contextlib
import io
import json
import unittest
from unittest import mock

from saint_observer import bandwidth_pool as bp
from saint_observer import cli
from saint_observer import oslayer, silicon_probe


LINUX_SILICON_SENSOR = {
    "os": "linux",
    "features": {"idle_hardware_probe": True, "optane_numa": True},
}


class TestLayTerms(unittest.TestCase):
    def test_lay_has_exactly_what_pros_cons_who(self):
        self.assertEqual(set(bp.BANDWIDTH_POOL_LAY), {"what", "pros", "cons", "who"})
        for key in ("what", "pros", "cons", "who"):
            self.assertIsInstance(bp.BANDWIDTH_POOL_LAY[key], str)
            self.assertGreaterEqual(len(bp.BANDWIDTH_POOL_LAY[key].strip()), 24)


class TestPcieBandwidth(unittest.TestCase):
    def test_gen4_x8_is_about_15_75(self):
        self.assertAlmostEqual(bp.pcie_bandwidth_gbs(4, 8), 15.752)

    def test_scales_with_lanes_and_gen(self):
        self.assertAlmostEqual(bp.pcie_bandwidth_gbs(4, 16),
                               2 * bp.pcie_bandwidth_gbs(4, 8))
        self.assertGreater(bp.pcie_bandwidth_gbs(5, 8),
                           bp.pcie_bandwidth_gbs(4, 8))

    def test_rejects_unknown_gen_or_lanes(self):
        with self.assertRaises(ValueError):
            bp.pcie_bandwidth_gbs(6, 8)
        with self.assertRaises(ValueError):
            bp.pcie_bandwidth_gbs(4, 3)


class TestDecodeBounds(unittest.TestCase):
    def test_stream_vs_cpu_compute(self):
        # 1 GB of expert bytes per token, 48 layers, hidden 2048 f16.
        r = bp.decode_bounds(15.752, 448.0, 72.0, 1e9, 2048, cpu_layers=48)
        self.assertAlmostEqual(r["stream"]["tok_per_s"], 15.752)
        self.assertEqual(r["stream"]["bottleneck"], "pcie")
        # DDR5 feeds 72 GB/s; the activation traffic is tiny, so DDR5 binds.
        self.assertAlmostEqual(r["cpu_compute"]["tok_per_s"], 72.0)
        self.assertEqual(r["cpu_compute"]["bottleneck"], "ddr5")
        self.assertEqual(r["best_scheme"], "cpu_compute")
        self.assertEqual(r["best_tok_per_s"], 72.0)
        self.assertGreater(r["vram_tok_per_s_if_resident"], 400.0)

    def test_cpu_compute_pcie_bound_when_activations_dominate(self):
        # Enormous hidden size makes activations the PCIe bottleneck.
        r = bp.decode_bounds(15.752, 448.0, 72.0, 1e6, 10_000_000,
                             cpu_layers=48)
        self.assertEqual(r["cpu_compute"]["bottleneck"], "pcie")
        self.assertEqual(r["best_scheme"], "stream")

    def test_validation(self):
        with self.assertRaises(ValueError):
            bp.decode_bounds(0, 448.0, 72.0, 1e9, 2048)
        with self.assertRaises(ValueError):
            bp.decode_bounds(15.0, 448.0, 72.0, -1, 2048)
        with self.assertRaises(ValueError):
            bp.decode_bounds(15.0, 448.0, 72.0, 1e9, 2048,
                             activation_factor=0)


class TestPlanSplit(unittest.TestCase):
    KW = dict(pcie_gbs=15.752, vram_gbs=448.0, ram_gbs=72.0,
              expert_bytes_per_token=1.2e9, expert_layer_mib=150.0,
              n_moe_layers=48, hidden_size=2048)

    def test_zero_budget_forces_all_cpu(self):
        r = bp.plan_split(vram_budget_mib=0, **self.KW)
        self.assertEqual(r["max_gpu_layers_in_budget"], 0)
        self.assertEqual(len(r["candidates"]), 1)
        best = r["best"]
        self.assertEqual(best["gpu_layers"], 0)
        self.assertEqual(best["cpu_layers"], 48)
        self.assertEqual(best["cpu_scheme"], "cpu_compute")
        self.assertEqual(best["bottleneck"], "ddr5")

    def test_huge_budget_pools_everything(self):
        r = bp.plan_split(vram_budget_mib=1_000_000, **self.KW)
        best = r["best"]
        # With no VRAM constraint the pooled mix beats the GPU alone.
        self.assertGreaterEqual(best["tok_per_s"], 448e9 / 1.2e9)

    def test_slow_ram_and_pcie_force_everything_on_gpu(self):
        r = bp.plan_split(vram_budget_mib=1_000_000,
                          **dict(self.KW, ram_gbs=1.0, pcie_gbs=0.1))
        best = r["best"]
        self.assertEqual(best["cpu_layers"], 0)
        self.assertEqual(best["cpu_scheme"], "none")
        self.assertEqual(best["bottleneck"], "vram")
        self.assertAlmostEqual(best["tok_per_s"], 448e9 / 1.2e9)

    def test_realistic_budget_picks_a_mix(self):
        r = bp.plan_split(vram_budget_mib=4000, **self.KW)
        self.assertEqual(r["max_gpu_layers_in_budget"], 26)
        self.assertEqual(len(r["candidates"]), 27)
        best = r["best"]
        self.assertGreaterEqual(best["gpu_layers"], 0)
        self.assertLessEqual(best["gpu_layers"], 26)
        # The best split beats (or ties) the all-CPU bound.
        all_cpu = r["candidates"][0]
        self.assertGreaterEqual(best["tok_per_s"], all_cpu["tok_per_s"])

    def test_split_validation(self):
        with self.assertRaises(ValueError):
            bp.plan_split(vram_budget_mib=-1, **self.KW)
        with self.assertRaises(ValueError):
            bp.plan_split(vram_budget_mib=100, n_moe_layers=0,
                          **{k: v for k, v in self.KW.items()
                             if k != "n_moe_layers"})


class TestSimdAdvisor(unittest.TestCase):
    def test_avx512_vnni_wins(self):
        r = bp.simd_advisor(flags={"avx512f", "avx512_vnni", "avx2"})
        self.assertTrue(r["avx512"])
        self.assertTrue(r["avx512_vnni"])
        self.assertEqual(r["best_path"], "avx512_vnni")

    def test_avx512_without_vnni(self):
        r = bp.simd_advisor(flags={"avx512f", "avx2"})
        self.assertEqual(r["best_path"], "avx512")

    def test_avx2_only(self):
        r = bp.simd_advisor(flags={"avx2", "sse4_2"})
        self.assertFalse(r["avx512"])
        self.assertEqual(r["best_path"], "avx2")

    def test_scalar_fallback(self):
        r = bp.simd_advisor(flags={"sse2"})
        self.assertEqual(r["best_path"], "scalar")

    def test_empty_flags(self):
        r = bp.simd_advisor(flags=set())
        self.assertEqual(r["best_path"], "scalar")

    def test_bytes_per_weight(self):
        r = bp.simd_advisor(flags={"avx2"})
        bpw = r["bytes_per_weight"]
        self.assertAlmostEqual(bpw["ternary_1_58bit"], 1.58 / 8, places=4)
        self.assertEqual(bpw["two_bit_pack"], 0.25)
        self.assertEqual(bpw["q4"], 0.5)
        self.assertLess(bpw["ternary_1_58bit"], bpw["q4"])

    def test_cpu_flags_from_text(self):
        text = "processor\t: 0\nflags\t\t: fpu avx2 avx512f avx512_vnni\n"
        flags = bp.cpu_flags(text)
        self.assertIn("avx512_vnni", flags)
        self.assertEqual(bp.cpu_flags(""), set())
        r = bp.simd_advisor(flags=bp.cpu_flags("flags: avx2\n"))
        self.assertEqual(r["best_path"], "avx2")


class TestPlanAndRender(unittest.TestCase):
    def test_plan_defaults(self):
        p = bp.plan(flags={"avx2"})
        d = p.to_dict()
        self.assertTrue(d["advice_only"])
        self.assertEqual(d["links"]["pcie_gbs"], 15.752)
        self.assertAlmostEqual(d["links"]["ram_gbs"], 72.0)
        self.assertEqual(d["links"]["vram_gbs"], 448.0)
        self.assertIn("best", d["split"])
        self.assertEqual(set(d["lay"]), {"what", "pros", "cons", "who"})

    def test_render_text_has_lay_lines(self):
        text = bp.render_text(bp.plan(flags={"avx512f", "avx512_vnni"}))
        for label in ("what:", "pros:", "cons:", "who:", "advice only"):
            self.assertIn(label, text)
        self.assertIn("best split:", text)
        self.assertIn("AVX-512 VNNI yes", text)
        self.assertIn("bytes per weight", text)

    def test_render_json_round_trips(self):
        d = json.loads(bp.render_json(bp.plan(pcie_gen=5, pcie_lanes=16,
                                              flags={"avx2"})))
        self.assertEqual(d["links"]["pcie_gen"], 5)
        self.assertEqual(d["simd"]["best_path"], "avx2")


class TestCli(unittest.TestCase):
    def _run(self, argv):
        buf, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            code = cli.main(argv)
        return code, buf.getvalue(), err.getvalue()

    def test_cli_text(self):
        code, out, _ = self._run(["bandwidth-pool"])
        self.assertEqual(code, 0)
        self.assertIn("advice only", out)
        self.assertIn("bottleneck", out)

    def test_cli_json(self):
        code, out, _ = self._run(["bandwidth-pool", "--pcie-gen", "4",
                                  "--pcie-lanes", "8", "--vram-gbs", "448",
                                  "--ram-gbs", "72", "--nvme-gbs", "7",
                                  "--vram-budget-mib", "4000", "--json"])
        self.assertEqual(code, 0)
        d = json.loads(out)
        self.assertTrue(d["advice_only"])
        self.assertIn(d["split"]["best"]["bottleneck"],
                      ("vram", "pcie", "ddr5"))

    def test_cli_bad_gen_exits_2(self):
        code, _, err = self._run(["bandwidth-pool", "--pcie-gen", "7"])
        self.assertEqual(code, 2)
        self.assertIn("error:", err)


class TestSiliconSection(unittest.TestCase):
    """Heterogeneous silicon tiers wired into the plan; fixture probe, no host tools."""

    PROBE = {
        "platform": "linux", "swaps": [], "notes": [],
        "disks": [
            {"name": "nvme1n1", "model": "INTEL MEMPEK1J016GAD", "size_bytes": 14403239936,
             "rotational": False, "transport": "nvme", "class": "optane", "in_swap": False},
            {"name": "nvme0n1", "model": "Patriot P400L 1000GB", "size_bytes": 1000204886016,
             "rotational": False, "transport": "nvme", "class": "nvme", "in_swap": False},
        ],
        "gpus": [
            {"card": "card0", "driver": "amdgpu", "vendor": "amd", "kind": "integrated",
             "name": "AMD Radeon 610M (Granite Ridge iGPU)", "device_id": "13c0"},
            {"card": "card1", "driver": "nvidia", "vendor": "nvidia", "kind": "discrete",
             "name": "NVIDIA GeForce RTX 5060 Ti", "device_id": "2d04"},
        ],
    }

    def test_every_tier_recommendation_has_lay_terms(self):
        sec = bp.silicon_section(self.PROBE, sensor=LINUX_SILICON_SENSOR)
        tiers = [r["tier"] for r in sec["recommendations"]]
        self.assertEqual(tiers, ["optane_cold_experts", "nvme_cold_experts", "igpu_draft"])
        for r in sec["recommendations"]:
            self.assertEqual(set(r["lay"]), {"what", "pros", "cons", "who"})
            for v in r["lay"].values():
                self.assertGreaterEqual(len(v.strip()), 40)

    def test_igpu_carries_ddr_contention_warning(self):
        sec = bp.silicon_section(self.PROBE, sensor=LINUX_SILICON_SENSOR)
        ig = [r for r in sec["recommendations"] if r["tier"] == "igpu_draft"][0]
        self.assertIn("DDR", ig["warning"])

    def test_plan_includes_silicon_in_json_and_text(self):
        p = bp.plan(silicon=bp.silicon_section(
            self.PROBE, sensor=LINUX_SILICON_SENSOR))
        d = json.loads(bp.render_json(p))
        self.assertEqual(d["silicon"]["summary"]["optane_drives"], 1)
        text = bp.render_text(p)
        self.assertIn("silicon: 1 discrete GPU(s), 1 integrated GPU(s), 1 Optane drive(s), 1 other NVMe drive(s)", text)
        self.assertTrue(text.rstrip().endswith("touches the GPU"))

    def test_injected_probe_cannot_bypass_unknown_or_unsupported_os(self):
        for sensor in (
                {"os": "linux", "features": {"idle_hardware_probe": True,
                                                "optane_numa": "unknown"}},
                {"os": "windows", "features": {}}):
            with self.subTest(sensor=sensor):
                section = bp.silicon_section(self.PROBE, sensor=sensor)
                self.assertEqual(section["status"], "unknown")
                self.assertEqual(section["recommendations"], [])
                self.assertTrue(any("no hardware tier is recommended" in line
                                    for line in section["lines"]))

    def test_unknown_linux_support_does_not_run_silicon_probe(self):
        sensor = {"os": "linux", "features": {"idle_hardware_probe": "unknown",
                                                "optane_numa": True}}
        with mock.patch.object(silicon_probe, "probe",
                               side_effect=AssertionError("must not probe")):
            section = bp.silicon_section(sensor=sensor)
        self.assertEqual(section["status"], "unknown")
        self.assertEqual(section["recommendations"], [])
        self.assertIn(oslayer.UNKNOWN_PHRASE, "\n".join(section["lines"]))

    def test_plan_without_silicon_is_unchanged_arithmetic(self):
        self.assertEqual(bp.plan().to_dict()["silicon"], {})


if __name__ == "__main__":
    unittest.main()
