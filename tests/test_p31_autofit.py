"""P31-4 tests: the auto-fit planner (autofit.py) against the verified
Laplace Inkling rows, plus small and huge fake models, the measured
check seam, the launch argv and the plain-words rendering.

The Inkling facts and the measured outcomes come from the verified run
folder p31d-inkling-fit-20261214-033040 (Dec 14): the plan's top pick
must land in the measured top group (--n-cpu-moe 4 to 6 with q8_0 KV or
dio), the old 22-layer layout must rank low, and the -c 4096 -ot 22-23
q8_0 candidate must come out "does not fit"."""
import unittest

from saint_observer import autofit, memory_cap

GIB = float(1 << 30)
MIB = float(1 << 20)

VRAM_TOTAL_MIB = 16311.0          # the 16 GB card on Laplace
TOTAL_RAM_MIB = 15078.0           # Laplace RAM; hard ceiling 14.0 GiB


def inkling_facts():
    """The verified Inkling-2-Mini IQ4_NL facts (p31d run folder):
    24 layers, experts 0.53 GiB each on layers 0-19 and 1.01 GiB on
    20-23, other 1.69 GiB, loop layers 6-18 running 3 passes."""
    layers = []
    for i in range(24):
        layers.append({
            "index": i,
            "expert_bytes": (0.53 if i < 20 else 1.01) * GIB,
            "passes": 3 if 6 <= i < 19 else 1,
        })
    return {"name": "Inkling-2-Mini-IQ4_NL.gguf",
            "path": "/models/Inkling-2-Mini-IQ4_NL.gguf",
            "file_bytes": int(16.42 * GIB),
            "other_bytes": 1.69 * GIB,
            "layers": layers,
            "looped": True,
            "loop": {"start": 6, "end": 19, "count": 3},
            "kv": {"layers": 24, "kv_heads": 2, "head_dim": 128,
                   "guessed": False}}


def spec_ncmoe(n, kv="f16", ctx=8192, lm="mmap", batch=None):
    return {"style": "--n-cpu-moe", "cpu_layers": list(range(n)),
            "n_cpu_moe": n, "kv": kv, "context": ctx, "load_mode": lm,
            "batch": batch}


def spec_ot(cpu_layers, kv="f16", ctx=8192, lm="mmap", batch=None):
    return {"style": "-ot", "cpu_layers": list(cpu_layers),
            "n_cpu_moe": None, "kv": kv, "context": ctx,
            "load_mode": lm, "batch": batch}


def ev(facts, spec, cap=14.0):
    return autofit.evaluate(facts, spec, VRAM_TOTAL_MIB, cap)


class TestKvAndVramEstimates(unittest.TestCase):
    def test_kv_hand_computed(self):
        f = inkling_facts()
        # f16: 2 x 24 layers x 2 heads x 128 dim x 8192 ctx x 2 bytes
        # = 201326592 bytes = 192 MiB
        self.assertAlmostEqual(autofit.kv_mib(f, "f16", 8192), 192.0)
        # q8_0 at half the context: 192 x 0.53 / 2 = 50.88
        self.assertAlmostEqual(autofit.kv_mib(f, "q8_0", 4096), 50.88)
        self.assertAlmostEqual(autofit.kv_mib(f, "q4_0", 8192), 67.2)
        with self.assertRaises(ValueError):
            autofit.kv_mib(f, "nvfp4", 8192)

    def test_fit_classification_matches_the_measured_rows(self):
        f = inkling_facts()
        fits = [
            spec_ncmoe(8),                                   # R01
            spec_ncmoe(6),                                   # R02
            spec_ncmoe(4, kv="q8_0"),                        # R03 (best)
            spec_ot(range(20, 24)),                          # R04
            spec_ot(range(20, 24), kv="q8_0"),               # R05
            spec_ncmoe(6, lm="dio"),                         # R08
            spec_ot(range(20, 24), lm="dio"),                # R09
            spec_ot(range(20, 24), lm="none"),               # R10
            spec_ot(range(20, 24), batch=2048),              # R11
        ]
        for spec in fits:
            got = ev(f, spec)
            self.assertTrue(got["fits"], (spec, got["reasons"]))
        # R07: -c 4096 -ot 22-23 q8_0 failed to create its context
        r07 = ev(f, spec_ot([22, 23], kv="q8_0", ctx=4096))
        self.assertFalse(r07["fits"])
        self.assertTrue(any("VRAM" in r for r in r07["reasons"]))


class TestPlanAgainstMeasuredRows(unittest.TestCase):
    def setUp(self):
        self.facts = inkling_facts()
        self.plan = autofit.plan(self.facts, VRAM_TOTAL_MIB, 14.0,
                                 total_ram_mib=TOTAL_RAM_MIB)

    def test_top_pick_is_in_the_measured_top_group(self):
        top = self.plan["top"]
        self.assertEqual(top["style"], "--n-cpu-moe")
        self.assertIn(top["spec"]["n_cpu_moe"], (4, 5, 6))
        self.assertTrue(top["kv"] == "q8_0"
                        or top["load_mode"] == "dio")
        self.assertEqual(top["kv"], "q8_0")
        self.assertEqual(top["load_mode"], "mmap")

    def test_best_is_ncmoe4_q8(self):
        top = self.plan["top"]
        self.assertEqual(top["spec"]["n_cpu_moe"], 4)
        self.assertEqual(top["kv"], "q8_0")
        self.assertEqual(top["kv_label"], "changes output")
        self.assertEqual(self.plan["split"],
                         "20 expert layers on the GPU, 4 on the CPU")
        # f16 at n-cpu-moe 4 is just over the limit, matching the
        # measured window where the q8_0 KV bought the extra layers
        ids = [(c["spec"].get("n_cpu_moe"), c["kv"])
               for c in self.plan["candidates"]]
        self.assertNotIn((4, "f16"), ids)

    def test_old_22_layer_layout_is_rejected_or_ranks_low(self):
        # at the 14 GiB setting it is over the memory setting, like the
        # measured row the watchdog stopped
        r22 = ev(self.facts, spec_ncmoe(22))
        self.assertFalse(r22["fits"])
        self.assertTrue(any("memory setting" in r
                            for r in r22["reasons"]))
        fitting_styles = [c["spec"].get("n_cpu_moe")
                          for c in self.plan["candidates"]]
        self.assertNotIn(22, fitting_styles)
        # with a huge memory setting it fits but ranks near the bottom
        fitting, _ = autofit.candidates(self.facts, VRAM_TOTAL_MIB, 64.0)
        slow = [c for c in fitting
                if c["spec"].get("n_cpu_moe") == 22
                and c["load_mode"] == "mmap" and c["kv"] == "f16"
                and c["context"] == 8192]
        self.assertTrue(slow)
        for c in slow:
            self.assertLess(c["est_tps"],
                            self.plan["top"]["est_tps"] / 4)

    def test_dio_wins_when_ram_is_tight(self):
        plan = autofit.plan(self.facts, VRAM_TOTAL_MIB, 6.0,
                            total_ram_mib=TOTAL_RAM_MIB)
        self.assertTrue(plan["fits"])
        self.assertEqual(plan["top"]["load_mode"], "dio")
        self.assertEqual(plan["top"]["spec"]["n_cpu_moe"], 4)
        # dio at n-cpu-moe 4: 4.5 + 0.5 x 2.12 = 5.56 GiB, under 6
        self.assertAlmostEqual(plan["top"]["ram_gib"], 5.56, places=2)

    def test_ram_and_vram_estimates_near_the_measured_peaks(self):
        top = self.plan["top"]
        # measured: VRAM peak 15804 MiB, cgroup peak 10.67 GiB
        self.assertGreater(top["vram_mib"], 14000)
        self.assertLess(top["vram_mib"], 16100)
        self.assertGreater(top["ram_gib"], 9.0)
        self.assertLess(top["ram_gib"], 12.0)


class TestSmallAndHugeModels(unittest.TestCase):
    def small_facts(self):
        return {"name": "small.gguf", "file_bytes": int(2.5 * GIB),
                "other_bytes": 0.5 * GIB,
                "layers": [{"index": i, "expert_bytes": 0.5 * GIB,
                            "passes": 1} for i in range(4)],
                "looped": False,
                "loop": {"start": None, "end": None, "count": None},
                "kv": {"layers": 4, "kv_heads": 4, "head_dim": 128,
                       "guessed": False}}

    def test_small_model_runs_fully_on_the_gpu(self):
        plan = autofit.plan(self.small_facts(), VRAM_TOTAL_MIB, 14.0)
        self.assertTrue(plan["fits"])
        self.assertEqual(plan["top"]["spec"]["n_cpu_moe"], 0)
        self.assertEqual(plan["split"],
                         "4 expert layers on the GPU, 0 on the CPU")
        self.assertIn("estimated", plan["top"]["speed_basis"])

    def test_huge_model_says_over_the_limit_with_fixes(self):
        facts = {"name": "huge.gguf", "file_bytes": int(95 * GIB),
                 "other_bytes": 5.0 * GIB,
                 "layers": [{"index": i, "expert_bytes": 3.0 * GIB,
                             "passes": 1} for i in range(30)],
                 "looped": False,
                 "loop": {"start": None, "end": None, "count": None},
                 "kv": {"layers": 30, "kv_heads": 4, "head_dim": 128,
                        "guessed": False}}
        plan = autofit.plan(facts, VRAM_TOTAL_MIB, 10.0,
                            total_ram_mib=TOTAL_RAM_MIB)
        self.assertFalse(plan["fits"])
        over = plan["over_limit"]
        self.assertIn("over the limit", over["message"])
        fixes = " ".join(over["fixes"])
        self.assertIn("smaller quant", fixes)
        self.assertIn("lower context", fixes)
        self.assertIn("14.0 GiB", fixes)     # the hard ceiling on 15078
        text = "\n".join(autofit.render_plan(plan))
        self.assertIn("over the limit", text)
        self.assertIn("ways to make it fit", text)


class TestMeasuredCheck(unittest.TestCase):
    def test_confirm_keeps_the_fastest_measured(self):
        plan = autofit.plan(inkling_facts(), VRAM_TOTAL_MIB, 14.0)
        speeds = iter([40.0, 55.0, 45.0])
        runner = lambda cand: {"decode_tps": next(speeds)}
        plan = autofit.confirm(plan, runner=runner, keep=3)
        self.assertEqual(plan["top"]["est_tps"], 55.0)
        self.assertIn("verified", plan["top"]["speed_basis"])
        self.assertIn("measured", plan["measured_check"])

    def test_confirm_without_runner_keeps_estimates(self):
        plan = autofit.plan(inkling_facts(), VRAM_TOTAL_MIB, 14.0)
        before = plan["top"]["est_tps"]
        plan = autofit.confirm(plan, runner=None)
        self.assertEqual(plan["top"]["est_tps"], before)
        self.assertIn("estimated", plan["top"]["speed_basis"])


class TestLaunchArgv(unittest.TestCase):
    def test_scope_and_split_in_one_argv(self):
        plan = autofit.plan(inkling_facts(), VRAM_TOTAL_MIB, 14.0)
        launch = autofit.launch_argv(plan["top"], plan["model"],
                                     TOTAL_RAM_MIB, saved_cap_gib=None)
        argv = launch["argv"]
        self.assertEqual(argv[:3], ["systemd-run", "--user", "--scope"])
        self.assertIn("MemoryMax=13G", argv)
        self.assertIn("llama-server", argv)
        self.assertIn("--n-cpu-moe", argv)
        self.assertEqual(argv[argv.index("--n-cpu-moe") + 1], "4")
        self.assertIn("-ctk", argv)
        self.assertIn("approval", launch["approval"])

    def test_saved_half_gib_setting_reaches_the_scope(self):
        plan = autofit.plan(inkling_facts(), VRAM_TOTAL_MIB, 12.5)
        launch = autofit.launch_argv(plan["top"], plan["model"],
                                     TOTAL_RAM_MIB, saved_cap_gib=12.5)
        self.assertIn("MemoryMax=12800M", launch["argv"])
        self.assertEqual(launch["cap_gib"], 12.5)


class TestRender(unittest.TestCase):
    def test_plain_words_and_labels(self):
        plan = autofit.plan(inkling_facts(), VRAM_TOTAL_MIB, 14.0,
                            total_ram_mib=TOTAL_RAM_MIB)
        text = "\n".join(autofit.render_plan(plan))
        for needle in ("what it does", "the split",
                       "20 expert layers on the GPU, 4 on the CPU",
                       "changes output", "estimated", "VRAM", "RAM"):
            self.assertIn(needle, text)
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)

    def test_lay_terms_complete(self):
        for field in ("what", "pros", "cons", "who"):
            self.assertGreater(len(autofit.LAY_AUTOFIT[field]), 24)


class TestFactsFromGguf(unittest.TestCase):
    def test_facts_from_a_fake_header(self):
        def fake_parse(path):
            tensors = []
            off = 0
            for i in range(3):
                for name in ("ffn_gate_exps", "ffn_up_exps"):
                    tensors.append({"name": "blk.%d.%s.weight" % (i, name),
                                    "dims": [32768], "ggml_type": 8,
                                    "offset": off})
                    off += 34816
            tensors.append({"name": "token_embd.weight", "dims": [512],
                            "ggml_type": 1, "offset": off})
            return {"version": 3, "tensor_count": len(tensors),
                    "metadata": {
                        "general.architecture": "inkling_loop",
                        "inkling_loop.block_count": 3,
                        "inkling_loop.loop.start": 1,
                        "inkling_loop.loop.end": 3,
                        "inkling_loop.loop.count": 3,
                        "inkling_loop.attention.head_count_kv": 2,
                        "inkling_loop.attention.key_length": 128,
                    },
                    "tensors": tensors, "alignment": 32,
                    "data_offset": 1000,
                    "file_size": 1000 + off + 1024}

        facts = autofit.model_facts_from_gguf("/x/m.gguf",
                                              parse=fake_parse)
        self.assertTrue(facts["looped"])
        self.assertEqual(len(facts["layers"]), 3)
        self.assertEqual(facts["layers"][0]["expert_bytes"], 2 * 34816)
        self.assertEqual(facts["layers"][0]["passes"], 1)
        self.assertEqual(facts["layers"][1]["passes"], 3)
        self.assertEqual(facts["layers"][2]["passes"], 3)
        self.assertEqual(facts["other_bytes"], 1024)
        self.assertEqual(facts["kv"]["kv_heads"], 2)
        self.assertEqual(facts["kv"]["head_dim"], 128)

    def test_dense_file_refused(self):
        def fake_parse(path):
            return {"version": 3, "tensor_count": 1,
                    "metadata": {"general.architecture": "llama"},
                    "tensors": [{"name": "blk.0.ffn_gate.weight",
                                 "dims": [512], "ggml_type": 1,
                                 "offset": 0}],
                    "alignment": 32, "data_offset": 1000,
                    "file_size": 2024}
        # Dense model: no expert tensors. Returns facts dict instead of raising.
        facts = autofit.model_facts_from_gguf("/x/dense.gguf",
                                              parse=fake_parse)
        self.assertIn("layers", facts)
        self.assertEqual(len(facts["layers"]), 1)
        self.assertEqual(facts["layers"][0]["expert_bytes"], 0)
        # _merge_ranges computes tensor data size: 512 elements × 2 bytes (F32) = 1024
        self.assertEqual(facts["other_bytes"], 1024)
        self.assertEqual(facts["name"], "dense.gguf")

    def test_dense_model_auto_fit_facts(self):
        # Dense model facts flow through the planner without error.
        def fake_parse(path):
            return {"version": 3, "tensor_count": 1,
                    "metadata": {"general.architecture": "llama"},
                    "tensors": [{"name": "blk.0.ffn_gate.weight",
                                 "dims": [512], "ggml_type": 1,
                                 "offset": 0}],
                    "alignment": 32, "data_offset": 1000,
                    "file_size": 2024}
        facts = autofit.model_facts_from_gguf("/x/dense.gguf",
                                              parse=fake_parse)
        # Single dummy layer with 0 expert bytes
        self.assertEqual(len(facts["layers"]), 1)
        self.assertEqual(facts["layers"][0]["expert_bytes"], 0)
        # _merge_ranges computes tensor data size: 512 elements × 2 bytes (F32) = 1024
        self.assertEqual(facts["other_bytes"], 1024)
        # KV facts are populated from metadata
        self.assertIn("kv", facts)


def dense_facts():
    """Dense model facts: single layer, 0 expert bytes, all bytes in other_bytes."""
    return {"name": "dense.gguf", "file_bytes": 2024, "other_bytes": 2024,
            "layers": [{"index": 0, "expert_bytes": 0, "passes": 1}],
            "looped": False, "loop": {"start": None, "end": None, "count": None},
            "kv": {"layers": 1, "kv_heads": 4, "head_dim": 128, "guessed": False}}


class TestDenseModelAutoFit(unittest.TestCase):
    def test_dense_plan_uses_advice_without_moe_estimates(self):
        plan = autofit.plan(dense_facts(), VRAM_TOTAL_MIB, 14.0)
        self.assertIsNone(plan["fits"])
        self.assertIsNone(plan["top"])
        self.assertEqual(plan["candidates"], [])
        text = "\n".join(autofit.render_plan(plan))
        self.assertIn("dense model advice only", text)
        self.assertIn("fit is not assessed", text)
        self.assertIn("no speedup is estimated or claimed", text)

    def test_dense_advice_uses_actual_dense_options(self):
        huge = {"name": "huge-dense.gguf", "file_bytes": int(95 * GIB),
                "other_bytes": int(90 * GIB),
                "layers": [{"index": 0, "expert_bytes": 0, "passes": 1}],
                "looped": False, "loop": {"start": None, "end": None, "count": None},
                "kv": {"layers": 96, "kv_heads": 4, "head_dim": 128, "guessed": False}}
        plan = autofit.plan(huge, VRAM_TOTAL_MIB, 14.0,
                            total_ram_mib=TOTAL_RAM_MIB)
        text = "\n".join(autofit.render_plan(plan))
        self.assertIn("smaller quant", text)
        self.assertIn("has not checked whether a matching file exists", text)
        self.assertIn("-ngl N", text)
        self.assertIn("remaining dense layers run on the CPU", text)
        self.assertIn("-c N", text)
        self.assertNotIn("use --n-cpu-moe", text)
        self.assertIn("--n-cpu-moe is for MoE models, not dense offload", text)
        self.assertNotIn("expert layers", text)
        self.assertNotIn("tok/s", text)
        self.assertNotIn("p31d", text)

    def test_dense_candidate_evaluation_is_rejected(self):
        f = dense_facts()
        spec = {"style": "--n-cpu-moe", "cpu_layers": [],
                "n_cpu_moe": 0, "kv": "f16", "context": 8192,
                "load_mode": "mmap", "batch": None}
        with self.assertRaisesRegex(ValueError, "do not use MoE"):
            autofit.evaluate(f, spec, VRAM_TOTAL_MIB, 14.0)

    def test_dense_candidates_do_not_generate_moe_placements(self):
        f = dense_facts()
        fitting, rejected = autofit.candidates(f, VRAM_TOTAL_MIB, 14.0)
        self.assertEqual(fitting, [])
        self.assertEqual(rejected, [])


if __name__ == "__main__":
    unittest.main()
