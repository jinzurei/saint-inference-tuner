"""Regression tests for the seven bugs the live ladder + recommender run of
2026-12-11 exposed (bench/ladder_live/out-20261211-004919). Behavior-level,
fake inputs only: no GPU, no network, no model server, no real detection.
"""
import os
import sys
import unittest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import engine_recommender, engines, speed_ladder
from saint_observer.ladder_defaults import laplace_current, laplace_upgrades
from saint_observer.speed_ladder import MIB, memory_fit

MIB_F = float(MIB)

# The live machine: 16311 MiB VRAM, 15078 MiB RAM; the Q4_K_M file is
# 36007915136 bytes (34339 MiB) on disk, larger than VRAM+RAM.
MACHINE = {"gpu_name": "NVIDIA GeForce RTX 5060 Ti", "vram_mb": 16311,
           "ram_mb": 15078}
MODEL = {"format": "gguf", "file_name": "Qwen4-35B-A3B-Q4_K_M.gguf",
         "name": "Qwen4-35B-A3B", "architecture": "qwen4exp",
         "quant": "Q4_K_M", "file_size": 36007915136,
         "unique_total_b": 35996910080, "unique_expert_b": 19503513600,
         "looped": False}
DETECTED = {
    "llama.cpp": {"name": "llama.cpp", "engine": "llama.cpp",
                  "installed": True, "install_hint": None},
    "llama.cpp-crossover": {"name": "llama.cpp-crossover",
                            "engine": "llama.cpp-crossover",
                            "installed": True, "install_hint": None},
}


class TestQuantLabel(unittest.TestCase):
    def test_q4_k_m_file_type_and_filename_label_as_q4_k_m(self):
        # Bug 1: file_type 15 (MOSTLY_Q4_K_M) was mapped through the GGML
        # tensor enum and came out as Q8_K.
        def fake_parse(path):
            return {"metadata": {"general.architecture": "qwen4exp",
                                 "general.file_type": 15},
                    "file_size": 36007915136}

        def fake_unique(path):
            return {"total": 35996910080, "expert": 19503513600}

        facts = engine_recommender.model_facts_from_gguf(
            "/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf",
            parse=fake_parse, unique=fake_unique)
        self.assertEqual(facts["quant"], "Q4_K_M")

        # header silent: the file name carries the quant
        def no_ft_parse(path):
            return {"metadata": {"general.architecture": "qwen4exp"},
                    "file_size": 36007915136}

        facts = engine_recommender.model_facts_from_gguf(
            "/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf",
            parse=no_ft_parse, unique=fake_unique)
        self.assertEqual(facts["quant"], "Q4_K_M")


class TestRunningSetupFits(unittest.TestCase):
    def test_observed_running_engine_is_never_marked_as_not_fitting(self):
        # Bug 2: the 34.3 GB file exceeds VRAM+RAM on paper, yet Saint
        # measured the setup running, so the row must say it fits.
        result = engine_recommender.recommend(
            MACHINE, MODEL, detected=DETECTED,
            measured_current={"prompt_tps": 331.0, "decode_tps": 33.7})
        row = next(r for r in result["engine_rows"] if r["engine"] == "llama.cpp")
        self.assertEqual(row["memory_fit"]["verdict"], "yes")
        self.assertIn("running", row["memory_fit"]["detail"])

    def test_fit_uses_real_file_bytes_not_a_doubled_count(self):
        # Bug 2 (size side): a doubled unique-byte sum must not inflate the
        # model size; the check uses the real on-disk file bytes.
        doubled = dict(MODEL, unique_total_b=2 * MODEL["file_size"])
        result = engine_recommender.recommend(MACHINE, doubled,
                                              detected=DETECTED)
        row = next(r for r in result["engine_rows"]
                   if r["engine"] == "llama.cpp-crossover")
        self.assertIn("model %d MiB" % (MODEL["file_size"] // MIB),
                      row["memory_fit"]["detail"])
        self.assertNotIn("%d MiB" % (2 * MODEL["file_size"] // MIB),
                         row["memory_fit"]["detail"])


class TestVramFitBasis(unittest.TestCase):
    def test_total_vram_minus_reserve_basis_is_used_and_labeled(self):
        # Bug 3: free VRAM was sampled while the model server held the card
        # (1422 MiB free), so the 3 GiB expert cache row said no fit.
        memory = {"free_vram_bytes": 1422 * MIB,
                  "free_ram_bytes": 7372 * MIB,
                  "total_vram_bytes": 16311 * MIB}
        fit = memory_fit(needs_vram_bytes=3072 * MIB, memory=memory)
        self.assertEqual(fit["verdict"], "yes")
        self.assertIn("total", fit["detail"])
        self.assertIn("reserve", fit["detail"])

    def test_server_held_vram_basis_is_used_and_labeled(self):
        memory = {"free_vram_bytes": 1422 * MIB,
                  "server_vram_bytes": 14889 * MIB}
        fit = memory_fit(needs_vram_bytes=3072 * MIB, memory=memory)
        self.assertEqual(fit["verdict"], "yes")
        self.assertIn("held by the model server", fit["detail"])

    def test_free_only_basis_still_applies_and_is_labeled(self):
        memory = {"free_vram_bytes": 1422 * MIB}
        fit = memory_fit(needs_vram_bytes=3072 * MIB, memory=memory)
        self.assertEqual(fit["verdict"], "no")
        self.assertIn("free", fit["detail"])


class TestDraftRowsLeavePromptAlone(unittest.TestCase):
    def test_ngram_mod_changes_decode_only(self):
        # Bug 4: the ngram-mod row claimed a ~1.5x prompt speedup; drafting
        # does not speed up prefill.
        ladder = speed_ladder.build_ladder(laplace_current(), laplace_upgrades())
        cur = ladder["rows"][0]
        row = next(r for r in ladder["rows"] if r.get("upgrade_id") == "ngram-mod")
        self.assertAlmostEqual(row["prompt_tps"]["value"],
                               cur["prompt_tps"]["value"])
        self.assertGreater(row["decode_tps"]["value"],
                           cur["decode_tps"]["value"])
        # no draft row carries a prompt factor at all
        for up in laplace_upgrades():
            if "draft" in up["title"] or "MTP" in up["title"]:
                self.assertIsNone(up.get("factor_prompt"), up["id"])


class TestStackedRowEstimate(unittest.TestCase):
    def test_stacked_row_multiplies_factor_and_absolute_components(self):
        # Bug 5: the stacked row showed no estimate because only factor rows
        # were counted; the measured expert cache row now joins as implied
        # factors. Decode multiplies; prefill moves only via the component
        # that carries a prefill figure.
        ladder = speed_ladder.build_ladder(laplace_current(), laplace_upgrades())
        st = next(r for r in ladder["rows"] if r["kind"] == "stacked")
        self.assertIsNone(st["no_estimate"])
        self.assertEqual(st["shown_as"], "estimate")
        self.assertEqual(st["basis"], "cost model")
        self.assertTrue(st["name"].startswith("stacked: "))
        ngram_fd = 35.8 / 29.4
        cache_fd = 39.1 / 33.7
        cache_fp = 481.9 / 331.0
        self.assertAlmostEqual(st["decode_tps"]["value"],
                               33.7 * ngram_fd * cache_fd, places=2)
        self.assertAlmostEqual(st["prompt_tps"]["value"],
                               331.0 * cache_fp, places=2)
        self.assertIn("unverified", st["note"])


class TestCrossoverRowReusesMeasuredLadderNumbers(unittest.TestCase):
    def test_crossover_row_shows_the_measured_expert_cache_numbers(self):
        # Bug 2 (P13 follow-up): the crossover row said "exceeds VRAM+RAM"
        # and "no estimate possible" even though the expert-cache ladder
        # level (481.9 prompt / 39.1 decode tok/s) was measured on that very
        # build. The row must reuse those numbers, labeled measured, and fit.
        result = engine_recommender.recommend(
            MACHINE, MODEL, detected=DETECTED,
            measured_current=laplace_current(), upgrades=laplace_upgrades())
        row = next(r for r in result["engine_rows"]
                   if r["engine"] == "llama.cpp-crossover")
        self.assertIsNone(row.get("no_estimate"))
        self.assertEqual(row["prompt_tps"], 481.9)
        self.assertEqual(row["decode_tps"], 39.1)
        self.assertEqual(row["basis"], "measured on this machine")
        self.assertEqual(row["memory_fit"]["verdict"], "yes")
        self.assertIn("running", row["memory_fit"]["detail"])

        # the ladder row for the engine shows the same measured numbers
        lrow = next(r for r in result["ladder"]["rows"]
                    if r.get("engine") == "llama.cpp-crossover")
        self.assertEqual(lrow["shown_as"], "measured")
        self.assertAlmostEqual(lrow["decode_tps"]["value"], 39.1)
        self.assertAlmostEqual(lrow["prompt_tps"]["value"], 481.9)
        self.assertEqual(lrow["memory_fit"]["verdict"], "yes")
        self.assertNotIn("exceeds VRAM+RAM", result["text"])

        # a measured engine row is not a timing-plan candidate anymore
        plan_engines = [c["engine"] for c in result["timing_plan"] or ()]
        self.assertNotIn("llama.cpp-crossover", plan_engines)

    def test_cost_model_upgrade_does_not_feed_the_engine_row(self):
        # Only measured absolute numbers qualify; a factor-based cost-model
        # row tagged with an engine must not become the engine's estimate.
        upgrades = [{"id": "x", "title": "x", "engine": "llama.cpp-crossover",
                     "factor_decode": (1.2, 1.2, 1.2), "basis": "cost model"}]
        result = engine_recommender.recommend(
            MACHINE, MODEL, detected=DETECTED,
            measured_current={"prompt_tps": 331.0, "decode_tps": 33.7},
            upgrades=upgrades)
        row = next(r for r in result["engine_rows"]
                   if r["engine"] == "llama.cpp-crossover")
        self.assertTrue(row.get("no_estimate"))


class TestCrossoverTimingPlanFlags(unittest.TestCase):
    def test_crossover_plan_includes_the_expert_cache_flags(self):
        # Bug 6: the planned crossover command left out the expert cache
        # flags, so it would not time the level the ladder describes.
        result = engine_recommender.recommend(
            MACHINE, MODEL, detected=DETECTED,
            measured_current={"prompt_tps": 331.0, "decode_tps": 33.7})
        plan = next(c for c in result["timing_plan"]
                    if c["engine"] == "llama.cpp-crossover")
        argv = plan["launch_config"]
        self.assertEqual(argv[argv.index("--moe-cache-mib") + 1], "3072")
        self.assertEqual(argv[argv.index("--moe-cache-cpu-share") + 1], "0")


class TestDetectedEnginesCarryNames(unittest.TestCase):
    def test_every_detected_engine_record_has_a_name(self):
        # Bug 7: detect() records had no "name" field, so callers printing
        # d.get("name") got None.
        det = engines.detect_all(which=lambda b: None,
                                 find_spec=lambda m: None)
        self.assertTrue(det)
        for d in det:
            self.assertTrue(d.get("name"))
            self.assertEqual(d["name"], d["engine"])


if __name__ == "__main__":
    unittest.main()
