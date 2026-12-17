"""P31 tests: the recommender advice rows (same-family draft, already
near optimal, Basalt packs, the --moe-cache-mib warning)."""
import unittest

from saint_observer import engine_recommender as er

LAPLACE = {"gpu_name": "NVIDIA GeForce RTX 5060 Ti", "vram_mb": 16311,
           "ram_mb": 15000, "compute_cap": "12.0", "gpu_arch": "Blackwell",
           "pcie_gen": 4, "pcie_width": 8, "platform": "linux"}


class TestParseModelName(unittest.TestCase):
    def test_dense_and_moe(self):
        self.assertEqual(er.parse_model_name("Qwen3-8B-Q4_K_M.gguf"),
                         ("qwen3", 8.0, False))
        self.assertEqual(er.parse_model_name("Qwen3-30B-A3B-Q3_K_S.gguf"),
                         ("qwen3", 30.0, True))
        self.assertEqual(er.parse_model_name("Qwen4-35B-A3B-Q4_K_M.gguf"),
                         ("qwen4", 35.0, True))
        self.assertEqual(er.parse_model_name("Qwen3-0.6B-Q8_0.gguf"),
                         ("qwen3", 0.6, False))

    def test_unparseable(self):
        self.assertIsNone(er.parse_model_name(""))
        self.assertIsNone(er.parse_model_name(None))
        self.assertIsNone(er.parse_model_name("random-file.bin"))


class TestSameFamilyDraft(unittest.TestCase):
    FILES = ["Qwen3-8B-Q4_K_M.gguf", "Qwen3-0.6B-Q8_0.gguf",
             "Qwen3-30B-A3B-Q3_K_S.gguf", "Llama-7B-Q4_K_M.gguf"]

    def test_finds_smallest_same_family(self):
        self.assertEqual(er.same_family_draft("Qwen3-8B-Q4_K_M.gguf",
                                              self.FILES),
                         "Qwen3-0.6B-Q8_0.gguf")

    def test_moe_main_gets_no_draft(self):
        self.assertIsNone(er.same_family_draft("Qwen3-30B-A3B-Q3_K_S.gguf",
                                               self.FILES))

    def test_no_pair(self):
        self.assertIsNone(er.same_family_draft("Llama-7B-Q4_K_M.gguf",
                                               self.FILES))


class TestAdviceRows(unittest.TestCase):
    def test_draft_row_verified_for_the_qwen3_pair(self):
        rows = er.advice_rows(
            LAPLACE, {"file_name": "Qwen3-8B-Q4_K_M.gguf"},
            available_files=["Qwen3-8B-Q4_K_M.gguf",
                             "Qwen3-0.6B-Q8_0.gguf"])
        draft = [r for r in rows if r["id"] == "same-family-draft"]
        self.assertEqual(len(draft), 1)
        row = draft[0]
        self.assertEqual(row["label"], "verified")
        self.assertIn("-md Qwen3-0.6B-Q8_0.gguf", row["command"])
        self.assertIn("2.08", row["numbers"])
        self.assertIn("byte-identical", row["output_note"])
        self.assertEqual(set(row["lay"]), {
            "what", "why", "technical", "pros", "cons", "who"})

    def test_draft_row_estimated_for_another_pair(self):
        rows = er.advice_rows(
            LAPLACE, {"file_name": "Qwen2-7B-Q4_K_M.gguf"},
            available_files=["Qwen2-7B-Q4_K_M.gguf",
                             "Qwen2-0.5B-Q8_0.gguf"])
        draft = [r for r in rows if r["id"] == "same-family-draft"]
        self.assertEqual(len(draft), 1)
        self.assertEqual(draft[0]["label"], "estimated")
        self.assertIn("not measured", draft[0]["numbers"])

    def test_near_optimal_row(self):
        rows = er.advice_rows(LAPLACE,
                              {"file_name": "Qwen3-30B-A3B-Q3_K_S.gguf"})
        near = [r for r in rows if r["id"] == "already-near-optimal"]
        self.assertEqual(len(near), 1)
        self.assertEqual(near[0]["verdict"], "already near optimal")
        self.assertIn("76.9", near[0]["numbers"])
        self.assertIn("75.9", near[0]["numbers"])
        self.assertEqual(near[0]["label"], "verified")

    def test_basalt_row_on_blackwell(self):
        rows = er.advice_rows(LAPLACE,
                              {"file_name": "Qwen4-35B-A3B-Q4_K_M.gguf"})
        basalt = [r for r in rows if r["id"] == "basalt-packs"]
        self.assertEqual(len(basalt), 1)
        row = basalt[0]
        self.assertTrue(row["changes_output"])
        self.assertEqual(row["label"], "verified")
        self.assertIn("276.05", row["numbers"])
        self.assertIn("273.7", row["numbers"])
        self.assertIn("322.5", row["numbers"])
        self.assertIn("93.7", row["numbers"])

    def test_basalt_row_absent_off_blackwell(self):
        machine = dict(LAPLACE, compute_cap="8.9")
        rows = er.advice_rows(machine,
                              {"file_name": "Qwen4-35B-A3B-Q4_K_M.gguf"})
        self.assertEqual([r for r in rows if r["id"] == "basalt-packs"], [])

    def test_moe_cache_warning(self):
        rows = er.advice_rows(LAPLACE,
                              {"file_name": "Qwen4-35B-A3B-Q4_K_M.gguf"})
        warn = [r for r in rows if r["id"] == "moe-cache-mib-warning"]
        self.assertEqual(len(warn), 1)
        self.assertIn("71.8", warn[0]["numbers"])
        self.assertIn("42.5", warn[0]["numbers"])
        self.assertIn("never recommend", warn[0]["warning"])

    def test_moe_cache_warning_absent_on_big_card(self):
        machine = dict(LAPLACE, vram_mb=24576)
        rows = er.advice_rows(machine,
                              {"file_name": "Qwen4-35B-A3B-Q4_K_M.gguf"})
        self.assertEqual([r for r in rows
                          if r["id"] == "moe-cache-mib-warning"], [])

    def test_every_row_has_full_lay(self):
        rows = er.advice_rows(
            LAPLACE, {"file_name": "Qwen4-35B-A3B-Q4_K_M.gguf"},
            available_files=["Qwen4-0.5B-Q8_0.gguf"])
        self.assertTrue(rows)
        for row in rows:
            for field in ("what", "pros", "cons", "who"):
                self.assertTrue(row["lay"].get(field),
                                "%s missing lay.%s" % (row["id"], field))


class TestRecommendIntegration(unittest.TestCase):
    def test_recommend_includes_advice_rows_and_basalt_changes_output(self):
        model = {"file_name": "Qwen4-35B-A3B-Q4_K_M.gguf",
                 "architecture": "qwen4moe", "quant": "Q4_K_M",
                 "file_size": 20 * (1 << 30), "looped": False}
        result = er.recommend(
            LAPLACE, model,
            detected={"llama.cpp": {"engine": "llama.cpp",
                                    "installed": True}},
            available_files=["Qwen4-35B-A3B-Q4_K_M.gguf"])
        self.assertIn("basalt", er.CHANGES_OUTPUT_ENGINES)
        ids = [r["id"] for r in result["advice_rows"]]
        self.assertIn("basalt-packs", ids)
        self.assertIn("moe-cache-mib-warning", ids)
        text = result["text"]
        self.assertIn("changes output", text)
        self.assertIn("verified", text)
        # the flat machine keeps the extended facts
        self.assertEqual(result["machine"]["compute_cap"], "12.0")
        self.assertEqual(result["machine"]["pcie_width"], 8)


if __name__ == "__main__":
    unittest.main()
