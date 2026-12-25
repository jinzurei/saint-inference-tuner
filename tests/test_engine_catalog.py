"""Tests for the semi-trusted engine catalog (engines/catalog.py): the row
count matches the Dec 11 2026 research report (17 general + 9 specialized),
every row carries the required tags, and the qwengine guard holds. Data-only
checks; nothing is installed, started, downloaded, or contacted.
"""
import os
import sys
import unittest
from unittest import mock

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import engine_recommender, guardrails, oslayer
from saint_observer.engines import catalog

REQUIRED = ("name", "scope", "tier", "hardware", "formats", "spec_decoding",
            "wins_when", "source")


class TestCatalogCounts(unittest.TestCase):
    def test_count_matches_the_report(self):
        # The report's section 3 tables: 17 general-purpose engines and 9
        # specialized or per-model engines (the wrappers, the legacy ExLlamaV2
        # row and the unverified watch-list row folded out), plus the
        # P17 additions (Buckwell, Atomic Chat fork, PrismML fork, MLX-VLM)
        # and five explicit additions from the engine lineup (ollama, lm-studio,
        # mlx-lm, localai, tgi), plus Ult v0.2 in general and Qwengine 2.0
        # in specialized (Dec 22 2026 catalog additions), plus Project Maya and
        # LLM-SMDX in specialized, so the counts are 26 + 18 = 44.
        self.assertEqual(len(catalog.GENERAL_ENGINES), 26)
        self.assertEqual(len(catalog.SPECIALIZED_ENGINES), 18)
        self.assertEqual(len(catalog.CATALOG), 44)

    def test_names_are_unique_and_scoped(self):
        names = [r["name"] for r in catalog.CATALOG]
        self.assertEqual(len(names), len(set(names)))
        for r in catalog.GENERAL_ENGINES:
            self.assertEqual(r["scope"], "general")
        for r in catalog.SPECIALIZED_ENGINES:
            self.assertEqual(r["scope"], "specialized")


class TestRequiredTags(unittest.TestCase):
    def test_every_row_carries_the_required_tags(self):
        for r in catalog.CATALOG:
            for key in REQUIRED:
                self.assertTrue(r.get(key), "%s: missing %r"
                                % (r["name"], key))

    def test_every_source_is_a_url(self):
        for r in catalog.CATALOG:
            self.assertTrue(r["source"].startswith(("https://", "http://")),
                            "%s: bad source %r" % (r["name"], r["source"]))


class TestQwengineGuard(unittest.TestCase):
    def test_qwengine_row_bans_the_default_checkpoint(self):
        row = catalog.by_name("qwengine")
        note = row.get("note", "")
        self.assertIn("--model-dir", note)
        self.assertIn("abliterat", note)
        self.assertIn("never", note.lower())
        self.assertIn("default", note.lower())
        # the untouched base weights are the only ones ever suggested
        self.assertIn("Integral-Inference/Qwen4-35B-A3B-NVFP4", note)

    def test_the_nvfp4_weight_reference_is_labeled_optional_hint_only(self):
        note = catalog.by_name("qwengine").get("note", "")
        self.assertIn("optional hint only", note)
        self.assertIn("optional hint only", catalog.QWENGINE_GUARD)
        # the label sits on the base-weights reference; the default
        # abliterated checkpoint is still named as never recommended
        self.assertIn("--model-dir", note)
        self.assertIn("never the default abliterated checkpoint", note)
        self.assertIn("optional hint only", catalog.catalog_text())

    def test_the_guard_constant_says_it_in_plain_terms(self):
        g = catalog.QWENGINE_GUARD.lower()
        self.assertIn("never recommend qwengine with its default", g)
        self.assertIn("--model-dir", g)


class TestAdviceOnly(unittest.TestCase):
    def test_catalog_choice_api_needs_checked_rows_and_withholds_unknown_os(self):
        choice = catalog.advice_choice(
            {"gpu_name": "G"}, {"file_name": "m.gguf"},
            [{"engine": "llama.cpp", "support": "yes", "installed": True}],
            {"os": "unknown", "features": {}})
        self.assertIsNone(choice["engine"])
        self.assertEqual(choice["status"], "withheld")
        self.assertIn(oslayer.UNKNOWN_PHRASE, choice["reason"])
        with self.assertRaises(ValueError):
            catalog.advice_choice({}, {}, ["not an engine row"],
                                   {"os": "linux"})

    def test_choice_keeps_output_changing_engine_opt_in(self):
        rows = [
            {"engine": "buckwell", "support": "yes", "installed": True,
             "changes_output": True},
        ]
        choice = catalog.advice_choice(
            {"gpu_name": "G"}, {"file_name": "m.basalt"}, rows,
            {"os": "linux", "features": {"basalt": True}})
        self.assertIsNone(choice["engine"])
        self.assertEqual(choice["status"], "withheld")
        opted_in = catalog.advice_choice(
            {"gpu_name": "G"}, {"file_name": "m.basalt"}, rows,
            {"os": "linux", "features": {"basalt": True}},
            include_output_changing=True)
        self.assertEqual(opted_in["engine"], "buckwell")
        self.assertEqual(opted_in["status"], "compatible candidate")
        self.assertTrue(opted_in["changes_output"])

    def test_recommender_exposes_the_catalog_as_advice(self):
        out = engine_recommender.semi_trusted_catalog()
        self.assertIn("advice only", out["advice"])
        self.assertIn("never installs", out["advice"])
        self.assertEqual(len(out["general"]), 26)
        self.assertEqual(len(out["specialized"]), 17)
        self.assertIn("26 general-purpose + 17 specialized/per-model",
                      out["text"])
        self.assertIn("qwengine", out["text"])
        self.assertIn("--model-dir", out["text"])
        self.assertNotIn("buckwell", out["text"])
        self.assertIn(oslayer.UNKNOWN_PHRASE, out["buckwell_note"])

    def test_buckwell_is_offered_only_when_basalt_is_available(self):
        sensor = {"os": "linux", "features": {"basalt": True}}
        out = engine_recommender.semi_trusted_catalog(sensor)
        self.assertIn("buckwell", out["text"])
        self.assertIn("26 general-purpose + 18 specialized/per-model",
                      out["text"])
        self.assertTrue(any(row["name"] == "buckwell"
                            for row in out["specialized"]))

    def test_catalog_accepts_local_model_and_hardware_for_advice_only_choice(self):
        detected = [
            {"engine": name, "installed": False, "install_hint": None}
            for name in ("llama.cpp", "llama.cpp-crossover", "qwengine",
                         "basalt", "buckwell", "vllm", "sglang")
        ]
        out = engine_recommender.semi_trusted_catalog(
            {"os": "linux", "features": {"basalt": True}},
            machine={"gpu_name": "Example GPU", "vram_mb": 16384,
                     "ram_mb": 32768},
            model={"format": "gguf", "file_name": "local.gguf",
                   "architecture": "llama", "file_size": 1024},
            detected=detected)
        self.assertEqual(out["choice"]["engine"], "llama.cpp")
        self.assertTrue(out["choice"]["advice_only"])
        self.assertEqual(out["model"]["file_name"], "local.gguf")
        self.assertIn("advice-only engine choice: llama.cpp", out["text"])

    def test_catalog_withholds_choice_when_os_is_unknown(self):
        out = engine_recommender.semi_trusted_catalog(
            {"os": "unknown", "features": {}},
            machine={"gpu_name": "Example GPU", "vram_mb": 16384,
                     "ram_mb": 32768},
            model={"format": "gguf", "file_name": "local.gguf",
                   "architecture": "llama", "file_size": 1024})
        self.assertIsNone(out["choice"]["engine"])
        self.assertEqual(out["choice"]["status"], "withheld")
        self.assertIn(oslayer.UNKNOWN_PHRASE, out["choice"]["reason"])

    def test_catalog_requires_model_and_machine_together(self):
        with self.assertRaises(ValueError):
            engine_recommender.semi_trusted_catalog(
                machine={"gpu_name": "Example GPU"})

    def test_the_module_has_no_execution_or_delete_primitives(self):
        path = os.path.join(SRC, "saint_observer", "engines", "catalog.py")
        with open(path, encoding="utf-8") as f:
            src = f.read()
        self.assertEqual(guardrails.python_delete_calls(src), [])
        for banned in ("subprocess", "os.system", "urllib", "socket"):
            self.assertNotIn(banned, src)


class TestBuckwellStub(unittest.TestCase):
    def test_the_row_is_public_mit_patch_and_opt_in(self):
        row = catalog.by_name("buckwell")
        self.assertIn("Public MIT patch on Basalt", row["note"])
        self.assertIn("changes output", row["note"].lower())
        self.assertEqual(row["label"], "changes output")
        self.assertEqual(
            row["tier"],
            "semi-trusted, built locally; live smoke test generated tokens, not a speed or output-identity result")
        self.assertIn("advice only", row["note"])
        self.assertIn("opt-in", row["note"])
        for tier in ("Full tier 8/8", "Balanced (changes output)",
                     "Fast (changes output)"):
            self.assertIn(tier, row["spec_decoding"])
        self.assertEqual(
            row["wins_when"],
            "reported by the author on a laptop RTX 5070 Ti "
            "(383 tok/s Full tier vs 238 stock Basalt), not measured by Saint")

    def test_launch_refuses_without_a_binary(self):
        from saint_observer.engines import buckwell
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                buckwell.launch_command(
                    binary="",
                    model_path="/models/stock-pack.basalt",
                    tokens=[1, 2, 3],
                )

if __name__ == "__main__":
    unittest.main()


import json
from saint_observer import hints


class TestLayTermsInCatalog(unittest.TestCase):

    def test_every_row_has_lay_with_min_length(self):
        for row in catalog.CATALOG:
            lay = row["lay"]
            self.assertIsInstance(lay, dict)
            self.assertGreaterEqual(len(lay["what"]), hints.LAY_MIN_LEN)
            self.assertGreaterEqual(len(lay["pros"]), hints.LAY_MIN_LEN)
            self.assertGreaterEqual(len(lay["cons"]), hints.LAY_MIN_LEN)
            self.assertGreaterEqual(len(lay["who"]), hints.LAY_MIN_LEN)

    def test_every_catalog_name_has_hints_key(self):
        for row in catalog.CATALOG:
            lay = hints.lay("engine:" + row["name"])
            self.assertIsNotNone(lay, "Missing hints key for engine: %s" % row["name"])

    def test_catalog_text_contains_pros_and_cons(self):
        text = catalog.catalog_text()
        count = len(catalog.CATALOG)
        self.assertGreaterEqual(text.count("pros:"), count)
        self.assertGreaterEqual(text.count("cons:"), count)

    def test_catalog_json_round_trip(self):
        raw = catalog.catalog_json()
        data = json.loads(raw)
        engines = data["engines"]
        self.assertEqual(len(engines), len(catalog.CATALOG))
        for row in engines:
            lay = row["lay"]
            self.assertIsInstance(lay, dict)
            self.assertTrue(len(lay["what"]) > 0)
            self.assertTrue(len(lay["pros"]) > 0)
            self.assertTrue(len(lay["cons"]) > 0)
            self.assertTrue(len(lay["who"]) > 0)

    def test_hints_lay_problems_is_empty(self):
        self.assertEqual(hints.lay_problems(), [])
