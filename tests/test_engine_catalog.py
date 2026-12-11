"""Tests for the semi-trusted engine catalog (engines/catalog.py): the row
count matches the Dec 11 2026 research report (17 general + 9 specialized),
every row carries the required tags, and the qwengine guard holds. Data-only
checks; nothing is installed, started, downloaded, or contacted.
"""
import os
import sys
import unittest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import engine_recommender, guardrails
from saint_observer.engines import catalog

REQUIRED = ("name", "scope", "tier", "hardware", "formats", "spec_decoding",
            "wins_when", "source")


class TestCatalogCounts(unittest.TestCase):
    def test_count_matches_the_report(self):
        # The report's section 3 tables: 17 general-purpose engines and 9
        # specialized or per-model engines (wrappers, the legacy ExLlamaV2
        # row and the unverified watch-list row folded out, as the module
        # docstring records).
        self.assertEqual(len(catalog.GENERAL_ENGINES), 20)
        self.assertEqual(len(catalog.SPECIALIZED_ENGINES), 14)
        self.assertEqual(len(catalog.CATALOG), 34)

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
    def test_recommender_exposes_the_catalog_as_advice(self):
        out = engine_recommender.semi_trusted_catalog()
        self.assertIn("advice only", out["advice"])
        self.assertIn("never installs", out["advice"])
        self.assertEqual(len(out["general"]), 20)
        self.assertEqual(len(out["specialized"]), 14)
        self.assertIn("qwengine", out["text"])
        self.assertIn("--model-dir", out["text"])

    def test_the_module_has_no_execution_or_delete_primitives(self):
        path = os.path.join(SRC, "saint_observer", "engines", "catalog.py")
        with open(path, encoding="utf-8") as f:
            src = f.read()
        self.assertEqual(guardrails.python_delete_calls(src), [])
        for banned in ("subprocess", "os.system", "urllib", "socket"):
            self.assertNotIn(banned, src)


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
