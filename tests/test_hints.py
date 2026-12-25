"""Tests for the advice-only speed hints (hints.py, P14): the Qwen4 n-gram
RAM residency hint and the agent-loop prefix reuse hint. Both are advice
text only; no setting is changed anywhere.
"""
import os
import sys
import unittest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import hints


class TestLayExplanations(unittest.TestCase):
    def test_every_entry_has_why_technical_pros_and_cons(self):
        required = ("why", "technical", "pros", "cons")
        for key, entry in hints.LAY.items():
            for field in required:
                with self.subTest(key=key, field=field):
                    self.assertIsInstance(entry.get(field), str)
                    self.assertGreaterEqual(len(entry[field].strip()),
                                            hints.LAY_MIN_LEN)
            self.assertTrue(entry["why"].endswith("."),
                            "%s: lay rationale should be a sentence" % key)
            self.assertIn("not measured", entry["technical"].lower(),
                          "%s: unmeasured effects must be labeled" % key)

    def test_problem_checker_reports_each_missing_required_field(self):
        for field in ("why", "technical", "pros", "cons"):
            with self.subTest(field=field):
                entry = {name: "A complete sentence for this field."
                         for name in hints.LAY_FIELDS}
                del entry[field]
                problems = hints.lay_problems({"test:key": entry})
                self.assertTrue(any(repr(field) in problem
                                    for problem in problems))

    def test_lay_lines_show_why_and_hide_technical_by_default(self):
        lines = hints.lay_lines("method:quantization")
        self.assertTrue(any(line.startswith("  why it helps: ") for line in lines))
        self.assertFalse(any(line.startswith("  technical: ") for line in lines))
        deep = hints.lay_lines("method:quantization", technical=True)
        self.assertTrue(any(line.startswith("  technical: ") for line in deep))


class TestNgramRamResidencyHint(unittest.TestCase):
    def test_applies_when_ngram_drafting_is_in_use(self):
        for st in ("ngram-mod", "ngram-simple", "ngram-cache"):
            h = hints.ngram_ram_residency_hint(spec_type=st)
            self.assertTrue(h["applies"], st)
            self.assertIn("resident in RAM", h["hint"])
            self.assertIn("memory-mapped", h["hint"])

    def test_accepts_a_config_dict(self):
        h = hints.ngram_ram_residency_hint(config={"spec_type": "ngram-mod"})
        self.assertTrue(h["applies"])
        self.assertEqual(h["spec_type"], "ngram-mod")

    def test_labeled_single_run_community_result_not_a_guarantee(self):
        h = hints.ngram_ram_residency_hint(spec_type="ngram-mod")
        self.assertEqual(h["label"],
                         "observed single-run community result, not a guarantee")
        self.assertIn("not a guarantee", h["reason"])
        self.assertIn("advice only", h["advice"])

    def test_no_ngram_means_no_hint(self):
        for st in ("draft-mtp", "none", None):
            h = hints.ngram_ram_residency_hint(spec_type=st)
            self.assertFalse(h["applies"], st)
            self.assertIn("does not apply", h["reason"])
            self.assertIn("advice only", h["advice"])


class TestPrefixReuseHint(unittest.TestCase):
    def test_agent_loop_with_a_long_shared_prefix_gets_the_hint(self):
        h = hints.prefix_reuse_hint(agent_loop=True, shared_prefix_tokens=3000)
        self.assertTrue(h["applies"])
        self.assertIn("prompt-prefix caching", h["hint"])
        self.assertIn("--cache-prompt", h["how"])
        self.assertEqual(h["label"], "output-neutral")
        self.assertIn("advice only", h["advice"])
        self.assertIn("3000", h["reason"])

    def test_not_an_agent_loop_means_no_hint(self):
        h = hints.prefix_reuse_hint(agent_loop=False, shared_prefix_tokens=5000)
        self.assertFalse(h["applies"])
        self.assertIn("does not apply", h["reason"])

    def test_short_prefix_means_no_hint(self):
        h = hints.prefix_reuse_hint(agent_loop=True, shared_prefix_tokens=100)
        self.assertFalse(h["applies"])
        self.assertIn("too short", h["reason"])

    def test_bad_prefix_count_is_rejected(self):
        for bad in (-1, True, "long"):
            with self.assertRaises(ValueError):
                hints.prefix_reuse_hint(agent_loop=True,
                                        shared_prefix_tokens=bad)


class TestAdviceOnlySourceScan(unittest.TestCase):
    def test_the_module_has_no_execution_or_delete_primitives(self):
        from saint_observer import guardrails
        path = os.path.join(SRC, "saint_observer", "hints.py")
        with open(path, encoding="utf-8") as f:
            src = f.read()
        self.assertEqual(guardrails.python_delete_calls(src), [])
        for banned in ("subprocess", "os.system", "urllib", "socket"):
            self.assertNotIn(banned, src)


if __name__ == "__main__":
    unittest.main()
