"""Tests for the pure token-prefix comparison in bench/saint_spec_check/run_check.py.

Only compare_prefix is unit-tested; the driver itself is run by hand in a GPU
window. Nothing is measured, written, or deleted.
"""
import importlib.util
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_CHECK = os.path.join(ROOT, "bench", "saint_spec_check", "run_check.py")

sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location("saint_spec_run_check", RUN_CHECK)
rc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rc)


class ComparePrefix(unittest.TestCase):
    def test_identical_full_length(self):
        toks = list(range(256))
        r = rc.compare_prefix(toks, list(toks))
        self.assertTrue(r["identical"])
        self.assertEqual(r["compared"], 256)
        self.assertIsNone(r["first_diff"])

    def test_candidate_longer_is_fine(self):
        ref = list(range(256))
        cand = list(range(300))
        r = rc.compare_prefix(ref, cand)
        self.assertTrue(r["identical"])
        self.assertEqual(r["compared"], 256)

    def test_divergence_is_reported(self):
        ref = list(range(256))
        cand = list(range(256))
        cand[200] = 999
        r = rc.compare_prefix(ref, cand)
        self.assertFalse(r["identical"])
        self.assertEqual(r["first_diff"], 200)
        self.assertIn("diverge at token 200", r["reason"])

    def test_short_without_eos_is_not_identical(self):
        toks = list(range(150))
        r = rc.compare_prefix(list(range(256)), toks, cand_eos=False)
        self.assertFalse(r["identical"])
        self.assertEqual(r["compared"], 150)
        self.assertIn("only 150 tokens", r["reason"])

    def test_short_with_eos_is_identical(self):
        toks = list(range(150))
        r = rc.compare_prefix(list(range(256)), toks, cand_eos=True)
        self.assertTrue(r["identical"])
        self.assertEqual(r["compared"], 150)
        self.assertIn("eos", r["reason"])

    def test_exact_min_prefix_boundary(self):
        toks = list(range(200))
        self.assertTrue(rc.compare_prefix(list(range(256)), toks)["identical"])
        toks = list(range(199))
        self.assertFalse(rc.compare_prefix(list(range(256)), toks)["identical"])

    def test_custom_min_prefix(self):
        toks = list(range(10))
        self.assertTrue(rc.compare_prefix(list(range(256)), toks,
                                          min_len=10)["identical"])

    def test_empty_candidate(self):
        r = rc.compare_prefix(list(range(256)), [])
        self.assertFalse(r["identical"])
        self.assertEqual(r["compared"], 0)

    def test_first_token_differs(self):
        r = rc.compare_prefix([1, 2, 3] * 100, [9, 2, 3] * 100)
        self.assertFalse(r["identical"])
        self.assertEqual(r["first_diff"], 0)


if __name__ == "__main__":
    unittest.main()
