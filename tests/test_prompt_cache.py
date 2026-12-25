"""Tests for saint_observer.prompt_cache. Pure arithmetic on token lists;
nothing is measured, sent, written, or deleted.
"""
import unittest

from saint_observer import prompt_cache as pc


class TokenHelpers(unittest.TestCase):
    def test_strings_split_on_whitespace(self):
        self.assertEqual(pc.as_tokens("a b c"), ["a", "b", "c"])

    def test_token_lists_pass_through(self):
        self.assertEqual(pc.as_tokens([1, 2, 3]), [1, 2, 3])

    def test_bad_prompt_rejected(self):
        with self.assertRaises(ValueError):
            pc.as_tokens(42)

    def test_common_prefix_len(self):
        self.assertEqual(pc.common_prefix_len([1, 2, 3], [1, 2, 9]), 2)
        self.assertEqual(pc.common_prefix_len([], [1]), 0)

    def test_shared_prefix_fraction_uses_longer_length(self):
        self.assertAlmostEqual(pc.shared_prefix_fraction([1, 2], [1, 2, 3, 4]), 0.5)
        self.assertEqual(pc.shared_prefix_fraction([], []), 0.0)


class ChunkMatch(unittest.TestCase):
    def test_shifted_edit_detected(self):
        a = list(range(16))
        b = [100, 101] + a  # insertion at the front shifts everything
        self.assertEqual(pc.best_chunk_match(a, b, 4), (0, 2))

    def test_identical_lists_are_not_a_shift(self):
        a = list(range(16))
        self.assertIsNone(pc.best_chunk_match(a, list(a), 4))

    def test_no_match(self):
        self.assertIsNone(pc.best_chunk_match(list(range(8)),
                                              list(range(100, 108)), 4))

    def test_short_lists_and_bad_chunk(self):
        self.assertIsNone(pc.best_chunk_match([1, 2], [1, 2], 4))
        with self.assertRaises(ValueError):
            pc.best_chunk_match([1] * 8, [1] * 8, 0)


class Analyze(unittest.TestCase):
    def test_shared_prefix_workload_recommends_cache_prompt(self):
        sys_prompt = ["sys"] * 100
        prompts = [sys_prompt + ["q%d" % i] for i in range(6)]
        r = pc.analyze(prompts)
        self.assertTrue(r["cache_prompt"]["recommended"])
        self.assertEqual(r["cache_prompt"]["label"], "output-neutral")
        self.assertGreater(r["median_shared_prefix"], 0.9)
        self.assertEqual(r["expected_prefill_saved_tokens"], 5 * 100)
        self.assertFalse(r["slot_save_path"]["recommended"])  # no restarts seen
        self.assertEqual(r["label"], "output-neutral")
        self.assertIn("prompt t/s", r["measurement_plan"])
        self.assertIn("time-to-first-token", r["measurement_plan"])

    def test_unrelated_prompts_recommend_nothing(self):
        prompts = [["a%d" % (i * 10 + j) for j in range(10)] for i in range(4)]
        r = pc.analyze(prompts)
        self.assertFalse(r["cache_prompt"]["recommended"])
        self.assertFalse(r["n_cache_reuse"]["recommended"])
        self.assertFalse(r["slot_save_path"]["recommended"])
        self.assertEqual(r["expected_prefill_saved_tokens"], 0)

    def test_shifted_edit_suggests_n_cache_reuse(self):
        base = list(range(600))
        edited = [9999] * 10 + base  # insertion shifts the whole tail
        r = pc.analyze([base, edited], chunk_size=256)
        self.assertTrue(r["shifted_edit_detected"])
        self.assertTrue(r["n_cache_reuse"]["recommended"])
        self.assertEqual(r["n_cache_reuse"]["value"], 256)
        self.assertEqual(r["n_cache_reuse"]["field"], "n_cache_reuse")

    def test_slot_save_path_needs_restarts_and_a_long_shared_prefix(self):
        sys_prompt = ["sys"] * 600
        prompts = [sys_prompt + ["q%d" % i] for i in range(3)]
        cold = pc.analyze(prompts, restarts_seen=0)
        self.assertFalse(cold["slot_save_path"]["recommended"])
        warm = pc.analyze(prompts, restarts_seen=2)
        self.assertTrue(warm["slot_save_path"]["recommended"])
        self.assertEqual(warm["slot_save_path"]["argv"][:1], ["--slot-save-path"])
        self.assertEqual(warm["slot_save_path"]["label"], "output-neutral")

    def test_short_shared_prefix_never_gets_slot_save(self):
        prompts = [["s"] * 10 + ["q%d" % i] for i in range(3)]
        r = pc.analyze(prompts, restarts_seen=5)
        self.assertFalse(r["slot_save_path"]["recommended"])

    def test_single_and_empty_inputs(self):
        one = pc.analyze([["a", "b"]])
        self.assertEqual(one["n_requests"], 1)
        self.assertEqual(one["median_shared_prefix"], 0.0)
        zero = pc.analyze([])
        self.assertEqual(zero["n_requests"], 0)
        self.assertFalse(zero["cache_prompt"]["recommended"])

    def test_string_prompts_work(self):
        shared = "word " * 100
        prompts = [shared + "question %d" % i for i in range(4)]
        r = pc.analyze(prompts)
        self.assertTrue(r["cache_prompt"]["recommended"])


if __name__ == "__main__":
    unittest.main()
