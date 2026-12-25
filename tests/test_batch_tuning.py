"""Tests for saint_observer.batch_tuning. Grid arithmetic only; nothing is
measured, applied, written, or deleted.
"""
import unittest

from saint_observer import batch_tuning as bt


CURRENT = {"batch_size": 2048, "ubatch_size": 512, "threads": 8,
           "threads_batch": 8, "flash_attn": "auto"}


class GridRules(unittest.TestCase):
    def test_ub_never_above_b_and_only_from_the_set(self):
        for offload in bt.OFFLOAD_STATES:
            for c in bt.grid(6, 8, offload, current={}):
                k = c["knobs"]
                if "ubatch_size" in k:
                    self.assertIn(k["ubatch_size"], bt.UBATCH_CHOICES)
                    self.assertLessEqual(k["ubatch_size"], k["batch_size"])

    def test_grid_is_at_most_twelve(self):
        for offload in bt.OFFLOAD_STATES:
            self.assertLessEqual(len(bt.grid(6, 8, offload, current={})),
                                 bt.MAX_CANDIDATES)

    def test_cpu_experts_uses_p_and_p_minus_one(self):
        ts = set()
        for c in bt.grid(6, 8, "cpu_experts", current={}):
            if "threads" in c["knobs"]:
                ts.add(c["knobs"]["threads"])
                self.assertEqual(c["knobs"]["threads"],
                                 c["knobs"]["threads_batch"])
        self.assertEqual(ts, {6, 5})

    def test_single_p_core_offers_only_one_thread_count(self):
        ts = set(c["knobs"].get("threads")
                 for c in bt.grid(1, 8, "cpu_experts", current={})
                 if "threads" in c["knobs"])
        self.assertEqual(ts, {1})

    def test_gpu_offload_keeps_two_batch_candidates(self):
        g = [c for c in bt.grid(6, 8, "gpu", current={})
             if "batch_size" in c["knobs"]]
        self.assertEqual(len(g), 2)
        for c in g:
            self.assertNotIn("threads", c["knobs"])  # threads matter little

    def test_partial_offload_offers_p_and_p_plus_e(self):
        ts = set(c["knobs"]["threads"]
                 for c in bt.grid(6, 8, "partial", current={})
                 if "threads" in c["knobs"])
        self.assertEqual(ts, {6, 14})

    def test_current_config_is_not_a_candidate(self):
        g = bt.grid(8, 8, "cpu_experts", current=CURRENT)
        for c in g:
            self.assertNotEqual(c["knobs"],
                                {"batch_size": 2048, "ubatch_size": 512,
                                 "threads": 8, "threads_batch": 8})
            self.assertTrue(c["knobs"])  # deltas are never empty

    def test_flash_attn_toggle_is_identity_checked(self):
        g = bt.grid(6, 8, "gpu", current={"flash_attn": "auto"})
        fa = [c for c in g if "flash_attn" in c["knobs"]]
        self.assertEqual(len(fa), 1)
        self.assertEqual(fa[0]["knobs"], {"flash_attn": "on"})
        self.assertEqual(fa[0]["label"], "output-neutral, identity-checked")
        self.assertEqual(fa[0]["argv"], ["--flash-attn", "on"])

    def test_flash_attn_not_offered_when_already_on(self):
        g = bt.grid(6, 8, "gpu", current={"flash_attn": "on"})
        self.assertEqual([c for c in g if "flash_attn" in c["knobs"]], [])

    def test_argv_renders_through_knobs(self):
        c = next(c for c in bt.grid(6, 8, "cpu_experts", current={})
                 if "threads" in c["knobs"])
        argv = c["argv"]
        self.assertIn("--threads", argv)
        self.assertIn("--threads-batch", argv)
        self.assertIn("--batch-size", argv)
        self.assertIn("--ubatch-size", argv)

    def test_bad_inputs_rejected(self):
        for args in ((0, 8, "gpu"), (6, -1, "gpu"), (6, 8, "sideways"),
                     (True, 8, "gpu")):
            with self.assertRaises(ValueError):
                bt.grid(*args)


class RankAndSuggest(unittest.TestCase):
    def test_rank_keeps_grid_order_without_a_predictor(self):
        g = bt.grid(6, 8, "cpu_experts", current={})
        self.assertEqual(bt.rank(g), g[:3])

    def test_rank_uses_the_caller_predictor(self):
        g = bt.grid(6, 8, "cpu_experts", current={})
        # Scores within rank_candidates' band; 6 threads beats 5.
        top = bt.rank(g, predict=lambda c: 100.0 + c["knobs"].get("threads", 0))
        self.assertEqual(len(top), 3)
        self.assertTrue(all(c["knobs"].get("threads") == 6 for c in top))

    def test_predictor_may_skip_candidates(self):
        g = bt.grid(6, 8, "gpu", current={})
        top = bt.rank(g, predict=lambda c: 1.0 if "batch_size" in c["knobs"]
                      else None)
        self.assertTrue(all("batch_size" in c["knobs"] for c in top))

    def test_suggest_shape(self):
        r = bt.suggest(6, 8, "cpu_experts", current=CURRENT)
        self.assertTrue(r["offered"])
        self.assertLessEqual(r["grid_size"], bt.MAX_CANDIDATES)
        self.assertEqual(len(r["candidates"]), 3)
        self.assertEqual(r["label"], "output-neutral")


if __name__ == "__main__":
    unittest.main()
