import unittest

from saint_observer import cost_model as cm

GB = 1e9


class CostModel(unittest.TestCase):
    def test_roofline_all_gpu(self):
        s = cm.decode_seconds_per_token(2 * GB, 1 * GB, 1.0, 1.0, 448 * GB, 60 * GB, 5 * GB)
        self.assertAlmostEqual(s, 3 / 448, places=6)

    def test_offload_is_slower_and_disk_misses_slower_still(self):
        gpu = cm.decode_seconds_per_token(2 * GB, 1 * GB, 1.0, 1.0, 448 * GB, 60 * GB, 5 * GB)
        ram = cm.decode_seconds_per_token(2 * GB, 1 * GB, 0.4, 1.0, 448 * GB, 60 * GB, 5 * GB)
        disk = cm.decode_seconds_per_token(2 * GB, 1 * GB, 0.4, 0.5, 448 * GB, 60 * GB, 5 * GB)
        self.assertLess(gpu, ram)
        self.assertLess(ram, disk)

    def test_expected_tokens(self):
        self.assertEqual(cm.expected_tokens([0.8, 0.5], 0), 1.0)
        self.assertAlmostEqual(cm.expected_tokens([0.8, 0.5], 2), 1 + 0.8 + 0.4)

    def test_best_draft_length_turns_off_when_verify_is_costly(self):
        k, v = cm.best_draft_length([0.3, 0.2, 0.1], [1.0, 1.6, 2.2, 2.8])
        self.assertEqual(k, 0)
        k, v = cm.best_draft_length([0.9, 0.85, 0.8], [1.0, 1.1, 1.2, 1.3])
        self.assertEqual(k, 3)

    def test_cost_table_ema(self):
        t = cm.StepCostTable([1.0, 2.0], alpha=0.5)
        t.observe(1, 1.0)
        self.assertAlmostEqual(t.cost[1], 1.5)

    def test_rank_keeps_top_within_band(self):
        cands = [{"n": i} for i in range(6)]
        preds = {0: 100, 1: 95, 2: 92, 3: 80, 4: None, 5: 99}
        out = cm.rank_candidates(cands, lambda c: preds[c["n"]], keep=3, band=0.10)
        self.assertEqual([c["n"] for _, c in out], [0, 5, 1])


if __name__ == "__main__":
    unittest.main()
