"""Tests for saint_observer.tensor_split. Simulated arithmetic only; no GPU
is queried and nothing is written or deleted.
"""
import unittest

from saint_observer import tensor_split as ts

MIB = 1 << 20


def gpu(name, free_mib, bw):
    return {"name": name, "free_vram_mib": free_mib, "bandwidth_gbps": bw}


class Shares(unittest.TestCase):
    def test_bandwidth_weighting(self):
        shares = ts.split_shares(300.0, [1000.0, 1000.0], [2.0, 1.0])
        self.assertAlmostEqual(shares[0], 200.0)
        self.assertAlmostEqual(shares[1], 100.0)

    def test_cap_redistributes_to_the_other_gpu(self):
        # gpu0 can hold only 50 of its 200 bandwidth share; gpu1 takes it.
        shares = ts.split_shares(300.0, [50.0, 1000.0], [2.0, 1.0])
        self.assertAlmostEqual(shares[0], 50.0)
        self.assertAlmostEqual(shares[1], 250.0)

    def test_insufficient_capacity_returns_none(self):
        self.assertIsNone(ts.split_shares(300.0, [100.0, 100.0], [1.0, 1.0]))


class Propose(unittest.TestCase):
    def test_single_gpu_not_offered(self):
        r = ts.propose([gpu("a", 24000, 1000.0)], 8000 * MIB, 1000 * MIB)
        self.assertFalse(r["offered"])
        self.assertEqual(r["decision"], "not offered")
        self.assertIn("2 or more", r["reason"])
        self.assertEqual(r["caveat"], "untested on hardware")

    def test_zero_gpus_not_offered(self):
        r = ts.propose([], 8000 * MIB, 1000 * MIB)
        self.assertFalse(r["offered"])

    def test_two_equal_gpus_split_evenly(self):
        r = ts.propose([gpu("a", 24000, 900.0), gpu("b", 24000, 900.0)],
                       16000 * MIB, 2000 * MIB)
        self.assertTrue(r["offered"])
        self.assertEqual(r["tensor_split"], "1,1")
        self.assertEqual(r["argv"], ["--tensor-split", "1,1",
                                     "--split-mode", "layer"])
        for s in r["shares_mib"]:
            self.assertAlmostEqual(s, 9000.0, places=1)

    def test_faster_gpu_gets_more(self):
        r = ts.propose([gpu("fast", 24000, 1800.0), gpu("slow", 24000, 600.0)],
                       12000 * MIB, 0)
        self.assertEqual(r["tensor_split"], "3,1")

    def test_free_vram_margin_caps_the_share(self):
        # fast GPU has only 4512 MiB free: 4000 after the 512 margin.
        r = ts.propose([gpu("fast", 4512, 3000.0), gpu("slow", 24000, 500.0)],
                       12000 * MIB, 0)
        self.assertAlmostEqual(r["shares_mib"][0], 4000.0, places=1)
        self.assertAlmostEqual(r["shares_mib"][1], 8000.0, places=1)
        self.assertEqual(r["tensor_split"], "1,2")

    def test_not_offered_when_vram_cannot_hold_the_model(self):
        r = ts.propose([gpu("a", 3000, 900.0), gpu("b", 3000, 900.0)],
                       16000 * MIB, 2000 * MIB)
        self.assertFalse(r["offered"])
        self.assertIn("512 MiB margin", r["reason"])
        self.assertEqual(r["caveat"], "untested on hardware")

    def test_row_is_a_labeled_candidate_not_the_default(self):
        r = ts.propose([gpu("a", 24000, 900.0), gpu("b", 24000, 900.0)],
                       16000 * MIB, 2000 * MIB)
        modes = dict((c["split_mode"], c) for c in r["candidates"])
        self.assertEqual(set(modes), {"layer", "row"})
        self.assertIn("default", modes["layer"]["note"])
        self.assertIn("candidate to measure", modes["row"]["note"])
        self.assertEqual(modes["row"]["argv"][-1], "row")
        for c in r["candidates"]:
            self.assertEqual(c["label"], "output-neutral")

    def test_every_result_is_untested_on_hardware(self):
        for r in (ts.propose([], 1, 1),
                  ts.propose([gpu("a", 24000, 1.0), gpu("b", 24000, 1.0)],
                             1000 * MIB, 0)):
            self.assertEqual(r["caveat"], "untested on hardware")
            self.assertEqual(r["label"], "output-neutral")

    def test_bad_inputs_rejected(self):
        good = [gpu("a", 24000, 900.0), gpu("b", 24000, 900.0)]
        with self.assertRaises(ValueError):
            ts.propose([gpu("a", -1, 900.0), gpu("b", 24000, 900.0)], 1, 1)
        with self.assertRaises(ValueError):
            ts.propose([gpu("a", 24000, 0.0), gpu("b", 24000, 900.0)], 1, 1)
        with self.assertRaises(ValueError):
            ts.propose(good, -5, 1)
        with self.assertRaises(ValueError):
            ts.propose(good, 1, True)
        with self.assertRaises(ValueError):
            ts.propose([{"name": "a"}, gpu("b", 24000, 900.0)], 1, 1)
        with self.assertRaises(ValueError):
            ts.propose([gpu("a", float("nan"), 900.0),
                        gpu("b", 24000, 900.0)], 1, 1)
        with self.assertRaises(ValueError):
            ts.propose(good, float("inf"), 1)

    def test_zero_total_size_is_not_offered(self):
        result = ts.propose(
            [gpu("a", 24000, 900.0), gpu("b", 24000, 900.0)], 0, 0)
        self.assertFalse(result["offered"])
        self.assertIn("greater than zero", result["reason"])


if __name__ == "__main__":
    unittest.main()
