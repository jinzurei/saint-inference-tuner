import os
import sys
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from saint_observer import metrics_source as ms
from saint_observer import specdecode as sd

COLON = """llamacpp:spec_decode_num_draft_tokens 100
llamacpp:spec_decode_num_accepted_tokens 60
llamacpp:spec_decode_num_drafts 30
llamacpp:spec_decode_num_accepted_tokens_per_pos{position="0"} 28
llamacpp:spec_decode_num_accepted_tokens_per_pos{position="1"} 20
llamacpp:spec_decode_num_accepted_tokens_per_pos{position="2"} 12
"""

UNDER = """llamacpp_spec_decode_num_draft_tokens 50
llamacpp_spec_decode_num_accepted_tokens 25
llamacpp_spec_decode_num_drafts 10
llamacpp_spec_decode_num_accepted_tokens_per_pos{position="0"} 9
"""


def extract(text):
    return sd.extract(ms.parse_prometheus(text))


class ExtractTests(unittest.TestCase):
    def test_colon_spellings(self):
        c = extract(COLON)
        self.assertEqual(c["draft_tokens"], 100.0)
        self.assertEqual(c["accepted_tokens"], 60.0)
        self.assertEqual(c["drafts"], 30.0)
        self.assertEqual(c["accepted_per_pos"], {0: 28.0, 1: 20.0, 2: 12.0})

    def test_underscore_spellings_from_a_proxy(self):
        c = extract(UNDER)
        self.assertEqual((c["draft_tokens"], c["accepted_tokens"], c["drafts"]),
                         (50.0, 25.0, 10.0))
        self.assertEqual(c["accepted_per_pos"], {0: 9.0})

    def test_missing_counters_read_as_zero(self):
        c = sd.extract([])
        self.assertEqual((c["draft_tokens"], c["accepted_tokens"], c["drafts"]), (0.0, 0.0, 0.0))
        self.assertEqual(c["accepted_per_pos"], {})


class DeltaTests(unittest.TestCase):
    def test_plain_deltas(self):
        prev = {"draft_tokens": 100.0, "accepted_tokens": 60.0, "drafts": 30.0,
                "accepted_per_pos": {0: 28.0}}
        cur = {"draft_tokens": 150.0, "accepted_tokens": 90.0, "drafts": 40.0,
               "accepted_per_pos": {0: 36.0, 1: 5.0}}
        d = sd.deltas(prev, cur)
        self.assertEqual((d["draft_tokens"], d["accepted_tokens"], d["drafts"]),
                         (50.0, 30.0, 10.0))
        self.assertEqual(d["accepted_per_pos"], {0: 8.0, 1: 5.0})
        self.assertEqual(d["resets"], [])

    def test_counter_reset_is_a_fresh_start_and_is_flagged(self):
        prev = {"draft_tokens": 500.0, "accepted_tokens": 60.0, "drafts": 30.0,
                "accepted_per_pos": {0: 28.0}}
        cur = {"draft_tokens": 20.0, "accepted_tokens": 70.0, "drafts": 35.0,
               "accepted_per_pos": {0: 4.0}}
        d = sd.deltas(prev, cur)
        self.assertEqual(d["draft_tokens"], 20.0)
        self.assertEqual(d["accepted_tokens"], 10.0)
        self.assertEqual(d["accepted_per_pos"], {0: 4.0})
        self.assertIn("draft_tokens", d["resets"])
        self.assertIn("accepted_per_pos[0]", d["resets"])
        self.assertNotIn("accepted_tokens", d["resets"])


class RateTests(unittest.TestCase):
    def test_acceptance_rate_mean_length_and_curve(self):
        d = {"draft_tokens": 50.0, "accepted_tokens": 30.0, "drafts": 10.0,
             "accepted_per_pos": {2: 5.0, 0: 9.0, 1: 7.0}}
        r = sd.rates(d)
        self.assertAlmostEqual(r["acceptance_rate"], 0.6)
        self.assertAlmostEqual(r["mean_acceptance_length"], 4.0)
        self.assertEqual(r["per_position"], [(0, 9.0), (1, 7.0), (2, 5.0)])
        self.assertEqual(r["per_position_rate"], [(0, 0.9), (1, 0.7), (2, 0.5)])

    def test_zero_denominators_give_none(self):
        r = sd.rates({"draft_tokens": 0.0, "accepted_tokens": 0.0, "drafts": 0.0,
                      "accepted_per_pos": {}})
        self.assertIsNone(r["acceptance_rate"])
        self.assertIsNone(r["mean_acceptance_length"])
        self.assertIsNone(r["per_position_rate"])
        self.assertEqual(r["per_position"], [])


class UtilityTests(unittest.TestCase):
    def test_utility_above_one_is_a_win_below_one_is_a_loss(self):
        u = sd.cascade_utility(4.0, 1.5)
        self.assertAlmostEqual(u, 4.0 / 1.5)
        self.assertTrue(sd.speeds_up(u))
        self.assertFalse(sd.speeds_up(sd.cascade_utility(1.2, 1.5)))
        self.assertFalse(sd.speeds_up(1.0))

    def test_non_positive_cost_ratio_rejected(self):
        with self.assertRaises(ValueError):
            sd.cascade_utility(4.0, 0.0)
        with self.assertRaises(ValueError):
            sd.cascade_utility(4.0, -1.0)


class EndToEndTests(unittest.TestCase):
    def test_two_scrapes_to_rates(self):
        later = COLON.replace(" 100\n", " 150\n").replace(" 60\n", " 90\n").replace(" 30\n", " 40\n")
        later = later.replace('position="0"} 28', 'position="0"} 36')
        out = sd.scrape_delta(ms.parse_prometheus(COLON), ms.parse_prometheus(later))
        self.assertEqual(out["resets"], [])
        self.assertEqual((out["draft_tokens"], out["accepted_tokens"], out["drafts"]),
                         (50.0, 30.0, 10.0))
        self.assertAlmostEqual(out["acceptance_rate"], 0.6)
        self.assertAlmostEqual(out["mean_acceptance_length"], 4.0)


if __name__ == "__main__":
    unittest.main()
