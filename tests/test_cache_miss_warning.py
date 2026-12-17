"""Tests for the report-only cache-miss warning (item 32)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from saint_observer import cache_miss_warning as cmw
from saint_observer import oslayer


class PredictTests(unittest.TestCase):
    def test_long_after_short_cache_off_warns(self):
        p = cmw.predict(13000, 500, cache_ram_mib=0, prompt_tps=400)
        self.assertTrue(p["warn"])
        self.assertAlmostEqual(p["expected_delay_s"], 32.5)

    def test_short_prompt_no_warn(self):
        self.assertFalse(cmw.predict(500, 13000, 0)["warn"])

    def test_cache_ram_on_no_warn(self):
        self.assertFalse(cmw.predict(13000, 500, cache_ram_mib=8192)["warn"])

    def test_first_request_no_warn(self):
        self.assertFalse(cmw.predict(13000, None, 0)["warn"])

    def test_previous_long_no_warn(self):
        self.assertFalse(cmw.predict(13000, 13200, 0)["warn"])

    def test_no_tps_no_delay(self):
        self.assertIsNone(cmw.predict(13000, 500, 0)["expected_delay_s"])


class ReplayTests(unittest.TestCase):
    def test_uses_only_prior_requests(self):
        recs = [
            {"prompt_n": 13235, "cache_n": 0},
            {"prompt_n": 31, "cache_n": 13204},
            {"prompt_n": 500, "cache_n": 0},
            {"prompt_n": 13235, "cache_n": 0},
        ]
        out = cmw.replay_session(recs, 0)
        self.assertEqual([p["warn"] for p in out], [False, False, False, True])

    def test_total_prompt_tokens(self):
        self.assertEqual(cmw.total_prompt_tokens({"prompt_n": 31, "cache_n": 13204}), 13235)
        self.assertIsNone(cmw.total_prompt_tokens({"cache_n": 3}))

    def test_unknown_os_phrase(self):
        self.assertEqual(oslayer.UNKNOWN_PHRASE,
                         "Saint could not confirm support on this machine, so it will not recommend this.")
        lines = cmw.os_lines({"os": "unknown"})
        self.assertIn("Saint could not confirm support on this machine, so it will not recommend this.", lines)


if __name__ == "__main__":
    unittest.main()
