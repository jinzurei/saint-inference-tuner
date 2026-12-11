"""Tests for speed_ladder.build_ladder() with Laplace-specific default inputs."""
import sys
import os
import unittest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
from saint_observer.speed_ladder import build_ladder, render_text, render_json, NO_ESTIMATE, LABEL_CHANGES
from saint_observer.ladder_defaults import laplace_current, laplace_upgrades, DEFAULT_SPEC


class TestSpeedLadder(unittest.TestCase):
    def test_build_ladder_returns_one_row_per_upgrade_plus_current_and_stacked(self):
        current = laplace_current()
        upgrades = laplace_upgrades()
        ladder = build_ladder(current, upgrades, include_output_changing=True)
        rows = ladder["rows"]
        # 1 current + 5 upgrades + 1 stacked
        self.assertEqual(len(rows), 7)
        self.assertEqual(rows[0]["kind"], "current")
        for i in range(1, 6):
            self.assertEqual(rows[i]["kind"], "upgrade")
        self.assertEqual(rows[6]["kind"], "stacked")

    def test_every_row_has_estimate_or_no_estimate_with_reason(self):
        current = laplace_current()
        upgrades = laplace_upgrades()
        ladder = build_ladder(current, upgrades, include_output_changing=True)
        for row in ladder["rows"]:
            # Every row either has a numeric decode estimate or no_estimate with a reason
            has_decode = row["decode_tps"] is not None and row["no_estimate"] is None
            has_no_estimate = row["no_estimate"] is not None and len(row["no_estimate"]) > 0
            self.assertTrue(has_decode or has_no_estimate,
                            "row %s must have either decode_tps or no_estimate with a reason" % row["name"])

    def test_ngram_mod_decode_estimate_within_tolerance(self):
        current = laplace_current()
        upgrades = laplace_upgrades()
        ladder = build_ladder(current, upgrades, include_output_changing=False)
        rows = ladder["rows"]
        # Find the ngram-mod row (the "extra" dict is flattened onto the
        # row by _row, so the real key is row["upgrade_id"]; use .get so the
        # current/stacked rows do not raise KeyError)
        ngram_row = next((r for r in rows if r.get("upgrade_id") == "ngram-mod"), None)
        self.assertIsNotNone(ngram_row)
        self.assertIsNotNone(ngram_row["decode_tps"])
        # Expected: 33.7 * 35.8 / 29.4
        expected = 33.7 * 35.8 / 29.4
        actual = ngram_row["decode_tps"]["value"]
        self.assertAlmostEqual(actual, expected, places=2,
                               msg="ngram-mod decode estimate must be 33.7 * 35.8 / 29.4 within 0.01")

    def test_mtp_and_dflash2_hidden_by_default_and_carry_changes_output(self):
        current = laplace_current()
        upgrades = laplace_upgrades()
        # Default: include_output_changing=False
        ladder_hidden = build_ladder(current, upgrades, include_output_changing=False)
        ids_hidden = [r.get("upgrade_id") for r in ladder_hidden["rows"] if r["kind"] == "upgrade"]
        self.assertNotIn("mtp-drafting", ids_hidden)
        self.assertNotIn("dflash2-drafting", ids_hidden)
        # Opt in: include_output_changing=True
        ladder_shown = build_ladder(current, upgrades, include_output_changing=True)
        ids_shown = [r.get("upgrade_id") for r in ladder_shown["rows"] if r["kind"] == "upgrade"]
        self.assertIn("mtp-drafting", ids_shown)
        self.assertIn("dflash2-drafting", ids_shown)
        # Both carry changes_output
        mtp_row = next((r for r in ladder_shown["rows"] if r.get("upgrade_id") == "mtp-drafting"), None)
        dflash_row = next((r for r in ladder_shown["rows"] if r.get("upgrade_id") == "dflash2-drafting"), None)
        self.assertIsNotNone(mtp_row)
        self.assertIsNotNone(dflash_row)
        self.assertTrue(mtp_row["changes_output"])
        self.assertTrue(dflash_row["changes_output"])
        # Their notes mention the wording
        self.assertIn(LABEL_CHANGES, mtp_row["note"])
        self.assertIn(LABEL_CHANGES, dflash_row["note"])

    def test_render_text_runs(self):
        current = laplace_current()
        upgrades = laplace_upgrades()
        ladder = build_ladder(current, upgrades, include_output_changing=True)
        text = render_text(ladder)
        self.assertIsInstance(text, str)
        self.assertGreater(len(text), 0)

    def test_render_json_runs(self):
        current = laplace_current()
        upgrades = laplace_upgrades()
        ladder = build_ladder(current, upgrades, include_output_changing=True)
        json_text = render_json(ladder)
        self.assertIsInstance(json_text, str)
        self.assertGreater(len(json_text), 0)


if __name__ == "__main__":
    unittest.main()
