"""P24 tests: ladder current and stacked rows carry real lay terms; the known-GPU table accessor."""
import unittest

from saint_observer import gpu_bandwidth, hints
from saint_observer import speed_ladder as sl
from saint_observer.ladder_defaults import laplace_current, laplace_upgrades


class TestLadderRowLay(unittest.TestCase):
    def setUp(self):
        self.rows = {r["kind"]: r for r in
                     sl.build_ladder(laplace_current(), laplace_upgrades())["rows"]}

    def test_current_and_stacked_rows_have_real_lay_text(self):
        for kind in ("current", "stacked"):
            lay = self.rows[kind]["lay"]
            self.assertEqual(set(lay), {
                "what", "why", "technical", "pros", "cons", "who"})
            for field in lay.values():
                self.assertNotIn("no plain-English entry", field)
                self.assertNotIn("has not described", field)
                self.assertGreaterEqual(len(field.strip()), 60)

    def test_hints_table_has_the_two_ladder_keys_and_no_problems(self):
        self.assertIsNotNone(hints.lay("ladder:current"))
        self.assertIsNotNone(hints.lay("ladder:stacked"))
        self.assertEqual(hints.lay_problems(), [])

    def test_text_output_shows_the_real_text(self):
        text = sl.render_text(sl.build_ladder(laplace_current(), laplace_upgrades()))
        self.assertNotIn("no plain-English entry", text)


class TestKnownGpus(unittest.TestCase):
    def test_table_is_listed_with_spec_sheet_basis(self):
        rows = gpu_bandwidth.known_gpus()
        self.assertTrue(rows)
        names = [r["gpu"] for r in rows]
        self.assertIn("RTX 5060 Ti 16GB", names)
        for r in rows:
            self.assertEqual(r["basis"], gpu_bandwidth.SPEC_SHEET)
            self.assertGreater(r["bandwidth_gbs"], 0)


if __name__ == "__main__":
    unittest.main()
