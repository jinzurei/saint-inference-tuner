import unittest

from saint_observer import identity as idc


class Identity(unittest.TestCase):
    def test_identical_passes(self):
        b = {"p1": {"tokens": [1, 2, 3], "text": "abc"}, "p2": {"tokens": [4], "text": "d"}}
        r = idc.compare(b, {k: dict(v) for k, v in b.items()})
        self.assertTrue(r["identical"])
        self.assertEqual(r["label"], "output unchanged")
        self.assertEqual((r["passed"], r["total"]), (2, 2))

    def test_mismatch_reports_first_divergence_and_margin(self):
        b = {"p": {"tokens": [1, 2, 3, 4], "text": "x", "top2": [[-0.1, -3], [-0.1, -2], [-0.69, -0.70], [-0.1, -4]]}}
        c = {"p": {"tokens": [1, 2, 9, 4], "text": "y"}}
        r = idc.compare(b, c)
        self.assertFalse(r["identical"])
        self.assertEqual(r["label"], "changes output")
        self.assertEqual(r["per_prompt"]["p"]["first_divergence"], 2)
        self.assertAlmostEqual(r["per_prompt"]["p"]["base_top2_margin"], 0.01, places=6)

    def test_length_difference_is_a_mismatch(self):
        r = idc.compare({"p": {"tokens": [1, 2]}}, {"p": {"tokens": [1, 2, 3]}})
        self.assertFalse(r["identical"])
        self.assertEqual(r["per_prompt"]["p"]["first_divergence"], 2)

    def test_missing_prompt_fails(self):
        r = idc.compare({"p": {"tokens": [1]}}, {})
        self.assertFalse(r["identical"])

    def test_no_token_evidence_cannot_verify_identity(self):
        empty = {"tokens": [], "text": "a"}
        valid = {"tokens": [0], "text": "a"}
        for base, cand, side in (
            (empty, empty, "baseline"),
            (empty, {"tokens": [], "text": "b"}, "baseline"),
            (empty, valid, "baseline"),
            (valid, empty, "candidate"),
            (valid, {"text": "a"}, "candidate"),
        ):
            with self.subTest(base=base, cand=cand):
                with self.assertRaisesRegex(ValueError, side + " has no token IDs"):
                    idc.compare({"p": base}, {"p": cand})
        self.assertTrue(idc.compare_one(valid, valid)["identical"])

    def test_empty_never_passes(self):
        self.assertFalse(idc.compare({}, {})["identical"])


if __name__ == "__main__":
    unittest.main()
