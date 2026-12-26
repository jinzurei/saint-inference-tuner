import unittest
from unittest import mock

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

    def test_empty_never_passes(self):
        self.assertFalse(idc.compare({}, {})["identical"])


if __name__ == "__main__":
    unittest.main()


class IdentityEmptyTraceTests(unittest.TestCase):
    def test_empty_on_one_side_is_unverifiable(self):
        with self.assertRaisesRegex(ValueError, "prompt 'p' candidate has no token IDs"):
            idc.compare({"p": {"tokens": [1], "text": "a"}}, {"p": {"tokens": [], "text": "a"}})

    def test_missing_key_and_none_are_unverifiable(self):
        with self.assertRaisesRegex(ValueError, "prompt 'p' baseline has no token IDs"):
            idc.compare({"p": {"text": "a"}}, {"p": {"tokens": [1], "text": "a"}})
        with self.assertRaisesRegex(ValueError, "prompt 'p' baseline has no token IDs"):
            idc.compare({"p": {"tokens": None, "text": "a"}}, {"p": {"tokens": [1], "text": "a"}})

    def test_both_empty_cannot_verify(self):
        with self.assertRaisesRegex(ValueError, "no token IDs"):
            idc.compare({"p": {"tokens": [], "text": "a"}}, {"p": {"tokens": [], "text": "b"}})

    def test_token_zero_is_valid(self):
        r = idc.compare_one({"tokens": [0]}, {"tokens": [0]})
        self.assertTrue(r["identical"])
        self.assertEqual(r["generated_tokens_base"], 1)

    def test_string_and_bool_tokens_rejected_by_api(self):
        with self.assertRaises(ValueError):
            idc.compare_one({"tokens": "ab"}, {"tokens": "ab"})
        with self.assertRaises(ValueError):
            idc.compare_one({"tokens": [True]}, {"tokens": [1]})
        with self.assertRaises(ValueError):
            idc.compare_one({"tokens": [1.5]}, {"tokens": [1]})
        with self.assertRaises(ValueError):
            idc.compare_one({"tokens": [-1]}, {"tokens": [-1]})

    def test_tokens_missing_flag_is_unverifiable(self):
        with self.assertRaisesRegex(ValueError, "baseline has no token IDs"):
            idc.compare_one({"tokens": [1], "tokens_missing": True}, {"tokens": [1]})

    def test_generated_counts_are_reported(self):
        r = idc.compare({"p": {"tokens": [1, 2]}}, {"p": {"tokens": [1, 2, 3]}})
        self.assertEqual(r["generated_tokens_base"], 2)
        self.assertEqual(r["generated_tokens_cand"], 3)
        self.assertEqual(r["per_prompt"]["p"]["generated_tokens_cand"], 3)

class IdentityCollectTests(unittest.TestCase):
    def test_collect_marks_missing_tokens(self):
        payload = {"content": "hello"}

        class Resp:
            def read(self):
                import json
                return json.dumps(payload).encode()
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        with mock.patch("urllib.request.urlopen", return_value=Resp()):
            out = idc.collect("http://127.0.0.1:9", [{"id": "p", "prompt": "hi"}], n_predict=4)
        self.assertTrue(out["p"]["tokens_missing"])
        self.assertEqual(out["p"]["tokens"], [])
        self.assertEqual(out["p"]["text"], "hello")

