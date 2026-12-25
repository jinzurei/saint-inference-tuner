"""Tests for hints.thinking_budget_hint (P17): the opt-in, output-changing
thinking-budget advice. Advice text only; no setting is changed anywhere.
"""
import os
import sys
import unittest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import hints


class TestThinkingBudgetHint(unittest.TestCase):

    def test_not_reasoning_model(self):
        result = hints.thinking_budget_hint(is_reasoning_model=False)
        self.assertFalse(result["applies"])
        self.assertEqual(result["reason"], "not a reasoning model")
        self.assertEqual(result["advice"], hints.ADVICE_ONLY)

    def test_default_is_not_reasoning(self):
        result = hints.thinking_budget_hint()
        self.assertFalse(result["applies"])
        self.assertEqual(result["reason"], "not a reasoning model")

    def test_budget_tokens_zero(self):
        result = hints.thinking_budget_hint(is_reasoning_model=True,
                                            budget_tokens=0)
        self.assertTrue(result["applies"])
        self.assertTrue(result["output_changing"])
        self.assertTrue(result["opt_in"])
        self.assertIn("--reasoning-budget 0", result["suggested_flags"])
        self.assertIn("end thinking immediately", result["hint"])

    def test_budget_tokens_positive(self):
        result = hints.thinking_budget_hint(is_reasoning_model=True,
                                            budget_tokens=1024)
        self.assertTrue(result["applies"])
        self.assertIn("--reasoning-budget 1024", result["suggested_flags"])

    def test_budget_tokens_rejects_bool(self):
        with self.assertRaises(ValueError):
            hints.thinking_budget_hint(is_reasoning_model=True,
                                       budget_tokens=True)

    def test_budget_tokens_rejects_negative(self):
        with self.assertRaises(ValueError):
            hints.thinking_budget_hint(is_reasoning_model=True,
                                       budget_tokens=-1)

    def test_budget_tokens_rejects_float(self):
        with self.assertRaises(ValueError):
            hints.thinking_budget_hint(is_reasoning_model=True,
                                       budget_tokens=1.5)

    def test_budget_tokens_rejects_string(self):
        with self.assertRaises(ValueError):
            hints.thinking_budget_hint(is_reasoning_model=True,
                                       budget_tokens="100")

    def test_bias_without_token_id_raises(self):
        with self.assertRaises(ValueError):
            hints.thinking_budget_hint(is_reasoning_model=True, bias=5.0)

    def test_token_id_without_bias_raises(self):
        with self.assertRaises(ValueError):
            hints.thinking_budget_hint(is_reasoning_model=True,
                                       think_end_token_id=123)

    def test_bias_rejects_bool(self):
        with self.assertRaises(ValueError):
            hints.thinking_budget_hint(is_reasoning_model=True,
                                       think_end_token_id=123, bias=True)

    def test_bias_rejects_string(self):
        with self.assertRaises(ValueError):
            hints.thinking_budget_hint(is_reasoning_model=True,
                                       think_end_token_id=123, bias="high")

    def test_logit_bias_positive(self):
        result = hints.thinking_budget_hint(is_reasoning_model=True,
                                            think_end_token_id=123,
                                            bias=5.0)
        self.assertTrue(result["applies"])
        self.assertIn("--logit-bias 123+5.0", result["suggested_flags"])

    def test_logit_bias_negative(self):
        result = hints.thinking_budget_hint(is_reasoning_model=True,
                                            think_end_token_id=123,
                                            bias=-3.5)
        self.assertTrue(result["applies"])
        self.assertIn("--logit-bias 123-3.5", result["suggested_flags"])

    def test_logit_bias_zero(self):
        result = hints.thinking_budget_hint(is_reasoning_model=True,
                                            think_end_token_id=123,
                                            bias=0)
        self.assertTrue(result["applies"])
        self.assertIn("--logit-bias 123+0", result["suggested_flags"])

    def test_both_budget_and_bias(self):
        result = hints.thinking_budget_hint(is_reasoning_model=True,
                                            budget_tokens=512,
                                            think_end_token_id=42,
                                            bias=-2.0)
        self.assertTrue(result["applies"])
        self.assertIn("--reasoning-budget 512", result["suggested_flags"])
        self.assertIn("--logit-bias 42-2.0", result["suggested_flags"])

    def test_neither_budget_nor_bias_generic_hint(self):
        result = hints.thinking_budget_hint(is_reasoning_model=True)
        self.assertTrue(result["applies"])
        self.assertEqual(result["suggested_flags"], [])
        self.assertIn("consider setting a thinking budget", result["hint"])

    def test_measures_field(self):
        result = hints.thinking_budget_hint(is_reasoning_model=True)
        self.assertEqual(result["measures"],
                         "wall-clock time to a finished answer, not tokens "
                         "per second")

    def test_label_field(self):
        result = hints.thinking_budget_hint(is_reasoning_model=True)
        self.assertEqual(result["label"], hints.THINKING_LABEL)

    def test_think_end_token_id_rejects_bool(self):
        with self.assertRaises(ValueError):
            hints.thinking_budget_hint(is_reasoning_model=True,
                                       think_end_token_id=True, bias=1.0)

    def test_think_end_token_id_rejects_negative(self):
        with self.assertRaises(ValueError):
            hints.thinking_budget_hint(is_reasoning_model=True,
                                       think_end_token_id=-5, bias=1.0)

    def test_think_end_token_id_rejects_float(self):
        with self.assertRaises(ValueError):
            hints.thinking_budget_hint(is_reasoning_model=True,
                                       think_end_token_id=1.5, bias=1.0)


if __name__ == "__main__":
    unittest.main()
