"""Tests for saint_observer.reasoning_guard module."""

import os
import tempfile
import unittest

from saint_observer import reasoning_guard


class TestReasoningGuardLayDict(unittest.TestCase):
    """Tests for the REASONING_GUARD_LAY constant."""

    def test_lay_dict_has_all_four_keys(self):
        """REASONING_GUARD_LAY must have keys what, pros, cons, who."""
        expected_keys = {"what", "pros", "cons", "who"}
        self.assertEqual(set(reasoning_guard.REASONING_GUARD_LAY.keys()), expected_keys)

    def test_lay_dict_values_are_non_empty(self):
        """All values in REASONING_GUARD_LAY must be non-empty strings."""
        for key, value in reasoning_guard.REASONING_GUARD_LAY.items():
            self.assertIsInstance(value, str, f"Value for key {key} is not a string")
            self.assertGreater(len(value), 0, f"Value for key {key} is empty")


class TestEstimateTokens(unittest.TestCase):
    """Tests for estimate_tokens function."""

    def test_empty_string(self):
        """Empty string should return 0 tokens."""
        self.assertEqual(reasoning_guard.estimate_tokens(""), 0)

    def test_short_string(self):
        """A 4-character string should estimate to 1 token."""
        self.assertEqual(reasoning_guard.estimate_tokens("abcd"), 1)

    def test_ceiling_behavior(self):
        """5 characters should ceil to 2 tokens."""
        self.assertEqual(reasoning_guard.estimate_tokens("abcde"), 2)

    def test_non_string_raises(self):
        """Non-string input should raise ValueError."""
        with self.assertRaises(ValueError):
            reasoning_guard.estimate_tokens(123)


class TestSplitReasoning(unittest.TestCase):
    """Tests for split_reasoning function."""

    def test_no_tags(self):
        """Text without tags returns empty reasoning and full answer."""
        reasoning, answer = reasoning_guard.split_reasoning("hello world")
        self.assertEqual(reasoning, "")
        self.assertEqual(answer, "hello world")

    def test_complete_tags(self):
        """Text with complete tags splits correctly."""
        text = "<think>deep thought</think>the answer"
        reasoning, answer = reasoning_guard.split_reasoning(text)
        self.assertEqual(reasoning, "deep thought")
        self.assertEqual(answer, "the answer")

    def test_missing_close_tag(self):
        """Text with open tag but no close tag treats all as reasoning."""
        text = "<think>some reasoning without close"
        reasoning, answer = reasoning_guard.split_reasoning(text)
        self.assertEqual(reasoning, "some reasoning without close")
        self.assertEqual(answer, "")

    def test_non_string_raises(self):
        """Non-string input should raise ValueError."""
        with self.assertRaises(ValueError):
            reasoning_guard.split_reasoning(None)


class TestKvBytesPerToken(unittest.TestCase):
    """Tests for kv_bytes_per_token function."""

    def test_f16_calculation(self):
        """f16 cache type uses 2 bytes per element."""
        result = reasoning_guard.kv_bytes_per_token(32, 8, 128, "f16")
        # 32 * 8 * 128 * 2 * 2 = 131072
        self.assertAlmostEqual(result, 131072.0)

    def test_q8_0_calculation(self):
        """q8_0 cache type uses 34/32 bytes per element."""
        result = reasoning_guard.kv_bytes_per_token(32, 8, 128, "q8_0")
        expected = 32 * 8 * 128 * 2 * (34.0 / 32.0)
        self.assertAlmostEqual(result, expected)

    def test_q4_0_calculation(self):
        """q4_0 cache type uses 18/32 bytes per element."""
        result = reasoning_guard.kv_bytes_per_token(32, 8, 128, "q4_0")
        expected = 32 * 8 * 128 * 2 * (18.0 / 32.0)
        self.assertAlmostEqual(result, expected)

    def test_invalid_cache_type_raises(self):
        """Invalid cache_type should raise ValueError."""
        with self.assertRaises(ValueError):
            reasoning_guard.kv_bytes_per_token(32, 8, 128, "invalid")

    def test_zero_layers_raises(self):
        """Zero layers should raise ValueError."""
        with self.assertRaises(ValueError):
            reasoning_guard.kv_bytes_per_token(0, 8, 128, "f16")


class TestSuggestThinkingBudget(unittest.TestCase):
    """Tests for suggest_thinking_budget function."""

    def test_normal_budget(self):
        """Normal case returns positive budget."""
        result = reasoning_guard.suggest_thinking_budget(4096, 1000, 512)
        self.assertEqual(result, 2584)

    def test_zero_budget_when_exact(self):
        """When prompt + reserve equals n_ctx, budget is 0."""
        result = reasoning_guard.suggest_thinking_budget(4096, 3584, 512)
        self.assertEqual(result, 0)

    def test_negative_clamped_to_zero(self):
        """When prompt + reserve exceeds n_ctx, budget is clamped to 0."""
        result = reasoning_guard.suggest_thinking_budget(1000, 900, 500)
        self.assertEqual(result, 0)

    def test_invalid_n_ctx_raises(self):
        """Non-positive n_ctx should raise ValueError."""
        with self.assertRaises(ValueError):
            reasoning_guard.suggest_thinking_budget(0, 100, 50)


class TestRenderText(unittest.TestCase):
    """Tests for render_text function."""

    def test_ok_level(self):
        """OK level renders with [OK] icon."""
        result = reasoning_guard.render_text({
            "level": "ok",
            "remaining": 1000,
            "message": "all good",
        })
        self.assertIn("[OK]", result)
        self.assertIn("1000", result)
        self.assertIn("all good", result)

    def test_overflow_level(self):
        """Overflow level renders with [OVERFLOW] icon."""
        result = reasoning_guard.render_text({
            "level": "overflow",
            "remaining": -50,
            "message": "too full",
        })
        self.assertIn("[OVERFLOW]", result)
        self.assertIn("-50", result)

    def test_missing_keys_raises(self):
        """Missing keys should raise ValueError."""
        with self.assertRaises(ValueError):
            reasoning_guard.render_text({"level": "ok"})


class TestFetchModelInfo(unittest.TestCase):
    """Tests for fetch_model_info with injectable opener."""

    def test_injected_opener(self):
        """Injected opener is used instead of network."""
        class FakeResponse:
            def read(self):
                return b'{"model": "test"}'

        def fake_opener(url):
            return FakeResponse()

        result = reasoning_guard.fetch_model_info(
            "http://fake.local/model", opener=fake_opener
        )
        self.assertEqual(result, '{"model": "test"}')

    def test_empty_url_raises(self):
        """Empty URL should raise ValueError."""
        with self.assertRaises(ValueError):
            reasoning_guard.fetch_model_info("")

    def test_non_string_url_raises(self):
        """Non-string URL should raise ValueError."""
        with self.assertRaises(ValueError):
            reasoning_guard.fetch_model_info(12345)


class TestReasoningTracker(unittest.TestCase):
    """Tests for ReasoningTracker class."""

    def test_initial_state(self):
        """Fresh tracker has zero used and full remaining."""
        tracker = reasoning_guard.ReasoningTracker(4096)
        self.assertEqual(tracker.used, 0)
        self.assertEqual(tracker.remaining, 4096)
        self.assertEqual(tracker.reasoning_share, 0.0)

    def test_add_tokens(self):
        """Adding tokens updates used and remaining correctly."""
        tracker = reasoning_guard.ReasoningTracker(4096)
        tracker.add_prompt(100)
        tracker.add_reasoning(200)
        tracker.add_answer(50)
        self.assertEqual(tracker.used, 350)
        self.assertEqual(tracker.remaining, 3746)

    def test_reasoning_share(self):
        """reasoning_share reflects fraction of used tokens that are reasoning."""
        tracker = reasoning_guard.ReasoningTracker(4096)
        tracker.add_prompt(100)
        tracker.add_reasoning(300)
        tracker.add_answer(100)
        # used = 500, reasoning = 300, share = 0.6
        self.assertAlmostEqual(tracker.reasoning_share, 0.6)

    def test_check_ok(self):
        """Check returns ok level when usage is low."""
        tracker = reasoning_guard.ReasoningTracker(4096, warn_fraction=0.85, reserve_answer_tokens=512)
        tracker.add_prompt(100)
        result = tracker.check()
        self.assertEqual(result["level"], "ok")
        self.assertEqual(result["remaining"], 3996)

    def test_check_warn_by_fraction(self):
        """Check returns warn when used >= warn_fraction * n_ctx."""
        tracker = reasoning_guard.ReasoningTracker(1000, warn_fraction=0.85, reserve_answer_tokens=100)
        tracker.add_prompt(860)
        result = tracker.check()
        self.assertEqual(result["level"], "warn")

    def test_check_warn_by_reserve(self):
        """Check returns warn when remaining < reserve_answer_tokens."""
        tracker = reasoning_guard.ReasoningTracker(1000, warn_fraction=0.95, reserve_answer_tokens=200)
        tracker.add_prompt(810)
        result = tracker.check()
        self.assertEqual(result["level"], "warn")

    def test_check_overflow(self):
        """Check returns overflow when used >= n_ctx."""
        tracker = reasoning_guard.ReasoningTracker(1000, warn_fraction=0.85, reserve_answer_tokens=100)
        tracker.add_prompt(1000)
        result = tracker.check()
        self.assertEqual(result["level"], "overflow")
        self.assertEqual(result["remaining"], 0)

    def test_invalid_n_ctx_raises(self):
        """Non-positive n_ctx should raise ValueError."""
        with self.assertRaises(ValueError):
            reasoning_guard.ReasoningTracker(0)

    def test_invalid_warn_fraction_raises(self):
        """warn_fraction outside (0, 1] should raise ValueError."""
        with self.assertRaises(ValueError):
            reasoning_guard.ReasoningTracker(1000, warn_fraction=0.0)
        with self.assertRaises(ValueError):
            reasoning_guard.ReasoningTracker(1000, warn_fraction=1.5)

    def test_add_negative_raises(self):
        """Adding negative tokens should raise ValueError."""
        tracker = reasoning_guard.ReasoningTracker(1000)
        with self.assertRaises(ValueError):
            tracker.add_prompt(-1)
        with self.assertRaises(ValueError):
            tracker.add_reasoning(-5)
        with self.assertRaises(ValueError):
            tracker.add_answer(-10)


class TestNoNetworkInTests(unittest.TestCase):
    """Verify that tests can run in an isolated temp directory without network."""

    def test_temp_dir_creation(self):
        """Confirm we can create a temp dir using TMPDIR env var."""
        tmpdir = tempfile.gettempdir()
        d = tempfile.mkdtemp(dir=tmpdir)
        self.assertTrue(os.path.isdir(d))
        # Delete-nothing rule: we do NOT delete this directory.
        # Leave it in place and let /tmp reap itself on reboot.

    def test_module_importable_without_network(self):
        """Module imports cleanly without any network access."""
        # If this test passes, the module loaded without network calls.
        self.assertTrue(hasattr(reasoning_guard, "ReasoningTracker"))
        self.assertTrue(hasattr(reasoning_guard, "REASONING_GUARD_LAY"))


if __name__ == "__main__":
    unittest.main()
