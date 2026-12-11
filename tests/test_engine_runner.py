"""
test_engine_runner.py - Tests for saint_observer.engine_runner module.

Uses class-based unittest.TestCase style. All network calls are injectable.
No pytest tmp_path. Uses tempfile.mkdtemp with TMPDIR.
"""

import hashlib
import json
import os
import tempfile
import unittest

from saint_observer import engine_runner
from saint_observer.engine_runner import (
    ENGINE_RUNNER_LAY,
    ENGINES,
    EngineConfig,
    build_command,
    run_prompt,
    summarize,
    compare_table,
    parse_vram_mib,
    make_scratch_dir,
)


class TestEngineRunnerLay(unittest.TestCase):
    """Tests for the ENGINE_RUNNER_LAY constant."""

    def test_lay_dict_has_all_four_keys(self):
        """ENGINE_RUNNER_LAY must have exactly the keys what, pros, cons, who."""
        expected_keys = {"what", "pros", "cons", "who"}
        self.assertEqual(set(ENGINE_RUNNER_LAY.keys()), expected_keys)

    def test_lay_dict_values_are_non_empty(self):
        """All values in ENGINE_RUNNER_LAY must be non-empty strings."""
        for key, value in ENGINE_RUNNER_LAY.items():
            self.assertIsInstance(value, str, f"Value for key '{key}' is not a string")
            self.assertGreater(len(value.strip()), 0, f"Value for key '{key}' is empty")

    def test_lay_dict_no_em_or_en_dashes(self):
        """No em dashes or en dashes anywhere in ENGINE_RUNNER_LAY values."""
        for key, value in ENGINE_RUNNER_LAY.items():
            self.assertNotIn("\u2014", value, f"Em dash found in value for key '{key}'")
            self.assertNotIn("\u2013", value, f"En dash found in value for key '{key}'")


class TestEnginesDict(unittest.TestCase):
    """Tests for the ENGINES constant."""

    def test_engines_has_known_ids(self):
        """ENGINES must contain llama-server, ik_llama, and lamq."""
        self.assertIn("llama-server", ENGINES)
        self.assertIn("ik_llama", ENGINES)
        self.assertIn("lamq", ENGINES)

    def test_engines_values_are_non_empty(self):
        """All engine descriptions must be non-empty strings."""
        for engine_id, desc in ENGINES.items():
            self.assertIsInstance(desc, str)
            self.assertGreater(len(desc.strip()), 0)


class TestEngineConfig(unittest.TestCase):
    """Tests for the EngineConfig dataclass."""

    def test_engine_config_defaults(self):
        """EngineConfig should have sensible defaults for args and env."""
        cfg = EngineConfig(name="test", binary="/usr/bin/test")
        self.assertEqual(cfg.name, "test")
        self.assertEqual(cfg.binary, "/usr/bin/test")
        self.assertEqual(cfg.args, [])
        self.assertEqual(cfg.env, {})

    def test_engine_config_with_full_args(self):
        """EngineConfig should store all provided fields."""
        cfg = EngineConfig(
            name="llama-server",
            binary="/opt/llama/llama-server",
            args=["--ctx-size", "4096", "--threads", "8"],
            env={"CUDA_VISIBLE_DEVICES": "0"},
        )
        self.assertEqual(cfg.name, "llama-server")
        self.assertEqual(cfg.args, ["--ctx-size", "4096", "--threads", "8"])
        self.assertEqual(cfg.env, {"CUDA_VISIBLE_DEVICES": "0"})


class TestBuildCommand(unittest.TestCase):
    """Tests for build_command function."""

    def test_build_command_basic(self):
        """build_command should produce correct basic command list."""
        cfg = EngineConfig(name="test", binary="/bin/engine")
        result = build_command(cfg, "/models/test.gguf", 8080)
        self.assertEqual(result, ["/bin/engine", "--model", "/models/test.gguf", "--port", "8080"])

    def test_build_command_with_extra(self):
        """build_command should append extra arguments."""
        cfg = EngineConfig(name="test", binary="/bin/engine", args=["--flag"])
        result = build_command(cfg, "model.gguf", 9090, extra=["--verbose", "--log-disable"])
        self.assertEqual(
            result,
            ["/bin/engine", "--flag", "--model", "model.gguf", "--port", "9090", "--verbose", "--log-disable"],
        )

    def test_build_command_port_as_int(self):
        """build_command should convert port to string correctly."""
        cfg = EngineConfig(name="test", binary="/bin/engine")
        result = build_command(cfg, "m.gguf", 12345)
        self.assertIn("12345", result)


class TestRunPrompt(unittest.TestCase):
    """Tests for run_prompt with injectable post callable."""

    def _make_post(self, response_dict):
        """Create a fake post callable that returns a JSON response."""
        payload = json.dumps(response_dict).encode("utf-8")

        def fake_post(url, data, headers):
            return payload

        return fake_post

    def test_run_prompt_extracts_metrics(self):
        """run_prompt should correctly extract all metrics from response."""
        token_ids = [100, 200, 300, 400]
        token_str = ",".join(str(t) for t in token_ids)
        expected_md5 = hashlib.md5(token_str.encode("utf-8")).hexdigest()

        response = {
            "timings": {
                "predicted_per_second": 42.5,
                "prompt_per_second": 150.3,
            },
            "tokens": token_ids,
            "tokens_evaluated": 4,
        }

        result = run_prompt(
            "http://127.0.0.1:8080",
            "Hello world",
            128,
            post=self._make_post(response),
        )

        self.assertAlmostEqual(result["decode_tps"], 42.5)
        self.assertAlmostEqual(result["prefill_tps"], 150.3)
        self.assertEqual(result["tokens_md5"], expected_md5)
        self.assertEqual(result["n_predicted"], 4)

    def test_run_prompt_sends_correct_payload(self):
        """run_prompt should send the correct payload structure."""
        captured_data = {}

        def capturing_post(url, data, headers):
            captured_data["url"] = url
            captured_data["payload"] = json.loads(data)
            return json.dumps({
                "timings": {"predicted_per_second": 10.0, "prompt_per_second": 20.0},
                "tokens": [1, 2, 3],
                "tokens_evaluated": 3,
            }).encode("utf-8")

        run_prompt(
            "http://localhost:9999",
            "test prompt",
            64,
            post=capturing_post,
        )

        payload = captured_data["payload"]
        self.assertEqual(payload["prompt"], "test prompt")
        self.assertEqual(payload["temperature"], 0)
        self.assertEqual(payload["top_k"], 1)
        self.assertEqual(payload["seed"], 1)
        self.assertTrue(payload["ignore_eos"])
        self.assertFalse(payload["cache_prompt"])
        self.assertEqual(payload["n_predict"], 64)
        self.assertTrue(payload["return_tokens"])

    def test_run_prompt_handles_missing_timings(self):
        """run_prompt should default to 0.0 when timings are missing."""
        response = {
            "tokens": [1, 2],
            "tokens_evaluated": 2,
        }

        result = run_prompt(
            "http://localhost:8080",
            "hi",
            10,
            post=self._make_post(response),
        )

        self.assertEqual(result["decode_tps"], 0.0)
        self.assertEqual(result["prefill_tps"], 0.0)


class TestSummarize(unittest.TestCase):
    """Tests for summarize function."""

    def test_summarize_median_values(self):
        """summarize should compute correct median values."""
        results = {
            "engine_a": [
                {"decode_tps": 10.0, "prefill_tps": 100.0, "tokens_md5": "abc", "n_predicted": 5},
                {"decode_tps": 20.0, "prefill_tps": 200.0, "tokens_md5": "abc", "n_predicted": 5},
                {"decode_tps": 30.0, "prefill_tps": 300.0, "tokens_md5": "abc", "n_predicted": 5},
            ],
        }
        summary = summarize(results)
        self.assertAlmostEqual(summary["engine_a"]["median_decode_tps"], 20.0)
        self.assertAlmostEqual(summary["engine_a"]["median_prefill_tps"], 200.0)

    def test_summarize_deterministic_detection(self):
        """summarize should detect deterministic output when all md5 match."""
        results = {
            "engine_a": [
                {"decode_tps": 10.0, "prefill_tps": 100.0, "tokens_md5": "same", "n_predicted": 5},
                {"decode_tps": 12.0, "prefill_tps": 110.0, "tokens_md5": "same", "n_predicted": 5},
            ],
        }
        summary = summarize(results)
        self.assertTrue(summary["engine_a"]["deterministic"])

    def test_summarize_non_deterministic_detection(self):
        """summarize should detect non-deterministic output when md5 differ."""
        results = {
            "engine_a": [
                {"decode_tps": 10.0, "prefill_tps": 100.0, "tokens_md5": "aaa", "n_predicted": 5},
                {"decode_tps": 12.0, "prefill_tps": 110.0, "tokens_md5": "bbb", "n_predicted": 5},
            ],
        }
        summary = summarize(results)
        self.assertFalse(summary["engine_a"]["deterministic"])

    def test_summarize_identical_to(self):
        """summarize should correctly identify identical output across engines."""
        results = {
            "engine_a": [
                {"decode_tps": 10.0, "prefill_tps": 100.0, "tokens_md5": "same", "n_predicted": 5},
            ],
            "engine_b": [
                {"decode_tps": 15.0, "prefill_tps": 120.0, "tokens_md5": "same", "n_predicted": 5},
            ],
            "engine_c": [
                {"decode_tps": 20.0, "prefill_tps": 130.0, "tokens_md5": "different", "n_predicted": 5},
            ],
        }
        summary = summarize(results)
        self.assertTrue(summary["engine_a"]["identical_to"]["engine_b"])
        self.assertFalse(summary["engine_a"]["identical_to"]["engine_c"])

    def test_summarize_empty_results(self):
        """summarize should handle empty result lists gracefully."""
        results = {"engine_a": []}
        summary = summarize(results)
        self.assertEqual(summary["engine_a"]["median_decode_tps"], 0.0)
        self.assertEqual(summary["engine_a"]["median_prefill_tps"], 0.0)
        self.assertTrue(summary["engine_a"]["deterministic"])


class TestCompareTable(unittest.TestCase):
    """Tests for compare_table function."""

    def test_compare_table_basic_structure(self):
        """compare_table should produce a valid markdown table."""
        summary = {
            "engine_a": {
                "median_decode_tps": 20.0,
                "median_prefill_tps": 100.0,
                "deterministic": True,
                "identical_to": {},
            },
            "engine_b": {
                "median_decode_tps": 40.0,
                "median_prefill_tps": 200.0,
                "deterministic": False,
                "identical_to": {},
            },
        }
        table = compare_table(summary, "engine_a")
        self.assertIn("| engine |", table)
        self.assertIn("engine_a", table)
        self.assertIn("engine_b", table)
        self.assertIn("2.00x", table)

    def test_compare_table_baseline_not_found(self):
        """compare_table should handle missing baseline gracefully."""
        summary = {
            "engine_a": {
                "median_decode_tps": 20.0,
                "median_prefill_tps": 100.0,
                "deterministic": True,
                "identical_to": {},
            },
        }
        table = compare_table(summary, "nonexistent")
        self.assertIn("baseline not found", table)

    def test_compare_table_speedup_ratio(self):
        """compare_table should compute correct speedup ratios."""
        summary = {
            "baseline": {
                "median_decode_tps": 10.0,
                "median_prefill_tps": 50.0,
                "deterministic": True,
                "identical_to": {},
            },
            "fast_engine": {
                "median_decode_tps": 30.0,
                "median_prefill_tps": 150.0,
                "deterministic": True,
                "identical_to": {},
            },
        }
        table = compare_table(summary, "baseline")
        self.assertIn("3.00x", table)


class TestParseVramMib(unittest.TestCase):
    """Tests for parse_vram_mib function."""

    def test_parse_vram_single_gpu(self):
        """parse_vram_mib should handle single GPU output."""
        csv_text = "4096\n"
        self.assertEqual(parse_vram_mib(csv_text), 4096)

    def test_parse_vram_multiple_gpus(self):
        """parse_vram_mib should sum across multiple GPUs."""
        csv_text = "4096\n2048\n1024\n"
        self.assertEqual(parse_vram_mib(csv_text), 7168)

    def test_parse_vram_with_commas(self):
        """parse_vram_mib should handle CSV with comma-separated fields."""
        csv_text = "0, 4096\n1, 2048\n"
        self.assertEqual(parse_vram_mib(csv_text), 6144)

    def test_parse_vram_empty_input(self):
        """parse_vram_mib should return 0 for empty input."""
        self.assertEqual(parse_vram_mib(""), 0)
        self.assertEqual(parse_vram_mib("\n\n"), 0)
