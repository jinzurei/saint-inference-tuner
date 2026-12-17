"""Unit tests for the pure helpers in bench/saint_spec_server_smoke/run_smoke.py.

Imports the script with importlib from its path and tests only the pure
functions: no network, no processes, no GPU calls. Fake responses stand in for
the server. Run from the repo root: python3 -m unittest tests.test_saint_spec_server_smoke
"""
import importlib.util
import json
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "bench", "saint_spec_server_smoke", "run_smoke.py")

_spec = importlib.util.spec_from_file_location("run_smoke", SCRIPT)
assert _spec is not None and _spec.loader is not None
run_smoke = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_smoke)


def completion_json(text="Cold moon on the pines", finish="stop",
                    completion_tokens=8, prompt_tokens=6):
    return json.dumps({
        "id": "cmpl-saint", "object": "text_completion", "model": "saint-spec",
        "created": 1765000000,
        "choices": [{"text": text, "index": 0, "finish_reason": finish}],
        "usage": {"prompt_tokens": prompt_tokens,
                  "completion_tokens": completion_tokens,
                  "total_tokens": prompt_tokens + completion_tokens}})


def chat_json(text="A quiet snowfall", finish="stop"):
    return json.dumps({
        "id": "chatcmpl-saint", "object": "chat.completion", "model": "saint-spec",
        "created": 1765000000,
        "choices": [{"index": 0,
                     "message": {"role": "assistant", "content": text},
                     "finish_reason": finish}],
        "usage": {"prompt_tokens": 9, "completion_tokens": 5, "total_tokens": 14}})


def metrics_json():
    return json.dumps({
        "drafted": 40, "accepted": 25, "requests": 3,
        "switch_state": "adaptive",
        "k_hist": {"0": 5, "3": 20, "7": 15},
        "acceptance": 0.625,
        "switch_events": ["k3->k7"]})


def reject_json(msg="v1 is greedy only: temperature must be 0 or omitted"):
    return json.dumps({"error": {"message": msg, "type": "invalid_request_error"}})


class RequestBodyTests(unittest.TestCase):
    def test_completions_body_fields(self):
        b = run_smoke.build_completions_body("Write a haiku about snow.", 32, 0)
        self.assertEqual(b["prompt"], "Write a haiku about snow.")
        self.assertEqual(b["max_tokens"], 32)
        self.assertEqual(b["temperature"], 0)
        self.assertFalse(b["stream"])

    def test_completions_body_temperature_zero_is_greedy_shape(self):
        b = run_smoke.build_completions_body("x", 8, 0.0)
        self.assertEqual(b["temperature"], 0.0)

    def test_chat_body_one_user_message(self):
        b = run_smoke.build_chat_body("hello", 16)
        self.assertEqual(len(b["messages"]), 1)
        self.assertEqual(b["messages"][0]["role"], "user")
        self.assertEqual(b["messages"][0]["content"], "hello")
        self.assertEqual(b["max_tokens"], 16)
        self.assertEqual(b["temperature"], 0)
        self.assertFalse(b["stream"])


class ParseCompletionTests(unittest.TestCase):
    def test_parses_text_and_finish(self):
        p = run_smoke.parse_completion(completion_json())
        self.assertEqual(p["text"], "Cold moon on the pines")
        self.assertEqual(p["finish_reason"], "stop")
        self.assertEqual(p["usage"]["completion_tokens"], 8)

    def test_empty_choices_gives_none(self):
        p = run_smoke.parse_completion(json.dumps({"choices": []}))
        self.assertIsNone(p["text"])
        self.assertIsNone(p["finish_reason"])
        self.assertEqual(p["usage"], {})

    def test_missing_usage_gives_empty_dict(self):
        p = run_smoke.parse_completion(json.dumps(
            {"choices": [{"text": "hi", "finish_reason": "length"}]}))
        self.assertEqual(p["text"], "hi")
        self.assertEqual(p["finish_reason"], "length")
        self.assertEqual(p["usage"], {})

    def test_invalid_json_raises(self):
        with self.assertRaises(ValueError):
            run_smoke.parse_completion("not json")


class ParseChatTests(unittest.TestCase):
    def test_parses_message_content(self):
        p = run_smoke.parse_chat(chat_json())
        self.assertEqual(p["text"], "A quiet snowfall")
        self.assertEqual(p["finish_reason"], "stop")

    def test_empty_choices_gives_none(self):
        p = run_smoke.parse_chat(json.dumps({"choices": []}))
        self.assertIsNone(p["text"])
        self.assertEqual(p["usage"], {})


class TokSTests(unittest.TestCase):
    def test_none_when_server_reports_nothing(self):
        self.assertIsNone(run_smoke.tok_s({}))
        self.assertIsNone(run_smoke.tok_s({"prompt_tokens": 3}))

    def test_reads_predicted_per_second(self):
        self.assertEqual(run_smoke.tok_s({"predicted_per_second": 12.5}), 12.5)

    def test_reads_decode_tps(self):
        self.assertEqual(run_smoke.tok_s({"decode_tps": 33.62}), 33.62)

    def test_reads_tps_key(self):
        self.assertEqual(run_smoke.tok_s({"tps": 7}), 7)

    def test_ignores_non_numeric(self):
        self.assertIsNone(run_smoke.tok_s({"predicted_per_second": "fast"}))

    def test_ignores_boolean(self):
        self.assertIsNone(run_smoke.tok_s({"decode_tps": True}))


class ParseMetricsTests(unittest.TestCase):
    def test_parses_full_metrics(self):
        m = run_smoke.parse_metrics(metrics_json())
        self.assertEqual(m["drafted"], 40)
        self.assertEqual(m["accepted"], 25)
        self.assertEqual(m["requests"], 3)
        self.assertEqual(m["switch_state"], "adaptive")
        self.assertEqual(m["k_hist"], {"0": 5, "3": 20, "7": 15})
        self.assertEqual(m["acceptance"], 0.625)
        self.assertEqual(m["switch_events"], ["k3->k7"])

    def test_missing_fields_become_none_or_empty(self):
        m = run_smoke.parse_metrics(json.dumps({}))
        self.assertIsNone(m["drafted"])
        self.assertIsNone(m["requests"])
        self.assertEqual(m["k_hist"], {})
        self.assertEqual(m["switch_events"], [])
        self.assertIsNone(m["changes_output"])
        self.assertEqual(m["step_time_seconds"], {})

    def test_parses_identity_and_policy_diagnostics(self):
        m = run_smoke.parse_metrics(json.dumps({
            "drafted": 0, "accepted": 0, "requests": 1,
            "mode": "fixed", "fixed_k": 0, "changes_output": False,
            "chosen_k": 0, "best_k": 0, "last_utility": None,
            "step_time_seconds": {"0": 0.031},
        }))
        self.assertEqual(m["mode"], "fixed")
        self.assertEqual(m["fixed_k"], 0)
        self.assertIs(m["changes_output"], False)
        self.assertEqual(m["chosen_k"], 0)
        self.assertIsNone(m["last_utility"])
        self.assertEqual(m["step_time_seconds"], {"0": 0.031})

    def test_invalid_json_raises(self):
        with self.assertRaises(ValueError):
            run_smoke.parse_metrics("<html>oops</html>")


class JudgeTests(unittest.TestCase):
    def test_judge_ok(self):
        self.assertTrue(run_smoke.judge_ok(200))
        self.assertFalse(run_smoke.judge_ok(400))
        self.assertFalse(run_smoke.judge_ok(500))

    def test_judge_reject_accepts_the_greedy_only_400(self):
        self.assertTrue(run_smoke.judge_reject(400, reject_json()))

    def test_judge_reject_rejects_other_statuses(self):
        self.assertFalse(run_smoke.judge_reject(200, completion_json()))
        self.assertFalse(run_smoke.judge_reject(500, reject_json()))

    def test_judge_reject_rejects_non_json_body(self):
        self.assertFalse(run_smoke.judge_reject(400, "<html>bad request</html>"))

    def test_judge_reject_rejects_wrong_error_message(self):
        other = json.dumps({"error": {"message": "prompt must be a non-empty string"}})
        self.assertFalse(run_smoke.judge_reject(400, other))

    def test_judge_metrics_pass(self):
        self.assertTrue(run_smoke.judge_metrics(run_smoke.parse_metrics(metrics_json())))

    def test_judge_metrics_fail_on_missing_counts(self):
        self.assertFalse(run_smoke.judge_metrics({}))
        self.assertFalse(run_smoke.judge_metrics(
            {"drafted": 1, "accepted": 1, "requests": "many"}))

    def test_judge_metrics_fail_on_non_dict(self):
        self.assertFalse(run_smoke.judge_metrics(None))


class ServerArgvTests(unittest.TestCase):
    def test_matches_run_check_flags(self):
        argv = run_smoke.server_argv("/usr/bin/saint-spec-server")
        self.assertEqual(argv[0], "/usr/bin/saint-spec-server")
        for flag in ("-md", "--spec-type", "draft-mtp", "--spec-draft-n-max", "7",
                     "-b", "4096"):
            self.assertIn(flag, argv)
        i = argv.index("--spec-draft-n-max")
        self.assertEqual(argv[i + 1], "7")
        j = argv.index("-b")
        self.assertEqual(argv[j + 1], "4096")

    def test_port_is_18195(self):
        argv = run_smoke.server_argv("x")
        i = argv.index("--saint-port")
        self.assertEqual(argv[i + 1], "18195")


if __name__ == "__main__":
    unittest.main()