"""P31-4 tests: time to a finished answer (time_to_answer.py) with fake
responses with and without thinking, the median math, the ranking label,
and its integration into the CLI bench compare table and the engine
recommender."""
import unittest

from saint_observer import engine_recommender, engine_runner, time_to_answer as tta


class TestSplitThinking(unittest.TestCase):
    def test_think_block(self):
        think, answer = tta.split_thinking("<think>ponder</think>Answer.")
        self.assertEqual(think, "ponder")
        self.assertEqual(answer, "Answer.")

    def test_no_block_is_unknown(self):
        think, answer = tta.split_thinking("plain answer")
        self.assertEqual(think, "")
        self.assertIsNone(answer)

    def test_multiple_blocks(self):
        think, answer = tta.split_thinking("<think>a</think>x<think>b</think>y")
        self.assertEqual(think, "a\nb")
        self.assertEqual(answer, "xy")


class TestLlamaCppResponse(unittest.TestCase):
    def test_with_thinking(self):
        resp = {"content": "<think>0123456789abcdef</think>The answer.",
                "timings": {"prompt_ms": 400.0, "predicted_ms": 2000.0,
                            "predicted_n": 100}}
        rec = tta.from_llamacpp_completion(resp)
        self.assertEqual(rec["prefill_s"], 0.4)
        self.assertEqual(rec["decode_s"], 2.0)
        self.assertEqual(rec["total_s"], 2.4)
        self.assertTrue(rec["thinking_known"])
        self.assertEqual(rec["thinking_tokens"], 4)     # 16 chars / 4
        self.assertIn("estimated", rec["thinking_basis"])
        self.assertEqual(rec["answer_tokens"], 96)
        self.assertEqual(rec["decode_tps"], 50.0)

    def test_reasoning_content_field(self):
        resp = {"content": "The answer.",
                "reasoning_content": "0123456789abcdef",
                "timings": {"prompt_ms": 100.0, "predicted_ms": 1000.0,
                            "predicted_n": 50}}
        rec = tta.from_llamacpp_completion(resp)
        self.assertTrue(rec["thinking_known"])
        self.assertEqual(rec["thinking_tokens"], 4)
        self.assertEqual(rec["answer_tokens"], 46)

    def test_without_thinking_degrades(self):
        resp = {"content": "plain",
                "timings": {"prompt_ms": 100.0, "predicted_ms": 500.0,
                            "predicted_n": 10}}
        rec = tta.from_llamacpp_completion(resp)
        self.assertFalse(rec["thinking_known"])
        self.assertIsNone(rec["thinking_tokens"])
        self.assertIsNone(rec["answer_tokens"])
        self.assertEqual(rec["total_s"], 0.6)

    def test_wall_clock_wins(self):
        resp = {"content": "x", "timings": {"prompt_ms": 100.0,
                                           "predicted_ms": 100.0,
                                           "predicted_n": 1}}
        rec = tta.from_llamacpp_completion(resp, wall_s=3.3)
        self.assertEqual(rec["total_s"], 3.3)


class TestOpenAiResponse(unittest.TestCase):
    def test_chat_with_reasoning_content(self):
        resp = {"choices": [{"message": {"content": "The answer.",
                                         "reasoning_content": "0123456789abcdef"}}],
                "usage": {"completion_tokens": 60,
                          "completion_tokens_details": {"reasoning_tokens": 40}}}
        rec = tta.from_openai_response(resp)
        self.assertTrue(rec["thinking_known"])
        self.assertEqual(rec["thinking_tokens"], 40)
        self.assertIn("exact", rec["thinking_basis"])
        self.assertEqual(rec["answer_tokens"], 20)
        self.assertIsNone(rec["prefill_s"])
        self.assertIsNone(rec["total_s"])

    def test_completions_with_think_text(self):
        resp = {"choices": [{"text": "<think>hmm</think>42"}],
                "usage": {"completion_tokens": 10}}
        rec = tta.from_openai_response(resp, wall_s=1.2)
        self.assertTrue(rec["thinking_known"])
        self.assertEqual(rec["thinking_tokens"], 1)
        self.assertEqual(rec["total_s"], 1.2)

    def test_no_thinking(self):
        resp = {"choices": [{"text": "42"}],
                "usage": {"completion_tokens": 2}}
        rec = tta.from_openai_response(resp)
        self.assertFalse(rec["thinking_known"])

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            tta.from_openai_response("nope")
        with self.assertRaises(ValueError):
            tta.from_llamacpp_completion(None)


class TestMedian(unittest.TestCase):
    def test_median_math(self):
        recs = [tta.from_llamacpp_completion(
            {"content": "<think>0123456789abcdef</think>a",
             "timings": {"prompt_ms": p, "predicted_ms": d,
                         "predicted_n": 100}})
            for p, d in ((100, 1000), (200, 2000), (300, 3000))]
        med = tta.median_records(recs)
        self.assertEqual(med["n"], 3)
        self.assertEqual(med["prefill_s"], 0.2)
        self.assertEqual(med["decode_s"], 2.0)
        self.assertEqual(med["total_s"], 2.2)
        self.assertTrue(med["thinking_known"])
        # even count: mean of the two middle values
        med2 = tta.median_records(recs[:2])
        self.assertAlmostEqual(med2["decode_s"], 1.5)

    def test_empty_refused(self):
        with self.assertRaises(ValueError):
            tta.median_records([])


class TestFormat(unittest.TestCase):
    def test_full_line(self):
        rec = tta.from_llamacpp_completion(
            {"content": "<think>0123456789abcdef</think>a",
             "timings": {"prompt_ms": 400, "predicted_ms": 2000,
                         "predicted_n": 100}})
        line = tta.format_record(rec)
        self.assertIn("time to a finished answer: 2.40 s", line)
        self.assertIn("prefill 0.40 s", line)
        self.assertIn("thinking 4 tokens", line)
        self.assertIn("answer 96 tokens", line)

    def test_unknown_and_not_measured(self):
        rec = tta.from_llamacpp_completion(
            {"content": "x",
             "timings": {"prompt_ms": 100, "predicted_ms": 100,
                         "predicted_n": 1}})
        self.assertIn("thinking unknown", tta.format_record(rec))
        self.assertEqual(tta.format_record({"total_s": None}),
                         "time to a finished answer: not measured")


class TestRanking(unittest.TestCase):
    def test_tta_rows_first_and_labels(self):
        rows = [{"name": "a", "tta_seconds": 3.0, "tok_per_s": 10.0},
                {"name": "b", "tok_per_s": 99.0},
                {"name": "c", "tta_seconds": 1.5, "tok_per_s": 5.0},
                {"name": "d", "tok_per_s": 50.0}]
        out = tta.ranked(rows)
        self.assertEqual([r["name"] for r in out],
                         ["c", "a", "b", "d"])
        self.assertEqual(out[0]["rank_label"], tta.RANK_TTA)
        self.assertEqual(out[1]["rank_label"], tta.RANK_TTA)
        self.assertEqual(out[2]["rank_label"], tta.RANK_TPS)
        self.assertIn("not measured", out[2]["rank_label"])


class TestBenchTableIntegration(unittest.TestCase):
    def test_run_prompt_carries_tta(self):
        payload = {"content": "<think>0123456789abcdef</think>answer",
                   "tokens": [1, 2, 3, 4], "tokens_evaluated": 4,
                   "timings": {"prompt_ms": 200.0, "predicted_ms": 800.0,
                               "predicted_n": 4,
                               "predicted_per_second": 5.0,
                               "prompt_per_second": 50.0}}
        import json
        post = lambda url, data, headers: json.dumps(payload).encode()
        got = engine_runner.run_prompt("http://x", "p", 4, post=post)
        self.assertIn("tta", got)
        self.assertEqual(got["tta"]["prefill_s"], 0.2)
        self.assertEqual(got["tta"]["decode_s"], 0.8)
        self.assertTrue(got["tta"]["thinking_known"])
        self.assertIsNotNone(got["wall_s"])

    def test_summarize_and_table_column(self):
        rec = lambda t: {"decode_tps": 10.0, "prefill_tps": 100.0,
                         "tokens_md5": "a", "n_predicted": 5,
                         "tta": {"total_s": t}}
        summary = engine_runner.summarize(
            {"e1": [rec(2.0), rec(4.0)], "e2": [rec(1.0)]})
        self.assertEqual(summary["e1"]["median_tta_s"], 3.0)
        self.assertEqual(summary["e2"]["median_tta_s"], 1.0)
        table = engine_runner.compare_table(summary, "e1")
        self.assertIn("time_to_answer_s", table)
        self.assertIn("3.00", table)
        # rows without the measurement say so
        summary2 = {"e1": {"median_decode_tps": 1.0,
                           "median_prefill_tps": 1.0,
                           "median_tta_s": None,
                           "deterministic": True, "identical_to": {}}}
        self.assertIn("not measured",
                      engine_runner.compare_table(summary2, "e1"))


class TestRecommenderIntegration(unittest.TestCase):
    MACHINE = {"gpu_name": "G", "vram_mb": 16384, "ram_mb": 15000,
               "platform": "linux"}
    MODEL = {"file_name": "Qwen3-8B-Q4_K_M.gguf", "architecture": "qwen3",
             "quant": "Q4_K_M", "file_size": 5 << 30, "looped": False}

    def _recommend(self, measured_current):
        detected = [{"engine": "llama.cpp", "installed": True,
                     "install_hint": None}]
        return engine_recommender.recommend(
            self.MACHINE, dict(self.MODEL), detected=detected,
            measured_current=measured_current,
            current_engine="llama.cpp")

    def test_ranked_by_tta_when_measured(self):
        out = self._recommend({"prompt_tps": 100.0, "decode_tps": 40.0,
                               "tta_seconds": 1.8})
        self.assertEqual(out["ranked"][0]["name"], "llama.cpp")
        self.assertEqual(out["ranked"][0]["rank_label"], tta.RANK_TTA)
        self.assertEqual(out["ranked"][0]["tta_seconds"], 1.8)
        row = out["engine_rows"][0]
        self.assertEqual(row["rank_label"], tta.RANK_TTA)
        self.assertIn("ranked by time to answer (measured)", out["text"])

    def test_ranked_by_tps_otherwise(self):
        out = self._recommend({"prompt_tps": 100.0, "decode_tps": 40.0})
        self.assertEqual(out["ranked"][0]["rank_label"], tta.RANK_TPS)
        self.assertIn("time to answer not measured", out["text"])


if __name__ == "__main__":
    unittest.main()
