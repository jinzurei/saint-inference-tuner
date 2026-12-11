import math
import os
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from saint_observer import adapters
from saint_observer import metrics_source as ms

PROM = """# HELP llamacpp:requests_processing Number of requests
# TYPE llamacpp:requests_processing gauge
llamacpp:requests_processing 1
llamacpp:spec_decode_num_draft_tokens 100
temp_celsius NaN
power_limit_w +Inf
fan_speed -Inf
weird{label="a",other="b \\"c\\"",n="1"} 1.5e2
with_timestamp 3 1765000000000
this is not a metric line
badmetric{unclosed 4
"""

PE = "prompt eval time =     100.00 ms /    10 tokens (   10.00 ms per token,   100.00 tokens per second)"
EV = "       eval time =     200.00 ms /    40 tokens (    5.00 ms per token,   200.00 tokens per second)"


def samples_by_name(samples):
    return {s["name"]: s for s in samples}


class ParsePrometheusTests(unittest.TestCase):
    def test_comments_labels_floats_nan_inf(self):
        got = samples_by_name(ms.parse_prometheus(PROM))
        self.assertEqual(got["llamacpp:requests_processing"]["value"], 1.0)
        self.assertEqual(got["llamacpp:spec_decode_num_draft_tokens"]["value"], 100.0)
        self.assertTrue(math.isnan(got["temp_celsius"]["value"]))
        self.assertEqual(got["power_limit_w"]["value"], float("inf"))
        self.assertEqual(got["fan_speed"]["value"], float("-inf"))
        self.assertEqual(got["with_timestamp"]["value"], 3.0)
        w = got["weird"]
        self.assertEqual(w["value"], 150.0)
        self.assertEqual(w["labels"], {"label": "a", "other": 'b "c"', "n": "1"})
        self.assertNotIn("this", got)
        self.assertNotIn("badmetric", got)

    def test_empty_text_gives_no_samples(self):
        self.assertEqual(ms.parse_prometheus(""), [])
        self.assertEqual(ms.parse_prometheus("# only a comment\n"), [])


class ParseLlamaLogTests(unittest.TestCase):
    def test_both_timing_forms_aggregated(self):
        text = "noise line\n" + PE + "\n" + EV + "\n" + EV + "\n"
        t = ms.parse_llama_log(text)
        self.assertEqual(t["timing_lines"], 3)
        self.assertEqual(t["prompt"]["tokens"], 10)
        self.assertEqual(t["prompt"]["tps"], 100.0)
        self.assertEqual(t["decode"]["tokens"], 80)
        self.assertEqual(t["decode"]["ms"], 400.0)
        self.assertEqual(t["decode"]["tps"], 200.0)

    def test_no_timing_lines(self):
        t = ms.parse_llama_log("nothing here\n")
        self.assertEqual(t["timing_lines"], 0)
        self.assertIsNone(t["decode"]["tps"])


class ReadTailTests(unittest.TestCase):
    def test_tail_by_byte_offset_drops_partial_first_line(self):
        d = tempfile.mkdtemp(prefix="saint-ms-")
        p = os.path.join(d, "server.log")
        with open(p, "w") as f:
            f.write(PE + "\n")
            for _ in range(200):
                f.write("x" * 100 + "\n")
            f.write(EV + "\n")
        text = ms.read_tail(p, max_bytes=300)
        self.assertIsNotNone(text)
        self.assertTrue(text.endswith(EV + "\n"))
        for line in text.splitlines():
            self.assertTrue(line == EV or set(line) == {"x"})
        t = ms.parse_llama_log(text)
        self.assertEqual(t["timing_lines"], 1)

    def test_missing_file_is_none(self):
        self.assertIsNone(ms.read_tail(os.path.join(tempfile.mkdtemp(prefix="saint-ms-"), "no.log")))


class FetchOrderTests(unittest.TestCase):
    def fetch_from(self, table, calls):
        def fetch(url):
            calls.append(url)
            return table.get(url)
        return fetch

    def test_plain_metrics_path_wins_first(self):
        calls = []
        table = {"http://b:1/metrics": "m 1\n", "http://b:1/custom": "m 2\n"}
        ad = adapters.Adapter(metrics_path="/custom")
        r = ms.fetch_metrics("http://b:1", adapter=ad, fetch=self.fetch_from(table, calls))
        self.assertEqual(r["source"], "prometheus")
        self.assertEqual(r["path"], "/metrics")
        self.assertEqual(calls, ["http://b:1/metrics"])

    def test_configured_path_before_proxy_prefixes(self):
        calls = []
        table = {"http://b:1/env": "m 1\n", "http://b:1/v1/metrics": "m 2\n"}
        r = ms.fetch_metrics("http://b:1/", fetch=self.fetch_from(table, calls),
                             environ={"SAINT_METRICS_PATH": "/env"})
        self.assertEqual(r["path"], "/env")
        self.assertEqual(r["tried"], ["/metrics", "/env"])

    def test_proxy_prefix_fallback(self):
        calls = []
        table = {"http://b:1/api/metrics": "m 1\n"}
        r = ms.fetch_metrics("http://b:1", fetch=self.fetch_from(table, calls))
        self.assertEqual(r["path"], "/api/metrics")
        self.assertEqual(r["tried"], ["/metrics", "/v1/metrics", "/api/metrics"])

    def test_unparseable_body_falls_through(self):
        calls = []
        table = {"http://b:1/metrics": "<html>404</html>", "http://b:1/v1/metrics": "m 1\n"}
        r = ms.fetch_metrics("http://b:1", fetch=self.fetch_from(table, calls))
        self.assertEqual(r["path"], "/v1/metrics")

    def test_skip_listed_path_is_never_requested(self):
        calls = []
        table = {"http://b:1/v1/metrics": "m 1\n", "http://b:1/api/metrics": "m 2\n"}
        ad = adapters.Adapter(skip_paths=adapters.INFERENCE_PATHS + ("/v1/metrics",))
        r = ms.fetch_metrics("http://b:1", adapter=ad, fetch=self.fetch_from(table, calls))
        self.assertEqual(r["path"], "/api/metrics")
        self.assertNotIn("http://b:1/v1/metrics", calls)

    def test_fetch_exception_counts_as_failure(self):
        def boom(url):
            raise OSError("no network in tests")
        r = ms.fetch_metrics("http://b:1", fetch=boom)
        self.assertIsNone(r["source"])

    def test_log_file_is_the_last_fallback(self):
        d = tempfile.mkdtemp(prefix="saint-ms-")
        log = os.path.join(d, "server.log")
        with open(log, "w") as f:
            f.write(PE + "\n" + EV + "\n")
        r = ms.fetch_metrics("http://b:1", fetch=lambda url: None, log_file=log, environ={})
        self.assertEqual(r["source"], "llama_log")
        self.assertEqual(r["path"], log)
        self.assertEqual(r["timings"]["timing_lines"], 2)
        self.assertEqual(r["tried"][-1], "file:" + log)
        self.assertEqual(len(r["tried"]), 1 + len(ms.PROXY_PREFIXES) + 1)

    def test_nothing_works_reports_none_and_everything_tried(self):
        r = ms.fetch_metrics("http://b:1", fetch=lambda url: None, environ={},
                             log_file=os.path.join(tempfile.mkdtemp(prefix="saint-ms-"), "no.log"))
        self.assertIsNone(r["source"])
        self.assertEqual(len(r["tried"]), 1 + len(ms.PROXY_PREFIXES) + 1)

    def test_adapter_metrics_path_used_when_adapter_given(self):
        ad = adapters.Adapter(metrics_path="/custom/metrics")
        r = ms.fetch_metrics("http://b:1", adapter=ad,
                             fetch=self.fetch_from({"http://b:1/custom/metrics": "m 1\n"}, []))
        self.assertEqual(r["path"], "/custom/metrics")


if __name__ == "__main__":
    unittest.main()
