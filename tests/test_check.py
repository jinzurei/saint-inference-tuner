"""Tests for saint-tuner check, the adapter and its config file, and the observer's use of them.
A fake local HTTP server (127.0.0.1, ephemeral port) serves canned responses; nothing real is contacted.
The "compat" fixtures are a server shaped differently from llama-server (journal timing, a metrics path with a
query string, extra skip paths, a custom metric prefix and timing-line format) described only by config."""
import argparse
import contextlib
import dataclasses
import http.server
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
from saint_observer import adapters, check, cli, observer, oslayer

ENV_VARS = ("SAINT_ADAPTER_CONF", "SAINT_BACKEND", "SAINT_UNIT", "SAINT_LOG_SOURCE", "SAINT_METRICS_PATH",
            "SAINT_EXTRA_SKIP_PATHS", "SAINT_METRIC_MAP", "XDG_CONFIG_HOME")

SLOT = {"id": 0, "n_ctx": 4096, "is_processing": False, "id_task": 0, "n_prompt_tokens": 10,
        "prompt": "SECRET PROMPT TEXT", "params": {"seed": 1},
        "next_token": [{"n_decoded": 3, "n_remain": 5, "text": "SECRET GENERATED TEXT"}]}
LLAMA_METRICS = ("# HELP llamacpp:requests_processing x\nllamacpp:prompt_tokens_total 100\n"
                 "llamacpp:tokens_predicted_total 50\nllamacpp:requests_processing 0\nllamacpp:requests_deferred 0\n")
COMPAT_METRICS = "llamacpp:requests_processing 0\nllamacpp:prompt_tokens_total 7\ncustom:drafts_total 3\n"
LLAMA_LOG = ("prompt eval time =     100.00 ms /    10 tokens (   10.00 ms per token,   100.00 tokens per second)\n"
             "       eval time =     200.00 ms /    20 tokens (   10.00 ms per token,   100.00 tokens per second)\n"
             "      total time =     300.00 ms /    30 tokens\n")
COMPAT_LINE = "request prompt 100 cached 0 output 20 prompt_read 5.0 ms total 300.0 ms prefill 400.0 tok/s decode 80.0 tok/s"
OTHER_LOG = "server listening\nloading model\n"
COMPAT_CONF = """[adapter]
unit = compat.service
metrics_path = /metrics?format=prometheus
extra_skip_paths = /status, /v1/status, /v1/telemetry
log_source = journal
required_metrics =
timing_builtin = false
timing_pattern = request prompt\\s+(?P<prompt_n>\\d+)\\s+cached\\s+\\d+\\s+output\\s+(?P<decode_n>\\d+).*?total\\s+(?P<total_ms>[0-9.]+)\\s*ms.*?prefill\\s+(?P<prompt_tps>[0-9.]+)\\s*tok/s\\s+decode\\s+(?P<decode_tps>[0-9.]+)\\s*tok/s

[metric_map]
custom:* = custom_*
"""


class FakeServer:
    def __init__(self, routes):
        self.routes, self.requests = routes, []
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def _serve(self):
                outer.requests.append((self.command, self.path))
                route = outer.routes.get(self.path) or outer.routes.get(self.path.split("?", 1)[0])
                if self.command != "GET" or route is None:
                    self.send_response(404 if self.command == "GET" else 405); self.end_headers(); return
                status, body = route
                data = (body if isinstance(body, str) else json.dumps(body)).encode()
                self.send_response(status); self.send_header("Content-Length", str(len(data))); self.end_headers()
                self.wfile.write(data)
            do_GET = do_POST = do_PUT = do_DELETE = _serve

            def log_message(self, *a):
                pass
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        return self

    def __exit__(self, *a):
        self.httpd.shutdown(); self.httpd.server_close()

    def paths(self):
        return [p for _, p in self.requests]


def routes(slots=None, metrics=LLAMA_METRICS, health=(200, {"status": "ok"})):
    return {"/health": health, "/slots": (200, [SLOT] if slots is None else slots), "/metrics": (200, metrics)}


COMPAT_ROUTES = {"/health": (200, {"status": "ok", "loaded": True}), "/slots": (200, [SLOT]),
                 "/metrics?format=prometheus": (200, COMPAT_METRICS), "/status": (200, {"text": "SECRET"})}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        env = {k: v for k, v in os.environ.items() if k not in ENV_VARS}
        env["XDG_CONFIG_HOME"] = os.path.join(self.tmp.name, "noconf")
        self.env = env
        p = mock.patch.dict(os.environ, env, clear=True)
        p.start(); self.addCleanup(p.stop)

    def tearDown(self):
        self.tmp.cleanup()   # only this test's own temp fixture

    def write(self, name, text):
        p = os.path.join(self.tmp.name, name)
        with open(p, "w") as f:
            f.write(text)
        return p

    def logfile(self, text):
        return "file:" + self.write("engine.log", text)

    def conf(self, text=COMPAT_CONF, name="adapter.conf"):
        return self.write(name, text)

    def compat(self, **flags):
        return adapters.load(argparse.Namespace(adapter_config=self.conf(), **flags))

    def by_req(self, results):
        return {r["requirement"]: r for r in results}


class CheckDefaultTests(Base):
    def test_all_pass(self):
        ad = adapters.default_adapter()
        with FakeServer(routes()) as srv:
            results, trace = check.run_check(ad, srv.url, self.logfile(LLAMA_LOG))
            self.assertTrue(all(r["passed"] for r in results), results)
            self.assertEqual([r["requirement"] for r in results], ["health", "slots", "metrics", "timing", "skip_list"])
            self.assertEqual(srv.requests, [("GET", "/health"), ("GET", "/slots"), ("GET", "/metrics")])
            self.assertEqual(trace, ["/health", "/slots", "/metrics"])

    def test_health_down_skips_other_probes(self):
        ad = adapters.default_adapter()
        with FakeServer(routes(health=(503, {"status": "loading"}))) as srv:
            results, _ = check.run_check(ad, srv.url, self.logfile(LLAMA_LOG))
            r = self.by_req(results)
            self.assertFalse(r["health"]["passed"])
            self.assertFalse(r["slots"]["passed"]); self.assertIn("not probed", r["slots"]["detail"])
            self.assertFalse(r["metrics"]["passed"])
            self.assertEqual(srv.paths(), ["/health"])

    def test_nothing_listening(self):
        ad = adapters.default_adapter()
        with FakeServer(routes()) as srv:
            url = srv.url
        results, _ = check.run_check(ad, url, self.logfile(LLAMA_LOG))
        self.assertFalse(self.by_req(results)["health"]["passed"])

    def test_slots_content_fields_are_dropped_and_reported(self):
        ad = adapters.default_adapter()
        with FakeServer(routes()) as srv:
            results, _ = check.run_check(ad, srv.url, self.logfile(LLAMA_LOG))
        slots = self.by_req(results)["slots"]
        self.assertTrue(slots["passed"])
        for f in ("prompt", "params", "next_token"):
            self.assertIn(f, slots["detail"])
        self.assertIn("content-bearing", slots["detail"])
        self.assertNotIn("SECRET", json.dumps(results))
        self.assertNotIn("SECRET", json.dumps(observer.reduce_slot(SLOT)))
        self.assertEqual(observer.reduce_slot(SLOT)["n_decoded"], 3)

    def test_slots_kept_field_with_text_fails(self):
        ad = adapters.default_adapter()
        bad = dict(SLOT, id="x" * 100)
        with FakeServer(routes(slots=[bad])) as srv:
            results, _ = check.run_check(ad, srv.url, self.logfile(LLAMA_LOG))
        self.assertFalse(self.by_req(results)["slots"]["passed"])

    def test_metrics_without_mapped_names_fails(self):
        ad = adapters.default_adapter()
        with FakeServer(routes(metrics="other_metric 1\n")) as srv:
            results, _ = check.run_check(ad, srv.url, self.logfile(LLAMA_LOG))
        m = self.by_req(results)["metrics"]
        self.assertFalse(m["passed"]); self.assertIn("no series matched", m["detail"])

    def test_metrics_missing_expected_names_fails(self):
        ad = adapters.default_adapter()
        with FakeServer(routes(metrics="llamacpp:requests_deferred 0\n")) as srv:
            results, _ = check.run_check(ad, srv.url, self.logfile(LLAMA_LOG))
        m = self.by_req(results)["metrics"]
        self.assertFalse(m["passed"]); self.assertIn("requests_processing", m["detail"])

    def test_timing_lines_absent_or_unreadable(self):
        ad = adapters.default_adapter()
        with FakeServer(routes()) as srv:
            results, _ = check.run_check(ad, srv.url, self.logfile(OTHER_LOG))
            self.assertFalse(self.by_req(results)["timing"]["passed"])
            results, _ = check.run_check(ad, srv.url, "file:" + os.path.join(self.tmp.name, "missing.log"))
            self.assertFalse(self.by_req(results)["timing"]["passed"])

    def test_bad_log_source_fails(self):
        self.assertFalse(check.check_timing(adapters.default_adapter(), "nonsense")["passed"])


class CheckCompatTests(Base):
    def test_all_pass_with_file_source_and_never_requests_skip_listed_paths(self):
        ad = self.compat()
        with FakeServer(COMPAT_ROUTES) as srv:
            results, _ = check.run_check(ad, srv.url, self.logfile(COMPAT_LINE + "\n" + OTHER_LOG))
            self.assertTrue(all(r["passed"] for r in results), results)
            self.assertEqual(srv.requests, [("GET", "/health"), ("GET", "/slots"), ("GET", "/metrics?format=prometheus")])
            self.assertNotIn("/status", srv.paths())

    def test_journal_source_comes_from_the_config_and_reads_the_configured_unit(self):
        ad = self.compat()
        journal = "1796779312.1 host compat[42]: " + COMPAT_LINE + "\n1796779313.0 host compat[42]: unrelated line\n"
        with FakeServer(COMPAT_ROUTES) as srv, mock.patch.object(adapters, "read_journal", return_value=journal) as rj:
            results, _ = check.run_check(ad, srv.url)
            self.assertTrue(self.by_req(results)["timing"]["passed"], results)
            rj.assert_called_once_with("compat.service")
        with mock.patch.object(adapters, "read_journal", return_value=None):
            self.assertFalse(check.check_timing(ad)["passed"])
        with mock.patch.object(adapters, "read_journal", return_value="1.0 h u[1]: nothing useful\n"):
            self.assertFalse(check.check_timing(ad)["passed"])

    def test_builtin_formats_are_off_in_this_config(self):
        ad = self.compat()
        self.assertFalse(check.check_timing(ad, self.logfile(LLAMA_LOG))["passed"])

    def test_skip_list_violation_is_reported_and_nothing_is_requested(self):
        ad = dataclasses.replace(self.compat(), slots_path="/status")
        with FakeServer(COMPAT_ROUTES) as srv:
            results, trace = check.run_check(ad, srv.url, self.logfile(COMPAT_LINE + "\n"))
            r = self.by_req(results)
            self.assertFalse(r["skip_list"]["passed"]); self.assertIn("/status", r["skip_list"]["detail"])
            self.assertFalse(r["health"]["passed"])
            self.assertEqual(srv.requests, []); self.assertEqual(trace, [])

    def test_extra_skip_flag_covering_a_request_path_fails_the_check(self):
        ad = adapters.load(argparse.Namespace(extra_skip_path=["/metrics"]))
        with FakeServer(routes()) as srv:
            results, _ = check.run_check(ad, srv.url, self.logfile(LLAMA_LOG))
            self.assertFalse(self.by_req(results)["skip_list"]["passed"])
            self.assertEqual(srv.requests, [])

    def test_empty_skip_list_fails(self):
        ad = dataclasses.replace(adapters.default_adapter(), skip_paths=())
        self.assertFalse(check.check_skip_list(ad)["passed"])

    def test_observer_refuses_skip_listed_paths(self):
        ad = self.compat()
        for p in ("/status", "/v1/status", "/status?x=1", "/v1/chat/completions", "/v1/telemetry"):
            with self.assertRaises(ValueError):
                observer.http_get("http://127.0.0.1:9", p, adapter=ad)
        self.assertFalse(any(adapters.is_skipped(ad, p) for p in ad.request_paths()))
        self.assertFalse(any(adapters.is_skipped(adapters.default_adapter(), p) for p in adapters.default_adapter().request_paths()))

    def test_observer_request_set_matches_adapter(self):
        ad = self.compat()
        with FakeServer(COMPAT_ROUTES) as srv:
            trace = []
            s = observer.engine_sample(base=srv.url, adapter=ad, trace=trace)
            self.assertEqual(tuple(trace), ad.request_paths())
            self.assertTrue(s["up"])
            self.assertEqual(s["metrics"]["custom_drafts_total"], 3.0)
            self.assertEqual(s["metrics"]["requests_processing"], 0.0)
            self.assertNotIn("SECRET", json.dumps(s))
            self.assertNotIn("/status", srv.paths())
            self.assertTrue(all(m == "GET" for m, _ in srv.requests))


class MetricMapTests(Base):
    def test_default_map_matches_previous_llama_names(self):
        out = adapters.parse_metrics('llamacpp:prompt_tokens_total 5\nllamacpp:x{a="b"} 2\nother 1\n', adapters.default_adapter().metric_map)
        self.assertEqual(out, {"prompt_tokens_total": 5.0, 'x{a="b"}': 2.0})

    def test_config_section_extends_the_defaults(self):
        m = self.compat().metric_map
        self.assertEqual(m, {"llamacpp:*": "*", "custom:*": "custom_*"})
        self.assertEqual(adapters.parse_metrics(COMPAT_METRICS, m)["custom_drafts_total"], 3.0)

    def test_local_json_file_wins_over_the_config_file(self):
        cfg = self.write("map.json", json.dumps({"custom:*": "c_*", "other_metric": "renamed"}))
        with mock.patch.dict(os.environ, {"SAINT_METRIC_MAP": cfg}):
            ad = self.compat()
            self.assertEqual(adapters.parse_metrics(COMPAT_METRICS, ad.metric_map)["c_drafts_total"], 3.0)
            self.assertEqual(observer.parse_metrics("other_metric 4\n", ad.metric_map), {"renamed": 4.0})
            with FakeServer(COMPAT_ROUTES) as srv:
                self.assertEqual(observer.engine_sample(base=srv.url, adapter=ad)["metrics"]["c_drafts_total"], 3.0)

    def test_bad_json_override_is_ignored(self):
        cfg = self.write("map.json", "not json")
        with mock.patch.dict(os.environ, {"SAINT_METRIC_MAP": cfg}):
            self.assertEqual(adapters.load().metric_map, {"llamacpp:*": "*"})


class AdapterConfigTests(Base):
    def test_defaults_without_any_config(self):
        ad = adapters.load()
        self.assertEqual(ad, adapters.default_adapter())
        self.assertIsNone(ad.conf_file)
        self.assertEqual((ad.backend, ad.unit, ad.health_path, ad.slots_path, ad.metrics_path),
                         ("http://127.0.0.1:18080", "qwen4.service", "/health", "/slots", "/metrics"))

    def test_default_config_file_location_is_used_when_present(self):
        d = os.path.join(self.tmp.name, "noconf", "saint-inference-tuner"); os.makedirs(d)
        with open(os.path.join(d, "adapter.conf"), "w") as f:
            f.write("[adapter]\nunit = from-default-file.service\n")
        ad = adapters.load()
        self.assertEqual(ad.unit, "from-default-file.service")
        self.assertTrue(ad.conf_file.endswith("adapter.conf"))

    def test_config_overrides_defaults(self):
        ad = self.compat()
        self.assertEqual((ad.unit, ad.metrics_path, ad.log_source), ("compat.service", "/metrics?format=prometheus", "journal"))
        self.assertEqual(ad.required_metrics, ())
        self.assertFalse(ad.timing_builtin)
        conf = self.conf("[adapter]\nbackend = http://127.0.0.1:9999/\nhealth_path = /ready\nslots_path = /v1/slots\nrequired_metrics = a, b\n")
        ad = adapters.load(argparse.Namespace(adapter_config=conf))
        self.assertEqual((ad.backend, ad.health_path, ad.slots_path, ad.required_metrics),
                         ("http://127.0.0.1:9999", "/ready", "/v1/slots", ("a", "b")))

    def test_environment_overrides_config_and_flag_overrides_environment(self):
        envs = {"SAINT_UNIT": "env.service", "SAINT_BACKEND": "http://127.0.0.1:1111", "SAINT_METRICS_PATH": "/m-env",
                "SAINT_LOG_SOURCE": "file:/env.log"}
        with mock.patch.dict(os.environ, envs):
            ad = self.compat()
            self.assertEqual((ad.unit, ad.backend, ad.metrics_path, ad.log_source),
                             ("env.service", "http://127.0.0.1:1111", "/m-env", "file:/env.log"))
            ad = self.compat(unit="flag.service", backend="http://127.0.0.1:2222", metrics_path="/m-flag", log_source="journal")
            self.assertEqual((ad.unit, ad.backend, ad.metrics_path, ad.log_source),
                             ("flag.service", "http://127.0.0.1:2222", "/m-flag", "journal"))

    def test_env_config_path_and_flag_config_path(self):
        a, b = self.conf("[adapter]\nunit = a.service\n", "a.conf"), self.conf("[adapter]\nunit = b.service\n", "b.conf")
        with mock.patch.dict(os.environ, {"SAINT_ADAPTER_CONF": a}):
            self.assertEqual(adapters.load().unit, "a.service")
            self.assertEqual(adapters.load(argparse.Namespace(adapter_config=b)).unit, "b.service")

    def test_extra_skip_paths_from_every_source_are_joined(self):
        with mock.patch.dict(os.environ, {"SAINT_EXTRA_SKIP_PATHS": "/env-only, /status"}):
            ad = self.compat(extra_skip_path=["/flag-only"])
        for p in ("/status", "/v1/status", "/v1/telemetry", "/env-only", "/flag-only", "/completion", "/v1/chat/completions"):
            self.assertTrue(adapters.is_skipped(ad, p), p)
        self.assertEqual(len(ad.skip_paths), len(set(ad.skip_paths)))

    def test_missing_default_config_is_fine_but_missing_explicit_config_is_an_error(self):
        adapters.load()
        with self.assertRaises(ValueError):
            adapters.load(argparse.Namespace(adapter_config=os.path.join(self.tmp.name, "nope.conf")))
        missing = {"SAINT_ADAPTER_CONF": os.path.join(self.tmp.name, "nope.conf")}
        with mock.patch.dict(os.environ, missing), self.assertRaises(ValueError):
            adapters.load()

    def test_bad_config_is_an_error(self):
        bad = ["not an ini file at all", "[adapter]\nsurprise = 1\n", "[adapter]\nmetrics_path = metrics\n",
               "[adapter]\nlog_source = syslog\n", "[adapter]\nbackend = ftp://x\n", "[adapter]\ntiming_pattern = (\n",
               "[adapter]\ntiming_pattern = no named groups\n", "[adapter]\ntiming_builtin = false\n",
               "[adapter]\ntiming_builtin = maybe\ntiming_pattern = (?P<total_ms>1)\n", "[adapter]\nextra_skip_paths = status\n"]
        for text in bad:
            with self.assertRaises(ValueError, msg=text):
                adapters.load(argparse.Namespace(adapter_config=self.conf(text)))

    def test_observer_survives_a_bad_default_config_at_import_time(self):
        d = os.path.join(self.tmp.name, "noconf", "saint-inference-tuner"); os.makedirs(d)
        with open(os.path.join(d, "adapter.conf"), "w") as f:
            f.write("[adapter]\nsurprise = 1\n")
        import importlib
        try:
            importlib.reload(observer)
            self.assertEqual(observer.ADAPTER, adapters.default_adapter())
        finally:
            os.remove(os.path.join(d, "adapter.conf"))
            importlib.reload(observer)

    def test_timing_pattern_and_builtin_formats(self):
        both = adapters.load(argparse.Namespace(adapter_config=self.conf(
            "[adapter]\ntiming_pattern = req (?P<prompt_n>\\d+) took (?P<total_ms>[0-9.]+) ms\n")))
        self.assertTrue(adapters.keep_line(both, "req 12 took 40.5 ms"))
        self.assertTrue(adapters.keep_line(both, LLAMA_LOG.splitlines()[0]))
        self.assertEqual(adapters.parse_timing(both, "req 12 took 40.5 ms"),
                         {"prompt": {"ms": None, "n": 12, "tps": None}, "total": {"ms": 40.5, "n": None}})
        only = self.compat()
        self.assertFalse(adapters.keep_line(only, LLAMA_LOG.splitlines()[0]))
        self.assertEqual(adapters.parse_timing(only, COMPAT_LINE),
                         {"prompt": {"ms": None, "n": 100, "tps": 400.0}, "decode": {"ms": None, "n": 20, "tps": 80.0},
                          "total": {"ms": 300.0, "n": 120}})


class TailTests(Base):
    def test_llama_log_tail_parses_timing(self):
        p = self.write("llama.log", LLAMA_LOG + OTHER_LOG)
        recs = observer.LogTail(p, adapters.default_adapter()).poll()
        lines = [r for r in recs if r["type"] == "logline"]
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0]["prompt"], {"ms": 100.0, "n": 10, "tps": 100.0})
        self.assertEqual(lines[1]["decode"]["n"], 20)
        self.assertEqual(lines[2]["total"], {"ms": 300.0, "n": 30})

    def test_journal_tail_keeps_only_timing_lines_once(self):
        ad = self.compat()
        text = ("101.5 host compat[1]: " + COMPAT_LINE + "\n102.0 host compat[1]: SECRET generated words\n"
                "99.0 host compat[1]: " + COMPAT_LINE + "\n")
        tail = observer.JournalTail("compat.service", ad, min_gap=0)
        tail.last_ts = 100.0
        with mock.patch.object(adapters, "read_journal", return_value=text):
            recs = tail.poll()
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0]["prompt"], {"ms": None, "n": 100, "tps": 400.0})
            self.assertEqual(recs[0]["decode"]["tps"], 80.0)
            self.assertEqual(recs[0]["total"], {"ms": 300.0, "n": 120})
            self.assertNotIn("SECRET", json.dumps(recs))
            self.assertEqual(tail.poll(), [])    # the same lines are not delivered twice

    def test_make_tail_uses_the_configured_source(self):
        t, kind, where = observer.make_tail(self.compat())
        self.assertEqual((kind, where), ("journal", "compat.service")); self.assertIsInstance(t, observer.JournalTail)
        t, kind, _ = observer.make_tail(adapters.default_adapter())
        self.assertEqual(kind, "file"); self.assertIsInstance(t, observer.LogTail)
        t, kind, where = observer.make_tail(self.compat(log_source="file:~/x.log"))
        self.assertEqual(kind, "file"); self.assertEqual(where, os.path.expanduser("~/x.log"))

    def test_set_adapter_updates_backend_and_unit(self):
        old = observer.ADAPTER
        try:
            ad = self.compat(backend="http://127.0.0.1:4321")
            observer.set_adapter(ad)
            self.assertEqual((observer.BACKEND, observer.UNIT, observer.ADAPTER), ("http://127.0.0.1:4321", "compat.service", ad))
        finally:
            observer.set_adapter(old)


class CheckCliTests(Base):
    def run_cli(self, *args):
        env = dict(self.env, PYTHONPATH=SRC, PYTHONDONTWRITEBYTECODE="1")
        return subprocess.run([sys.executable, "-m", "saint_observer.cli", "check", *args], capture_output=True,
                              text=True, env=env, cwd=self.tmp.name, timeout=60, check=False)

    def test_exit_0_and_output_lines(self):
        with FakeServer(routes()) as srv:
            p = self.run_cli("--backend", srv.url, "--log-source", self.logfile(LLAMA_LOG))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        lines = p.stdout.splitlines()
        self.assertEqual([x.split()[0] for x in lines[1:6]], ["PASS"] * 5)
        self.assertIn("Result: 5/5 requirements passed", p.stdout)

    def test_exit_4_on_failure_and_json(self):
        with FakeServer(routes(metrics="nothing 1\n")) as srv:
            p = self.run_cli("--backend", srv.url, "--log-source", self.logfile(LLAMA_LOG), "--json")
        self.assertEqual(p.returncode, adapters.EXIT_CHECK_FAILED)
        doc = json.loads(p.stdout)
        self.assertFalse(doc["passed"])
        self.assertEqual([r["requirement"] for r in doc["results"]], ["health", "slots", "metrics", "timing", "skip_list"])
        self.assertEqual(doc["requests"], ["/health", "/slots", "/metrics"])

    def test_adapter_config_flag(self):
        with FakeServer(COMPAT_ROUTES) as srv:
            p = self.run_cli("--adapter-config", self.conf(), "--backend", srv.url, "--log-source", self.logfile(COMPAT_LINE + "\n"))
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertIn("config=adapter.conf", p.stdout)
            self.assertNotIn("/adapter.conf", p.stdout)
            self.assertNotIn("SECRET", p.stdout)
            self.assertEqual(srv.paths(), ["/health", "/slots", "/metrics?format=prometheus"])

    def test_usage_errors_exit_2(self):
        self.assertEqual(self.run_cli("--adapter", "nope").returncode, 2)
        self.assertEqual(self.run_cli("--adapter-config", os.path.join(self.tmp.name, "nope.conf")).returncode, 2)
        self.assertEqual(self.run_cli("--log-source", "syslog").returncode, 2)
        self.assertEqual(self.run_cli("--metrics-path", "no-slash").returncode, 2)


def sensor_for_os(name):
    plat = {"linux": "Linux", "windows": "Windows", "macos": "Darwin", "unknown": "Plan9"}[name]
    arch = "arm64" if name == "macos" else "x86_64"
    return oslayer.detect(platform_system=plat, machine=arch, env={},
                          which=lambda n: None, run=lambda a: None,
                          read_text=lambda p: None)


CHECK_OS_SENSORS = {name: sensor_for_os(name) for name in ("linux", "windows", "macos", "unknown")}
SYSPLAT_FOR_OS = {"linux": "linux", "windows": "win32", "macos": "darwin", "unknown": "plan9"}


class CheckOsNotesTests(Base):
    def run_check_cli(self, sensor, *args):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(oslayer, "detect", return_value=sensor), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.main(["check", *args])
        return rc, out.getvalue(), err.getvalue()

    def assert_clean_dashes(self, text):
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)

    def test_text_output_explains_detected_os_on_every_platform(self):
        with FakeServer(routes()) as srv:
            for name, sensor in CHECK_OS_SENSORS.items():
                with self.subTest(platform=name):
                    rc, out, err = self.run_check_cli(
                        sensor, "--backend", srv.url, "--log-source", self.logfile(LLAMA_LOG))
                    self.assertEqual(rc, 0, out + err)
                    self.assert_clean_dashes(out)
                    self.assertIn("Engine timing from the systemd journal", out)
                    self.assertIn("health, slots, metrics and skip_list", out)
                    self.assertIn("simulated platforms only", out)
                    for label in ("Linux:", "Windows:", "macOS:"):
                        self.assertIn(label, out)
                    if name == "unknown":
                        self.assertIn("OS notes (Saint detected: unknown)", out)
                        self.assertIn(oslayer.UNKNOWN_PHRASE, out)
                    else:
                        expected = {"linux": "Saint detected Linux.",
                                    "windows": "Saint detected Windows.",
                                    "macos": "Saint detected macOS on Apple Silicon."}[name]
                        self.assertIn(expected, out)
                        if name == "linux":
                            self.assertIn("That is why it is available here.", out)
                        else:
                            self.assertIn("warn only", out)
                            self.assertIn("So timing may be missing unless an engine log file is configured.", out)

    def test_json_keeps_existing_keys_and_adds_os_notes(self):
        with FakeServer(routes()) as srv:
            for name, sensor in CHECK_OS_SENSORS.items():
                with self.subTest(platform=name):
                    rc, out, err = self.run_check_cli(
                        sensor, "--backend", srv.url, "--log-source", self.logfile(LLAMA_LOG), "--json")
                    self.assertEqual(rc, 0, out + err)
                    doc = json.loads(out)
                    self.assertTrue({"adapter", "adapter_config", "backend", "requests",
                                     "passed", "results"}.issubset(doc))
                    self.assertTrue(doc["passed"])
                    self.assertEqual(doc["requests"], ["/health", "/slots", "/metrics"])
                    self.assertEqual(len(doc["results"]), 5)
                    self.assertEqual(doc["os"], name)
                    self.assertIsInstance(doc["os_notes"], list)
                    joined = "\n".join(doc["os_notes"])
                    self.assert_clean_dashes(joined)
                    for label in ("Linux:", "Windows:", "macOS:"):
                        self.assertIn(label, joined)
                    if name == "unknown":
                        self.assertIn(oslayer.UNKNOWN_PHRASE, joined)
                    else:
                        self.assertIn("Saint detected", joined)

    def test_journal_source_explains_why_timing_fails_or_warns(self):
        with FakeServer(COMPAT_ROUTES) as srv:
            for name in ("windows", "macos", "unknown"):
                with self.subTest(platform=name):
                    rc, out, _ = self.run_check_cli(
                        CHECK_OS_SENSORS[name], "--adapter-config", self.conf(),
                        "--backend", srv.url, "--json")
                    self.assertEqual(rc, adapters.EXIT_CHECK_FAILED)
                    doc = json.loads(out)
                    self.assertEqual(doc["os"], name)
                    timing = next(r for r in doc["results"] if r["requirement"] == "timing")
                    self.assertFalse(timing["passed"])
                    joined = "\n".join(doc["os_notes"])
                    self.assertIn("Engine timing from the systemd journal", joined)
                    if name == "unknown":
                        self.assertIn(oslayer.UNKNOWN_PHRASE, joined)
                    else:
                        self.assertIn("So timing may be missing unless an engine log file is configured.", joined)

    def test_detection_reads_sys_platform_without_real_hardware_probes(self):
        with FakeServer(routes()) as srv:
            for name, plat in SYSPLAT_FOR_OS.items():
                with self.subTest(platform=name):
                    out = io.StringIO()
                    with mock.patch("sys.platform", plat), \
                            mock.patch("platform.machine", return_value="arm64" if name == "macos" else "x86_64"), \
                            mock.patch.object(oslayer, "_default_which", return_value=None), \
                            mock.patch.object(oslayer, "_default_run", return_value=None), \
                            mock.patch.dict(os.environ, {"SAINT_STATE_DIR": self.tmp.name}), \
                            contextlib.redirect_stdout(out):
                        rc = cli.main(["check", "--backend", srv.url,
                                       "--log-source", self.logfile(LLAMA_LOG), "--json"])
                    self.assertEqual(rc, 0)
                    self.assertEqual(json.loads(out.getvalue())["os"], name)

    def test_os_notes_fail_safe_when_sensor_is_missing(self):
        for sensor in (None, {}, {"os": "unknown"}):
            joined = "\n".join(check.os_notes(sensor))
            self.assertIn(oslayer.UNKNOWN_PHRASE, joined)


class AdapterDefinitionTests(unittest.TestCase):
    def test_default_adapter_has_skip_list_and_pending_status_until_verified(self):
        ad = adapters.default_adapter()
        self.assertTrue(ad.skip_paths)
        self.assertIn(ad.verification["status"], ("pending live verification", "Verified live"))
        if ad.verification["status"] == "Verified live":
            self.assertRegex(ad.verification["date"], r"^\d{4}-\d{2}-\d{2}$")


if __name__ == "__main__":
    unittest.main()
