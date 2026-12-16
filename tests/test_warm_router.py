"""Tests for the warm-pair router (warm_router.py, item 27).

Covers validation, routing logic, fallback behaviour, rendering, and
source-level safety constraints.
"""
import os
import sys
import json
import tempfile
import unittest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
from saint_observer import warm_router as wr


def _good_cfg():
    """Return a fresh copy of a valid config dict."""
    return {
        "short": {"name": "short-draft", "url": "http://127.0.0.1:8081", "draft_k": 2},
        "long": {"name": "long-draft", "url": "http://127.0.0.1:8082", "draft_k": 6},
        "long_workloads": ["code", "json", "agentic"],
        "min_tokens_for_long": 64,
    }


class TestDefaultConfig(unittest.TestCase):
    def test_default_config_validates(self):
        result = wr.validate_config(wr.DEFAULT_CONFIG)
        self.assertIsInstance(result, dict)
        self.assertEqual(result["short"]["name"], "short-draft")
        self.assertEqual(result["long"]["name"], "long-draft")

    def test_default_config_not_mutated(self):
        import copy
        before = copy.deepcopy(wr.DEFAULT_CONFIG)
        wr.validate_config(wr.DEFAULT_CONFIG)
        self.assertEqual(wr.DEFAULT_CONFIG, before)


class TestValidateConfigBranches(unittest.TestCase):
    def test_missing_keys(self):
        for key in ("short", "long", "long_workloads", "min_tokens_for_long"):
            cfg = _good_cfg()
            del cfg[key]
            with self.assertRaises(ValueError):
                wr.validate_config(cfg)

    def test_non_dict_config(self):
        with self.assertRaises(ValueError):
            wr.validate_config("not a dict")
        with self.assertRaises(ValueError):
            wr.validate_config(42)
        with self.assertRaises(ValueError):
            wr.validate_config(None)

    def test_empty_name(self):
        cfg = _good_cfg()
        cfg["short"]["name"] = ""
        with self.assertRaises(ValueError):
            wr.validate_config(cfg)
        cfg = _good_cfg()
        cfg["short"]["name"] = "   "
        with self.assertRaises(ValueError):
            wr.validate_config(cfg)

    def test_equal_names(self):
        cfg = _good_cfg()
        cfg["long"]["name"] = "short-draft"
        with self.assertRaises(ValueError):
            wr.validate_config(cfg)

    def test_non_http_url(self):
        cfg = _good_cfg()
        cfg["short"]["url"] = "https://127.0.0.1:8081"
        with self.assertRaises(ValueError):
            wr.validate_config(cfg)
        cfg = _good_cfg()
        cfg["short"]["url"] = "ftp://127.0.0.1:8081"
        with self.assertRaises(ValueError):
            wr.validate_config(cfg)

    def test_remote_host_rejected(self):
        cfg = _good_cfg()
        cfg["short"]["url"] = "http://192.168.1.5:8081"
        with self.assertRaises(ValueError):
            wr.validate_config(cfg)
        cfg = _good_cfg()
        cfg["short"]["url"] = "http://example.com:8081"
        with self.assertRaises(ValueError):
            wr.validate_config(cfg)

    def test_loopback_hosts_accepted(self):
        for host in ("127.0.0.1", "localhost", "[::1]"):
            cfg = _good_cfg()
            cfg["short"]["url"] = "http://%s:8081" % host
            result = wr.validate_config(cfg)
            self.assertEqual(result["short"]["url"], "http://%s:8081" % host)

    def test_bad_port(self):
        cfg = _good_cfg()
        cfg["short"]["url"] = "http://127.0.0.1:abc"
        with self.assertRaises(ValueError):
            wr.validate_config(cfg)
        cfg = _good_cfg()
        cfg["short"]["url"] = "http://127.0.0.1:"
        with self.assertRaises(ValueError):
            wr.validate_config(cfg)

    def test_draft_k_bool(self):
        cfg = _good_cfg()
        cfg["short"]["draft_k"] = True
        with self.assertRaises(ValueError):
            wr.validate_config(cfg)

    def test_draft_k_str(self):
        cfg = _good_cfg()
        cfg["short"]["draft_k"] = "2"
        with self.assertRaises(ValueError):
            wr.validate_config(cfg)

    def test_draft_k_negative(self):
        cfg = _good_cfg()
        cfg["short"]["draft_k"] = -1
        with self.assertRaises(ValueError):
            wr.validate_config(cfg)

    def test_draft_k_too_large(self):
        cfg = _good_cfg()
        cfg["short"]["draft_k"] = 17
        with self.assertRaises(ValueError):
            wr.validate_config(cfg)

    def test_short_k_ge_long_k(self):
        cfg = _good_cfg()
        cfg["short"]["draft_k"] = 6
        cfg["long"]["draft_k"] = 6
        with self.assertRaises(ValueError):
            wr.validate_config(cfg)
        cfg = _good_cfg()
        cfg["short"]["draft_k"] = 8
        cfg["long"]["draft_k"] = 6
        with self.assertRaises(ValueError):
            wr.validate_config(cfg)

    def test_long_workloads_str(self):
        cfg = _good_cfg()
        cfg["long_workloads"] = "code"
        with self.assertRaises(ValueError):
            wr.validate_config(cfg)

    def test_long_workloads_non_list(self):
        cfg = _good_cfg()
        cfg["long_workloads"] = 42
        with self.assertRaises(ValueError):
            wr.validate_config(cfg)

    def test_long_workloads_unknown_entry(self):
        cfg = _good_cfg()
        cfg["long_workloads"] = ["code", "unknown_thing"]
        with self.assertRaises(ValueError):
            wr.validate_config(cfg)

    def test_long_workloads_auto_entry(self):
        cfg = _good_cfg()
        cfg["long_workloads"] = ["auto"]
        with self.assertRaises(ValueError):
            wr.validate_config(cfg)

    def test_long_workloads_non_str_entries(self):
        cfg = _good_cfg()
        cfg["long_workloads"] = ["code", 123]
        with self.assertRaises(ValueError):
            wr.validate_config(cfg)

    def test_min_tokens_zero(self):
        cfg = _good_cfg()
        cfg["min_tokens_for_long"] = 0
        with self.assertRaises(ValueError):
            wr.validate_config(cfg)

    def test_min_tokens_bool(self):
        cfg = _good_cfg()
        cfg["min_tokens_for_long"] = True
        with self.assertRaises(ValueError):
            wr.validate_config(cfg)

    def test_min_tokens_str(self):
        cfg = _good_cfg()
        cfg["min_tokens_for_long"] = "5"
        with self.assertRaises(ValueError):
            wr.validate_config(cfg)


class TestLoadConfigFile(unittest.TestCase):
    def test_load_valid_file(self):
        tmpdir = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
        path = os.path.join(tmpdir, "cfg.json")
        data = json.dumps(_good_cfg())
        with open(path, "w") as f:
            f.write(data)
        result = wr.load_config_file(path)
        self.assertIsInstance(result, dict)
        self.assertEqual(result["short"]["name"], "short-draft")
        # File bytes unchanged after load
        with open(path, "r") as f:
            self.assertEqual(f.read(), data)

    def test_bad_json_raises_value_error(self):
        tmpdir = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
        path = os.path.join(tmpdir, "bad.json")
        with open(path, "w") as f:
            f.write("{not valid json at all!!")
        with self.assertRaises(ValueError):
            wr.load_config_file(path)
        # File bytes unchanged
        with open(path, "r") as f:
            self.assertEqual(f.read(), "{not valid json at all!!")

    def test_file_bytes_unchanged_after_load(self):
        tmpdir = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
        path = os.path.join(tmpdir, "cfg2.json")
        data = json.dumps(_good_cfg())
        with open(path, "w") as f:
            f.write(data)
        wr.load_config_file(path)
        with open(path, "r") as f:
            after = f.read()
        self.assertEqual(after, data)


class TestRoute(unittest.TestCase):
    def test_auto_goes_to_short(self):
        result = wr.route(_good_cfg(), workload="auto", max_tokens=256)
        self.assertEqual(result["backend"], "short-draft")

    def test_code_max_tokens_256_goes_to_long(self):
        result = wr.route(_good_cfg(), workload="code", max_tokens=256)
        self.assertEqual(result["backend"], "long-draft")

    def test_code_max_tokens_8_goes_to_short(self):
        result = wr.route(_good_cfg(), workload="code", max_tokens=8)
        self.assertEqual(result["backend"], "short-draft")

    def test_boundary_max_tokens_equals_min_tokens_for_long(self):
        result = wr.route(_good_cfg(), workload="code", max_tokens=64)
        self.assertEqual(result["backend"], "long-draft")

    def test_prose_goes_to_short(self):
        result = wr.route(_good_cfg(), workload="prose", max_tokens=256)
        self.assertEqual(result["backend"], "short-draft")

    def test_math_goes_to_short(self):
        result = wr.route(_good_cfg(), workload="math", max_tokens=256)
        self.assertEqual(result["backend"], "short-draft")

    def test_long_prefill_goes_to_short(self):
        result = wr.route(_good_cfg(), workload="long_prefill", max_tokens=256)
        self.assertEqual(result["backend"], "short-draft")

    def test_unknown_workload_raises(self):
        with self.assertRaises(ValueError):
            wr.route(_good_cfg(), workload="unknown_thing", max_tokens=256)

    def test_max_tokens_zero_raises(self):
        with self.assertRaises(ValueError):
            wr.route(_good_cfg(), workload="auto", max_tokens=0)

    def test_max_tokens_bool_raises(self):
        with self.assertRaises(ValueError):
            wr.route(_good_cfg(), workload="auto", max_tokens=True)

    def test_max_tokens_str_raises(self):
        with self.assertRaises(ValueError):
            wr.route(_good_cfg(), workload="auto", max_tokens="9")

    def test_max_tokens_negative_raises(self):
        with self.assertRaises(ValueError):
            wr.route(_good_cfg(), workload="auto", max_tokens=-5)

    def test_preferred_down_fallback(self):
        healthy = {"short-draft": False, "long-draft": True}
        result = wr.route(_good_cfg(), workload="auto", max_tokens=256, healthy=healthy)
        self.assertTrue(result["fallback"])
        self.assertEqual(result["backend"], "long-draft")

    def test_non_preferred_down_no_fallback(self):
        healthy = {"short-draft": True, "long-draft": False}
        result = wr.route(_good_cfg(), workload="auto", max_tokens=256, healthy=healthy)
        self.assertFalse(result["fallback"])
        self.assertEqual(result["backend"], "short-draft")

    def test_both_down_raises_no_backend_error(self):
        healthy = {"short-draft": False, "long-draft": False}
        with self.assertRaises(wr.NoBackendError):
            wr.route(_good_cfg(), workload="auto", max_tokens=256, healthy=healthy)

    def test_healthy_not_a_dict_raises(self):
        with self.assertRaises(ValueError):
            wr.route(_good_cfg(), workload="auto", max_tokens=256, healthy="yes")

    def test_unknown_names_in_healthy_ignored(self):
        healthy = {"short-draft": True, "long-draft": True, "mystery": False}
        result = wr.route(_good_cfg(), workload="auto", max_tokens=256, healthy=healthy)
        self.assertEqual(result["backend"], "short-draft")
        self.assertFalse(result["fallback"])

    def test_changes_output_is_false(self):
        result = wr.route(_good_cfg(), workload="auto", max_tokens=256)
        self.assertFalse(result["changes_output"])

    def test_advice_only_is_true(self):
        result = wr.route(_good_cfg(), workload="auto", max_tokens=256)
        self.assertTrue(result["advice_only"])

    def test_route_does_not_mutate_cfg(self):
        import copy
        cfg = _good_cfg()
        before = copy.deepcopy(cfg)
        wr.route(cfg, workload="code", max_tokens=256)
        self.assertEqual(cfg, before)

    def test_lay_has_exact_keys(self):
        result = wr.route(_good_cfg(), workload="auto", max_tokens=256)
        lay = result["lay"]
        self.assertEqual(set(lay.keys()), {"what", "pros", "cons", "who"})
        for key in ("what", "pros", "cons", "who"):
            self.assertIsInstance(lay[key], str)
            self.assertTrue(len(lay[key]) > 0)

    def test_mutated_lay_copy_does_not_change_module_constant(self):
        import copy
        before = copy.deepcopy(wr.WARM_ROUTER_LAY)
        result = wr.route(_good_cfg(), workload="auto", max_tokens=256)
        result["lay"]["what"] = "MUTATED"
        self.assertEqual(wr.WARM_ROUTER_LAY["what"], before["what"])


class TestRenderText(unittest.TestCase):
    def test_render_text_contains_required_strings(self):
        result = wr.route(_good_cfg(), workload="auto", max_tokens=256)
        text = wr.render_text(result)
        self.assertIn("short-draft", text)
        self.assertIn("http://127.0.0.1:8081", text)
        self.assertIn("what:", text)
        self.assertIn("pros:", text)
        self.assertIn("cons:", text)
        self.assertIn("who:", text)
        self.assertIn("advice only", text)


class TestRenderJson(unittest.TestCase):
    def test_render_json_round_trips(self):
        result = wr.route(_good_cfg(), workload="auto", max_tokens=256)
        text = wr.render_json(result)
        parsed = json.loads(text)
        self.assertEqual(parsed["backend"], result["backend"])
        self.assertEqual(parsed["url"], result["url"])
        self.assertEqual(parsed["draft_k"], result["draft_k"])
        self.assertFalse(parsed["changes_output"])
        self.assertTrue(parsed["advice_only"])

    def test_render_json_is_sorted(self):
        result = wr.route(_good_cfg(), workload="auto", max_tokens=256)
        text = wr.render_json(result)
        parsed = json.loads(text)
        keys = list(parsed.keys())
        self.assertEqual(keys, sorted(keys))


class TestSourceScan(unittest.TestCase):
    def test_no_forbidden_substrings(self):
        src_path = os.path.join(SRC, "saint_observer", "warm_router.py")
        with open(src_path, "r") as f:
            source = f.read()
        forbidden = [
            "subprocess",
            "os.system",
            "urllib",
            "socket",
            "import requests",
            "os.remove",
            "unlink",
            "rmtree",
            "rmdir",
            ".remove(",
            '"w"',
            '"a"',
        ]
        for substr in forbidden:
            self.assertNotIn(substr, source, "Found forbidden substring: %r" % substr)

    def test_no_em_dash_or_en_dash(self):
        src_path = os.path.join(SRC, "saint_observer", "warm_router.py")
        with open(src_path, "r") as f:
            source = f.read()
        self.assertNotIn("\u2014", source)  # em dash
        self.assertNotIn("\u2013", source)  # en dash

    def test_all_ascii(self):
        src_path = os.path.join(SRC, "saint_observer", "warm_router.py")
        with open(src_path, "rb") as f:
            raw = f.read()
        for i, byte in enumerate(raw):
            self.assertLessEqual(byte, 127, "Non-ASCII byte %d at position %d" % (byte, i))


if __name__ == "__main__":
    unittest.main()


class TestWarmPairProbe(unittest.TestCase):
    def test_probe_reports_listening_and_silent_ports(self):
        import socket
        from saint_observer import warm_probe
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]
        try:
            self.assertTrue(warm_probe.probe_listening("http://127.0.0.1:%d" % port))
        finally:
            server.close()
        silent = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        silent.bind(("127.0.0.1", 0))
        silent_port = silent.getsockname()[1]
        silent.close()
        self.assertFalse(warm_probe.probe_listening("http://127.0.0.1:%d" % silent_port))

    def test_probe_pair_says_placeholders_when_neither_listens(self):
        from saint_observer import warm_probe, warm_router
        healthy, note = warm_probe.probe_pair(warm_router.DEFAULT_CONFIG)
        self.assertEqual(set(healthy), {"short-draft", "long-draft"})
        if not any(healthy.values()):
            self.assertIn("placeholders", note)
            self.assertIn("Saint does not start them.", note)
