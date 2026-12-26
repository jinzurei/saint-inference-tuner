import json
import unittest

from bench.cache_replay import _unique_keys, convert
from saint_observer.cache_hillclimb import evaluate


class CacheReplayTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {"a": "cold", "b": "tool"}
        self.traces = {
            name: {
                "a": dict(n=9, cached=0, tokens=[0], ttft=0.02, text="omit", peak=1),
                "b": dict(n=10, cached=8, tokens=[2], ttft=0.005, tool_ok=name == "cache"),
            }
            for name in ("cache", "trial")
        }

    def test_units_allowlist_and_failed_tool(self):
        out = convert(self.traces, self.manifest, "cache")
        self.assertEqual(out["baseline"], "cache")
        self.assertEqual(out["runs"]["trial"], [
            dict(id="a", kind="cold", tokens=[0], prompt_tokens=9, cached_tokens=0, ttft_ms=20),
            dict(id="b", kind="tool", tokens=[2], prompt_tokens=10, cached_tokens=8,
                 ttft_ms=5, tool_ok=False),
        ])

    def test_converting_seconds_does_not_break_a_tie(self):
        ref, trial = self.traces["cache"], self.traces["trial"]
        trial["b"]["tool_ok"] = True
        ref["a"]["ttft"], ref["b"]["ttft"] = 1.000, 0.002
        trial["a"]["ttft"], trial["b"]["ttft"] = 1.001, 0.001
        report = evaluate(convert(self.traces, self.manifest, "cache"))
        self.assertEqual(report["winner"], "cache")
        trial["b"]["ttft"] = 0.000999
        report = evaluate(convert(self.traces, self.manifest, "cache"))
        self.assertEqual(report["winner"], "trial")

    def test_missing_evidence(self):
        for field in ("tokens", "ttft", "n", "cached"):
            with self.subTest(field=field):
                row = self.traces["trial"]["b"]
                value = row.pop(field)
                with self.assertRaises(ValueError):
                    convert(self.traces, self.manifest, "cache")
                row[field] = value

    def test_tool_checks_are_never_silently_dropped(self):
        self.traces["trial"]["a"]["tool_ok"] = False
        del self.traces["trial"]["b"]["tool_ok"]
        rows = convert(self.traces, self.manifest, "cache")["runs"]["trial"]
        self.assertIs(rows[0]["tool_ok"], False)
        self.assertNotIn("tool_ok", rows[1])

    def test_manifest_mismatch_and_duplicate_ids(self):
        with self.assertRaises(ValueError):
            convert(self.traces, {"a": "cold"}, "cache")
        with self.assertRaises(ValueError):
            json.loads('{"a": "cold", "a": "repeat"}', object_pairs_hook=_unique_keys)

    def test_turn_order_must_match_manifest(self):
        with self.assertRaisesRegex(ValueError, "in order"):
            convert(self.traces, {"b": "tool", "a": "cold"}, "cache")
        self.traces["trial"] = dict(reversed(list(self.traces["trial"].items())))
        with self.assertRaisesRegex(ValueError, "in order"):
            convert(self.traces, self.manifest, "cache")

    def test_invalid_seconds(self):
        for value in (False, True, "0.12", -1, float("nan")):
            with self.subTest(value=value):
                self.traces["trial"]["b"]["ttft"] = value
                with self.assertRaises(ValueError):
                    convert(self.traces, self.manifest, "cache")
