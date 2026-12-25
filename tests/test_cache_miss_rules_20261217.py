"""Tests for the cliff-miss rules added to the cache-miss warning (drafted by Inkling, checked by hand)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import saint_observer.cache_miss_warning as cmw


class TestCacheMissWarning(unittest.TestCase):
    def test_cache_hit_baseline_fires(self):
        records = [
            {"prompt_n": 13235, "cache_n": 0, "ttft_s": 23.0, "pp_tps": 577.0},
            {"prompt_n": 31, "cache_n": 13204, "ttft_s": 0.24, "pp_tps": 170.0},
            {"prompt_n": 500, "cache_n": 0, "ttft_s": 0.75, "pp_tps": 673.0},
        ]
        preds = cmw.replay_session_rules(records, cache_ram_mib=0)
        self.assertEqual(preds[2]["index"], 2)
        self.assertTrue(preds[2]["warn"])
        self.assertEqual(preds[2]["rule"], "cache-hit-baseline")

    def test_no_fire_when_previous_ttft_slow(self):
        records = [
            {"prompt_n": 13235, "cache_n": 0, "ttft_s": 23.0, "pp_tps": 577.0},
            {"prompt_n": 31, "cache_n": 13204, "ttft_s": 0.6, "pp_tps": 170.0},
            {"prompt_n": 500, "cache_n": 0, "ttft_s": 0.75, "pp_tps": 673.0},
        ]
        preds = cmw.replay_session_rules(records, cache_ram_mib=0)
        self.assertFalse(preds[2]["warn"])

    def test_own_ttft_not_used(self):
        records = [
            {"prompt_n": 13235, "cache_n": 0, "ttft_s": 23.0, "pp_tps": 577.0},
            {"prompt_n": 31, "cache_n": 13204, "ttft_s": 0.24, "pp_tps": 170.0},
            {"prompt_n": 500, "cache_n": 0, "ttft_s": 0.75, "pp_tps": 673.0},
        ]
        base = cmw.replay_session_rules(records, cache_ram_mib=0)
        changed = [dict(r) for r in records]
        changed[2]["ttft_s"] = 0.1
        preds = cmw.replay_session_rules(changed, cache_ram_mib=0)
        self.assertEqual(preds[2]["warn"], base[2]["warn"])
        self.assertEqual(preds[2]["rule"], base[2]["rule"])
        self.assertEqual(preds[2]["reason"], base[2]["reason"])
        self.assertEqual(preds[2]["expected_delay_s"], base[2]["expected_delay_s"])

    # Below written by hand (the Inkling draft stopped mid line here).
    def _evict_records(self):
        recs = [{"prompt_n": 13235, "cache_n": 0}, {"prompt_n": 31, "cache_n": 13204}]
        # three different short prompts (lengths stand in for prompt identity)
        recs += [{"prompt_n": n, "cache_n": 0} for n in (500, 497, 503)]
        recs.append({"prompt_n": 13235, "cache_n": 0})
        return recs

    def test_ram_cache_evicted_when_cache_ram_too_small(self):
        preds = cmw.replay_session_rules(self._evict_records(), cache_ram_mib=1024)
        self.assertTrue(preds[-1]["warn"])
        self.assertEqual(preds[-1]["rule"], "ram-cache-evicted")
        self.assertEqual([p["warn"] for p in preds[:-1]], [False] * 5)

    def test_ram_cache_large_enough_no_warning(self):
        preds = cmw.replay_session_rules(self._evict_records(), cache_ram_mib=2048)
        self.assertFalse(any(p["warn"] for p in preds))

    def test_cache_ram_zero_uses_cache_miss_rule(self):
        preds = cmw.replay_session_rules(self._evict_records(), cache_ram_mib=0)
        self.assertEqual(preds[-1]["rule"], "cache-miss")

    def test_rules_filter(self):
        records = [
            {"prompt_n": 13235, "cache_n": 0, "ttft_s": 23.0, "pp_tps": 577.0},
            {"prompt_n": 31, "cache_n": 13204, "ttft_s": 0.24, "pp_tps": 170.0},
            {"prompt_n": 500, "cache_n": 0, "ttft_s": 0.75, "pp_tps": 673.0},
        ]
        preds = cmw.replay_session_rules(records, 0, rules=("cache-miss",))
        self.assertFalse(any(p["warn"] for p in preds))
        self.assertTrue(all(p["rule"] is None for p in preds))

    def test_score_session(self):
        records = [
            {"prompt_n": 13235, "cache_n": 0, "ttft_s": 23.0, "pp_tps": 577.0},
            {"prompt_n": 31, "cache_n": 13204, "ttft_s": 0.24, "pp_tps": 170.0},
            {"prompt_n": 500, "cache_n": 0, "ttft_s": 0.75, "pp_tps": 673.0},
            {"prompt_n": 31, "cache_n": 469, "ttft_s": 0.3, "pp_tps": 100.0},
        ]
        preds = cmw.replay_session_rules(records, 0)
        sc = cmw.score_session(records, preds)
        self.assertEqual(sc["episodes"], 1)
        self.assertEqual(sc["caught"], 1)
        self.assertEqual(sc["missed"], 0)
        self.assertEqual(sc["false_alarms"], 0)
        self.assertEqual(sc["by_rule"], {"cache-hit-baseline": {"caught": 1, "false_alarms": 0}})

    def test_entry_size_estimate(self):
        self.assertAlmostEqual(cmw.entry_mib(13235), 689.1, delta=1.0)
        self.assertAlmostEqual(cmw.entry_mib(500), 213.2, delta=1.0)


class CliTests(unittest.TestCase):
    def test_subcommand_score_and_wording(self):
        import io, json, tempfile, argparse
        from saint_observer import cliff_cli
        d = tempfile.mkdtemp(prefix="cache-miss-rules-")
        path = os.path.join(d, "log.jsonl")
        with open(path, "x") as f:
            for r in [{"label": "s", "prompt_n": 13235, "cache_n": 0, "ttft_s": 23.0, "pp_tps": 577.0},
                      {"label": "s", "prompt_n": 31, "cache_n": 13204, "ttft_s": 0.24, "pp_tps": 170.0},
                      {"label": "s", "prompt_n": 500, "cache_n": 0, "ttft_s": 0.75, "pp_tps": 673.0}]:
                f.write(json.dumps(r) + "\n")
        args = argparse.Namespace(logfile=path, cache_ram=None, long_tokens=cmw.LONG_PROMPT_TOKENS,
                                  rules=",".join(cmw.RULES), score=True, json=False, technical=True)
        out, err = io.StringIO(), io.StringIO()
        self.assertEqual(cliff_cli.cmd_cache_miss_warning(args, out, err), 0)
        text = out.getvalue()
        self.assertIn("cache-hit-baseline 1", text)
        self.assertIn("episodes 1, caught 1, missed 0, false alarms 0", text)
        for word in ("Why: ", "Pros: ", "Cons: ", "Technical detail: ", "OS differences:"):
            self.assertIn(word, text)
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)
        args.rules = "nope"
        self.assertEqual(cliff_cli.cmd_cache_miss_warning(args, io.StringIO(), err), 2)


if __name__ == "__main__":
    unittest.main()
