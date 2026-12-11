"""Tests for saint_observer.draft_policy. Pure arithmetic on synthetic sweep
records; nothing is measured, written, or deleted.
"""
import unittest

from saint_observer import draft_policy as dp

MTP = "/models/mtp-qwen4.gguf"
DF2 = "/models/dflash2-qwen4.gguf"


def rec(spec_type, n_max, draft, pid, cls, tps, md5, dn=0, da=0):
    return {"config": {"spec_type": spec_type, "n_max": n_max,
                       "draft_file": draft},
            "prompt_id": pid, "class": cls, "decode_tps": tps,
            "prompt_tps": 100.0, "tokens_md5": md5, "draft_n": dn,
            "draft_accepted": da}


def base_records(cls="prose", prompts=("p1", "p2"), tps=30.0):
    return [rec("none", 0, None, p, cls, tps, "md5-base-%s" % p)
            for p in prompts]


class Helpers(unittest.TestCase):
    def test_median(self):
        self.assertEqual(dp.median([3, 1, 2]), 2)
        self.assertEqual(dp.median([4, 1]), 2.5)
        self.assertIsNone(dp.median([None, "x"]))
        self.assertIsNone(dp.median([]))

    def test_config_key(self):
        self.assertEqual(dp.config_key({"spec_type": "none"}), "none")
        self.assertEqual(dp.config_key({"spec_type": "draft-mtp", "n_max": 2,
                                        "draft_file": MTP}),
                         "draft-mtp n_max=2 mtp-qwen4.gguf")
        self.assertEqual(dp.config_key({"spec_type": "draft-mtp,ngram-mod",
                                        "n_max": 3, "draft_file": None}),
                         "draft-mtp,ngram-mod n_max=3")


class Policy(unittest.TestCase):
    def test_winner_picked_with_identity_and_gain(self):
        records = base_records()
        records += [rec("draft-mtp", 2, MTP, "p1", "prose", 40.0, "md5-base-p1", 8, 5),
                    rec("draft-mtp", 2, MTP, "p2", "prose", 42.0, "md5-base-p2", 8, 5)]
        out = dp.build_policy(records)
        e = out["table"]["prose"]
        self.assertEqual(e["choice"]["spec_type"], "draft-mtp")
        self.assertEqual(e["choice"]["n_max"], 2)
        self.assertEqual(e["decode_tps"], 41.0)
        self.assertAlmostEqual(e["gain_pct"], 100.0 * 11.0 / 30.0, places=2)
        self.assertIn("identical output", e["reason"])
        self.assertEqual(out["acceptance"]["prose"]["draft-mtp n_max=2 mtp-qwen4.gguf"],
                         10 / 16.0)
        self.assertEqual(out["excluded"]["prose"], [])
        self.assertIn("prose: draft-mtp", out["summary"])

    def test_below_floor_is_off(self):
        records = base_records()
        records += [rec("draft-mtp", 1, MTP, p, "prose", 30.5, "md5-base-%s" % p, 4, 2)
                    for p in ("p1", "p2")]
        out = dp.build_policy(records)
        e = out["table"]["prose"]
        self.assertEqual(e["choice"]["spec_type"], "none")
        self.assertEqual(e["decode_tps"], 30.0)
        self.assertIn("below the 3.0% floor", e["reason"])

    def test_exact_floor_is_a_win(self):
        # 25.75 vs 25.0 is exactly +3.0% in binary floating point.
        records = base_records(tps=25.0)
        records += [rec("draft-mtp", 1, MTP, p, "prose", 25.75, "md5-base-%s" % p, 4, 2)
                    for p in ("p1", "p2")]
        e = dp.build_policy(records)["table"]["prose"]
        self.assertEqual(e["choice"]["spec_type"], "draft-mtp")
        self.assertAlmostEqual(e["gain_pct"], 3.0, places=2)

    def test_output_differs_excludes(self):
        records = base_records()
        records += [rec("draft-dflash2", 7, DF2, "p1", "prose", 99.0, "md5-OTHER", 8, 6),
                    rec("draft-dflash2", 7, DF2, "p2", "prose", 99.0, "md5-base-p2", 8, 6)]
        out = dp.build_policy(records)
        e = out["table"]["prose"]
        self.assertEqual(e["choice"]["spec_type"], "none")
        self.assertEqual(out["excluded"]["prose"],
                         [{"config": "draft-dflash2 n_max=7 dflash2-qwen4.gguf",
                           "reason": "output differs"}])
        self.assertIn("output differs", out["summary"])

    def test_missing_prompt_excludes(self):
        records = base_records()
        records += [rec("draft-mtp", 1, MTP, "p1", "prose", 50.0, "md5-base-p1", 4, 2)]
        out = dp.build_policy(records)
        self.assertEqual(out["excluded"]["prose"][0]["reason"],
                         "no records for prompt p2")
        self.assertEqual(out["table"]["prose"]["choice"]["spec_type"], "none")

    def test_no_baseline_is_off(self):
        records = [rec("draft-mtp", 1, MTP, "p1", "prose", 50.0, "x", 4, 2)]
        e = dp.build_policy(records)["table"]["prose"]
        self.assertEqual(e["choice"]["spec_type"], "none")
        self.assertIn("no baseline", e["reason"])

    def test_unstable_baseline_is_off(self):
        records = base_records()
        records.append(rec("none", 0, None, "p1", "prose", 30.0, "md5-DIFFERENT"))
        records += [rec("draft-mtp", 1, MTP, p, "prose", 50.0, "md5-base-%s" % p, 4, 2)
                    for p in ("p1", "p2")]
        e = dp.build_policy(records)["table"]["prose"]
        self.assertEqual(e["choice"]["spec_type"], "none")
        self.assertIn("not stable", e["reason"])

    def test_no_candidates_is_off(self):
        e = dp.build_policy(base_records())["table"]["prose"]
        self.assertEqual(e["choice"]["spec_type"], "none")
        self.assertIn("no speculative configs", e["reason"])

    def test_classes_are_independent(self):
        records = base_records("prose") + base_records("struct/code")
        records += [rec("draft-mtp", 1, MTP, p, "prose", 60.0, "md5-base-%s" % p, 4, 3)
                    for p in ("p1", "p2")]
        records += [rec("draft-mtp", 1, MTP, p, "struct/code", 30.1, "md5-base-%s" % p, 4, 1)
                    for p in ("p1", "p2")]
        out = dp.build_policy(records)
        self.assertEqual(out["table"]["prose"]["choice"]["spec_type"], "draft-mtp")
        self.assertEqual(out["table"]["struct/code"]["choice"]["spec_type"], "none")
        self.assertIn("struct/code", out["summary"])
        self.assertIn("prose", out["summary"])

    def test_best_eligible_wins_not_best_overall(self):
        records = base_records()
        records += [rec("draft-dflash2", 7, DF2, p, "prose", 90.0, "md5-WRONG-%s" % p, 8, 6)
                    for p in ("p1", "p2")]
        records += [rec("draft-mtp", 1, MTP, p, "prose", 40.0, "md5-base-%s" % p, 4, 3)
                    for p in ("p1", "p2")]
        e = dp.build_policy(records)["table"]["prose"]
        self.assertEqual(e["choice"]["spec_type"], "draft-mtp")

    def test_acceptance_none_without_drafting(self):
        records = base_records()
        records += [rec("ngram-mod", None, None, p, "prose", 40.0, "md5-base-%s" % p)
                    for p in ("p1", "p2")]
        out = dp.build_policy(records)
        self.assertIsNone(out["acceptance"]["prose"]["ngram-mod"])

    def test_missing_keys_raise(self):
        with self.assertRaises(ValueError):
            dp.build_policy([{"config": {"spec_type": "none"}}])

    def test_summary_is_plain_text(self):
        out = dp.build_policy(base_records())
        self.assertIsInstance(out["summary"], str)
        self.assertTrue(out["summary"].startswith("Draft policy per workload class"))


class BreakEven(unittest.TestCase):
    def test_hand_computed_k1(self):
        # K=1, draft cost ratio 0.5: a round costs 1.5 plain steps and
        # yields 1 + a tokens, so break-even is a = 0.5.
        self.assertAlmostEqual(dp.break_even_acceptance(0.5, 1), 0.5,
                               places=6)

    def test_hand_computed_k2(self):
        # K=2, ratio 0.25: cost 1.5; 1 + a + a^2 = 1.5 gives
        # a = (sqrt(3) - 1) / 2.
        self.assertAlmostEqual(dp.break_even_acceptance(0.25, 2),
                               (3 ** 0.5 - 1) / 2, places=6)

    def test_zero_draft_cost_always_pays(self):
        self.assertEqual(dp.break_even_acceptance(0.0, 4), 0.0)

    def test_cost_ratio_above_one_never_pays(self):
        # K=1, ratio 2: even perfect acceptance yields 2 tokens for a
        # 3-step round.
        self.assertIsNone(dp.break_even_acceptance(2.0, 1))

    def test_bad_inputs_raise(self):
        for bad_k in (0, -1, 2.5, "2", True, None):
            with self.assertRaises(ValueError):
                dp.break_even_acceptance(0.5, bad_k)
        for bad_r in (-0.1, float("nan"), "cheap", True, None):
            with self.assertRaises(ValueError):
                dp.break_even_acceptance(bad_r, 1)

    def test_report_anchor_regime(self):
        # The Dec 11 report saw about 28% acceptance at exact break-even
        # (1.31 tokens per round) on Chinese prose; K=1 with a draft cost
        # ratio of 0.31 lands break-even at 0.31, the same regime.
        self.assertAlmostEqual(dp.break_even_acceptance(0.31, 1), 0.31,
                               places=6)


class BreakEvenGuard(unittest.TestCase):
    def test_below_break_even_turns_drafting_off_and_logs_it(self):
        g = dp.break_even_guard(0.3, 0.5, 1)   # break-even is 0.5
        self.assertEqual(g["drafting"], "off")
        self.assertAlmostEqual(g["break_even_acceptance"], 0.5)
        self.assertIn("below the break-even", g["reason"])
        self.assertIn("drafting off", g["log"])
        self.assertIn("0.300", g["log"])

    def test_at_or_above_break_even_keeps_drafting_on(self):
        g = dp.break_even_guard(0.5, 0.5, 1)
        self.assertEqual(g["drafting"], "on")
        self.assertIn("drafting on", g["log"])

    def test_never_pays_turns_off_with_the_reason(self):
        g = dp.break_even_guard(1.0, 2.0, 1)
        self.assertEqual(g["drafting"], "off")
        self.assertIsNone(g["break_even_acceptance"])
        self.assertIn("even at 100% acceptance", g["reason"])

    def test_bad_acceptance_raises(self):
        for bad in (-0.1, 1.1, float("nan"), "high", True, None):
            with self.assertRaises(ValueError):
                dp.break_even_guard(bad, 0.5, 1)


if __name__ == "__main__":
    unittest.main()
