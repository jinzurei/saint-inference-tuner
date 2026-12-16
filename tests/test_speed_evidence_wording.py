"""Speed-evidence wording guards (2026-12-16).

The retained measurements disqualify every lossless candidate so far: the P14
ngram-mod run on the crossover build was non-deterministic across 3 reps, and
the P5 3-repetition run on stock b12977 (`bench/gpu-p5-20261215-2249`,
GPU-P5-20261215-2249.md) matched the no-draft reference only in repetition 0,
diverging on 5 of 6 prompts in repetitions 1 and 2. The recorded lossless
Update 2 bar stays the P14 no-draft crossover cache at 39.74 decode and 469.6
long-prefill tok/s, and no qualifying K>0 or stacked lossless speedup exists.

These tests pin the product-surface wording to that evidence: every ladder,
hint, stacker and recommender text that names ngram-mod identity must state
that it held only in the Dec 10 one-repetition sweep, did not repeat in the
3-repetition P14 and P5 runs, and keeps the level off the lossless Update 2
bar. They also guard the findings stack rows so no faster tok/s row can ever
be labeled lossless without the changes-output flag.
"""
import os
import sys
import unittest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import engine_recommender, hints, ladder_defaults
from saint_observer import update2_findings, upgrade_stacker


class TestLadderNgramModWording(unittest.TestCase):
    def test_note_qualifies_identity_and_names_the_bar(self):
        row = next(u for u in ladder_defaults.laplace_upgrades()
                   if u["id"] == "ngram-mod")
        note = row["note"]
        self.assertIn("not repeatable", note)
        self.assertIn("lossless Update 2 bar", note)
        self.assertIn("unproven", note)
        # The old unqualified claim must not come back.
        self.assertNotIn("output identical on 6/6 prompts", note)
        self.assertNotIn("output-safe", note)


    def test_rendered_ladder_does_not_call_ngram_mod_output_unchanged(self):
        from saint_observer import speed_ladder
        ladder = speed_ladder.build_ladder(
            current=ladder_defaults.laplace_current(),
            upgrades=ladder_defaults.laplace_upgrades(),
        )
        row = next(r for r in ladder["rows"] if r.get("upgrade_id") == "ngram-mod")
        self.assertEqual(row.get("output_identity"), "unproven")
        self.assertFalse(row["changes_output"])
        text = speed_ladder.render_text(ladder)
        line = next(ln for ln in text.splitlines() if ln.startswith("ngram-mod"))
        self.assertIn("unproven", line)
        self.assertNotRegex(line, r"\bno\b")
        stacked = next(ln for ln in text.splitlines() if ln.startswith("stacked:"))
        if "ngram-mod" in stacked:
            self.assertIn("unproven", stacked)

    def test_default_spec_value_is_unchanged(self):
        self.assertEqual(ladder_defaults.DEFAULT_SPEC, "ngram-mod")


class TestHintsNgramModWording(unittest.TestCase):
    def test_upgrade_hint_states_the_repeatability_caveat(self):
        lay = hints.lay("upgrade:ngram-mod")
        self.assertIsNotNone(lay)
        self.assertIn("one-repetition sweep", lay["pros"])
        self.assertIn("did not repeat", lay["cons"])
        self.assertIn("P14 and P5", lay["cons"])
        self.assertIn("lossless Update 2 bar", lay["cons"])

    def test_method_hint_states_the_repeatability_caveat(self):
        lay = hints.lay("method:speculative_drafting")
        self.assertIsNotNone(lay)
        self.assertIn("Dec 10 one-repetition sweep", lay["pros"])
        self.assertIn("did not repeat", lay["cons"])
        self.assertIn("unproven", lay["cons"])

    def test_lay_problems_still_empty(self):
        self.assertEqual(hints.lay_problems(), [])


class TestStackerNgramModWording(unittest.TestCase):
    def test_llamacpp_speculative_drafting_reason_is_qualified(self):
        a = upgrade_stacker.applicability("llama.cpp", "speculative_drafting")
        self.assertEqual(a["verdict"], upgrade_stacker.VERDICT_SUPPORTED)
        self.assertIn("one-repetition sweep", a["reason"])
        self.assertIn("not repeatable", a["reason"])

    def test_neutral_stack_still_lists_both_output_neutral_methods(self):
        combos = upgrade_stacker.stackable_combinations("llama.cpp")
        self.assertEqual(combos["neutral_stack"],
                         ["prefix_reuse", "speculative_drafting"])


class TestRecommenderAdviceWording(unittest.TestCase):
    def test_advice_names_default_but_flags_it_unproven(self):
        result = engine_recommender.recommend(
            machine={"gpu_name": "NVIDIA GeForce RTX 5060 Ti",
                     "vram_mb": 16311, "ram_mb": 15837},
            model={"architecture": "qwen4moe", "file_name": "m.gguf",
                   "quant": "Q4_K_M", "n_params": 35_000_000_000},
            detected=[],
            measured_current=ladder_defaults.laplace_current(),
            upgrades=ladder_defaults.laplace_upgrades(),
            include_timing_plan=False,
        )
        advice = result["advice"]
        self.assertIn(ladder_defaults.DEFAULT_SPEC, advice)
        self.assertIn("unproven", advice)
        self.assertIn("lossless Update 2 bar", advice)
        self.assertNotIn("output-safe", advice)


class TestFindingsRowsMatchTheBarEvidence(unittest.TestCase):
    def test_recorded_lossless_bar_is_the_p14_no_draft_result(self):
        row = update2_findings.UPDATE2_NODRAFT_ROW
        self.assertEqual(row["decode_tps"], 39.74)
        self.assertEqual(row["long_prefill_tps"], 469.6)
        self.assertFalse(row["changes_output"])
        self.assertEqual(row["label"], "lossless")

    def test_no_faster_decode_row_is_labeled_lossless(self):
        # Any stack row measured in decode tok/s above the recorded lossless
        # bar must carry the changes-output flag; the lossless Update 2 bar
        # has no qualifying K>0 or stacked speedup in the retained evidence.
        bar = update2_findings.UPDATE2_NODRAFT_ROW["decode_tps"]
        for row in update2_findings.build_stack_rows():
            if row.get("metric") == "decode_tps" and \
                    isinstance(row.get("value"), (int, float)) and \
                    row["value"] > bar:
                self.assertTrue(row["changes_output"],
                                "%s at %s decode tok/s is faster than the "
                                "lossless bar but is not labeled "
                                "changes-output"
                                % (row["id"], row["value"]))

    def test_u2_no_draft_rows_are_about_flat_vs_update1(self):
        rows = {r["id"]: r for r in update2_findings.build_stack_rows()}
        self.assertIn("about flat",
                      rows["u2-nodraft-decode"]["u1_comparison"])
        self.assertIn("about flat",
                      rows["u2-nodraft-long-prefill"]["u1_comparison"])
        self.assertEqual(rows["u2-nodraft-decode"]["label"], "lossless")
        self.assertEqual(rows["u2-nodraft-long-prefill"]["label"], "lossless")


class TestStackedLadderAndHintWording(unittest.TestCase):
    def test_stacked_row_note_states_non_repeat_and_unproven_identity(self):
        from saint_observer import speed_ladder
        ladder = speed_ladder.build_ladder(
            current=ladder_defaults.laplace_current(),
            upgrades=ladder_defaults.laplace_upgrades(),
        )
        stacked = next(r for r in ladder["rows"] if r["kind"] == "stacked")
        self.assertIn("ngram-mod", stacked["name"])
        self.assertEqual(stacked.get("output_identity"), "unproven")
        self.assertIn("did not repeat", stacked["note"])
        self.assertIn("unproven", stacked["note"])
        self.assertIn("lossless Update 2 bar", stacked["note"])
        rendered = speed_ladder.render_text(ladder)
        note_line = next(ln for ln in rendered.splitlines()
                         if "output identity is unproven" in ln)
        self.assertIn("did not repeat", note_line)

    def test_stacked_lay_entry_does_not_call_unproven_stack_safe_or_neutral(self):
        lay = hints.lay("ladder:stacked")
        self.assertNotIn("output-neutral upgrades", lay["what"])
        self.assertNotIn("safe upgrades", lay["who"])
        self.assertIn("did not repeat", lay["cons"])
        self.assertIn("unproven", lay["cons"])

    def test_method_speculative_drafting_pros_says_one_repetition(self):
        lay = hints.lay("method:speculative_drafting")
        self.assertIn("one-repetition sweep", lay["pros"])
        self.assertIn("did not repeat", lay["pros"])


class TestStackerCombinationAndRenderWording(unittest.TestCase):
    def test_combinations_text_flags_unproven_speculative_identity(self):
        combos = [upgrade_stacker.stackable_combinations("llama.cpp")]
        text = "\n".join(upgrade_stacker.combinations_text(combos))
        self.assertIn("output-neutral stack:", text)
        self.assertIn("unproven", text)
        self.assertIn("did not repeat", text)

    def test_render_text_flags_unproven_stack_identity(self):
        result = upgrade_stacker.stack(
            "llama.cpp", ["prefix_reuse", "speculative_drafting"])
        text = upgrade_stacker.render_text(result)
        self.assertIn("stack changes output: no", text)
        self.assertIn("output identity: unproven", text)
        self.assertIn("did not repeat", text)


class TestUnmeasuredDraftPairWording(unittest.TestCase):
    def test_unmeasured_draft_pair_does_not_assert_established_identity(self):
        rows = engine_recommender.advice_rows(
            {"gpu_name": "NVIDIA GeForce RTX 5060 Ti",
             "vram_mb": 16311, "ram_mb": 15837},
            {"file_name": "Qwen2-7B-Q4_K_M.gguf"},
            available_files=["Qwen2-7B-Q4_K_M.gguf",
                             "Qwen2-0.5B-Q8_0.gguf"])
        draft = next(r for r in rows if r["id"] == "same-family-draft")
        self.assertEqual(draft["label"], "estimated")
        self.assertIn("expected output-identical", draft["output_note"])
        self.assertIn("unproven", draft["output_note"])


if __name__ == "__main__":
    unittest.main()
