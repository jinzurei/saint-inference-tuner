"""Tests for speed_ladder.build_ladder() with Laplace-specific default inputs."""
import sys
import os
import unittest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC)
from saint_observer.speed_ladder import (build_ladder, render_text, render_json,
                                         estimate, as_estimate, from_profile_entry,
                                         memory_fit, MIB, NO_ESTIMATE, LABEL_CHANGES,
                                         BASIS_MEASURED_HERE, MEASURED_BASES,
                                         roofline_ceiling,
                                         render_technical_text)
from saint_observer.ladder_defaults import laplace_current, laplace_upgrades, DEFAULT_SPEC
from saint_observer import hints


class TestSpeedLadder(unittest.TestCase):
    def test_build_ladder_returns_separate_current_and_upgrade_rows(self):
        current = laplace_current()
        upgrades = laplace_upgrades()
        ladder = build_ladder(current, upgrades, include_output_changing=True)
        rows = ladder["rows"]
        # 1 current + 5 upgrade rows + the separate no-estimate stack row.
        self.assertEqual(len(rows), 7)
        self.assertEqual(rows[0]["kind"], "current")
        for i in range(1, 6):
            self.assertEqual(rows[i]["kind"], "upgrade")
        self.assertEqual(rows[-1]["kind"], "stacked")
        self.assertEqual(rows[-1]["shown_as"], NO_ESTIMATE)

    def test_recorded_ngram_mtp_upgrade_is_opt_in_and_has_plain_language(self):
        upgrades = laplace_upgrades()
        upgrade = next((row for row in upgrades
                        if row["id"] == "ngram-mod-mtp-stack"), None)
        self.assertIsNotNone(upgrade)
        self.assertEqual(upgrade["title"],
                         "ngram-mod + greedy MTP (measured stack)")
        self.assertTrue(upgrade["changes_output"])
        self.assertIn(LABEL_CHANGES, upgrade["note"])

        hidden = build_ladder(laplace_current(), upgrades)
        self.assertNotIn(
            "ngram-mod-mtp-stack",
            [row.get("upgrade_id") for row in hidden["rows"]])

        shown = build_ladder(laplace_current(), upgrades,
                             include_output_changing=True)
        row = next(row for row in shown["rows"]
                   if row.get("upgrade_id") == "ngram-mod-mtp-stack")
        self.assertTrue(row["changes_output"])
        self.assertIn(LABEL_CHANGES, row["note"])
        self.assertEqual(row["shown_as"], "estimate")
        self.assertAlmostEqual(row["decode_tps"]["value"],
                               33.7 * 36.3 / 29.4)
        stacked = next(row for row in shown["rows"]
                       if row["kind"] == "stacked")
        self.assertEqual(stacked["shown_as"], NO_ESTIMATE)

        lay = hints.lay("upgrade:ngram-mod-mtp-stack")
        self.assertIsNotNone(lay)
        self.assertIn("both propose", lay["what"])
        self.assertIn("36.3 over 29.4", lay["pros"])
        self.assertIn("stays opt-in", lay["cons"])
        self.assertIn("cost-model estimate", lay["technical"])

    def test_every_row_has_estimate_or_no_estimate_with_reason(self):
        current = laplace_current()
        upgrades = laplace_upgrades()
        ladder = build_ladder(current, upgrades, include_output_changing=True)
        for row in ladder["rows"]:
            # Every row either has a numeric decode estimate or no_estimate with a reason
            has_decode = row["decode_tps"] is not None and row["no_estimate"] is None
            has_no_estimate = row["no_estimate"] is not None and len(row["no_estimate"]) > 0
            self.assertTrue(has_decode or has_no_estimate,
                            "row %s must have either decode_tps or no_estimate with a reason" % row["name"])

    def test_ngram_mod_decode_estimate_within_tolerance(self):
        current = laplace_current()
        upgrades = laplace_upgrades()
        ladder = build_ladder(current, upgrades, include_output_changing=False)
        rows = ladder["rows"]
        # Find the ngram-mod row (the "extra" dict is flattened onto the
        # row by _row, so the real key is row["upgrade_id"]).
        ngram_row = next((r for r in rows if r.get("upgrade_id") == "ngram-mod"), None)
        self.assertIsNotNone(ngram_row)
        self.assertIsNotNone(ngram_row["decode_tps"])
        # Expected: 33.7 * 35.8 / 29.4
        expected = 33.7 * 35.8 / 29.4
        actual = ngram_row["decode_tps"]["value"]
        self.assertAlmostEqual(actual, expected, places=2,
                               msg="ngram-mod decode estimate must be 33.7 * 35.8 / 29.4 within 0.01")

    def test_mtp_and_dflash2_hidden_by_default_and_carry_changes_output(self):
        current = laplace_current()
        upgrades = laplace_upgrades()
        # Default: include_output_changing=False
        ladder_hidden = build_ladder(current, upgrades, include_output_changing=False)
        ids_hidden = [r.get("upgrade_id") for r in ladder_hidden["rows"] if r["kind"] == "upgrade"]
        self.assertNotIn("mtp-drafting", ids_hidden)
        self.assertNotIn("dflash2-drafting", ids_hidden)
        # Opt in: include_output_changing=True
        ladder_shown = build_ladder(current, upgrades, include_output_changing=True)
        ids_shown = [r.get("upgrade_id") for r in ladder_shown["rows"] if r["kind"] == "upgrade"]
        self.assertIn("mtp-drafting", ids_shown)
        self.assertIn("dflash2-drafting", ids_shown)
        # Both carry changes_output
        mtp_row = next((r for r in ladder_shown["rows"] if r.get("upgrade_id") == "mtp-drafting"), None)
        dflash_row = next((r for r in ladder_shown["rows"] if r.get("upgrade_id") == "dflash2-drafting"), None)
        self.assertIsNotNone(mtp_row)
        self.assertIsNotNone(dflash_row)
        self.assertTrue(mtp_row["changes_output"])
        self.assertTrue(dflash_row["changes_output"])
        # Their notes mention the wording
        self.assertIn(LABEL_CHANGES, mtp_row["note"])
        self.assertIn(LABEL_CHANGES, dflash_row["note"])

    def test_output_changing_engine_rows_are_opt_in_and_labeled(self):
        engine = {
            "engine": "experimental-engine",
            "changes_output": True,
            "prompt_tps": 12,
            "decode_tps": 34,
            "basis": "published number",
        }
        hidden = build_ladder(engine_rows=[engine])
        self.assertFalse(any(row.get("engine") == "experimental-engine"
                             for row in hidden["rows"]))
        shown = build_ladder(engine_rows=[engine],
                             include_output_changing=True)
        row = next(row for row in shown["rows"]
                   if row.get("engine") == "experimental-engine")
        self.assertTrue(row["changes_output"])
        self.assertIn("changes output", render_text(shown))

    def test_render_text_runs(self):
        current = laplace_current()
        upgrades = laplace_upgrades()
        ladder = build_ladder(current, upgrades, include_output_changing=True)
        text = render_text(ladder)
        self.assertIsInstance(text, str)
        self.assertGreater(len(text), 0)

    def test_render_json_runs(self):
        current = laplace_current()
        upgrades = laplace_upgrades()
        ladder = build_ladder(current, upgrades, include_output_changing=True)
        json_text = render_json(ladder)
        self.assertIsInstance(json_text, str)
        self.assertGreater(len(json_text), 0)


CURRENT = {"prompt_tps": 100.0, "decode_tps": 30.0,
           "basis": "measured on this machine"}


class TestEstimateAndAsEstimate(unittest.TestCase):
    def test_estimate_rejects_bad_values_and_ranges(self):
        for bad in (True, "12", float("nan")):
            with self.assertRaises(ValueError):
                estimate(bad)
        with self.assertRaises(ValueError):
            estimate(0)
        with self.assertRaises(ValueError):
            estimate(10, low=11)
        with self.assertRaises(ValueError):
            estimate(10, high=9)
        e = estimate(10)
        self.assertEqual(e, {"value": 10.0, "low": 10.0, "high": 10.0})
        e = estimate(10, low=8, high=12)
        self.assertEqual((e["low"], e["high"]), (8.0, 12.0))

    def test_as_estimate_accepts_number_and_both_dict_forms(self):
        self.assertEqual(as_estimate(7.5, "x")["value"], 7.5)
        e = as_estimate({"value": 7, "low": 6, "high": 8}, "x")
        self.assertEqual((e["low"], e["value"], e["high"]), (6.0, 7.0, 8.0))
        p = as_estimate({"value": 7, "lower": 6, "upper": 8}, "x")
        self.assertEqual((p["low"], p["high"]), (6.0, 8.0))


class TestFromProfileEntry(unittest.TestCase):
    def test_maps_profile_figures_to_ladder_form(self):
        entry = {"prompt_tps": {"value": 300, "lower": 290, "upper": 310},
                 "decode_tps": {"value": 30, "lower": 29, "upper": 31},
                 "rigor": "measured", "samples": 3, "identity": True}
        cur = from_profile_entry(entry)
        self.assertEqual(cur["basis"], BASIS_MEASURED_HERE)
        self.assertIn("rigor measured", cur["note"])
        self.assertIn("3 sample(s)", cur["note"])
        self.assertIn("identity passed", cur["note"])

    def test_missing_key_is_rejected(self):
        with self.assertRaises(ValueError):
            from_profile_entry({"prompt_tps": 300})


class TestMemoryFit(unittest.TestCase):
    def test_fit_verdicts(self):
        self.assertEqual(memory_fit()["verdict"], "yes")
        unk = memory_fit(needs_vram_bytes=MIB)
        self.assertEqual(unk["verdict"], "unknown")
        mem = {"free_vram_bytes": 5 * MIB, "free_ram_bytes": 5 * MIB}
        self.assertEqual(memory_fit(needs_vram_bytes=10 * MIB, memory=mem)["verdict"], "no")
        tight = memory_fit(needs_vram_bytes=10 * MIB,
                           memory={"free_vram_bytes": 10 * MIB + 100 * MIB})
        self.assertEqual(tight["verdict"], "tight")
        ram_unk = memory_fit(needs_ram_bytes=MIB, memory={"free_vram_bytes": None})
        self.assertEqual(ram_unk["verdict"], "unknown")
        self.assertIn("RAM", ram_unk["detail"])


class TestUpgradeBranches(unittest.TestCase):
    def test_absolute_numbers_need_both_and_a_basis(self):
        with self.assertRaises(ValueError):
            build_ladder(CURRENT, [{"id": "x", "title": "X", "prompt_tps": 100}])
        with self.assertRaises(ValueError):
            build_ladder(CURRENT, [{"id": "x", "title": "X",
                                    "prompt_tps": 100, "decode_tps": 30}])
        rows = build_ladder(CURRENT, [{"id": "x", "title": "X", "prompt_tps": 100,
                                       "decode_tps": 30, "basis": "cost model"}])["rows"]
        row = next(r for r in rows if r.get("upgrade_id") == "x")
        self.assertEqual(row["basis"], "cost model")
        self.assertEqual(row["shown_as"], "estimate")

    def test_missing_id_or_title_is_rejected(self):
        with self.assertRaises(ValueError):
            build_ladder(CURRENT, [{"title": "X", "factor_decode": (1, 1, 1)}])
        with self.assertRaises(ValueError):
            build_ladder(CURRENT, [{"id": "x", "factor_decode": (1, 1, 1)}])

    def test_bad_basis_and_bad_factor_shape_are_rejected(self):
        with self.assertRaises(ValueError):
            build_ladder(CURRENT, [{"id": "x", "title": "X",
                                    "factor_decode": (1, 1, 1), "basis": "bogus"}])
        with self.assertRaises(ValueError):
            build_ladder(CURRENT, [{"id": "x", "title": "X",
                                    "factor_decode": (2, 1, 1)}])

    def test_no_figures_gives_a_reason_row(self):
        rows = build_ladder(CURRENT, [{"id": "x", "title": "X",
                                       "no_estimate": "not measured yet"}])["rows"]
        row = next(r for r in rows if r.get("upgrade_id") == "x")
        self.assertEqual(row["shown_as"], NO_ESTIMATE)
        self.assertEqual(row["no_estimate"], "not measured yet")
        self.assertIsNone(row["decode_tps"])
        self.assertIsNone(row["prompt_tps"])

    def test_factor_without_a_current_estimate_gives_a_reason(self):
        ladder = build_ladder(None, [{"id": "x", "title": "X",
                                      "factor_decode": (1.1, 1.2, 1.3)}])
        cur = ladder["rows"][0]
        self.assertEqual(cur["kind"], "current")
        self.assertEqual(cur["shown_as"], NO_ESTIMATE)
        self.assertEqual(cur["no_estimate"], "no measured setup supplied")
        row = next(r for r in ladder["rows"] if r.get("upgrade_id") == "x")
        self.assertIn("current setup has no estimate", row["no_estimate"])

    def test_omitted_factor_defaults_to_unchanged_with_a_note(self):
        rows = build_ladder(CURRENT, [{"id": "x", "title": "X",
                                       "factor_decode": (1.1, 1.2, 1.3)}])["rows"]
        row = next(r for r in rows if r.get("upgrade_id") == "x")
        self.assertAlmostEqual(row["decode_tps"]["value"], 36.0)
        self.assertAlmostEqual(row["decode_tps"]["low"], 33.0)
        self.assertAlmostEqual(row["decode_tps"]["high"], 39.0)
        self.assertAlmostEqual(row["prompt_tps"]["value"], 100.0)
        self.assertIn("prompt assumed unchanged", row["note"])
        self.assertEqual(row["basis"], "cost model")


class TestNoSyntheticStack(unittest.TestCase):
    def test_separate_upgrades_are_never_multiplied_into_a_stack(self):
        ups = [{"id": "a", "title": "A", "factor_decode": (1.1, 1.2, 1.3)},
               {"id": "b", "title": "B", "factor_decode": (1.0, 1.5, 2.0)}]
        ladder = build_ladder(CURRENT, ups)
        self.assertEqual([row["kind"] for row in ladder["rows"]],
                         ["current", "upgrade", "upgrade", "stacked"])
        self.assertAlmostEqual(ladder["rows"][1]["decode_tps"]["value"], 36.0)
        self.assertAlmostEqual(ladder["rows"][2]["decode_tps"]["value"], 45.0)
        stack = ladder["rows"][-1]
        self.assertEqual(stack["shown_as"], NO_ESTIMATE)
        self.assertIn("never multiplied", stack["no_estimate"])

    def test_recorded_stack_uses_its_own_numbers_basis_and_upgrade_list(self):
        upgrades = [{"id": "a", "title": "A", "factor_decode": (9, 9, 9)},
                    {"id": "b", "title": "B", "factor_decode": (8, 8, 8)}]
        stacked = {"upgrade_ids": ["a", "b"], "prompt_tps": 120,
                   "decode_tps": 48, "basis": "published number"}
        ladder = build_ladder(CURRENT, upgrades, stacked=stacked)
        row = ladder["rows"][-1]
        self.assertEqual(row["kind"], "stacked")
        self.assertEqual(row["decode_tps"]["value"], 48)
        self.assertEqual(row["prompt_tps"]["value"], 120)
        self.assertEqual(row["basis"], "published number")
        self.assertEqual(row["shown_as"], "estimate")
        self.assertEqual(row["upgrade_ids"], ["a", "b"])
        self.assertEqual(row["upgrades"], ["A", "B"])
        self.assertEqual(row["memory_fit"]["verdict"], "unknown")

    def test_local_recorded_stack_is_measured_and_propagates_output_change(self):
        upgrades = [{"id": "a", "title": "A", "changes_output": False},
                    {"id": "b", "title": "B", "changes_output": True}]
        stacked = {"upgrade_ids": ["a", "b"], "prompt_tps": 120,
                   "decode_tps": 48, "basis": BASIS_MEASURED_HERE}
        ladder = build_ladder(CURRENT, upgrades, stacked=stacked,
                              include_output_changing=True)
        row = ladder["rows"][-1]
        self.assertEqual(row["shown_as"], "measured")
        self.assertTrue(row["changes_output"])
        self.assertEqual(row["memory_fit"]["verdict"], "yes")
        self.assertIn("why it helps:", render_text(ladder))
        technical = render_technical_text(ladder)
        self.assertIn("never multiplies", technical)

    def test_output_changing_stack_is_hidden_until_opted_in(self):
        upgrades = [{"id": "a", "title": "A"},
                    {"id": "b", "title": "B", "changes_output": True}]
        stacked = {"upgrade_ids": ["a", "b"], "prompt_tps": 120,
                   "decode_tps": 48, "basis": "measured"}
        ladder = build_ladder(CURRENT, upgrades, stacked=stacked)
        self.assertEqual(ladder["rows"][-1]["shown_as"], NO_ESTIMATE)
        shown = build_ladder(CURRENT, upgrades, stacked=stacked,
                             include_output_changing=True)
        row = shown["rows"][-1]
        self.assertTrue(row["changes_output"])
        self.assertEqual(row["shown_as"], "estimate")
        self.assertIn("changes output", render_text(shown))

    def test_cost_model_is_not_accepted_as_a_recorded_stack_basis(self):
        upgrades = [{"id": "a", "title": "A"},
                    {"id": "b", "title": "B"}]
        stacked = {"upgrade_ids": ["a", "b"], "prompt_tps": 120,
                   "decode_tps": 48, "basis": "cost model"}
        with self.assertRaisesRegex(ValueError, "recorded run"):
            build_ladder(CURRENT, upgrades, stacked=stacked)


class TestEngineRowBranches(unittest.TestCase):
    def test_engine_row_validation(self):
        with self.assertRaises(ValueError):
            build_ladder(CURRENT, (), engine_rows=[{"prompt_tps": 1, "decode_tps": 1,
                                                    "basis": "cost model"}])
        with self.assertRaises(ValueError):
            build_ladder(CURRENT, (), engine_rows=[{"engine": "x", "prompt_tps": 1,
                                                    "decode_tps": 1, "basis": "bogus"}])
        with self.assertRaises(ValueError):
            build_ladder(CURRENT, (), engine_rows=[{"engine": "x", "prompt_tps": 1,
                                                    "decode_tps": 1}])

    def test_engine_row_reasons_and_notes(self):
        rows = build_ladder(CURRENT, (), engine_rows=[
            {"engine": "x", "no_estimate": "no numbers yet"},
            {"engine": "y"},
            {"engine": "z", "installed": False, "prompt_tps": 90,
             "decode_tps": 28, "basis": "published number"},
        ])["rows"]
        x = next(r for r in rows if r.get("engine") == "x")
        self.assertEqual(x["no_estimate"], "no numbers yet")
        self.assertEqual(x["shown_as"], NO_ESTIMATE)
        y = next(r for r in rows if r.get("engine") == "y")
        self.assertIn("no measured or published", y["no_estimate"])
        z = next(r for r in rows if r.get("engine") == "z")
        self.assertEqual(z["shown_as"], "estimate")
        self.assertEqual(z["basis"], "published number")
        self.assertIn("not installed", z["note"])
        self.assertTrue(z["restart"])


class TestEveryLevelShowsAnEstimate(unittest.TestCase):
    def test_estimate_at_every_level_including_levels_without_an_engine_swap(self):
        ladder = build_ladder(laplace_current(), laplace_upgrades(),
                              include_output_changing=True)
        kinds = [r["kind"] for r in ladder["rows"]]
        self.assertEqual(kinds, ["current"] + ["upgrade"] * 5 + ["stacked"])
        self.assertIsNotNone(ladder["rows"][-1]["no_estimate"])
        for row in ladder["rows"]:
            has_number = isinstance(row["decode_tps"], dict) and \
                "value" in row["decode_tps"] and isinstance(row["prompt_tps"], dict)
            has_reason = isinstance(row["no_estimate"], str) and row["no_estimate"]
            self.assertTrue(has_number or has_reason,
                            "level %r shows neither an estimate nor a reason"
                            % row["name"])
        # the upgrade levels run on the current engine: no engine swap
        for row in ladder["rows"]:
            if row["kind"] == "upgrade":
                self.assertIn("upgrade_id", row, row["name"])
                self.assertIsInstance(row["restart"], bool)
                self.assertIsInstance(row["changes_output"], bool)

    def test_shown_as_measured_only_for_measured_bases(self):
        ladder = build_ladder(laplace_current(), laplace_upgrades(),
                              include_output_changing=False)
        for row in ladder["rows"]:
            if row["shown_as"] == "measured":
                self.assertIn(row["basis"], MEASURED_BASES, row["name"])
            elif row["shown_as"] == "estimate":
                self.assertNotIn(row["basis"], MEASURED_BASES, row["name"])
            else:
                self.assertEqual(row["shown_as"], NO_ESTIMATE)


class TestLaplaceWiring(unittest.TestCase):
    def test_ngram_mod_is_the_default_candidate_with_unproven_identity(self):
        ups = dict((u["id"], u) for u in laplace_upgrades())
        ngram = ups[DEFAULT_SPEC]
        self.assertFalse(ngram["changes_output"])
        self.assertIn("DEFAULT", ngram["note"])
        # Identity held only in the Dec 10 one-repetition sweep; the later
        # 3-repetition P14 and P5 runs were not repeatable, so the note must
        # say the level is unproven and off the lossless Update 2 bar.
        self.assertIn("not repeatable", ngram["note"])
        self.assertIn("lossless Update 2 bar", ngram["note"])
        # decode ratio 35.8 / 29.4 from the Dec 10 sweep on this machine
        self.assertAlmostEqual(ngram["factor_decode"][1], 35.8 / 29.4)
        # drafting speeds decode only: no prompt factor
        self.assertIsNone(ngram.get("factor_prompt"))

    def test_expert_cache_row_is_the_measured_direct_io_off_bar(self):
        ups = dict((u["id"], u) for u in laplace_upgrades())
        cache = ups["expert-cache-3gib"]
        self.assertEqual(cache["decode_tps"], 39.1)
        self.assertEqual(cache["prompt_tps"], 481.9)
        self.assertEqual(cache["basis"], "measured on this machine")
        self.assertFalse(cache["changes_output"])
        self.assertIn("direct I/O off", cache["title"])
        self.assertEqual(cache["needs_vram_bytes"], 3072 * (1 << 20))

    def test_direct_io_stays_reverted_and_output_changing_rows_stay_opt_in(self):
        ups = laplace_upgrades()
        for u in ups:
            text = (u.get("title") or "") + " " + (u.get("note") or "")
            self.assertNotIn("direct I/O on", text)
            if u.get("changes_output"):
                self.assertIn(LABEL_CHANGES, u.get("note") or "", u["id"])
        output_neutral = set(u["id"] for u in ups if not u["changes_output"])
        self.assertEqual(output_neutral, {"ngram-mod", "expert-cache-3gib"})
        opt_in = set(u["id"] for u in ups if u["changes_output"])
        self.assertEqual(opt_in, {"mtp-drafting", "dflash2-drafting",
                                  "ngram-mod-mtp-stack"})


class TestRenderTextDetails(unittest.TestCase):
    def test_render_shows_reasons_notes_memory_and_the_hidden_line(self):
        ups = [{"id": "x", "title": "X", "needs_vram_bytes": MIB}]
        ladder = build_ladder(CURRENT, ups, include_output_changing=False)
        text = render_text(ladder)
        self.assertIn("reason:", text)
        self.assertIn(NO_ESTIMATE, text)
        self.assertIn("memory:", text)  # VRAM need with no memory data
        self.assertIn("include_output_changing=True", text)
        self.assertIn(LABEL_CHANGES, text)
        # every row name appears in the table body
        for row in ladder["rows"]:
            self.assertIn(row["name"][:28], text)


class TestRooflineCeiling(unittest.TestCase):
    def test_hand_computed_ceiling(self):
        # 800 bytes/s of bandwidth, 2 bytes read per token -> 400 tok/s.
        roof = roofline_ceiling(800, 2)
        self.assertAlmostEqual(roof["ceiling_tps"], 400.0)
        self.assertEqual(roof["basis"], "estimate")

    def test_report_example_matches_the_published_figure(self):
        # The research report's example: 853 GB/s / 2.61 GB = 327 tok/s.
        gib = float(1 << 30)
        roof = roofline_ceiling(853 * gib, 2.61 * gib)
        self.assertAlmostEqual(roof["ceiling_tps"], 326.82, places=2)

    def test_ladder_carries_the_ceiling_and_the_current_fraction(self):
        # current decode 100 tok/s against a 400 tok/s ceiling -> 25%.
        ladder = build_ladder({"prompt_tps": 200, "decode_tps": 100},
                              roofline={"bandwidth_bytes_per_s": 800,
                                        "bytes_per_token": 2})
        roof = ladder["roofline"]
        self.assertAlmostEqual(roof["ceiling_tps"], 400.0)
        self.assertAlmostEqual(roof["current_decode_tps"], 100.0)
        self.assertAlmostEqual(roof["current_fraction_of_ceiling"], 0.25)
        text = render_text(ladder)
        self.assertIn("roofline ceiling (estimate)", text)
        self.assertIn("25.0% of the ceiling", text)

    def test_no_current_means_no_fraction(self):
        ladder = build_ladder(roofline={"bandwidth_bytes_per_s": 800,
                                        "bytes_per_token": 2})
        roof = ladder["roofline"]
        self.assertIsNone(roof["current_decode_tps"])
        self.assertIsNone(roof["current_fraction_of_ceiling"])
        self.assertIn("roofline ceiling (estimate)", render_text(ladder))

    def test_no_roofline_means_no_roofline_line(self):
        ladder = build_ladder({"prompt_tps": 200, "decode_tps": 100})
        self.assertNotIn("roofline", ladder)
        self.assertNotIn("roofline ceiling", render_text(ladder))

    def test_bad_inputs_are_rejected(self):
        for bad in (0, -1, float("nan"), "fast", True, None):
            with self.assertRaises(ValueError):
                roofline_ceiling(bad, 2)
            with self.assertRaises(ValueError):
                roofline_ceiling(800, bad)
        with self.assertRaises(ValueError):
            build_ladder(roofline={"bandwidth_bytes_per_s": 800})
        with self.assertRaises(ValueError):
            build_ladder(roofline="fast")


class TestRooflineBasisAndDraftGuard(unittest.TestCase):
    def test_roofline_line_carries_the_bandwidth_basis_label(self):
        from saint_observer import gpu_bandwidth
        roofline = gpu_bandwidth.roofline_for("NVIDIA GeForce RTX 5060 Ti",
                                              2.61 * float(1 << 30))
        ladder = build_ladder({"prompt_tps": 200, "decode_tps": 100},
                              roofline=roofline)
        roof = ladder["roofline"]
        self.assertEqual(roof["bandwidth_basis"], "spec-sheet ceiling")
        self.assertEqual(roof["gpu"], "RTX 5060 Ti 16GB")
        # 448 GB/s decimal / 2.61 GiB per token
        self.assertAlmostEqual(roof["ceiling_tps"],
                               448e9 / (2.61 * float(1 << 30)), places=2)
        text = render_text(ladder)
        self.assertIn("roofline ceiling (estimate)", text)
        self.assertIn("(spec-sheet ceiling)", text)
        self.assertIn("of the ceiling", text)

    def test_measured_bandwidth_is_labeled_measured(self):
        ladder = build_ladder({"prompt_tps": 200, "decode_tps": 100},
                              roofline={"bandwidth_bytes_per_s": 410e9,
                                        "bytes_per_token": 2,
                                        "bandwidth_basis": "measured"})
        self.assertIn("(measured)", render_text(ladder))
        self.assertEqual(ladder["roofline"]["bandwidth_basis"], "measured")

    def test_draft_guard_verdict_renders_with_its_reason(self):
        from saint_observer.draft_policy import break_even_guard
        off = break_even_guard(0.2, 0.31, 1)
        self.assertEqual(off["drafting"], "off")
        ladder = build_ladder({"prompt_tps": 200, "decode_tps": 100},
                              draft_guard=off)
        self.assertEqual(ladder["draft_guard"]["drafting"], "off")
        text = render_text(ladder)
        self.assertIn("draft break-even guard (advice only)", text)
        self.assertIn("drafting off", text)
        self.assertIn("below the break-even", text)

    def test_draft_guard_on_verdict_renders(self):
        from saint_observer.draft_policy import break_even_guard
        on = break_even_guard(0.9, 0.31, 1)
        text = render_text(build_ladder({"prompt_tps": 200, "decode_tps": 100},
                                        draft_guard=on))
        self.assertIn("draft break-even guard (advice only): drafting on",
                      text)

    def test_no_guard_means_no_guard_line(self):
        ladder = build_ladder({"prompt_tps": 200, "decode_tps": 100})
        self.assertNotIn("draft_guard", ladder)
        self.assertNotIn("draft break-even guard", render_text(ladder))

    def test_bad_guard_is_rejected(self):
        with self.assertRaises(ValueError):
            build_ladder(draft_guard={"drafting": "maybe", "reason": "x"})
        with self.assertRaises(ValueError):
            build_ladder(draft_guard={"drafting": "on"})
        with self.assertRaises(ValueError):
            build_ladder(draft_guard="off")


class TestAdviceOnlySourceScan(unittest.TestCase):
    def test_the_ladder_modules_never_apply_start_or_delete_anything(self):
        from saint_observer import guardrails
        base = os.path.join(ROOT, "src", "saint_observer")
        for name in ("speed_ladder.py", "ladder_defaults.py"):
            with open(os.path.join(base, name), encoding="utf-8") as f:
                src = f.read()
            self.assertEqual(guardrails.python_delete_calls(src), [], name)
            for banned in ("subprocess", "os.system", "urllib", "socket"):
                self.assertNotIn(banned, src, name)


if __name__ == "__main__":
    unittest.main()


from saint_observer import hints


class TestLayTerms(unittest.TestCase):

    def test_every_row_has_complete_lay(self):
        ladder = build_ladder(
            laplace_current(), laplace_upgrades(), include_output_changing=True
        )
        for row in ladder["rows"]:
            lay = row["lay"]
            self.assertIsInstance(lay, dict)
            for field in ("what", "pros", "cons", "who"):
                self.assertIn(field, lay)
                self.assertGreaterEqual(len(lay[field]), hints.LAY_MIN_LEN)

    def test_render_text_contains_pros_and_cons(self):
        ladder = build_ladder(
            laplace_current(), laplace_upgrades(), include_output_changing=True
        )
        text = render_text(ladder)
        row_count = len(ladder["rows"])
        self.assertGreaterEqual(text.count("pros:"), row_count)
        self.assertGreaterEqual(text.count("cons:"), row_count)
        self.assertIn("what:", text)

    def test_technical_detail_is_optional_and_not_in_default_render(self):
        ladder = build_ladder(
            laplace_current(), laplace_upgrades(), include_output_changing=True
        )
        ladder["rows"][0]["lay"]["technical"] = "Example technical mechanism."

        default = render_text(ladder)
        self.assertNotIn("Example technical mechanism.", default)
        self.assertIn("pros:", default)
        self.assertIn("cons:", default)

        details = render_technical_text(ladder)
        self.assertIn("Example technical mechanism.", details)
        self.assertIn("why it helps:", default)
        missing = build_ladder(
            laplace_current(), laplace_upgrades(), include_output_changing=True
        )
        missing["rows"][0]["lay"].pop("technical", None)
        self.assertIn("technical detail is not written yet",
                      render_technical_text(missing))
        self.assertIn("Example technical mechanism.",
                      render_text(ladder, technical=True))

    def test_render_json_rows_have_lay(self):
        import json
        ladder = build_ladder(
            laplace_current(), laplace_upgrades(), include_output_changing=True
        )
        data = json.loads(render_json(ladder))
        for row in data["rows"]:
            lay = row["lay"]
            for field in ("what", "pros", "cons", "who"):
                self.assertIn(field, lay)
                self.assertGreater(len(lay[field]), 0)

    def test_hints_lay_problems_empty(self):
        self.assertEqual(hints.lay_problems(), [])

    def test_fallback_lay_for_unknown_upgrade(self):
        ladder = build_ladder(
            laplace_current(),
            [{"id": "made-up-upgrade-xyz", "title": "Made up", "factor_decode": (1.0, 1.1, 1.2)}],
            include_output_changing=True,
        )
        found = False
        for row in ladder["rows"]:
            if row.get("upgrade_id") == "made-up-upgrade-xyz":
                found = True
                lay = row["lay"]
                for field in ("what", "pros", "cons", "who"):
                    self.assertGreaterEqual(len(lay[field]), hints.LAY_MIN_LEN)
                self.assertIn("no plain-English entry", lay["what"])
        self.assertTrue(found)
