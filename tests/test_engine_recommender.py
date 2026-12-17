"""Tests for engine_recommender.recommend() with fake inputs only.

No GPU, no subprocess, no real detection: the machine, the model facts and
the detected engines are all plain dicts the caller supplies, so the module
never queries anything. Every assertion is about the advice data the
recommender returns; nothing here is executed by Saint.
"""
import os
import sys
import unittest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import engine_recommender, ladder_defaults


MACHINE = {
    "gpu": {"name": "NVIDIA GeForce RTX 5060 Ti", "vram_mib": 16311},
    "ram_mib": 64000,
}

MODEL_FACTS = {
    "format": "gguf",
    "file_name": "Qwen4-35B-A3B-Q4_K_M.gguf",
    "name": "Qwen4-35B-A3B",
    "architecture": "qwen4exp",
    "quant": "Q4_K_M",
    "file_size": 36007915136,
    "unique_expert_b": 19503513600,
    "looped": False,
}

VLLM_HINT = ("installs only ever via pip into a fresh venv in a fresh "
             "directory, and only with Jin's approval: python3 -m venv VENV "
             "&& VENV/bin/pip install vllm")

# Detected engines as a plain dict {engine name: detect() dict}, so no real
# detection (PATH / find_spec) ever runs.
DETECTED = {
    "llama.cpp": {"engine": "llama.cpp", "installed": True, "install_hint": None},
    "llama.cpp-crossover": {
        "engine": "llama.cpp-crossover", "installed": False,
        "install_hint": ("no install command: the crossover build is built "
                         "from source; see the user's existing build")},
    "qwengine": {"engine": "qwengine", "installed": False,
                 "install_hint": "installs only ever via pip into a fresh venv"},
    "basalt": {"engine": "basalt", "installed": False,
               "install_hint": "no verified install command"},
    "vllm": {"engine": "vllm", "installed": False, "install_hint": VLLM_HINT},
    "sglang": {"engine": "sglang", "installed": False,
               "install_hint": "installs only ever via pip into a fresh venv"},
}


def _recommend(**kw):
    kw.setdefault("machine", MACHINE)
    kw.setdefault("model", MODEL_FACTS)
    kw.setdefault("detected", DETECTED)
    return engine_recommender.recommend(**kw)


class TestQwengineUnsupported(unittest.TestCase):
    def test_qwengine_needs_24gb_or_more_and_is_marked_not_supported(self):
        result = _recommend()
        names = [x["engine"] for x in result["not_supported"]]
        self.assertIn("qwengine", names)
        entry = next(x for x in result["not_supported"] if x["engine"] == "qwengine")
        self.assertIn("24 GB", entry["reason"])
        # qwengine must not appear among the engine rows on a 16 GB card.
        row_names = [r["engine"] for r in result["engine_rows"]]
        self.assertNotIn("qwengine", row_names)


class TestInstallHintShownNotRun(unittest.TestCase):
    def test_not_installed_engine_shows_its_hint_as_text(self):
        result = _recommend()
        not_installed = {x["engine"]: x for x in result["not_installed"]}
        self.assertIn("vllm", not_installed)
        self.assertEqual(not_installed["vllm"]["install_hint"], VLLM_HINT)
        # The hint is advice text only: it appears in the rendered output and
        # nothing is executed (this module has no execution path at all).
        self.assertIn(VLLM_HINT, result["text"])
        self.assertIn("Saint never installs", result["advice"])


class TestEveryRowHasEstimateOrReason(unittest.TestCase):
    def test_engine_rows_have_a_number_or_no_estimate_with_reason(self):
        result = _recommend()
        self.assertTrue(result["engine_rows"])
        for row in result["engine_rows"]:
            has_number = isinstance(row.get("prompt_tps"), (int, float)) and \
                isinstance(row.get("decode_tps"), (int, float))
            self.assertTrue(has_number or row.get("no_estimate"),
                            "engine row %r has neither a numeric estimate nor "
                            "a no_estimate reason" % (row.get("engine"),))
            if row.get("no_estimate"):
                self.assertTrue(row["no_estimate"].strip())

    def test_ladder_rows_have_a_number_or_no_estimate_with_reason(self):
        result = _recommend(upgrades=ladder_defaults.laplace_upgrades(),
                            measured_current=ladder_defaults.laplace_current())
        self.assertTrue(result["ladder"]["rows"])
        for row in result["ladder"]["rows"]:
            num = lambda e: isinstance(e, dict) and isinstance(e.get("value"), (int, float))
            has_number = num(row.get("prompt_tps")) and num(row.get("decode_tps"))
            self.assertTrue(has_number or row.get("no_estimate"),
                            "ladder row %r has neither a numeric estimate nor "
                            "a no_estimate reason" % (row.get("name"),))
            if row.get("no_estimate"):
                self.assertTrue(row["no_estimate"].strip())


class TestLaplaceDefaultsAppear(unittest.TestCase):
    def test_laplace_rows_present_and_ngram_mod_is_the_default(self):
        result = _recommend(upgrades=ladder_defaults.laplace_upgrades(),
                            measured_current=ladder_defaults.laplace_current())
        names = [r.get("name") for r in result["ladder"]["rows"]]
        upgrade_ids = [r.get("upgrade_id") for r in result["ladder"]["rows"]]
        # The ngram-mod upgrade row appears in the ladder.
        self.assertIn("ngram-mod", upgrade_ids)
        self.assertTrue(any("ngram-mod" in (n or "") for n in names))
        # The advice names ngram-mod as the default output-safe spec candidate.
        self.assertIn(ladder_defaults.DEFAULT_SPEC, result["advice"])
        self.assertEqual(ladder_defaults.DEFAULT_SPEC, "ngram-mod")
        # The default row is not hidden as a changes-output row.
        ngram_row = next(r for r in result["ladder"]["rows"]
                         if r.get("upgrade_id") == "ngram-mod")
        self.assertFalse(ngram_row["changes_output"])


class TestRenderTextRuns(unittest.TestCase):
    def test_render_text_returns_a_string_without_error(self):
        result = _recommend(upgrades=ladder_defaults.laplace_upgrades(),
                            measured_current=ladder_defaults.laplace_current())
        text = engine_recommender.render_text(result)
        self.assertIsInstance(text, str)
        self.assertIn("machine:", text)
        # The rendered text carries the ladder and the advice.
        self.assertIn("ngram-mod", text)


class TestAdviceOnly(unittest.TestCase):
    def test_result_says_advice_only(self):
        result = _recommend()
        self.assertTrue(result["advice"].startswith("advice only"))
        self.assertIn("never installs", result["advice"])
        self.assertIn("starts", result["advice"])
        self.assertIn("switches", result["advice"])

    def test_module_has_no_execution_or_delete_primitives(self):
        # The recommendation is data and text only; the module source carries
        # no way to apply a change, start a process, or delete a file.
        from saint_observer import guardrails
        base = os.path.join(SRC, "saint_observer")
        for name in ("engine_recommender.py", "speed_ladder.py",
                     "ladder_defaults.py"):
            with open(os.path.join(base, name), encoding="utf-8") as f:
                src = f.read()
            self.assertEqual(guardrails.python_delete_calls(src), [], name)
            for banned in ("subprocess", "os.system", "urllib", "socket"):
                self.assertNotIn(banned, src, name)


class TestRooflineAndDraftGuardInCliText(unittest.TestCase):
    """The CLI output path that prints the ladder (recommend() -> text) must
    carry the roofline ceiling with its basis label and fraction, and the
    draft break-even guard verdict."""

    GIB = float(1 << 30)

    def test_roofline_line_appears_with_spec_sheet_label_and_fraction(self):
        result = _recommend(measured_current=ladder_defaults.laplace_current(),
                            bytes_per_token=2.61 * self.GIB)
        roof = result["ladder"]["roofline"]
        self.assertEqual(roof["bandwidth_basis"], "spec-sheet ceiling")
        self.assertEqual(roof["gpu"], "RTX 5060 Ti 16GB")
        self.assertAlmostEqual(roof["ceiling_tps"], 448e9 / (2.61 * self.GIB),
                               places=2)
        self.assertAlmostEqual(roof["current_fraction_of_ceiling"],
                               33.7 / roof["ceiling_tps"], places=4)
        text = result["text"]
        self.assertIn("roofline ceiling (estimate)", text)
        self.assertIn("(spec-sheet ceiling)", text)
        self.assertIn("of the ceiling", text)

    def test_no_bytes_per_token_means_no_roofline_line(self):
        result = _recommend(measured_current=ladder_defaults.laplace_current())
        self.assertNotIn("roofline", result["ladder"])
        self.assertNotIn("roofline ceiling", result["text"])

    def test_measured_bandwidth_is_labeled_measured(self):
        result = _recommend(bytes_per_token=2.61 * self.GIB,
                            measured_bandwidth_bytes_per_s=410e9)
        roof = result["ladder"]["roofline"]
        self.assertEqual(roof["bandwidth_basis"], "measured")
        self.assertEqual(roof["bandwidth_bytes_per_s"], 410e9)
        self.assertIn("(measured)", result["text"])

    def test_draft_guard_verdict_appears_in_the_text(self):
        from saint_observer.draft_policy import break_even_guard
        guard = break_even_guard(0.2, 0.31, 1)
        result = _recommend(draft_guard=guard)
        self.assertEqual(result["ladder"]["draft_guard"]["drafting"], "off")
        self.assertIn("draft break-even guard (advice only)", result["text"])
        self.assertIn("drafting off", result["text"])

    def test_no_draft_guard_means_no_guard_line(self):
        result = _recommend()
        self.assertNotIn("draft_guard", result["ladder"])
        self.assertNotIn("draft break-even guard", result["text"])


class TestFlatMachine(unittest.TestCase):
    def test_flat_dict_and_profile_fingerprint_forms(self):
        flat = engine_recommender._flat_machine(
            {"gpu_name": "G", "vram_mb": 16384, "ram_mb": 65536})
        self.assertEqual(flat, {"gpu_name": "G", "vram_mb": 16384,
                                "ram_mb": 65536})
        fp = engine_recommender._flat_machine(
            {"gpu": {"name": "G", "vram_mib": 16311}, "ram_mib": 64000})
        self.assertEqual(fp["gpu_name"], "G")
        self.assertEqual(fp["vram_mb"], 16311)
        self.assertEqual(fp["ram_mb"], 64000)

    def test_non_dict_machine_is_rejected(self):
        with self.assertRaises(ValueError):
            engine_recommender._flat_machine(["not", "a", "dict"])
        with self.assertRaises(ValueError):
            _recommend(machine=None)

    def test_model_must_be_a_dict(self):
        with self.assertRaises(ValueError):
            _recommend(model="Qwen4-35B-A3B-Q4_K_M.gguf")


class TestModelFactsFromGguf(unittest.TestCase):
    def test_injected_readers_supply_all_facts(self):
        def fake_parse(path):
            return {"metadata": {"general.basename": "Inkling-2-Mini",
                                 "general.architecture": "inkling_loop",
                                 "general.file_type": 19},
                    "file_size": 1234}

        def fake_unique(path):
            return {"total": 1000, "expert": 400}

        facts = engine_recommender.model_facts_from_gguf(
            "/models/x.gguf", parse=fake_parse, unique=fake_unique)
        self.assertEqual(facts["file_name"], "x.gguf")
        self.assertEqual(facts["name"], "Inkling-2-Mini")
        self.assertEqual(facts["architecture"], "inkling_loop")
        self.assertEqual(facts["file_size"], 1234)
        self.assertEqual(facts["unique_total_b"], 1000)
        self.assertEqual(facts["unique_expert_b"], 400)
        self.assertTrue(facts["looped"])  # _loop architecture


class TestPriors(unittest.TestCase):
    def test_prior_row_carries_basis_and_source(self):
        priors = {"vllm": {"prompt_tps": 200, "decode_tps": 45,
                           "basis": "published number",
                           "source": "example.org/bench"}}
        result = _recommend(priors=priors)
        row = next(r for r in result["engine_rows"] if r["engine"] == "vllm")
        self.assertEqual(row["basis"], "published number")
        self.assertEqual(row["decode_tps"], 45)
        self.assertIn("example.org/bench", row["note"])
        # the ladder row for that engine is shown as an estimate
        lrow = next(r for r in result["ladder"]["rows"]
                    if r.get("engine") == "vllm")
        self.assertEqual(lrow["shown_as"], "estimate")

    def test_prior_with_a_bad_basis_is_rejected(self):
        priors = {"vllm": {"prompt_tps": 200, "decode_tps": 45,
                           "basis": "guess"}}
        with self.assertRaises(ValueError):
            _recommend(priors=priors)


class TestMeasuredCurrent(unittest.TestCase):
    def test_current_engine_row_is_the_only_measured_row(self):
        measured = {"prompt_tps": 331.0, "decode_tps": 33.7}
        result = _recommend(measured_current=measured)
        cur = next(r for r in result["engine_rows"]
                   if r["engine"] == "llama.cpp")
        self.assertEqual(cur["basis"], "measured on this machine")
        self.assertEqual(cur["decode_tps"], 33.7)
        for r in result["engine_rows"]:
            if r["engine"] != "llama.cpp":
                self.assertNotEqual(r.get("basis"), "measured on this machine")
        crow = result["ladder"]["rows"][0]
        self.assertEqual(crow["kind"], "current")
        self.assertEqual(crow["shown_as"], "measured")


class TestAdviceOnlyChoice(unittest.TestCase):
    def test_unknown_os_withholds_choice(self):
        result = _recommend(os_sensor={"os": "unknown", "features": {}})
        self.assertEqual(result["choice"]["status"], "withheld")
        self.assertIsNone(result["choice"]["engine"])
        self.assertIn("could not confirm support", result["choice"]["reason"])

    def test_without_comparative_records_choice_is_keep_current(self):
        result = _recommend(os_sensor={"os": "linux", "features": {}})
        self.assertEqual(result["choice"]["engine"], "llama.cpp")
        self.assertEqual(result["choice"]["status"], "keep current")
        self.assertTrue(result["choice"]["advice_only"])

    def test_measured_compatible_engine_can_win_without_combining_components(self):
        detected = dict(DETECTED)
        detected["llama.cpp-crossover"] = {
            "engine": "llama.cpp-crossover", "installed": True,
            "install_hint": None}
        from saint_observer import ladder_defaults
        result = _recommend(
            detected=detected,
            measured_current=ladder_defaults.laplace_current(),
            upgrades=ladder_defaults.laplace_upgrades(),
            os_sensor={"os": "linux",
                       "features": {"cuda_server_engines": True}})
        self.assertEqual(result["choice"]["engine"], "llama.cpp-crossover")
        self.assertEqual(result["choice"]["status"], "measured candidate")
        self.assertEqual(result["choice"]["basis"], "measured on this machine")
        current_row = result["ladder"]["rows"][0]
        upgrade_row = next(row for row in result["ladder"]["rows"]
                           if row.get("upgrade_id") == "expert-cache-3gib")
        engine_row = next(row for row in result["ladder"]["rows"]
                          if row.get("engine") == "llama.cpp-crossover")
        self.assertEqual(current_row["shown_as"], "measured")
        self.assertEqual(upgrade_row["decode_tps"]["value"], 39.1)
        self.assertEqual(upgrade_row["shown_as"], "measured")
        self.assertEqual(engine_row["decode_tps"]["value"], 39.1)
        self.assertEqual(engine_row["shown_as"], "measured")
        stacked = next(row for row in result["ladder"]["rows"]
                       if row["kind"] == "stacked")
        self.assertIsNotNone(stacked["no_estimate"])


class TestTimingPlan(unittest.TestCase):
    def test_plan_covers_installed_supported_unmeasured_engines_only(self):
        det = dict(DETECTED)
        det["llama.cpp-crossover"] = {"engine": "llama.cpp-crossover",
                                      "installed": True, "install_hint": None}
        result = _recommend(detected=det,
                            measured_current={"prompt_tps": 331.0,
                                              "decode_tps": 33.7})
        names = [c["engine"] for c in result["timing_plan"]]
        self.assertEqual(names, ["llama.cpp-crossover"])
        plan = result["timing_plan"][0]
        self.assertIsInstance(plan["launch_config"], list)
        step_text = " ".join(plan["steps"])
        self.assertIn("Saint never starts it", step_text)
        self.assertIn("A/B speed check", step_text)
        self.assertIn("identity check", step_text)

    def test_plan_is_none_when_disabled_or_nothing_to_time(self):
        result = _recommend(include_timing_plan=False)
        self.assertIsNone(result["timing_plan"])


class TestQwengineChangesOutput(unittest.TestCase):
    def test_qwengine_on_a_24gb_card_is_a_changes_output_row(self):
        big = {"gpu": {"name": "RTX 5090", "vram_mib": 32607},
               "ram_mib": 131072}
        result = _recommend(machine=big)
        row = next(r for r in result["engine_rows"] if r["engine"] == "qwengine")
        self.assertEqual(row["support"], "yes")
        self.assertTrue(row["changes_output"])
        self.assertEqual(row["memory_fit"]["verdict"], "unknown")
        self.assertIn("NVFP4", row["memory_fit"]["detail"])
        self.assertTrue(row["no_estimate"])  # not measured, no prior supplied
        self.assertFalse(any(r.get("engine") == "qwengine"
                             for r in result["ladder"]["rows"]))
        included = _recommend(machine=big, include_output_changing=True)
        lrow = next(r for r in included["ladder"]["rows"]
                    if r.get("engine") == "qwengine")
        self.assertTrue(lrow["changes_output"])
        self.assertIn("changes output",
                      engine_recommender.render_text(included))


class TestUnknownSupportStaysARow(unittest.TestCase):
    def test_unknown_verdict_keeps_the_engine_in_the_rows(self):
        result = _recommend()
        vllm = next(r for r in result["engine_rows"] if r["engine"] == "vllm")
        self.assertEqual(vllm["support"], "unknown")  # GGUF support unknown
        # sglang and basalt say no to GGUF, so they land in not_supported
        names = [x["engine"] for x in result["not_supported"]]
        self.assertIn("sglang", names)
        self.assertIn("basalt", names)
        entry = next(x for x in result["not_supported"]
                     if x["engine"] == "basalt")
        self.assertIn(".basalt", entry["reason"])


class TestRenderTextSections(unittest.TestCase):
    def test_render_lists_not_supported_not_installed_and_the_plan(self):
        det = dict(DETECTED)
        det["llama.cpp-crossover"] = {"engine": "llama.cpp-crossover",
                                      "installed": True, "install_hint": None}
        result = _recommend(detected=det)
        text = result["text"]
        self.assertIn("advice only", text)
        self.assertIn("not supported here:", text)
        self.assertIn("not installed", text)
        self.assertIn("timing plan", text)
        self.assertIn("llama.cpp-crossover", text)


if __name__ == "__main__":
    unittest.main()


from saint_observer import hints


class TestStackableUpgradesInRecommender(unittest.TestCase):
    """P17: the upgrade stacker's combinations in the recommender, text and JSON."""

    def test_every_engine_row_has_a_stackable_entry(self):
        result = _recommend()
        names = [c["engine"] for c in result["stackable_upgrades"]]
        self.assertEqual(names, [r["engine"] for r in result["engine_rows"]])

    def test_text_lists_stacks_and_method_lay_terms(self):
        text = _recommend()["text"]
        self.assertIn("stackable upgrades per engine", text)
        self.assertIn("output-neutral stack:", text)
        self.assertIn("method thinking_budget:", text)

    def test_json_round_trip_of_stackable_upgrades(self):
        import json
        loaded = json.loads(json.dumps(_recommend()["stackable_upgrades"]))
        for c in loaded:
            self.assertIn("full_stack", c)
            self.assertIn("neutral_stack", c)
            self.assertIn("left_out", c)


class TestLayTermsInRecommender(unittest.TestCase):

    def test_engine_rows_have_lay(self):
        result = _recommend()
        for row in result["engine_rows"]:
            lay = row["lay"]
            self.assertIsInstance(lay, dict)
            self.assertGreaterEqual(len(lay["what"]), hints.LAY_MIN_LEN)
            self.assertGreaterEqual(len(lay["pros"]), hints.LAY_MIN_LEN)
            self.assertGreaterEqual(len(lay["cons"]), hints.LAY_MIN_LEN)
            self.assertGreaterEqual(len(lay["who"]), hints.LAY_MIN_LEN)

    def test_text_contains_pros_and_cons(self):
        result = _recommend()
        self.assertIn("pros:", result["text"])
        self.assertIn("cons:", result["text"])

    def test_engine_rows_json_round_trip(self):
        import json
        result = _recommend()
        raw = json.dumps(result["engine_rows"])
        loaded = json.loads(raw)
        self.assertEqual(len(loaded), len(result["engine_rows"]))
        for row in loaded:
            self.assertIn("lay", row)
            lay = row["lay"]
            self.assertIsInstance(lay, dict)
            self.assertGreaterEqual(len(lay["what"]), hints.LAY_MIN_LEN)
            self.assertGreaterEqual(len(lay["pros"]), hints.LAY_MIN_LEN)
            self.assertGreaterEqual(len(lay["cons"]), hints.LAY_MIN_LEN)
            self.assertGreaterEqual(len(lay["who"]), hints.LAY_MIN_LEN)

    def test_ladder_rows_have_lay(self):
        result = _recommend()
        for row in result["ladder"]["rows"]:
            lay = row["lay"]
            self.assertIsInstance(lay, dict)
            self.assertGreaterEqual(len(lay["what"]), hints.LAY_MIN_LEN)
            self.assertGreaterEqual(len(lay["pros"]), hints.LAY_MIN_LEN)
            self.assertGreaterEqual(len(lay["cons"]), hints.LAY_MIN_LEN)
            self.assertGreaterEqual(len(lay["who"]), hints.LAY_MIN_LEN)
