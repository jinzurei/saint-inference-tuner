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


if __name__ == "__main__":
    unittest.main()
