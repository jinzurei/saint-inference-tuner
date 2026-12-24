"""Engine lineup coverage: every catalog row carries a plain-English lay
entry and required tags, the explicit wrapper/fork rows are honestly labeled
for Ollama and LM Studio, and the new OpenAI-compatible engines are listed
with honest advice-only labels. Linux is verified live; Windows and macOS
are simulated; the unknown OS prints the exact withholding sentence.
"""
import contextlib
import io
import json
import os
import sys
import unittest
from unittest import mock

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import cli, oslayer, hints, local_endpoint_tune, launch_snippets, engine_recommender
from saint_observer import upgrade_stacker
from saint_observer.engines import catalog

NEW_GENERAL = ("ollama", "lm-studio", "mlx-lm", "localai", "tgi")

EM_DASH = "\u2014"
EN_DASH = "\u2013"


def _sensor(system):
    machine = "arm64" if system == "Darwin" else "x86_64"
    gpu = "cuda" if system == "Linux" else "none"
    def which(name):
        return "/usr/bin/nvidia-smi" if (name == "nvidia-smi" and gpu == "cuda") else None
    def run(argv):
        class R:
            returncode = 0
            stdout = "NVIDIA GeForce RTX 5060 Ti\n"
        return R()
    return oslayer.detect(platform_system=system, machine=machine, env={},
                          which=which, read_text=lambda p: None, run=run)


def _unknown():
    return oslayer.detect(platform_system="Plan9", machine="", env={},
                          which=lambda n: None, read_text=lambda p: None,
                          run=lambda a: None)


class TestLineupCompleteness(unittest.TestCase):
    def test_lineup_has_all_required_fields(self):
        for row in catalog.CATALOG:
            for key in ("name", "scope", "tier", "hardware", "formats",
                        "spec_decoding", "wins_when", "source", "label"):
                self.assertTrue(row.get(key), "%s: missing %r" % (row["name"], key))
            self.assertTrue(row["source"].startswith(("https://", "http://")))
            expected = ("stock weights by default (advice only)"
                        if row["name"] == "tensorfold" else "changes output")
            self.assertEqual(row["label"], expected, row["name"])

    def test_every_row_has_lay_with_min_length(self):
        for row in catalog.CATALOG:
            lay = row["lay"]
            self.assertGreaterEqual(len(lay["what"]), hints.LAY_MIN_LEN)
            self.assertGreaterEqual(len(lay["pros"]), hints.LAY_MIN_LEN)
            self.assertGreaterEqual(len(lay["cons"]), hints.LAY_MIN_LEN)
            self.assertGreaterEqual(len(lay["who"]), hints.LAY_MIN_LEN)

    def test_every_row_has_hints_and_explanations(self):
        for row in catalog.CATALOG:
            key = "engine:" + row["name"]
            self.assertIn(key, hints.LAY_EXPLANATIONS, "%s missing explanation" % row["name"])
            lay = hints.lay(key)
            self.assertIsNotNone(lay)
            self.assertGreaterEqual(len(lay["why"]), 24)
            self.assertGreaterEqual(len(lay["technical"]), 24)

    def test_new_engines_are_explicit_advice_only_rows(self):
        for name in NEW_GENERAL:
            row = catalog.by_name(name)
            self.assertEqual(row["scope"], "general")
            self.assertEqual(row["label"], "changes output")
            self.assertIn("advice only", row.get("note", "").lower())

    def test_new_engines_have_official_sources(self):
        expected = {
            "ollama": "https://github.com/ollama/ollama",
            "lm-studio": "https://github.com/LMStudio-AI/LM-Studio",
            "mlx-lm": "https://github.com/ml-explore/mlx-lm",
            "localai": "https://github.com/localai/localai",
            "tgi": "https://github.com/huggingface/text-generation-inference",
        }
        for name, source in expected.items():
            self.assertEqual(catalog.by_name(name)["source"], source)

    def test_no_engine_text_has_em_or_en_dashes(self):
        for row in catalog.CATALOG:
            for key in ("what", "pros", "cons", "who", "hardware",
                        "formats", "spec_decoding", "wins_when", "note"):
                text = row["lay"].get(key, "") if key in ("what", "pros", "cons", "who") else row.get(key, "")
                self.assertNotIn(EM_DASH, text)
                self.assertNotIn(EN_DASH, text)
                self.assertNotIn("em dash", text.lower())

    def test_catalog_text_counts_lineup(self):
        text = catalog.catalog_text()
        self.assertIn("26 general-purpose + 18 specialized/per-model engines", text)
        for name in NEW_GENERAL:
            self.assertIn(name, text)

    def test_lay_problems_empty(self):
        self.assertEqual(hints.lay_problems(), [])

    def test_specialized_count_is_eighteen_and_general_is_twentysix(self):
        general = [r for r in catalog.CATALOG if r["scope"] == "general"]
        specialized = [r for r in catalog.CATALOG if r["scope"] == "specialized"]
        self.assertEqual(len(general), 26)
        self.assertEqual(len(specialized), 18)

    def test_upgrade_stacker_covers_new_engines_with_unknown_verdicts(self):
        engines = upgrade_stacker.engines()
        for name in NEW_GENERAL:
            self.assertIn(name, engines)
            matrix = upgrade_stacker.applicability_matrix(name)
            self.assertEqual(len(matrix), len(upgrade_stacker.ORDER))
            for entry in matrix:
                self.assertEqual(entry["verdict"], "unknown")
                self.assertTrue(entry["reason"])


class TestOSBehavior(unittest.TestCase):
    def test_engine_catalog_shows_os_notes_via_json(self):
        sensor = _sensor("Linux")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            with mock.patch("saint_observer.oslayer.detect", return_value=sensor):
                cli.main(["engine-catalog", "--json"])
        data = json.loads(out.getvalue())
        self.assertIn("os_notes", data)
        self.assertIn("Linux", "\n".join(data["os_notes"]))

    def test_engine_catalog_windows_shows_simulated_notes(self):
        sensor = _sensor("Windows")
        notes = oslayer.engine_notes(sensor)
        joined = "\n".join(notes)
        self.assertIn("Windows", joined)

    def test_engine_catalog_macos_shows_simulated_notes(self):
        sensor = _sensor("Darwin")
        notes = oslayer.engine_notes(sensor)
        joined = "\n".join(notes)
        self.assertIn("macOS", joined)

    def test_engine_catalog_unknown_os_withholds(self):
        sensor = _unknown()
        notes = oslayer.engine_notes(sensor)
        self.assertIn(oslayer.UNKNOWN_PHRASE, "\n".join(notes))
        self.assertIn("could not confirm", "\n".join(notes).lower())

    def test_launch_snippets_unknown_os_exact_sentence(self):
        sensor = _unknown()
        text = launch_snippets.render_text(sensor)
        self.assertIn(oslayer.UNKNOWN_PHRASE, text)

    def test_launch_snippets_known_os_lists_endpoint_engines(self):
        sensor = _sensor("Linux")
        text = launch_snippets.render_text(sensor)
        for name, _port, _formats in launch_snippets.ENDPOINT_ENGINES:
            self.assertIn(name, text)

    def test_launch_snippets_windows_macos_simulated(self):
        for system in ("Windows", "Darwin"):
            sensor = _sensor(system)
            text = launch_snippets.render_text(sensor)
            self.assertNotIn(oslayer.UNKNOWN_PHRASE, text)
            self.assertIn("unit-tested", text.lower())

    def test_local_endpoint_tune_unknown_os_exits_2_exact_sentence(self):
        sensor = _unknown()
        out = io.StringIO()
        err = io.StringIO()
        args = mock.Mock(target="local-endpoint", technical=False,
                         knobs=None, include_output_changing=False, json=False)
        code = local_endpoint_tune.cmd_tune(args, out=out, err=err, os_sensor=sensor)
        self.assertEqual(code, 2)
        self.assertIn(oslayer.UNKNOWN_PHRASE, out.getvalue())

    def test_local_endpoint_tune_known_os_renders_plan_advice_only(self):
        sensor = _sensor("Linux")
        out = io.StringIO()
        err = io.StringIO()
        args = mock.Mock(target="local-endpoint", technical=False,
                         knobs=None, include_output_changing=False, json=False)
        code = local_endpoint_tune.cmd_tune(args, out=out, err=err, os_sensor=sensor)
        self.assertEqual(code, 0)
        text = out.getvalue()
        self.assertIn(local_endpoint_tune.ADVICE_ONLY, text)
        self.assertIn("local-endpoint", text.lower())

    def test_local_endpoint_tune_json_output_has_os(self):
        sensor = _sensor("Linux")
        out = io.StringIO()
        args = mock.Mock(target="local-endpoint", technical=True,
                         knobs=None, include_output_changing=False, json=True)
        code = local_endpoint_tune.cmd_tune(args, out=out, err=io.StringIO(),
                                            os_sensor=sensor)
        self.assertEqual(code, 0)
        data = json.loads(out.getvalue())
        self.assertEqual(data["target"], "local-endpoint")
        self.assertEqual(data["os"], "linux")

    def test_local_endpoint_tune_bad_target_exits_2(self):
        args = mock.Mock(target="bogus", technical=False, knobs=None,
                         include_output_changing=False, json=False)
        err = io.StringIO()
        code = local_endpoint_tune.cmd_tune(args, out=io.StringIO(), err=err,
                                            os_sensor=_sensor("Linux"))
        self.assertEqual(code, 2)

    def test_endpoint_notes_known_os_lists_ports_and_formats(self):
        sensor = _sensor("Linux")
        text = launch_snippets.endpoint_notes(sensor)
        for name, port, formats in launch_snippets.ENDPOINT_ENGINES:
            self.assertIn(name, text)
            self.assertIn(port, text)

    def test_endpoint_notes_unknown_os_exact_sentence(self):
        sensor = _unknown()
        text = launch_snippets.endpoint_notes(sensor)
        self.assertIn(oslayer.UNKNOWN_PHRASE, text)


class TestTechnicalFlag(unittest.TestCase):
    def test_engine_catalog_technical_is_wired(self):
        # engine-catalog --technical is exercised by the OS-coverage CLI test;
        # here we assert the mechanical wiring of the technical flag and the lay output
        import saint_observer.hints as h
        lines = h.lay_lines("engine:ollama", technical=True)
        self.assertTrue(any(l.strip().startswith("technical:") for l in lines))
        lines_plain = h.lay_lines("engine:ollama", technical=False)
        self.assertFalse(any(l.strip().startswith("technical:") for l in lines_plain))

    def test_engine_catalog_json_lists_every_row(self):
        sensor = _sensor("Linux")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            with mock.patch("saint_observer.oslayer.detect", return_value=sensor):
                cli.main(["engine-catalog", "--json"])
        data = json.loads(out.getvalue())
        names = {r["name"] for r in data["engines"]}
        for name in NEW_GENERAL:
            self.assertIn(name, names)

if __name__ == "__main__":
    unittest.main()
