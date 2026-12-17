"""End-to-end tests for the advice-only engine recommender command."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "src")
sys.path.insert(0, SRC)

from saint_observer import cli, ladder_defaults, oslayer


MODEL = {
    "format": "gguf",
    "file_name": "Qwen4-35B-A3B-Q4_K_M.gguf",
    "architecture": "qwen4exp",
    "quant": "Q4_K_M",
    "file_size": 1024,
    "looped": False,
}
HARDWARE = {
    "gpu_name": "Example GPU",
    "vram_total_mib": 16384,
    "ram_total_mib": 32768,
    "compute_cap": None,
    "gpu_arch": None,
    "pcie_gen": None,
    "pcie_width": None,
}


def _sensor(system="Linux"):
    gpu = "cuda" if system == "Linux" else "none"
    return oslayer.detect(
        platform_system=system, machine="x86_64", env={},
        which=lambda name: "/usr/bin/nvidia-smi"
        if name == "nvidia-smi" and gpu == "cuda" else None,
        read_text=lambda _path: None,
        run=lambda _argv: type("Result", (), {
            "returncode": 0, "stdout": "Example GPU\n"})())


class EngineRecommenderCliTests(unittest.TestCase):
    def run_recommender(self, *args, sensor=None, facts=MODEL):
        output = io.StringIO()
        errors = io.StringIO()
        detected = [
            {"engine": name, "installed": False, "install_hint": None}
            for name in ("llama.cpp", "llama.cpp-crossover", "qwengine",
                         "basalt", "vllm", "sglang")
        ]
        with mock.patch("saint_observer.oslayer.detect",
                        return_value=sensor or _sensor()), \
                mock.patch("saint_observer.find_models.detect_hardware",
                           return_value=HARDWARE), \
                mock.patch("saint_observer.engine_recommender."
                           "model_facts_from_gguf", return_value=facts), \
                mock.patch("saint_observer.engines.detect_all",
                           return_value=detected), \
                contextlib.redirect_stdout(output), \
                contextlib.redirect_stderr(errors):
            code = cli.main(["engine-recommender", "model.gguf", *args])
        return code, output.getvalue(), errors.getvalue()

    def test_default_command_shows_lay_reason_pros_cons_and_os_differences(self):
        code, text, errors = self.run_recommender()
        self.assertEqual((code, errors), (0, ""))
        self.assertIn("speed ladder:", text)
        self.assertIn("why it helps:", text)
        self.assertIn("pros:", text)
        self.assertIn("cons:", text)
        self.assertIn("without timing data", text)
        self.assertNotIn("It is real and measured on this machine", text)
        self.assertNotIn("technical detail:", text)
        self.assertIn("Saint detected Linux.", text)
        for os_name in ("Linux:", "Windows:", "macOS:"):
            self.assertIn(os_name, text)
        self.assertIn("advice only", text)
        self.assertIn("advice-only engine choice: llama.cpp", text)

    def test_technical_option_reveals_detail_without_inventing_speeds(self):
        code, text, errors = self.run_recommender("--technical")
        self.assertEqual((code, errors), (0, ""))
        self.assertIn("technical detail:", text)
        self.assertIn("no estimate", text.lower())
        self.assertNotIn("estimate: 0.0", text.lower())

    def test_json_is_structured_and_does_not_claim_unmeasured_speed(self):
        code, text, errors = self.run_recommender("--json")
        self.assertEqual((code, errors), (0, ""))
        result = json.loads(text)
        self.assertEqual(result["model"]["file_name"], MODEL["file_name"])
        self.assertIn("speed ladder:", result["text"])
        for row in result["engine_rows"] + result["ladder"]["rows"]:
            lay = row["lay"]
            for field in ("why", "pros", "cons"):
                self.assertTrue(lay.get(field), "%s missing %s"
                                % (row.get("engine") or row["name"], field))
        for row in result["engine_rows"]:
            self.assertNotIn("prompt_tps", row)
            self.assertNotIn("decode_tps", row)
            self.assertTrue(row["no_estimate"])

    def test_recorded_results_fill_current_upgrade_and_engine_rows_separately(self):
        test_root = tempfile.mkdtemp(
            prefix="saint-engine-records-", dir=os.environ["TMPDIR"])
        path = os.path.join(test_root, "recorded-results.json")
        records = {
            "measured_current": ladder_defaults.laplace_current(),
            "upgrades": ladder_defaults.laplace_upgrades(),
        }
        with open(path, "x", encoding="utf-8") as f:
            json.dump(records, f)
        print("PERSISTENT_ENGINE_RESULTS_TEST_PATH=" + path)
        code, text, errors = self.run_recommender(
            "--recorded-results", path, "--json")
        self.assertEqual((code, errors), (0, ""))
        result = json.loads(text)
        ladder_rows = result["ladder"]["rows"]
        self.assertEqual(ladder_rows[0]["shown_as"], "measured")
        upgrade = next(row for row in ladder_rows
                       if row.get("upgrade_id") == "expert-cache-3gib")
        engine = next(row for row in ladder_rows
                      if row.get("engine") == "llama.cpp-crossover")
        stacked = next(row for row in ladder_rows
                       if row["kind"] == "stacked")
        self.assertEqual(upgrade["decode_tps"]["value"], 39.1)
        self.assertEqual(upgrade["shown_as"], "measured")
        self.assertEqual(engine["decode_tps"]["value"], 39.1)
        self.assertEqual(engine["shown_as"], "measured")
        self.assertEqual(stacked["shown_as"], "no estimate possible")
        self.assertIn("never multiplied", stacked["no_estimate"])

    def test_recorded_stacked_run_is_shown_with_measurement_and_technical_json(self):
        test_root = tempfile.mkdtemp(
            prefix="saint-engine-stacked-", dir=os.environ["TMPDIR"])
        path = os.path.join(test_root, "recorded-results.json")
        upgrades = ladder_defaults.laplace_upgrades()
        records = {
            "upgrades": upgrades,
            "stacked": {
                "upgrade_ids": ["ngram-mod", "mtp-drafting"],
                "prompt_tps": 355.0,
                "decode_tps": 41.2,
                "basis": "measured on this machine",
            },
        }
        with open(path, "x", encoding="utf-8") as f:
            json.dump(records, f)
        print("PERSISTENT_ENGINE_STACKED_TEST_PATH=" + path)
        code, text, errors = self.run_recommender(
            "--recorded-results", path, "--include-output-changing",
            "--technical", "--json")
        self.assertEqual((code, errors), (0, ""))
        result = json.loads(text)
        row = next(row for row in result["ladder"]["rows"]
                   if row["kind"] == "stacked")
        self.assertEqual(row["decode_tps"]["value"], 41.2)
        self.assertEqual(row["basis"], "measured on this machine")
        self.assertEqual(row["shown_as"], "measured")
        self.assertTrue(row["changes_output"])
        self.assertEqual(row["upgrade_ids"], ["ngram-mod", "mtp-drafting"])
        self.assertEqual(row["memory_fit"]["verdict"], "yes")
        self.assertIn("never multiplies", row["lay"]["technical"])
        self.assertIn(
            "upgrades in stack: ngram-mod drafting [ngram-mod], "
            "greedy MTP drafting [mtp-drafting]", result["text"])
        self.assertIn("why", row["lay"])
        self.assertIn("pros", row["lay"])
        self.assertIn("cons", row["lay"])
        code, plain, errors = self.run_recommender(
            "--recorded-results", path, "--include-output-changing",
            "--technical")
        self.assertEqual((code, errors), (0, ""))
        self.assertIn("technical detail: Prompt and decode values come "
                      "directly from the recorded combination", plain)

    def test_external_stacked_measurement_is_not_labeled_measured_here(self):
        test_root = tempfile.mkdtemp(
            prefix="saint-engine-stacked-basis-", dir=os.environ["TMPDIR"])
        path = os.path.join(test_root, "recorded-results.json")
        records = {
            "upgrades": ladder_defaults.laplace_upgrades(),
            "stacked": {
                "upgrade_ids": ["ngram-mod", "expert-cache-3gib"],
                "prompt_tps": 355.0,
                "decode_tps": 41.2,
                "basis": "published number",
            },
        }
        with open(path, "x", encoding="utf-8") as f:
            json.dump(records, f)
        print("PERSISTENT_ENGINE_STACKED_BASIS_TEST_PATH=" + path)
        code, text, errors = self.run_recommender(
            "--recorded-results", path, "--json")
        self.assertEqual((code, errors), (0, ""))
        row = next(row for row in json.loads(text)["ladder"]["rows"]
                   if row["kind"] == "stacked")
        self.assertEqual(row["basis"], "published number")
        self.assertEqual(row["shown_as"], "estimate")

    def test_unknown_os_withholds_gated_adapters_and_prints_exact_warning(self):
        unknown = _sensor("Plan9")
        code, text, errors = self.run_recommender(sensor=unknown)
        self.assertEqual((code, errors), (0, ""))
        self.assertIn(oslayer.UNKNOWN_PHRASE, text)
        self.assertIn(
            "Saint could not confirm support on this machine, so it will not recommend this.",
            text)
        self.assertIn("Linux:", text)
        self.assertIn("Windows:", text)
        self.assertIn("macOS:", text)
        self.assertNotIn("  vllm |", text)
        self.assertNotIn("  sglang |", text)
        self.assertIn("not supported here:", text)
        self.assertIn("llama.cpp", text)
        result = json.loads(self.run_recommender("--json", sensor=unknown)[1])
        self.assertIsNone(result["choice"]["engine"])
        self.assertEqual(result["choice"]["status"], "withheld")

    def test_bad_model_reports_error_and_os_explanation(self):
        output = io.StringIO()
        errors = io.StringIO()
        with mock.patch("saint_observer.oslayer.detect",
                        return_value=_sensor("Plan9")), \
                mock.patch("saint_observer.find_models.detect_hardware",
                           return_value=HARDWARE), \
                mock.patch("saint_observer.engine_recommender."
                           "model_facts_from_gguf",
                           side_effect=OSError("missing model")), \
                contextlib.redirect_stdout(output), \
                contextlib.redirect_stderr(errors):
            code = cli.main(["engine-recommender", "missing.gguf"])
        self.assertEqual(code, 2)
        self.assertEqual(output.getvalue(), "")
        self.assertIn("missing model", errors.getvalue())
        self.assertIn(oslayer.UNKNOWN_PHRASE, errors.getvalue())


if __name__ == "__main__":
    unittest.main()
