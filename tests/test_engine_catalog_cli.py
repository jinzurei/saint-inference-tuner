"""CLI and web-provider tests for the advice-only engine catalog."""
import contextlib
import io
import json
import os
import sys
import unittest
from unittest import mock

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "src")
sys.path.insert(0, SRC)

from saint_observer import cli, oslayer, web_ui


SENSOR = {"os": "linux", "features": {"basalt": True}}


class EngineCatalogCommandTests(unittest.TestCase):
    def run_catalog(self, *args):
        output = io.StringIO()
        with mock.patch("saint_observer.oslayer.detect", return_value=SENSOR):
            with contextlib.redirect_stdout(output):
                code = cli.main(["engine-catalog", *args])
        self.assertEqual(code, 0)
        return output.getvalue()

    def test_text_command_shows_trust_tier_and_output_label(self):
        text = self.run_catalog()
        self.assertIn("advice only", text)
        self.assertIn("semi-trusted engine catalog", text)
        self.assertIn("tier", text)
        self.assertIn("label: changes output", text)

    def test_json_command_preserves_entry_tiers_and_labels(self):
        data = json.loads(self.run_catalog("--json"))
        self.assertIn("advice only", data["advice"])
        rows = data["engines"]
        self.assertTrue(rows)
        self.assertTrue(any(row["name"] == "buckwell" for row in rows))
        for row in rows:
            self.assertTrue(row["tier"], row["name"])
            expected = ("stock weights by default (advice only)"
                        if row["name"] == "tensorfold" else "changes output")
            self.assertEqual(row["label"], expected, row["name"])

    def test_web_catalog_provider_is_read_only_advice(self):
        with mock.patch("saint_observer.oslayer.detect", return_value=SENSOR):
            data = web_ui.default_deps()["engine_catalog"]()
        self.assertTrue(data["advice_only"])
        self.assertIn("never installs", data["advice"])
        buckwell = next(row for row in data["specialized"]
                        if row["name"] == "buckwell")
        self.assertTrue(buckwell["tier"])
        self.assertIn(buckwell["tier"], data["text"])
        self.assertIn("label: changes output", data["text"])

    def test_optional_local_model_uses_machine_facts_and_returns_choice(self):
        hardware = {
            "gpu_name": "Example GPU", "vram_total_mib": 16384,
            "ram_total_mib": 32768, "compute_cap": None, "gpu_arch": None,
            "pcie_gen": None, "pcie_width": None,
        }
        facts = {"format": "gguf", "file_name": "local.gguf",
                 "architecture": "llama", "file_size": 1024}
        detected = [
            {"engine": name, "installed": False, "install_hint": None}
            for name in ("llama.cpp", "llama.cpp-crossover", "qwengine",
                         "basalt", "buckwell", "vllm", "sglang")
        ]
        output = io.StringIO()
        with mock.patch("saint_observer.oslayer.detect", return_value=SENSOR), \
                mock.patch("saint_observer.find_models.detect_hardware",
                           return_value=hardware), \
                mock.patch("saint_observer.engine_recommender."
                           "model_facts_from_gguf", return_value=facts), \
                mock.patch("saint_observer.engines.detect_all",
                           return_value=detected), \
                contextlib.redirect_stdout(output):
            code = cli.main(["engine-catalog", "local.gguf", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(output.getvalue())
        self.assertEqual(data["model"]["file_name"], "local.gguf")
        self.assertEqual(data["choice"]["engine"], "llama.cpp")
        self.assertTrue(data["choice"]["advice_only"])

    def test_unknown_os_withholds_catalog_choice(self):
        unknown = oslayer.detect(
            platform_system="Plan9", machine="", env={}, which=lambda _name: None,
            read_text=lambda _path: None, run=lambda _argv: None)
        hardware = {
            "gpu_name": "Example GPU", "vram_total_mib": 16384,
            "ram_total_mib": 32768, "compute_cap": None, "gpu_arch": None,
            "pcie_gen": None, "pcie_width": None,
        }
        facts = {"format": "gguf", "file_name": "local.gguf",
                 "architecture": "llama", "file_size": 1024}
        output = io.StringIO()
        with mock.patch("saint_observer.oslayer.detect", return_value=unknown), \
                mock.patch("saint_observer.find_models.detect_hardware",
                           return_value=hardware), \
                mock.patch("saint_observer.engine_recommender."
                           "model_facts_from_gguf", return_value=facts), \
                mock.patch("saint_observer.engines.detect_all", return_value=[]), \
                contextlib.redirect_stdout(output):
            code = cli.main(["engine-catalog", "local.gguf", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(output.getvalue())
        self.assertIsNone(data["choice"]["engine"])
        self.assertIn(oslayer.UNKNOWN_PHRASE, data["choice"]["reason"])


if __name__ == "__main__":
    unittest.main()
