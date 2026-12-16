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

from saint_observer import cli, web_ui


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
            self.assertEqual(row["label"], "changes output", row["name"])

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


if __name__ == "__main__":
    unittest.main()
