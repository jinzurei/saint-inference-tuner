"""OS explanations for the Basalt show and results export text output."""
import io
import json
import os
import sys
import types
import unittest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "src")
sys.path.insert(0, SRC)

from saint_observer import basalt_tune, oslayer, results_export


def _sensor(system):
    return oslayer.detect(
        platform_system=system,
        machine="x86_64",
        env={},
        which=lambda name: None,
        read_text=lambda path: None,
        run=lambda argv: None,
    )


def _show(sensor, json_output=False):
    out = io.StringIO()
    args = types.SimpleNamespace(
        basalt_action="show", name=None, value=None, yes=False,
        json=json_output,
    )
    rc = basalt_tune.cmd_basalt(
        args, out=out, err=io.StringIO(), os_sensor=sensor)
    return rc, out.getvalue()


def _bundle():
    return results_export.build_bundle({
        "hardware": {"os_family": "linux"},
        "engine": {"name": "basalt"},
        "results": [],
    })


class TestBasaltExportOS(unittest.TestCase):
    def test_basalt_show_explains_detected_linux(self):
        rc, text = _show(_sensor("Linux"))
        self.assertEqual(rc, 0)
        self.assertIn("OS notes (Saint detected: Linux)", text)
        self.assertIn("Linux:", text)
        self.assertIn("Windows:", text)
        self.assertIn("macOS:", text)
        self.assertIn("Basalt runs on NVIDIA Blackwell GPUs on Linux.", text)

    def test_basalt_show_unknown_does_not_recommend_feature(self):
        rc, text = _show(_sensor("Plan9"))
        self.assertEqual(rc, 0)
        self.assertIn(oslayer.UNKNOWN_PHRASE, text)
        self.assertIn("Basalt: could not confirm", text)
        self.assertNotIn("That is why it is available here.", text)

    def test_basalt_json_keeps_existing_keys(self):
        rc, text = _show(_sensor("Linux"), json_output=True)
        self.assertEqual(rc, 0)
        self.assertEqual(set(json.loads(text)), {"advice", "knobs"})

    def test_export_markdown_explains_detected_linux(self):
        text = results_export.to_markdown(_bundle(), os_sensor=_sensor("Linux"))
        self.assertIn("OS notes (Saint detected: Linux)", text)
        self.assertIn("Linux:", text)
        self.assertIn("Windows:", text)
        self.assertIn("macOS:", text)

    def test_export_markdown_unknown_does_not_recommend_feature(self):
        text = results_export.to_markdown(_bundle(), os_sensor=_sensor("Plan9"))
        self.assertIn(oslayer.UNKNOWN_PHRASE, text)
        self.assertIn("Basalt: could not confirm", text)
        self.assertNotIn("That is why it is available here.", text)


if __name__ == "__main__":
    unittest.main()
