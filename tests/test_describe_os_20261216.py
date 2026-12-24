"""OS-specific command-line explanations in saint-tuner describe."""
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

from saint_observer import cli, oslayer

EXISTING_KEYS = {
    "schema_version", "program", "version", "subcommands", "environment",
    "files_written", "exit_codes", "engine_adapters", "safety",
}
SIMULATION_NOTE = "Runnable macOS and Windows commands are built and unit-tested; live Mac/Windows GPU benchmarks are post-release."
UNKNOWN_PHRASE = (
    "Saint could not confirm support on this machine, so it will not recommend this."
)


def simulated_sensor(name):
    platform_system = {
        "linux": "Linux",
        "windows": "Windows",
        "macos": "Darwin",
        "unknown": "Plan9",
    }[name]
    return oslayer.detect(
        platform_system=platform_system,
        machine="arm64" if name == "macos" else "x86_64",
        env={},
        which=lambda executable: None,
        read_text=lambda path: None,
        run=lambda argv: None,
    )


def manifest_for(sensor):
    output = io.StringIO()
    with mock.patch.object(oslayer, "detect", return_value=sensor), \
            contextlib.redirect_stdout(output):
        rc = cli.main(["describe"])
    if rc != 0:
        raise AssertionError("describe returned %s" % rc)
    return json.loads(output.getvalue())


class DescribeOsTests(unittest.TestCase):
    def assert_manifest_os(self, name, detected_phrase):
        manifest = manifest_for(simulated_sensor(name))
        self.assertEqual(set(manifest), EXISTING_KEYS | {"os", "os_notes"})
        self.assertEqual(manifest["os"], name)
        notes = manifest["os_notes"]
        self.assertIsInstance(notes, list)
        text = "\n".join(notes)
        self.assertIn(detected_phrase, text)
        for feature_id in oslayer.FEATURE_IDS:
            self.assertIn(feature_id, text)
        for label in ("Linux:", "Windows:", "macOS:"):
            self.assertIn(label, text)
        self.assertIn("Command-line interface differences:", text)
        self.assertIn(SIMULATION_NOTE, text)
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)
        return notes

    def test_simulated_linux(self):
        self.assert_manifest_os("linux", "Saint detected Linux.")

    def test_simulated_windows(self):
        self.assert_manifest_os("windows", "Saint detected Windows.")

    def test_simulated_macos(self):
        self.assert_manifest_os(
            "macos", "Saint detected macOS on Apple Silicon.")

    def test_simulated_unknown_uses_exact_support_warning(self):
        notes = self.assert_manifest_os("unknown", UNKNOWN_PHRASE)
        self.assertIn(UNKNOWN_PHRASE, [line.strip() for line in notes])


if __name__ == "__main__":
    unittest.main()
