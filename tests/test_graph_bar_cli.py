"""Focused tests for the retained, read-only Update 2 graph bar."""
import contextlib
import io
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock
import subprocess

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_tmproot  # noqa: F401,E402
from saint_observer import cli, cli_ui, graph_bar_cli, oslayer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE


def simulate(os_name, arch="x86_64"):
    system = {"linux": "Linux", "windows": "Windows",
              "macos": "Darwin", "unknown": "Plan9"}[os_name]
    return oslayer.detect(
        platform_system=system, machine=arch, env={},
        which=lambda _name: None, run=lambda _argv: None,
        read_text=lambda _path: None)


SENSORS = {
    "linux": simulate("linux"),
    "windows": simulate("windows"),
    "macos": simulate("macos", arch="arm64"),
    "unknown": simulate("unknown"),
}


class GraphBarCliTests(unittest.TestCase):
    def _run_cli(self, argv, sensor):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(oslayer, "detect", return_value=sensor), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_text_and_json_report_read_retained_values_and_label_rejected_output(self):
        summary_path = ROOT / graph_bar_cli.BAR_SUMMARY
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        rc, text, err = self._run_cli(["graph-bar"], SENSORS["linux"])
        self.assertEqual(rc, 0, err)
        self.assertIn("39.74 / 469.6", text)
        self.assertIn("CURRENT BAR", text)
        self.assertIn("Base control: 33.70 / 331.0", text)
        self.assertIn("Update 1 control: 39.10 / 481.9", text)
        self.assertIn("ngram-mod on crossover (changes output)", text)
        self.assertIn("DISQUALIFIED", text)
        self.assertIn("Failed identity across repetitions", text)
        self.assertIn("non-deterministic", text)
        self.assertIn("slower overall", text)
        self.assertIn("A lossless K>0 or stacked speedup measured on the same graph-v1 protocol",
                      text)
        self.assertNotIn("Technical detail:", text)
        self.assertIn("Saint detected Linux.", text)

        rc, technical, err = self._run_cli(
            ["graph-bar", "--technical"], SENSORS["linux"])
        self.assertEqual(rc, 0, err)
        self.assertIn("Technical detail:", technical)

        rc, output, err = self._run_cli(["graph-bar", "--json"], SENSORS["linux"])
        self.assertEqual(rc, 0, err)
        report = json.loads(output)
        bar = next(row for row in report["results"] if row["status"] == "current")
        candidate = next(row for row in report["results"]
                         if row["status"] == "disqualified")
        self.assertEqual(bar["decode_tps"], summary["decode_tps_median_all"])
        self.assertEqual(bar["prompt_tps"], summary["prompt_tps_median_long"])
        self.assertEqual(candidate["output_effect"], "changes output")
        self.assertIn("non-deterministic", candidate["reason"])
        self.assertTrue(report["read_only"])
        self.assertNotIn("technical_detail", report)
        self.assertFalse(report["starts_engine"])
        self.assertFalse(report["runs_benchmark"])
        self.assertFalse(report["uses_gpu"])
        self.assertFalse(report["loads_model"])
        self.assertFalse(report["writes_files"])

        rc, output, err = self._run_cli(
            ["graph-bar", "--json", "--technical"], SENSORS["linux"])
        self.assertEqual(rc, 0, err)
        self.assertIn("technical_detail", json.loads(output))

    def test_os_notes_cover_supported_systems_and_unknown_phrase(self):
        expected = {
            "linux": "Saint detected Linux.",
            "windows": "Saint detected Windows.",
            "macos": "Saint detected macOS on Apple Silicon.",
        }
        for name, sensor in SENSORS.items():
            with self.subTest(os=name):
                report = graph_bar_cli.build_report(sensor=sensor)
                notes = report["os_explanation"]
                for os_label in ("Linux:", "Windows:", "macOS:"):
                    self.assertIn(os_label, notes)
                self.assertIn("read-only on every OS", notes)
                if name == "unknown":
                    self.assertIn(UNKNOWN_PHRASE, notes)
                    self.assertEqual(report["unsupported_notice"], UNKNOWN_PHRASE)
                else:
                    self.assertIn(expected[name], notes)
                    self.assertIsNone(report["unsupported_notice"])

    def test_menu_handler_renders_report_without_an_interactive_prompt(self):
        self.assertIn("graph-bar", {fid for fid, _title in cli_ui.EXPERT_FEATURES})
        out, err = io.StringIO(), io.StringIO()
        deps = cli_ui.CliUiDeps(os_sensor=SENSORS["linux"])
        ui = cli_ui.CliUi(stdin=io.StringIO(), stdout=out, stderr=err,
                          deps=deps, is_tty=lambda: True)
        with mock.patch.object(graph_bar_cli, "detect_os_sensor",
                               return_value=SENSORS["linux"]):
            ui.show_graph_bar()
        self.assertIn("CURRENT BAR", out.getvalue())
        self.assertEqual(err.getvalue(), "")

    def test_detector_disables_executable_and_hardware_probes(self):
        captured = {}

        def fake_detect(**kwargs):
            captured.update(kwargs)
            return SENSORS["linux"]

        with mock.patch.object(oslayer, "detect", side_effect=fake_detect):
            graph_bar_cli.detect_os_sensor()
        self.assertIsNone(captured["which"]("nvidia-smi"))
        self.assertIsNone(captured["read_text"]("/proc"))
        self.assertIsNone(captured["run"](["nvidia-smi"]))

    def test_cli_writes_and_starts_nothing(self):
        real_io_open = __import__("io").open

        def no_write_open(path, mode="r", *args, **kwargs):
            if any(flag in mode for flag in ("w", "a", "x", "+")):
                raise AssertionError("graph-bar attempted a file write")
            return real_io_open(path, mode, *args, **kwargs)

        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(oslayer, "detect", return_value=SENSORS["linux"]), \
                mock.patch("pathlib.Path.write_text",
                           side_effect=AssertionError("write_text called")), \
                mock.patch("pathlib.Path.mkdir",
                           side_effect=AssertionError("mkdir called")), \
                mock.patch("io.open", side_effect=no_write_open), \
                mock.patch("builtins.open",
                           side_effect=AssertionError("builtins.open called")), \
                mock.patch.object(subprocess, "Popen",
                                  side_effect=AssertionError("process started")), \
                mock.patch.object(subprocess, "run",
                                  side_effect=AssertionError("process started")), \
                mock.patch("os.system",
                           side_effect=AssertionError("shell started")), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.main(["graph-bar"])
        self.assertEqual(rc, 0, err.getvalue())
        self.assertIn("CURRENT BAR", out.getvalue())


if __name__ == "__main__":
    unittest.main()
