"""Read-only second-GPU inventory, command and expert-menu tests."""
import contextlib
import io
import json
import os
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_tmproot  # noqa: F401,E402  keep scratch under TMPDIR
from saint_observer import cli, cli_ui, describe, oslayer, second_gpu

LINUX = {"os": "linux", "features": {"idle_hardware_probe": True}}
WINDOWS = {"os": "windows", "features": {"idle_hardware_probe": False}}
UNKNOWN = {"os": "unknown", "features": {"idle_hardware_probe": "unknown"}}
GPUS = [
    {"kind": "integrated", "name": "Integrated"},
    {"kind": "discrete", "name": "Main Card"},
    {"kind": "discrete", "name": "Secondary One"},
    {"kind": "discrete", "name": "Secondary Two"},
]


class SecondGpuTests(unittest.TestCase):
    def test_lists_main_and_each_secondary_from_injected_probe(self):
        calls = []

        def probe():
            calls.append(True)
            return {"platform": "linux", "gpus": GPUS}

        result = second_gpu.report(sensor=LINUX, probe_fn=probe)
        text = second_gpu.render_text(result)
        self.assertEqual(calls, [True])
        self.assertEqual(result["status"], "detected")
        self.assertEqual(result["main_gpu"], "Main Card")
        self.assertEqual(result["secondary_gpus"],
                         ["Secondary One", "Secondary Two"])
        for name in ("Main Card", "Secondary One", "Secondary Two"):
            self.assertIn(name, text)
        self.assertIn("could hold a drafter or part of the KV cache", text)
        self.assertIn("No speedup is claimed", text)
        self.assertIn("Stock weights only", text)
        self.assertIn("No engine was started", text)
        self.assertIn("no GPU power or clocks were changed", text)
        self.assertTrue(result["read_only"] and result["advice_only"])

    def test_one_or_zero_discrete_gpus_say_second_was_not_detected(self):
        for gpus in ([GPUS[0], GPUS[1]], [GPUS[0]]):
            with self.subTest(gpus=gpus):
                result = second_gpu.build_report(
                    {"platform": "linux", "gpus": gpus}, LINUX)
                self.assertEqual(result["status"], "not_detected")
                self.assertIn("A second discrete GPU was not detected.",
                              second_gpu.render_text(result))
                self.assertNotIn("could hold a drafter",
                                 second_gpu.render_text(result))

    def test_unknown_os_prints_exact_phrase_and_does_not_probe(self):
        probe = mock.Mock(side_effect=AssertionError("must not probe"))
        result = second_gpu.report(sensor=UNKNOWN, probe_fn=probe)
        text = second_gpu.render_text(result)
        self.assertEqual(result["status"], "unknown")
        self.assertIn(oslayer.UNKNOWN_PHRASE, text.splitlines())
        for label in ("Linux:", "Windows:", "macOS:"):
            self.assertIn(label, text)
        probe.assert_not_called()

    def test_windows_and_unknown_support_are_not_recommended(self):
        macos = {"os": "macos", "chip": "apple_silicon",
                 "features": {"idle_hardware_probe": False}}
        unknown_linux = {"os": "linux"}
        cases = (
            (WINDOWS, "Saint detected Windows."),
            (macos, "Saint detected macOS"),
            (unknown_linux, oslayer.UNKNOWN_PHRASE),
        )
        for sensor, detected_phrase in cases:
            result = second_gpu.build_report(
                {"platform": "linux", "gpus": GPUS}, sensor)
            self.assertEqual(result["status"], "unknown")
            self.assertIn(oslayer.UNKNOWN_PHRASE, result["lines"])
            text = second_gpu.render_text(result)
            self.assertIn(detected_phrase, text)
            for label in ("Linux:", "Windows:", "macOS:"):
                self.assertIn(label, text)

    def test_probe_failure_uses_exact_support_warning(self):
        result = second_gpu.report(sensor=LINUX, probe_fn=lambda: None)
        self.assertEqual(result["status"], "unknown")
        self.assertIn(oslayer.UNKNOWN_PHRASE, result["lines"])

    def test_cli_and_describe_register_command(self):
        args = cli.build_parser().parse_args(["second-gpu", "--json"])
        self.assertTrue(args.json)
        commands = {item["name"] for item in
                    describe.subcommands_from_parser(cli.build_parser())}
        self.assertIn("second-gpu", commands)
        expected = second_gpu.build_report(
            {"platform": "linux", "gpus": GPUS}, LINUX)
        with mock.patch.object(second_gpu, "report", return_value=expected):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(cli.main(["second-gpu"]), 0)
            self.assertIn("Main GPU (first detected discrete GPU): Main Card.",
                          output.getvalue())

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(cli.main(["second-gpu", "--json"]), 0)
            self.assertEqual(json.loads(output.getvalue())["main_gpu"],
                             "Main Card")

    def test_expert_handler_and_usage_error_include_feature_os_notes(self):
        expected = second_gpu.build_report(
            {"platform": "linux", "gpus": GPUS}, LINUX)
        output = io.StringIO()
        ui = cli_ui.CliUi(
            stdin=io.StringIO(), stdout=output, stderr=io.StringIO(),
            deps=cli_ui.CliUiDeps(os_sensor=LINUX))
        with mock.patch.object(second_gpu, "report", return_value=expected):
            ui.show_second_gpu()
        self.assertIn("Main GPU (first detected discrete GPU): Main Card.",
                      output.getvalue())

        output = io.StringIO()
        ui = cli_ui.CliUi(
            stdin=io.StringIO(), stdout=output, stderr=io.StringIO(),
            deps=cli_ui.CliUiDeps(os_sensor=WINDOWS))
        ui._write_expert_os_notes("second-gpu")
        for label in ("Linux:", "Windows:", "macOS:"):
            self.assertIn(label, output.getvalue())
        self.assertIn(oslayer.UNKNOWN_PHRASE, output.getvalue())

        with mock.patch.object(oslayer, "detect", return_value=WINDOWS):
            notes = cli.usage_error_os_notes(["second-gpu"])
        self.assertIn(oslayer.UNKNOWN_PHRASE, notes)
        for label in ("Linux:", "Windows:", "macOS:"):
            self.assertIn(label, notes)
        self.assertIn("Saint detected Windows.", notes)


if __name__ == "__main__":
    unittest.main()
