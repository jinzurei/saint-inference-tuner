import contextlib
import io
import os
import unittest
from argparse import ArgumentTypeError, Namespace
from unittest import mock

from saint_observer import buckwell_cli, cli, oslayer
from saint_observer.engines import buckwell


def _sensor(os_name, basalt):
    return {"os": os_name, "features": {"basalt": basalt}}


class BuckwellCliTests(unittest.TestCase):
    def test_requires_existing_configured_binary_without_guessing_a_path(self):
        args = Namespace(model=None, tokens=None)
        with mock.patch.dict(os.environ, {}, clear=True):
            text = buckwell_cli.render_text(args, _sensor("linux", True))
        self.assertIn("Buckwell binary is not configured", text)
        self.assertIn("Saint will not guess its path", text)
        self.assertIn("No model path was provided", text)
        self.assertNotIn("Copy-only command plan:", text)

    def test_reports_missing_model_and_does_not_make_a_command(self):
        args = Namespace(model="/not/provided/model.gguf", tokens=[1, 2])
        with mock.patch.dict(os.environ, {"SAINT_BUCKWELL_BIN": "/local/buckwell"}):
            with mock.patch.object(buckwell_cli.os.path, "isfile",
                                   side_effect=(True, False)):
                text = buckwell_cli.render_text(args, _sensor("linux", True))
        self.assertIn("Model file is missing at the provided path: "
                      "/not/provided/model.gguf", text)
        self.assertNotIn("Copy-only command plan:", text)

    def test_prints_copy_only_plan_and_yes_no_wording_without_execution(self):
        args = ["buckwell", "--model", "/models/stock.basalt", "--tokens", "7,42"]
        output = io.StringIO()
        with mock.patch.object(oslayer, "detect",
                               return_value=_sensor("linux", True)), \
                mock.patch.dict(os.environ,
                                {"SAINT_BUCKWELL_BIN": "/local/buckwell"}), \
                mock.patch.object(buckwell_cli.os.path, "isfile",
                                  return_value=True), \
                mock.patch.object(buckwell.os, "access", return_value=True), \
                mock.patch.object(buckwell, "launch_plan",
                                  wraps=buckwell.launch_plan) as plan, \
                contextlib.redirect_stdout(output):
            rc = cli.main(args)
        text = output.getvalue()
        self.assertEqual(rc, 0)
        self.assertEqual(plan.call_count, 1)
        self.assertIn("/local/buckwell --model /models/stock.basalt --tokens 7,42",
                      text)
        self.assertIn("Answer yes or no", text)
        self.assertIn("Saint does not collect that answer", text)
        self.assertIn("Saint never starts or executes it", text)

    def test_explains_platform_differences_and_unknown_support_exactly(self):
        cases = (
            (_sensor("linux", True), ("Linux:", "Windows:", "macOS:",
                                      "NVIDIA Blackwell GPUs on Linux")),
            (_sensor("windows", True), ("Windows:", "NVIDIA Blackwell GPUs on Linux and Windows")),
            (_sensor("macos", False), ("macOS:", "not on Apple or Metal")),
            (_sensor("unknown", "unknown"), (oslayer.UNKNOWN_PHRASE,)),
        )
        for sensor, expected in cases:
            with self.subTest(os=sensor["os"]):
                text = buckwell_cli.render_text(
                    Namespace(model=None, tokens=None), sensor
                )
                for phrase in expected:
                    self.assertIn(phrase, text)
                if sensor["os"] == "unknown":
                    self.assertIn("not recommended", text)
                else:
                    self.assertIn("OS detected:", text)

    def test_explanation_separates_lay_and_technical_and_qualifies_evidence(self):
        text = buckwell_cli.render_text(
            Namespace(model=None, tokens=None), _sensor("linux", True)
        )
        self.assertIn("In plain words:", text)
        self.assertIn("Technical details:", text)
        self.assertIn("Full tier repacks dense weights", text)
        self.assertIn("383 tok/s Full tier vs 238 stock Basalt", text)
        self.assertIn("Reported by the author", text)
        self.assertIn("not measured by Saint", text)
        self.assertIn("generated tokens and is not a speed or output-identity result",
                      text)

    def test_token_parser_rejects_empty_or_negative_values(self):
        self.assertEqual(buckwell_cli.parse_token_ids("1, 2"), [1, 2])
        for value in ("", "1,,2", "-1,2", "one,2"):
            with self.subTest(value=value):
                with self.assertRaises(ArgumentTypeError):
                    buckwell_cli.parse_token_ids(value)

    def test_usage_error_includes_buckwell_os_notes(self):
        output, error = io.StringIO(), io.StringIO()
        with mock.patch.object(oslayer, "detect",
                               return_value=_sensor("unknown", "unknown")), \
                contextlib.redirect_stdout(output), \
                contextlib.redirect_stderr(error), \
                self.assertRaises(SystemExit) as raised:
            cli.main(["buckwell", "--tokens", "not-a-token-list"])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn(oslayer.UNKNOWN_PHRASE, error.getvalue())


if __name__ == "__main__":
    unittest.main()
