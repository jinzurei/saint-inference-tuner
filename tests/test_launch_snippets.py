"""Read-only local agent CLI snippet output and OS coverage."""
import contextlib
import io
import os
import sys
import unittest
from unittest import mock

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from saint_observer import cli, cli_ui, describe, launch_snippets, oslayer


class LaunchSnippetTests(unittest.TestCase):
    def test_parser_and_describe_register_command(self):
        parser = cli.build_parser("saint-tuner")
        command = next(item for item in describe.subcommands_from_parser(parser)
                       if item["name"] == "launch-snippets")
        self.assertIn("copy-only", command["help"])
        self.assertEqual([f["name"] for f in command["flags"]], ["--technical"])

    def test_known_os_output_has_copy_only_snippets_and_each_os_difference(self):
        detections = {
            "linux": "Saint detected Linux.",
            "windows": "Saint detected Windows.",
            "macos": "Saint detected macOS.",
        }
        for os_name, phrase in detections.items():
            with self.subTest(os=os_name):
                text = launch_snippets.render_text({"os": os_name})
                self.assertIn(phrase, text)
                self.assertIn("Linux:", text)
                self.assertIn("Windows:", text)
                self.assertIn("macOS:", text)
                self.assertIn("COPY ONLY:", text)
                self.assertIn('http://127.0.0.1:18080/v1', text)
                self.assertIn('http://127.0.0.1:18080/v1/models', text)
                self.assertIn("already started", text)
                self.assertIn("Stock weights only", text)
                self.assertIn("no speedup claim", text)
                self.assertNotIn("Saint started", text)

    def test_unknown_os_prints_exact_unknown_phrase_and_no_recommendation(self):
        text = launch_snippets.render_text({"os": "unknown"})
        self.assertEqual(text.splitlines()[0], oslayer.UNKNOWN_PHRASE)
        self.assertIn("OS detected unknown.", text)
        for platform in ("Linux:", "Windows:", "macOS:"):
            self.assertIn(platform, text)
        self.assertIn("will not recommend", text)
        self.assertNotIn("COPY ONLY:", text)
        self.assertNotIn("http://127.0.0.1", text)

    def test_cli_command_and_expert_os_map_print_shared_content(self):
        sensor = {"os": "windows"}
        command_out = io.StringIO()
        with mock.patch.object(oslayer, "detect", return_value=sensor), \
                contextlib.redirect_stdout(command_out):
            self.assertEqual(cli.main(["launch-snippets"]), 0)
        self.assertIn("$env:OPENAI_BASE_URL", command_out.getvalue())
        self.assertIn("curl.exe", command_out.getvalue())

        menu_out = io.StringIO()
        ui = cli_ui.CliUi(stdout=menu_out,
                          deps=cli_ui.CliUiDeps(os_sensor=sensor))
        ui._write_expert_os_notes("launch-snippets")
        self.assertIn("Saint detected Windows.", menu_out.getvalue())
        self.assertIn("curl.exe", menu_out.getvalue())

        with mock.patch.object(oslayer, "detect", return_value=sensor):
            notes = cli.usage_error_os_notes(["launch-snippets"])
        self.assertIn("Saint detected Windows.", notes)
        self.assertIn("Linux:", notes)


if __name__ == "__main__":
    unittest.main()
