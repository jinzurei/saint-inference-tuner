"""Coverage for plain-language and on-request technical explanations."""
import argparse
import contextlib
import io
import json
import os
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_tmproot  # noqa: F401,E402
from saint_observer import cli, cli_ui, oslayer, why_coverage  # noqa: E402


class WhyCoverageTests(unittest.TestCase):
    def test_inventory_report_ids_match_the_explanation_registry(self):
        report_path = Path(HERE).parent / "WHY-COVERAGE-20261216-1047.md"
        report = report_path.read_text(encoding="utf-8")
        section = report.split("Canonical feature IDs used by the coverage test:",
                               1)[1].split("## Part 2", 1)[0]
        listed = set(re.findall(r"\| `([^`]+)` \|", section))
        self.assertEqual(listed, set(why_coverage.WHY_COVERAGE))

    def test_final_audit_marks_each_feature_pass_for_every_criterion(self):
        report_path = Path(HERE).parent / "WHY-COVERAGE-20261216-1047.md"
        report = report_path.read_text(encoding="utf-8")
        section = report.split("## Final audit", 1)[1].split(
            "## Part 4", 1)[0]
        rows = re.findall(r"^\| `([^`]+)` \| (Pass) \| (Pass) \| (Pass) "
                          r"\| (Pass) \|$", section, flags=re.MULTILINE)
        self.assertEqual({row[0] for row in rows},
                         set(why_coverage.WHY_COVERAGE))

    def test_every_registered_feature_has_all_four_explanation_fields(self):
        menu_ids = {feature for feature, _title in cli_ui.EXPERT_FEATURES}
        self.assertEqual(
            set(why_coverage.WHY_COVERAGE),
            set(why_coverage.CLI_FEATURES.values()) | {"engine-recommender"},
        )
        for feature, fields in why_coverage.WHY_COVERAGE.items():
            with self.subTest(feature=feature):
                self.assertEqual(len(fields), 4)
                self.assertTrue(all(isinstance(field, str) and field.strip()
                                    for field in fields))
                self.assertIn(feature, menu_ids)

    def test_cli_options_expose_technical_detail_for_each_cli_feature(self):
        parser = cli.build_parser()
        choices = next(action.choices for action in parser._actions
                       if isinstance(action, argparse._SubParsersAction))
        for command in why_coverage.CLI_FEATURES:
            with self.subTest(command=command):
                actions = choices[command]._actions
                self.assertTrue(any("--technical" in action.option_strings
                                    for action in actions))

    def test_default_and_requested_text_have_plain_fields_and_gated_detail(self):
        sensor = {
            "os": "linux",
            "features": {},
            "wsl": False,
        }
        plain = why_coverage.render_text("speed-levers", sensor=sensor)
        detailed = why_coverage.render_text(
            "speed-levers", sensor=sensor, technical=True)
        for label in ("Why it helps:", "Pros:", "Cons:", "Saint detected Linux.",
                      "Linux:", "Windows:", "macOS:"):
            self.assertIn(label, plain)
        self.assertNotIn("Technical detail:", plain)
        self.assertIn("Technical detail:", detailed)

    def test_unknown_os_uses_shared_exact_phrase(self):
        report = why_coverage.explanation(
            "autofit", sensor={"os": "unknown", "features": {}})
        self.assertIn(oslayer.UNKNOWN_PHRASE, report["os_explanation"])
        self.assertEqual(report["os"], "unknown")

    def test_unknown_os_does_not_run_cli_advice(self):
        out = io.StringIO()
        with mock.patch.object(
                why_coverage, "os_sensor",
                return_value={"os": "unknown", "features": {}}), \
                mock.patch.object(cli, "_main",
                                  side_effect=AssertionError("advice ran")), \
                contextlib.redirect_stdout(out):
            rc = cli.main(["speed-levers"])
        self.assertEqual(rc, 0)
        self.assertIn(oslayer.UNKNOWN_PHRASE, out.getvalue())

    def test_json_detail_is_only_attached_when_requested(self):
        report = {"result": "ok"}
        plain = why_coverage.attach_json(
            dict(report), "graph-bar", sensor={"os": "linux"})
        detailed = why_coverage.attach_json(
            dict(report), "graph-bar", sensor={"os": "linux"}, technical=True)
        self.assertNotIn("technical_detail", plain["why_coverage"])
        self.assertIn("technical_detail", detailed["why_coverage"])

    def test_cli_appends_plain_and_gated_details_to_text_and_json(self):
        sensor = {"os": "linux", "features": {}}
        with mock.patch.object(why_coverage, "os_sensor", return_value=sensor):
            for args, wants_technical in (
                    (["speed-levers"], False),
                    (["speed-levers", "--technical"], True)):
                out = io.StringIO()
                with self.subTest(args=args), \
                        mock.patch.object(
                            cli, "_main",
                            side_effect=lambda _argv: (
                                print("Core report") or 0)), \
                        contextlib.redirect_stdout(out):
                    rc = cli.main(args)
                self.assertEqual(rc, 0)
                text = out.getvalue()
                self.assertIn("Core report", text)
                self.assertIn("Why it helps:", text)
                self.assertEqual("Technical detail:" in text, wants_technical)

            for args, wants_technical in (
                    (["speed-levers", "--json"], False),
                    (["speed-levers", "--json", "--technical"], True)):
                out = io.StringIO()
                with self.subTest(args=args), \
                        mock.patch.object(
                            cli, "_main",
                            side_effect=lambda _argv: (
                                print('{"core": "report"}') or 0)), \
                        contextlib.redirect_stdout(out):
                    rc = cli.main(args)
                self.assertEqual(rc, 0)
                report = json.loads(out.getvalue())
                explanation = report["why_coverage"]
                self.assertTrue(explanation["why"])
                self.assertTrue(explanation["pros"])
                self.assertTrue(explanation["cons"])
                self.assertEqual(
                    "technical_detail" in explanation, wants_technical)

    def test_expert_menu_yes_no_prompt_controls_technical_detail(self):
        for answer, expected in (("y", True), ("n", False)):
            with self.subTest(answer=answer):
                out = io.StringIO()
                ui = cli_ui.CliUi(
                    stdin=io.StringIO(answer + "\n"),
                    stdout=out,
                    stderr=io.StringIO(),
                    deps=cli_ui.CliUiDeps(
                        os_sensor={"os": "linux", "features": {}}),
                    is_tty=lambda: True,
                )
                ui.show_why_coverage("graph-bar")
                self.assertIn("Why it helps:", out.getvalue())
                self.assertEqual("Technical detail:" in out.getvalue(), expected)

    def test_unknown_os_expert_menu_withholds_feature_output(self):
        feature_number = next(
            index for index, (feature, _title) in enumerate(
                cli_ui.EXPERT_FEATURES, 1) if feature == "graph-bar")
        out = io.StringIO()
        ui = cli_ui.CliUi(
            stdin=io.StringIO("%d\ny\n" % feature_number),
            stdout=out,
            stderr=io.StringIO(),
            deps=cli_ui.CliUiDeps(os_sensor={"os": "unknown", "features": {}}),
            is_tty=lambda: True,
        )
        ui.run_expert()
        self.assertIn(oslayer.UNKNOWN_PHRASE, out.getvalue())
        self.assertNotIn("CURRENT BAR", out.getvalue())

    def test_graph_bar_cli_hides_technical_detail_until_requested(self):
        sensor = {
            "os": "linux", "features": {}, "wsl": False,
            "chip": "x86_64", "gpu_backend": "none",
        }
        for args, expected in ((["graph-bar"], False),
                               (["graph-bar", "--technical"], True)):
            with self.subTest(args=args):
                out = io.StringIO()
                with mock.patch.object(oslayer, "detect", return_value=sensor), \
                        contextlib.redirect_stdout(out):
                    rc = cli.main(args)
                self.assertEqual(rc, 0)
                self.assertEqual("Technical detail:" in out.getvalue(), expected)


if __name__ == "__main__":
    unittest.main()
