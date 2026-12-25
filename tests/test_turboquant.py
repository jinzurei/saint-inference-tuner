"""Tests for the read-only TurboQuant KV support report (saint-tuner turboquant
and the cli-ui expert entry).

Every OS is simulated through injected sensors; no GPU, server or model is
started, no weights are edited, and scratch folders stay under TMPDIR.
"""
import ast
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

import test_tmproot  # noqa: F401,E402  keeps all temp folders under TMPDIR
from saint_observer import cli, cli_ui, guardrails, oslayer, turboquant, upgrade_stacker  # noqa: E402

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE
DETECTED_PHRASE = {
    "linux": "Saint detected Linux.",
    "windows": "Saint detected Windows.",
    "macos": "Saint detected macOS on Apple Silicon.",
    "unknown": UNKNOWN_PHRASE,
}


def simulate(name):
    plat = {"linux": "Linux", "windows": "Windows", "macos": "Darwin",
            "unknown": "Plan9"}[name]
    return oslayer.detect(
        platform_system=plat,
        machine="arm64" if name == "macos" else "x86_64",
        env={}, which=lambda n: None, run=lambda a: None,
        read_text=lambda p: None)


SENSORS = {name: simulate(name) for name in ("linux", "windows", "macos", "unknown")}


def menu_number(fid):
    return str(next(i for i, (name, _) in enumerate(cli_ui.EXPERT_FEATURES, 1)
                    if name == fid))


def back_number():
    return str(len(cli_ui.EXPERT_FEATURES) + 1)


def make_ui_deps(sensor):
    plan = {
        "hardware": {}, "cpu": {}, "memory": {}, "models_found": 0,
        "chosen_model": {}, "actions": [], "notes": [],
        "os_notes": oslayer.engine_notes(sensor, ("hard_memory_cap",)),
    }
    return cli_ui.CliUiDeps(plan_fn=lambda: plan, os_sensor=sensor)


class TurboQuantReportTests(unittest.TestCase):
    def test_reuses_stacker_applicability_for_every_known_engine(self):
        report = turboquant.build_report(sensor=SENSORS["linux"])
        rows = {row["engine"]: row for row in report["engines"]}
        self.assertEqual(list(rows), list(upgrade_stacker.engines()))
        for name in upgrade_stacker.engines():
            ap = upgrade_stacker.applicability(name, "turboquant_kv")
            row = rows[name]
            self.assertEqual(row["verdict"], ap["verdict"], name)
            self.assertEqual(row["reason"], ap["reason"], name)
            self.assertIn(ap["verdict"], ("supported", "not supported", "unknown"))
            self.assertTrue(row["changes_output"], name)
            self.assertTrue(row["opt_in"], name)

    def test_verdicts_match_recorded_stack_facts_without_inventing_support(self):
        rows = {row["engine"]: row["verdict"]
                for row in turboquant.build_report(sensor=SENSORS["linux"])["engines"]}
        self.assertEqual(rows["atomic-llama-cpp-turboquant"], "supported")
        self.assertEqual(rows["llama.cpp"], "not supported")
        self.assertEqual(rows["llama.cpp-crossover"], "not supported")
        for name in ("qwengine", "basalt", "vllm", "sglang"):
            self.assertEqual(rows[name], "unknown", name)

    def test_read_only_opt_in_and_no_speedup_claim(self):
        report = turboquant.build_report(sensor=SENSORS["linux"])
        self.assertTrue(report["changes_output"])
        self.assertTrue(report["opt_in"])
        self.assertTrue(report["stock_weights_only"])
        self.assertTrue(report["read_only"])
        self.assertFalse(report["applied"])
        self.assertTrue(report["started_nothing"])
        self.assertTrue(report["changed_nothing"])
        self.assertIsNone(report["measured_speedup"])
        text = turboquant.render_text(report)
        self.assertIn("changes output", text)
        self.assertIn("opt-in", text)
        self.assertIn("no measured speedup is claimed", text)

    def test_unknown_method_data_is_not_invented(self):
        with mock.patch.object(upgrade_stacker, "VERDICTS", ("supported",)):
            report = turboquant.build_report(sensor=SENSORS["linux"])
        for row in report["engines"]:
            self.assertIn(row["verdict"], ("supported", "unknown"))

    def test_no_em_or_en_dashes(self):
        for name, sensor in SENSORS.items():
            text = turboquant.render_text(turboquant.build_report(sensor=sensor))
            self.assertNotIn("\u2014", text)
            self.assertNotIn("\u2013", text)


class TurboQuantOsTests(unittest.TestCase):
    def test_per_os_explanation_names_detected_os_and_differences(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                report = turboquant.build_report(sensor=sensor)
                text = turboquant.render_text(report)
                self.assertIn(DETECTED_PHRASE[name], text)
                for label in ("Linux:", "Windows:", "macOS:"):
                    self.assertIn(label, report["os_explanation"])
                self.assertIn("simulated only", report["os_explanation"])
                self.assertEqual(report["os"], name)
                self.assertEqual(report["os_confirmed"], name != "unknown")
                if name == "unknown":
                    self.assertIn(UNKNOWN_PHRASE, report["os_explanation"].splitlines())
                    self.assertIn(UNKNOWN_PHRASE, text)

    def test_non_dict_sensor_fails_safe_to_unknown(self):
        report = turboquant.build_report(sensor=None)
        self.assertIn(report["os"], ("linux", "windows", "macos", "unknown"))
        with mock.patch.object(oslayer, "detect", return_value="not a dict"):
            report = turboquant.build_report()
        self.assertEqual(report["os"], "unknown")
        self.assertFalse(report["os_confirmed"])
        self.assertIn(UNKNOWN_PHRASE, turboquant.render_text(report))


class TurboQuantCliTests(unittest.TestCase):
    def test_cli_text_and_json_output(self):
        for name, sensor in SENSORS.items():
            for flag in ([], ["--json"]):
                with self.subTest(platform=name, flag=flag):
                    out = io.StringIO()
                    with mock.patch.object(oslayer, "detect", return_value=sensor), \
                            contextlib.redirect_stdout(out):
                        rc = cli.main(["turboquant", *flag])
                    self.assertEqual(rc, 0)
                    text = out.getvalue()
                    self.assertNotIn("\u2014", text)
                    self.assertNotIn("\u2013", text)
                    self.assertIn(DETECTED_PHRASE[name], text)
                    if flag:
                        data = json.loads(text)
                        self.assertEqual(data["os"], name)
                        self.assertEqual(len(data["engines"]), len(upgrade_stacker.engines()))
                        self.assertTrue(data["changes_output"])
                        self.assertTrue(data["opt_in"])
                    else:
                        for row in turboquant.build_report(sensor=sensor)["engines"]:
                            self.assertIn("%s: %s" % (row["engine"], row["verdict"]), text)
                            self.assertIn(row["reason"], text)
                    if name == "unknown":
                        self.assertIn(UNKNOWN_PHRASE, text)

    def test_usage_error_os_notes_cover_turboquant(self):
        for name, sensor in SENSORS.items():
            with mock.patch.object(oslayer, "detect", return_value=sensor):
                notes = cli.usage_error_os_notes(["turboquant"])
            self.assertIn(DETECTED_PHRASE[name], notes)
            for label in ("Linux:", "Windows:", "macOS:"):
                self.assertIn(label, notes)
            if name == "unknown":
                self.assertIn(UNKNOWN_PHRASE, notes)


class TurboQuantCliUiTests(unittest.TestCase):
    def test_expert_entry_lists_and_prints_report(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                out = io.StringIO()
                stdin = io.StringIO("1\n%s\n%s\n4\n" % (menu_number("turboquant"), back_number()))
                ui = cli_ui.CliUi(stdin=stdin, stdout=out, stderr=io.StringIO(),
                                  deps=make_ui_deps(sensor), is_tty=lambda: True)
                rc = ui.run()
                text = out.getvalue()
                self.assertEqual(rc, 0)
                self.assertIn("TurboQuant KV support per engine (read-only, changes output, opt-in)", text)
                self.assertIn("TurboQuant KV support per engine (read-only report)", text)
                self.assertIn(DETECTED_PHRASE[name], text)
                for label in ("Linux:", "Windows:", "macOS:"):
                    self.assertIn(label, text)
                if name == "unknown":
                    self.assertIn(UNKNOWN_PHRASE, text)


class TurboQuantGuardrailTests(unittest.TestCase):
    def test_module_has_no_delete_calls_or_execution_primitives(self):
        path = os.path.join(SRC, "saint_observer", "turboquant.py")
        with open(path, encoding="utf-8") as f:
            src = f.read()
        self.assertEqual(guardrails.python_delete_calls(src), [])
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = {node.module.split(".")[0]}
            else:
                continue
            self.assertFalse(names & {"subprocess", "socket", "urllib", "http", "shutil"})


if __name__ == "__main__":
    unittest.main()
