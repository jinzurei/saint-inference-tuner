"""Tests for the read-only upgrade stacker CLI (saint-tuner upgrade-stacker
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
from saint_observer import cli, cli_ui, guardrails, oslayer, upgrade_stacker, upgrade_stacker_cli  # noqa: E402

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


def run_command(argv, sensor):
    out = io.StringIO()
    err = io.StringIO()
    with mock.patch.object(oslayer, "detect", return_value=sensor), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli.main(["upgrade-stacker", *argv])
    return rc, out.getvalue(), err.getvalue()


class UpgradeStackerMatrixTests(unittest.TestCase):
    def test_matrix_mode_prints_applicability_and_combinations(self):
        rc, out, err = run_command(["--engine", "llama.cpp"], SENSORS["linux"])
        self.assertEqual(rc, 0, err)
        self.assertIn("applicability", out)
        self.assertIn("Stackable combinations:", out)
        for entry in upgrade_stacker.applicability_matrix("llama.cpp"):
            self.assertIn("%s: %s" % (entry["method"], entry["verdict"]), out)
            self.assertIn(entry["reason"], out)
        combos = upgrade_stacker.stackable_combinations("llama.cpp")
        self.assertIn("output-neutral stack: %s"
                      % ", ".join(combos["neutral_stack"]), out)
        self.assertIn("full stack", out)

    def test_matrix_mode_marks_output_changing_methods(self):
        rc, out, err = run_command(["--engine", "llama.cpp"], SENSORS["linux"])
        self.assertEqual(rc, 0, err)
        self.assertIn("quantization: supported (changes output, opt-in)", out)
        self.assertIn("prefix_reuse: supported (output-neutral)", out)

    def test_matrix_json_round_trip(self):
        rc, out, err = run_command(["--engine", "qwengine", "--json"],
                                   SENSORS["linux"])
        self.assertEqual(rc, 0, err)
        data = json.loads(out)
        self.assertEqual(data["mode"], "matrix")
        self.assertEqual(data["engine"], "qwengine")
        self.assertEqual(len(data["methods"]), len(upgrade_stacker.methods()))
        for row, entry in zip(data["methods"],
                              upgrade_stacker.applicability_matrix("qwengine")):
            self.assertEqual(row["verdict"], entry["verdict"])
        self.assertEqual(data["combinations"],
                         upgrade_stacker.stackable_combinations("qwengine"))

    def test_unknown_engine_fails_safe_without_inventing_support(self):
        rc, out, err = run_command(["--engine", "no-such-engine"],
                                   SENSORS["linux"])
        self.assertEqual(rc, 0, err)
        for entry in upgrade_stacker.applicability_matrix("no-such-engine"):
            self.assertIn("%s: unknown" % entry["method"], out)
        self.assertIn("not in Saint's adapter registry", out)

    def test_matrix_text_mentions_no_verified_claims(self):
        rc, out, err = run_command(["--engine", "llama.cpp"], SENSORS["linux"])
        self.assertEqual(rc, 0, err)
        body = out.split("Nothing above is labeled verified", 1)[0]
        self.assertNotIn("verified", body)
        self.assertIn("Nothing above is labeled verified", out)
        self.assertIn("Stock weights only.", out)


class UpgradeStackerStackTests(unittest.TestCase):
    def test_stack_mode_prints_stack_result(self):
        rc, out, err = run_command(
            ["--engine", "llama.cpp-crossover",
             "--methods", "prefix_reuse,speculative_drafting"],
            SENSORS["linux"])
        self.assertEqual(rc, 0, err)
        self.assertIn("upgrade stack for llama.cpp-crossover (ok)", out)
        self.assertIn("prefix_reuse", out)
        self.assertIn("speculative_drafting", out)
        self.assertIn("stack changes output: no", out)

    def test_stack_mode_marks_output_changing_methods(self):
        rc, out, err = run_command(
            ["--engine", "llama.cpp", "--methods", "quantization,prefix_reuse"],
            SENSORS["linux"])
        self.assertEqual(rc, 0, err)
        self.assertIn("quantization", out)
        self.assertIn(", changes output", out)
        self.assertIn("stack changes output: yes", out)

    def test_stack_mode_reports_conflicts_instead_of_a_number(self):
        rc, out, err = run_command(
            ["--engine", "llama.cpp",
             "--methods", "kv_cache_type,attention_variant"],
            SENSORS["linux"])
        self.assertEqual(rc, 0, err)
        self.assertIn("not stackable as requested", out)
        self.assertIn("conflict: kv_cache_type and attention_variant", out)

    def test_stack_json_contains_stack_result(self):
        rc, out, err = run_command(
            ["--engine", "basalt", "--methods", "expert_cache",
             "--json"], SENSORS["linux"])
        self.assertEqual(rc, 0, err)
        data = json.loads(out)
        self.assertEqual(data["mode"], "stack")
        result = upgrade_stacker.stack("basalt", ["expert_cache"])
        self.assertEqual(data["stack"]["applied"], result["applied"])
        self.assertEqual(data["stack"]["skipped"], result["skipped"])

    def test_stack_mode_never_labels_anything_verified(self):
        rc, out, err = run_command(
            ["--engine", "llama.cpp-crossover",
             "--methods", "expert_cache,prefix_reuse"], SENSORS["linux"])
        self.assertEqual(rc, 0, err)
        body = out.split("Nothing above is labeled verified", 1)[0]
        self.assertNotIn("[verified", body)
        self.assertNotIn("label\": \"verified\"", body)
        self.assertIn("no speed factor supplied", out)
        self.assertIn("Nothing above is labeled verified", out)


class UpgradeStackerUsageErrorTests(unittest.TestCase):
    def test_missing_engine_explains_needs_and_exits_2(self):
        rc, out, err = run_command([], SENSORS["linux"])
        self.assertEqual(rc, 2)
        self.assertIn("Missing required input: --engine NAME.", err)
        self.assertIn("--engine NAME", err)
        self.assertIn("Saint detected Linux.", err)
        for label in ("Linux:", "Windows:", "macOS:"):
            self.assertIn(label, err)
        self.assertEqual(out, "")

    def test_missing_engine_does_not_invent_an_engine(self):
        for name, sensor in SENSORS.items():
            rc, out, err = run_command([], sensor)
            self.assertEqual(rc, 2, name)
            for engine in upgrade_stacker.engines():
                self.assertNotIn("%s:" % engine, out)
            self.assertIn(DETECTED_PHRASE[name], err)

    def test_unknown_method_id_exits_2(self):
        rc, out, err = run_command(
            ["--engine", "llama.cpp", "--methods", "prefix_reuse,bogus"],
            SENSORS["linux"])
        self.assertEqual(rc, 2)
        self.assertIn("unknown method", err)
        self.assertIn("Saint detected Linux.", err)

    def test_usage_error_os_notes_cover_upgrade_stacker(self):
        for name, sensor in SENSORS.items():
            with mock.patch.object(oslayer, "detect", return_value=sensor):
                notes = cli.usage_error_os_notes(["upgrade-stacker"])
            self.assertIn(DETECTED_PHRASE[name], notes)
            for label in ("Linux:", "Windows:", "macOS:"):
                self.assertIn(label, notes)
            if name == "unknown":
                self.assertIn(UNKNOWN_PHRASE, notes)


class UpgradeStackerOsTests(unittest.TestCase):
    def test_per_os_output_names_detected_os_and_differences(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                rc, out, err = run_command(["--engine", "llama.cpp"], sensor)
                self.assertEqual(rc, 0, err)
                self.assertIn(DETECTED_PHRASE[name], out)
                for label in ("Linux:", "Windows:", "macOS:"):
                    self.assertIn(label, out)
                if name == "unknown":
                    self.assertIn(UNKNOWN_PHRASE, out)

    def test_no_em_or_en_dashes_in_any_output(self):
        for name, sensor in SENSORS.items():
            for argv in (["--engine", "llama.cpp"],
                         ["--engine", "llama.cpp", "--methods",
                          "quantization,prefix_reuse", "--json"]):
                with self.subTest(platform=name, argv=argv):
                    rc, out, err = run_command(argv, sensor)
                    self.assertEqual(rc, 0, err)
                    self.assertNotIn("\u2014", out)
                    self.assertNotIn("\u2013", out)
                    self.assertNotIn("\u2014", err)
                    self.assertNotIn("\u2013", err)


class UpgradeStackerCliUiTests(unittest.TestCase):
    def test_expert_entry_matrix_and_stack_paths(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name, path="matrix"):
                out = io.StringIO()
                stdin = io.StringIO("1\n%s\nllama.cpp\n\n%s\n4\n"
                                    % (menu_number("upgrade-stacker"),
                                       back_number()))
                ui = cli_ui.CliUi(stdin=stdin, stdout=out,
                                  stderr=io.StringIO(),
                                  deps=make_ui_deps(sensor),
                                  is_tty=lambda: True)
                rc = ui.run()
                text = out.getvalue()
                self.assertEqual(rc, 0)
                self.assertIn("Upgrade stacker (caller-supplied engine, "
                              "read-only, stock weights)", text)
                self.assertIn("applicability", text)
                self.assertIn(DETECTED_PHRASE[name], text)
            with self.subTest(platform=name, path="stack"):
                out = io.StringIO()
                stdin = io.StringIO("1\n%s\nllama.cpp\nprefix_reuse\n%s\n4\n"
                                    % (menu_number("upgrade-stacker"),
                                       back_number()))
                ui = cli_ui.CliUi(stdin=stdin, stdout=out,
                                  stderr=io.StringIO(),
                                  deps=make_ui_deps(sensor),
                                  is_tty=lambda: True)
                rc = ui.run()
                text = out.getvalue()
                self.assertEqual(rc, 0)
                self.assertIn("upgrade stack for llama.cpp", text)
                self.assertIn(DETECTED_PHRASE[name], text)


class UpgradeStackerGuardrailTests(unittest.TestCase):
    def test_module_has_no_delete_calls_or_execution_primitives(self):
        path = os.path.join(SRC, "saint_observer", "upgrade_stacker_cli.py")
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
