"""Tests for the read-only saint-tuner batch-tuning command and CLI UI entry.

The command reuses batch_tuning.suggest on explicit core counts and offload
state, optionally reading Linux CPU topology when core counts are omitted.
It never starts an engine, restarts a server, applies a setting, edits
weights, or invents core counts. Scratch folders stay under TMPDIR and are
logged to stderr, never deleted.
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_tmproot  # noqa: F401,E402  keeps any temp folders under TMPDIR
from saint_observer import batch_tuning, cli, cli_ui, oslayer  # noqa: E402

UNKNOWN_PHRASE = ("Saint could not confirm support on this machine, so it "
                  "will not recommend this.")


def simulate(os_name):
    plat = {"linux": "Linux", "windows": "Windows", "macos": "Darwin",
            "unknown": "Plan9"}[os_name]
    return oslayer.detect(
        platform_system=plat,
        machine="arm64" if os_name == "macos" else "x86_64",
        env={}, which=lambda n: None, run=lambda a: None,
        read_text=lambda p: None)


SENSORS = {name: simulate(name) for name in ("linux", "windows", "macos", "unknown")}

HYBRID_TOPO = {
    "logical_cpus": 20, "physical_cores": 14, "p_cores": 6, "e_cores": 8,
    "is_hybrid": True, "source": "intel_hybrid", "numa_nodes": ["0-19"],
}

EMPTY_TOPO = {
    "logical_cpus": 0, "physical_cores": 0, "p_cores": 0, "e_cores": 0,
    "is_hybrid": False, "source": "uniform", "numa_nodes": [],
}


def args_for(p_cores=None, e_cores=None, offload=None, current_flash_attn=None,
             json=False):
    return types.SimpleNamespace(
        p_cores=p_cores, e_cores=e_cores, offload=offload,
        current_flash_attn=current_flash_attn, json=json)


def run_cmd(args, sensor, topo_fn=None):
    out, err = io.StringIO(), io.StringIO()
    rc = batch_tuning.cmd_batch_tuning(
        args, sensor=sensor, topo_fn=topo_fn, out=out, err=err)
    return rc, out.getvalue(), err.getvalue()


def run_cli(argv, sensor):
    out, err = io.StringIO(), io.StringIO()
    with mock.patch.object(oslayer, "detect", return_value=sensor), \
            mock.patch.object(batch_tuning.cpu_topology, "detect",
                              return_value=HYBRID_TOPO) as detect_topo, \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = cli.main(argv)
        except SystemExit as exc:
            rc = exc.code
    return rc, out.getvalue(), err.getvalue(), detect_topo


class ParserAndDescribe(unittest.TestCase):
    def test_parser_and_describe_manifest_include_batch_tuning(self):
        parser = cli.build_parser("saint-tuner")
        actions = next(action for action in parser._actions
                       if action.dest == "command")
        command = actions.choices["batch-tuning"]
        flags = {option for action in command._actions
                 for option in action.option_strings}
        self.assertLessEqual({"--p-cores", "--e-cores", "--offload", "--json"},
                             flags)
        from saint_observer.describe import build_manifest
        manifest = build_manifest(parser)
        self.assertIn("batch-tuning", {
            entry["name"] for entry in manifest["subcommands"]})
        codes = {entry["code"]: entry["subcommands"]
                 for entry in manifest["exit_codes"]}
        self.assertIn("batch-tuning", codes[0])
        self.assertIn("batch-tuning", codes[2])


class OsExplanationTests(unittest.TestCase):
    def test_detected_os_and_differences(self):
        for name, phrase in (("linux", "Saint detected Linux."),
                             ("windows", "Saint detected Windows."),
                             ("macos", "Saint detected macOS")):
            with self.subTest(os=name):
                text = batch_tuning.os_explanation(SENSORS[name])
                self.assertIn(phrase, text)
                for label in ("Linux", "Windows", "macOS"):
                    self.assertIn(label, text)
                self.assertNotIn(UNKNOWN_PHRASE, text)
                self.assertNotIn("\u2014", text)
                self.assertNotIn("\u2013", text)

    def test_unknown_os_prints_exact_unconfirmed_phrase(self):
        text = batch_tuning.os_explanation(SENSORS["unknown"])
        self.assertEqual(text.splitlines()[1], UNKNOWN_PHRASE)
        self.assertEqual(oslayer.UNKNOWN_PHRASE, UNKNOWN_PHRASE)
        for label in ("Linux", "Windows", "macOS"):
            self.assertIn(label, text)
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)


class CommandTests(unittest.TestCase):
    def test_explicit_inputs_produce_labeled_candidates_without_topology(self):
        def forbidden_topo():
            raise AssertionError("topology must not be read when both core counts are given")
        rc, out, err = run_cmd(
            args_for(6, 8, "cpu_experts"), SENSORS["linux"], topo_fn=forbidden_topo)
        self.assertEqual(rc, 0, err)
        self.assertIn("output-neutral", out)
        self.assertIn("--batch-size", out)
        self.assertIn("--ubatch-size", out)
        self.assertIn("--threads 6 --threads-batch 6", out)
        self.assertIn("Flash attention label: output-neutral, identity-checked.", out)
        self.assertIn("Saint detected Linux.", out)
        self.assertIn("no measured speedup is claimed", out)
        self.assertNotIn(UNKNOWN_PHRASE, out)

    def test_gpu_offload_keeps_two_batch_candidates_and_fa_toggle(self):
        rc, out, _ = run_cmd(args_for(6, 8, "gpu"), SENSORS["linux"])
        self.assertEqual(rc, 0)
        self.assertIn("3 candidates after pruning", out)
        self.assertIn("candidate 3 [output-neutral, identity-checked]: --flash-attn on", out)

    def test_missing_offload_explains_needs_and_prints_os(self):
        rc, out, err = run_cmd(args_for(6, 8, None), SENSORS["linux"])
        self.assertEqual(rc, 0, err)
        self.assertIn("Inputs needed:", out)
        self.assertIn("--offload gpu|partial|cpu_experts", out)
        self.assertIn("Missing: --offload gpu|partial|cpu_experts.", out)
        self.assertIn("Saint detected Linux.", out)
        self.assertNotIn("candidate 1", out)

    def test_linux_reads_cpu_topology_when_core_counts_missing(self):
        rc, out, _ = run_cmd(args_for(None, None, "partial"), SENSORS["linux"],
                             topo_fn=lambda: HYBRID_TOPO)
        self.assertEqual(rc, 0)
        self.assertIn("CPU topology from Linux /sys: 6 P-core(s), 8 E-core(s)", out)
        self.assertIn("Inputs: 6 P-core(s), 8 E-core(s), offload=partial.", out)

    def test_unreadable_linux_topology_never_invents_counts(self):
        rc, out, err = run_cmd(args_for(None, None, "gpu"), SENSORS["linux"],
                               topo_fn=lambda: EMPTY_TOPO)
        self.assertEqual(rc, 0, err)
        self.assertIn("CPU topology could not be read from Linux /sys", out)
        self.assertIn("Inputs needed:", out)
        self.assertIn("Saint detected Linux.", out)
        self.assertNotIn("candidate 1", out)

    def test_non_linux_os_does_not_read_linux_topology(self):
        def forbidden_topo():
            raise AssertionError("cpu_topology.detect is Linux only")
        for name in ("windows", "macos", "unknown"):
            with self.subTest(os=name):
                rc, out, _ = run_cmd(args_for(None, None, "gpu"), SENSORS[name],
                                     topo_fn=forbidden_topo)
                self.assertEqual(rc, 0)
                self.assertIn("Inputs needed:", out)
                self.assertNotIn("Inputs: 6 P-core(s)", out)
                for label in ("Linux", "Windows", "macOS"):
                    self.assertIn(label, out)

    def test_unknown_os_prints_exact_phrase_once(self):
        rc, out, _ = run_cmd(args_for(6, 8, "cpu_experts"), SENSORS["unknown"])
        self.assertEqual(rc, 0)
        self.assertEqual(out.count(UNKNOWN_PHRASE), 1)
        self.assertIn("Linux", out)
        self.assertIn("Windows", out)
        self.assertIn("macOS", out)

    def test_current_flash_attn_on_omits_fa_toggle(self):
        rc, out, _ = run_cmd(args_for(6, 8, "gpu", current_flash_attn="on"),
                             SENSORS["linux"])
        self.assertEqual(rc, 0)
        candidate_lines = [line for line in out.splitlines()
                           if line.startswith("candidate ")]
        self.assertTrue(candidate_lines)
        self.assertTrue(all("--flash-attn" not in line
                            for line in candidate_lines))

    def test_invalid_values_exit_2_with_os_explanation(self):
        for bad in (args_for(0, 8, "gpu"), args_for(6, -1, "gpu"),
                    args_for(6, 8, "sideways")):
            for name, sensor in SENSORS.items():
                with self.subTest(bad=bad, os=name):
                    rc, _out, err = run_cmd(bad, sensor)
                    self.assertEqual(rc, 2)
                    self.assertIn("error:", err)
                    if name == "unknown":
                        self.assertIn(UNKNOWN_PHRASE, err)
                    else:
                        self.assertIn("Saint detected", err)
                    for label in ("Linux", "Windows", "macOS"):
                        self.assertIn(label, err)

    def test_json_report(self):
        rc, out, _ = run_cmd(args_for(6, 8, "cpu_experts", json=True),
                             SENSORS["linux"])
        self.assertEqual(rc, 0)
        data = json.loads(out)
        self.assertEqual(data["label"], "output-neutral")
        self.assertEqual(data["fa_label"], "output-neutral, identity-checked")
        self.assertIsNone(data["measured_speedup"])
        self.assertTrue(data["read_only"])
        self.assertFalse(data["applied"])
        self.assertTrue(data["inputs_ready"])
        self.assertEqual(data["os"], "linux")
        self.assertIn("Saint detected Linux.", data["os_explanation"])
        self.assertEqual(len(data["suggestion"]["candidates"]), 3)

    def test_cli_usage_errors_exit_2_and_print_os_notes(self):
        for argv in (["batch-tuning", "--p-cores", "nope"],
                     ["batch-tuning", "--p-cores", "0", "--e-cores", "8", "--offload", "gpu"],
                     ["batch-tuning", "--offload", "sideways"],
                     ["batch-tuning", "--nope"]):
            for name, sensor in SENSORS.items():
                with self.subTest(argv=argv, os=name):
                    rc, _out, err, _topo = run_cli(argv, sensor)
                    self.assertEqual(rc, 2)
                    self.assertIn("error:", err)
                    self.assertNotIn("Traceback", err)
                    if name == "unknown":
                        self.assertIn(UNKNOWN_PHRASE, err)
                    for label in ("Linux", "Windows", "macOS"):
                        self.assertIn(label, err)

    def test_cli_main_happy_path_and_temp_dir_logged_to_stderr(self):
        tmp = tempfile.mkdtemp(prefix="batch-tuning-cli-", dir=os.environ["TMPDIR"])
        print("PERSISTENT_BATCH_TUNING_TEST_PATH=%s" % tmp, file=sys.stderr)
        self.assertTrue(os.path.isdir(tmp))
        rc, out, err, _topo = run_cli(
            ["batch-tuning", "--p-cores", "6", "--e-cores", "8",
             "--offload", "cpu_experts"], SENSORS["linux"])
        self.assertEqual(rc, 0, err)
        self.assertIn("output-neutral, identity-checked", out)
        self.assertIn("Saint detected Linux.", out)


class CliUiEntryTests(unittest.TestCase):
    def _ui(self, answers, sensor):
        out = io.StringIO()
        ui = cli_ui.CliUi(
            stdin=io.StringIO("".join(a + "\n" for a in answers)),
            stdout=out, stderr=io.StringIO(),
            deps=cli_ui.CliUiDeps(plan_fn=lambda: {}, os_sensor=sensor),
            is_tty=lambda: True)
        ui.show_batch_tuning()
        return out.getvalue()

    def test_blank_answers_explain_needs_and_os(self):
        text = self._ui(["", "", "", "n"], SENSORS["linux"])
        self.assertIn("Inputs needed:", text)
        self.assertIn("Saint detected Linux.", text)

    def test_explicit_answers_run_suggest(self):
        with mock.patch.object(batch_tuning.cpu_topology, "detect",
                               side_effect=AssertionError("no topology needed")):
            text = self._ui(["cpu_experts", "6", "8", "n"], SENSORS["linux"])
        self.assertIn("--threads 6 --threads-batch 6", text)
        self.assertIn("output-neutral, identity-checked", text)

    def test_invalid_integer_prints_error_and_os_notes(self):
        text = self._ui(["gpu", "abc", "8", "n"], SENSORS["unknown"])
        self.assertIn("error:", text)
        self.assertIn(UNKNOWN_PHRASE, text)

    def test_invalid_offload_prints_error_and_os_notes(self):
        text = self._ui(["sideways", "6", "8", "n"], SENSORS["linux"])
        self.assertIn("error:", text)
        self.assertIn("Saint detected Linux.", text)


if __name__ == "__main__":
    unittest.main()
