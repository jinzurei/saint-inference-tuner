"""Read-only CLI and expert-menu tests for Update 2 items 30 and 32."""
import contextlib
import io
import json
import os
import struct
import sys
import tempfile
import types
import unittest
from unittest import mock

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_tmproot  # noqa: F401,E402
from saint_observer import cli, cli_ui, gguf_bytes as gb, loop_drafting_cli, oslayer  # noqa: E402

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE
DETECTED = {
    "linux": "Saint detected Linux.",
    "windows": "Saint detected Windows.",
    "macos": "Saint detected macOS on Apple Silicon.",
}


def simulate(os_name, arch="x86_64"):
    platform_system = {"linux": "Linux", "windows": "Windows",
                       "macos": "Darwin", "unknown": "Plan9"}[os_name]
    return oslayer.detect(platform_system=platform_system, machine=arch, env={},
                          which=lambda n: None, run=lambda a: None,
                          read_text=lambda p: None)


SENSORS = {
    "linux": simulate("linux"),
    "windows": simulate("windows"),
    "macos": simulate("macos", arch="arm64"),
    "unknown": simulate("unknown"),
}

LOOPED_META = {
    "general.architecture": (8, "inkling2_loop"),
    "inkling2_loop.block_count": (4, 4),
    "inkling2_loop.loop.start": (4, 1),
    "inkling2_loop.loop.end": (4, 3),
    "inkling2_loop.loop.count": (4, 2),
}
PLAIN_META = {
    "general.architecture": (8, "qwen3moe"),
    "qwen3moe.block_count": (4, 2),
}


def _write_string(handle, text):
    raw = text.encode("utf-8")
    handle.write(struct.pack("<Q", len(raw)))
    handle.write(raw)


def _write_gguf(path, metadata):
    tensors = [("blk.0.ffn_up_exps.weight", 100), ("blk.1.ffn_up_exps.weight", 100)]
    with open(path, "xb") as handle:
        handle.write(gb.GGUF_MAGIC)
        handle.write(struct.pack("<I", 3))
        handle.write(struct.pack("<Q", len(tensors)))
        handle.write(struct.pack("<Q", len(metadata)))
        for key, (vt, value) in metadata.items():
            _write_string(handle, key)
            handle.write(struct.pack("<I", vt))
            if vt == 8:
                _write_string(handle, value)
            else:
                handle.write(struct.pack("<I", value))
        offset = 0
        for name, size in tensors:
            _write_string(handle, name)
            handle.write(struct.pack("<I", 1))
            handle.write(struct.pack("<Q", size // 4))
            handle.write(struct.pack("<I", 0))
            handle.write(struct.pack("<Q", offset))
            offset += size
        header_end = handle.tell()
        alignment = 32
        handle.write(b"\0" * ((alignment - header_end % alignment) % alignment))
        handle.write(b"\0" * offset)
    return path


class LoopDraftingCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="saint-loop-drafting-",
                                    dir=os.environ.get("TMPDIR"))
        print("PERSISTENT_LOOP_DRAFTING_TEMP_PATH=%s" % self.tmp,
              file=sys.stderr, flush=True)

    def _write_json(self, name, data):
        path = os.path.join(self.tmp, name)
        with open(path, "x", encoding="utf-8") as handle:
            json.dump(data, handle)
        return path

    def _args(self, **kwargs):
        base = {"inputs": None, "gguf": None, "looped": False,
                "not_looped": False, "json": False}
        base.update(kwargs)
        return types.SimpleNamespace(**base)

    def _run_cli(self, argv, sensor):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(oslayer, "detect", return_value=sensor), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def _assert_os_notes(self, text, os_name):
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)
        for label in ("Linux", "Windows", "macOS"):
            self.assertIn(label, text)
        if os_name == "unknown":
            self.assertIn(UNKNOWN_PHRASE, text)
        else:
            self.assertIn(DETECTED[os_name], text)

    def test_missing_inputs_exit_2_with_os_notes(self):
        out, err = io.StringIO(), io.StringIO()
        rc = loop_drafting_cli.cmd_loop_drafting(
            self._args(), sensor=SENSORS["linux"], out=out, err=err)
        self.assertEqual(rc, 2)
        self.assertEqual(out.getvalue(), "")
        self.assertIn("Inputs needed", err.getvalue())
        self._assert_os_notes(err.getvalue(), "linux")

    def test_pass_agreement_probe_recommends_and_falls_back(self):
        path = self._write_json("agreement.json", {
            "pass_agreement": {
                "draft_runs": [[1, 2, 3, 4, 5], [10, 20, 30, 40, 50]],
                "full_runs": [[1, 2, 3, 4, 5], [10, 20, 99, 40, 50]],
                "proposed_p": 1,
                "threshold": 0.85,
            }
        })
        report = loop_drafting_cli.build_report(self._args(inputs=path), SENSORS["linux"])
        section = report["pass_agreement"]
        self.assertTrue(section["planner_recommend"])
        self.assertEqual(section["draft_passes"], 1)
        self.assertEqual(section["label"],
                         "draft only, every kept token verified at full depth")
        text = loop_drafting_cli.render_text(report)
        self.assertIn("Pass-p agreement probe (Update 2 item 30)", text)
        self.assertIn("Overall token agreement: 0.9000", text)
        self.assertIn("Update 3", text)

        low = self._write_json("agreement-low.json", {
            "pass_agreement": {
                "draft_runs": [[1, 2, 3, 4]],
                "full_runs": [[1, 9, 8, 7]],
                "proposed_p": 1,
            }
        })
        report_low = loop_drafting_cli.build_report(self._args(inputs=low), SENSORS["linux"])
        self.assertFalse(report_low["pass_agreement"]["planner_recommend"])
        self.assertIsNone(report_low["pass_agreement"]["draft_passes"])
        self.assertIn("n-gram", loop_drafting_cli.render_text(report_low))

    def test_shorter_draft_defaults_for_looped_non_looped_and_gguf(self):
        looped_path = _write_gguf(os.path.join(self.tmp, "looped.gguf"), LOOPED_META)
        plain_path = _write_gguf(os.path.join(self.tmp, "plain.gguf"), PLAIN_META)
        with open(looped_path, "rb") as handle:
            before = handle.read()

        report_looped = loop_drafting_cli.build_report(
            self._args(gguf=looped_path), SENSORS["linux"])
        self.assertTrue(report_looped["shorter_drafts"]["looped"])
        self.assertEqual(report_looped["shorter_drafts"]["k_set"], [0, 1, 2, 3])
        self.assertEqual(report_looped["shorter_drafts"]["max_verify_width"], 4)

        report_plain = loop_drafting_cli.build_report(
            self._args(gguf=plain_path), SENSORS["linux"])
        self.assertFalse(report_plain["shorter_drafts"]["looped"])
        self.assertEqual(report_plain["shorter_drafts"]["k_set"], [0, 1, 2, 3, 4, 5, 7])

        report_flag = loop_drafting_cli.build_report(
            self._args(looped=True), SENSORS["linux"])
        self.assertEqual(report_flag["shorter_drafts"]["k_set"], [0, 1, 2, 3])

        report_not = loop_drafting_cli.build_report(
            self._args(not_looped=True), SENSORS["linux"])
        self.assertEqual(report_not["shorter_drafts"]["k_set"], [0, 1, 2, 3, 4, 5, 7])

        with open(looped_path, "rb") as handle:
            self.assertEqual(handle.read(), before)

    def test_both_sections_in_one_inputs_file(self):
        path = self._write_json("both.json", {
            "pass_agreement": {
                "draft_runs": [[1, 2]],
                "full_runs": [[1, 2]],
            },
            "shorter_drafts": {"looped": True},
        })
        rc, out, err = self._run_cli(["loop-drafting", "--inputs", path], SENSORS["linux"])
        self.assertEqual(rc, 0, err)
        self.assertIn("Pass-p agreement probe", out)
        self.assertIn("Shorter-draft defaults for looped models", out)

    def test_os_explanations_and_unknown_os_withholds_recommendation(self):
        path = self._write_json("os-agreement.json", {
            "pass_agreement": {
                "draft_runs": [[1, 2, 3]],
                "full_runs": [[1, 2, 3]],
                "proposed_p": 1,
            },
            "shorter_drafts": {"looped": True},
        })
        for name, sensor in SENSORS.items():
            with self.subTest(os=name):
                rc, out, err = self._run_cli(["loop-drafting", "--inputs", path], sensor)
                self.assertEqual(rc, 0, err)
                self._assert_os_notes(out, name)
                if name == "unknown":
                    self.assertIn("No recommendation is made on this machine.", out)
                else:
                    self.assertIn("usable as a pass-1 drafter", out)

        rc, out, err = self._run_cli(
            ["loop-drafting", "--inputs", path, "--json"], SENSORS["unknown"])
        self.assertEqual(rc, 0, err)
        payload = json.loads(out)
        self.assertTrue(payload["recommendation_withheld"])
        self.assertEqual(payload["unsupported_notice"], UNKNOWN_PHRASE)
        self.assertFalse(payload["accepted_bounded_identity_claims"])
        self.assertFalse(payload["measured_speedup"])
        self.assertIn(UNKNOWN_PHRASE, payload["os_explanation"])

    def test_usage_and_input_errors_exit_2_with_os_notes(self):
        bad = self._write_json("bad.json", {"pass_agreement": {"draft_runs": [[-1]], "full_runs": [[1]]}})
        for name, sensor in SENSORS.items():
            with self.subTest(os=name):
                rc, out, err = self._run_cli(["loop-drafting", "--inputs", bad], sensor)
                self.assertEqual(rc, 2)
                self.assertEqual(out, "")
                self._assert_os_notes(err, name)

                rc, out, err = self._run_cli(
                    ["loop-drafting", "--looped", "--not-looped"], sensor)
                self.assertEqual(rc, 2)
                self._assert_os_notes(err, name)

    def test_parser_usage_error_includes_feature_notes(self):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(oslayer, "detect", return_value=SENSORS["unknown"]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                self.assertRaises(SystemExit) as cm:
            cli.main(["loop-drafting", "--unknown-flag"])
        self.assertEqual(cm.exception.code, 2)
        self._assert_os_notes(err.getvalue(), "unknown")
        self.assertIn("Inputs needed", err.getvalue())

    def test_help_has_examples_and_no_dashes(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as cm:
            cli.main(["loop-drafting", "--help"])
        self.assertEqual(cm.exception.code, 0)
        text = out.getvalue()
        self.assertIn("examples:", text)
        self.assertIn("saint-tuner loop-drafting --gguf", text)
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)

    def test_expert_entry_runs_pass_probe_and_k_set(self):
        path = self._write_json("ui.json", {
            "pass_agreement": {
                "draft_runs": [[1, 2, 3]],
                "full_runs": [[1, 2, 3]],
                "proposed_p": 1,
            },
        })
        plan = {"hardware": {}, "cpu": {}, "memory": {}, "models_found": 0,
                "chosen_model": {}, "actions": [], "notes": [], "os_notes": []}
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan, os_sensor=SENSORS["linux"])
        out = io.StringIO()
        ui = cli_ui.CliUi(stdin=io.StringIO("1\n%s\n" % path), stdout=out,
                          stderr=io.StringIO(), deps=deps, is_tty=lambda: True)
        ui.show_loop_drafting()
        text = out.getvalue()
        self.assertIn("Looped-model drafting OS notes", text)
        self.assertIn("Overall token agreement: 1.0000", text)
        self._assert_os_notes(text, "linux")

        out = io.StringIO()
        ui = cli_ui.CliUi(stdin=io.StringIO("3\ny\n"), stdout=out,
                          stderr=io.StringIO(), deps=deps, is_tty=lambda: True)
        ui.show_loop_drafting()
        text = out.getvalue()
        self.assertIn("Draft K set: 0, 1, 2, 3\n", text)
        self._assert_os_notes(text, "linux")

        out = io.StringIO()
        ui = cli_ui.CliUi(stdin=io.StringIO("3\nn\n"), stdout=out,
                          stderr=io.StringIO(), deps=deps, is_tty=lambda: True)
        ui.show_loop_drafting()
        text = out.getvalue()
        self.assertIn("Draft K set: 0, 1, 2, 3, 4, 5, 7\n", text)
        self._assert_os_notes(text, "linux")

    def test_unknown_os_recommendation_is_withheld_on_macos_and_windows_paths(self):
        for name in ("windows", "macos"):
            with self.subTest(os=name):
                out, err = io.StringIO(), io.StringIO()
                rc = loop_drafting_cli.cmd_loop_drafting(
                    self._args(looped=True), sensor=SENSORS[name], out=out, err=err)
                self.assertEqual(rc, 0, err.getvalue())
                self.assertIn("not recommended", out.getvalue())


if __name__ == "__main__":
    unittest.main()
