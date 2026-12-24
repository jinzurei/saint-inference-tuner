"""Tests for snapshot restore-proof: read-only original vs restored token comparison.

Covers the per-feature OS explanation on simulated Linux, Windows, macOS and
unknown platforms, the saint-tuner snapshot restore-proof CLI, and the CLI UI
expert menu entry. The comparison never contacts a server and never reads,
writes, or deletes snapshot files. Scratch folders go under TMPDIR and are
kept in place; nothing is deleted.
"""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_tmproot  # noqa: F401,E402  sets TMPDIR to the per-run test root
from saint_observer import cli, cli_ui, oslayer  # noqa: E402
from saint_observer import prefix_snapshot as ps  # noqa: E402

UNKNOWN_PHRASE = ("Saint could not confirm support on this machine, so it will "
                  "not recommend this.")
SIMULATED_NOTE = ("Runnable macOS and Windows commands are built and unit-tested; "
                  "live Mac/Windows GPU benchmarks are post-release.")

EXPECTED_PHRASE = {
    "linux": "Saint detected Linux.",
    "windows": "Saint detected Windows.",
    "macos": "Saint detected macOS on Apple Silicon.",
    "unknown": UNKNOWN_PHRASE,
}

OS_WORDS = ("Linux", "Windows", "macOS")


def simulate(name, arch=None, wsl=False):
    plat = {"linux": "Linux", "windows": "Windows", "macos": "Darwin",
            "unknown": "Haiku"}[name]
    if arch is None:
        arch = "arm64" if name == "macos" else "x86_64"
    version = "Linux version 6.6.0-microsoft (WSL)" if wsl else None
    return oslayer.detect(
        platform_system=plat, machine=arch, env={},
        which=lambda tool: None,
        read_text=lambda p: version if p == "/proc/version" else None)


SENSORS = {
    "linux": simulate("linux"),
    "windows": simulate("windows"),
    "macos": simulate("macos"),
    "unknown": simulate("unknown"),
}


def menu_number(fid):
    return str(next(i for i, (name, _) in enumerate(cli_ui.EXPERT_FEATURES, 1)
                    if name == fid))


def back_number():
    return str(len(cli_ui.EXPERT_FEATURES) + 1)


def run_ui(inputs, sensor):
    plan = {"hardware": {}, "cpu": {}, "memory": {}, "models_found": 0,
            "chosen_model": {}, "actions": [], "notes": [], "os_notes": []}
    deps = cli_ui.CliUiDeps(plan_fn=lambda: plan, os_sensor=sensor)
    out, err = io.StringIO(), io.StringIO()
    ui = cli_ui.CliUi(stdin=io.StringIO("".join(x + "\n" for x in inputs)),
                      stdout=out, stderr=err, deps=deps, is_tty=lambda: True)
    rc = ui.run()
    return rc, out.getvalue(), err.getvalue()


class RestoreProofOsExplanationTests(unittest.TestCase):
    """restore_proof_os_explanation per simulated OS."""

    def test_every_simulated_os(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                text = ps.restore_proof_os_explanation(sensor)
                self.assertTrue(text.startswith("OS notes: "))
                self.assertIn(EXPECTED_PHRASE[name], text)
                if name == "unknown":
                    self.assertEqual(text, "OS notes: " + UNKNOWN_PHRASE)
                    self.assertNotIn("Saint detected", text)
                else:
                    for word in OS_WORDS:
                        self.assertIn(word, text)
                    self.assertIn(SIMULATED_NOTE, text)
                    self.assertIn("token", text)

    def test_snapshot_describe_explains_benefits_and_recurrent_limit(self):
        result = {
            "status": "ok",
            "path": "snapshot.bin",
            "bytes": 128,
            "container": "llama-seq-state",
            "version": 4,
            "n_tokens": 2,
            "body_bytes": 108,
            "sha256": "abc123",
            "os_explanation": "OS notes: " + UNKNOWN_PHRASE,
        }
        text = ps.render_describe_text(result)
        self.assertIn("Why it helps:", text)
        self.assertIn("Pros:", text)
        self.assertIn("Cons:", text)
        self.assertIn("Technical details:", text)
        self.assertIn("Recurrent Gated-DeltaNet state: not confirmable", text)
        self.assertIn(UNKNOWN_PHRASE, text)

    def test_wsl_and_intel_mac_phrases(self):
        self.assertIn("Saint detected Linux under WSL.",
                      ps.restore_proof_os_explanation(simulate("linux", wsl=True)))
        self.assertIn("Saint detected macOS on Intel.",
                      ps.restore_proof_os_explanation(simulate("macos", arch="x86_64")))

    def test_garbage_sensor_fails_safe_to_unknown_phrase(self):
        for sensor in ({}, {"os": "unknown"}, "haiku"):
            with self.subTest(sensor=sensor):
                self.assertEqual(ps.restore_proof_os_explanation(sensor),
                                 "OS notes: " + UNKNOWN_PHRASE)

    def test_no_em_or_en_dash_and_simulated_note_only_when_known(self):
        for name, sensor in SENSORS.items():
            text = ps.restore_proof_os_explanation(sensor)
            self.assertNotIn("\u2014", text)
            self.assertNotIn("\u2013", text)
            if name == "unknown":
                self.assertNotIn(SIMULATED_NOTE, text)
            else:
                self.assertIn(SIMULATED_NOTE, text)


class RestoreProofCliTests(unittest.TestCase):
    """CLI wiring: offline only, no server contact, no snapshot file writes."""

    def run_cli(self, sensor, original, restored):
        root = tempfile.mkdtemp(prefix="saint-restore-proof-")
        snap = os.path.join(root, "keep.bin")
        with open(snap, "wb") as f:
            f.write(b"untouched snapshot bytes")
        before = open(snap, "rb").read()
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(oslayer, "detect", return_value=sensor), \
                mock.patch.object(ps.urllib.request, "urlopen",
                                  side_effect=AssertionError("server contacted")), \
                contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            rc = cli.main(["snapshot", "restore-proof",
                           "--original", original, "--restored", restored])
        self.assertEqual(open(snap, "rb").read(), before)
        self.assertEqual(os.listdir(root), ["keep.bin"])
        return rc, out.getvalue(), err.getvalue(), root

    def test_match_and_mismatch_across_simulated_os(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name, case="match"):
                rc, out, err, _root = self.run_cli(sensor, "7, 8, 9", "7, 8, 9")
                self.assertEqual(rc, 0, err)
                self.assertIn("The restored output matched the original run for those tokens", out)
                self.assertIn("not that the bytes were inspected for recurrent state", out)
                self.assertIn("proof path", out)
                self.assertIn("file bytes alone", out)
                self.assertIn(EXPECTED_PHRASE[name], out)
                self.assertNotIn("\u2014", out)
                self.assertNotIn("\u2013", out)
            with self.subTest(platform=name, case="mismatch"):
                rc, out, err, _root = self.run_cli(sensor, "7, 8, 9", "7, 42, 9")
                self.assertEqual(rc, 1, err)
                self.assertIn("First differing index: 1 (original token id: 8, restored token id: 42)", out)
                self.assertIn("proof path", out)
                self.assertIn(EXPECTED_PHRASE[name], out)

    def test_temp_roots_are_logged_and_kept(self):
        _rc, _out, _err, root = self.run_cli(SENSORS["linux"], "1, 2", "1, 2")
        self.assertTrue(os.path.isdir(root))
        print("Restore-proof test temp folder kept at: %s" % root)


class RestoreProofMenuTests(unittest.TestCase):
    """Expert menu entry for snapshot restore-proof."""

    def test_menu_lists_entry(self):
        _rc, out, _err = run_ui(["1", back_number(), "4"], SENSORS["linux"])
        self.assertIn("%s. Snapshot restore proof (read-only original vs restored "
                      "token comparison, no server contact)" % menu_number("snapshot-restore-proof"),
                      out)

    def test_match_and_mismatch_through_menu(self):
        rc, out, err = run_ui(
            ["1", menu_number("snapshot-restore-proof"), "11, 22", "11, 22",
             back_number(), "4"], SENSORS["linux"])
        self.assertEqual(rc, 0, err)
        self.assertIn("The restored output matched the original run for those tokens", out)
        self.assertIn("Saint detected Linux.", out)

        rc, out, err = run_ui(
            ["1", menu_number("snapshot-restore-proof"), "11, 22", "11, 99",
             back_number(), "4"], SENSORS["linux"])
        self.assertEqual(rc, 0, err)
        self.assertIn("First differing index: 1 (original token id: 22, restored token id: 99)", out)

    def test_unknown_os_and_cancel_and_bad_input(self):
        rc, out, err = run_ui(
            ["1", menu_number("snapshot-restore-proof"), "", back_number(), "4"],
            SENSORS["unknown"])
        self.assertEqual(rc, 0, err)
        self.assertIn("Cancelled.", out)
        self.assertIn(UNKNOWN_PHRASE, out)
        self.assertIn("How Linux, Windows and macOS differ", out)

        rc, out, err = run_ui(
            ["1", menu_number("snapshot-restore-proof"), "bad", "11",
             back_number(), "4"], SENSORS["linux"])
        self.assertEqual(rc, 0, err)
        self.assertIn("error: invalid token id: 'bad'", out)
        self.assertIn("Saint detected Linux.", out)

    def test_no_em_or_en_dash_in_menu_output(self):
        _rc, out, _err = run_ui(
            ["1", menu_number("snapshot-restore-proof"), "1, 2", "1, 2",
             back_number(), "4"], SENSORS["linux"])
        self.assertNotIn("\u2014", out)
        self.assertNotIn("\u2013", out)


if __name__ == "__main__":
    unittest.main()
