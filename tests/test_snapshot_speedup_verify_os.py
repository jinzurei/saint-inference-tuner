"""Per-feature OS explanations on saint-tuner snapshot speedup and snapshot verify,
on simulated Linux, Windows, macOS and unknown platforms.

snapshot describe already carried OS notes; these tests pin the same style of
explanation into speedup and verify: which OS was detected, how Linux, Windows
and macOS differ for that action, and why it may not work. Existing output
lines are kept. Neither action contacts a server; the OS probes are simulated
through injected callables, so no real machine detection or hardware is
touched. Every temporary folder goes under the per-run test root in $TMPDIR and
nothing is deleted.
"""
import contextlib
import hashlib
import io
import json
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
from saint_observer import cli, oslayer, prefix_snapshot as ps  # noqa: E402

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


def simulate(name, arch=None, wsl=False, nvidia=False):
    plat = {"linux": "Linux", "windows": "Windows", "macos": "Darwin",
            "unknown": "Haiku"}[name]
    if arch is None:
        arch = "arm64" if name == "macos" else "x86_64"
    version = "Linux version 6.6.0-microsoft (WSL)" if wsl else None

    def which(tool):
        return "/usr/bin/nvidia-smi" if (nvidia and tool == "nvidia-smi") else None

    def run(argv):
        if nvidia and argv[:1] == ["nvidia-smi"]:
            return mock.Mock(returncode=0, stdout="NVIDIA RTX 4090\n")
        return None

    return oslayer.detect(
        platform_system=plat, machine=arch, env={},
        which=which, run=run,
        read_text=lambda p: version if p == "/proc/version" else None)


SENSORS = {
    "linux": simulate("linux", nvidia=True),
    "windows": simulate("windows"),
    "macos": simulate("macos"),
    "unknown": simulate("unknown"),
}


class ModuleExplanationTests(unittest.TestCase):
    """speedup_os_explanation and verify_os_explanation per simulated OS."""

    def test_speedup_every_simulated_os(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                text = ps.speedup_os_explanation(sensor)
                self.assertTrue(text.startswith("OS notes: "))
                self.assertIn(EXPECTED_PHRASE[name], text)
                if name == "unknown":
                    self.assertEqual(text, "OS notes: " + UNKNOWN_PHRASE)
                    self.assertNotIn("Saint detected", text)
                else:
                    for word in OS_WORDS:
                        self.assertIn(word, text)
                    self.assertIn(SIMULATED_NOTE, text)
                    self.assertIn("speedup", text.lower())

    def test_verify_every_simulated_os(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                text = ps.verify_os_explanation(sensor)
                self.assertTrue(text.startswith("OS notes: "))
                self.assertIn(EXPECTED_PHRASE[name], text)
                if name == "unknown":
                    self.assertEqual(text, "OS notes: " + UNKNOWN_PHRASE)
                    self.assertNotIn("Saint detected", text)
                else:
                    for word in OS_WORDS:
                        self.assertIn(word, text)
                    self.assertIn(SIMULATED_NOTE, text)
                    self.assertIn("manifest", text)

    def test_wsl_and_intel_mac_detection_phrases(self):
        self.assertIn("Saint detected Linux under WSL.",
                      ps.speedup_os_explanation(simulate("linux", wsl=True)))
        self.assertIn("Saint detected macOS on Intel.",
                      ps.verify_os_explanation(simulate("macos", arch="x86_64")))

    def test_garbage_sensor_fails_safe_to_unknown_phrase(self):
        for sensor in ({}, {"os": "unknown"}, "haiku", None):
            if sensor is None:
                continue  # None means detect the real machine
            with self.subTest(sensor=sensor):
                self.assertEqual(ps.speedup_os_explanation(sensor),
                                 "OS notes: " + UNKNOWN_PHRASE)
                self.assertEqual(ps.verify_os_explanation(sensor),
                                 "OS notes: " + UNKNOWN_PHRASE)

    def test_no_em_or_en_dash_in_explanations(self):
        for sensor in SENSORS.values():
            for text in (ps.speedup_os_explanation(sensor),
                         ps.verify_os_explanation(sensor)):
                self.assertNotIn("\u2014", text)
                self.assertNotIn("\u2013", text)

    def test_simulated_note_only_when_os_known(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                text = ps.speedup_os_explanation(sensor)
                if name == "unknown":
                    self.assertNotIn(SIMULATED_NOTE, text)
                else:
                    self.assertIn(SIMULATED_NOTE, text)


class SnapshotSpeedupCliTests(unittest.TestCase):
    """snapshot speedup keeps its existing line and adds OS notes."""

    def run_speedup(self, sensor):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(oslayer, "detect", return_value=sensor), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.main(["snapshot", "speedup", "--cold-ms", "15701",
                           "--warm-ms", "145"])
        return rc, out.getvalue(), err.getvalue()

    def test_every_simulated_os(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                rc, out, err = self.run_speedup(sensor)
                self.assertEqual(rc, 0, err)
                self.assertIn("Restored prefix is 108.3x faster to first token",
                              out)
                self.assertIn("15701 ms cold", out)
                self.assertIn("145 ms restored", out)
                self.assertIn("OS notes: " + EXPECTED_PHRASE[name], out)
                if name == "unknown":
                    self.assertIn(UNKNOWN_PHRASE, out)
                else:
                    for word in OS_WORDS:
                        self.assertIn(word, out)
                    self.assertIn(SIMULATED_NOTE, out)

    def test_no_em_or_en_dash_in_output(self):
        for sensor in SENSORS.values():
            _, out, _ = self.run_speedup(sensor)
            self.assertNotIn("\u2014", out)
            self.assertNotIn("\u2013", out)


class SnapshotVerifyCliTests(unittest.TestCase):
    """snapshot verify keeps its existing line and adds OS notes."""

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="saint-verify-os-")
        self.slot_dir = os.path.join(self.root, "slots")
        os.makedirs(self.slot_dir, exist_ok=True)
        content = b"snapshot bytes for verify"
        with open(os.path.join(self.slot_dir, "snap.bin"), "wb") as f:
            f.write(content)
        entry = {
            "name": "snap.bin",
            "prompt_sha256": "a" * 64,
            "file_sha256": hashlib.sha256(content).hexdigest(),
            "n_tokens": 16,
            "bytes": len(content),
            "created": "2026-12-16T00:00:00Z",
        }
        self.manifest_path = os.path.join(self.root, "manifest.json")
        with open(self.manifest_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")

    def run_verify(self, sensor, filename="snap.bin", manifest_path=None):
        out, err = io.StringIO(), io.StringIO()
        if manifest_path is None:
            manifest_path = self.manifest_path
        with mock.patch.object(oslayer, "detect", return_value=sensor), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.main(["snapshot", "verify", "--filename", filename,
                           "--manifest", manifest_path,
                           "--slot-dir", self.slot_dir])
        return rc, out.getvalue(), err.getvalue()

    def assert_verify_error(self, expected, filename="snap.bin",
                            manifest_path=None):
        rc, out, err = self.run_verify(
            SENSORS["linux"], filename=filename, manifest_path=manifest_path)
        self.assertEqual(rc, 2)
        self.assertIn(expected, err)
        self.assertIn("OS notes: Saint detected Linux.", err)
        self.assertNotIn("MISMATCH: file differs from the manifest", out + err)

    def test_missing_manifest_is_reported_with_os_notes(self):
        path = os.path.join(self.root, "missing-manifest.json")
        self.assert_verify_error("manifest file not found: " + path,
                                 manifest_path=path)

    def test_directory_manifest_is_reported_with_os_notes(self):
        path = os.path.join(self.root, "manifest-directory")
        os.mkdir(path)
        self.assert_verify_error(
            "manifest path is a directory, not a manifest file: " + path,
            manifest_path=path)

    def test_missing_snapshot_is_reported_with_os_notes(self):
        self.assert_verify_error("snapshot file not found:",
                                 filename="missing.bin")

    def test_directory_snapshot_is_reported_with_os_notes(self):
        path = os.path.join(self.slot_dir, "snapshot-directory")
        os.mkdir(path)
        self.assert_verify_error(
            "snapshot path is a directory, not a snapshot file: " + path,
            filename="snapshot-directory")

    def test_name_absent_from_manifest_is_not_reported_as_hash_mismatch(self):
        with open(os.path.join(self.slot_dir, "other.bin"), "wb") as f:
            f.write(b"snapshot not recorded in manifest")
        self.assert_verify_error(
            "snapshot name is not in the manifest: other.bin",
            filename="other.bin")

    def test_every_simulated_os(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                rc, out, err = self.run_verify(sensor)
                self.assertEqual(rc, 0, err)
                self.assertIn("verified: SHA-256 matches", out)
                self.assertIn("OS notes: " + EXPECTED_PHRASE[name], out)
                if name == "unknown":
                    self.assertIn(UNKNOWN_PHRASE, out)
                else:
                    for word in OS_WORDS:
                        self.assertIn(word, out)
                    self.assertIn(SIMULATED_NOTE, out)

    def test_mismatch_keeps_existing_line_and_adds_os_notes(self):
        out, err = io.StringIO(), io.StringIO()
        with open(os.path.join(self.slot_dir, "snap.bin"), "wb") as f:
            f.write(b"tampered content")
        with mock.patch.object(oslayer, "detect",
                               return_value=SENSORS["linux"]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.main(["snapshot", "verify", "--filename", "snap.bin",
                           "--manifest", self.manifest_path,
                           "--slot-dir", self.slot_dir])
        self.assertEqual(rc, 1)
        self.assertIn("MISMATCH: file differs from the manifest", out.getvalue())
        self.assertIn("OS notes: Saint detected Linux.", out.getvalue())

    def test_no_em_or_en_dash_in_output(self):
        for sensor in SENSORS.values():
            _, out, _ = self.run_verify(sensor)
            self.assertNotIn("\u2014", out)
            self.assertNotIn("\u2013", out)


if __name__ == "__main__":
    unittest.main()
