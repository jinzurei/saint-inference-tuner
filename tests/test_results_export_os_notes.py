"""Per-feature OS explanations inside the saint-tuner export-results JSON bundle,
on simulated Linux, Windows, macOS and unknown platforms.

The Markdown export already carried OS notes; these tests pin the same
explanations into the JSON bundle as structured data, without removing any
existing key. Every output file goes under a temporary folder in $TMPDIR and
nothing is deleted; the OS probes are simulated through injected callables, so
no real machine detection or hardware is touched.
"""
import contextlib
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
from saint_observer import cli, oslayer, results_export as rx  # noqa: E402

UNKNOWN_PHRASE = ("Saint could not confirm support on this machine, so it will "
                  "not recommend this.")
SIMULATED_NOTE = ("Windows and macOS notes are simulated only, not tested on a "
                  "real machine.")
FEATURE_IDS = ("llama_cpp_cuda", "llama_cpp_metal", "mlx", "basalt",
               "cuda_server_engines")

EXISTING_KEYS = {
    "schema_version", "kind", "hardware", "engine", "model", "flags",
    "results", "determinism", "labels", "notes", "lay", "os_notes", "privacy",
}

EXPECTED_PHRASE = {
    "linux": "Saint detected Linux.",
    "windows": "Saint detected Windows.",
    "macos": "Saint detected macOS on Apple Silicon.",
    "unknown": UNKNOWN_PHRASE,
}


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


def make_measurement():
    return {
        "hardware": {"gpu": "NVIDIA RTX 4090", "vram_mib": 24576,
                     "cpu_model": "AMD Ryzen 9 7950X", "cpu_threads": 32,
                     "ram_gib": 64, "os_family": "linux"},
        "engine": {"name": "llama.cpp", "version": "b3200", "commit": "abc1234"},
        "model": {"file_name": "llama-3-8b-q4_k_m.gguf", "quant": "Q4_K_M",
                  "sha256": "a" * 64},
        "flags": ["-c", "8192"],
        "results": [{"name": "prompt-eval", "prompt_tokens": 128,
                     "prompt_tps": 542.3, "decode_tps": 112.7,
                     "output_md5": "d" * 32, "deterministic": True}],
        "identical_to_reference": True,
        "output_changing": False,
        "notes": "Test run on a quiet machine.",
    }


def flatten(block):
    """Every string in the os_notes block, joined."""
    parts = []

    def walk(value):
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, dict):
            for v in value.values():
                walk(v)
        elif isinstance(value, list):
            for v in value:
                walk(v)

    walk(block)
    return "\n".join(parts)


class OsNotesBlockTests(unittest.TestCase):
    def test_every_simulated_os(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                block = rx.os_notes_block(sensor)
                self.assertEqual(block["detected_os"], EXPECTED_PHRASE[name])
                self.assertEqual(block["simulation_notice"], SIMULATED_NOTE)
                self.assertEqual(sorted(block["features"]), sorted(FEATURE_IDS))
                for fid in FEATURE_IDS:
                    entry = block["features"][fid]
                    self.assertIn(entry["status"],
                                  ("available", "not available", "warn only",
                                   "could not confirm"))
                    for key in ("linux", "windows", "macos"):
                        self.assertIsInstance(entry[key], str)
                        self.assertGreater(len(entry[key]), 0)
                    # The three OS sentences differ for this feature
                    self.assertGreater(len({entry["linux"], entry["windows"],
                                            entry["macos"]}), 1)
                    self.assertIsInstance(entry["here"], list)
                    self.assertGreater(len(entry["here"]), 0)
                    if name == "unknown":
                        self.assertEqual(entry["here"], [UNKNOWN_PHRASE])
                        self.assertEqual(entry["status"], "could not confirm")
                    else:
                        joined = " ".join(entry["here"])
                        self.assertIn(EXPECTED_PHRASE[name], joined)

    def test_unknown_sensor_is_exact_phrase(self):
        for sensor in ({}, {"os": "unknown"}, "haiku"):
            with self.subTest(sensor=sensor):
                block = rx.os_notes_block(sensor)
                self.assertEqual(block["detected_os"], UNKNOWN_PHRASE)
                text = flatten(block)
                self.assertIn(UNKNOWN_PHRASE, text)

    def test_wsl_and_intel_mac_detection_phrases(self):
        block = rx.os_notes_block(simulate("linux", wsl=True))
        self.assertEqual(block["detected_os"], "Saint detected Linux under WSL.")
        block = rx.os_notes_block(simulate("macos", arch="x86_64"))
        self.assertEqual(block["detected_os"], "Saint detected macOS on Intel.")

    def test_no_em_or_en_dash_in_block(self):
        for sensor in SENSORS.values():
            text = flatten(rx.os_notes_block(sensor))
            self.assertNotIn("\u2014", text)
            self.assertNotIn("\u2013", text)

    def test_block_passes_leak_check(self):
        for sensor in SENSORS.values():
            problems = rx.leak_check(rx.os_notes_block(sensor))
            self.assertEqual(problems, [])


class BuildBundleOsNotesTests(unittest.TestCase):
    def test_os_notes_added_without_removing_existing_keys(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                bundle = rx.build_bundle(make_measurement(), os_sensor=sensor)
                self.assertTrue(EXISTING_KEYS.issubset(bundle))
                self.assertEqual(bundle["schema_version"], 1)
                self.assertEqual(bundle["kind"], "saint-results-bundle")
                block = bundle["os_notes"]
                self.assertEqual(block["detected_os"], EXPECTED_PHRASE[name])
                self.assertEqual(block["simulation_notice"], SIMULATED_NOTE)
                text = flatten(block)
                self.assertIn(SIMULATED_NOTE, text)
                for fid in FEATURE_IDS:
                    entry = block["features"][fid]
                    for key in ("linux", "windows", "macos"):
                        self.assertGreater(len(entry[key]), 0)
                if name == "unknown":
                    self.assertIn(UNKNOWN_PHRASE, text)
                if name == "linux":
                    self.assertEqual(block["features"]["llama_cpp_cuda"]["status"],
                                     "available")
                if name == "macos":
                    self.assertEqual(block["features"]["mlx"]["status"],
                                     "available")

    def test_input_not_mutated(self):
        import copy
        m = make_measurement()
        snapshot = copy.deepcopy(m)
        rx.build_bundle(m, os_sensor=SENSORS["linux"])
        self.assertEqual(m, snapshot)

    def test_to_json_includes_os_notes(self):
        bundle = rx.build_bundle(make_measurement(),
                                 os_sensor=SENSORS["windows"])
        text = rx.to_json(bundle)
        parsed = json.loads(text)
        self.assertIn("os_notes", parsed)
        self.assertEqual(parsed["os_notes"]["detected_os"],
                         "Saint detected Windows.")
        self.assertEqual(list(parsed.keys()), sorted(parsed.keys()))


class ExportResultsCliOsNotesTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="saint-export-os-")
        self.measurement_path = os.path.join(self.root, "measurement.json")
        with open(self.measurement_path, "w", encoding="utf-8") as f:
            json.dump(make_measurement(), f)
        self.out_path = os.path.join(self.root, "bundle.json")

    def run_export(self, sensor):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(oslayer, "detect", return_value=sensor), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.main(["export-results", self.measurement_path,
                           "--out", self.out_path, "--format", "json"])
        return rc, out.getvalue(), err.getvalue()

    def test_cli_writes_json_with_os_notes_for_each_simulated_os(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                self.out_path = os.path.join(self.root, "bundle-%s.json" % name)
                rc, out, err = self.run_export(sensor)
                self.assertEqual(rc, 0, err)
                self.assertIn("Nothing was uploaded", out)
                with open(self.out_path, encoding="utf-8") as f:
                    doc = json.load(f)
                block = doc["os_notes"]
                self.assertEqual(block["detected_os"], EXPECTED_PHRASE[name])
                text = flatten(block)
                self.assertIn(SIMULATED_NOTE, text)
                if name == "unknown":
                    self.assertIn(UNKNOWN_PHRASE, text)

    def test_existing_export_file_is_never_overwritten(self):
        with open(self.out_path, "w", encoding="utf-8") as f:
            f.write("KEEP EXISTING EXPORT")
        rc, out, err = self.run_export(SENSORS["linux"])
        self.assertEqual(rc, 2)
        self.assertIn("refusing to overwrite", err)
        with open(self.out_path, encoding="utf-8") as f:
            self.assertEqual(f.read(), "KEEP EXISTING EXPORT")

    def test_cli_preview_without_out_prints_json_with_os_notes(self):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(oslayer, "detect",
                               return_value=SENSORS["macos"]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.main(["export-results", self.measurement_path,
                           "--format", "json"])
        self.assertEqual(rc, 0, err.getvalue())
        printed = out.getvalue()
        self.assertIn("preview only: nothing was written or uploaded", printed)
        doc = json.loads(printed.split("preview only:")[0])
        self.assertEqual(doc["os_notes"]["detected_os"],
                         "Saint detected macOS on Apple Silicon.")


if __name__ == "__main__":
    unittest.main()
