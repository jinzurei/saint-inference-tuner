"""Per-feature OS explanations for saint-tuner report on simulated Linux,
Windows, macOS and unknown platforms. Every report output goes under a
temporary folder in $TMPDIR; no real machine OS probe or hardware is touched.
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
from saint_observer import cli, oslayer, report  # noqa: E402

DATE = "2026-12-07"
EXISTING_KEYS = {
    "date", "version", "header", "regime_budget", "request_stats",
    "guard_flags", "cliff_findings", "mismatch", "data_quality",
}
SIMULATED_NOTE = ("Windows and macOS notes are simulated only, not tested on a "
                  "real machine.")
SYSPLAT_FOR_OS = {"linux": "linux", "windows": "win32", "macos": "darwin",
                  "unknown": "plan9"}


def simulate(name, arch=None, wsl=False):
    plat = {"linux": "Linux", "windows": "Windows", "macos": "Darwin",
            "unknown": "Haiku"}[name]
    if arch is None:
        arch = "arm64" if name == "macos" else "x86_64"
    version = "Linux version 6.6.0-microsoft (WSL)" if wsl else None
    return oslayer.detect(
        platform_system=plat, machine=arch, env={},
        which=lambda n: None, run=lambda a: None,
        read_text=lambda p: version if p == "/proc/version" else None)


SENSORS = {
    "linux": simulate("linux"),
    "windows": simulate("windows"),
    "macos": simulate("macos"),
    "unknown": simulate("unknown"),
}
EXPECTED_PHRASE = {
    "linux": "Saint detected Linux.",
    "windows": "Saint detected Windows.",
    "macos": "Saint detected macOS on Apple Silicon.",
    "unknown": oslayer.UNKNOWN_PHRASE,
}


def write_fixture(root):
    data_dir = os.path.join(root, "data")
    os.makedirs(data_dir)
    recs = [
        {"type": "ident", "t": 1765000000.0, "identity_hash": "h1",
         "unit_active": "active", "key_flags": {"-c": "8192"}},
        {"type": "regime", "t": 1765000000.0, "machine_use": "inference",
         "zram": "green", "contaminated": False},
        {"type": "os", "t": 1765000030.0, "memavail_kb": 8000000},
        {"type": "logline", "t": 1765000040.0,
         "prompt": {"n": 120, "tps": 150.0},
         "decode": {"n": 40, "tps": 45.0}},
    ]
    with open(os.path.join(data_dir, "observer-%s.jsonl" % DATE), "w",
              encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    profiles = os.path.join(root, "profiles.json")
    with open(profiles, "w", encoding="utf-8") as f:
        json.dump({"schema_version": 1, "profiles": []}, f)
    return data_dir, profiles


def assert_no_dashes(tc, text):
    tc.assertNotIn("\u2014", text)
    tc.assertNotIn("\u2013", text)


def assert_notes(tc, text, name):
    assert_no_dashes(tc, text)
    tc.assertIn(EXPECTED_PHRASE[name], text)
    for label in ("Linux:", "Windows:", "macOS:"):
        tc.assertIn(label, text)
    tc.assertIn("observer-YYYY-MM-DD.jsonl", text)
    tc.assertIn("exclusive creation", text)
    tc.assertIn("never overwritten", text)
    tc.assertIn(SIMULATED_NOTE, text)
    if name == "unknown":
        tc.assertIn("Saint could not confirm support on this machine, so it will not recommend this.", text)


class ReportOsNotesTests(unittest.TestCase):
    def test_os_notes_for_each_simulated_os(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                text = "\n".join(report.os_notes(sensor))
                assert_notes(self, text, name)
                if name in ("linux", "macos"):
                    self.assertIn("available", text)
                if name == "windows":
                    self.assertIn("warn only", text)

    def test_wsl_and_intel_mac_phrases(self):
        self.assertIn("Saint detected Linux under WSL.",
                      "\n".join(report.os_notes(simulate("linux", wsl=True))))
        self.assertIn("Saint detected macOS on Intel.",
                      "\n".join(report.os_notes(simulate("macos", arch="x86_64"))))

    def test_unknown_or_missing_sensor_fails_safe(self):
        for sensor in (None, {}, {"os": "unknown"}, "windows"):
            with self.subTest(sensor=sensor):
                joined = "\n".join(report.os_notes(sensor))
                self.assertIn(oslayer.UNKNOWN_PHRASE, joined)
                self.assertIn("Saint could not confirm support on this machine, so it will not recommend this.",
                              joined)

    def test_build_report_and_markdown_keep_fields_and_add_os_notes(self):
        root = tempfile.mkdtemp(prefix="saint-report-os-build-")
        data_dir, profiles = write_fixture(root)
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                rep = report.build_report(DATE, data_dir, profiles, os_sensor=sensor)
                self.assertTrue(EXISTING_KEYS.issubset(rep))
                self.assertEqual(rep["os"], name)
                self.assertIsInstance(rep["os_notes"], list)
                self.assertIn("Readings from /proc and /sys", "\n".join(rep["os_notes"]))
                md = report.render_md(rep)
                self.assertIn("## 6. Data quality", md)
                self.assertIn("## 7. OS support notes", md)
                assert_notes(self, md, name)


class ReportOsCliTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="saint-report-os-cli-")
        self.data_dir, self.profiles = write_fixture(self.root)
        self.out_dir = os.path.join(self.root, "reports")

    def run_report(self, sensor, *extra):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(oslayer, "detect", return_value=sensor), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.main(["report", "--date", DATE, "--data-dir", self.data_dir,
                           "--profiles", self.profiles, "--out-dir", self.out_dir,
                           *extra])
        return rc, out.getvalue(), err.getvalue()

    def test_cli_writes_markdown_and_json_with_os_notes_for_every_os(self):
        written = []
        for idx, (name, sensor) in enumerate(SENSORS.items()):
            with self.subTest(platform=name):
                rc, out, err = self.run_report(sensor)
                self.assertEqual(rc, 0, err)
                assert_notes(self, out, name)
                suffix = "" if idx == 0 else "-%d" % idx
                md_path = os.path.join(self.out_dir, "report-%s%s.md" % (DATE, suffix))
                js_path = os.path.join(self.out_dir, "report-%s%s.json" % (DATE, suffix))
                self.assertIn(md_path, out)
                with open(md_path, encoding="utf-8") as f:
                    md = f.read()
                with open(js_path, encoding="utf-8") as f:
                    doc = json.load(f)
                assert_notes(self, md, name)
                self.assertTrue(EXISTING_KEYS.issubset(doc))
                self.assertEqual(doc["os"], name)
                assert_notes(self, "\n".join(doc["os_notes"]), name)
                written.append((name, md, doc))
        self.assertEqual(len(os.listdir(self.out_dir)), 8)
        for idx, (name, md, doc) in enumerate(written):
            suffix = "" if idx == 0 else "-%d" % idx
            with open(os.path.join(self.out_dir, "report-%s%s.md" % (DATE, suffix)),
                      encoding="utf-8") as f:
                self.assertEqual(f.read(), md)
            with open(os.path.join(self.out_dir, "report-%s%s.json" % (DATE, suffix)),
                      encoding="utf-8") as f:
                self.assertEqual(json.load(f)["os"], name)

    def test_existing_report_files_are_never_overwritten(self):
        os.makedirs(self.out_dir)
        md0 = os.path.join(self.out_dir, "report-%s.md" % DATE)
        js0 = os.path.join(self.out_dir, "report-%s.json" % DATE)
        for p in (md0, js0):
            with open(p, "w", encoding="utf-8") as f:
                f.write("KEEP EXISTING REPORT")
        rc, out, err = self.run_report(SENSORS["windows"])
        self.assertEqual(rc, 0, err)
        for p in (md0, js0):
            with open(p, encoding="utf-8") as f:
                self.assertEqual(f.read(), "KEEP EXISTING REPORT")
        md1 = os.path.join(self.out_dir, "report-%s-1.md" % DATE)
        js1 = os.path.join(self.out_dir, "report-%s-1.json" % DATE)
        self.assertTrue(os.path.exists(md1) and os.path.exists(js1))
        with open(md1, encoding="utf-8") as f:
            assert_notes(self, f.read(), "windows")
        with open(js1, encoding="utf-8") as f:
            self.assertEqual(json.load(f)["os"], "windows")
        self.assertIn(md1, out)

    def test_missing_day_data_exits_1_without_writing_a_report(self):
        rc, out, err = self.run_report(SENSORS["linux"], "--date", "2000-01-01")
        self.assertEqual(rc, 1)
        self.assertIn("no data for 2000-01-01", err)
        self.assertFalse(os.path.exists(self.out_dir))

    def test_sys_platform_detection_without_real_hardware_probes(self):
        for name, plat in SYSPLAT_FOR_OS.items():
            with self.subTest(platform=name):
                out = io.StringIO()
                with mock.patch("sys.platform", plat), \
                        mock.patch("platform.machine", return_value="arm64" if name == "macos" else "x86_64"), \
                        mock.patch.object(oslayer, "_default_which", return_value=None), \
                        mock.patch.object(oslayer, "_default_run", return_value=None), \
                        mock.patch.object(oslayer, "_default_read_text", return_value=None), \
                        contextlib.redirect_stdout(out):
                    md, js = report.main(["--date", DATE, "--data-dir", self.data_dir,
                                          "--profiles", self.profiles,
                                          "--out-dir", os.path.join(self.root, "reports-" + name)])
                with open(js, encoding="utf-8") as f:
                    self.assertEqual(json.load(f)["os"], name)
                with open(md, encoding="utf-8") as f:
                    assert_notes(self, f.read(), name)


if __name__ == "__main__":
    unittest.main()
