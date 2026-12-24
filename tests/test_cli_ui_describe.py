"""Expert menu entry for saint-tuner describe in cli-ui.

Uses injected terminal streams (StringIO) and simulated OS sensors so no test
waits on a real terminal. The describe entry prints the same JSON manifest as
saint-tuner describe, with the manifest os and os_notes taken from the
injected sensor, and never writes a file. All scratch folders are created
under TMPDIR and left in place.
"""
import io
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_tmproot  # noqa: F401,E402  keeps all temp folders under TMPDIR
from saint_observer import cli_ui, oslayer  # noqa: E402


def simulate(name):
    plat = {"linux": "Linux", "windows": "Windows", "macos": "Darwin",
            "unknown": "Plan9"}[name]
    return oslayer.detect(
        platform_system=plat,
        machine="arm64" if name == "macos" else "x86_64",
        env={}, which=lambda n: None, run=lambda a: None,
        read_text=lambda p: None)


SENSORS = {name: simulate(name)
           for name in ("linux", "windows", "macos", "unknown")}
EXPECTED_OS_LABEL = {
    "linux": "Detected OS: Linux",
    "windows": "Detected OS: Windows",
    "macos": "Detected OS: macOS on Apple Silicon",
    "unknown": "Detected OS: unknown",
}
SIMULATION_NOTE = "Runnable macOS and Windows commands are built and unit-tested; live Mac/Windows GPU benchmarks are post-release."


def menu_number(fid):
    return str(next(i for i, (name, _) in enumerate(cli_ui.EXPERT_FEATURES, 1)
                    if name == fid))


def back_number():
    return str(len(cli_ui.EXPERT_FEATURES) + 1)


def run_ui(inputs, deps, tty=True):
    out, err = io.StringIO(), io.StringIO()
    stdin = io.StringIO("".join(line + "\n" for line in inputs))
    ui = cli_ui.CliUi(stdin=stdin, stdout=out, stderr=err, deps=deps,
                      is_tty=lambda: tty)
    rc = ui.run()
    return rc, out.getvalue(), err.getvalue()


def make_deps(sensor):
    plan = {
        "hardware": {}, "cpu": {}, "memory": {}, "models_found": 0,
        "chosen_model": {}, "actions": [], "notes": [],
        "os_notes": oslayer.engine_notes(sensor, ("hard_memory_cap",)),
    }
    return cli_ui.CliUiDeps(plan_fn=lambda: plan, os_sensor=sensor)


def extract_manifest(out):
    start = out.index('{\n  "schema_version"')
    end = out.rindex("}") + 1
    return json.loads(out[start:end])


class CliUiDescribeTests(unittest.TestCase):
    def test_expert_menu_offers_describe_and_keeps_existing_entries(self):
        fids = [fid for fid, _ in cli_ui.EXPERT_FEATURES]
        self.assertIn("describe", fids)
        for kept in ("check", "report", "find-models", "rotate-logs"):
            self.assertIn(kept, fids)
        rc, out, _ = run_ui(["1", back_number(), "4"],
                            make_deps(SENSORS["linux"]))
        self.assertEqual(rc, 0)
        self.assertIn(
            "%s. Describe this tool (JSON manifest, read-only, prints os "
            "and os_notes)" % menu_number("describe"), out)
        self.assertIn(
            "%s. Server adapter contract check (read-only GETs, PASS/FAIL "
            "report)" % menu_number("check"), out)
        self.assertIn(
            "%s. Daily observer report (Markdown preview, optional unique "
            "save)" % menu_number("report"), out)
        self.assertIn(
            "%s. Find local models (read-only)" % menu_number("find-models"),
            out)
        self.assertIn(
            "%s. Rotate logs (dry-run preview only, no changes)"
            % menu_number("rotate-logs"), out)
        self.assertNotIn("\u2014", out)
        self.assertNotIn("\u2013", out)

    def test_describe_prints_manifest_with_os_and_os_notes(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                rc, out, _ = run_ui(
                    ["1", menu_number("describe"), back_number(), "4"],
                    make_deps(sensor))
                self.assertEqual(rc, 0)
                manifest = extract_manifest(out)
                self.assertEqual(manifest["schema_version"], 1)
                self.assertEqual(manifest["program"], "saint-tuner")
                self.assertEqual(manifest["os"], name)
                self.assertIsInstance(manifest["os_notes"], list)
                self.assertTrue(manifest["os_notes"])
                notes = "\n".join(manifest["os_notes"])
                self.assertIn(EXPECTED_OS_LABEL[name], notes)
                self.assertIn("Command-line interface differences:", notes)
                self.assertIn(SIMULATION_NOTE, notes)
                names = [s["name"] for s in manifest["subcommands"]]
                for cmd in ("describe", "check", "report", "find-models",
                            "rotate-logs"):
                    self.assertIn(cmd, names)
                self.assertIn('"os": "%s"' % name, out)
                self.assertIn(
                    "Read-only: the manifest was printed to the terminal; "
                    "no file was written.", out)
                self.assertNotIn("\u2014", out)
                self.assertNotIn("\u2013", out)

    def test_weight_tune_expert_entry_explains_each_os(self):
        labels = {
            "linux": "Saint detected Linux.",
            "windows": "Saint detected Windows.",
            "macos": "Saint detected macOS",
            "unknown": "Saint could not confirm support on this machine, "
                       "so it will not recommend this.",
        }
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                rc, out, _ = run_ui(
                    ["1", menu_number("weight-tune"), "", back_number(), "4"],
                    make_deps(sensor))
                self.assertEqual(rc, 0)
                self.assertIn(labels[name], out)
                for os_phrase in ("Linux uses", "Windows uses", "macOS uses"):
                    self.assertIn(os_phrase, out)
                if name == "unknown":
                    self.assertIn(
                        "Saint could not confirm support on this machine, "
                        "so it will not recommend this.", out)
                self.assertNotIn("\u2014", out)
                self.assertNotIn("\u2013", out)


if __name__ == "__main__":
    unittest.main()
