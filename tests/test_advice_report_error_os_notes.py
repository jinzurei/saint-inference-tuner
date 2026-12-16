"""Per-feature OS explanations on the error paths of the Update 2 advice and
report commands and their matching CLI UI expert entries.

Successful runs already printed these explanations; these tests pin them onto
the missing-file, missing-argument, and bad-input paths that the commands print
themselves. Every OS is simulated through injected sensors; no real Windows or
macOS machine was tested, no GPU or server is touched, and every scratch folder
is created under TMPDIR and left in place.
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

import test_tmproot  # noqa: F401,E402  keeps all temp folders under TMPDIR
from saint_observer import (bandwidth_pool, cli, cli_ui, cliff_warning,  # noqa: E402
                            cold_expert_tuner, diagnose, find_models,
                            gguf_audit, guided_start, logrotate, memory_cap,
                            oslayer, osport, profile_slow, reasoning_guard,
                            report, results_export, roofline_cmd, speed_levers,
                            time_to_answer_cmd, update2_findings, warm_router,
                            weight_audit)

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE
DETECTED_PHRASE = {
    "linux": "Saint detected Linux.",
    "windows": "Saint detected Windows.",
    "macos": "Saint detected macOS on Apple Silicon.",
    "unknown": UNKNOWN_PHRASE,
}
SYSPLAT = {"linux": "linux", "windows": "win32", "macos": "darwin",
           "unknown": "plan9"}


def simulate(name):
    plat = {"linux": "Linux", "windows": "Windows", "macos": "Darwin",
            "unknown": "Plan9"}[name]
    return oslayer.detect(
        platform_system=plat,
        machine="arm64" if name == "macos" else "x86_64",
        env={}, which=lambda n: None, run=lambda a: None,
        read_text=lambda p: None)


SENSORS = {name: simulate(name) for name in ("linux", "windows", "macos", "unknown")}


def kept_dir(prefix="saint-os-err-"):
    return tempfile.mkdtemp(prefix=prefix, dir=os.environ.get("TMPDIR"))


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


class CliErrorOsNotesTests(unittest.TestCase):
    def run_cli(self, argv, sensor, sysplat=None):
        out, err = io.StringIO(), io.StringIO()
        patches = [mock.patch.object(oslayer, "detect", return_value=sensor)]
        if sysplat is not None:
            patches.append(mock.patch("sys.platform", sysplat))
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            stack.enter_context(contextlib.redirect_stdout(out))
            stack.enter_context(contextlib.redirect_stderr(err))
            try:
                rc = cli.main(argv)
            except SystemExit as exc:
                rc = exc.code
        text = out.getvalue() + err.getvalue()
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)
        self.assertNotIn("Traceback", text)
        return rc, out.getvalue(), err.getvalue()

    def assert_notes(self, text, name, extra=(), bullets=True):
        if bullets:
            self.assertIn(DETECTED_PHRASE[name], text)
            self.assertIn("OS notes", text)
            for label in ("Linux:", "Windows:", "macOS:"):
                self.assertIn(label, text)
        else:
            expected = {"macos": "Saint detected macOS."}.get(name, DETECTED_PHRASE[name])
            self.assertIn(expected, text)
            for label in ("Linux", "Windows", "macOS"):
                self.assertIn(label, text)
        for phrase in extra:
            self.assertIn(phrase, text)
        if name == "unknown":
            self.assertIn(UNKNOWN_PHRASE, text)
            self.assertIn("will not recommend", text)

    def test_cliff_replay_missing_argument_prints_replay_os_notes(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                rc, out, err = self.run_cli(["cliff-replay"], sensor)
                self.assertEqual(rc, 2)
                self.assertIn("cliff-replay needs a log file", out)
                self.assert_notes(
                    out, name,
                    ("Compressed swap (zram)",
                     "Offline replay reads a log file and works the same on Linux, Windows and macOS"))

    def test_cliff_replay_missing_file_prints_replay_os_notes(self):
        missing = os.path.join(kept_dir(), "no-such.jsonl")
        for name, sensor in SENSORS.items():
            for extra in ([], ["--json"]):
                with self.subTest(platform=name, json=bool(extra)):
                    rc, out, err = self.run_cli(["cliff-replay", missing] + extra, sensor)
                    self.assertEqual(rc, 2)
                    self.assertEqual(out, "")
                    self.assertIn("cliff-replay: cannot read", err)
                    self.assert_notes(
                        err, name,
                        ("Compressed swap (zram)",
                         "Offline replay reads a log file and works the same on Linux, Windows and macOS"))

    def test_report_missing_day_prints_report_os_notes(self):
        root = kept_dir()
        out_dir = os.path.join(root, "reports")
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                rc, out, err = self.run_cli(
                    ["report", "--date", "2000-01-01",
                     "--data-dir", os.path.join(root, "data"),
                     "--out-dir", out_dir], sensor)
                self.assertEqual(rc, 1)
                self.assertEqual(out, "")
                self.assertIn("no data for 2000-01-01", err)
                self.assert_notes(
                    err, name,
                    ("Readings from /proc and /sys", "Memory pressure from cgroups",
                     "Compressed swap (zram)", "Engine timing from the systemd journal",
                     "exclusive creation",
                     "Windows and macOS notes are simulated only, not tested on a real machine."))
                self.assertFalse(os.path.exists(out_dir))

    def test_report_missing_or_invalid_profiles_and_unwritable_out_dir(self):
        root = kept_dir()
        data_dir = os.path.join(root, "data")
        os.makedirs(data_dir)
        with open(os.path.join(data_dir, "observer-2026-12-15.jsonl"), "w") as f:
            f.write(json.dumps({"type": "ident", "t": 1765000000.0,
                                "identity_hash": "h1", "key_flags": {}}) + "\n")
        bad_profiles = os.path.join(root, "bad-profiles.json")
        with open(bad_profiles, "w") as f:
            f.write("{not json")
        out_file = os.path.join(root, "not-a-dir")
        with open(out_file, "w") as f:
            f.write("keep")
        sensor = SENSORS["windows"]
        cases = [
            (["--profiles", os.path.join(root, "missing-profiles.json"),
              "--out-dir", os.path.join(root, "r1")], 1, "missing-profiles.json"),
            (["--profiles", bad_profiles,
              "--out-dir", os.path.join(root, "r2")], 2, "error:"),
            (["--profiles", "profiles/profiles.example.json",
              "--out-dir", out_file], 2, "error:"),
        ]
        for extra, want_rc, needle in cases:
            with self.subTest(case=needle):
                rc, out, err = self.run_cli(
                    ["report", "--date", "2026-12-15", "--data-dir", data_dir] + extra,
                    sensor)
                self.assertEqual(rc, want_rc)
                self.assertEqual(out, "")
                self.assertIn(needle, err)
                self.assert_notes(err, "windows", ("exclusive creation",))

    def test_cold_experts_missing_model_prints_direct_io_os_notes(self):
        missing = os.path.join(kept_dir(), "no-such.gguf")
        for name, sensor in SENSORS.items():
            for extra in ([], ["--json"]):
                with self.subTest(platform=name, json=bool(extra)):
                    rc, out, err = self.run_cli(["cold-experts", "--model", missing] + extra, sensor)
                    self.assertEqual(rc, 2)
                    self.assertEqual(out, "")
                    self.assertIn("error:", err)
                    self.assert_notes(
                        err, name,
                        ("Direct I/O", "The model file itself is read with ordinary file permissions on Linux"))

    def test_route_missing_config_and_no_backend_print_os_notes(self):
        missing = os.path.join(kept_dir(), "no-config.json")
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name, case="missing-config"):
                rc, _, err = self.run_cli(["route", "--config", missing], sensor)
                self.assertEqual(rc, 2)
                self.assertIn("error:", err)
                self.assert_notes(err, name, ("Settings saved as systemd drop-ins",))
            with self.subTest(platform=name, case="both-down"):
                rc, _, err = self.run_cli(
                    ["route", "--workload", "code", "--down", "short-draft",
                     "--down", "long-draft"], sensor)
                self.assertEqual(rc, 2)
                self.assertIn("both warm backends are marked down", err)
                self.assert_notes(err, name, ("Settings saved as systemd drop-ins",))

    def test_reasoning_guard_bad_argument_prints_os_notes(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                rc, _, err = self.run_cli(["reasoning-guard", "--n-ctx", "0"], sensor)
                self.assertEqual(rc, 2)
                self.assertIn("reasoning-guard:", err)
                self.assert_notes(err, name, ("Hard memory cap",))

    def test_roofline_bad_input_prints_os_notes(self):
        for name, sensor in SENSORS.items():
            for args in (["--active-gib", "-1", "--bandwidth-gbs", "400"],
                         ["--measured-hardware", "/no/such/measured.json"]):
                with self.subTest(platform=name, args=args):
                    rc, _, err = self.run_cli(["roofline"] + args, sensor)
                    self.assertEqual(rc, 2)
                    self.assertIn("error:", err)
                    self.assert_notes(err, name, ("llama.cpp with CUDA", "llama.cpp with Metal"))

    def test_bandwidth_pool_bad_input_prints_os_notes(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                rc, _, err = self.run_cli(["bandwidth-pool", "--no-silicon", "--pcie-gen", "2"], sensor)
                self.assertEqual(rc, 2)
                self.assertIn("error:", err)
                self.assert_notes(err, name, ("Optane and NUMA placement", "Idle hardware probe"))

    def test_bench_engines_missing_results_prints_os_notes(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                rc, _, err = self.run_cli(["bench-engines", "--results", "/no/such/results.json"], sensor)
                self.assertEqual(rc, 2)
                self.assertIn("bench-engines:", err)
                self.assert_notes(err, name, ("llama.cpp with CUDA", "Basalt"))

    def test_export_results_missing_input_and_existing_output_print_os_notes(self):
        root = kept_dir()
        existing = os.path.join(root, "existing.json")
        with open(existing, "w") as f:
            f.write("KEEP")
        measurement = os.path.join(root, "measurement.json")
        with open(measurement, "w") as f:
            json.dump({"results": []}, f)
        for name, sensor in SENSORS.items():
            for args in (["/no/such/measurement.json"],
                         [measurement, "--out", existing]):
                with self.subTest(platform=name, args=args):
                    rc, _, err = self.run_cli(["export-results"] + args, sensor)
                    self.assertEqual(rc, 2)
                    self.assertIn("error:", err)
                    self.assert_notes(err, name, ("llama.cpp with CUDA", "Basalt"))
        with open(existing, encoding="utf-8") as f:
            self.assertEqual(f.read(), "KEEP")

    def test_find_models_bad_depth_prints_os_notes(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                rc, _, err = self.run_cli(["find-models", "--max-depth", "0"], sensor)
                self.assertEqual(rc, 2)
                self.assertIn("error:", err)
                self.assert_notes(err, name, ("Hard memory cap", "MLX"))

    def test_findings_check_mismatch_prints_os_notes(self):
        root = kept_dir()
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                with mock.patch.object(update2_findings, "check_against_bench",
                                       return_value=["bench/example/summary.json: mismatch"]):
                    rc, _, err = self.run_cli(["findings", "--check", root], sensor)
                self.assertEqual(rc, 1)
                self.assertIn("mismatch", err)
                self.assert_notes(err, name, ("Hard memory cap", "Direct I/O"))

    def test_gguf_audit_bad_pin_or_missing_row_pins_prints_os_notes(self):
        model = os.path.join(kept_dir(), "tiny.gguf")
        with open(model, "wb") as f:
            f.write(b"GGUF")
        for name, sensor in SENSORS.items():
            for extra in (["--pin", "bad"], ["--row-pins", "/no/such/row-pins.json"]):
                with self.subTest(platform=name, args=extra):
                    rc, _, err = self.run_cli(["gguf-audit", model] + extra, sensor,
                                              sysplat=SYSPLAT[name])
                    self.assertEqual(rc, 2)
                    self.assert_notes(err, name, ("This audit only reads the GGUF file.",),
                                      bullets=False)

    def test_profile_slow_and_speed_levers_bench_errors_print_os_notes(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name, cmd="profile-slow"):
                with mock.patch.object(profile_slow, "build_report",
                                       side_effect=OSError("bench directory does not exist")):
                    rc, _, err = self.run_cli(["profile-slow"], sensor)
                self.assertEqual(rc, 2)
                self.assertIn("profile-slow:", err)
                self.assert_notes(err, name, ("llama.cpp with CUDA",))
            with self.subTest(platform=name, cmd="speed-levers"):
                with mock.patch.object(speed_levers, "build_report",
                                       side_effect=OSError("bench directory does not exist")):
                    rc, _, err = self.run_cli(["speed-levers"], sensor)
                self.assertEqual(rc, 2)
                self.assertIn("speed-levers:", err)
                self.assert_notes(err, name, ("Basalt", "Hard memory cap"))

    def test_start_memory_and_diagnose_bad_input_print_os_notes(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name, cmd="start"):
                rc, _, err = self.run_cli(["start", "--model", "/no/such/model.gguf"], sensor)
                self.assertEqual(rc, 2)
                self.assertIn("error:", err)
                self.assert_notes(err, name, ("Settings saved as systemd drop-ins", "GPU unlock"))
            with self.subTest(platform=name, cmd="memory"):
                rc, _, err = self.run_cli(["memory", "--set", "999999"], sensor)
                self.assertEqual(rc, 2)
                self.assertIn("error:", err)
                self.assert_notes(err, name, ("Hard memory cap", "Compressed swap (zram)"))
            with self.subTest(platform=name, cmd="diagnose"):
                with mock.patch.object(diagnose, "default_evidence",
                                       return_value={"cap_gib": 8.0, "total_ram_mib": 32768.0}):
                    rc, _, err = self.run_cli(["diagnose", "--fix", "no-such-finding"], sensor)
                self.assertEqual(rc, 2)
                self.assertIn("no current finding with id", err)
                self.assert_notes(err, name, ("Hard memory cap", "Direct I/O"))

    def test_rotate_logs_missing_config_prints_os_notes(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                with mock.patch.object(logrotate.oslayer, "detect", return_value=sensor):
                    rc, _, err = self.run_cli(["rotate-logs", "--config", "/no/such/rotate.conf"], sensor)
                self.assertEqual(rc, 2)
                self.assert_notes(err, name, ("OS notes for rotate-logs:",))

    def test_time_to_answer_and_weight_audit_missing_file_keep_os_notes(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name, cmd="time-to-answer"):
                rc, out, _ = self.run_cli(["time-to-answer", "/no/such/response.json"], sensor)
                self.assertEqual(rc, 2)
                self.assertIn("time-to-answer: cannot read", out)
                self.assertIn("OS notes:", out)
                if name == "unknown":
                    self.assertIn(UNKNOWN_PHRASE, out)
                else:
                    self.assertIn(DETECTED_PHRASE[name], out)
            with self.subTest(platform=name, cmd="weight-audit"):
                with mock.patch.object(osport, "platform_name",
                                       return_value={"linux": "linux", "win32": "windows",
                                                     "darwin": "macos"}.get(SYSPLAT[name], "unknown")):
                    rc, out, _ = self.run_cli(["weight-audit", "/no/such/model.gguf"], sensor)
                self.assertEqual(rc, 2)
                self.assertIn("Cannot read GGUF file:", out)
                if name == "unknown":
                    self.assertIn(UNKNOWN_PHRASE, out)
                else:
                    expected = {"macos": "Saint detected macOS."}.get(name, DETECTED_PHRASE[name])
                    self.assertIn(expected, out)


class CliUiErrorOsNotesTests(unittest.TestCase):
    def run_ui(self, inputs, deps):
        out, err = io.StringIO(), io.StringIO()
        stdin = io.StringIO("".join(line + "\n" for line in inputs))
        ui = cli_ui.CliUi(stdin=stdin, stdout=out, stderr=err, deps=deps,
                          is_tty=lambda: True)
        rc = ui.run()
        text = out.getvalue() + err.getvalue()
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)
        return rc, text

    def assert_after_error(self, text, error_needle, name, extra=()):
        at = text.find(error_needle)
        self.assertNotEqual(at, -1, text[-2000:])
        tail = text[at:]
        self.assertIn(DETECTED_PHRASE[name], tail)
        for label in ("Linux:", "Windows:", "macOS:"):
            self.assertIn(label, tail)
        for phrase in extra:
            self.assertIn(phrase, tail)
        if name == "unknown":
            self.assertIn(UNKNOWN_PHRASE, tail)

    def test_cliff_replay_missing_file(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                rc, text = self.run_ui(
                    ["1", menu_number("cliff-replay"), "/no/such/cliff.jsonl",
                     back_number(), "4"], make_ui_deps(sensor))
                self.assertEqual(rc, 0)
                self.assert_after_error(
                    text, "cliff-replay: cannot read", name,
                    ("Compressed swap (zram)",
                     "Offline replay reads a log file and works the same on Linux, Windows and macOS"))

    def test_report_missing_day_and_invalid_date(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                rc, text = self.run_ui(
                    ["1", menu_number("report"), "2000-01-01", kept_dir(), "",
                     back_number(), "4"], make_ui_deps(sensor))
                self.assertEqual(rc, 0)
                self.assert_after_error(
                    text, "error: no data for 2000-01-01", name,
                    ("exclusive creation",
                     "Windows and macOS notes are simulated only, not tested on a real machine."))

    def test_cold_experts_missing_model(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                rc, text = self.run_ui(
                    ["1", menu_number("cold-experts"), "/no/such/model.gguf",
                     back_number(), "4"], make_ui_deps(sensor))
                self.assertEqual(rc, 0)
                self.assert_after_error(
                    text, "error:", name,
                    ("Direct I/O", "The model file itself is read with ordinary file permissions on Linux"))

    def test_profile_slow_missing_bench_dir(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                with mock.patch.object(profile_slow, "build_report",
                                       side_effect=OSError("bench directory does not exist")):
                    rc, text = self.run_ui(
                        ["1", menu_number("profile-slow"), back_number(), "4"],
                        make_ui_deps(sensor))
                self.assertEqual(rc, 0)
                self.assert_after_error(
                    text, "error: bench directory does not exist", name,
                    ("llama.cpp with CUDA",))

    def test_export_missing_file(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                rc, text = self.run_ui(
                    ["1", menu_number("export"), "/no/such/measurement.json",
                     back_number(), "4"], make_ui_deps(sensor))
                self.assertEqual(rc, 0)
                self.assert_after_error(text, "error:", name, ("Basalt",))

    def test_route_missing_config(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                rc, text = self.run_ui(
                    ["1", menu_number("route"), "/no/such/warm.json",
                     back_number(), "4"], make_ui_deps(sensor))
                self.assertEqual(rc, 0)
                # Route prints its OS explanation before the prompt, and the
                # error path does not repeat it.
                self.assertIn("error:", text)
                self.assertIn(DETECTED_PHRASE[name], text)
                self.assertIn("Settings saved as systemd drop-ins", text)
                for label in ("Linux:", "Windows:", "macOS:"):
                    self.assertIn(label, text)
                if name == "unknown":
                    self.assertIn(UNKNOWN_PHRASE, text)

    def test_reasoning_guard_invalid_n_ctx(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                rc, text = self.run_ui(
                    ["1", menu_number("reasoning-guard"), "0", back_number(), "4"],
                    make_ui_deps(sensor))
                self.assertEqual(rc, 0)
                # Reasoning guard prints its OS explanation before the prompt,
                # and the error path does not repeat it.
                self.assertIn("error:", text)
                self.assertIn(DETECTED_PHRASE[name], text)
                self.assertIn("Hard memory cap", text)
                for label in ("Linux:", "Windows:", "macOS:"):
                    self.assertIn(label, text)
                if name == "unknown":
                    self.assertIn(UNKNOWN_PHRASE, text)

    def test_roofline_negative_active_bytes(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                rc, text = self.run_ui(
                    ["1", menu_number("roofline"), "-1", "400",
                     back_number(), "4"], make_ui_deps(sensor))
                self.assertEqual(rc, 0)
                self.assert_after_error(text, "error:", name, ("llama.cpp with CUDA",))

    def test_bandwidth_pool_invalid_budget(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                rc, text = self.run_ui(
                    ["1", menu_number("bandwidth-pool"), "-5",
                     back_number(), "4"], make_ui_deps(sensor))
                self.assertEqual(rc, 0)
                self.assert_after_error(text, "error:", name, ("Optane and NUMA placement",))

    def test_bench_engines_missing_results_file(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                rc, text = self.run_ui(
                    ["1", menu_number("bench-engines"), "2", "/no/such/results.json",
                     back_number(), "4"], make_ui_deps(sensor))
                self.assertEqual(rc, 0)
                self.assert_after_error(text, "error:", name, ("llama.cpp with CUDA",))

    def test_snapshot_verify_and_speedup_not_routed_through_expert_error_helper(self):
        with mock.patch.object(cli_ui.CliUi, "_write_expert_os_notes",
                               side_effect=AssertionError("must not be called")):
            out = io.StringIO()
            ui = cli_ui.CliUi(stdin=io.StringIO(), stdout=out, stderr=io.StringIO(),
                              deps=make_ui_deps(SENSORS["linux"]), is_tty=lambda: True)
            ui.show_snapshot_verify()
            ui.show_snapshot_speedup()


if __name__ == "__main__":
    unittest.main()
