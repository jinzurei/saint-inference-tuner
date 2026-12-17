import io
import json
import unittest
from contextlib import redirect_stdout
from unittest import mock

from saint_observer import cli, cli_ui, optane_experts, oslayer

LINUX = {"os": "linux", "features": {"optane_numa": True}}
WINDOWS = {"os": "windows"}
OPTANE_LSBLK = json.dumps({"blockdevices": [
    {"name": "nvme1n1", "model": "INTEL MEMPEK1J016GAD", "size": 16000000000,
     "rota": False, "tran": "nvme"},
]})
OTHER_LSBLK = json.dumps({"blockdevices": [
    {"name": "nvme0n1", "model": "Other NVMe", "size": 1000000000,
     "rota": False, "tran": "nvme"},
]})


class OptaneExpertsTests(unittest.TestCase):
    def test_detect_only_does_not_run_mount_or_gpu_probes(self):
        calls = []

        def runner(args):
            calls.append(args)
            return OPTANE_LSBLK

        result = optane_experts.report(sensor=LINUX, runner=runner)
        text = optane_experts.render_text(result)
        self.assertEqual(result["status"], "detected")
        self.assertIn("detection only", text)
        self.assertIn("No speedup is claimed", text)
        self.assertIn("Linux:", text)
        self.assertIn("Windows:", text)
        self.assertIn("macOS:", text)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], "lsblk")

    def test_directory_on_optane_says_it_could_hold_cold_expert_slices(self):
        def runner(args):
            if args[0] == "lsblk" and "-J" in args:
                return OPTANE_LSBLK
            if args[0] == "findmnt":
                return "/dev/nvme1n1p1\n"
            return "nvme1n1p1\nnvme1n1\n"

        result = optane_experts.report(
            directory="/cold-experts", sensor=LINUX, runner=runner,
            isdir=lambda p: True)
        text = optane_experts.render_text(result)
        self.assertTrue(result["on_optane"])
        self.assertIn("is on a detected Optane device", text)
        self.assertIn("Optane could hold cold expert slices", text)
        self.assertIn("No speedup is claimed", text)

    def test_directory_on_other_disk_reports_not_optane(self):
        def runner(args):
            if args[0] == "lsblk" and "-J" in args:
                return OPTANE_LSBLK
            if args[0] == "findmnt":
                return "/dev/nvme0n1p1\n"
            return "nvme0n1p1\nnvme0n1\n"

        result = optane_experts.report(
            directory="/cold-experts", sensor=LINUX, runner=runner,
            isdir=lambda p: True)
        text = optane_experts.render_text(result)
        self.assertFalse(result["on_optane"])
        self.assertIn("is not on a detected Optane device", text)
        self.assertIn("could hold cold expert slices", text)

    def test_missing_directory_is_stated_plainly(self):
        def runner(args):
            if args[0] == "lsblk" and "-J" in args:
                return OPTANE_LSBLK
            raise AssertionError("missing directory must not be probed")

        result = optane_experts.report(
            directory="/no/such/dir", sensor=LINUX, runner=runner,
            isdir=lambda p: False)
        text = optane_experts.render_text(result)
        self.assertIn("Directory /no/such/dir does not exist.", text)
        self.assertNotEqual(result["status"], "unknown")
        self.assertIn("Linux:", text)
        self.assertIn("Windows:", text)
        self.assertIn("macOS:", text)

    def test_missing_directory_with_no_optane_mentions_both(self):
        result = optane_experts.report(
            directory="/no/such/dir", sensor=LINUX,
            runner=lambda args: OTHER_LSBLK, isdir=lambda p: False)
        text = optane_experts.render_text(result)
        self.assertEqual(result["status"], "not_detected")
        self.assertIn("does not exist", text)
        self.assertIn("No Optane drive was detected", text)

    def test_absence_is_detected_but_unavailable_probe_uses_exact_fallback(self):
        result = optane_experts.report(sensor=LINUX, runner=lambda args: OTHER_LSBLK)
        self.assertEqual(result["status"], "not_detected")
        self.assertIn("No Optane drive was detected",
                      optane_experts.render_text(result))
        unavailable = optane_experts.report(sensor=LINUX, runner=lambda args: None)
        rendered = optane_experts.render_text(unavailable)
        self.assertEqual(unavailable["status"], "unknown")
        self.assertIn(oslayer.UNKNOWN_PHRASE, rendered)
        self.assertIn("Linux:", rendered)
        self.assertIn("Windows:", rendered)
        self.assertIn("macOS:", rendered)

    def test_unresolvable_directory_uses_exact_fallback(self):
        def runner(args):
            if args[0] == "lsblk" and "-J" in args:
                return OPTANE_LSBLK
            return None

        result = optane_experts.report(
            directory="/cold-experts", sensor=LINUX, runner=runner,
            isdir=lambda p: True)
        rendered = optane_experts.render_text(result)
        self.assertIn(oslayer.UNKNOWN_PHRASE, rendered)
        self.assertIn("Linux:", rendered)
        self.assertIn("Windows:", rendered)
        self.assertIn("macOS:", rendered)

    def test_unsupported_os_uses_exact_fallback_without_probing(self):
        runner = mock.Mock(side_effect=AssertionError("unsupported OS must not probe"))
        result = optane_experts.report(sensor=WINDOWS, runner=runner)
        rendered = optane_experts.render_text(result)
        self.assertIn(oslayer.UNKNOWN_PHRASE, rendered)
        self.assertIn("Linux:", rendered)
        self.assertIn("Windows:", rendered)
        self.assertIn("macOS:", rendered)
        runner.assert_not_called()

    def test_unknown_linux_storage_support_does_not_probe_or_recommend(self):
        runner = mock.Mock(side_effect=AssertionError("unknown support must not probe"))
        sensor = {"os": "linux", "features": {"optane_numa": "unknown"}}
        result = optane_experts.report(sensor=sensor, runner=runner)
        self.assertEqual(result["status"], "unknown")
        self.assertIn(oslayer.UNKNOWN_PHRASE, result["lines"])
        runner.assert_not_called()

    def test_os_notes_name_the_detected_os(self):
        notes = "\n".join(optane_experts.os_notes(LINUX))
        self.assertIn("Saint detected Linux.", notes)
        self.assertIn("Linux:", notes)
        self.assertIn("Windows:", notes)
        self.assertIn("macOS:", notes)

    def test_cli_command_accepts_optional_directory(self):
        expected = optane_experts.build_report(
            [{"name": "nvme1n1", "model": "Optane"}], LINUX)
        with mock.patch.object(optane_experts, "report", return_value=expected):
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cli.main(["optane-experts"]), 0)
        self.assertIn("detection only", buf.getvalue())

    def test_cli_ui_expert_entry_is_read_only_and_injectable(self):
        expected = optane_experts.build_report(
            [{"name": "nvme1n1", "model": "Optane"}], LINUX)
        output = io.StringIO()
        ui = cli_ui.CliUi(
            stdin=io.StringIO("\n"), stdout=output, stderr=io.StringIO(),
            deps=cli_ui.CliUiDeps(os_sensor=LINUX), is_tty=lambda: True)
        with mock.patch.object(optane_experts, "report", return_value=expected) as report:
            ui.show_optane_experts()
        report.assert_called_once_with(directory=None, sensor=LINUX)
        self.assertIn("detection only", output.getvalue())

    def test_parser_registers_optional_directory(self):
        args = cli.build_parser().parse_args(["optane-experts", "/cold-experts"])
        self.assertEqual(args.directory, "/cold-experts")


if __name__ == "__main__":
    unittest.main()
