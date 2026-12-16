"""Focused tests for the nine hardware CLI features.

Checks that each feature explains why it helps in lay and technical speech
with pros and cons, names the detected OS with Linux/Windows/macOS notes,
prints the exact unknown-support sentence without recommending hardware when
detection is unknown, keeps gpu-unlock read-only and per-GPU/per-part, and
registers every hardware command in the describe manifest. All probes and
apply steps are injected; temporary GGUF fixtures are never deleted.
"""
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
from saint_observer import (  # noqa: E402
    bandwidth_pool, cli, cli_ui, cold_expert_tuner, describe, gguf_bytes as gb,
    gpu_unlock, idle_hardware, igpu_check, npu_check, optane_experts,
    optane_snapshot, oslayer, second_gpu, silicon_probe, ternary_kernel,
)

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE
DETECTED = {
    "linux": "Saint detected Linux.",
    "windows": "Saint detected Windows.",
    "macos": "Saint detected macOS on Apple Silicon.",
}
HARDWARE_COMMANDS = (
    "idle-hardware", "igpu-check", "npu-check", "second-gpu",
    "optane-snapshot", "optane-experts", "gpu-unlock", "bandwidth-pool",
    "cold-experts", "ternary-kernel",
)
REAL_MODEL = "/home/jin/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf"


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


def simulate_linux_nvidia():
    return oslayer.detect(
        platform_system="Linux", machine="x86_64", env={},
        which=lambda n: "/usr/bin/nvidia-smi" if n == "nvidia-smi" else None,
        run=lambda a: types.SimpleNamespace(
            returncode=0, stdout="NVIDIA GeForce RTX 5060 Ti\n"),
        read_text=lambda p: None)


SENSORS_NVIDIA = dict(SENSORS, linux=simulate_linux_nvidia())

NVIDIA_LINE = "NVIDIA GeForce RTX 5060 Ti, 570.00, 180, 180, 216, 3120, 14001"
AMD_CARD = [{"card": "card0", "driver": "amdgpu", "vendor": "amd",
             "kind": "integrated", "name": "AMD Radeon 610M (Granite Ridge iGPU)",
             "device_id": "13c0"}]


def _write_string(handle, text):
    raw = text.encode("utf-8")
    handle.write(struct.pack("<Q", len(raw)))
    handle.write(raw)


def make_moe_gguf(path):
    tensors = [("blk.0.ffn_up_exps.weight", [1024, 4, 4]),
               ("blk.0.ffn_gate_shexp.weight", [64, 4])]
    meta = {"general.architecture": (8, "qwen3moe"),
            "qwen3moe.block_count": (4, 1),
            "qwen3moe.expert_count": (4, 4),
            "qwen3moe.expert_used_count": (4, 2),
            "general.alignment": (4, 4096)}
    with open(path, "xb") as handle:
        handle.write(gb.GGUF_MAGIC)
        handle.write(struct.pack("<I", 3))
        handle.write(struct.pack("<Q", len(tensors)))
        handle.write(struct.pack("<Q", len(meta)))
        for key, (vt, value) in meta.items():
            _write_string(handle, key)
            handle.write(struct.pack("<I", vt))
            if vt == 8:
                _write_string(handle, value)
            else:
                handle.write(struct.pack("<I", value))
        offset = 0
        for name, dims in tensors:
            _write_string(handle, name)
            handle.write(struct.pack("<I", len(dims)))
            for d in dims:
                handle.write(struct.pack("<Q", d))
            handle.write(struct.pack("<I", 0))
            handle.write(struct.pack("<Q", offset))
            offset += 4 * 1024 * 4 * 4 if "exps" in name else 4 * 64 * 4
        end = handle.tell()
        handle.write(b"\0" * ((4096 - end % 4096) % 4096))
        handle.write(b"\0" * offset)
    return path


def run_cli(argv, sensor):
    out, err = io.StringIO(), io.StringIO()
    with mock.patch.object(oslayer, "detect", return_value=sensor), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli.main(argv)
    return rc, out.getvalue(), err.getvalue()


class HardwareOutputRequirementsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="hw-features-")
        self.model = make_moe_gguf(os.path.join(self.tmp, "moe.gguf"))
        self.linux_probe = {
            "platform": "linux",
            "gpus": [
                {"card": "card1", "driver": "nvidia", "vendor": "nvidia",
                 "kind": "discrete", "name": "Fake RTX"},
                {"card": "card2", "driver": "nvidia", "vendor": "nvidia",
                 "kind": "discrete", "name": "Fake RTX Two"},
                {"card": "card0", "driver": "amdgpu", "vendor": "amd",
                 "kind": "integrated", "name": "Fake iGPU"},
            ],
            "disks": [{"name": "nvme1n1", "model": "INTEL MEMPEK1J016GAD",
                       "class": "optane", "in_swap": False}],
            "notes": [],
        }
        self.nvidia_info = gpu_unlock.preflight(
            run=lambda cmd: NVIDIA_LINE, cards=AMD_CARD)

    def _run_feature(self, command, sensor):
        with mock.patch.object(idle_hardware.silicon_probe, "probe",
                               return_value=self.linux_probe), \
                mock.patch.object(idle_hardware, "read_accel",
                                  return_value=[{"name": "accel0", "driver": "fake_vpu"}]), \
                mock.patch.object(silicon_probe, "probe",
                                  return_value=self.linux_probe), \
                mock.patch.object(gpu_unlock, "preflight",
                                  return_value=self.nvidia_info):
            if command == "cold-experts":
                argv = ["cold-experts", "--model", self.model]
            elif command == "gpu-unlock":
                argv = ["gpu-unlock", "--i-accept-the-risk"]
            elif command == "optane-snapshot":
                argv = ["optane-snapshot", self.tmp]
            elif command == "optane-experts":
                argv = ["optane-experts", self.tmp]
            else:
                argv = [command]
            return run_cli(argv, sensor)

    def test_all_nine_features_explain_lay_and_technical_with_pros_and_cons(self):
        for command in HARDWARE_COMMANDS:
            with self.subTest(command=command):
                rc, out, err = self._run_feature(command, SENSORS_NVIDIA["linux"])
                self.assertEqual(rc, 0, err)
                self.assertNotIn("\u2014", out)
                self.assertNotIn("\u2013", out)
                self.assertIn("what:", out)
                self.assertIn("Technical:", out)
                self.assertIn("pros:", out)
                self.assertIn("cons:", out)
                if command == "gpu-unlock":
                    self.assertNotIn("sudo", out)
                    self.assertNotIn("nvidia-smi -pl", out)
                    self.assertIn("1. Power limit", out)
                    self.assertIn("2. Core clock", out)
                    self.assertIn("3. Memory clock", out)

    def test_all_nine_features_name_detected_os_and_os_differences(self):
        for os_name, sensor in SENSORS.items():
            for command in HARDWARE_COMMANDS:
                with self.subTest(os=os_name, command=command):
                    rc, out, err = self._run_feature(command, sensor)
                    self.assertEqual(rc, 0, err)
                    if os_name == "unknown":
                        self.assertIn(UNKNOWN_PHRASE, out)
                    else:
                        self.assertIn(DETECTED[os_name], out)
                        self.assertIn("Linux", out)
                        self.assertIn("Windows", out)
                        self.assertIn("macOS", out)


class BandwidthPoolSensorGateTests(unittest.TestCase):
    def test_unknown_and_non_linux_sensors_skip_silicon_probe(self):
        for os_name in ("unknown", "windows", "macos"):
            probe = mock.Mock(side_effect=AssertionError("must not probe silicon"))
            with self.subTest(os=os_name), \
                    mock.patch.object(silicon_probe, "probe", probe):
                rc, out, err = run_cli(["bandwidth-pool"], SENSORS[os_name])
            self.assertEqual(rc, 0, err)
            probe.assert_not_called()
            self.assertIn("best split:", out)
            self.assertNotIn("tier optane_cold_experts", out)
            if os_name == "unknown":
                self.assertIn(UNKNOWN_PHRASE, out)

    def test_linux_sensor_still_includes_silicon_tiers(self):
        probe_result = {
            "platform": "linux",
            "gpus": [],
            "disks": [{"name": "nvme1n1", "model": "INTEL MEMPEK1J016GAD",
                       "class": "optane", "in_swap": False}],
            "notes": [],
        }
        with mock.patch.object(silicon_probe, "probe", return_value=probe_result):
            rc, out, err = run_cli(["bandwidth-pool"], SENSORS["linux"])
        self.assertEqual(rc, 0, err)
        self.assertIn("tier optane_cold_experts", out)

    def test_cli_ui_bandwidth_pool_passes_injected_sensor(self):
        output = io.StringIO()
        ui = cli_ui.CliUi(stdin=io.StringIO("\n"), stdout=output,
                          stderr=io.StringIO(),
                          deps=cli_ui.CliUiDeps(os_sensor=SENSORS["unknown"]),
                          is_tty=lambda: True)
        with mock.patch.object(silicon_probe, "probe",
                               side_effect=AssertionError("must not probe")):
            ui.show_bandwidth_pool()
        self.assertIn(UNKNOWN_PHRASE, output.getvalue())


class GpuUnlockNonNvidiaAndInteractiveTests(unittest.TestCase):
    def test_preflight_keeps_non_nvidia_cards_when_nvidia_smi_fails(self):
        info = gpu_unlock.preflight(run=lambda cmd: None, cards=AMD_CARD)
        self.assertTrue(info["ok"])
        self.assertEqual(info["nvidia_count"], 0)
        self.assertEqual(len(info["gpus"]), 1)
        self.assertFalse(info["gpus"][0]["tunable"])
        self.assertFalse(gpu_unlock.plan(info, power_limit_w=180)["ok"])

        out = gpu_unlock.main_flow(True, info)
        self.assertIn("AMD Radeon 610M", out)
        self.assertIn("gpu-unlock does not apply to this GPU", out)
        self.assertIn("None of the three components", out)
        self.assertIn("No NVIDIA GPU was available for tuning", out)
        self.assertNotIn("sudo", out)
        self.assertNotIn("nvidia-smi -pl", out)

    def test_preflight_without_any_gpu_still_reports_failure(self):
        info = gpu_unlock.preflight(run=lambda cmd: None, cards=[])
        self.assertFalse(info["ok"])
        self.assertIn("reason", info)

    def test_cli_ui_asks_yes_no_per_gpu_and_part_and_undo(self):
        info = gpu_unlock.preflight(run=lambda cmd: NVIDIA_LINE, cards=AMD_CARD)
        deps = cli_ui.CliUiDeps(
            os_sensor=SENSORS_NVIDIA["linux"],
            gpu_run=lambda cmd: NVIDIA_LINE,
            gpu_cards=AMD_CARD,
            gpu_apply=mock.Mock(return_value=(True, "ok")),
        )
        deps.gpu_clock_apply = mock.Mock(return_value=(True, "ok"))
        with mock.patch.object(gpu_unlock, "preflight", return_value=info):
            output = io.StringIO()
            ui = cli_ui.CliUi(stdin=io.StringIO("n\nn\nn\n"),
                              stdout=output, stderr=io.StringIO(),
                              deps=deps, is_tty=lambda: True)
            ui.show_gpu_unlock()
            text = output.getvalue()
            self.assertIn("Apply the power limit change on GPU 1", text)
            self.assertIn("Apply the core clock lock on GPU 1", text)
            self.assertIn("Apply a memory clock change on GPU 1", text)
            self.assertNotIn("Apply the power limit change on GPU 2", text)
            deps.gpu_apply.assert_not_called()
            deps.gpu_clock_apply.assert_not_called()

            output = io.StringIO()
            ui = cli_ui.CliUi(stdin=io.StringIO("y\nn\ny\ny\n"),
                              stdout=output, stderr=io.StringIO(),
                              deps=deps, is_tty=lambda: True)
            ui.show_gpu_unlock()
            text = output.getvalue()
            self.assertIn("Undo the power limit change on GPU 1", text)
            self.assertIn("memory clock on GPU 1 was not changed", text)
            self.assertEqual(deps.gpu_apply.call_args_list[0].args[0], 216)
            self.assertEqual(deps.gpu_apply.call_args_list[1].args[0], 180)
            deps.gpu_clock_apply.assert_not_called()

    def test_apply_and_undo_failures_report_actual_driver_details(self):
        info = gpu_unlock.preflight(run=lambda cmd: NVIDIA_LINE, cards=[])
        deps = cli_ui.CliUiDeps(
            os_sensor=SENSORS_NVIDIA["linux"],
            gpu_run=lambda cmd: NVIDIA_LINE,
            gpu_cards=[],
            gpu_apply=mock.Mock(side_effect=[
                (False, "driver refused power limit"),
                (False, "permission denied while restoring"),
            ]),
        )
        deps.gpu_clock_apply = mock.Mock(
            return_value=(False, "clock lock unsupported"))
        with mock.patch.object(gpu_unlock, "preflight", return_value=info):
            output = io.StringIO()
            ui = cli_ui.CliUi(stdin=io.StringIO("y\ny\ny\n"),
                              stdout=output, stderr=io.StringIO(),
                              deps=deps, is_tty=lambda: True)
            ui.show_gpu_unlock()
            text = output.getvalue()
            self.assertIn("Saint could not apply the power limit: driver refused power limit", text)
            self.assertIn("Saint could not lock the core clock: clock lock unsupported", text)
            self.assertNotIn("without administrator permission", text)
            self.assertIn("Saint does not change the memory clock, so nothing was changed.", text)

            deps.gpu_apply.reset_mock()
            deps.gpu_apply.side_effect = [
                (True, "applied"),
                (False, "permission denied while restoring"),
            ]
            output = io.StringIO()
            ui = cli_ui.CliUi(stdin=io.StringIO("y\nn\nn\ny\n"),
                              stdout=output, stderr=io.StringIO(),
                              deps=deps, is_tty=lambda: True)
            ui.show_gpu_unlock()
            self.assertIn(
                "could not restore the power limit on GPU 1: permission denied while restoring",
                output.getvalue())

    def test_power_limit_without_default_has_no_apply_prompt(self):
        partial = gpu_unlock.preflight(
            run=lambda cmd: "NVIDIA GPU, 570.00, 180, N/A, 216, 3120, 14001",
            cards=[])
        deps = cli_ui.CliUiDeps(
            os_sensor=SENSORS_NVIDIA["linux"],
            gpu_run=lambda cmd: None,
            gpu_cards=[],
            gpu_apply=mock.Mock(return_value=(True, "unexpected")),
        )
        deps.gpu_clock_apply = mock.Mock(return_value=(False, "unused"))
        with mock.patch.object(gpu_unlock, "preflight", return_value=partial):
            output = io.StringIO()
            ui = cli_ui.CliUi(stdin=io.StringIO("n\nn\n"), stdout=output,
                              stderr=io.StringIO(), deps=deps,
                              is_tty=lambda: True)
            ui.show_gpu_unlock()

        text = output.getvalue()
        self.assertIn("cannot safely undo", text)
        self.assertNotIn("Apply the power limit change on GPU 1", text)
        deps.gpu_apply.assert_not_called()


class DescribeAndRealModelTests(unittest.TestCase):
    def test_describe_lists_exit_codes_for_all_nine_hardware_commands(self):
        manifest = describe.build_manifest(cli.build_parser())
        codes = {entry["code"]: set(entry["subcommands"])
                 for entry in manifest["exit_codes"]}
        for command in HARDWARE_COMMANDS:
            with self.subTest(command=command):
                self.assertIn(command, codes[0])
                self.assertIn(command, codes[2])
        self.assertIn("ternary-kernel", codes[1])

    def test_ternary_self_check_mismatch_returns_exit_1(self):
        with mock.patch.object(ternary_kernel, "self_check",
                               return_value=(False, [("integer", [1], [2], False)])):
            rc = ternary_kernel.cmd_ternary_kernel(os_sensor=SENSORS["linux"],
                                                   out=io.StringIO())
        self.assertEqual(rc, 1)

    @unittest.skipUnless(os.path.isfile(REAL_MODEL), "configured real GGUF model not present")
    def test_real_configured_model_header_plan(self):
        with open(REAL_MODEL, "rb") as handle:
            before = handle.read(64)
        rc, out, err = run_cli(["cold-experts", "--model", REAL_MODEL],
                               SENSORS["linux"])
        self.assertEqual(rc, 0, err)
        self.assertIn("MoE layers with expert tensors: 40", out)
        self.assertIn("Technical:", out)
        self.assertIn("pros:", out)
        self.assertIn("cons:", out)
        with open(REAL_MODEL, "rb") as handle:
            self.assertEqual(handle.read(64), before)


if __name__ == "__main__":
    unittest.main()
