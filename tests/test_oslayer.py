"""Tests for oslayer: the OS detection layer (step 1 of the cross-OS work). Simulates eight
machines through injected callables, checks the feature rules, the fail safe available(),
that explain() names the detected OS for every feature on every machine, the macOS warn-only
cap wording, the unknown-OS could not confirm wording, the no-dash wording rule, and that the
"os" subcommand runs."""
import json
import os
import subprocess
import sys
import types
import unittest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import oslayer

NVIDIA_SMI = types.SimpleNamespace(returncode=0, stdout="NVIDIA GeForce RTX 6000 Blackwell\n", stderr="")


class _Result:
    def __init__(self, returncode=0, stdout=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = ""


def make_which(nvidia=False):
    def which(name):
        if name == "nvidia-smi" and nvidia:
            return "/usr/bin/nvidia-smi"
        return None
    return which


def make_run(nvidia=False, rc=0, stdout="NVIDIA GeForce RTX 6000 Blackwell\n"):
    def run(argv):
        if list(argv) == ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]:
            if nvidia:
                return _Result(rc, stdout if rc == 0 else "")
            return _Result(1, "")
        return _Result(127, "")
    return run


def make_read_text(version=None):
    def read_text(path):
        if path == "/proc/version" and version is not None:
            return version
        return None
    return read_text


def simulate(os_name, arch="x86_64", nvidia=False, version=None):
    """Build a sensor dict for a simulated machine. os_name: linux/windows/macos/unknown."""
    platform_system = {"linux": "Linux", "windows": "Windows", "macos": "Darwin", "unknown": "Haiku"}[os_name]
    return oslayer.detect(platform_system=platform_system, machine=arch, env={},
                          which=make_which(nvidia),
                          run=make_run(nvidia),
                          read_text=make_read_text(version))


def all_sensors():
    return {
        "linux_nvidia": simulate("linux", nvidia=True),
        "linux_no_gpu": simulate("linux"),
        "wsl": simulate("linux", version="Linux version 5.15.0-microsoft-standard-WSL2 #1 SMP", nvidia=False),
        "windows_nvidia": simulate("windows", nvidia=True),
        "windows_no_gpu": simulate("windows"),
        "macos_as": simulate("macos", arch="arm64"),
        "macos_intel": simulate("macos", arch="x86_64"),
        "unknown_os": simulate("unknown"),
    }


def every_explain_text(sensor):
    out = []
    for fid in oslayer.FEATURE_IDS:
        out.extend(oslayer.EXPLAIN[fid]["explain"](fid, sensor))
    return out


class DetectTests(unittest.TestCase):
    def test_linux_with_nvidia(self):
        s = all_sensors()["linux_nvidia"]
        self.assertEqual(s["os"], "linux")
        self.assertFalse(s["wsl"])
        self.assertEqual(s["chip"], "x86_64")
        self.assertEqual(s["gpu_backend"], "cuda")
        self.assertFalse(s["unified_memory"])
        f = s["features"]
        for fid in ("systemd_memory_cap", "proc_sys_readings", "cgroup_pressure", "zram",
                    "direct_io", "optane_numa", "gpu_unlock", "systemd_dropin_settings"):
            self.assertIs(f[fid], True, fid)
        self.assertIs(f["hard_memory_cap"], True)
        self.assertIs(f["basalt"], True)
        self.assertIs(f["llama_cpp_cuda"], True)
        self.assertIs(f["job_object_memory_cap"], False)
        self.assertIs(f["llama_cpp_metal"], False)
        self.assertIs(f["mlx"], False)

    def test_linux_without_gpu(self):
        s = all_sensors()["linux_no_gpu"]
        self.assertEqual(s["gpu_backend"], "none")
        f = s["features"]
        self.assertIs(f["gpu_unlock"], False)
        self.assertIs(f["basalt"], False)
        self.assertIs(f["llama_cpp_cuda"], False)
        self.assertIs(f["systemd_memory_cap"], True)

    def test_wsl_detected_by_microsoft_in_proc_version(self):
        s = all_sensors()["wsl"]
        self.assertEqual(s["os"], "linux")
        self.assertTrue(s["wsl"])
        self.assertIs(s["features"]["systemd_memory_cap"], True)

    def test_windows_with_nvidia(self):
        s = all_sensors()["windows_nvidia"]
        self.assertEqual(s["os"], "windows")
        self.assertFalse(s["wsl"])
        self.assertEqual(s["chip"], "x86_64")
        self.assertEqual(s["gpu_backend"], "cuda")
        f = s["features"]
        self.assertIs(f["job_object_memory_cap"], True)
        self.assertIs(f["basalt"], True)
        self.assertIs(f["llama_cpp_cuda"], True)
        for fid in oslayer.LINUX_ONLY_IDS:
            self.assertIs(f[fid], False, fid)
        self.assertIs(f["gpu_unlock"], False)

    def test_windows_without_gpu(self):
        s = all_sensors()["windows_no_gpu"]
        self.assertEqual(s["gpu_backend"], "none")
        f = s["features"]
        self.assertIs(f["basalt"], False)
        self.assertIs(f["llama_cpp_cuda"], False)
        self.assertIs(f["job_object_memory_cap"], True)

    def test_macos_apple_silicon(self):
        s = all_sensors()["macos_as"]
        self.assertEqual(s["os"], "macos")
        self.assertEqual(s["chip"], "apple_silicon")
        self.assertEqual(s["gpu_backend"], "metal")
        self.assertTrue(s["unified_memory"])
        f = s["features"]
        self.assertIs(f["llama_cpp_metal"], True)
        self.assertIs(f["mlx"], True)
        self.assertIs(f["hard_memory_cap"], False)
        self.assertIs(f["basalt"], False)
        self.assertIs(f["llama_cpp_cuda"], False)
        for fid in oslayer.LINUX_ONLY_IDS:
            self.assertIs(f[fid], False, fid)
        self.assertIs(f["job_object_memory_cap"], False)

    def test_macos_intel(self):
        s = all_sensors()["macos_intel"]
        self.assertEqual(s["chip"], "intel_mac")
        self.assertEqual(s["gpu_backend"], "none")
        self.assertFalse(s["unified_memory"])
        f = s["features"]
        self.assertIs(f["llama_cpp_metal"], False)
        self.assertIs(f["mlx"], False)

    def test_unknown_os(self):
        s = all_sensors()["unknown_os"]
        self.assertEqual(s["os"], "unknown")
        f = s["features"]
        for fid in oslayer.FEATURE_IDS:
            self.assertEqual(f[fid], "unknown", fid)
        self.assertEqual(s["gpu_backend"], "unknown")

    def test_nvidia_smi_found_but_fails_is_unknown(self):
        s = oslayer.detect(platform_system="Linux", machine="x86_64", env={},
                           which=make_which(True), run=make_run(True, rc=1),
                           read_text=make_read_text(None))
        self.assertEqual(s["gpu_backend"], "unknown")
        self.assertEqual(s["features"]["gpu_unlock"], "unknown")
        self.assertEqual(s["features"]["llama_cpp_cuda"], "unknown")
        self.assertEqual(s["features"]["basalt"], "unknown")


class AvailableTests(unittest.TestCase):
    def test_available_true_only_for_true(self):
        s = all_sensors()["linux_nvidia"]
        f = s["features"]
        self.assertTrue(oslayer.available(f, "systemd_memory_cap"))
        self.assertTrue(oslayer.available(f, "basalt"))
        self.assertTrue(oslayer.available(f, "hard_memory_cap"))
        self.assertFalse(oslayer.available(f, "mlx"))
        self.assertTrue(oslayer.available(f, "gpu_unlock"))
        self.assertFalse(oslayer.available({"systemd_memory_cap": "unknown"}, "systemd_memory_cap"))
        self.assertFalse(oslayer.available({"systemd_memory_cap": False}, "systemd_memory_cap"))
        self.assertFalse(oslayer.available({}, "systemd_memory_cap"))
        self.assertFalse(oslayer.available(None, "systemd_memory_cap"))
        self.assertFalse(oslayer.available(f, "no_such_feature"))


class ExplainTests(unittest.TestCase):
    def test_explain_names_detected_os_for_every_feature(self):
        for name, s in all_sensors().items():
            if s["os"] == "unknown":
                continue
            for fid in oslayer.FEATURE_IDS:
                sentences = oslayer.EXPLAIN[fid]["explain"](fid, s)
                self.assertGreaterEqual(len(sentences), 2, (name, fid))
                self.assertLessEqual(len(sentences), 4, (name, fid))
                joined = " ".join(sentences)
                if s["os"] == "linux":
                    expect = "Linux under WSL" if s["wsl"] else "Linux"
                    self.assertIn("Saint detected " + expect + ".", sentences[0], (name, fid))
                elif s["os"] == "windows":
                    self.assertIn("Saint detected Windows.", sentences[0], (name, fid))
                elif s["os"] == "macos":
                    chip = "macOS on Apple Silicon" if s["chip"] == "apple_silicon" else "macOS on Intel"
                    self.assertIn("Saint detected " + chip + ".", sentences[0], (name, fid))

    def test_macos_cap_is_warn_only(self):
        s = all_sensors()["macos_as"]
        joined = " ".join(oslayer.EXPLAIN["hard_memory_cap"]["explain"]("hard_memory_cap", s))
        self.assertIn("warn", joined)
        self.assertIn("iogpu.wired_limit_mb", joined)
        self.assertIn("no equivalent hard cap", joined)

    def test_unknown_os_says_could_not_confirm(self):
        s = all_sensors()["unknown_os"]
        for fid in oslayer.FEATURE_IDS:
            sentences = oslayer.EXPLAIN[fid]["explain"](fid, s)
            self.assertEqual(sentences, [oslayer.UNKNOWN_PHRASE], fid)
            self.assertIn("could not confirm support on this machine", sentences[0])
        joined = " ".join(every_explain_text(s))
        self.assertIn("Saint could not confirm support on this machine, so it will not recommend this.", joined)

    def test_no_em_or_en_dashes_anywhere_in_explain_text(self):
        for name, s in all_sensors().items():
            for fid in oslayer.FEATURE_IDS:
                for sentence in oslayer.EXPLAIN[fid]["explain"](fid, s):
                    self.assertNotIn("\u2014", sentence, (name, fid))
                    self.assertNotIn("\u2013", sentence, (name, fid))

    def test_windows_job_object_cap_does_not_claim_tested_support(self):
        s = all_sensors()["windows_nvidia"]
        joined = " ".join(oslayer.EXPLAIN["job_object_memory_cap"]["explain"]("job_object_memory_cap", s))
        self.assertIn("has not run this on Windows yet", joined)
        self.assertNotIn("tested and verified", joined.lower())

    def test_basalt_facts(self):
        s = all_sensors()["windows_nvidia"]
        joined = " ".join(oslayer.EXPLAIN["basalt"]["explain"]("basalt", s))
        self.assertIn("NVIDIA Blackwell", joined)
        mac = all_sensors()["macos_as"]
        joined = " ".join(oslayer.EXPLAIN["basalt"]["explain"]("basalt", mac))
        self.assertIn("not on Apple or Metal", joined)


class RenderReportTests(unittest.TestCase):
    def test_report_has_header_lines_and_feature_blocks(self):
        s = all_sensors()["linux_nvidia"]
        text = oslayer.render_os_report(s)
        self.assertIn("Detected OS: Linux", text)
        self.assertIn("Chip: x86_64", text)
        self.assertIn("GPU backend: cuda", text)
        for fid in oslayer.FEATURE_IDS:
            if fid in ("job_object_memory_cap", "llama_cpp_metal", "mlx"):
                self.assertIn(fid + ": not available", text, fid)
            else:
                self.assertIn(fid + ": available", text, fid)
            self.assertIn("  Linux:", text)
            self.assertIn("  Windows:", text)
            self.assertIn("  macOS:", text)
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)

    def test_report_warn_only_label_on_macos(self):
        s = all_sensors()["macos_as"]
        text = oslayer.render_os_report(s)
        self.assertIn("hard_memory_cap: warn only", text)
        self.assertIn("mlx: available", text)
        self.assertIn("basalt: not available", text)

    def test_report_unknown_os_labels(self):
        s = all_sensors()["unknown_os"]
        text = oslayer.render_os_report(s)
        self.assertIn("Detected OS: unknown", text)
        for fid in oslayer.FEATURE_IDS:
            self.assertIn(fid + ": could not confirm", text, fid)
        self.assertIn(oslayer.UNKNOWN_PHRASE, text)


class OsSubcommandTests(unittest.TestCase):
    def run_cli(self, *args):
        env = dict(os.environ, PYTHONPATH=SRC, PYTHONDONTWRITEBYTECODE="1")
        env["XDG_CONFIG_HOME"] = os.path.join(os.environ.get("TMPDIR", "."), "oslayer-noconf")
        return subprocess.run([sys.executable, "-m", "saint_observer.cli", *args],
                              capture_output=True, text=True, env=env, timeout=60, check=False)

    def test_os_subcommand_runs_and_prints_report(self):
        p = self.run_cli("os")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertNotIn("Traceback", p.stderr)
        self.assertIn("Detected OS:", p.stdout)
        self.assertIn("Chip:", p.stdout)
        self.assertIn("GPU backend:", p.stdout)
        self.assertNotIn("\u2014", p.stdout)
        self.assertNotIn("\u2013", p.stdout)

    def test_os_json_keeps_sensor_and_includes_plain_language_report(self):
        p = self.run_cli("os", "--json")
        self.assertEqual(p.returncode, 0, p.stderr)
        payload = json.loads(p.stdout)
        self.assertIn("features", payload)
        self.assertIn("os_report", payload)
        for system in ("Linux:", "Windows:", "macOS:"):
            self.assertIn(system, payload["os_report"])

    def test_os_subcommand_json_flag(self):
        p = self.run_cli("os", "--json")
        self.assertEqual(p.returncode, 0, p.stderr)
        d = json.loads(p.stdout)
        for key in ("os", "wsl", "arch", "chip", "gpu_backend", "unified_memory", "features"):
            self.assertIn(key, d)
        for fid in oslayer.FEATURE_IDS:
            self.assertIn(fid, d["features"])

    def test_os_subcommand_help(self):
        p = self.run_cli("os", "--help")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("--json", p.stdout)
        self.assertIn("examples:", p.stdout)


class CliffSubcommandTests(unittest.TestCase):
    """The cliff-replay subcommand is read only, report only, and takes no action."""

    def run_cli(self, *args):
        env = dict(os.environ, PYTHONPATH=SRC, PYTHONDONTWRITEBYTECODE="1")
        return subprocess.run([sys.executable, "-m", "saint_observer.cli", *args],
                              capture_output=True, text=True, env=env, timeout=60, check=False)

    def test_cliff_replay_missing_file(self):
        p = self.run_cli("cliff-replay", "/nonexistent/cliff-replay-target.jsonl")
        self.assertIn("cannot read", p.stderr)
        self.assertNotIn("Traceback", p.stderr)

    def test_cliff_replay_help(self):
        p = self.run_cli("cliff-replay", "--help")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("--json", p.stdout)
        self.assertIn("saint-tuner cliff-replay", p.stdout)
        self.assertNotIn("\u2014", p.stdout)
        self.assertNotIn("\u2013", p.stdout)


if __name__ == "__main__":
    unittest.main()