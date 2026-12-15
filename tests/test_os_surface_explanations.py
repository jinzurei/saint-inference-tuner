"""Every surface that now uses the OS layer: guided start, findings, the
memory slider, diagnose, find-models and the web UI OS panel. Each one is
checked on simulated Linux, Windows, macOS and unknown machines. No real
GPU, model or network is touched; nothing is written outside a scratch
state directory under the test TMPDIR.
"""
import json
import os
import sys
import tempfile
import threading
import types
import unittest
import urllib.error
import urllib.request

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import diagnose, find_models, guided_start, memory_cap
from saint_observer import oslayer, update2_findings, web_ui


class _Result:
    def __init__(self, returncode=0, stdout=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = ""


def _which(nvidia):
    def which(name):
        return "/usr/bin/nvidia-smi" if name == "nvidia-smi" and nvidia else None
    return which


def _run(nvidia):
    def run(argv):
        if list(argv) == ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]:
            return _Result(0, "NVIDIA GeForce RTX 6000 Blackwell\n") if nvidia else _Result(1, "")
        return _Result(127, "")
    return run


def _read_text(version):
    def read_text(path):
        return version if path == "/proc/version" else None
    return read_text


def simulate(os_name, arch="x86_64", nvidia=False):
    platform_system = {"linux": "Linux", "windows": "Windows",
                       "macos": "Darwin", "unknown": "Haiku"}[os_name]
    return oslayer.detect(platform_system=platform_system, machine=arch,
                          env={}, which=_which(nvidia), run=_run(nvidia),
                          read_text=_read_text(None))


SENSORS = {
    "linux": simulate("linux", nvidia=True),
    "windows": simulate("windows", nvidia=True),
    "macos": simulate("macos", arch="arm64"),
    "unknown": simulate("unknown"),
}

EXPECT = {
    "linux": "Saint detected Linux.",
    "windows": "Saint detected Windows.",
    "macos": "Saint detected macOS on Apple Silicon.",
    "unknown": "could not confirm support on this machine",
}


def assert_notes(tc, lines, os_name):
    joined = "\n".join(lines)
    tc.assertIn(EXPECT[os_name], joined)
    tc.assertIn("Linux:", joined)
    tc.assertIn("Windows:", joined)
    tc.assertIn("macOS:", joined)
    if os_name == "unknown":
        tc.assertIn("will not recommend", joined)
    tc.assertNotIn("\u2014", joined)
    tc.assertNotIn("\u2013", joined)


def _hardware():
    return {"gpu_name": "NVIDIA GeForce RTX 5060 Ti", "vram_total_mib": 16380.0,
            "vram_free_mib": 15000.0, "ram_total_mib": 65536.0,
            "ram_free_mib": 40000.0, "notes": []}


def _plan(sensor):
    hw = _hardware()
    scan = find_models.ScanResult(models=[], notes=[], searched=[], hardware=hw)
    deps = guided_start.Deps(
        hardware=hw, scan_fn=lambda dirs: scan,
        recommend_fn=lambda machine, model: {"engine_rows": [],
                                             "not_installed": []},
        cpu_fn=lambda: {}, has_tty=lambda: False,
        clock=lambda: ("20261215T000000Z", "2026-12-15T00:00:00Z"))
    return guided_start.build_plan(deps=deps, os_sensor=sensor)


class TestGuidedStartOsNotes(unittest.TestCase):
    def test_every_os_gets_per_feature_notes(self):
        for name, sensor in SENSORS.items():
            plan = _plan(sensor)
            assert_notes(self, plan.os_notes, name)
            text = guided_start.render_text(plan)
            self.assertIn("What this OS supports", text)
            data = json.loads(guided_start.render_json(plan))
            self.assertEqual(data["os_notes"], plan.os_notes)


class TestFindingsOsNotes(unittest.TestCase):
    def test_every_os_gets_per_feature_notes(self):
        for name, sensor in SENSORS.items():
            text = update2_findings.render_text(os_sensor=sensor)
            assert_notes(self, text.splitlines(), name)
            data = json.loads(update2_findings.as_json(os_sensor=sensor))
            assert_notes(self, data["os_notes"], name)


class TestMemoryOsNotes(unittest.TestCase):
    def _io(self):
        snap = {"total_mib": 16384.0, "total_gib": 16.0,
                "available_gib": 8.0, "system_and_apps_gib": 4.0,
                "tmpfs_held_gib": 0.0, "swap_total_gib": 0.0,
                "swap_free_gib": 0.0, "swap_is_zram": False,
                "vram_total_gib": None, "vram_used_gib": None}
        return memory_cap.MemoryIo(
            snapshot=snap, state_dir=tempfile.mkdtemp(prefix="os-explain-mem-"),
            has_tty=lambda: False, environ={})

    def test_every_os_gets_per_feature_notes(self):
        for name, sensor in SENSORS.items():
            view = memory_cap.memory_view(self._io(), os_sensor=sensor)
            assert_notes(self, view["os_notes"], name)
            text = memory_cap.render_memory(view)
            assert_notes(self, text.splitlines(), name)

    def test_cmd_memory_advice_path_carries_the_notes(self):
        args = types.SimpleNamespace(set_gib=None, reset=False, model=None,
                                     json=False)
        for name, sensor in SENSORS.items():
            import io
            out, err = io.StringIO(), io.StringIO()
            code = memory_cap.cmd_memory(args, out=out, err=err,
                                         io=self._io(), os_sensor=sensor)
            self.assertEqual(code, 0)
            assert_notes(self, out.getvalue().splitlines(), name)


class TestDiagnoseOsNotes(unittest.TestCase):
    def test_every_os_gets_per_feature_notes_on_clean_and_found(self):
        for name, sensor in SENSORS.items():
            clean = diagnose.render_text([], os_sensor=sensor)
            assert_notes(self, clean.splitlines(), name)
            ev = {"cap_gib": 4.0, "total_ram_mib": 32768.0}
            found = diagnose.render_text(diagnose.diagnose(ev),
                                         os_sensor=sensor)
            assert_notes(self, found.splitlines(), name)

    def test_cmd_diagnose_carries_the_notes(self):
        args = types.SimpleNamespace(fix=None, json=False)
        for name, sensor in SENSORS.items():
            import io
            out, err = io.StringIO(), io.StringIO()
            code = diagnose.cmd_diagnose(args, out=out, err=err,
                                         evidence_fn=lambda: {},
                                         os_sensor=sensor)
            self.assertEqual(code, 0)
            assert_notes(self, out.getvalue().splitlines(), name)


class TestFindModelsOsNotes(unittest.TestCase):
    def test_every_os_gets_per_feature_notes(self):
        hw = _hardware()
        result = find_models.ScanResult(models=[], notes=[], searched=[],
                                        hardware=hw)
        for name, sensor in SENSORS.items():
            text = find_models.render_text(result, os_sensor=sensor)
            assert_notes(self, text.splitlines(), name)
            data = json.loads(find_models.render_json(result,
                                                      os_sensor=sensor))
            assert_notes(self, data["os_notes"], name)


class TestWebOsPanel(unittest.TestCase):
    def test_payload_for_every_os(self):
        for name, sensor in SENSORS.items():
            payload = web_ui.os_panel_payload(sensor)
            self.assertEqual(payload["sensor"]["os"], sensor["os"])
            assert_notes(self, payload["notes"], name)
            self.assertIn("Detected OS:", payload["report"])

    def test_api_os_route_is_read_only_and_serves_the_panel(self):
        sensor = SENSORS["linux"]
        deps = {"os": lambda: web_ui.os_panel_payload(sensor)}
        server = web_ui.make_server("127.0.0.1", 0, deps=deps)
        thread = threading.Thread(target=server.serve_forever,
                                  kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        base = "http://127.0.0.1:%d" % server.server_address[1]
        try:
            with urllib.request.urlopen(base + "/api/os", timeout=10) as r:
                self.assertEqual(r.status, 200)
                data = json.loads(r.read().decode("utf-8", "replace"))
            self.assertTrue(data["ok"])
            assert_notes(self, data["notes"], "linux")
            req = urllib.request.Request(base + "/api/os", data=b"{}",
                                         method="POST")
            try:
                urllib.request.urlopen(req, timeout=10)
                code = 200
            except urllib.error.HTTPError as e:
                code = e.code
            self.assertEqual(code, 405)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(5)

    def test_page_has_the_os_panel(self):
        self.assertIn('id="os-panel"', web_ui.PAGE)
        self.assertIn('getJSON("/api/os"', web_ui.PAGE)


if __name__ == "__main__":
    unittest.main()
