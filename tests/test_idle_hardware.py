"""Idle hardware report and gpu-unlock web parity tests. Everything is injected: no GPU
process is started, no real probe runs, nothing is written or deleted."""
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout
from unittest import mock

from saint_observer import cli, gpu_unlock, idle_hardware, oslayer, web_ui

LINUX = {"os": "linux", "wsl": False, "arch": "x86_64", "chip": "x86_64", "gpu_backend": "cuda",
         "unified_memory": False,
         "features": {"gpu_unlock": True, "idle_hardware_probe": True}}
LINUX_NO_GPU = dict(LINUX, gpu_backend="none", features={"gpu_unlock": False})
WINDOWS = {"os": "windows", "wsl": False, "arch": "x86_64", "chip": "x86_64", "gpu_backend": "cuda",
           "unified_memory": False, "features": {"gpu_unlock": False}}
MACOS = {"os": "macos", "wsl": False, "arch": "arm64", "chip": "apple_silicon", "gpu_backend": "metal",
         "unified_memory": True, "features": {"gpu_unlock": False}}
UNKNOWN = {"os": "unknown", "wsl": False, "arch": "unknown", "chip": "unknown",
           "gpu_backend": "unknown", "unified_memory": False, "features": {"gpu_unlock": "unknown"}}

DISCRETE = {"card": "card1", "driver": "nvidia", "vendor": "nvidia", "kind": "discrete",
            "name": "Fake RTX", "device_id": "2d04"}
DISCRETE2 = dict(DISCRETE, card="card2", name="Fake RTX Two")
INTEGRATED = {"card": "card0", "driver": "amdgpu", "vendor": "amd", "kind": "integrated",
              "name": "Fake iGPU", "device_id": "13c0"}
OPTANE = {"name": "nvme1n1", "model": "INTEL MEMPEK1J016GAD", "class": "optane", "in_swap": False}
NVME = {"name": "nvme0n1", "model": "Some NVMe", "class": "nvme", "in_swap": False}


def probe(gpus, disks, notes=None):
    return {"platform": "linux", "gpus": gpus, "disks": disks, "swaps": [], "notes": notes or []}


def by_id(rep):
    return {i["id"]: i for i in rep["items"]}


def all_text(rep):
    return "\n".join(rep["lines"]) + json.dumps(rep)


class IdleHardwareTests(unittest.TestCase):
    def test_everything_detected_is_advice_only_with_no_speedup_claim(self):
        rep = idle_hardware.build_report(
            probe([DISCRETE, DISCRETE2, INTEGRATED], [OPTANE, NVME]), LINUX,
            [{"name": "accel0", "driver": "amdxdna"}])
        items = by_id(rep)
        self.assertEqual(set(items), set(idle_hardware.ITEM_IDS))
        for it in items.values():
            self.assertEqual(it["status"], "detected")
            self.assertTrue(it["advice_only"])
            self.assertTrue(it["could_be_used_for"])
            self.assertTrue(it["caution"])
            self.assertIn("not measured any speedup", it["speedup"])
        self.assertTrue(rep["advice_only"] and rep["started_nothing"] and rep["changed_nothing"])
        text = all_text(rep).lower()
        self.assertNotIn("sudo", text)
        self.assertNotRegex(text, r"\b\d+(\.\d+)?\s*(x|%)\s*(faster|speedup)")

    def test_integrated_gpu_alone_is_not_idle(self):
        rep = idle_hardware.build_report(probe([INTEGRATED], [NVME]), LINUX, [])
        items = by_id(rep)
        self.assertEqual(items["igpu"]["status"], "not_detected")
        self.assertFalse(items["igpu"]["recommended"])
        self.assertEqual(items["second_gpu"]["status"], "not_detected")
        self.assertEqual(items["optane"]["status"], "not_detected")
        self.assertEqual(items["npu"]["status"], "not_detected")

    def test_no_accel_class_means_npu_unknown_and_not_recommended(self):
        rep = idle_hardware.build_report(probe([DISCRETE], [NVME]), LINUX, None)
        npu = by_id(rep)["npu"]
        self.assertEqual(npu["status"], "unknown")
        self.assertFalse(npu["recommended"])
        self.assertEqual(npu["could_be_used_for"], "")
        self.assertIn("could not confirm", npu["detail"])
        self.assertIn("will not recommend", npu["detail"])

    def test_unknown_os_everything_unknown_and_unavailable(self):
        rep = idle_hardware.build_report(None, UNKNOWN, None)
        for it in rep["items"]:
            self.assertEqual(it["status"], "unknown")
            self.assertFalse(it["recommended"])
            self.assertTrue(it["unavailable"])
            self.assertEqual(it["could_be_used_for"], "")
            self.assertIn(oslayer.UNKNOWN_PHRASE, it["detail"])
        self.assertIn("  Not recommended: unknown means unavailable.", rep["lines"])

    def test_windows_and_macos_explain_the_os_difference(self):
        for sensor, word in ((WINDOWS, "Windows"), (MACOS, "macOS")):
            rep = idle_hardware.build_report(None, sensor, None)
            self.assertIn("Saint detected " + word, rep["os_note"])
            for it in rep["items"]:
                self.assertEqual(it["status"], "unknown")
                self.assertFalse(it["recommended"])
                self.assertIn("could not confirm", it["detail"])
        self.assertIn("unified memory", idle_hardware.build_report(None, MACOS, None)["os_note"])
        self.assertIn("sysfs", idle_hardware.build_report(None, WINDOWS, None)["os_note"])
        for rep in (idle_hardware.build_report(None, WINDOWS, None),
                    idle_hardware.build_report(None, MACOS, None)):
            text = "\n".join(rep["os_notes"])
            self.assertIn("Linux:", text)
            self.assertIn("Windows:", text)
            self.assertIn("macOS:", text)

    def test_optane_in_swap_is_called_out_and_missing_lsblk_is_unknown(self):
        swapped = dict(OPTANE, in_swap=True)
        rep = idle_hardware.build_report(probe([DISCRETE], [swapped]), LINUX, [])
        self.assertIn("in swap", by_id(rep)["optane"]["detail"])
        self.assertIn("free it yourself", by_id(rep)["optane"]["caution"])
        rep = idle_hardware.build_report(probe([DISCRETE], [], notes=["lsblk not available"]), LINUX, [])
        self.assertEqual(by_id(rep)["optane"]["status"], "unknown")
        self.assertFalse(by_id(rep)["optane"]["recommended"])

    def test_no_gpu_data_at_all_is_unknown_not_absent(self):
        rep = idle_hardware.build_report(
            probe([], [NVME], notes=["nvidia-smi not available"]), LINUX, [])
        self.assertEqual(by_id(rep)["igpu"]["status"], "unknown")
        self.assertEqual(by_id(rep)["second_gpu"]["status"], "unknown")

    def test_report_uses_injected_probe_and_never_probes_for_real(self):
        with mock.patch.object(idle_hardware.silicon_probe, "probe",
                               side_effect=AssertionError("must not probe")):
            rep = idle_hardware.report(probe_result=probe([DISCRETE], [NVME]), sensor=LINUX, accel=[])
        self.assertEqual(rep["os"], "linux")

    def test_unknown_linux_probe_support_blocks_injected_data_and_live_probe(self):
        sensor = {"os": "linux", "features": {"idle_hardware_probe": "unknown"}}
        with mock.patch.object(idle_hardware.silicon_probe, "probe",
                               side_effect=AssertionError("must not probe")):
            rep = idle_hardware.report(sensor=sensor)
        self.assertTrue(all(item["status"] == "unknown" for item in rep["items"]))
        self.assertTrue(all(not item["recommended"] for item in rep["items"]))
        self.assertIn(oslayer.UNKNOWN_PHRASE, "\n".join(rep["lines"]))

        rep = idle_hardware.build_report(probe([DISCRETE, INTEGRATED], [OPTANE]),
                                         sensor, [])
        self.assertTrue(all(item["status"] == "unknown" for item in rep["items"]))
        self.assertTrue(all(not item["recommended"] for item in rep["items"]))

    def test_read_accel_with_fake_filesystem(self):
        self.assertIsNone(idle_hardware.read_accel("/nope", exists=lambda p: False))
        got = idle_hardware.read_accel("/sys", listdir=lambda p: ["accel1", "notes", "accel0"],
                                       realpath=lambda p: "/sys/bus/pci/drivers/intel_vpu",
                                       exists=lambda p: True)
        self.assertEqual([g["name"] for g in got], ["accel0", "accel1"])
        self.assertEqual(got[0]["driver"], "intel_vpu")
        self.assertEqual(idle_hardware.read_accel("/sys", listdir=lambda p: [], exists=lambda p: True), [])

    def test_no_dashes_and_forbidden_phrases(self):
        reps = [idle_hardware.build_report(probe([DISCRETE, DISCRETE2, INTEGRATED], [OPTANE]), LINUX,
                                           [{"name": "accel0", "driver": "x"}]),
                idle_hardware.build_report(None, UNKNOWN, None),
                idle_hardware.build_report(None, WINDOWS, None),
                idle_hardware.build_report(None, MACOS, None)]
        for rep in reps:
            text = "\n".join(rep["lines"])
            self.assertNotIn("\u2014", text)
            self.assertNotIn("\u2013", text)
            self.assertNotIn("mmap thr" + "ash", text)
        path = idle_hardware.__file__
        with open(path, encoding="utf-8") as f:
            src = f.read()
        self.assertNotIn("\u2014", src)
        self.assertNotIn("\u2013", src)
        self.assertNotIn("sudo", src.replace("never runs sudo", ""))
        self.assertNotIn("subprocess", src)

    def test_cli_prints_text_and_json(self):
        fake = idle_hardware.build_report(probe([DISCRETE, INTEGRATED], [OPTANE]), LINUX, [])
        with mock.patch.object(idle_hardware, "report", return_value=fake):
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cli.main(["idle-hardware"]), 0)
            self.assertIn("Idle hardware (advice only", buf.getvalue())
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cli.main(["idle-hardware", "--json"]), 0)
            self.assertTrue(json.loads(buf.getvalue())["advice_only"])


class GpuUnlockGateTests(unittest.TestCase):
    INFO = {"ok": True, "name": "Fake", "driver_version": "1", "power_limit_w": 150.0,
            "power_default_limit_w": 150.0, "power_max_limit_w": 180.0,
            "clocks_max_sm_mhz": 3000.0, "clocks_max_mem_mhz": 14000.0}

    def test_os_gate_statuses(self):
        self.assertEqual(gpu_unlock.os_gate(LINUX)["status"], "available")
        win = gpu_unlock.os_gate(WINDOWS)
        self.assertEqual(win["status"], "unavailable")
        self.assertIn("    here: Saint detected Windows.", win["lines"])
        unk = gpu_unlock.os_gate(UNKNOWN)
        self.assertEqual(unk["status"], "unknown")
        text = "\n".join(unk["lines"])
        self.assertIn(oslayer.UNKNOWN_PHRASE, text)
        self.assertIn("Linux:", text)
        self.assertIn("Windows:", text)
        self.assertIn("macOS:", text)

    def test_unknown_and_unsupported_show_no_commands_even_when_accepted(self):
        for sensor in (UNKNOWN, WINDOWS, MACOS, LINUX_NO_GPU):
            out = gpu_unlock.main_flow(True, self.INFO, sensor=sensor, power_limit_w=170)
            self.assertNotIn("nvidia-smi -pl", out)
            self.assertNotIn("sudo", out)
            self.assertIn("No commands are shown. Nothing was changed.", out)
            self.assertIn("\033[1;31m", out)
        self.assertIn("could not confirm support",
                      gpu_unlock.main_flow(True, self.INFO, sensor=UNKNOWN))

    def test_available_still_needs_the_opt_in(self):
        out = gpu_unlock.main_flow(False, self.INFO, sensor=LINUX, power_limit_w=170)
        self.assertIn("Open `saint-tuner cli-ui` and choose GPU unlock.", out)
        self.assertNotIn("--i-accept-the-risk", out)
        self.assertNotIn("nvidia-smi -pl", out)
        out = gpu_unlock.main_flow(True, self.INFO, sensor=LINUX, power_limit_w=170)
        self.assertNotIn("To apply changes, run:", out)
        self.assertNotIn("sudo nvidia-smi", out)
        self.assertIn("--power-limit 170 W", out)
        self.assertIn("default 150 W", out)
        self.assertIn("not measured any speedup", out)
        self.assertIn("Saint did not run any power or clock change", out)

    def test_suggest_is_the_cards_own_max_with_exact_rollback(self):
        p = gpu_unlock.suggest(self.INFO)
        self.assertEqual(p["apply"], ["sudo nvidia-smi -pl 180.0"])
        self.assertEqual(p["rollback"], ["sudo nvidia-smi -pl 150.0"])
        flat = dict(self.INFO, power_limit_w=180.0)
        self.assertEqual(gpu_unlock.suggest(flat), {"ok": True, "apply": [], "rollback": []})
        self.assertFalse(gpu_unlock.suggest({"ok": False})["ok"])


class WebParityTests(unittest.TestCase):
    def _provider(self, sensor, info):
        with mock.patch.object(oslayer, "detect", return_value=sensor), \
                mock.patch.object(gpu_unlock, "preflight", return_value=info):
            return web_ui.default_deps()["gpu_unlock"]()

    def test_web_gpu_unlock_has_suggested_commands_and_exact_rollback(self):
        d = self._provider(LINUX, GpuUnlockGateTests.INFO)
        self.assertTrue(d["requires_opt_in"])
        self.assertTrue(d["details_only"])
        self.assertTrue(d["never_uses_sudo"])
        self.assertEqual(d["availability"]["status"], "available")
        self.assertNotIn("commands", d)
        self.assertTrue(d["safety_net"])
        self.assertIn("WARNING", d["warning"])
        self.assertIn("not measured any speedup", d["no_measured_speedup"])

    def test_web_gpu_unlock_unknown_or_unsupported_gives_no_commands(self):
        for sensor, status in ((UNKNOWN, "unknown"), (WINDOWS, "unavailable"), (MACOS, "unavailable")):
            d = self._provider(sensor, GpuUnlockGateTests.INFO)
            self.assertEqual(d["availability"]["status"], status)
            self.assertTrue(d["details_only"])
            self.assertNotIn("commands", d)
        d = self._provider(UNKNOWN, GpuUnlockGateTests.INFO)
        text = "\n".join(d["availability"]["lines"])
        self.assertIn(oslayer.UNKNOWN_PHRASE, text)
        self.assertIn("Linux:", text)
        self.assertIn("Windows:", text)
        self.assertIn("macOS:", text)

    def test_page_shows_red_warning_opt_in_commands_and_rollback(self):
        page = web_ui.PAGE
        self.assertIn('class="danger" id="gpu-warning"', page)
        self.assertIn('id="gpu-confirm"', page)
        self.assertNotIn("suggested commands", page)
        self.assertNotIn("exact rollback", page)
        self.assertIn("Safety net if a change does not work out", page)
        self.assertIn("Saint asks yes or no for each GPU", page)
        self.assertIn('id="gpu-availability"', page)
        self.assertIn("Idle hardware (advice only)", page)
        self.assertNotIn("\u2014", page)
        self.assertNotIn("\u2013", page)

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_page_script_is_valid_javascript(self):
        script = re.search(r"<script>(.*)<\/script>", web_ui.PAGE, re.S).group(1)
        base = os.environ.get("TMPDIR") or tempfile.gettempdir()
        d = tempfile.mkdtemp(prefix="idle-js-", dir=base)
        path = os.path.join(d, "page.js")
        with open(path, "w", encoding="utf-8") as f:
            f.write(script)
        res = subprocess.run(["node", "--check", path], capture_output=True, text=True, timeout=60)
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_idle_hardware_route_is_get_only_and_advice_only(self):
        rep = idle_hardware.build_report(probe([DISCRETE, INTEGRATED], [OPTANE]), LINUX, [])
        deps = dict(web_ui.default_deps(), idle_hardware=lambda: rep)
        server = web_ui.make_server("127.0.0.1", 0, deps=deps)
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            base = "http://127.0.0.1:%d" % server.server_address[1]
            body = json.loads(urllib.request.urlopen(base + "/api/idle-hardware", timeout=10).read())
            self.assertTrue(body["ok"] and body["advice_only"] and body["started_nothing"])
            self.assertEqual({i["id"] for i in body["items"]}, set(idle_hardware.ITEM_IDS))
            req = urllib.request.Request(base + "/api/idle-hardware", data=b"{}", method="POST")
            with self.assertRaises(urllib.error.HTTPError) as cm:
                urllib.request.urlopen(req, timeout=10)
            self.assertEqual(cm.exception.code, 405)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
