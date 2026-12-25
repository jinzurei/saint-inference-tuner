"""Step 40/41 OS layer: the ladder, recommender, catalog, roofline and bench-engines list and
results table explain the OS per feature; unknown detection says support could not be confirmed
and never recommends. Windows and macOS are simulated only, not tested on real machines."""
import io
import contextlib
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from saint_observer import cli, engine_recommender as er, oslayer, roofline_cmd


def _sensor(system, machine="x86_64", gpu="cuda", wsl=False):
    def which(name):
        return "/usr/bin/nvidia-smi" if (name == "nvidia-smi" and gpu == "cuda") else None

    class R:
        returncode = 0
        stdout = "NVIDIA GeForce RTX 5060 Ti\n"

    def run(argv):
        return R()

    env = {"WSL_DISTRO_NAME": "x"} if wsl else {}
    return oslayer.detect(platform_system=system, machine=machine, env=env, which=which,
                          read_text=lambda p: None, run=run)


MODEL = {"file_name": "m.gguf", "architecture": "qwen35moe", "quant": "Q4_K_M",
         "file_size": 20 * 2 ** 30, "unique_bytes": 20 * 2 ** 30}
MACHINE = {"gpu_name": "NVIDIA GeForce RTX 5060 Ti", "vram_mb": 16384, "ram_mb": 65536}
DET = {n: {"engine": n, "name": n, "installed": True, "install_hint": None}
       for n in ("llama.cpp", "llama.cpp-crossover", "qwengine", "basalt",
                 "buckwell", "vllm", "sglang")}


def _recommend(sensor):
    return er.recommend(MACHINE, MODEL, detected=DET, os_sensor=sensor, include_timing_plan=False)


def _unknown_sensor():
    return oslayer.detect(platform_system="Plan9", machine="", env={}, which=lambda n: None,
                          read_text=lambda p: None, run=lambda a: None)


class TestEngineGate(unittest.TestCase):
    def test_cuda_server_engines_by_os(self):
        self.assertIs(_sensor("Linux")["features"]["cuda_server_engines"], True)
        self.assertIs(_sensor("Windows")["features"]["cuda_server_engines"], False)
        self.assertIs(_sensor("Darwin", "arm64", gpu="none")["features"]["cuda_server_engines"], False)
        self.assertEqual(_unknown_sensor()["features"]["cuda_server_engines"], "unknown")

    def test_cpu_engine_is_never_gated(self):
        self.assertEqual(oslayer.engine_gate(_unknown_sensor(), "llama.cpp"), (None, []))

    def test_missing_sensor_is_unknown_and_not_recommended(self):
        state, sentences = oslayer.engine_gate(None, "basalt")
        self.assertEqual(state, "unknown")
        self.assertEqual(sentences, [oslayer.UNKNOWN_PHRASE])


class TestRecommenderOs(unittest.TestCase):
    def test_no_sensor_keeps_old_behavior(self):
        res = _recommend(None)
        self.assertNotIn("os_notes", res)

    def test_linux_cuda_keeps_gated_engines_and_explains_os(self):
        res = _recommend(_sensor("Linux"))
        self.assertEqual(res["os_blocked"], {})
        text = res["text"]
        self.assertIn("Saint detected: Linux", text)
        for word in ("Linux:", "Windows:", "macOS:"):
            self.assertIn(word, text)

    def test_unknown_os_says_could_not_confirm_and_does_not_recommend(self):
        res = _recommend(_unknown_sensor())
        for name in ("basalt", "buckwell", "qwengine", "vllm", "sglang"):
            self.assertEqual(res["os_blocked"].get(name), "unknown", name)
            self.assertNotIn(name, [r["engine"] for r in res["engine_rows"]])
            reasons = [x["reason"] for x in res["not_supported"] if x["engine"] == name]
            self.assertEqual(reasons, [oslayer.UNKNOWN_PHRASE])
        self.assertIn("could not confirm support", res["text"])
        self.assertIn("llama.cpp", [r["engine"] for r in res["engine_rows"]])

    def test_mac_rules_out_cuda_engines_with_a_reason(self):
        res = _recommend(_sensor("Darwin", "arm64", gpu="none"))
        reasons = dict((x["engine"], x["reason"]) for x in res["not_supported"])
        self.assertIn("macOS", reasons["basalt"])
        self.assertIn("not available here", reasons["vllm"])
        self.assertEqual(res["os_blocked"]["basalt"], False)

    def test_windows_cuda_does_not_recommend_linux_first_engines(self):
        res = _recommend(_sensor("Windows"))
        self.assertIs(res["os_blocked"].get("vllm"), False)
        self.assertIn("could not confirm they run natively on Windows",
                      dict((x["engine"], x["reason"]) for x in res["not_supported"])["vllm"])
        self.assertNotIn("basalt", res["os_blocked"])

    def test_catalog_text_ends_with_os_notes_when_sensor_given(self):
        plain = er.semi_trusted_catalog()
        self.assertNotIn("os_notes", plain)
        with_os = er.semi_trusted_catalog(_sensor("Linux"))
        self.assertIn("OS notes", with_os["text"])
        self.assertIn("buckwell", with_os["text"])
        self.assertIn("Buckwell not recommended", plain["text"])


class TestRooflineAndBenchList(unittest.TestCase):
    def test_roofline_prints_os_notes_only_with_sensor(self):
        base = roofline_cmd.analyze(active_gib=2.0, bandwidth_gbs=448.0, measured_tps=40.0)
        self.assertIsNone(base["os_notes"])
        res = roofline_cmd.analyze(active_gib=2.0, bandwidth_gbs=448.0, measured_tps=40.0,
                                   os_sensor=_unknown_sensor())
        text = roofline_cmd.render_text(res)
        self.assertIn("could not confirm support", text)
        self.assertIn("Windows:", text)

    def test_roofline_cli_mentions_detected_os(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli.main(["roofline", "--active-gib", "2.0", "--bandwidth-gbs", "448"])
        self.assertEqual(code, 0)
        self.assertIn("OS notes (Saint detected:", buf.getvalue())

    def test_roofline_without_bandwidth_says_not_measured_and_invents_nothing(self):
        res = roofline_cmd.analyze(active_gib=2.0)
        self.assertIsNone(res["ceiling"])
        self.assertTrue(any("no measured bandwidth" in n for n in res["notes"]))

    def test_bench_engines_list_explains_os(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli.main(["bench-engines", "--list"])
        self.assertEqual(code, 0)
        self.assertIn("OS notes (Saint detected:", buf.getvalue())

    def test_bench_engines_results_table_explains_os_on_every_sensor(self):
        scratch = tempfile.mkdtemp(prefix="saint-bench-os-notes-",
                                   dir=os.environ.get("TMPDIR"))
        path = os.path.join(scratch, "results.json")
        run = {"decode_tps": 40.0, "prefill_tps": 400.0,
               "tokens_md5": "a" * 32, "n_predicted": 128, "prompt_id": "code"}
        with open(path, "x", encoding="utf-8") as f:
            json.dump({"llama-server": [run],
                       "basalt": [dict(run, decode_tps=60.0)]}, f)

        cases = (
            ("Linux", "x86_64", "Saint detected Linux."),
            ("Windows", "x86_64", "Saint detected Windows."),
            ("Darwin", "arm64", "Saint detected macOS on Apple Silicon."),
            ("Plan9", "x86_64", oslayer.UNKNOWN_PHRASE),
        )
        for system, machine, expected in cases:
            with self.subTest(system=system):
                buf = io.StringIO()
                with mock.patch.object(oslayer, "detect",
                                       return_value=_sensor(system, machine=machine)), \
                        contextlib.redirect_stdout(buf):
                    code = cli.main(["bench-engines", "--results", path,
                                     "--baseline", "llama-server"])
                self.assertEqual(code, 0)
                out = buf.getvalue()
                table, notes = out.split("OS notes (Saint detected:", 1)
                self.assertIn("| llama-server |", table)
                self.assertIn("| basalt |", table)
                self.assertIn(expected, notes)
                for fid in oslayer.ENGINE_NOTE_IDS:
                    self.assertIn(oslayer.EXPLAIN[fid]["title"] + ":", notes)
                for label in ("Linux:", "Windows:", "macOS:"):
                    self.assertIn(label, notes)
                if system == "Plan9":
                    self.assertIn("will not recommend", notes)
                    self.assertNotIn("That is why it is available here.", notes)
                self.assertNotIn("\u2014", out)
                self.assertNotIn("\u2013", out)


class TestNoDashes(unittest.TestCase):
    def test_os_notes_are_plain_ascii_without_dashes(self):
        for sensor in (_sensor("Linux"), _sensor("Windows"), _sensor("Darwin", "arm64", gpu="none"),
                       _unknown_sensor()):
            for line in oslayer.engine_notes(sensor):
                self.assertNotIn("\u2014", line)
                self.assertNotIn("\u2013", line)


if __name__ == "__main__":
    unittest.main()

