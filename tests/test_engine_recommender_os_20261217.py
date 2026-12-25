"""Windows/macOS simulated and unknown-OS coverage for the engine-recommender CLI."""
import contextlib
import io
import os
import sys
import unittest
from unittest import mock

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "src")
sys.path.insert(0, SRC)

from saint_observer import cli, oslayer

HW = {
    "gpu_name": "Example GPU", "vram_total_mib": 16384,
    "ram_total_mib": 32768, "compute_cap": None, "gpu_arch": None,
    "pcie_gen": None, "pcie_width": None,
}
FACTS = {"format": "gguf", "file_name": "local.gguf",
         "architecture": "llama", "file_size": 1024}


def _sensor(system):
    machine = "arm64" if system == "Darwin" else "x86_64"
    gpu = "cuda" if system == "Linux" else "none"
    def which(name):
        return "/usr/bin/nvidia-smi" if (name == "nvidia-smi" and gpu == "cuda") else None
    def run(argv):
        class R:
            returncode = 0
            stdout = "NVIDIA GeForce RTX 5060 Ti\n"
        return R()
    return oslayer.detect(platform_system=system, machine=machine, env={},
                          which=which, read_text=lambda p: None, run=run)


def _unknown():
    return oslayer.detect(platform_system="Plan9", machine="", env={},
                          which=lambda n: None, read_text=lambda p: None,
                          run=lambda a: None)


def _run(sensor, *args):
    output = io.StringIO()
    with mock.patch("saint_observer.oslayer.detect", return_value=sensor), \
         mock.patch("saint_observer.find_models.detect_hardware", return_value=HW), \
         mock.patch("saint_observer.engine_recommender."
                    "model_facts_from_gguf", return_value=FACTS), \
         mock.patch("saint_observer.engines.detect_all", return_value=[]), \
         contextlib.redirect_stdout(output):
        code = cli.main(["engine-recommender", "local.gguf", *args])
    return code, output.getvalue()


class TestEngineRecommenderSimOs(unittest.TestCase):
    def test_linux_shows_os_notes_and_advice(self):
        code, text = _run(_sensor("Linux"))
        self.assertEqual(code, 0)
        self.assertIn("Saint detected: Linux", text)
        self.assertIn("Linux:", text)

    def test_windows_shows_windows_notes_and_no_recommendation_of_cuda_engines(self):
        code, text = _run(_sensor("Windows"))
        self.assertEqual(code, 0)
        self.assertIn("Windows:", text)
        self.assertIn("could not confirm", text.lower())

    def test_macos_shows_macos_notes(self):
        code, text = _run(_sensor("Darwin"))
        self.assertEqual(code, 0)
        self.assertIn("macOS:", text)

    def test_unknown_os_withholds_recommendation(self):
        code, text = _run(_unknown())
        self.assertEqual(code, 0)
        self.assertIn(oslayer.UNKNOWN_PHRASE, text)
        self.assertIn("could not confirm support", text)

    def test_technical_flag_shows_detail_on_linux(self):
        code, text = _run(_sensor("Linux"), "--technical")
        self.assertEqual(code, 0)
        self.assertIn("technical detail:", text.lower())

    def test_windows_technical_flag_shows_detail(self):
        code, text = _run(_sensor("Windows"), "--technical")
        self.assertEqual(code, 0)
        self.assertIn("technical detail:", text.lower())

    def test_macos_technical_flag_shows_detail(self):
        code, text = _run(_sensor("Darwin"), "--technical")
        self.assertEqual(code, 0)
        self.assertIn("technical detail:", text.lower())


if __name__ == "__main__":
    unittest.main()
