"""Windows/macOS simulated and unknown-OS coverage for the engine-catalog CLI."""
import contextlib
import io
import json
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
DET = [
    {"engine": name, "installed": False, "install_hint": None}
    for name in ("llama.cpp", "llama.cpp-crossover", "qwengine",
                 "basalt", "buckwell", "vllm", "sglang")
]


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


def _run(sensor, *args, model=True):
    output = io.StringIO()
    patches = [
        mock.patch("saint_observer.oslayer.detect", return_value=sensor),
    ]
    if model:
        patches += [
            mock.patch("saint_observer.find_models.detect_hardware",
                       return_value=HW),
            mock.patch("saint_observer.engine_recommender."
                       "model_facts_from_gguf", return_value=FACTS),
            mock.patch("saint_observer.engines.detect_all", return_value=DET),
        ]
    with contextlib.ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        stack.enter_context(contextlib.redirect_stdout(output))
        argv = ["engine-catalog"] + (["local.gguf"] if model else []) + list(args)
        code = cli.main(argv)
    return code, output.getvalue()


class TestEngineCatalogSimOs(unittest.TestCase):
    def test_linux_shows_os_notes_and_advice(self):
        code, text = _run(_sensor("Linux"))
        self.assertEqual(code, 0)
        self.assertIn("Saint detected: Linux", text)
        self.assertIn("Linux:", text)

    def test_windows_shows_windows_notes_simulated(self):
        code, text = _run(_sensor("Windows"))
        self.assertEqual(code, 0)
        self.assertIn("Windows:", text)
        self.assertIn("could not confirm", text.lower())

    def test_macos_shows_macos_notes_simulated(self):
        code, text = _run(_sensor("Darwin"))
        self.assertEqual(code, 0)
        self.assertIn("macOS:", text)
        self.assertIn("no cuda", text.lower())

    def test_unknown_os_withholds_recommendation(self):
        code, text = _run(_unknown())
        self.assertEqual(code, 0)
        self.assertIn("could not confirm support", text)
        self.assertIn(oslayer.UNKNOWN_PHRASE, text)

    def test_technical_flag_appends_detail_for_model_choice(self):
        code, text = _run(_sensor("Linux"), "--technical")
        self.assertEqual(code, 0)
        self.assertIn("Technical detail for the advice-only choice:", text)

    def test_windows_model_choice_choice_engine_is_withheld_or_is_os_blocked(self):
        code, text = _run(_sensor("Windows"))
        data = json.loads(_run(_sensor("Windows"), "--json", model=True)[1])
        self.assertEqual(code, 0)
        self.assertTrue(data["choice"]["engine"] is None
                        or data["choice"].get("status"))

    def test_no_model_windows_cli_shows_os_notes_only(self):
        code, text = _run(_sensor("Windows"), model=False)
        self.assertEqual(code, 0)
        self.assertIn("Windows", text)
        self.assertIn("OS notes", text)


if __name__ == "__main__":
    unittest.main()
