"""Tests that Saint never claims --n-cpu-moe expert placement is lossless.

The measured evidence (qwen4, 6-prompt graph-v1 harness, greedy, 3 reps)
showed --n-cpu-moe 14 vs --n-cpu-moe 22 matched on only 1 of 6 prompts.
Identity is measured with the output md5 check, never assumed.

No server, GPU or real OS is touched; all OS checks use simulated sensors.
"""
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import cli, llama_cpp_tune as lap
from saint_observer import oslayer, speed_levers
from saint_observer.speed_levers import build_report, render_text

UNKNOWN_PHRASE = "Saint could not confirm support on this machine, so it will not recommend this."

SRC_FILES = [
    "llama_cpp_tune.py",
    "speed_levers.py",
    "update2_findings.py",
    "web_ui.py",
    "autofit.py",
    "cli.py",
]

FORBIDDEN_PHRASES = (
    "does not change output",
    "does not change the output",
    "never changes output",
    "never changes the output",
    "identical either way",
)

MEMO_RELEVANT = ("n-cpu-moe", "expert", "moe")


def sensor(os_name, arch="x86_64", nvidia=True):
    platform_system = {"linux": "Linux", "windows": "Windows",
                       "macos": "Darwin", "unknown": "Plan9"}[os_name]

    def which(name):
        return "/usr/bin/nvidia-smi" if (name == "nvidia-smi" and nvidia) else None

    class _Result:
        returncode = 0
        stdout = "NVIDIA GeForce RTX 5060 Ti\n"
        stderr = ""

    return oslayer.detect(platform_system=platform_system, machine=arch, env={},
                          which=which, read_text=lambda path: None,
                          run=lambda argv: _Result())


def new_bench():
    parent = os.environ.get("TMPDIR")
    root = Path(tempfile.mkdtemp(prefix="saint-ncmoe-identity-", dir=parent))
    bench = root / "bench"
    bench.mkdir()
    return bench


class NoAssumedIdentityClaims(unittest.TestCase):
    def test_no_assumed_identity_claim_in_user_facing_sources(self):
        for name in SRC_FILES:
            path = Path(SRC) / "saint_observer" / name
            import re as _re
            text = _re.sub(r"[^a-z0-9 ]", " ", path.read_text(encoding="utf-8").lower())
            text = _re.sub(r"\s+", " ", text)
            for phrase in FORBIDDEN_PHRASES:
                with self.subTest(file=name, phrase=phrase):
                    idxs = [i for i in range(len(text)) if text.startswith(phrase, i)]
                    for i in idxs:
                        window = text[i:i + 700]
                        # Only tolerate honest phrasing that keeps identity
                        # measured; reject identity claims that assert sameness
                        # without the md5 check.
                        self.assertIn(
                            "output md5 check", window,
                            "%s contains an identity claim that never mentions the md5 check near %r: %r" % (name, phrase, window[:160]),
                        )

    def test_llama_cpp_tune_moe_knob_labeled_changes_output(self):
        k = lap.get_knob("n-cpu-moe")
        self.assertFalse(k["auto_tune"])
        self.assertEqual(k["label"], lap.CHANGES_OUTPUT)
        self.assertIn("changes output", k["label_basis"])
        self.assertIn("output md5 check", k["explain"]["technical"])
        self.assertIn("never assumed", k["explain"]["technical"])

    def test_fallback_and_cli_wording_mention_md5_check(self):
        import inspect
        src = inspect.getsource(lap)
        self.assertIn("output md5 check", src)
        cli_src = inspect.getsource(cli)
        self.assertIn("output md5 check", cli_src)
        # No user-facing line must claim identical output without the md5
        # check for expert placement; the unmeasured lossless_top placeholder
        # is a code field, never printed as a user-facing claim.
        for line in src.splitlines():
            low = line.lower()
            if "--n-cpu-moe" in low or "expert" in low:
                if "identical output" in low:
                    self.assertIn("md5", low)


class SpeedLeverOsNotes(unittest.TestCase):
    def test_fit_more_vram_render_per_os(self):
        bench = new_bench()
        for name, arch, nvidia in (("linux", "x86_64", True),
                                   ("windows", "x86_64", True),
                                   ("macos", "arm64", False),
                                   ("unknown", "x86_64", False)):
            with self.subTest(os=name):
                this_sensor = sensor(name, arch, nvidia)
                report = build_report(bench, os_sensor=this_sensor)
                by_id = {item["id"]: item for item in report["levers"]}
                vram = by_id["fit_more_vram"]
                self.assertTrue(vram["changes_output"])
                self.assertTrue(vram["opt_in"])
                text = render_text(report)
                vram_block = text[text.index("Fit more of the model in VRAM"):]
                self.assertIn("output md5 check", vram_block)
                self.assertIn("never assumed", vram_block)
                self.assertNotIn("\u2014", text)
                self.assertNotIn("\u2013", text)
                if name == "unknown":
                    for lever in report["levers"]:
                        self.assertIn("could not confirm support", lever["os_note"])
                        self.assertIn("will not recommend", lever["os_note"])
                        self.assertFalse(lever["recommended_here"])
                        self.assertEqual(lever["os_status"], "could not confirm")
                    self.assertEqual(report["os"], "unknown")
                else:
                    self.assertIn("Linux:" if name == "linux" else "Windows:" if name == "windows" else "macOS:", vram_block)
                    self.assertTrue(any(lever["recommended_here"] for lever in report["levers"]))


class Update2FindingsAndWeb(unittest.TestCase):
    def test_findings_and_web_rows_mention_md5_check(self):
        from saint_observer import update2_findings, web_ui
        import inspect
        findings_src = inspect.getsource(update2_findings)
        self.assertIn("output md5 check", findings_src)
        web_src = inspect.getsource(web_ui)
        self.assertIn("output md5 check", web_src)


if __name__ == "__main__":
    unittest.main()
