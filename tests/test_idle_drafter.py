"""Tests for the idle-drafter self-check. Everything is injected: no GPU
process is started, no real probe runs, nothing is written or deleted."""
import io
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_tmproot  # noqa: F401,E402  keeps any temp folders under TMPDIR
from saint_observer import cli, cli_ui, idle_drafter, oslayer

LINUX = {"os": "linux", "wsl": False, "arch": "x86_64", "chip": "x86_64",
         "gpu_backend": "cuda", "unified_memory": False,
         "features": {"gpu_unlock": True}}
UNKNOWN = {"os": "unknown", "wsl": False, "arch": "unknown", "chip": "unknown",
           "gpu_backend": "unknown", "unified_memory": False,
           "features": {"gpu_unlock": "unknown"}}

DISCRETE = {"card": "card1", "driver": "nvidia", "vendor": "nvidia",
            "kind": "discrete", "name": "Fake RTX", "device_id": "2d04"}
DISCRETE2 = dict(DISCRETE, card="card2", name="Fake RTX Two")
INTEGRATED = {"card": "card0", "driver": "amdgpu", "vendor": "amd",
              "kind": "integrated", "name": "Fake iGPU", "device_id": "13c0"}


def probe(gpus, disks=(), notes=None):
    return {"platform": "linux", "gpus": gpus, "disks": list(disks),
            "swaps": [], "notes": notes or []}


class NgramSelfCheckTests(unittest.TestCase):
    def test_fixed_self_check_proposes_and_verifies_a_full_draft(self):
        rep = idle_drafter.self_check()
        self.assertTrue(rep["matched"])
        self.assertEqual(rep["label"], "CPU self-check")
        self.assertEqual(rep["drafted_tokens"], idle_drafter.DRAFT_STEPS)
        self.assertEqual(rep["verified_tokens"], rep["drafted_tokens"])
        self.assertEqual(rep["matched_tokens"], rep["drafted_tokens"])
        self.assertEqual(rep["draft"], rep["true_continuation"])
        self.assertTrue(all(rep["verified"]))

    def test_self_check_is_deterministic(self):
        self.assertEqual(idle_drafter.self_check(), idle_drafter.self_check())

    def test_propose_stops_when_the_context_is_unknown(self):
        table = idle_drafter.build_ngram_table((1, 2, 1, 2, 1, 2))
        draft = idle_drafter.propose_draft((9, 9), table, steps=4)
        self.assertEqual(draft, [])

    def test_verify_marks_a_wrong_token_as_not_matched(self):
        table = idle_drafter.build_ngram_table(idle_drafter.FIXED_CORPUS_TOKENS)
        draft = idle_drafter.propose_draft(idle_drafter.FIXED_HISTORY, table)
        tampered = list(draft)
        tampered[-1] = draft[-1] + 100
        verified = idle_drafter.verify_draft(idle_drafter.FIXED_HISTORY,
                                             tampered, table)
        self.assertFalse(verified[-1])
        self.assertTrue(all(verified[:-1]))

    def test_history_outside_the_corpus_is_rejected(self):
        with self.assertRaises(ValueError):
            idle_drafter.self_check(history=(999, 998))


class DetectionTests(unittest.TestCase):
    def test_detects_idle_integrated_gpu_and_runs_cpu_self_check(self):
        rep = idle_drafter.build_report(
            probe_result=probe([DISCRETE, INTEGRATED]), sensor=LINUX,
            accel=[])
        self.assertTrue(rep["support_confirmed"])
        self.assertFalse(rep["no_idle_device"])
        self.assertEqual([d["id"] for d in rep["detected_devices"]], ["igpu"])
        text = idle_drafter.render_text(rep)
        self.assertIn("Idle device detected: an idle integrated GPU", text)
        self.assertIn("ran on the CPU in this Python process", text)
        self.assertIn("did not run the drafter", text)
        self.assertIn("CPU self-check", text)
        self.assertTrue(rep["self_check"]["matched"])

    def test_detects_second_gpu_and_npu(self):
        rep = idle_drafter.build_report(
            probe_result=probe([DISCRETE, DISCRETE2]), sensor=LINUX,
            accel=[{"name": "accel0", "driver": "amdxdna"}])
        self.assertEqual([d["id"] for d in rep["detected_devices"]],
                         ["npu", "second_gpu"])
        text = idle_drafter.render_text(rep)
        self.assertIn("a second discrete GPU", text)
        self.assertIn("an NPU (neural processing unit)", text)

    def test_no_idle_device_still_runs_labeled_cpu_self_check(self):
        rep = idle_drafter.build_report(
            probe_result=probe([DISCRETE]), sensor=LINUX, accel=[])
        self.assertTrue(rep["no_idle_device"])
        self.assertEqual(rep["detected_devices"], [])
        self.assertTrue(rep["support_confirmed"])
        text = idle_drafter.render_text(rep)
        self.assertIn("No idle integrated GPU, NPU or second GPU was detected",
                      text)
        self.assertIn("CPU self-check", text)
        self.assertTrue(rep["self_check"]["matched"])

    def test_unknown_os_prints_exact_unknown_phrase_and_still_self_checks(self):
        rep = idle_drafter.build_report(probe_result=None, sensor=UNKNOWN,
                                        accel=None)
        self.assertFalse(rep["support_confirmed"])
        self.assertEqual(rep["unknown_phrase"], oslayer.UNKNOWN_PHRASE)
        self.assertEqual(rep["os"], "unknown")
        text = idle_drafter.render_text(rep)
        self.assertIn(oslayer.UNKNOWN_PHRASE, text)
        self.assertIn("CPU self-check", text)
        self.assertTrue(rep["self_check"]["matched"])

    def test_unconfirmed_npu_prints_exact_unknown_phrase(self):
        rep = idle_drafter.build_report(
            probe_result=probe([DISCRETE, INTEGRATED]), sensor=LINUX,
            accel=None)
        self.assertFalse(rep["support_confirmed"])
        text = idle_drafter.render_text(rep)
        self.assertIn(oslayer.UNKNOWN_PHRASE, text)

    def test_no_speedup_or_sudo_claim_anywhere(self):
        rep = idle_drafter.build_report(
            probe_result=probe([DISCRETE, INTEGRATED]), sensor=LINUX,
            accel=[{"name": "accel0", "driver": "amdxdna"}])
        text = idle_drafter.render_text(rep).lower()
        self.assertNotIn("sudo", text)
        self.assertNotIn("faster", text)
        self.assertIn("no speedup is claimed", text)


class OsExplanationTests(unittest.TestCase):
    def test_explains_linux_windows_macos_per_feature(self):
        lines = idle_drafter.os_explanation(LINUX)
        text = "\n".join(lines)
        self.assertIn("Linux:", text)
        self.assertIn("Windows:", text)
        self.assertIn("macOS:", text)
        self.assertNotIn(oslayer.UNKNOWN_PHRASE, text)

    def test_unknown_os_appends_exact_unknown_phrase(self):
        lines = idle_drafter.os_explanation(UNKNOWN)
        self.assertIn(oslayer.UNKNOWN_PHRASE, lines)


class CommandTests(unittest.TestCase):
    def _run_cli(self, argv):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(argv)
        return rc, buf.getvalue()

    def test_cli_command_prints_report_and_returns_zero(self):
        rc, out = self._run_cli(["idle-drafter"])
        self.assertEqual(rc, 0)
        self.assertIn("Idle-drafter self-check", out)
        self.assertIn("CPU self-check", out)

    def test_cli_usage_error_mentions_os_notes(self):
        err = io.StringIO()
        with redirect_stderr(err):
            with self.assertRaises(SystemExit) as cm:
                cli.main(["idle-drafter", "--bogus-flag"])
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("Linux:", err.getvalue())
        self.assertIn("Windows:", err.getvalue())
        self.assertIn("macOS:", err.getvalue())

    def test_cli_ui_expert_entry_and_handler(self):
        ids = [fid for fid, _title in cli_ui.EXPERT_FEATURES]
        self.assertIn("idle-drafter", ids)
        self.assertTrue(hasattr(cli_ui.CliUi, "show_idle_drafter"))
        deps = cli_ui.CliUiDeps(os_sensor=UNKNOWN)
        ui = cli_ui.CliUi(stdin=io.StringIO(""), stdout=io.StringIO(),
                          deps=deps, is_tty=False)
        ui.show_idle_drafter()
        text = ui.out.getvalue()
        self.assertIn("CPU self-check", text)
        self.assertIn(oslayer.UNKNOWN_PHRASE, text)
        self.assertIn("no engine was started", text)


if __name__ == "__main__":
    unittest.main()
