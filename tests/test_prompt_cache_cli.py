"""Tests for the read-only saint-tuner prompt-cache command and CLI UI entry.

The command reuses prompt_cache.analyze on caller-supplied prompts. It never
sends a request, restarts a server, applies a setting or edits weights. Temp
folders stay under the run's TMPDIR parent; nothing is deleted.
"""
import io
import json
import os
import sys
import tempfile
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_tmproot  # noqa: F401,E402  keeps any temp folders under TMPDIR
from saint_observer import cli, cli_ui, oslayer, prompt_cache  # noqa: E402


def sensor_for(os_name):
    return {"os": os_name, "chip": "x86_64", "features": {}}


def args_for(prompt=None, prompt_file=None, restarts_seen=0, json=False):
    return types.SimpleNamespace(prompt=prompt, prompt_file=prompt_file,
                                 restarts_seen=restarts_seen, json=json)


def run_cmd(args, cap=sys.stdout):
    buf = io.StringIO()
    old = sys.stdout
    sys.stdout = buf
    try:
        rc = prompt_cache.cmd_prompt_cache(args, sensor=sensor_for("linux"))
    finally:
        sys.stdout = old
    return rc, buf.getvalue()


class OsExplanation(unittest.TestCase):
    def test_linux_names_detected_os(self):
        text = prompt_cache.os_explanation(sensor_for("linux"))
        self.assertIn("Saint detected Linux.", text)
        for word in ("Linux", "Windows", "macOS"):
            self.assertIn(word, text)

    def test_windows_and_macos_named(self):
        self.assertIn("Saint detected Windows.",
                      prompt_cache.os_explanation(sensor_for("windows")))
        self.assertIn("Saint detected macOS on Apple Silicon.",
                      prompt_cache.os_explanation({"os": "macos",
                                                   "chip": "apple_silicon",
                                                   "features": {}}))

    def test_unknown_os_prints_exact_unknown_phrase(self):
        text = prompt_cache.os_explanation(sensor_for("unknown"))
        self.assertEqual(
            text.splitlines()[1], oslayer.UNKNOWN_PHRASE)
        self.assertIn(oslayer.UNKNOWN_PHRASE, text)
        self.assertIn("Linux", text)
        self.assertIn("Windows", text)
        self.assertIn("macOS", text)

    def test_no_em_or_en_dashes(self):
        for os_name in ("linux", "windows", "macos", "unknown"):
            text = prompt_cache.os_explanation(sensor_for(os_name))
            self.assertNotIn("\u2014", text)
            self.assertNotIn("\u2013", text)


class CmdPromptCache(unittest.TestCase):
    def test_repeated_prompt_arguments_feed_analyze(self):
        sys_p = "sys token " * 120
        rc, out = run_cmd(args_for(prompt=[
            sys_p + " question one",
            sys_p + " question two",
        ]))
        self.assertEqual(rc, 0)
        self.assertIn("output-neutral", out)
        self.assertIn("cache_prompt", out)
        self.assertIn("requests analyzed: 2", out)
        self.assertIn("Saint detected Linux.", out)
        self.assertNotIn("No prompts supplied", out)

    def test_shared_prefix_recommends_cache_prompt(self):
        sys_p = "sys token " * 120
        rc, out = run_cmd(args_for(prompt=[sys_p + " one", sys_p + " two"]))
        self.assertEqual(rc, 0)
        self.assertIn("cache_prompt (per-request field, output-neutral): recommended", out)
        self.assertIn("--slot-save-path (restart flag, output-neutral): not recommended", out)

    def test_restarts_seen_recommends_slot_save_path(self):
        sys_p = "sys token " * 600  # 1200 tokens, above the 512-token minimum
        rc, out = run_cmd(args_for(
            prompt=[sys_p + " one", sys_p + " two"], restarts_seen=1))
        self.assertEqual(rc, 0)
        self.assertIn("--slot-save-path (restart flag, output-neutral): recommended", out)

    def test_prompt_file_one_prompt_per_line(self):
        tmp = tempfile.mkdtemp(prefix="prompt-cache-file-")
        path = os.path.join(tmp, "prompts.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("alpha beta gamma\n\nsecond prompt line\n")
        rc, out = run_cmd(args_for(prompt_file=[path]))
        self.assertEqual(rc, 0)
        self.assertIn("requests analyzed: 2", out)

    def test_prompt_and_file_combine(self):
        tmp = tempfile.mkdtemp(prefix="prompt-cache-mix-")
        path = os.path.join(tmp, "prompts.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("from file one\nfrom file two\n")
        rc, out = run_cmd(args_for(prompt=["from flag"], prompt_file=[path]))
        self.assertEqual(rc, 0)
        self.assertIn("requests analyzed: 3", out)

    def test_missing_prompt_file_is_exit_2(self):
        err = io.StringIO()
        old = sys.stderr
        sys.stderr = err
        try:
            rc, _ = run_cmd(args_for(prompt_file=["/nonexistent/prompts.txt"]))
        finally:
            sys.stderr = old
        self.assertEqual(rc, 2)
        self.assertIn("cannot read", err.getvalue())

    def test_no_prompts_explains_needs_and_still_prints_os(self):
        rc, out = run_cmd(args_for())
        self.assertEqual(rc, 0)
        self.assertIn("No prompts supplied", out)
        self.assertIn("--prompt", out)
        self.assertIn("Saint detected Linux.", out)
        self.assertIn("Linux", out)
        self.assertIn("Windows", out)
        self.assertIn("macOS", out)
        self.assertNotIn("requests analyzed", out)

    def test_never_claims_a_measured_speedup(self):
        sys_p = "sys token " * 120
        rc, out = run_cmd(args_for(prompt=[sys_p + " one", sys_p + " two"]))
        self.assertEqual(rc, 0)
        self.assertIn("no measured speedup is claimed", out)
        self.assertNotIn("faster", out)
        report = prompt_cache.build_report([sys_p + " one"], sensor=sensor_for("linux"))
        self.assertIsNone(report["measured_speedup"])
        self.assertEqual(report["label"], "output-neutral")

    def test_json_report(self):
        rc, out = run_cmd(args_for(prompt=["a b c", "a b d"], json=True))
        self.assertEqual(rc, 0)
        report = json.loads(out)
        self.assertTrue(report["prompts_supplied"])
        self.assertEqual(report["n_requests"], 2)
        self.assertEqual(report["analysis"]["label"], "output-neutral")
        self.assertFalse(report["applied"])
        self.assertTrue(report["read_only"])

    def test_json_report_without_prompts_has_analysis_none(self):
        rc, out = run_cmd(args_for(json=True))
        self.assertEqual(rc, 0)
        report = json.loads(out)
        self.assertFalse(report["prompts_supplied"])
        self.assertIsNone(report["analysis"])
        self.assertIsNotNone(report["needs_prompts"])


class CliDispatch(unittest.TestCase):
    def test_main_dispatches_prompt_cache(self):
        buf = io.StringIO()
        old = sys.stdout
        sys.stdout = buf
        try:
            rc = cli.main(["prompt-cache", "--prompt", "x y", "--prompt",
                           "x z", "--prompt-file", "/nonexistent"])
        finally:
            sys.stdout = old
        # exit 2: the bad --prompt-file is reported, prompts are not invented
        self.assertEqual(rc, 2)


class CliUiEntry(unittest.TestCase):
    def _ui(self, answers, sensor):
        out = io.StringIO()
        ui = cli_ui.CliUi(stdin=io.StringIO("".join(a + "\n" for a in answers)),
                          stdout=out, stderr=io.StringIO(),
                          deps=cli_ui.CliUiDeps(plan_fn=lambda: {},
                                                os_sensor=sensor),
                          is_tty=lambda: True)
        ui.show_prompt_cache()
        return out.getvalue()

    def test_blank_file_answer_prints_needs_and_os(self):
        text = self._ui([""], sensor_for("linux"))
        self.assertIn("No prompts supplied", text)
        self.assertIn("Saint detected Linux.", text)
        self.assertIn("output-neutral", text)

    def test_unknown_sensor_prints_exact_unknown_phrase(self):
        text = self._ui([""], sensor_for("unknown"))
        self.assertIn(oslayer.UNKNOWN_PHRASE, text)

    def test_prompt_file_answer_runs_analysis(self):
        tmp = tempfile.mkdtemp(prefix="prompt-cache-ui-")
        path = os.path.join(tmp, "prompts.txt")
        sys_p = "sys token " * 120
        with open(path, "w", encoding="utf-8") as f:
            f.write(sys_p + " one\n" + sys_p + " two\n")
        text = self._ui([path], sensor_for("linux"))
        self.assertIn("requests analyzed: 2", text)
        self.assertIn("output-neutral", text)


if __name__ == "__main__":
    unittest.main()
