"""Tests for the read-only local-file specdecode command.

Fixtures use a unique directory under TMPDIR, log its path to stderr, and
leave it in place.
"""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import cli, oslayer

PREVIOUS = """llamacpp:spec_decode_num_draft_tokens 100
llamacpp:spec_decode_num_accepted_tokens 60
llamacpp:spec_decode_num_drafts 30
llamacpp:spec_decode_num_accepted_tokens_per_pos{position="0"} 28
llamacpp:spec_decode_num_accepted_tokens_per_pos{position="1"} 20
llamacpp:spec_decode_num_accepted_tokens_per_pos{position="2"} 12
"""

CURRENT = """llamacpp_spec_decode_num_draft_tokens 150
llamacpp_spec_decode_num_accepted_tokens 90
llamacpp_spec_decode_num_drafts 40
llamacpp_spec_decode_num_accepted_tokens_per_pos{pos="0"} 36
llamacpp_spec_decode_num_accepted_tokens_per_pos{pos="1"} 23
llamacpp_spec_decode_num_accepted_tokens_per_pos{pos="2"} 12
"""

UNKNOWN_PHRASE = (
    "Saint could not confirm support on this machine, so it will not recommend this."
)


def simulated_sensor(system, machine="x86_64"):
    return oslayer.detect(platform_system=system, machine=machine, env={},
                          which=lambda _name: None, read_text=lambda _path: None)


class SpecdecodeCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp(prefix="saint-specdecode-cli-",
                                    dir=os.environ.get("TMPDIR"))
        print("PERSISTENT_SPECDECODE_TEST_TEMP_PATH=%s" % cls.root,
              file=sys.stderr, flush=True)
        cls.previous = os.path.join(cls.root, "previous.metrics")
        cls.current = os.path.join(cls.root, "current.metrics")
        with open(cls.previous, "x", encoding="utf-8") as metrics_file:
            metrics_file.write(PREVIOUS)
        with open(cls.current, "x", encoding="utf-8") as metrics_file:
            metrics_file.write(CURRENT)

    def invoke(self, args, sensor):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(oslayer, "detect", return_value=sensor), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.main(args)
        return rc, out.getvalue(), err.getvalue()

    def test_reports_deltas_rates_curve_and_arithmetic_only_utility(self):
        rc, out, err = self.invoke([
            "specdecode", "--previous", self.previous, "--current", self.current,
            "--tokens-per-step", "4", "--cost-ratio", "1.5",
        ], simulated_sensor("Linux"))
        self.assertEqual(rc, 0, err)
        for expected in (
                "draft tokens: 50", "accepted tokens: 30", "drafts: 10",
                "Counter resets: none", "Acceptance rate: 60.0%",
                "Mean acceptance length: 4", "position 0: 8 accepted (0.8 per draft)",
                "position 1: 3 accepted (0.3 per draft)",
                "Cascade utility: 2.66667", "net win by this arithmetic",
                "no speedup was measured", "No server was contacted",
                "Saint detected Linux.", "Windows:", "macOS:"):
            self.assertIn(expected, out)
        self.assertNotIn("measured speedup", out.lower())

    def test_missing_files_exits_two_without_fabricated_counter_report(self):
        rc, out, err = self.invoke([
            "specdecode", "--previous", os.path.join(self.root, "absent.metrics"),
            "--current", self.current,
        ], simulated_sensor("Plan9"))
        self.assertEqual(rc, 2)
        self.assertEqual(out, "")
        self.assertIn("needs --previous PATH and --current PATH", err)
        self.assertIn("could not read", err.lower())
        self.assertIn(UNKNOWN_PHRASE, err)
        self.assertIn("Linux:", err)
        self.assertIn("Windows:", err)
        self.assertIn("macOS:", err)
        self.assertNotIn("Acceptance rate:", err)

    def test_missing_required_counters_are_not_treated_as_zero(self):
        incomplete = os.path.join(self.root, "incomplete.metrics")
        with open(incomplete, "x", encoding="utf-8") as metrics_file:
            metrics_file.write("some_other_metric 99\n")
        rc, out, err = self.invoke([
            "specdecode", "--previous", incomplete, "--current", self.current,
        ], simulated_sensor("Windows"))
        self.assertEqual(rc, 2)
        self.assertEqual(out, "")
        self.assertIn("missing spec-decode counters", err)
        self.assertIn("Saint detected Windows.", err)
        self.assertIn("Linux:", err)
        self.assertIn("macOS:", err)
        self.assertNotIn("draft tokens: 0", err)

    def test_counter_resets_are_reported_with_fresh_start_deltas(self):
        reset_current = os.path.join(self.root, "reset-current.metrics")
        with open(reset_current, "x", encoding="utf-8") as metrics_file:
            metrics_file.write(
                "llamacpp:spec_decode_num_draft_tokens 10\n"
                "llamacpp:spec_decode_num_accepted_tokens 70\n"
                "llamacpp:spec_decode_num_drafts 35\n"
                'llamacpp:spec_decode_num_accepted_tokens_per_pos{position="0"} 4\n'
            )
        rc, out, err = self.invoke([
            "specdecode", "--previous", self.previous, "--current", reset_current,
        ], simulated_sensor("Linux"))
        self.assertEqual(rc, 0, err)
        self.assertIn("draft tokens: 10", out)
        self.assertIn("Counter resets: draft_tokens, accepted_per_pos[0]", out)

    def test_optional_cascade_arguments_must_be_paired(self):
        rc, out, err = self.invoke([
            "specdecode", "--previous", self.previous, "--current", self.current,
            "--tokens-per-step", "4",
        ], simulated_sensor("Windows"))
        self.assertEqual(rc, 2)
        self.assertEqual(out, "")
        self.assertIn("must be supplied together", err)
        self.assertIn("Saint detected Windows.", err)
        self.assertIn("Linux:", err)
        self.assertIn("macOS:", err)

    def test_usage_error_still_prints_feature_os_explanation(self):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(oslayer, "detect",
                               return_value=simulated_sensor("Darwin", "arm64")), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                self.assertRaises(SystemExit) as raised:
            cli.main(["specdecode", "--previous"])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("Saint detected macOS", err.getvalue())
        self.assertIn("Linux:", err.getvalue())
        self.assertIn("Windows:", err.getvalue())
        self.assertIn("macOS:", err.getvalue())

    def test_unknown_os_explanation_uses_exact_phrase_and_lists_platforms(self):
        from saint_observer import specdecode_cli
        text = specdecode_cli.os_explanation(simulated_sensor("Plan9"))
        self.assertIn(UNKNOWN_PHRASE, text)
        self.assertIn("Linux:", text)
        self.assertIn("Windows:", text)
        self.assertIn("macOS:", text)
        self.assertEqual(text.count(UNKNOWN_PHRASE), 1)


if __name__ == "__main__":
    unittest.main()
