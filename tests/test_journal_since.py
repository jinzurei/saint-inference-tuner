"""adapters.read_journal builds a read-only journalctl command; with since it asks for entries from that epoch time
(journalctl --since @<seconds with milliseconds>), without it for the last N lines. The subprocess is a stub: no
journal is read."""
import os
import sys
import unittest
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from saint_observer import adapters


class Done:
    def __init__(self, rc=0, out="1796779312.5 host unit[1]: line\n"):
        self.returncode, self.stdout = rc, out


class JournalSinceTests(unittest.TestCase):
    def run_read(self, **kw):
        with mock.patch.object(adapters.subprocess, "run", return_value=Done()) as run:
            text = adapters.read_journal("fake-engine.service", **kw)
        return text, run.call_args[0][0]

    def test_since_a_float_is_passed_as_epoch_seconds_with_milliseconds(self):
        text, cmd = self.run_read(since=1796779312.1234567)
        self.assertEqual(cmd[cmd.index("--since") + 1], "@1796779312.123")
        self.assertNotIn("-n", cmd)
        self.assertEqual(text, "1796779312.5 host unit[1]: line\n")

    def test_since_an_int_and_zero(self):
        for since, want in ((1796779312, "@1796779312.000"), (0, "@0.000"), (0.0005, "@0.001")):
            with self.subTest(since=since):
                _, cmd = self.run_read(since=since)
                self.assertEqual(cmd[cmd.index("--since") + 1], want)

    def test_without_since_it_reads_the_last_lines(self):
        _, cmd = self.run_read(lines=123)
        self.assertEqual(cmd[cmd.index("-n") + 1], "123")
        self.assertNotIn("--since", cmd)

    def test_the_command_is_read_only_and_names_the_unit(self):
        _, cmd = self.run_read(since=1.0)
        self.assertEqual(cmd[:5], ["journalctl", "--user", "-u", "fake-engine.service", "--no-pager"])
        self.assertIn("short-unix", cmd)

    def test_a_failing_or_missing_journalctl_gives_none(self):
        with mock.patch.object(adapters.subprocess, "run", return_value=Done(rc=1)):
            self.assertIsNone(adapters.read_journal("u", since=1.5))
        with mock.patch.object(adapters.subprocess, "run", side_effect=FileNotFoundError):
            self.assertIsNone(adapters.read_journal("u", since=1.5))


if __name__ == "__main__":
    unittest.main()
