"""The report writer and the log rotation helper open their new files exclusively ("x", "xb"): if a file appears
at the chosen name after the name was checked, the open fails and the file is kept as it is, never truncated."""
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from saint_observer import logrotate, report


def put(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


class ExclusiveWriteTests(unittest.TestCase):
    def test_a_report_file_that_appears_after_the_check_is_not_truncated(self):
        d = tempfile.mkdtemp(prefix="saint-xw-")
        md, js = (os.path.join(d, f"report-2026-12-07.{x}") for x in ("md", "json"))
        put(md, "KEEP MD")
        put(js, "KEEP JSON")
        with mock.patch.object(report.os.path, "exists", return_value=False), \
                mock.patch.object(report, "render_md", return_value="new"), self.assertRaises(FileExistsError):
            report.write_reports({"date": "2026-12-07"}, d)
        self.assertEqual((read(md), read(js)), ("KEEP MD", "KEEP JSON"))

    def test_the_report_still_picks_a_fresh_name(self):
        d = tempfile.mkdtemp(prefix="saint-xw-")
        put(os.path.join(d, "report-2026-12-07.md"), "old")
        with mock.patch.object(report, "render_md", return_value="new"):
            md, _js = report.write_reports({"date": "2026-12-07"}, d)
        self.assertTrue(md.endswith("report-2026-12-07-1.md"))
        self.assertEqual(read(os.path.join(d, "report-2026-12-07.md")), "old")

    def test_a_partial_gzip_name_that_appears_after_the_check_is_not_truncated(self):
        d = tempfile.mkdtemp(prefix="saint-xw-")
        prev = os.path.join(d, "engine.log.1")
        put(prev, "log text\n")
        partial = logrotate.gz_for(prev) + ".partial"
        put(partial, "KEEP")
        with mock.patch.object(logrotate.os.path, "exists", return_value=False), self.assertRaises(FileExistsError):
            logrotate.make_gz(prev, False, [])
        self.assertEqual(read(partial), "KEEP")

    def test_an_archive_partial_name_that_appears_after_the_check_is_not_truncated(self):
        d = tempfile.mkdtemp(prefix="saint-xw-")
        target = tempfile.mkdtemp(prefix="saint-xw-target-")
        gz = os.path.join(d, "engine.log.1.gz")
        put(gz, "gz bytes")
        part = os.path.join(target, "engine.log.1.gz.partial")
        put(part, "KEEP")
        with mock.patch.object(logrotate.os.path, "exists", return_value=False), self.assertRaises(FileExistsError):
            logrotate.copy_verified(gz, target, False, [])
        self.assertEqual(read(part), "KEEP")


if __name__ == "__main__":
    unittest.main()
