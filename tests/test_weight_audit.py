import contextlib
import io
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path

from unittest import mock

from saint_observer import cli, weight_audit, oslayer


ROOT = Path(__file__).resolve().parents[1]


def _gguf_string(file_handle, value):
    encoded = value.encode("utf-8")
    file_handle.write(struct.pack("<Q", len(encoded)))
    file_handle.write(encoded)


def _write_fixture(path):
    with path.open("xb") as file_handle:
        file_handle.write(b"GGUF")
        file_handle.write(struct.pack("<IQQ", 3, 2, 0))
        for name, dimensions, tensor_type, offset in (
            ("embed.weight", [2, 4], 0, 0),
            ("projection.weight", [2, 4], 1, 32),
        ):
            _gguf_string(file_handle, name)
            file_handle.write(struct.pack("<I", len(dimensions)))
            for dimension in dimensions:
                file_handle.write(struct.pack("<Q", dimension))
            file_handle.write(struct.pack("<IQ", tensor_type, offset))
        header_end = file_handle.tell()
        data_start = header_end + (32 - header_end % 32) % 32
        file_handle.write(b"\x00" * (data_start - header_end))
        file_handle.write(bytes(range(32)))
        file_handle.write(bytes(range(32, 64)))


class WeightAuditTests(unittest.TestCase):
    def test_header_tensor_sizes_are_reported_without_changing_file(self):
        scratch = tempfile.mkdtemp(prefix="saint-weight-audit-", dir=os.environ["TMPDIR"])
        with (ROOT / "docs" / "notes" / "scratch" / ".weight-audit-scratch.log").open("a", encoding="utf-8") as log:
            log.write(scratch + "\n")
        model = Path(scratch) / "tiny.gguf"
        _write_fixture(model)
        before = model.read_bytes()

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = cli.main(["weight-audit", str(model), "--json"])
        report = json.loads(output.getvalue())

        self.assertEqual(status, 0)
        self.assertEqual(report["status"], "read")
        self.assertEqual(
            [(tensor["name"], tensor["type"], tensor["size_bytes"]) for tensor in report["tensors"]],
            [("embed.weight", "F32", 32), ("projection.weight", "F16", 16)],
        )
        self.assertEqual(model.read_bytes(), before)
        self.assertFalse(report["weight_edits"])
        self.assertFalse(report["output_changes"])
        text = weight_audit.render_text(report)
        self.assertIn("Saint makes zero weight edits.", text)
        self.assertIn("changes output", text)
        self.assertIn("Saint detected Linux.", text)
        self.assertIn("Windows uses drive-letter paths and ACL permissions.", text)
        self.assertIn("macOS uses POSIX permissions", text)

    def test_missing_path_gives_usage_without_inventing_facts(self):
        report = weight_audit.build_report(platform="windows")
        self.assertEqual(report["status"], "usage")
        self.assertEqual(report["tensors"], [])
        self.assertNotIn("header", report)
        self.assertIn("No file was given", weight_audit.render_text(report))
        self.assertIn("Saint detected Windows.", report["os_explanation"])

    def test_os_explanations_include_platform_and_unknown_warning(self):
        macos = weight_audit.build_report(platform="macos")
        self.assertIn("Saint detected macOS.", macos["os_explanation"])
        self.assertIn("privacy controls", macos["os_explanation"])
        report = weight_audit.build_report(platform="unknown")
        self.assertIn("OS detected: unknown.", report["os_explanation"])
        self.assertIn("Saint could not confirm support on this machine, so it will not recommend this.",
                      report["os_explanation"])
        self.assertIn("Linux uses", report["os_explanation"])
        self.assertIn("Windows uses", report["os_explanation"])
        self.assertIn("macOS uses", report["os_explanation"])

    def test_cli_json_and_report_only_usage(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = cli.main(["weight-audit", "--json"])
        report = json.loads(output.getvalue())
        self.assertEqual(status, 0)
        self.assertEqual(report["status"], "usage")
        self.assertTrue(report["report_only"])
        self.assertEqual(report["statement"], "Saint makes zero weight edits.")

    def test_unreadable_or_invalid_file_returns_error(self):
        scratch = tempfile.mkdtemp(prefix="saint-weight-audit-invalid-", dir=os.environ["TMPDIR"])
        with (ROOT / "docs" / "notes" / "scratch" / ".weight-audit-scratch.log").open("a", encoding="utf-8") as log:
            log.write(scratch + "\n")
        model = Path(scratch) / "not-gguf.bin"
        model.write_bytes(b"not a GGUF file")
        report = weight_audit.build_report(str(model))
        self.assertEqual(report["status"], "error")
        self.assertEqual(report["tensors"], [])
        self.assertIn("error", report)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = cli.main(["weight-audit", str(model), "--json"])
        self.assertEqual(status, 2)
        self.assertEqual(json.loads(output.getvalue())["status"], "error")


if __name__ == "__main__":
    unittest.main()


class WeightAuditUnknownOsCliTests(unittest.TestCase):
    def test_cli_unknown_os_prints_phrase(self):
        from saint_observer import oslayer
        sensor = oslayer.detect(
            platform_system="UnknownOS", machine="x86_64", env={},
            which=lambda n: None, read_text=lambda p: None)
        with mock.patch.object(oslayer, "detect", lambda **k: sensor):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                status = cli.main(["weight-audit"])
        self.assertEqual(status, 0)
        self.assertIn(
            "Saint could not confirm support on this machine, so it will not recommend this.",
            output.getvalue())

    def test_cli_windows_os_names_windows(self):
        from saint_observer import oslayer
        sensor = oslayer.detect(
            platform_system="Windows", machine="AMD64", env={},
            which=lambda n: None, read_text=lambda p: None)
        with mock.patch.object(oslayer, "detect", lambda **k: sensor):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                status = cli.main(["weight-audit"])
        self.assertEqual(status, 0)
        self.assertIn("Windows uses drive-letter paths", output.getvalue())
