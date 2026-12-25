import contextlib
import hashlib
import io
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from saint_observer import cli, cli_ui, weight_tune, oslayer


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


def _scratch(prefix):
    path = tempfile.mkdtemp(prefix=prefix, dir=os.environ["TMPDIR"])
    with (ROOT / "docs" / "notes" / "scratch" / ".weight-tune-scratch.log").open("a", encoding="utf-8") as log:
        log.write(path + "\n")
    return Path(path)


class WeightTuneTests(unittest.TestCase):
    def test_explanation_names_os_and_uses_shared_unknown_phrase(self):
        text = weight_tune.render_text(weight_tune.build_report(platform="unknown"))
        self.assertIn(weight_tune.oslayer.UNKNOWN_PHRASE, text)
        self.assertIn("Linux uses POSIX", text)
        self.assertIn("Windows uses drive-letter paths", text)
        self.assertIn("macOS uses POSIX", text)
        self.assertIn("Technical details:", text)
        self.assertIn("Why it helps:", text)

    def test_default_command_reports_only_and_keeps_source_bytes(self):
        scratch = _scratch("saint-weight-tune-report-")
        source = scratch / "source.gguf"
        _write_fixture(source)
        before = source.read_bytes()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = cli.main(["weight-tune", str(source)])
        self.assertEqual(status, 0)
        self.assertIn(weight_tune.NO_WRITE, output.getvalue())
        self.assertIn("report only by default", output.getvalue())
        self.assertEqual(source.read_bytes(), before)
        self.assertEqual(list(scratch.glob("*.audit.json")), [])

    def test_approved_edit_preserves_source_and_records_all_hashes(self):
        scratch = _scratch("saint-weight-tune-success-")
        source = scratch / "source.gguf"
        replacement = scratch / "replacement.bin"
        output = scratch / "edited.gguf"
        _write_fixture(source)
        replacement.write_bytes(b"R" * 16)
        source_before = source.read_bytes()

        result = weight_tune.tune_weights(
            source, "projection.weight", replacement, output)

        self.assertEqual(result["status"], "written")
        self.assertEqual(source.read_bytes(), source_before)
        self.assertEqual(result["audit"]["result"], "changes output")
        output_bytes = output.read_bytes()
        start = source_before.index(bytes(range(32, 64)))
        self.assertEqual(output_bytes[:start], source_before[:start])
        self.assertEqual(output_bytes[start:start + 16], b"R" * 16)
        self.assertEqual(output_bytes[start + 16:], source_before[start + 16:])
        audit_path = Path(str(output) + ".audit.json")
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        self.assertEqual(audit["source_sha256"],
                         hashlib.sha256(source_before).hexdigest())
        self.assertEqual(audit["output_sha256"],
                         hashlib.sha256(output_bytes).hexdigest())
        self.assertEqual(audit["tensor_name"], "projection.weight")
        self.assertEqual(audit["old_tensor_sha256"],
                         hashlib.sha256(bytes(range(32, 48))).hexdigest())
        self.assertEqual(audit["new_tensor_sha256"],
                         hashlib.sha256(b"R" * 16).hexdigest())
        self.assertEqual(audit["result"], "changes output")

    def test_existing_output_path_is_refused_without_modification(self):
        scratch = _scratch("saint-weight-tune-existing-")
        source = scratch / "source.gguf"
        replacement = scratch / "replacement.bin"
        output = scratch / "existing.gguf"
        _write_fixture(source)
        replacement.write_bytes(b"R" * 16)
        output.write_bytes(b"keep this output")
        source_before = source.read_bytes()
        output_before = output.read_bytes()

        result = weight_tune.tune_weights(
            source, "projection.weight", replacement, output)

        self.assertEqual(result["status"], "refused")
        self.assertIn("already exists", result["message"])
        self.assertEqual(source.read_bytes(), source_before)
        self.assertEqual(output.read_bytes(), output_before)
        self.assertFalse(Path(str(output) + ".audit.json").exists())

    def test_length_mismatch_is_refused_without_creating_output(self):
        scratch = _scratch("saint-weight-tune-length-")
        source = scratch / "source.gguf"
        replacement = scratch / "replacement.bin"
        output = scratch / "edited.gguf"
        _write_fixture(source)
        replacement.write_bytes(b"too short")
        source_before = source.read_bytes()

        result = weight_tune.tune_weights(
            source, "projection.weight", replacement, output)

        self.assertEqual(result["status"], "refused")
        self.assertIn("Length mismatch", result["message"])
        self.assertEqual(source.read_bytes(), source_before)
        self.assertFalse(output.exists())
        self.assertFalse(Path(str(output) + ".audit.json").exists())

    def test_non_y_cli_answer_writes_nothing(self):
        scratch = _scratch("saint-weight-tune-non-y-")
        source = scratch / "source.gguf"
        replacement = scratch / "replacement.bin"
        output_path = scratch / "edited.gguf"
        _write_fixture(source)
        replacement.write_bytes(b"R" * 16)
        source_before = source.read_bytes()
        output = io.StringIO()
        with mock.patch("builtins.input", return_value="Y"), \
                contextlib.redirect_stdout(output):
            status = cli.main([
                "weight-tune", str(source), "--tensor", "projection.weight",
                "--replacement", str(replacement), "--output", str(output_path),
            ])
        self.assertEqual(status, 0)
        self.assertIn(weight_tune.NO_WRITE, output.getvalue())
        self.assertEqual(source.read_bytes(), source_before)
        self.assertFalse(output_path.exists())
        self.assertFalse(Path(str(output_path) + ".audit.json").exists())

    def test_exact_y_cli_answer_writes_new_output(self):
        scratch = _scratch("saint-weight-tune-cli-y-")
        source = scratch / "source.gguf"
        replacement = scratch / "replacement.bin"
        output_path = scratch / "edited.gguf"
        _write_fixture(source)
        replacement.write_bytes(b"R" * 16)
        output = io.StringIO()
        with mock.patch("builtins.input", return_value="y"), \
                contextlib.redirect_stdout(output):
            status = cli.main([
                "weight-tune", str(source), "--tensor", "projection.weight",
                "--replacement", str(replacement), "--output", str(output_path),
            ])
        self.assertEqual(status, 0)
        self.assertTrue(output_path.exists())
        self.assertTrue(Path(str(output_path) + ".audit.json").exists())
        self.assertIn("Result: changes output.", output.getvalue())

    def test_non_exact_y_ui_answer_writes_nothing(self):
        scratch = _scratch("saint-weight-tune-ui-non-y-")
        source = scratch / "source.gguf"
        replacement = scratch / "replacement.bin"
        output_path = scratch / "edited.gguf"
        _write_fixture(source)
        replacement.write_bytes(b"R" * 16)
        source_before = source.read_bytes()
        prompts = io.StringIO("%s\nprojection.weight\n%s\n%s\n y \n" %
                              (source, replacement, output_path))
        output = io.StringIO()
        ui = cli_ui.CliUi(
            stdin=prompts, stdout=output,
            deps=cli_ui.CliUiDeps(os_sensor={"os": "linux"}),
            is_tty=lambda: True)

        ui.show_weight_tune()

        self.assertIn(weight_tune.NO_WRITE, output.getvalue())
        self.assertEqual(source.read_bytes(), source_before)
        self.assertFalse(output_path.exists())
        self.assertFalse(Path(str(output_path) + ".audit.json").exists())

    def test_existing_audit_path_is_refused_before_output_creation(self):
        scratch = _scratch("saint-weight-tune-audit-exists-")
        source = scratch / "source.gguf"
        replacement = scratch / "replacement.bin"
        output = scratch / "edited.gguf"
        audit_path = Path(str(output) + ".audit.json")
        _write_fixture(source)
        replacement.write_bytes(b"R" * 16)
        audit_path.write_text("keep", encoding="utf-8")

        result = weight_tune.tune_weights(
            source, "projection.weight", replacement, output)

        self.assertEqual(result["status"], "refused")
        self.assertFalse(output.exists())
        self.assertEqual(audit_path.read_text(encoding="utf-8"), "keep")


if __name__ == "__main__":
    unittest.main()


class WeightTuneUnknownOsCliTests(unittest.TestCase):
    def test_cli_unknown_os_prints_phrase(self):
        from saint_observer import oslayer
        sensor = oslayer.detect(
            platform_system="UnknownOS", machine="x86_64", env={},
            which=lambda n: None, read_text=lambda p: None)
        with mock.patch.object(oslayer, "detect", lambda **k: sensor):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                status = cli.main(["weight-tune"])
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
                status = cli.main(["weight-tune"])
        self.assertEqual(status, 0)
        self.assertIn("Windows uses drive-letter paths", output.getvalue())
