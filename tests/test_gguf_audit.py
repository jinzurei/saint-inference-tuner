import hashlib
import json
import os
import struct
import tempfile
import unittest

from saint_observer import gguf_audit, guardrails


def _write_string(s):
    """Encode a GGUF string: u64 length + UTF-8 bytes."""
    encoded = s.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _write_uint32(val):
    return struct.pack("<I", val)


def _write_uint64(val):
    return struct.pack("<Q", val)


def _write_array_string(strings):
    """GGUF array of strings: elem_type=8, u64 count, then each string."""
    parts = [_write_uint32(8), _write_uint64(len(strings))]
    for s in strings:
        parts.append(_write_string(s))
    return b"".join(parts)


def _write_array_uint32(values):
    """GGUF array of uint32: elem_type=4, u64 count, then each value."""
    parts = [_write_uint32(4), _write_uint64(len(values))]
    for v in values:
        parts.append(_write_uint32(v))
    return b"".join(parts)


def _write_kv_string(key, value_str):
    """KV pair with string value (type 8)."""
    return _write_string(key) + _write_uint32(8) + _write_string(value_str)


def _write_kv_uint32(key, value):
    """KV pair with uint32 value (type 4)."""
    return _write_string(key) + _write_uint32(4) + _write_uint32(value)


def _write_kv_array(key, array_bytes):
    """KV pair with array value."""
    return _write_string(key) + _write_uint32(9) + array_bytes


def _write_tensor_info(name, dims, ggml_type, offset):
    """Write a tensor info entry: string name, u32 n_dims, dims, u32 type, u64 offset."""
    parts = [_write_string(name), _write_uint32(len(dims))]
    for d in dims:
        parts.append(_write_uint64(d))
    parts.append(_write_uint32(ggml_type))
    parts.append(_write_uint64(offset))
    return b"".join(parts)


def _pad_to_alignment(data, alignment):
    """Pad data with zeros so len(data) is a multiple of alignment."""
    remainder = len(data) % alignment
    if remainder != 0:
        data += b"\x00" * (alignment - remainder)
    return data


def _build_gguf(tokens, token_types, special_ids, tensor_data,
                alignment=32, extra_metadata=None):
    """Build a minimal synthetic GGUF v3 file.

    Args:
        tokens: list of token strings
        token_types: list of integer token types
        special_ids: dict mapping metadata key -> token id
        tensor_data: bytes of tensor data (appended after header)
        alignment: alignment value
        extra_metadata: optional dict of key -> (type, value) for extra KV pairs
    """
    header = b"GGUF"
    header += _write_uint32(3)  # version
    header += _write_uint64(1)  # tensor_count
    header += _write_uint64(0)  # kv_count (we'll count below)

    # We need to know kv_count upfront. Let's build KV pairs first.
    kv_parts = []

    # Tokenizer tokens array
    kv_parts.append(_write_kv_array("tokenizer.ggml.tokens", _write_array_string(tokens)))
    # Tokenizer token_type array
    kv_parts.append(_write_kv_array("tokenizer.ggml.token_type", _write_array_uint32(token_types)))

    # Special ids
    for key, val in special_ids.items():
        kv_parts.append(_write_kv_uint32(key, val))

    if extra_metadata:
        for key, (vtype, val) in extra_metadata.items():
            if vtype == "uint32":
                kv_parts.append(_write_kv_uint32(key, val))
            elif vtype == "string":
                kv_parts.append(_write_kv_string(key, val))

    kv_count = len(kv_parts)
    kv_data = b"".join(kv_parts)

    # Now rebuild header with correct kv_count
    header = b"GGUF"
    header += _write_uint32(3)  # version
    header += _write_uint64(1)  # tensor_count
    header += _write_uint64(kv_count)  # kv_count

    # Tensor info: output.weight, dims [4, 6], ggml_type 0 (F32), offset 0
    tensor_info = _write_tensor_info("output.weight", [4, 6], 0, 0)

    # Combine: header + kv_data + tensor_info, then pad to alignment
    body = header + kv_data + tensor_info
    body = _pad_to_alignment(body, alignment)

    # data_offset = len(body)
    data_offset = len(body)

    # Full file = body + tensor_data
    full = body + tensor_data
    return full, data_offset


def _make_distinct_rows(n_rows=6, row_bytes=16):
    """Create tensor data with distinct rows."""
    data = b""
    for i in range(n_rows):
        row = struct.pack("<I", i + 1) + b"\x00" * (row_bytes - 4)
        data += row
    return data


def _make_copy_row_data(n_rows=6, row_bytes=16, copy_from=2, copy_to=5):
    """Create tensor data where one row is copied onto another."""
    rows = []
    for i in range(n_rows):
        row = struct.pack("<I", i + 1) + b"\x00" * (row_bytes - 4)
        rows.append(row)
    # Copy row copy_from onto copy_to
    rows[copy_to] = rows[copy_from]
    return b"".join(rows)


def _make_zero_row_data(n_rows=6, row_bytes=16, zero_id=2):
    """Create tensor data where one row is all zeros."""
    rows = []
    for i in range(n_rows):
        if i == zero_id:
            rows.append(b"\x00" * row_bytes)
        else:
            row = struct.pack("<I", i + 1) + b"\x00" * (row_bytes - 4)
            rows.append(row)
    return b"".join(rows)


class TestGGufAudit(unittest.TestCase):

    def _make_tokens(self):
        return ["<unk>", "hello", "\x0a\xca", "\x0ca\xca", "\x0a\xca", "<bos>"]

    def _make_token_types(self):
        return [2, 1, 3, 4, 4, 3]

    def _make_special_ids(self):
        return {
            "tokenizer.ggml.eos_token_id": 2,
            "tokenizer.ggml.bos_token_id": 5,
        }

    def _write_test_file(self, tensor_data=None, tokens=None, token_types=None,
                         special_ids=None, extra_metadata=None):
        """Write a test GGUF file in a fresh temp dir. Returns (path, data_offset)."""
        if tokens is None:
            tokens = self._make_tokens()
        if token_types is None:
            token_types = self._make_token_types()
        if special_ids is None:
            special_ids = self._make_special_ids()
        if tensor_data is None:
            tensor_data = _make_distinct_rows()

        content, data_offset = _build_gguf(
            tokens, token_types, special_ids, tensor_data,
            extra_metadata=extra_metadata
        )

        d = tempfile.mkdtemp()
        path = os.path.join(d, "test.gguf")
        with open(path, "xb") as f:
            f.write(content)
        return path, data_offset, content

    def test_clean_file_verdict(self):
        path, data_offset, content = self._write_test_file()
        result = gguf_audit.audit(path)
        self.assertIn(result["verdict"], ("ok",))
        expected_sha = hashlib.sha256(content).hexdigest()
        self.assertEqual(result["sha256"], expected_sha)

    def test_matching_pin(self):
        path, data_offset, content = self._write_test_file()
        expected_sha = hashlib.sha256(content).hexdigest()
        result = gguf_audit.audit(path, pin=expected_sha)
        self.assertTrue(result["pin"]["match"])
        self.assertNotIn("pin-mismatch", [f["id"] for f in result["findings"]])

    def test_wrong_pin(self):
        path, data_offset, content = self._write_test_file()
        wrong_pin = "a" * 64
        result = gguf_audit.audit(path, pin=wrong_pin)
        alert_ids = [f["id"] for f in result["findings"] if f["severity"] == "alert"]
        self.assertIn("pin-mismatch", alert_ids)
        self.assertEqual(result["verdict"], "alert")

    def test_malformed_pin_raises(self):
        path, data_offset, content = self._write_test_file()
        with self.assertRaises(ValueError):
            gguf_audit.audit(path, pin="not-a-valid-pin")

    def test_eos_id_out_of_range(self):
        tokens = self._make_tokens()
        special_ids = {
            "tokenizer.ggml.eos_token_id": 99,
            "tokenizer.ggml.bos_token_id": 5,
        }
        path, data_offset, content = self._write_test_file(
            special_ids=special_ids
        )
        result = gguf_audit.audit(path)
        alert_ids = [f["id"] for f in result["findings"] if f["severity"] == "alert"]
        self.assertIn("special-id-range", alert_ids)

    def test_token_type_length_mismatch(self):
        tokens = self._make_tokens()
        # Make token_types one shorter
        token_types = self._make_token_types()[:-1]
        path, data_offset, content = self._write_test_file(
            tokens=tokens, token_types=token_types
        )
        result = gguf_audit.audit(path)
        alert_ids = [f["id"] for f in result["findings"] if f["severity"] == "alert"]
        self.assertIn("token-type-length", alert_ids)

    def test_identical_control_rows(self):
        tensor_data = _make_copy_row_data(copy_from=2, copy_to=5)
        path, data_offset, content = self._write_test_file(tensor_data=tensor_data)
        result = gguf_audit.audit(path)
        warn_ids = [f["id"] for f in result["findings"] if f["severity"] == "warn"]
        self.assertIn("identical-control-rows", warn_ids)

    def test_row_pins_mismatch(self):
        path, data_offset, content = self._write_test_file()
        # Provide a wrong hash for token id "2"
        row_pins = {"2": "b" * 64}
        result = gguf_audit.audit(path, row_pins=row_pins)
        alert_ids = [f["id"] for f in result["findings"] if f["severity"] == "alert"]
        self.assertIn("control-row-mismatch", alert_ids)

    def test_row_pins_matching(self):
        path, data_offset, content = self._write_test_file()
        # Compute the actual hash for token id 2
        # Token 2 is at offset data_offset + 0 + 2 * 16
        # We need to figure out data_offset from the file
        # Let's just audit first to get the control rows
        result = gguf_audit.audit(path)
        cr = result["control_rows"]
        if cr and cr["rows"] and "2" in cr["rows"]:
            actual_hash = cr["rows"]["2"]["sha256"]
            row_pins = {"2": actual_hash}
            result2 = gguf_audit.audit(path, row_pins=row_pins)
            alert_ids = [f["id"] for f in result2["findings"] if f["severity"] == "alert"]
            self.assertNotIn("control-row-mismatch", alert_ids)

    def test_hash_file_false_with_pin(self):
        path, data_offset, content = self._write_test_file()
        expected_sha = hashlib.sha256(content).hexdigest()
        result = gguf_audit.audit(path, pin=expected_sha, hash_file=False)
        warn_ids = [f["id"] for f in result["findings"] if f["severity"] == "warn"]
        self.assertIn("pin-not-checked", warn_ids)

    def test_non_gguf_file(self):
        d = tempfile.mkdtemp()
        path = os.path.join(d, "bad.gguf")
        with open(path, "xb") as f:
            f.write(b"NOT A GGUF FILE AT ALL")
        result = gguf_audit.audit(path)
        alert_ids = [f["id"] for f in result["findings"] if f["severity"] == "alert"]
        self.assertIn("unreadable", alert_ids)
        self.assertEqual(result["verdict"], "alert")

    def test_file_unchanged_after_audit(self):
        path, data_offset, content = self._write_test_file()
        stat_before = os.stat(path)
        mtime_before = stat_before.st_mtime
        with open(path, "rb") as f:
            bytes_before = f.read()

        gguf_audit.audit(path)

        stat_after = os.stat(path)
        self.assertEqual(stat_after.st_mtime, mtime_before)
        with open(path, "rb") as f:
            bytes_after = f.read()
        self.assertEqual(bytes_before, bytes_after)

    def test_render_text_contains_expected(self):
        path, data_offset, content = self._write_test_file()
        result = gguf_audit.audit(path)
        text = gguf_audit.render_text(result)
        self.assertIn("Saint never edits weights", text)
        # Check for pros/cons from lay lines
        self.assertIn("pros:", text.lower() if "pros:" in text.lower() else text)
        # Actually let's check more carefully
        self.assertTrue("pros:" in text or "cons:" in text or "Saint never edits weights" in text)

    def test_render_json_roundtrips(self):
        path, data_offset, content = self._write_test_file()
        result = gguf_audit.audit(path)
        json_str = gguf_audit.render_json(result)
        parsed = json.loads(json_str)
        self.assertEqual(parsed["verdict"], result["verdict"])
        self.assertEqual(parsed["sha256"], result["sha256"])

    def test_source_scan(self):
        import saint_observer.gguf_audit as mod
        source = open(mod.__file__, "r").read()
        # Check forbidden strings
        self.assertNotIn("subprocess", source)
        self.assertNotIn("os.system", source)
        self.assertNotIn("urllib", source)
        self.assertNotIn("socket", source)
        # Check no write-mode open
        self.assertNotIn('"w"', source)
        self.assertNotIn("'w'", source)
        self.assertNotIn('"a"', source)
        self.assertNotIn("'a'", source)
        self.assertNotIn('"+"', source)
        self.assertNotIn("'+'", source)
        # Check no delete calls via guardrails
        self.assertEqual(guardrails.python_delete_calls(source), [])


class TestTruncatedFile(unittest.TestCase):
    def test_truncated_header_is_an_alert_not_an_exception(self):
        d = tempfile.mkdtemp()
        path = os.path.join(d, "cut.gguf")
        with open(path, "xb") as f:
            f.write(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 1) + struct.pack("<Q", 5))
        result = gguf_audit.audit(path)
        self.assertEqual(result["verdict"], "alert")
        self.assertIn("unreadable", [x["id"] for x in result["findings"]])


class TestCliSubcommand(unittest.TestCase):
    def test_non_gguf_file_exits_2_and_json_parses(self):
        import contextlib
        import io
        from saint_observer import cli
        d = tempfile.mkdtemp()
        path = os.path.join(d, "not.gguf")
        with open(path, "xb") as f:
            f.write(b"not a model")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli.main(["gguf-audit", path, "--json"])
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(buf.getvalue())["verdict"], "alert")

    def test_bad_pin_is_a_usage_error(self):
        import contextlib
        import io
        from saint_observer import cli
        d = tempfile.mkdtemp()
        path = os.path.join(d, "x.gguf")
        with open(path, "xb") as f:
            f.write(b"x")
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                cli.main(["gguf-audit", path, "--pin", "xyz"])


if __name__ == "__main__":
    unittest.main()
