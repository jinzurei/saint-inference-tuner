"""Tests for saint_observer.prefix_snapshot module."""

import hashlib
import json
import os
import tempfile
import unittest

from saint_observer import prefix_snapshot


class TestPrefixSnapshotLay(unittest.TestCase):
    """Tests for the PREFIX_SNAPSHOT_LAY / SNAPSHOT_LAY constant."""

    def test_lay_dict_has_all_four_non_empty_keys(self):
        lay = prefix_snapshot.PREFIX_SNAPSHOT_LAY
        self.assertIsInstance(lay, dict)
        for key in ("what", "pros", "cons", "who"):
            self.assertIn(key, lay)
            self.assertIsInstance(lay[key], str)
            self.assertTrue(len(lay[key].strip()) > 0)

    def test_lay_dict_no_em_or_en_dashes(self):
        lay = prefix_snapshot.PREFIX_SNAPSHOT_LAY
        for key, value in lay.items():
            self.assertNotIn("\u2014", value, f"Em dash found in key {key}")
            self.assertNotIn("\u2013", value, f"En dash found in key {key}")

    def test_snapshot_lay_is_same_object(self):
        self.assertIs(prefix_snapshot.SNAPSHOT_LAY, prefix_snapshot.PREFIX_SNAPSHOT_LAY)


class TestSlotActionUrl(unittest.TestCase):
    """Tests for slot_action_url."""

    def test_save_url(self):
        url = prefix_snapshot.slot_action_url("http://localhost:8080", 3, "save")
        self.assertEqual(url, "http://localhost:8080/slots/3?action=save")

    def test_restore_url(self):
        url = prefix_snapshot.slot_action_url("http://host:1234", 0, "restore")
        self.assertEqual(url, "http://host:1234/slots/0?action=restore")

    def test_invalid_action_raises(self):
        with self.assertRaises(ValueError):
            prefix_snapshot.slot_action_url("http://localhost", 1, "delete")

    def test_negative_slot_id_raises(self):
        with self.assertRaises(ValueError):
            prefix_snapshot.slot_action_url("http://localhost", -1, "save")

    def test_non_integer_slot_id_raises(self):
        with self.assertRaises(ValueError):
            prefix_snapshot.slot_action_url("http://localhost", "abc", "save")


class TestBuildPayload(unittest.TestCase):
    """Tests for build_payload."""

    def test_valid_filename(self):
        result = prefix_snapshot.build_payload("snapshot.bin")
        self.assertEqual(result, {"filename": "snapshot.bin"})

    def test_empty_filename_raises(self):
        with self.assertRaises(ValueError):
            prefix_snapshot.build_payload("")

    def test_slash_in_filename_raises(self):
        with self.assertRaises(ValueError):
            prefix_snapshot.build_payload("path/to/file")

    def test_dotdot_in_filename_raises(self):
        with self.assertRaises(ValueError):
            prefix_snapshot.build_payload("../escape")


class TestSha256File(unittest.TestCase):
    """Tests for sha256_file."""

    def test_known_content(self):
        tmpdir = tempfile.mkdtemp(dir=tempfile.gettempdir())
        path = os.path.join(tmpdir, "testfile.bin")
        content = b"hello world"
        with open(path, "wb") as f:
            f.write(content)
        expected = hashlib.sha256(content).hexdigest()
        self.assertEqual(prefix_snapshot.sha256_file(path), expected)

    def test_empty_file(self):
        tmpdir = tempfile.mkdtemp(dir=tempfile.gettempdir())
        path = os.path.join(tmpdir, "empty.bin")
        with open(path, "wb") as f:
            pass
        expected = hashlib.sha256(b"").hexdigest()
        self.assertEqual(prefix_snapshot.sha256_file(path), expected)


class TestSnapshotManifest(unittest.TestCase):
    """Tests for SnapshotManifest class."""

    def _make_manifest(self, tmpdir):
        path = os.path.join(tmpdir, "manifest.json")
        return prefix_snapshot.SnapshotManifest(path), path

    def _sample_entry(self, name="snap1", prompt_sha="abc123"):
        return {
            "name": name,
            "prompt_sha256": prompt_sha,
            "file_sha256": "def456",
            "n_tokens": 128,
            "bytes": 4096,
            "created": "2024-01-01T00:00:00Z",
        }

    def test_add_and_persist(self):
        tmpdir = tempfile.mkdtemp(dir=tempfile.gettempdir())
        manifest, path = self._make_manifest(tmpdir)
        entry = self._sample_entry()
        manifest.add(entry)
        # Reload from disk
        manifest2 = prefix_snapshot.SnapshotManifest(path)
        self.assertEqual(len(manifest2.entries), 1)
        self.assertEqual(manifest2.entries[0]["name"], "snap1")

    def test_duplicate_name_raises(self):
        tmpdir = tempfile.mkdtemp(dir=tempfile.gettempdir())
        manifest, _ = self._make_manifest(tmpdir)
        manifest.add(self._sample_entry(name="dup"))
        with self.assertRaises(ValueError):
            manifest.add(self._sample_entry(name="dup"))

    def test_missing_keys_raises(self):
        tmpdir = tempfile.mkdtemp(dir=tempfile.gettempdir())
        manifest, _ = self._make_manifest(tmpdir)
        with self.assertRaises(KeyError):
            manifest.add({"name": "incomplete"})

    def test_find_by_prompt(self):
        tmpdir = tempfile.mkdtemp(dir=tempfile.gettempdir())
        manifest, _ = self._make_manifest(tmpdir)
        manifest.add(self._sample_entry(name="a", prompt_sha="sha_a"))
        manifest.add(self._sample_entry(name="b", prompt_sha="sha_b"))
        manifest.add(self._sample_entry(name="c", prompt_sha="sha_a"))
        results = manifest.find_by_prompt("sha_a")
        self.assertEqual(len(results), 2)
        names = {r["name"] for r in results}
        self.assertEqual(names, {"a", "c"})

    def test_verify_matching_file(self):
        tmpdir = tempfile.mkdtemp(dir=tempfile.gettempdir())
        manifest, _ = self._make_manifest(tmpdir)
        content = b"snapshot data here"
        file_hash = hashlib.sha256(content).hexdigest()
        # Write the actual file
        slot_dir = os.path.join(tmpdir, "slots")
        os.makedirs(slot_dir, exist_ok=True)
        file_path = os.path.join(slot_dir, "snap.bin")
        with open(file_path, "wb") as f:
            f.write(content)
        entry = self._sample_entry(name="snap.bin", prompt_sha="x")
        entry["file_sha256"] = file_hash
        manifest.add(entry)
        self.assertTrue(manifest.verify("snap.bin", slot_dir))

    def test_verify_mismatched_file(self):
        tmpdir = tempfile.mkdtemp(dir=tempfile.gettempdir())
        manifest, _ = self._make_manifest(tmpdir)
        slot_dir = os.path.join(tmpdir, "slots")
        os.makedirs(slot_dir, exist_ok=True)
        file_path = os.path.join(slot_dir, "snap.bin")
        with open(file_path, "wb") as f:
            f.write(b"actual content")
        entry = self._sample_entry(name="snap.bin", prompt_sha="x")
        entry["file_sha256"] = "wrong_hash_value"
        manifest.add(entry)
        self.assertFalse(manifest.verify("snap.bin", slot_dir))

    def test_verify_missing_file(self):
        tmpdir = tempfile.mkdtemp(dir=tempfile.gettempdir())
        manifest, _ = self._make_manifest(tmpdir)
        slot_dir = os.path.join(tmpdir, "slots")
        os.makedirs(slot_dir, exist_ok=True)
        entry = self._sample_entry(name="nonexistent.bin")
        manifest.add(entry)
        self.assertFalse(manifest.verify("nonexistent.bin", slot_dir))

    def test_verify_unknown_name(self):
        tmpdir = tempfile.mkdtemp(dir=tempfile.gettempdir())
        manifest, _ = self._make_manifest(tmpdir)
        self.assertFalse(manifest.verify("unknown", "/nonexistent"))


class TestSaveRestoreSnapshot(unittest.TestCase):
    """Tests for save_snapshot and restore_snapshot with injected post."""

    def test_save_snapshot_calls_post(self):
        captured = {}

        def fake_post(url, data, headers):
            captured["url"] = url
            captured["data"] = data
            captured["headers"] = headers
            return json.dumps({"status": "ok", "filename": "test.bin"}).encode()

        result = prefix_snapshot.save_snapshot(
            "http://localhost:8080", 2, "test.bin", post=fake_post
        )
        self.assertEqual(result["status"], "ok")
        self.assertIn("slots/2?action=save", captured["url"])
        payload = json.loads(captured["data"])
        self.assertEqual(payload["filename"], "test.bin")

    def test_restore_snapshot_calls_post(self):
        captured = {}

        def fake_post(url, data, headers):
            captured["url"] = url
            captured["data"] = data
            return json.dumps({"status": "restored"}).encode()

        result = prefix_snapshot.restore_snapshot(
            "http://localhost:8080", 5, "warm.bin", post=fake_post
        )
        self.assertEqual(result["status"], "restored")
        self.assertIn("slots/5?action=restore", captured["url"])


class TestTtftSpeedup(unittest.TestCase):
    """Tests for ttft_speedup."""

    def test_normal_ratio(self):
        ratio = prefix_snapshot.ttft_speedup(1000.0, 200.0)
        self.assertAlmostEqual(ratio, 5.0)

    def test_equal_times(self):
        ratio = prefix_snapshot.ttft_speedup(500.0, 500.0)
        self.assertAlmostEqual(ratio, 1.0)

    def test_zero_cold_raises(self):
        with self.assertRaises(ValueError):
            prefix_snapshot.ttft_speedup(0, 100)

    def test_negative_warm_raises(self):
        with self.assertRaises(ValueError):
            prefix_snapshot.ttft_speedup(100, -5)

    def test_zero_warm_raises(self):
        with self.assertRaises(ValueError):
            prefix_snapshot.ttft_speedup(100, 0)


class TestRenderText(unittest.TestCase):
    """Tests for render_text."""

    def test_full_result(self):
        result = {
            "status": "ok",
            "filename": "snap.bin",
            "elapsed_ms": 150,
            "speedup": 3.5,
            "n_tokens": 256,
            "bytes": 8192,
        }
        text = prefix_snapshot.render_text(result)
        self.assertIn("Status: ok", text)
        self.assertIn("File: snap.bin", text)
        self.assertIn("Elapsed: 150 ms", text)
        self.assertIn("Speedup ratio: 3.50x", text)
        self.assertIn("Tokens: 256", text)
        self.assertIn("Size: 8192 bytes", text)

    def test_minimal_result(self):
        text = prefix_snapshot.render_text({"status": "pending"})
        self.assertIn("Status: pending", text)

    def test_empty_result(self):
        text = prefix_snapshot.render_text({})
        self.assertIn("Status: unknown", text)


def _write_seq_state(path, n_tokens, version=4, body=b"\x00" * 64):
    """Write a minimal llama.cpp sequence state file fixture."""
    import struct
    with open(path, "wb") as f:
        f.write(struct.pack("<III", prefix_snapshot.SEQ_STATE_MAGIC, version,
                            n_tokens))
        for i in range(n_tokens):
            f.write(struct.pack("<I", 1000 + i))
        f.write(body)


class TestDescribeSnapshot(unittest.TestCase):
    """Tests for the report-only describe_snapshot."""

    def test_seq_state_header_parsed(self):
        tmpdir = tempfile.mkdtemp(dir=tempfile.gettempdir())
        path = os.path.join(tmpdir, "snap.bin")
        _write_seq_state(path, n_tokens=3, body=b"ab" * 50)
        result = prefix_snapshot.describe_snapshot(path, platform="linux")
        self.assertEqual(result["status"], "read")
        self.assertEqual(result["container"], "llama-seq-state")
        self.assertEqual(result["version"], 4)
        self.assertEqual(result["n_tokens"], 3)
        self.assertEqual(result["body_bytes"], 100)
        self.assertTrue(result["report_only"])
        self.assertFalse(result["speedup_claimed"])
        self.assertEqual(result["recurrent_state"], "unknown")
        import hashlib
        with open(path, "rb") as f:
            expected = hashlib.sha256(f.read()).hexdigest()
        self.assertEqual(result["sha256"], expected)

    def test_wrong_magic_reported_not_raised(self):
        tmpdir = tempfile.mkdtemp(dir=tempfile.gettempdir())
        path = os.path.join(tmpdir, "junk.bin")
        with open(path, "wb") as f:
            f.write(b"NOPE" + b"\x00" * 32)
        result = prefix_snapshot.describe_snapshot(path, platform="linux")
        self.assertEqual(result["status"], "read")
        self.assertEqual(result["container"], "unknown")
        self.assertIn("magic", result["error"])
        self.assertIsNone(result["sha256"])

    def test_truncated_body_reported(self):
        import struct
        tmpdir = tempfile.mkdtemp(dir=tempfile.gettempdir())
        path = os.path.join(tmpdir, "trunc.bin")
        with open(path, "wb") as f:
            f.write(struct.pack("<III", prefix_snapshot.SEQ_STATE_MAGIC, 4,
                                100))
            f.write(b"\x00" * 50)  # fewer bytes than 100 token ids need
        result = prefix_snapshot.describe_snapshot(path, platform="linux")
        self.assertEqual(result["container"], "llama-seq-state")
        self.assertIn("truncated", result["error"])
        self.assertIsNone(result["body_bytes"])

    def test_truncated_body_rendered_not_raised(self):
        import struct
        tmpdir = tempfile.mkdtemp(dir=tempfile.gettempdir())
        path = os.path.join(tmpdir, "trunc.bin")
        with open(path, "wb") as f:
            f.write(struct.pack("<III", prefix_snapshot.SEQ_STATE_MAGIC, 4,
                                50))
            f.write(b"\x00" * 8)  # far fewer bytes than 50 token ids need
        text = prefix_snapshot.render_describe_text(
            prefix_snapshot.describe_snapshot(path, platform="linux"))
        self.assertIn("llama.cpp sequence state file", text)
        self.assertIn("State body: not readable", text)
        self.assertIn("truncated", text)
        self.assertIn("not confirmable", text)
        self.assertIn("No speedup is claimed", text)

    def test_missing_file(self):
        result = prefix_snapshot.describe_snapshot("/no/such/file.bin",
                                                   platform="linux")
        self.assertEqual(result["status"], "missing")
        self.assertIn("error", result)

    def test_too_small_file(self):
        tmpdir = tempfile.mkdtemp(dir=tempfile.gettempdir())
        path = os.path.join(tmpdir, "tiny.bin")
        with open(path, "wb") as f:
            f.write(b"\x71\x73\x67\x67")
        result = prefix_snapshot.describe_snapshot(path, platform="linux")
        self.assertEqual(result["container"], "unknown")
        self.assertIn("smaller", result["error"])

    def test_no_em_or_en_dashes_in_rendered_text(self):
        tmpdir = tempfile.mkdtemp(dir=tempfile.gettempdir())
        path = os.path.join(tmpdir, "snap.bin")
        _write_seq_state(path, n_tokens=2)
        text = prefix_snapshot.render_describe_text(
            prefix_snapshot.describe_snapshot(path, platform="linux"))
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)

    def test_render_is_honest_about_recurrent_state(self):
        tmpdir = tempfile.mkdtemp(dir=tempfile.gettempdir())
        path = os.path.join(tmpdir, "snap.bin")
        _write_seq_state(path, n_tokens=2)
        result = prefix_snapshot.describe_snapshot(path, platform="linux")
        text = prefix_snapshot.render_describe_text(result)
        self.assertIn("not confirmable", text)
        self.assertIn("Gated-DeltaNet", text)
        self.assertIn("No speedup is claimed", text)
        self.assertIn("Saint detected Linux", text)
        self.assertNotIn("faster to first token", text)


class TestDescribeOsExplanation(unittest.TestCase):
    """Per-feature OS explanations for the snapshot describe report."""

    def test_linux(self):
        text = prefix_snapshot.os_explanation("linux")
        self.assertIn("Saint detected Linux", text)

    def test_windows_and_macos_mention_only_as_untested_platforms(self):
        for platform in ("windows", "macos"):
            text = prefix_snapshot.os_explanation(platform)
            self.assertIn("Saint detected", text)

    def test_unknown_platform_gets_unknown_phrase(self):
        text = prefix_snapshot.os_explanation("plan9")
        self.assertIn(prefix_snapshot.oslayer.UNKNOWN_PHRASE, text)


class TestRestoreProof(unittest.TestCase):
    """Tests for the read-only restore-proof token comparison."""

    def test_matching_tokens_prove_restored_output(self):
        result = prefix_snapshot.compare_restore_tokens(
            [11, 22, 33], [11, 22, 33],
            sensor=prefix_snapshot.oslayer.detect(
                platform_system="Linux", machine="x86_64", env={},
                which=lambda n: None, read_text=lambda p: None))
        self.assertTrue(result["report_only"])
        self.assertTrue(result["matched"])
        self.assertEqual(result["compared_tokens"], 3)
        self.assertIsNone(result["first_diff_index"])
        self.assertIsNone(result["original_token"])
        self.assertIsNone(result["restored_token"])
        self.assertEqual(result["recurrent_state"], "unknown")
        self.assertFalse(result["recurrent_state_confirmed_from_bytes"])
        self.assertFalse(result["speedup_claimed"])
        text = prefix_snapshot.render_restore_proof_text(result)
        self.assertIn("The restored output matched the original run for those tokens", text)
        self.assertIn("proof path", text)
        self.assertIn("File bytes alone still cannot confirm recurrent Gated-DeltaNet state", text)
        self.assertIn("proves: the restored output, not that the bytes were inspected for recurrent state", text)
        self.assertIn("Saint detected Linux.", text)

    def test_mismatch_reports_first_index_and_both_ids(self):
        result = prefix_snapshot.compare_restore_tokens(
            [10, 20, 30, 40], [10, 20, 99, 40],
            sensor=prefix_snapshot.oslayer.detect(
                platform_system="Linux", machine="x86_64", env={},
                which=lambda n: None, read_text=lambda p: None))
        self.assertFalse(result["matched"])
        self.assertEqual(result["first_diff_index"], 2)
        self.assertEqual(result["original_token"], 30)
        self.assertEqual(result["restored_token"], 99)
        text = prefix_snapshot.render_restore_proof_text(result)
        self.assertIn("First differing index: 2 (original token id: 30, restored token id: 99)", text)
        self.assertNotIn("The restored output matched the original run for those tokens", text)
        self.assertIn("not established", text)
        self.assertIn("proof path", text)
        self.assertIn("file bytes alone", text)

    def test_length_mismatch_reports_end_of_run(self):
        result = prefix_snapshot.compare_restore_tokens([1, 2, 3], [1, 2],
                                                        sensor={"os": "linux"})
        self.assertFalse(result["matched"])
        self.assertEqual(result["first_diff_index"], 2)
        self.assertEqual(result["original_token"], 3)
        self.assertIsNone(result["restored_token"])
        text = prefix_snapshot.render_restore_proof_text(result)
        self.assertIn("First differing index: 2 (original token id: 3, restored token id: none", text)

    def test_parse_token_ids(self):
        self.assertEqual(prefix_snapshot.parse_token_ids("10, 20,30\n40"), [10, 20, 30, 40])
        for bad in ("", "  ", "-1", "abc", "1,,2x"):
            with self.assertRaises(ValueError):
                prefix_snapshot.parse_token_ids(bad)

    def test_empty_or_invalid_sequences_raise(self):
        for orig, rest in (([], [1]), ([1], []), ([True], [1]), ([-1], [1]), ([1.5], [1])):
            with self.assertRaises(ValueError):
                prefix_snapshot.compare_restore_tokens(orig, rest, sensor={"os": "linux"})

    def test_no_em_or_en_dashes(self):
        for orig, rest in (([1, 2], [1, 2]), ([1, 2], [1, 9])):
            result = prefix_snapshot.compare_restore_tokens(orig, rest, sensor={"os": "linux"})
            text = prefix_snapshot.render_restore_proof_text(result)
            self.assertNotIn("\u2014", text)
            self.assertNotIn("\u2013", text)


if __name__ == "__main__":
    unittest.main()


class SnapshotDescribeUnknownOsCliTests(unittest.TestCase):
    def test_describe_unknown_os_prints_phrase(self):
        import contextlib
        import io
        from unittest import mock
        from saint_observer import cli, oslayer
        sensor = oslayer.detect(
            platform_system="UnknownOS", machine="x86_64", env={},
            which=lambda n: None, read_text=lambda p: None)
        with mock.patch.object(oslayer, "detect", lambda **k: sensor):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                status = cli.main(["snapshot", "describe", "--file", "/nonexistent"])
        self.assertEqual(status, 1)
        self.assertIn(
            "Saint could not confirm support on this machine, so it will not recommend this.",
            output.getvalue())

    def test_describe_windows_os_names_windows(self):
        import contextlib
        import io
        from unittest import mock
        from saint_observer import cli, oslayer
        sensor = oslayer.detect(
            platform_system="Windows", machine="AMD64", env={},
            which=lambda n: None, read_text=lambda p: None)
        with mock.patch.object(oslayer, "detect", lambda **k: sensor):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                status = cli.main(["snapshot", "describe", "--file", "/nonexistent"])
        self.assertIn("Windows uses drive-letter paths", output.getvalue())
