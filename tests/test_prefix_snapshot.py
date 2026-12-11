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


if __name__ == "__main__":
    unittest.main()
