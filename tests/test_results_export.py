"""Tests for the opt-in results export (results_export.py, item 34).

Covers redact_text, sanitize_flags, leak_check, build_bundle, to_json,
to_markdown, write_new_file, and a source-scan safety check.
"""
import os
import sys
import json
import tempfile
import unittest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
from saint_observer import results_export as rx


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_measurement(**overrides):
    """Return a realistic measurement dict, with optional overrides."""
    base = {
        "hardware": {
            "gpu": "NVIDIA RTX 4090",
            "vram_mib": 24576,
            "cpu_model": "AMD Ryzen 9 7950X",
            "cpu_threads": 32,
            "ram_gib": 64,
            "os_family": "linux",
        },
        "engine": {
            "name": "llama.cpp",
            "version": "b3200",
            "commit": "abc1234",
        },
        "model": {
            "file_name": "/home/jin/models/llama-3-8b-q4_k_m.gguf",
            "quant": "Q4_K_M",
            "sha256": "a" * 64,
        },
        "flags": [
            "-m", "/home/jin/models/llama-3-8b-q4_k_m.gguf",
            "--host", "10.0.0.5",
            "--api-key", "sk-secretkey1234567890abcdef",
            "-c", "8192",
        ],
        "results": [
            {
                "name": "prompt-eval",
                "prompt_tokens": 128,
                "prompt_tps": 542.3,
                "decode_tps": 112.7,
                "output_md5": "d" * 32,
                "deterministic": True,
            },
        ],
        "identical_to_reference": True,
        "output_changing": False,
        "notes": "Test run on a quiet machine.",
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# redact_text
# ---------------------------------------------------------------------------

class TestRedactText(unittest.TestCase):

    def test_home_path(self):
        text, n = rx.redact_text("loaded /home/jin/models/x.gguf ok")
        self.assertIn("<path>", text)
        self.assertNotIn("/home/jin", text)
        self.assertGreaterEqual(n, 1)

    def test_macos_users_path(self):
        text, n = rx.redact_text("file at /Users/bob/x")
        self.assertIn("<path>", text)
        self.assertNotIn("/Users/bob", text)
        self.assertGreaterEqual(n, 1)

    def test_windows_users_path(self):
        text, n = rx.redact_text("model at C:\\Users\\bob\\x")
        self.assertIn("<path>", text)
        self.assertNotIn("bob", text)
        self.assertGreaterEqual(n, 1)

    def test_private_strings_case_insensitive(self):
        text, n = rx.redact_text("user is MySecretName here", private=["mysecretname"])
        self.assertIn("<redacted>", text)
        self.assertNotIn("MySecretName", text)
        self.assertGreaterEqual(n, 1)

    def test_private_empty_string_ignored(self):
        text, n = rx.redact_text("hello world", private=[""])
        self.assertEqual(text, "hello world")
        self.assertEqual(n, 0)

    def test_ipv4_public_redacted(self):
        text, n = rx.redact_text("server at 10.0.0.5:8080")
        self.assertIn("<ip>", text)
        self.assertNotIn("10.0.0.5", text)
        self.assertGreaterEqual(n, 1)

    def test_ipv4_loopback_kept(self):
        text, n = rx.redact_text("bound to 127.0.0.1")
        self.assertIn("127.0.0.1", text)

    def test_mac_address_redacted(self):
        text, n = rx.redact_text("iface 00:11:22:33:44:55 down")
        self.assertIn("<mac>", text)
        self.assertNotIn("00:11:22:33:44:55", text)
        self.assertGreaterEqual(n, 1)

    def test_bearer_token_redacted(self):
        text, n = rx.redact_text("Authorization: Bearer sk_live_abc123")
        self.assertIn("Bearer <secret>", text)
        self.assertNotIn("sk_live_abc123", text)
        self.assertGreaterEqual(n, 1)

    def test_email_redacted(self):
        text, n = rx.redact_text("contact alice@example.com for info")
        self.assertIn("<email>", text)
        self.assertNotIn("alice@example.com", text)
        self.assertGreaterEqual(n, 1)

    def test_hostname_local_redacted(self):
        text, n = rx.redact_text("host is box.local on the network")
        self.assertIn("<host>", text)
        self.assertNotIn("box.local", text)
        self.assertGreaterEqual(n, 1)

    def test_long_non_hex_secret_redacted(self):
        secret = "sk-" + "A" * 40
        text, n = rx.redact_text(f"key={secret}")
        self.assertIn("<secret>", text)
        self.assertNotIn(secret, text)
        self.assertGreaterEqual(n, 1)

    def test_hex32_checksum_kept(self):
        h = "a" * 32
        text, n = rx.redact_text(f"md5={h}")
        self.assertIn(h, text)

    def test_hex64_checksum_kept(self):
        h = "b" * 64
        text, n = rx.redact_text(f"sha256={h}")
        self.assertIn(h, text)

    def test_return_count(self):
        text, n = rx.redact_text("/home/alice and /Users/bob")
        self.assertIsInstance(n, int)
        self.assertGreaterEqual(n, 2)


# ---------------------------------------------------------------------------
# sanitize_flags
# ---------------------------------------------------------------------------

class TestSanitizeFlags(unittest.TestCase):

    def test_basic_flags(self):
        flags = ["-m", "/home/jin/m.gguf", "--api-key", "abc",
                 "--host", "10.0.0.5", "-c", "8192"]
        result, n = rx.sanitize_flags(flags)
        self.assertIsInstance(result, list)
        # Flags themselves are kept
        self.assertIn("-m", result)
        self.assertIn("--api-key", result)
        self.assertIn("--host", result)
        self.assertIn("-c", result)
        self.assertIn("8192", result)
        # Values are replaced
        self.assertEqual(result[1], "<redacted>")  # the model path value is fully hidden
        self.assertIn("<redacted>", result)
        self.assertIn("<host>", result)
        # Original secrets gone
        self.assertNotIn("/home/jin/m.gguf", result)
        self.assertNotIn("abc", result)
        self.assertNotIn("10.0.0.5", result)
        self.assertGreaterEqual(n, 3)

    def test_non_numeric_value_kept(self):
        flags = ["-c", "8192"]
        result, n = rx.sanitize_flags(flags)
        self.assertIn("8192", result)

    def test_empty_list(self):
        result, n = rx.sanitize_flags([])
        self.assertEqual(result, [])
        self.assertEqual(n, 0)


# ---------------------------------------------------------------------------
# leak_check
# ---------------------------------------------------------------------------

class TestLeakCheck(unittest.TestCase):

    def test_clean_object(self):
        obj = {"gpu": "RTX 4090", "ip": "127.0.0.1"}
        problems = rx.leak_check(obj)
        self.assertEqual(problems, [])

    def test_dirty_object(self):
        obj = {"path": "/home/jin/secret", "ip": "192.168.1.1"}
        problems = rx.leak_check(obj)
        self.assertGreater(len(problems), 0)

    def test_private_string_detected(self):
        obj = {"note": "contact Alice at work"}
        problems = rx.leak_check(obj, private=["alice"])
        self.assertTrue(any("alice" in p.lower() for p in problems))


# ---------------------------------------------------------------------------
# build_bundle
# ---------------------------------------------------------------------------

class TestBuildBundle(unittest.TestCase):

    def test_schema_version_and_kind(self):
        bundle = rx.build_bundle(_make_measurement())
        self.assertEqual(bundle["schema_version"], 1)
        self.assertEqual(bundle["kind"], "saint-results-bundle")

    def test_allowlist_drops_unknown_keys(self):
        m = _make_measurement()
        m["secret_field"] = "should be gone"
        m["another_unknown"] = 42
        bundle = rx.build_bundle(m)
        self.assertNotIn("secret_field", bundle)
        self.assertNotIn("another_unknown", bundle)
        self.assertIn("secret_field", bundle["privacy"]["dropped_keys"])
        self.assertIn("another_unknown", bundle["privacy"]["dropped_keys"])
        # dropped_keys is sorted
        self.assertEqual(
            bundle["privacy"]["dropped_keys"],
            sorted(bundle["privacy"]["dropped_keys"]),
        )

    def test_privacy_opt_in_and_auto_upload(self):
        bundle = rx.build_bundle(_make_measurement())
        self.assertTrue(bundle["privacy"]["opt_in"])
        self.assertFalse(bundle["privacy"]["auto_upload"])

    def test_model_file_name_basename_only(self):
        bundle = rx.build_bundle(_make_measurement())
        self.assertEqual(bundle["model"]["file_name"], "llama-3-8b-q4_k_m.gguf")

    def test_all_deterministic_true(self):
        bundle = rx.build_bundle(_make_measurement())
        self.assertTrue(bundle["determinism"]["all_deterministic"])

    def test_all_deterministic_false_when_one_false(self):
        m = _make_measurement()
        m["results"] = [
            {"name": "a", "prompt_tps": 100, "decode_tps": 50,
             "output_md5": "a" * 32, "deterministic": True},
            {"name": "b", "prompt_tps": 100, "decode_tps": 50,
             "output_md5": "b" * 32, "deterministic": False},
        ]
        bundle = rx.build_bundle(m)
        self.assertFalse(bundle["determinism"]["all_deterministic"])

    def test_all_deterministic_false_when_no_results(self):
        m = _make_measurement()
        m["results"] = []
        bundle = rx.build_bundle(m)
        self.assertFalse(bundle["determinism"]["all_deterministic"])

    def test_identical_to_reference_passes_through_true(self):
        bundle = rx.build_bundle(_make_measurement(identical_to_reference=True))
        self.assertTrue(bundle["determinism"]["identical_to_reference"])

    def test_identical_to_reference_passes_through_false(self):
        bundle = rx.build_bundle(_make_measurement(identical_to_reference=False))
        self.assertFalse(bundle["determinism"]["identical_to_reference"])

    def test_identical_to_reference_passes_through_none(self):
        bundle = rx.build_bundle(_make_measurement(identical_to_reference=None))
        self.assertIsNone(bundle["determinism"]["identical_to_reference"])

    def test_bad_hex_becomes_none(self):
        m = _make_measurement()
        m["model"]["sha256"] = "not-hex-at-all"
        bundle = rx.build_bundle(m)
        self.assertIsNone(bundle["model"]["sha256"])

    def test_negative_number_raises(self):
        m = _make_measurement()
        m["results"] = [{"name": "x", "prompt_tps": -1, "decode_tps": 10,
                         "output_md5": "a" * 32, "deterministic": True}]
        with self.assertRaises(ValueError):
            rx.build_bundle(m)

    def test_nan_number_raises(self):
        m = _make_measurement()
        m["results"] = [{"name": "x", "prompt_tps": float("nan"),
                         "decode_tps": 10, "output_md5": "a" * 32,
                         "deterministic": True}]
        with self.assertRaises(ValueError):
            rx.build_bundle(m)

    def test_inf_number_raises(self):
        m = _make_measurement()
        m["results"] = [{"name": "x", "prompt_tps": float("inf"),
                         "decode_tps": 10, "output_md5": "a" * 32,
                         "deterministic": True}]
        with self.assertRaises(ValueError):
            rx.build_bundle(m)

    def test_bool_number_raises(self):
        m = _make_measurement()
        m["results"] = [{"name": "x", "prompt_tps": True,
                         "decode_tps": 10, "output_md5": "a" * 32,
                         "deterministic": True}]
        with self.assertRaises(ValueError):
            rx.build_bundle(m)

    def test_notes_truncated_to_300(self):
        m = _make_measurement()
        m["notes"] = "x" * 500
        bundle = rx.build_bundle(m)
        self.assertLessEqual(len(bundle["notes"]), 300)

    def test_notes_redacted(self):
        m = _make_measurement()
        m["notes"] = "contact alice@example.com"
        bundle = rx.build_bundle(m)
        self.assertNotIn("alice@example.com", bundle["notes"])

    def test_missing_sections_become_empty(self):
        bundle = rx.build_bundle({})
        self.assertIsInstance(bundle["hardware"], dict)
        self.assertEqual(bundle["hardware"], {})
        self.assertIsInstance(bundle["engine"], dict)
        self.assertEqual(bundle["engine"], {})
        self.assertIsInstance(bundle["flags"], list)
        self.assertEqual(bundle["flags"], [])
        self.assertIsInstance(bundle["results"], list)
        self.assertEqual(bundle["results"], [])
        self.assertEqual(bundle["notes"], "")

    def test_input_not_mutated(self):
        m = _make_measurement()
        import copy
        snapshot = copy.deepcopy(m)
        rx.build_bundle(m)
        self.assertEqual(m, snapshot)

    def test_private_hostname_in_flags_redacted_and_passes_leak_check(self):
        m = _make_measurement()
        m["flags"] = ["--host", "myserver.local", "-c", "4096"]
        bundle = rx.build_bundle(m, private=["myserver"])
        problems = rx.leak_check(bundle, private=["myserver"])
        self.assertEqual(problems, [])
        # The hostname should not appear in flags
        flag_text = " ".join(bundle["flags"])
        self.assertNotIn("myserver.local", flag_text)

    def test_lay_has_exactly_what_pros_cons_who(self):
        bundle = rx.build_bundle(_make_measurement())
        lay = bundle["lay"]
        self.assertEqual(set(lay.keys()), {"what", "pros", "cons", "who"})
        for key in ("what", "pros", "cons", "who"):
            self.assertIsInstance(lay[key], str)
            self.assertGreater(len(lay[key]), 0)

    def test_lay_cons_mentions_hardware(self):
        bundle = rx.build_bundle(_make_measurement())
        self.assertIn("hardware", bundle["lay"]["cons"].lower())


# ---------------------------------------------------------------------------
# to_json
# ---------------------------------------------------------------------------

class TestToJson(unittest.TestCase):

    def test_sorted_keys_and_trailing_newline(self):
        bundle = rx.build_bundle(_make_measurement())
        text = rx.to_json(bundle)
        self.assertTrue(text.endswith("\n"))
        # Verify sorted keys by checking that the JSON parses and keys are sorted
        parsed = json.loads(text)
        keys = list(parsed.keys())
        self.assertEqual(keys, sorted(keys))

    def test_round_trips(self):
        bundle = rx.build_bundle(_make_measurement())
        text = rx.to_json(bundle)
        parsed = json.loads(text)
        self.assertEqual(parsed["schema_version"], 1)
        self.assertEqual(parsed["kind"], "saint-results-bundle")


# ---------------------------------------------------------------------------
# to_markdown
# ---------------------------------------------------------------------------

class TestToMarkdown(unittest.TestCase):

    def test_contains_title(self):
        bundle = rx.build_bundle(_make_measurement())
        md = rx.to_markdown(bundle)
        self.assertIn("# Saint Benchmark Results", md)

    def test_contains_results_table_row(self):
        bundle = rx.build_bundle(_make_measurement())
        md = rx.to_markdown(bundle)
        # Should have a pipe-delimited table row with the result name
        self.assertIn("prompt-eval", md)
        self.assertIn("|", md)

    def test_contains_upload_disclaimer(self):
        bundle = rx.build_bundle(_make_measurement())
        md = rx.to_markdown(bundle)
        self.assertIn("Nothing was uploaded. You choose whether to share this file.", md)

    def test_contains_lay_bullets(self):
        bundle = rx.build_bundle(_make_measurement())
        md = rx.to_markdown(bundle)
        self.assertIn("**What**", md)
        self.assertIn("**Pros**", md)
        self.assertIn("**Cons**", md)
        self.assertIn("**Who**", md)


# ---------------------------------------------------------------------------
# write_new_file
# ---------------------------------------------------------------------------

class TestWriteNewFile(unittest.TestCase):

    def test_creates_new_file(self):
        tmpdir = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
        path = os.path.join(tmpdir, "output.json")
        result = rx.write_new_file(path, '{"ok": true}\n')
        self.assertEqual(result, path)
        with open(path, "r") as f:
            self.assertEqual(f.read(), '{"ok": true}\n')

    def test_refuses_to_overwrite(self):
        tmpdir = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
        path = os.path.join(tmpdir, "existing.txt")
        with open(path, "w") as f:
            f.write("original content")
        with self.assertRaises(ValueError):
            rx.write_new_file(path, "new content")
        # Existing bytes unchanged
        with open(path, "r") as f:
            self.assertEqual(f.read(), "original content")

    def test_missing_directory_raises(self):
        tmpdir = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
        path = os.path.join(tmpdir, "no_such_subdir", "file.txt")
        with self.assertRaises((FileNotFoundError, ValueError)):
            rx.write_new_file(path, "data")


# ---------------------------------------------------------------------------
# Source scan safety check
# ---------------------------------------------------------------------------

class TestSourceScan(unittest.TestCase):

    def test_no_forbidden_strings(self):
        src_path = os.path.join(SRC, "saint_observer", "results_export.py")
        with open(src_path, "r", encoding="ascii") as f:
            source = f.read()
        forbidden = [
            "subprocess", "os.system", "urllib", "socket",
            "requests", "http", "os.remove", "unlink",
            "rmtree", "rmdir", ".remove(",
        ]
        for token in forbidden:
            self.assertNotIn(token, source, f"Found forbidden token: {token!r}")

    def test_is_ascii(self):
        src_path = os.path.join(SRC, "saint_observer", "results_export.py")
        with open(src_path, "rb") as f:
            raw = f.read()
        raw.decode("ascii")  # raises if non-ASCII

    def test_no_em_or_en_dash(self):
        src_path = os.path.join(SRC, "saint_observer", "results_export.py")
        with open(src_path, "r", encoding="ascii") as f:
            source = f.read()
        self.assertNotIn("\u2014", source)  # em dash
        self.assertNotIn("\u2013", source)  # en dash


if __name__ == "__main__":
    unittest.main()
