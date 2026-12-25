"""Per-feature OS explanations on the non-interactive commands that lacked them:
reasoning-guard, route, bandwidth-pool, cold-experts, profile-slow, time-to-answer
and cliff-replay, plus snapshot describe which already carries one.

Each command is run through cli.main on simulated Linux, Windows, macOS and
unknown sensors (oslayer.detect is patched; snapshot describe reads
osport.platform_name, so sys.platform is patched there). Text output must name
the detected OS and the Linux, Windows and macOS differences; an unknown sensor
must print the exact unknown sentence and must not recommend the feature.
--json stays machine readable: existing keys are kept and an os field is added.
No real GPU, model or network is touched; fixtures live in uniquely named
scratch directories under TMPDIR and are left in place.
"""
import contextlib
import io
import json
import os
import struct
import sys
import tempfile
import unittest
from unittest import mock

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import cli, gguf_bytes as gb, oslayer
from saint_observer import profile_store

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE

DETECTED = {
    "linux": "Saint detected Linux.",
    "windows": "Saint detected Windows.",
    "macos": "Saint detected macOS on Apple Silicon.",
}


def simulate(os_name, arch="x86_64"):
    platform_system = {"linux": "Linux", "windows": "Windows",
                       "macos": "Darwin", "unknown": "Plan9"}[os_name]
    return oslayer.detect(platform_system=platform_system, machine=arch, env={},
                          which=lambda n: None, run=lambda a: None,
                          read_text=lambda p: None)


SENSORS = {
    "linux": simulate("linux"),
    "windows": simulate("windows"),
    "macos": simulate("macos", arch="arm64"),
    "unknown": simulate("unknown"),
}

SYSPLAT = {"linux": "linux", "windows": "win32", "macos": "darwin", "unknown": "haiku"}


def kept_dir():
    return tempfile.mkdtemp(prefix="saint-cli-os-notes-", dir=os.environ.get("TMPDIR"))


def run_cli(argv, sensor):
    out, err = io.StringIO(), io.StringIO()
    with mock.patch.object(oslayer, "detect", return_value=sensor), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli.main(argv)
    return rc, out.getvalue(), err.getvalue()


def assert_os_notes(tc, text, os_name, labels=("Linux", "Windows", "macOS")):
    tc.assertNotIn("\u2014", text)
    tc.assertNotIn("\u2013", text)
    if os_name == "unknown":
        tc.assertIn(UNKNOWN_PHRASE, text)
        tc.assertIn("will not recommend", text)
    else:
        tc.assertIn(DETECTED[os_name], text)
        for label in labels:
            tc.assertIn(label, text)


def write_cliff_log(path):
    with open(path, "x", encoding="utf-8") as f:
        f.write(json.dumps({"ts": 0, "zram_used_bytes": 1e9,
                            "page_cache_bytes": 8e9}) + "\n")
        f.write(json.dumps({"ts": 10, "zram_used_bytes": 3e9,
                            "page_cache_bytes": 7e9}) + "\n")
    return path


def write_response(path):
    with open(path, "x", encoding="utf-8") as f:
        json.dump({"content": "Answer.", "timings": {"prompt_ms": 400,
                   "predicted_ms": 2000, "predicted_n": 100}}, f)
    return path


def write_string(f, text):
    b = text.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def write_value(f, vt, value):
    fmt = gb.GGUF_VALUE_FMT.get(vt)
    if fmt is not None:
        f.write(struct.pack("<" + fmt, value))
        return
    if vt == 8:
        write_string(f, value)
        return
    raise ValueError("unsupported scalar type %d" % vt)


def write_gguf(path, alignment=4096):
    """A tiny synthetic GGUF v3 MoE file, created with mode xb and never removed."""
    tensors = [("blk.0.ffn_gate_exps.weight", [1024, 4, 4], 0),
               ("blk.0.ffn_up_exps.weight", [1024, 4, 4], 0),
               ("blk.1.ffn_gate_exps.weight", [1024, 4, 4], 0)]
    metadata = {"general.architecture": (8, "qwen3moe"),
                "qwen3moe.block_count": (4, 2),
                "qwen3moe.expert_count": (4, 4),
                "qwen3moe.expert_used_count": (4, 2),
                "general.alignment": (4, alignment)}
    with open(path, "xb") as f:
        f.write(gb.GGUF_MAGIC)
        f.write(struct.pack("<I", 3))
        f.write(struct.pack("<Q", len(tensors)))
        f.write(struct.pack("<Q", len(metadata)))
        for key, (vt, val) in metadata.items():
            write_string(f, key)
            f.write(struct.pack("<I", vt))
            write_value(f, vt, val)
        offset = 0
        sizes = []
        for name, dims, ggml_type in tensors:
            block_size, bytes_per_block = gb.GGML_BLOCK[ggml_type]
            n_el = 1
            for d in dims:
                n_el *= d
            size = ((n_el + block_size - 1) // block_size) * bytes_per_block
            sizes.append(size)
            write_string(f, name)
            f.write(struct.pack("<I", len(dims)))
            for d in dims:
                f.write(struct.pack("<Q", d))
            f.write(struct.pack("<I", ggml_type))
            f.write(struct.pack("<Q", offset))
            offset += size
        header_end = f.tell()
        f.write(b"\0" * ((alignment - header_end % alignment) % alignment))
        f.write(b"\0" * offset)
    return path


class ReasoningGuardOsNotesTests(unittest.TestCase):
    def test_text_output_explains_os_on_every_sensor(self):
        for name, sensor in SENSORS.items():
            rc, out, err = run_cli(["reasoning-guard", "--n-ctx", "8192",
                                    "--prompt-tokens", "100"], sensor)
            self.assertEqual(rc, 0, err)
            assert_os_notes(self, out, name)

    def test_json_keeps_keys_and_adds_os(self):
        rc, out, _ = run_cli(["reasoning-guard", "--n-ctx", "8192",
                              "--prompt-tokens", "100", "--json"], SENSORS["linux"])
        self.assertEqual(rc, 0)
        d = json.loads(out)
        self.assertIn("level", d)
        self.assertIn("remaining", d)
        self.assertIn("message", d)
        self.assertEqual(d["os"], "linux")
        self.assertIn("Saint detected Linux.", d["os_explanation"])


class RouteOsNotesTests(unittest.TestCase):
    def test_text_output_explains_os_on_every_sensor(self):
        for name, sensor in SENSORS.items():
            rc, out, err = run_cli(["route", "--workload", "prose"], sensor)
            self.assertEqual(rc, 0, err)
            self.assertIn("backend: short-draft", out)
            assert_os_notes(self, out, name)

    def test_json_keeps_keys_and_adds_os(self):
        rc, out, _ = run_cli(["route", "--workload", "prose", "--json"],
                             SENSORS["windows"])
        self.assertEqual(rc, 0)
        d = json.loads(out)
        self.assertEqual(d["backend"], "short-draft")
        self.assertFalse(d["fallback"])
        self.assertEqual(d["os"], "windows")
        self.assertIn("Saint detected Windows.", d["os_explanation"])


class BandwidthPoolOsNotesTests(unittest.TestCase):
    def test_text_output_explains_os_on_every_sensor(self):
        for name, sensor in SENSORS.items():
            rc, out, err = run_cli(["bandwidth-pool", "--no-silicon"], sensor)
            self.assertEqual(rc, 0, err)
            assert_os_notes(self, out, name, labels=("Linux:", "Windows:", "macOS:"))
            if name == "unknown":
                self.assertIn("Optane and NUMA placement", out)
                self.assertIn("Idle hardware probe", out)

    def test_json_keeps_keys_and_adds_os(self):
        rc, out, _ = run_cli(["bandwidth-pool", "--no-silicon", "--json"],
                             SENSORS["linux"])
        self.assertEqual(rc, 0)
        d = json.loads(out)
        for key in ("links", "bounds", "split", "simd", "lay"):
            self.assertIn(key, d)
        self.assertEqual(d["os"], "linux")
        self.assertTrue(any("Saint detected Linux." in line for line in d["os_notes"]))


class ColdExpertsOsNotesTests(unittest.TestCase):
    def test_text_output_explains_os_on_every_sensor(self):
        model = write_gguf(os.path.join(kept_dir(), "moe.gguf"))
        for name, sensor in SENSORS.items():
            rc, out, err = run_cli(["cold-experts", "--model", model], sensor)
            self.assertEqual(rc, 0, err)
            assert_os_notes(self, out, name, labels=("Linux:", "Windows:", "macOS:"))
            self.assertIn("Direct I/O", out)

    def test_json_keeps_keys_and_adds_os(self):
        model = write_gguf(os.path.join(kept_dir(), "moe-json.gguf"))
        rc, out, _ = run_cli(["cold-experts", "--model", model, "--json"],
                             SENSORS["macos"])
        self.assertEqual(rc, 0)
        d = json.loads(out)
        for key in ("model_path", "cache", "alignment", "pinning_hints"):
            self.assertIn(key, d)
        self.assertEqual(d["os"], "macos")
        self.assertTrue(any("Apple Silicon" in line or "macOS" in line
                            for line in d["os_notes"]))


class ProfileSlowOsNotesTests(unittest.TestCase):
    def test_text_output_explains_os_on_every_sensor(self):
        for name, sensor in SENSORS.items():
            rc, out, err = run_cli(["profile-slow"], sensor)
            self.assertEqual(rc, 0, err)
            assert_os_notes(self, out, name)

    def test_json_keeps_keys_and_adds_os(self):
        rc, out, _ = run_cli(["profile-slow", "--json"], SENSORS["linux"])
        self.assertEqual(rc, 0)
        d = json.loads(out)
        for key in ("nvfp4_moe_decode", "speculative_path"):
            self.assertIn(key, d)
        self.assertEqual(d["os"], "linux")


class ProfileStoreOsNotesTests(unittest.TestCase):
    def setUp(self):
        self.root = kept_dir()
        print("PERSISTENT_PROFILE_STORE_TEST_TEMP_PATH=%s" % self.root,
              file=sys.stderr, flush=True)
        self.path = os.path.join(self.root, "profiles.jsonl")
        key = profile_store.make_key(
            {"gpu_name": "test GPU", "vram_mb": 8192},
            {"id": "test-model"}, {"name": "test-engine"}, "prose")
        self.entry = profile_store.build_entry(
            key, {"n_gpu_layers": 1}, 10.0, 2.0, 1, "quick", True,
            timestamp=1.0)
        with open(self.path, "x", encoding="utf-8") as store_file:
            store_file.write(json.dumps(self.entry) + "\n")

    def test_unrecognized_os_name_is_treated_as_unknown(self):
        from saint_observer import profile_store_cli
        text = profile_store_cli.os_explanation("Plan9")
        self.assertIn(UNKNOWN_PHRASE, text)
        self.assertIn("OS detected: unknown.", text)
        for label in ("Linux:", "Windows:", "macOS:"):
            self.assertIn(label, text)

    def test_lists_caller_data_and_keeps_store_unchanged_on_every_os(self):
        with open(self.path, "rb") as store_file:
            before = store_file.read()
        for name, sensor in SENSORS.items():
            with self.subTest(os=name):
                rc, out, err = run_cli(
                    ["profile-store", "--store", self.path,
                     "--key", self.entry["key"]["hash"]], sensor)
                self.assertEqual(rc, 0, err)
                self.assertIn(json.dumps(self.entry, sort_keys=True), out)
                self.assertIn(self.entry["key"]["hash"], out)
                self.assertIn('"borrowed": false', out)
                if name == "macos":
                    self.assertIn("Saint detected macOS.", out)
                    for label in ("Linux", "Windows", "macOS"):
                        self.assertIn(label, out)
                else:
                    assert_os_notes(self, out, name)
        with open(self.path, "rb") as store_file:
            self.assertEqual(store_file.read(), before)

    def test_missing_store_is_usage_error_with_os_notes(self):
        for name, sensor in SENSORS.items():
            with self.subTest(os=name):
                rc, out, err = run_cli(["profile-store"], sensor)
                self.assertEqual(rc, 2)
                self.assertIn("--store PATH", err)
                if name == "macos":
                    self.assertIn("Saint detected macOS.", err)
                    for label in ("Linux", "Windows", "macOS"):
                        self.assertIn(label, err)
                else:
                    assert_os_notes(self, err, name)

    def test_parser_usage_error_includes_feature_notes(self):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(oslayer, "detect", return_value=SENSORS["unknown"]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                self.assertRaises(SystemExit) as cm:
            cli.main(["profile-store", "--store", self.path, "--unknown"])
        self.assertEqual(cm.exception.code, 2)
        assert_os_notes(self, err.getvalue(), "unknown")

    def test_borrowed_winner_is_rendered_without_dropping_metadata(self):
        borrowed = dict(self.entry, borrowed=True, borrowed_from="nearby-key")
        with mock.patch.object(profile_store.ProfileStore, "best",
                               return_value=borrowed):
            rc, out, err = run_cli(
                ["profile-store", "--store", self.path,
                 "--key", "requested-key"], SENSORS["linux"])
        self.assertEqual(rc, 0, err)
        self.assertIn('"borrowed": true', out)
        self.assertIn('"borrowed_from": "nearby-key"', out)


class TimeToAnswerOsNotesTests(unittest.TestCase):
    def test_text_output_explains_os_on_every_sensor(self):
        resp = write_response(os.path.join(kept_dir(), "resp.json"))
        for name, sensor in SENSORS.items():
            rc, out, err = run_cli(["time-to-answer", resp], sensor)
            self.assertEqual(rc, 0, err)
            assert_os_notes(self, out, name)

    def test_json_keeps_keys_and_adds_os(self):
        resp = write_response(os.path.join(kept_dir(), "resp-json.json"))
        rc, out, _ = run_cli(["time-to-answer", resp, "--json"], SENSORS["linux"])
        self.assertEqual(rc, 0)
        d = json.loads(out)
        self.assertIn("responses", d)
        self.assertEqual(d["errors"], [])
        self.assertEqual(d["os"], "linux")


class CliffReplayOsNotesTests(unittest.TestCase):
    def test_text_output_explains_os_on_every_sensor(self):
        log = write_cliff_log(os.path.join(kept_dir(), "cliff.jsonl"))
        for name, sensor in SENSORS.items():
            rc, out, err = run_cli(["cliff-replay", log], sensor)
            self.assertEqual(rc, 0, err)
            assert_os_notes(self, out, name, labels=("Linux:", "Windows:", "macOS:"))
            self.assertIn("Compressed swap (zram)", out)
            self.assertIn("works the same on Linux, Windows and macOS", out)

    def test_json_keeps_keys_and_adds_os(self):
        log = write_cliff_log(os.path.join(kept_dir(), "cliff-json.jsonl"))
        rc, out, _ = run_cli(["cliff-replay", log, "--json"], SENSORS["linux"])
        self.assertEqual(rc, 0)
        d = json.loads(out)
        for key in ("episodes", "early", "late", "missed", "false_alarms",
                    "kept", "reasons"):
            self.assertIn(key, d)
        self.assertEqual(d["os"], "linux")
        self.assertTrue(any("Saint detected Linux." in line for line in d["os_notes"]))


class SnapshotDescribeOsNotesTests(unittest.TestCase):
    def _snapshot(self, root):
        from saint_observer import prefix_snapshot as ps
        path = os.path.join(root, "snap.bin")
        with open(path, "xb") as f:
            f.write(struct.pack("<III", ps.SEQ_STATE_MAGIC, 4, 1))
            f.write(b"\x00" * 8)
        return path

    def test_describe_explains_os_on_every_platform(self):
        for name, sysplat in SYSPLAT.items():
            path = self._snapshot(kept_dir())
            out, err = io.StringIO(), io.StringIO()
            with mock.patch("sys.platform", sysplat), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = cli.main(["snapshot", "describe", "--file", path])
            self.assertEqual(rc, 0, err.getvalue())
            text = out.getvalue()
            self.assertNotIn("\u2014", text)
            self.assertNotIn("\u2013", text)
            if name == "unknown":
                self.assertIn(UNKNOWN_PHRASE, text)
            else:
                describe_detected = {"linux": "Saint detected Linux.",
                                     "windows": "Saint detected Windows.",
                                     "macos": "Saint detected macOS."}
                self.assertIn(describe_detected[name], text)
                for label in ("Linux", "Windows", "macOS"):
                    self.assertIn(label, text)


if __name__ == "__main__":
    unittest.main()
