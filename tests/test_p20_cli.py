"""CLI wiring tests for the P20 subcommands. Deletes nothing."""
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout

from saint_observer import cli


def _run(argv):
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = cli.main(argv)
    return code, buf.getvalue()


class TestP20Cli(unittest.TestCase):
    def test_snapshot_speedup(self):
        code, out = _run(["snapshot", "speedup", "--cold-ms", "6000", "--warm-ms", "300"])
        self.assertEqual(code, 0)
        self.assertIn("20.0x", out)

    def test_snapshot_describe(self):
        import struct
        from saint_observer import prefix_snapshot
        d = tempfile.mkdtemp(dir=tempfile.gettempdir())
        path = os.path.join(d, "snap.bin")
        with open(path, "wb") as f:
            f.write(struct.pack("<III", prefix_snapshot.SEQ_STATE_MAGIC, 4, 2))
            f.write(b"\x00" * 8)
            f.write(b"\x00" * 16)
        code, out = _run(["snapshot", "describe", "--file", path])
        self.assertEqual(code, 0)
        self.assertIn("llama.cpp sequence state file", out)
        self.assertIn("Tokens captured: 2", out)
        self.assertIn("No speedup is claimed", out)

    def test_snapshot_describe_truncated_exits_1(self):
        import struct
        from saint_observer import prefix_snapshot
        d = tempfile.mkdtemp(dir=tempfile.gettempdir())
        path = os.path.join(d, "trunc.bin")
        with open(path, "wb") as f:
            f.write(struct.pack("<III", prefix_snapshot.SEQ_STATE_MAGIC, 4, 50))
            f.write(b"\x00" * 8)
        code, out = _run(["snapshot", "describe", "--file", path])
        self.assertEqual(code, 1)
        self.assertIn("Snapshot contents report", out)
        self.assertIn("truncated", out)
        self.assertIn("No speedup is claimed", out)
        self.assertIn("not confirmable", out)

    def test_snapshot_restore_proof_match_and_mismatch(self):
        code, out = _run(["snapshot", "restore-proof",
                          "--original", "101, 102, 103",
                          "--restored", "101, 102, 103"])
        self.assertEqual(code, 0)
        self.assertIn("The restored output matched the original run for those tokens", out)
        self.assertIn("proof path", out)
        self.assertIn("file bytes alone", out)
        code, out = _run(["snapshot", "restore-proof",
                          "--original", "101, 102, 103",
                          "--restored", "101, 999, 103"])
        self.assertEqual(code, 1)
        self.assertIn("First differing index: 1 (original token id: 102, restored token id: 999)", out)
        self.assertIn("proof path", out)

    def test_snapshot_restore_proof_invalid_tokens_exit_2(self):
        code, out = _run(["snapshot", "restore-proof",
                          "--original", "abc", "--restored", "101"])
        self.assertEqual(code, 2)
        self.assertEqual(out, "")

    def test_reasoning_guard_warns_near_full(self):
        code, out = _run(["reasoning-guard", "--n-ctx", "8192", "--prompt-tokens", "4000",
                          "--reasoning-tokens", "3800", "--json"])
        self.assertEqual(code, 0)
        self.assertIn(json.loads(out)["level"], ("warn", "overflow"))

    def test_reasoning_guard_ok(self):
        code, out = _run(["reasoning-guard", "--n-ctx", "65536", "--prompt-tokens", "100", "--json"])
        self.assertEqual(json.loads(out)["level"], "ok")

    def test_gpu_unlock_without_accept_changes_nothing(self):
        code, out = _run(["gpu-unlock"])
        self.assertEqual(code, 0)
        self.assertIn("Nothing was changed", out)
        self.assertIn("\033[1;31m", out)

    def test_bench_engines_list(self):
        code, out = _run(["bench-engines", "--list"])
        self.assertEqual(code, 0)
        self.assertIn("ik_llama", out)

    def test_bench_engines_table(self):
        run = {"decode_tps": 40.0, "prefill_tps": 480.0, "tokens_md5": "a", "n_predicted": 256, "prompt_id": "code"}
        fast = dict(run, decode_tps=60.0)
        d = tempfile.mkdtemp(dir=tempfile.gettempdir())
        path = os.path.join(d, "r.json")
        with open(path, "w") as f:
            json.dump({"llama-server": [run, run], "ik_llama": [fast, fast]}, f)
        code, out = _run(["bench-engines", "--results", path, "--baseline", "llama-server"])
        self.assertEqual(code, 0)
        self.assertIn("ik_llama", out)

