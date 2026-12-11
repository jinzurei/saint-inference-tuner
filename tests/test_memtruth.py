"""Tests for saint_observer.memtruth (looped memory pressure against unique file bytes).

Synthetic GGUF files are written with mode "xb" into fresh mkdtemp directories. Nothing is deleted.
"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_gguf_bytes import _build_gguf  # noqa: E402
from saint_observer import memtruth  # noqa: E402

GIB = 1024 ** 3


def _model(meta=None):
    d = tempfile.mkdtemp(prefix="saint-memtruth-")
    p = os.path.join(d, "m.gguf")
    tensors = [
        {"name": "token_embd.weight", "dims": [10], "ggml_type": 0, "offset": 0, "size": 40},
        {"name": "blk.0.ffn_up_exps.weight", "dims": [10], "ggml_type": 0, "offset": 40, "size": 40},
        {"name": "blk.1.ffn_up_exps.weight", "dims": [10], "ggml_type": 0, "offset": 40, "size": 40},
        {"name": "output.weight", "dims": [10], "ggml_type": 0, "offset": 80, "size": 40},
    ]
    _build_gguf(p, meta or {}, tensors)
    return p


class ArgvAndLog(unittest.TestCase):
    def test_model_path(self):
        self.assertEqual(memtruth.model_path_from_argv(["llama-server", "-m", "/a/b.gguf", "-c", "8"]), "/a/b.gguf")
        self.assertEqual(memtruth.model_path_from_argv(["x", "--model=/c.gguf"]), "/c.gguf")
        self.assertIsNone(memtruth.model_path_from_argv(["x", "-c", "8"]))
        self.assertIsNone(memtruth.model_path_from_argv(None))

    def test_last_dio_line(self):
        text = ("a: 10.00 GiB of mmap'd host experts, 20.00 GiB of memory available, direct I/O off\n"
                "b: 27.53 GiB of mmap'd host experts, 12.00 GiB of memory available, direct I/O on (LLAMA_MOE_CACHE_DIRECT_IO)\n")
        got = memtruth.last_dio_line(text)
        self.assertEqual(got["direct_io"], "on")
        self.assertEqual(got["mapped_b"], int(27.53 * GIB))
        self.assertIsNone(memtruth.last_dio_line("nothing here"))

    def test_read_log_tail_missing_file(self):
        self.assertIsNone(memtruth.read_log_tail(os.path.join(tempfile.mkdtemp(prefix="saint-mt-nolog-"), "x.log")))


class Pressure(unittest.TestCase):
    def test_shared_expert_ranges_counted_once(self):
        rec = memtruth.MemTruth().sample(["s", "-m", _model()], memavail_kb=1)
        self.assertEqual(rec["unique_expert_b"], 40)       # two tensors share one range
        self.assertEqual(rec["unique_total_b"], 120)
        self.assertEqual(rec["pressure_basis"], "unique expert bytes")
        self.assertAlmostEqual(rec["pressure_unique"], 40 / 1024.0, places=3)

    def test_mapped_overstatement_flagged(self):
        mt = memtruth.MemTruth(parse=lambda p: {"file_size": int(16.42 * GIB), "unique_total_b": int(16.42 * GIB),
                                                 "unique_expert_b": int(16.42 * GIB), "looped": True,
                                                 "loop_source": "architecture", "loop_count": 2,
                                                 "architecture": "inkling2_loop"})
        p = _model()
        log = "x: 27.53 GiB of mmap'd host experts, 30.00 GiB of memory available, direct I/O off\n"
        rec = mt.sample(["s", "-m", p], memavail_kb=int(30 * GIB / 1024), log_text=log)
        self.assertTrue(rec["looped"])
        self.assertEqual(rec["mapped_over_unique"], 1.68)
        self.assertTrue(rec["mapped_overstates"])
        self.assertAlmostEqual(rec["pressure_unique"], 16.42 / 30.0, places=2)   # never against mapped

    def test_looped_metadata_and_runtime_hint(self):
        p = _model({"general.architecture": (8, "inkling2_loop")})
        self.assertTrue(memtruth.MemTruth().sample(["s", "-m", p], 1000)["looped"])
        q = _model()
        rec = memtruth.MemTruth().sample(["s", "-m", q], 1000, runtime_loop={"count": 2})
        self.assertEqual((rec["looped"], rec["loop_source"], rec["loop_count"]), (True, "runtime", 2))

    def test_no_model_and_unreadable(self):
        self.assertIsNone(memtruth.MemTruth().sample(["s"], 1000))
        rec = memtruth.MemTruth().sample(["s", "-m", "/nonexistent/saint/x.gguf"], 1000)
        self.assertIn("error", rec)

    def test_parse_cached_per_file(self):
        calls = []
        def parse(p):
            calls.append(p)
            return {"file_size": 1, "unique_total_b": 1, "unique_expert_b": 0, "looped": False,
                    "loop_source": None, "loop_count": None, "architecture": "x"}
        mt = memtruth.MemTruth(parse=parse)
        p = _model()
        for _ in range(3):
            mt.sample(["s", "-m", p], 1000)
        self.assertEqual(len(calls), 1)
        self.assertEqual(mt.sample(["s", "-m", p], 1000)["pressure_basis"], "unique file bytes")


if __name__ == "__main__":
    unittest.main()
