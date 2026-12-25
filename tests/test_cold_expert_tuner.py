"""Tests for saint_observer.cold_expert_tuner.

All fixtures are synthetic GGUF v3 files created with mode "xb" in
uniquely named temporary directories. Nothing is deleted. The real-model
test is skipped unless the model file exists and only reads it.
"""
import contextlib
import io
import json
import os
import struct
import tempfile
import unittest

from saint_observer import cli
from saint_observer import cold_expert_tuner as cet
from saint_observer import gguf_bytes as gb

REAL_MODEL = "/home/jin/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf"


def _write_string(f, text):
    b = text.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def _write_value(f, vt, value):
    fmt = gb.GGUF_VALUE_FMT.get(vt)
    if fmt is not None:
        f.write(struct.pack("<" + fmt, value))
        return
    if vt == 8:
        _write_string(f, value)
        return
    raise ValueError("unsupported scalar type %d" % vt)


def _build_gguf(path, metadata, tensors, alignment=4096):
    """Write a synthetic GGUF v3 file.

    metadata maps key -> (value_type, value). tensors is a list of
    (name, dims, ggml_type) triples laid out back to back in the order
    given; the data section is zero-filled to the end of the last tensor.
    """
    meta = dict(metadata)
    meta["general.alignment"] = (4, alignment)
    with open(path, "xb") as f:
        f.write(gb.GGUF_MAGIC)
        f.write(struct.pack("<I", 3))
        f.write(struct.pack("<Q", len(tensors)))
        f.write(struct.pack("<Q", len(meta)))
        for key, (vt, val) in meta.items():
            _write_string(f, key)
            f.write(struct.pack("<I", vt))
            _write_value(f, vt, val)
        offset = 0
        sizes = []
        for name, dims, ggml_type in tensors:
            block_size, bytes_per_block = gb.GGML_BLOCK[ggml_type]
            n_el = 1
            for d in dims:
                n_el *= d
            size = ((n_el + block_size - 1) // block_size) * bytes_per_block
            sizes.append(size)
            _write_string(f, name)
            f.write(struct.pack("<I", len(dims)))
            for d in dims:
                f.write(struct.pack("<Q", d))
            f.write(struct.pack("<I", ggml_type))
            f.write(struct.pack("<Q", offset))
            offset += size
        header_end = f.tell()
        f.write(b"\0" * ((alignment - header_end % alignment) % alignment))
        f.write(b"\0" * offset)
    return dict(zip([t[0] for t in tensors], sizes))


def _moe_metadata(expert_used=8, expert_count=4):
    return {
        "general.architecture": (8, "qwen3moe"),
        "qwen3moe.block_count": (4, 2),
        "qwen3moe.expert_count": (4, expert_count),
        "qwen3moe.expert_used_count": (4, expert_used),
    }


# F32 (ggml type 0): bytes == 4 * product(dims).
ALIGNED_TENSORS = [
    ("blk.0.ffn_gate_exps.weight", [1024, 4, 4], 0),   # 16384 B per expert
    ("blk.0.ffn_up_exps.weight", [1024, 4, 4], 0),
    ("blk.0.ffn_down_exps.weight", [1024, 4, 4], 0),
    ("blk.1.ffn_gate_exps.weight", [1024, 4, 4], 0),
    ("blk.0.ffn_gate_shexp.weight", [64, 4], 0),
    ("blk.0.attn_q.weight", [8, 8], 0),
]

UNALIGNED_TENSORS = [
    ("blk.0.ffn_gate_exps.weight", [16, 4, 4], 0),     # 256 B per expert
    ("blk.0.attn_q.weight", [8, 8], 0),
]


def _write_model(tmp, name, tensors, metadata=None):
    path = os.path.join(tmp, name)
    _build_gguf(path, metadata or _moe_metadata(), tensors)
    return path


class TestLayTerms(unittest.TestCase):
    def test_lay_has_exactly_what_pros_cons_who(self):
        self.assertEqual(set(cet.COLD_EXPERT_LAY), {"what", "pros", "cons", "who"})
        for key in ("what", "pros", "cons", "who"):
            self.assertIsInstance(cet.COLD_EXPERT_LAY[key], str)
            self.assertGreaterEqual(len(cet.COLD_EXPERT_LAY[key].strip()), 24)


class TestHelpers(unittest.TestCase):
    def test_is_expert_tensor(self):
        self.assertTrue(cet.is_expert_tensor("blk.3.ffn_gate_exps.weight"))
        self.assertTrue(cet.is_expert_tensor("blk.3.ffn_down_exps.weight"))
        self.assertFalse(cet.is_expert_tensor("blk.3.ffn_gate.weight"))
        self.assertFalse(cet.is_expert_tensor("blk.3.ffn_gate_shexp.weight"))
        self.assertFalse(cet.is_expert_tensor("blk.3.attn_q.weight"))

    def test_is_shared_expert(self):
        self.assertTrue(cet.is_shared_expert("blk.0.ffn_down_shexp.weight"))
        self.assertTrue(cet.is_shared_expert("blk.0.ffn_shared_expert.weight"))
        self.assertFalse(cet.is_shared_expert("blk.0.ffn_down_exps.weight"))

    def test_layer_of(self):
        self.assertEqual(cet.layer_of("blk.17.ffn_gate_exps.weight"), 17)
        self.assertIsNone(cet.layer_of("token_embd.weight"))

    def test_check_alignment(self):
        r = cet.check_alignment(8192, 4096)
        self.assertTrue(r["tensor_start_aligned"])
        self.assertTrue(r["slices_aligned"])
        r = cet.check_alignment(8192, 256)
        self.assertFalse(r["slices_aligned"])
        r = cet.check_alignment(100, 4096)
        self.assertFalse(r["tensor_start_aligned"])
        with self.assertRaises(ValueError):
            cet.check_alignment(0, 1, page=0)


class TestAnalyze(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="saint-cet-")

    def test_analyze_aligned_model(self):
        path = _write_model(self.tmp, "moe.gguf", ALIGNED_TENSORS)
        plan = cet.analyze(path, vram_free_mib=4000, ram_free_mib=40000)
        d = plan.to_dict()
        self.assertEqual(d["architecture"], "qwen3moe")
        self.assertEqual(d["n_expert_used"], 8)
        self.assertEqual(d["n_expert_tensors"], 4)
        self.assertEqual(d["n_moe_layers"], 2)
        self.assertTrue(d["advice_only"])
        per_expert = 1024 * 4 * 4 * 4 // 4     # 16384 bytes per expert slice
        layers = {r["layer"]: r for r in d["per_layer"]}
        self.assertEqual(layers[0]["expert_bytes"], 3 * 4 * per_expert)
        self.assertEqual(layers[0]["per_expert_bytes"], 3 * per_expert)
        self.assertEqual(layers[1]["expert_bytes"], 4 * per_expert)
        self.assertEqual(d["expert_bytes_total"], 4 * 4 * per_expert)
        self.assertEqual(d["shared_expert_bytes"], 64 * 4 * 4)
        self.assertTrue(d["alignment"]["all_slices_aligned"])
        self.assertEqual(d["alignment"]["tensors_checked"], 4)
        # Worst case: 8 used experts x 4 slices of 16384 B per token.
        self.assertEqual(d["cache"]["worst_case_bytes_per_token"],
                         8 * 4 * per_expert)
        self.assertGreater(d["cache"]["vram_tier"]["expert_slices"], 0)
        self.assertGreater(d["cache"]["ram_tier"]["expert_slices"],
                           d["cache"]["vram_tier"]["expert_slices"])
        hints = " ".join(d["pinning_hints"])
        self.assertIn("Layer-1 hot bucket pinning", hints)
        self.assertIn("shared experts", hints)
        self.assertIn("aligned", d["tradeoff"]["verdict"])

    def test_analyze_unaligned_model(self):
        path = _write_model(self.tmp, "moe2.gguf", UNALIGNED_TENSORS)
        d = cet.analyze(path).to_dict()
        self.assertFalse(d["alignment"]["all_slices_aligned"])
        self.assertIn("mmap", d["tradeoff"]["verdict"])
        # Unknown n_expert_used is impossible here (metadata has 8).
        self.assertEqual(d["cache"]["n_expert_used"], 8)

    def test_analyze_missing_used_count(self):
        meta = _moe_metadata()
        del meta["qwen3moe.expert_used_count"]
        path = _write_model(self.tmp, "moe3.gguf", UNALIGNED_TENSORS, meta)
        d = cet.analyze(path).to_dict()
        self.assertIsNone(d["n_expert_used"])

    def test_analyze_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            cet.analyze("")
        with self.assertRaises(ValueError):
            cet.analyze(os.path.join(self.tmp, "missing.gguf"))
        path = _write_model(self.tmp, "moe4.gguf", UNALIGNED_TENSORS)
        with self.assertRaises(ValueError):
            cet.analyze(path, vram_free_mib=-1)
        not_gguf = os.path.join(self.tmp, "not.gguf")
        with open(not_gguf, "xb") as f:
            f.write(b"nope")
        with self.assertRaises(ValueError):
            cet.analyze(not_gguf)

    def test_size_lru_cache_validation(self):
        with self.assertRaises(ValueError):
            cet.size_lru_cache(-1, 0, 10, 10)
        with self.assertRaises(ValueError):
            cet.size_lru_cache(0, 0, 0, 10)
        r = cet.size_lru_cache(100, 1000, 1_000_000, 8_000_000)
        self.assertEqual(r["vram_tier"]["budget_mib"], 80.0)
        self.assertEqual(r["vram_tier"]["expert_slices"],
                         int(80 * cet.MIB) // 1_000_000)
        self.assertEqual(r["worst_case_bytes_per_token"], 8_000_000)


class TestRender(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="saint-cet-")
        self.plan = cet.analyze(
            _write_model(self.tmp, "moe.gguf", ALIGNED_TENSORS),
            vram_free_mib=2000, ram_free_mib=8000)

    def test_render_text_has_lay_lines(self):
        text = cet.render_text(self.plan)
        for label in ("what:", "pros:", "cons:", "who:", "advice only"):
            self.assertIn(label, text)
        self.assertIn("worst case", text)
        self.assertIn("Layer-1 hot bucket pinning", text)

    def test_render_json_round_trips(self):
        d = json.loads(cet.render_json(self.plan))
        self.assertEqual(d["n_expert_tensors"], 4)
        self.assertEqual(set(d["lay"]), {"what", "pros", "cons", "who"})
        self.assertTrue(d["advice_only"])


class TestCli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="saint-cet-")

    def _run(self, argv):
        buf, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            code = cli.main(argv)
        return code, buf.getvalue(), err.getvalue()

    def test_cli_text(self):
        path = _write_model(self.tmp, "moe.gguf", ALIGNED_TENSORS)
        code, out, _ = self._run(["cold-experts", "--model", path,
                                  "--vram-free-mib", "4000",
                                  "--ram-free-mib", "40000"])
        self.assertEqual(code, 0)
        self.assertIn("advice only", out)
        self.assertIn("pros:", out)

    def test_cli_json(self):
        path = _write_model(self.tmp, "moe.gguf", ALIGNED_TENSORS)
        code, out, _ = self._run(["cold-experts", "--model", path, "--json"])
        self.assertEqual(code, 0)
        d = json.loads(out)
        self.assertEqual(d["architecture"], "qwen3moe")

    def test_cli_bad_path_exits_2(self):
        code, _, err = self._run(["cold-experts", "--model",
                                  os.path.join(self.tmp, "nope.gguf")])
        self.assertEqual(code, 2)
        self.assertIn("error:", err)


@unittest.skipUnless(os.path.isfile(REAL_MODEL),
                     "real model file not present")
class TestRealModel(unittest.TestCase):
    def test_real_model_parses_read_only(self):
        before = os.stat(REAL_MODEL)
        d = cet.analyze(REAL_MODEL, vram_free_mib=4000,
                        ram_free_mib=40000).to_dict()
        self.assertGreater(d["n_expert_tensors"], 0)
        self.assertGreater(d["expert_bytes_total"], 0)
        self.assertGreater(d["n_moe_layers"], 0)
        self.assertIsNotNone(d["n_expert_used"])
        json.loads(cet.render_json(d))
        after = os.stat(REAL_MODEL)
        self.assertEqual((before.st_size, before.st_mtime),
                         (after.st_size, after.st_mtime))


if __name__ == "__main__":
    unittest.main()
