"""Tests for saint_observer.gguf_bytes.

All fixtures are synthetic GGUF v3 files created with mode "xb" in
uniquely named temporary directories.  Nothing is deleted.
"""
import os
import struct
import tempfile
import unittest

from saint_observer import gguf_bytes as gb


def _write_string(f, text):
    b = text.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))  # GGUF v3 string length is uint64
    f.write(b)


def _write_scalar(f, vt, value):
    """Write a simple scalar GGUF value."""
    fmt = gb.GGUF_VALUE_FMT.get(vt)
    if fmt is not None:
        f.write(struct.pack("<" + fmt, value))
        return
    if vt == 7:  # BOOL
        f.write(struct.pack("<?", bool(value)))
        return
    if vt == 8:  # STRING
        _write_string(f, value)
        return
    raise ValueError("unsupported scalar type %d" % vt)


def _write_value(f, vt, value):
    """Write any supported GGUF value (scalars, string, array of scalars/strings)."""
    if vt == 9:  # ARRAY
        elem_type, arr = value
        f.write(struct.pack("<I", elem_type))
        f.write(struct.pack("<Q", len(arr)))
        for v in arr:
            _write_value(f, elem_type, v)
        return
    _write_scalar(f, vt, value)


def _build_gguf(path, metadata, tensors, data_pad=0):
    """Write a synthetic GGUF v3 file.

    metadata is a dict mapping key -> (value_type, value).
    tensors is a list of dicts with name, dims, ggml_type, offset, size.
    The data section is padded with zeros up to the largest offset+size.
    """
    with open(path, "xb") as f:
        f.write(gb.GGUF_MAGIC)
        f.write(struct.pack("<I", 3))  # version
        f.write(struct.pack("<Q", len(tensors)))
        f.write(struct.pack("<Q", len(metadata)))

        for key, (vt, val) in metadata.items():
            _write_string(f, key)
            f.write(struct.pack("<I", vt))
            _write_value(f, vt, val)

        for t in tensors:
            _write_string(f, t["name"])
            f.write(struct.pack("<I", len(t["dims"])))
            for d in t["dims"]:
                f.write(struct.pack("<Q", d))
            f.write(struct.pack("<I", t["ggml_type"]))
            f.write(struct.pack("<Q", t["offset"]))

        header_end = f.tell()
        raw_align = metadata.get("general.alignment", 32)
        alignment = raw_align[1] if isinstance(raw_align, tuple) else raw_align
        try:
            alignment = int(alignment)
        except (TypeError, ValueError):
            alignment = 32
        if alignment < 1:
            alignment = 32
        pad = (alignment - (header_end % alignment)) % alignment
        f.write(b"\x00" * pad)

        data_size = max((t["offset"] + t["size"]) for t in tensors) if tensors else 0
        total = data_size + data_pad
        if total:                      # sparse: seek past the zeros, so a 390 MB fixture takes no space
            f.seek(total - 1, 1)
            f.write(b"\x00")


class ParseHeader(unittest.TestCase):
    def test_minimal_header(self):
        d = tempfile.mkdtemp(prefix="saint-gguf-minimal-")
        path = os.path.join(d, "tiny.gguf")
        _build_gguf(path, {}, [])
        info = gb.parse_gguf(path)
        self.assertEqual(info["version"], 3)
        self.assertEqual(info["tensor_count"], 0)
        self.assertEqual(info["metadata"], {})
        self.assertEqual(info["alignment"], 32)
        self.assertEqual(info["data_offset"] % 32, 0)

    def test_metadata_types_and_alignment(self):
        d = tempfile.mkdtemp(prefix="saint-gguf-meta-")
        path = os.path.join(d, "meta.gguf")
        metadata = {
            "general.architecture": (8, "qwen2"),
            "general.name": (8, "test"),
            "general.alignment": (4, 64),
            "test.uint32": (4, 42),
            "test.int32": (5, -7),
            "test.float32": (6, 1.5),
            "test.bool": (7, True),
            "test.array": (9, (4, [1, 2, 3])),
        }
        _build_gguf(path, metadata, [])
        info = gb.parse_gguf(path)
        self.assertEqual(info["metadata"]["general.architecture"], "qwen2")
        self.assertEqual(info["metadata"]["general.alignment"], 64)
        self.assertEqual(info["metadata"]["test.uint32"], 42)
        self.assertEqual(info["metadata"]["test.int32"], -7)
        self.assertAlmostEqual(info["metadata"]["test.float32"], 1.5)
        self.assertEqual(info["metadata"]["test.bool"], True)
        self.assertEqual(info["metadata"]["test.array"], [1, 2, 3])
        self.assertEqual(info["alignment"], 64)
        self.assertEqual(info["data_offset"] % 64, 0)

    def test_tensor_info_order(self):
        d = tempfile.mkdtemp(prefix="saint-gguf-tensors-")
        path = os.path.join(d, "tensors.gguf")
        tensors = [
            {"name": "token_embd.weight", "dims": [1024, 32000], "ggml_type": 0, "offset": 0, "size": 128000000},
            {"name": "output.weight", "dims": [32000, 4096], "ggml_type": 1, "offset": 128000000, "size": 262144000},
        ]
        _build_gguf(path, {}, tensors)
        info = gb.parse_gguf(path)
        self.assertEqual(len(info["tensors"]), 2)
        self.assertEqual(info["tensors"][0]["name"], "token_embd.weight")
        self.assertEqual(info["tensors"][1]["dims"], [32000, 4096])


class UniqueBytesAccounting(unittest.TestCase):
    def test_non_overlapping(self):
        d = tempfile.mkdtemp(prefix="saint-gguf-unique-")
        path = os.path.join(d, "unique.gguf")
        tensors = [
            {"name": "a", "dims": [100], "ggml_type": 0, "offset": 0, "size": 400},
            {"name": "b", "dims": [100], "ggml_type": 0, "offset": 400, "size": 400},
            {"name": "c", "dims": [100], "ggml_type": 0, "offset": 800, "size": 400},
        ]
        _build_gguf(path, {}, tensors)
        u = gb.unique_bytes(path)
        self.assertEqual(u["total"], 1200)
        self.assertEqual(u["other"], 1200)
        self.assertEqual(u["expert"], 0)

    def test_overlapping_ranges_are_merged(self):
        d = tempfile.mkdtemp(prefix="saint-gguf-overlap-")
        path = os.path.join(d, "overlap.gguf")
        tensors = [
            {"name": "a", "dims": [100], "ggml_type": 0, "offset": 0, "size": 400},
            {"name": "b", "dims": [100], "ggml_type": 0, "offset": 200, "size": 400},
            {"name": "c", "dims": [25], "ggml_type": 0, "offset": 700, "size": 100},
        ]
        _build_gguf(path, {}, tensors)
        u = gb.unique_bytes(path)
        # a and b overlap -> [0,600); c -> [700,800)
        self.assertEqual(u["total"], 700)

    def test_identical_ranges_are_deduped(self):
        d = tempfile.mkdtemp(prefix="saint-gguf-identical-")
        path = os.path.join(d, "identical.gguf")
        tensors = [
            {"name": "a", "dims": [100], "ggml_type": 0, "offset": 0, "size": 400},
            {"name": "b", "dims": [100], "ggml_type": 0, "offset": 0, "size": 400},
        ]
        _build_gguf(path, {}, tensors)
        u = gb.unique_bytes(path)
        self.assertEqual(u["total"], 400)

    def test_expert_split(self):
        d = tempfile.mkdtemp(prefix="saint-gguf-expert-")
        path = os.path.join(d, "expert.gguf")
        tensors = [
            {"name": "token_embd.weight", "dims": [10], "ggml_type": 0, "offset": 0, "size": 40},
            {"name": "ffn_gate_exps", "dims": [10], "ggml_type": 0, "offset": 40, "size": 40},
            {"name": "blk.0.ffn_up_exps.weight", "dims": [10], "ggml_type": 0, "offset": 80, "size": 40},
            {"name": "output.weight", "dims": [10], "ggml_type": 0, "offset": 120, "size": 40},
        ]
        _build_gguf(path, {}, tensors)
        u = gb.unique_bytes(path)
        self.assertEqual(u["total"], 160)
        self.assertEqual(u["expert"], 80)
        self.assertEqual(u["other"], 80)

    def test_unknown_type_sized_from_gap(self):
        d = tempfile.mkdtemp(prefix="saint-gguf-unknown-")
        path = os.path.join(d, "unknown.gguf")
        # Type 99 is not in the block table; size must come from the gap.
        tensors = [
            {"name": "a", "dims": [100], "ggml_type": 99, "offset": 0, "size": 500},
            {"name": "b", "dims": [100], "ggml_type": 99, "offset": 500, "size": 300},
        ]
        _build_gguf(path, {}, tensors)
        u = gb.unique_bytes(path)
        self.assertEqual(u["total"], 800)

    def test_known_type_uses_block_table(self):
        d = tempfile.mkdtemp(prefix="saint-gguf-q40-")
        path = os.path.join(d, "q40.gguf")
        # Q4_0: 32 elements -> 18 bytes.
        tensors = [
            {"name": "a", "dims": [64], "ggml_type": 2, "offset": 0, "size": 36},
        ]
        _build_gguf(path, {}, tensors)
        ranges = gb.tensor_ranges(gb.parse_gguf(path))
        self.assertEqual(len(ranges), 1)
        _, _, start, end = ranges[0]
        self.assertEqual(end - start, 36)


class LoopedDetection(unittest.TestCase):
    def test_architecture_suffix(self):
        meta = {"general.architecture": "qwen2_loop"}
        loop = gb.detect_looped(meta)
        self.assertTrue(loop["looped"])
        self.assertEqual(loop["architecture"], "qwen2_loop")
        self.assertEqual(loop["source"], "architecture")

    def test_loop_metadata_keys(self):
        meta = {
            "general.architecture": "qwen2",
            "qwen2.loop.start": 0,
            "qwen2.loop.end": 27,
            "qwen2.loop.count": 4,
        }
        loop = gb.detect_looped(meta)
        self.assertTrue(loop["looped"])
        self.assertEqual(loop["source"], "metadata")
        self.assertEqual(loop["start"], 0)
        self.assertEqual(loop["end"], 27)
        self.assertEqual(loop["count"], 4)

    def test_loop_count_variant(self):
        meta = {
            "general.architecture": "qwen2",
            "qwen2.loop_count": 3,
        }
        loop = gb.detect_looped(meta)
        self.assertTrue(loop["looped"])
        self.assertEqual(loop["count"], 3)

    def test_runtime_hint(self):
        meta = {"general.architecture": "qwen2"}
        loop = gb.detect_looped(meta, runtime_loop={"start": 0, "end": 31, "count": 8})
        self.assertTrue(loop["looped"])
        self.assertEqual(loop["source"], "runtime")
        self.assertEqual(loop["start"], 0)
        self.assertEqual(loop["end"], 31)
        self.assertEqual(loop["count"], 8)

    def test_not_looped(self):
        meta = {"general.architecture": "qwen2"}
        loop = gb.detect_looped(meta)
        self.assertFalse(loop["looped"])
        self.assertIsNone(loop["source"])


class PressureAndCache(unittest.TestCase):
    def test_pressure_uses_unique_not_mapped(self):
        self.assertAlmostEqual(gb.pressure(8_000_000, 24_000_000, 16_000_000), 0.5)

    def test_pressure_zero_available(self):
        self.assertEqual(gb.pressure(0, 0, 0), 0.0)
        self.assertEqual(gb.pressure(1, 1, 0), float("inf"))

    def test_duplicate_cache_flagged(self):
        line = "host: 8182.27 MiB for 28188.00 MiB of experts"
        out = gb.parse_duplicate_cache_log_line(line)
        self.assertTrue(out["duplicate_cache"])
        self.assertAlmostEqual(out["ratio"], 28188.0 / 8182.27, places=3)

    def test_duplicate_cache_not_flagged(self):
        line = "host: 20000.00 MiB for 21000.00 MiB of experts"
        out = gb.parse_duplicate_cache_log_line(line)
        self.assertFalse(out["duplicate_cache"])

    def test_no_match(self):
        self.assertIsNone(gb.parse_duplicate_cache_log_line("nothing here"))


if __name__ == "__main__":
    unittest.main()


class TypeTable(unittest.TestCase):
    def test_block_sizes_match_ggml(self):
        # (block, bytes) from ggml-common.h; ids from ggml.h. Kimi's first draft had Q2_K, IQ4_NL and IQ4_XS wrong.
        want = {10: (256, 84), 11: (256, 110), 12: (256, 144), 14: (256, 210), 20: (32, 18), 23: (256, 136),
                39: (32, 17), 40: (64, 36), 30: (1, 2)}
        for t, v in want.items():
            self.assertEqual(gb.GGML_BLOCK[t], v, gb.GGML_TYPE_NAME.get(t))
