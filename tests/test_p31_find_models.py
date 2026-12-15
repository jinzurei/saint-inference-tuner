"""P31 tests: find-models sees .basalt packs (with registry info and a
"not checked" checksum status) and gives MoE GGUFs bigger than RAM the
streaming verdict instead of a flat too-big."""
import os
import tempfile
import unittest

from saint_observer import find_models as fm

HW = {"gpu_name": "G", "vram_total_mib": 1000.0, "ram_total_mib": 1000.0,
      "notes": []}


def _scan_tree(files):
    """Build a fake tree with the given (name, size) files and scan it.

    Sizes above 1 MiB are made sparse with truncate so the fit verdicts
    see the full size without writing gigabytes.
    """
    root = tempfile.mkdtemp()
    for name, size in files:
        with open(os.path.join(root, name), "wb") as f:
            if size > 1 << 20:
                f.truncate(size)
            else:
                f.write(b"\0" * size)
    return root


class TestBasaltDetection(unittest.TestCase):
    def test_basalt_pack_found_with_registry_info(self):
        root = _scan_tree([("Qwen4-35B-A3B-NVFP4.basalt", 4096)])
        result = fm.scan(dirs=[root], home="/definitely-not-here-p31",
                         hardware=dict(HW))
        self.assertEqual(len(result.models), 1)
        m = result.models[0]
        self.assertEqual(m.format, "basalt")
        self.assertTrue(m.pack["known"])
        self.assertEqual(m.pack["id"], "qwen4-35b-a3b-nvfp4")
        self.assertEqual(m.pack["sha256_status"], "not checked")
        self.assertEqual(m.pack["top1_pct"], 93.7)
        self.assertIn("what", m.lay)
        # a pack is not "too big": Basalt streams experts by design
        self.assertEqual(m.fit["verdict"], "unknown")
        self.assertIn("streams experts", m.fit["reason"])
        text = fm.render_text(result)
        self.assertIn("Qwen4-35B-A3B-NVFP4.basalt", text)
        self.assertIn("sha256 not checked", text)

    def test_unknown_basalt_file_still_listed(self):
        root = _scan_tree([("custom-model.basalt", 1024)])
        result = fm.scan(dirs=[root], home="/definitely-not-here-p31",
                         hardware=dict(HW))
        m = result.models[0]
        self.assertEqual(m.format, "basalt")
        self.assertFalse(m.pack["known"])
        self.assertEqual(m.pack["sha256_status"], "not checked")


class TestMoeStreamingVerdict(unittest.TestCase):
    def test_moe_too_big_becomes_streams_from_disk(self):
        big = 3 * (1 << 30)
        root = _scan_tree([("Qwen4-35B-A3B-Q4_K_M.gguf", big)])
        result = fm.scan(dirs=[root], home="/definitely-not-here-p31",
                         hardware=dict(HW),
                         moe_check=lambda path: True)
        m = result.models[0]
        self.assertEqual(m.fit["verdict"], "streams-from-disk")
        self.assertIn("stream", m.fit["reason"])
        text = fm.render_text(result)
        self.assertIn("stream from disk (slow)", text)

    def test_dense_too_big_stays_too_big(self):
        big = 3 * (1 << 30)
        root = _scan_tree([("big-dense.gguf", big)])
        result = fm.scan(dirs=[root], home="/definitely-not-here-p31",
                         hardware=dict(HW),
                         moe_check=lambda path: False)
        self.assertEqual(result.models[0].fit["verdict"], "too-big")

    def test_moe_check_failure_falls_back_to_too_big(self):
        big = 3 * (1 << 30)
        root = _scan_tree([("broken.gguf", big)])

        def boom(path):
            raise RuntimeError("header unreadable")

        result = fm.scan(dirs=[root], home="/definitely-not-here-p31",
                         hardware=dict(HW), moe_check=boom)
        self.assertEqual(result.models[0].fit["verdict"], "too-big")

    def test_verdict_registered(self):
        self.assertIn("streams-from-disk", fm.VERDICTS)


class TestGgufIsMoe(unittest.TestCase):
    def test_expert_count_metadata(self):
        parse = lambda path: {"metadata": {"qwen3moe.expert_count": 128},
                              "tensors": []}
        self.assertTrue(fm.gguf_is_moe("x.gguf", parse=parse))

    def test_expert_tensor_names(self):
        parse = lambda path: {"metadata": {},
                              "tensors": [{"name": "blk.0.ffn_gate_exps.weight"}]}
        self.assertTrue(fm.gguf_is_moe("x.gguf", parse=parse))

    def test_dense_file(self):
        parse = lambda path: {"metadata": {"general.architecture": "llama"},
                              "tensors": [{"name": "blk.0.ffn_gate.weight"}]}
        self.assertFalse(fm.gguf_is_moe("x.gguf", parse=parse))

    def test_unreadable_file_is_false(self):
        self.assertFalse(fm.gguf_is_moe("/definitely-not-here-p31/x.gguf"))


if __name__ == "__main__":
    unittest.main()
