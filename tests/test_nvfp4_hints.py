"""Tests for saint_observer.nvfp4_hints. Name matching only; nothing is
downloaded, converted, edited, written, or deleted.
"""
import unittest

from saint_observer import nvfp4_hints as nh


class Blackwell(unittest.TestCase):
    def test_blackwell_compute_capabilities(self):
        self.assertTrue(nh.is_blackwell((12, 0)))   # RTX 50 series
        self.assertTrue(nh.is_blackwell((10, 0)))   # data center Blackwell
        self.assertTrue(nh.is_blackwell((12, 1)))
        self.assertFalse(nh.is_blackwell((8, 9)))   # Ada
        self.assertFalse(nh.is_blackwell((9, 0)))   # Hopper
        self.assertFalse(nh.is_blackwell((7, 5)))   # Turing

    def test_bad_capability_rejected(self):
        for bad in (None, 12, "12.0", (12,), (12, 0, 0)):
            with self.assertRaises(ValueError):
                nh.is_blackwell(bad)


class BaseName(unittest.TestCase):
    def test_quant_tag_stripped(self):
        self.assertEqual(nh.base_model_name("Qwen3-30B-A3B-Q4_K_M.gguf"),
                         "qwen3-30b-a3b")
        self.assertEqual(nh.base_model_name("Qwen3-30B-A3B-NVFP4.gguf"),
                         "qwen3-30b-a3b")

    def test_paths_and_case_fold(self):
        self.assertEqual(nh.base_model_name("/models/QWEN3-30B-A3B-q8_0.GGUF"),
                         "qwen3-30b-a3b")

    def test_same_base_across_quants(self):
        a = nh.base_model_name("Model-X-Q4_K_M.gguf")
        b = nh.base_model_name("Model-X-NVFP4.gguf")
        self.assertEqual(a, b)


class Hint(unittest.TestCase):
    def test_blackwell_with_a_published_file_hints(self):
        r = nh.hint("RTX 5090", (12, 0), "Qwen3-30B-A3B-Q4_K_M.gguf", "Q4_K_M",
                    published_nvfp4_files=["Qwen3-30B-A3B-NVFP4.gguf"])
        self.assertTrue(r["hint"])
        self.assertEqual(r["file"], "Qwen3-30B-A3B-NVFP4.gguf")
        self.assertEqual(r["label"], "changes output")
        self.assertEqual(r["caveat"], nh.CAVEAT)
        self.assertIn("prompt speed", r["reason"])
        self.assertIn("decode win is not established", r["reason"])
        self.assertIn("quality comparison", r["reason"])
        self.assertIn("never", r)

    def test_non_blackwell_gets_no_hint_with_the_reason(self):
        r = nh.hint("RTX 4090", (8, 9), "Qwen3-30B-A3B-Q4_K_M.gguf", "Q4_K_M",
                    published_nvfp4_files=["Qwen3-30B-A3B-NVFP4.gguf"])
        self.assertFalse(r["hint"])
        self.assertIn("Blackwell", r["reason"])
        self.assertIn("8, 9", r["reason"])

    def test_no_published_file_means_no_hint(self):
        r = nh.hint("RTX 5090", (12, 0), "Qwen3-30B-A3B-Q4_K_M.gguf", "Q4_K_M")
        self.assertFalse(r["hint"])
        self.assertIn("no published NVFP4 file", r["reason"])

    def test_a_different_base_model_does_not_match(self):
        r = nh.hint("RTX 5090", (12, 0), "Qwen3-30B-A3B-Q4_K_M.gguf", "Q4_K_M",
                    published_nvfp4_files=["Llama-3-8B-NVFP4.gguf",
                                           "Qwen3-30B-A3B-Instruct-NVFP4.gguf"])
        self.assertFalse(r["hint"])

    def test_already_nvfp4_gets_no_hint(self):
        r = nh.hint("RTX 5090", (12, 0), "Qwen3-30B-A3B-NVFP4.gguf", "NVFP4",
                    published_nvfp4_files=["Qwen3-30B-A3B-NVFP4.gguf"])
        self.assertFalse(r["hint"])
        self.assertIn("already is NVFP4", r["reason"])

    def test_bad_inputs_rejected(self):
        for args in (("RTX 5090", (12, 0), "", "Q4_K_M"),
                     ("RTX 5090", (12, 0), "m.gguf", ""),
                     ("RTX 5090", (12, 0), None, "Q4_K_M")):
            with self.assertRaises(ValueError):
                nh.hint(*args)


if __name__ == "__main__":
    unittest.main()
