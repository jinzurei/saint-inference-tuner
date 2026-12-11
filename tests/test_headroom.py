"""Tests for saint_observer.headroom. Pure arithmetic; nothing is measured,
written, or deleted.
"""
import unittest

from saint_observer import headroom as hr

MIB = 1 << 20


class KvMath(unittest.TestCase):
    def test_kv_bytes_per_token(self):
        # 28 layers, 4 KV heads, 128 head dim, f16: K and V.
        got = hr.kv_bytes_per_token(28, 4, 128, "f16")
        self.assertEqual(got, 2 * 28 * 4 * 128 * 2)

    def test_kv_bytes_per_token_numeric_type(self):
        self.assertEqual(hr.kv_bytes_per_token(2, 2, 64, 4),
                         hr.kv_bytes_per_token(2, 2, 64, "f32"))

    def test_kv_type_names(self):
        self.assertAlmostEqual(hr.kv_type_bytes("q8_0"), 34 / 32.0)
        self.assertEqual(hr.kv_type_bytes("bf16"), 2)
        self.assertAlmostEqual(hr.kv_type_bytes("q4_0"), 18 / 32.0)
        with self.assertRaises(ValueError):
            hr.kv_type_bytes("not_a_type")
        with self.assertRaises(ValueError):
            hr.kv_type_bytes(0)
        with self.assertRaises(ValueError):
            hr.kv_type_bytes(True)

    def test_bad_dimensions_rejected(self):
        for bad in (0, -1, 2.5, True):
            with self.assertRaises(ValueError):
                hr.kv_bytes_per_token(bad, 4, 128, "f16")


class KnownSizes(unittest.TestCase):
    def test_qwen4_dflash2_q8_0_is_jins_file(self):
        self.assertEqual(hr.QWEN4_DFLASH2_Q8_0_BYTES, 431124160)

    def test_fp4_hint_range(self):
        lo, hi = hr.QWEN4_DFLASH2_FP4_MIB_RANGE
        self.assertEqual((lo, hi), (211, 223))
        self.assertLess(lo * MIB, hr.QWEN4_DFLASH2_Q8_0_BYTES)


class Check(unittest.TestCase):
    def _plenty(self, **kw):
        # 16 GB card, 8 GB free after model + KV: comfortably fits the
        # Q8_0 DFlash2 draft, a 256 MiB draft buffer, a 512 MiB verify
        # buffer, and the default margin.
        args = dict(free_vram_bytes=8192 * MIB,
                    draft_weights_bytes=hr.QWEN4_DFLASH2_Q8_0_BYTES,
                    draft_kv_bytes=256 * MIB,
                    verify_buffer_bytes=512 * MIB)
        args.update(kw)
        return hr.check(**args)

    def test_offered_when_it_fits(self):
        r = self._plenty()
        self.assertTrue(r["offered"])
        self.assertEqual(r["decision"], "offered")
        self.assertIsInstance(r["reason"], str)
        n = r["numbers"]
        self.assertEqual(n["needed"], n["draft_weights"] + n["draft_kv"]
                         + n["verify_buffer"] + n["safety_margin"])
        self.assertEqual(n["surplus"], n["free_vram"] - n["needed"])
        self.assertGreaterEqual(n["surplus"], 0)

    def test_default_margin_is_512_mib(self):
        r = self._plenty()
        self.assertEqual(r["numbers"]["safety_margin"], 512 * MIB)

    def test_not_offered_when_short(self):
        # The documented trap shape: 9792 MiB free on a 16 GB card does not
        # cover a large draft plus buffers plus margin.
        r = hr.check(free_vram_bytes=9792 * MIB,
                     draft_weights_bytes=9000 * MIB,
                     draft_kv_bytes=512 * MIB,
                     verify_buffer_bytes=512 * MIB)
        self.assertFalse(r["offered"])
        self.assertEqual(r["decision"], "not offered")
        self.assertLess(r["numbers"]["surplus"], 0)
        self.assertIn("short", r["reason"])

    def test_exact_fit_is_offered(self):
        weights = hr.QWEN4_DFLASH2_Q8_0_BYTES
        need = weights + 100 + 200 + hr.DEFAULT_SAFETY_MARGIN_BYTES
        r = hr.check(free_vram_bytes=need, draft_weights_bytes=weights,
                     draft_kv_bytes=100, verify_buffer_bytes=200)
        self.assertTrue(r["offered"])
        self.assertEqual(r["numbers"]["surplus"], 0)

    def test_one_byte_short_is_not_offered(self):
        weights = hr.QWEN4_DFLASH2_Q8_0_BYTES
        need = weights + 100 + 200 + hr.DEFAULT_SAFETY_MARGIN_BYTES
        r = hr.check(free_vram_bytes=need - 1, draft_weights_bytes=weights,
                     draft_kv_bytes=100, verify_buffer_bytes=200)
        self.assertFalse(r["offered"])

    def test_direct_io_regime_not_offered(self):
        r = self._plenty(direct_io=True)
        self.assertFalse(r["offered"])
        self.assertEqual(r["decision"], "not offered")
        self.assertIn("direct I/O", r["reason"])

    def test_page_cache_churn_regime_not_offered(self):
        r = self._plenty(page_cache_churn=True)
        self.assertFalse(r["offered"])
        self.assertIn("page cache", r["reason"])

    def test_custom_margin(self):
        r = hr.check(free_vram_bytes=1000, draft_weights_bytes=100,
                     draft_kv_bytes=100, verify_buffer_bytes=100,
                     safety_margin_bytes=700)
        self.assertTrue(r["offered"])
        r = hr.check(free_vram_bytes=999, draft_weights_bytes=100,
                     draft_kv_bytes=100, verify_buffer_bytes=100,
                     safety_margin_bytes=700)
        self.assertFalse(r["offered"])

    def test_negative_inputs_rejected(self):
        with self.assertRaises(ValueError):
            hr.check(free_vram_bytes=-1, draft_weights_bytes=0,
                     draft_kv_bytes=0, verify_buffer_bytes=0)
        with self.assertRaises(ValueError):
            hr.check(free_vram_bytes=0, draft_weights_bytes=-5,
                     draft_kv_bytes=0, verify_buffer_bytes=0)

    def test_reason_and_numbers_always_present(self):
        for kw in ({}, {"direct_io": True},
                   {"free_vram_bytes": 1, "draft_weights_bytes": 1,
                    "draft_kv_bytes": 1, "verify_buffer_bytes": 1}):
            args = dict(free_vram_bytes=10 * MIB,
                        draft_weights_bytes=MIB,
                        draft_kv_bytes=MIB,
                        verify_buffer_bytes=MIB)
            args.update(kw)
            r = hr.check(**args)
            self.assertIn(r["decision"], ("offered", "not offered"))
            self.assertTrue(r["reason"])
            self.assertIn("needed", r["numbers"])
            self.assertIn("surplus", r["numbers"])


if __name__ == "__main__":
    unittest.main()
