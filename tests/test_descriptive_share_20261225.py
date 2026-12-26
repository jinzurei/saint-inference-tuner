import json
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from saint_observer import share_card, share_profile  # noqa: E402


class DescriptiveShareTests(unittest.TestCase):
    def sample(self):
        return {
            "model": "glimmer-1.5-30b",
            "weights": "q6",
            "context": 262144,
            "engine": "mlx-vlm",
            "prefill_step": 2048,
            "draft": "dflash",
            "block": 4,
            "reuse": "exact",
            "peak_gb": 32.83,
            "cold_ttft_s": 992,
            "warm_ttft_s": 0.16,
        }

    def test_mlx_vlm_is_allowed_and_descriptive_context_can_exceed_131072(self):
        self.assertIn("mlx-vlm", share_profile.ALLOWED_ENGINES)
        clean = share_profile.validate_descriptive_profile(self.sample())
        self.assertEqual(clean["context"], 262144)
        self.assertEqual(clean["label"], "descriptive, not applied")

    def test_context_above_descriptive_cap_is_rejected(self):
        data = self.sample()
        data["context"] = 1048577
        with self.assertRaises(share_profile.ShareProfileError):
            share_profile.validate_descriptive_profile(data)

    def test_unknown_descriptive_key_is_rejected(self):
        data = self.sample()
        data["secret_path"] = "nope"
        with self.assertRaises(share_profile.ShareProfileError):
            share_profile.validate_descriptive_profile(data)

    def test_render_shows_cold_warm_and_peak(self):
        text = share_profile.render_descriptive_profile(
            share_profile.validate_descriptive_profile(self.sample()))
        self.assertIn("descriptive, not applied", text)
        self.assertIn("Cold TTFT: 992.0 s", text)
        self.assertIn("Warm TTFT: 0.16 s", text)
        self.assertIn("Peak memory: 32.83 GB", text)

    def test_card_lines_include_descriptive_measurements(self):
        profile = {
            "engine": "mlx-vlm", "context_length": 262144, "quant_label": "q6",
            "gpu_layers": 0, "load_mode": "descriptive", "kv_cache_k": "f16",
            "kv_cache_v": "f16", "stock_only": True, "opt_in_flags": [],
            "cpu_layers": 0, "descriptive": True, "cold_ttft_s": 992.0,
            "warm_ttft_s": 0.16, "peak_gb": 32.83,
        }
        lines = share_card.card_lines(profile, [], False)
        joined = "\n".join(lines)
        self.assertIn("descriptive, not applied", joined)
        self.assertIn("Cold TTFT", joined)
        self.assertIn("Warm TTFT", joined)
        self.assertIn("Peak memory", joined)
