"""Autofit mmap-streamed CPU experts: fit logic and rendering."""
import io
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from saint_observer import autofit, autofit_cli

GIB = autofit.GIB
QWEN4 = "/home/jin/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf"


def facts(n_layers=40, expert_gib=0.454, other_gib=15.36, host_gib=13.38,
          active_share=8 / 256.0):
    return {"name": "fake-moe.gguf", "path": "fake", "file_bytes": 0,
            "other_bytes": other_gib * GIB, "host_table_bytes": host_gib * GIB,
            "active_share": active_share,
            "layers": [{"index": i, "expert_bytes": expert_gib * GIB, "passes": 1}
                       for i in range(n_layers)],
            "looped": False, "loop": {"start": None, "end": None, "count": None},
            "kv": {"layers": 40, "kv_heads": 2, "head_dim": 256, "guessed": False}}


def spec(n):
    return {"style": "--n-cpu-moe", "cpu_layers": list(range(n)), "n_cpu_moe": n,
            "kv": "f16", "context": 8192, "load_mode": "mmap", "batch": None}


class StreamedFit(unittest.TestCase):
    def test_strict_check_unchanged_and_streamed_check_fits(self):
        strict = autofit.evaluate(facts(), spec(22), 16303, 10)
        self.assertFalse(strict["fits"])
        self.assertFalse(strict["streamed"])
        streamed = autofit.evaluate(facts(), spec(22), 16303, 10, streaming=True)
        self.assertTrue(streamed["fits"], streamed["reasons"])
        self.assertTrue(streamed["streamed"])
        self.assertEqual(streamed["stream_note"], autofit.STREAM_NOTE)
        self.assertAlmostEqual(streamed["page_cache_share"], 0.2, places=2)
        self.assertLess(streamed["vram_mib"], strict["vram_mib"])

    def test_cap_below_base_never_streams(self):
        ev = autofit.evaluate(facts(), spec(22), 16303, 7.5, streaming=True)
        self.assertFalse(ev["fits"])

    def test_small_cache_share_not_claimed(self):
        ev = autofit.evaluate(facts(), spec(40), 16303, 10, streaming=True)
        self.assertFalse(ev["streamed"])
        self.assertFalse(ev["fits"])

    def test_dio_and_none_keep_strict_ram_rule(self):
        for mode in ("dio", "none"):
            s = dict(spec(30), load_mode=mode)
            ev = autofit.evaluate(facts(), s, 16303, 9, streaming=True)
            self.assertFalse(ev["streamed"], mode)

    def test_plan_keeps_strict_answer_and_leads_lossless(self):
        plan = autofit.plan(facts(), 16303, 10)
        self.assertTrue(plan["fits"])
        self.assertFalse(plan["strict"]["fits"])
        self.assertIsNone(plan["lossless_top"]["kv_label"])
        text = "\n".join(autofit.render_plan(plan))
        self.assertNotIn("strict answer", text)
        launch = [l for l in text.splitlines() if "launch line" in l][0]
        self.assertNotIn("-ctk", launch)
        tech = "\n".join(autofit.render_plan(plan, technical=True))
        self.assertIn("strict answer", tech)
        self.assertIn("does not fit in any layout Saint tried", tech)

    def test_streaming_off_is_the_old_answer(self):
        plan = autofit.plan(facts(), 16303, 10, streaming=False)
        self.assertFalse(plan["fits"])
        self.assertIsNone(plan["strict"])

    def test_active_share_from_header(self):
        self.assertEqual(autofit._active_share({"x.expert_count": 256, "x.expert_used_count": 8}), 8 / 256.0)
        self.assertIsNone(autofit._active_share({"x.expert_count": 256}))
        self.assertIsNone(autofit._active_share({"x.expert_count": 4, "x.expert_used_count": 8}))

    def test_host_tables_kept_in_host_memory(self):
        streamed = autofit.evaluate(facts(), spec(22), 16303, 10, streaming=True)
        strict = autofit.evaluate(facts(), spec(22), 16303, 10)
        # host tables are out of the GPU when streamed
        self.assertLess(streamed["vram_mib"], strict["vram_mib"])


@unittest.skipUnless(os.path.isfile(QWEN4), "qwen4 GGUF not on this machine")
class RealQwen4(unittest.TestCase):
    def test_cli_reports_a_streamed_lossless_fit_with_strict_detail(self):
        out, err = io.StringIO(), io.StringIO()
        args = types.SimpleNamespace(model=QWEN4, vram_mib=16303, cap_gib=10,
                                     total_ram_mib=None, context=None, technical=True)
        rc = autofit_cli.cmd_autofit(args, sensor={"os": "linux", "features": {}}, out=out, err=err)
        text = out.getvalue()
        self.assertEqual(rc, 0, err.getvalue())
        self.assertIn("auto-fit plan for Qwen4-35B-A3B-Q4_K_M.gguf", text)
        self.assertIn("streamed fit", text)
        self.assertIn("strict answer", text)
        self.assertNotIn("over the limit", text)


if __name__ == "__main__":
    unittest.main()
