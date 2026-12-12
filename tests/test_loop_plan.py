"""Tests for saint_observer.loop_plan.

Synthetic GGUF fixtures come from tests.test_gguf_bytes._build_gguf; temporary
directories are created with tempfile.mkdtemp and left in place.
"""
import os
import tempfile
import unittest

from saint_observer import gguf_bytes as gb
from saint_observer import loop_plan as lp
from tests.test_gguf_bytes import _build_gguf

META_LOOPED = {
    "general.architecture": (8, "inkling2_loop"),
    "inkling2_loop.block_count": (4, 8),
    "inkling2_loop.loop.start": (4, 2),
    "inkling2_loop.loop.end": (4, 4),
    "inkling2_loop.loop.count": (4, 3),
}


def _tensors_looped(n_layer=8, layer_bytes=100):
    """Two tensors per block layer (attention + experts) plus global tensors."""
    tensors = []
    offset = 0
    for i in range(n_layer):
        tensors.append({"name": "blk.%d.attn_k.weight" % i, "dims": [25],
                        "ggml_type": 0, "offset": offset, "size": layer_bytes})
        offset += layer_bytes
        tensors.append({"name": "blk.%d.ffn_up_exps.weight" % i, "dims": [25],
                        "ggml_type": 0, "offset": offset, "size": layer_bytes})
        offset += layer_bytes
    tensors.append({"name": "token_embd.weight", "dims": [25], "ggml_type": 0,
                    "offset": offset, "size": layer_bytes})
    tensors.append({"name": "output.weight", "dims": [25], "ggml_type": 0,
                    "offset": offset + layer_bytes, "size": layer_bytes})
    return tensors


def _layer_inputs(passes, nbytes=100, n=8):
    return [{"index": i, "bytes": nbytes, "passes": passes[i]} for i in range(n)]


class LayerIndex(unittest.TestCase):
    def test_blk_names(self):
        self.assertEqual(lp.layer_index("blk.7.ffn_up_exps.weight"), 7)
        self.assertEqual(lp.layer_index("blk.0.attn_k.weight"), 0)
        self.assertIsNone(lp.layer_index("token_embd.weight"))
        self.assertIsNone(lp.layer_index("blkx.3.attn.weight"))


class LoopReport(unittest.TestCase):
    def _report(self):
        d = tempfile.mkdtemp(prefix="saint-loopplan-report-")
        path = os.path.join(d, "looped.gguf")
        _build_gguf(path, META_LOOPED, _tensors_looped())
        return lp.loop_report(gb.parse_gguf(path))

    def test_physical_vs_logical(self):
        r = self._report()
        self.assertTrue(r["looped"])
        self.assertEqual(r["source"], "architecture")
        self.assertEqual(r["physical_layers"], 8)
        # logical = 8 physical + (3-1) passes x core width 2
        self.assertEqual(r["logical_layers"], 12)
        self.assertEqual(r["loop"], {"start": 2, "end": 4, "count": 3})

    def test_passes_per_layer(self):
        r = self._report()
        self.assertEqual(r["passes"][0], 1)
        self.assertEqual(r["passes"][1], 1)
        self.assertEqual(r["passes"][2], 3)
        self.assertEqual(r["passes"][3], 3)
        self.assertEqual(r["passes"][7], 1)

    def test_bytes_per_layer_and_global(self):
        r = self._report()
        self.assertEqual(r["bytes_per_layer"][0], 200)
        self.assertEqual(r["bytes_per_layer"][7], 200)
        self.assertEqual(r["global_bytes"], 200)  # embedding + output head

    def test_duplicate_ranges_deduped_per_layer(self):
        d = tempfile.mkdtemp(prefix="saint-loopplan-dup-")
        path = os.path.join(d, "dup.gguf")
        tensors = [
            {"name": "blk.0.ffn_up_exps.weight", "dims": [25], "ggml_type": 0,
             "offset": 0, "size": 100},
            {"name": "blk.0.ffn_down_exps.weight", "dims": [25], "ggml_type": 0,
             "offset": 0, "size": 100},
        ]
        _build_gguf(path, META_LOOPED, tensors)
        r = lp.loop_report(gb.parse_gguf(path))
        self.assertEqual(r["bytes_per_layer"][0], 100)

    def test_not_looped(self):
        d = tempfile.mkdtemp(prefix="saint-loopplan-plain-")
        path = os.path.join(d, "plain.gguf")
        meta = {"general.architecture": (8, "qwen2"), "qwen2.block_count": (4, 4)}
        _build_gguf(path, meta, _tensors_looped(n_layer=4))
        r = lp.loop_report(gb.parse_gguf(path))
        self.assertFalse(r["looped"])
        self.assertEqual(r["logical_layers"], 4)
        self.assertTrue(all(p == 1 for p in r["passes"].values()))


class DuplicateCacheReport(unittest.TestCase):
    def test_flagged_with_advice(self):
        log = "load ok\nhost: 8182.27 MiB for 28188.00 MiB of experts\n"
        out = lp.duplicate_cache_report(log)
        self.assertTrue(out["duplicate_cache"])
        self.assertIn("#33130", out["advice"])
        self.assertIn("never patches", out["advice"])

    def test_not_flagged(self):
        out = lp.duplicate_cache_report("host: 20000.00 MiB for 21000.00 MiB of experts")
        self.assertFalse(out["duplicate_cache"])
        self.assertNotIn("#33130", out["advice"])

    def test_no_match(self):
        self.assertIsNone(lp.duplicate_cache_report("nothing here"))

    def test_last_hit_kept(self):
        log = ("host: 8182.27 MiB for 28188.00 MiB of experts\n"
               "host: 100.00 MiB for 100.00 MiB of experts\n")
        out = lp.duplicate_cache_report(log)
        self.assertFalse(out["duplicate_cache"])


class ResidencyPlan(unittest.TestCase):
    def test_looped_core_first(self):
        # core layers 2,3 run 3 passes; budget fits only the two core layers
        passes = [1, 1, 3, 3, 1, 1, 1, 1]
        plan = lp.residency_plan(_layer_inputs(passes), 250)
        self.assertEqual(plan["resident_indices"], [2, 3])
        self.assertEqual(plan["cpu_indices"], [0, 1, 4, 5, 6, 7])
        self.assertAlmostEqual(plan["resident_fraction"], 0.25)
        self.assertEqual(plan["argv_style"], "-ot")
        self.assertEqual(plan["argv"][0], "-ot")
        self.assertIn(r"blk\.0\.ffn_", plan["argv"][1])
        self.assertTrue(plan["argv"][1].endswith("=CPU"))
        # every comma-separated entry is a full <pattern>=CPU pair (llama.cpp -ot syntax)
        for entry in plan["argv"][1].split(","):
            self.assertTrue(entry.endswith("=CPU"), entry)
            self.assertEqual(entry.count("="), 1, entry)

    def test_suffix_uses_n_cpu_moe(self):
        # loop core at the end; resident set is a contiguous suffix
        passes = [1, 1, 1, 1, 2, 2, 2, 2]
        plan = lp.residency_plan(_layer_inputs(passes), 400)
        self.assertEqual(plan["resident_indices"], [4, 5, 6, 7])
        self.assertEqual(plan["argv"], ["--n-cpu-moe", "4"])
        self.assertAlmostEqual(plan["resident_fraction"], 0.5)

    def test_empty_budget_keeps_all_on_cpu(self):
        passes = [1, 1, 3, 3, 1, 1, 1, 1]
        plan = lp.residency_plan(_layer_inputs(passes), 0)
        self.assertEqual(plan["resident_indices"], [])
        self.assertEqual(plan["argv"], ["--cpu-moe"])
        self.assertEqual(plan["resident_fraction"], 0.0)

    def test_scores_follow_passes(self):
        passes = [1, 3]
        plan = lp.residency_plan(_layer_inputs(passes, n=2), 1000)
        self.assertAlmostEqual(plan["scores"][0], 1.0)
        self.assertAlmostEqual(plan["scores"][1], 3.0)
        self.assertIn("whole physical layers", plan["note"])

    def test_bytes_read_override(self):
        layers = [{"index": 0, "bytes": 100, "passes": 1},
                  {"index": 1, "bytes": 100, "passes": 1}]
        plan = lp.residency_plan(layers, 200, bytes_read_per_pass=50)
        self.assertAlmostEqual(plan["scores"][0], 0.5)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            lp.residency_plan([{"index": 0, "bytes": 0, "passes": 1}], 100)
        with self.assertRaises(ValueError):
            lp.residency_plan([{"index": 0, "bytes": 100, "passes": 0}], 100)
        with self.assertRaises(ValueError):
            lp.residency_plan([{"index": 0, "bytes": 100, "passes": 1},
                               {"index": 0, "bytes": 100, "passes": 1}], 100)
        with self.assertRaises(ValueError):
            lp.residency_plan(_layer_inputs([1, 1], n=2), -1)


class Agreement(unittest.TestCase):
    def test_per_position_and_prefix(self):
        draft = [[1, 2, 3, 4], [10, 20, 30, 40]]
        full = [[1, 2, 3, 4], [10, 20, 99, 40]]
        a = lp.agreement(draft, full)
        self.assertEqual(a["per_position"][0], 1.0)
        self.assertEqual(a["per_position"][2], 0.5)
        self.assertAlmostEqual(a["overall"], 0.875)
        self.assertEqual(a["prefix_len_mean"], 3.0)
        self.assertAlmostEqual(a["prefix_ratio"], 0.75)
        self.assertEqual(a["n_runs"], 2)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            lp.agreement([[1]], [[1], [2]])
        with self.assertRaises(ValueError):
            lp.agreement([], [])
        with self.assertRaises(ValueError):
            lp.agreement([[]], [[]])


class RecommendDraftPasses(unittest.TestCase):
    def test_recommended_above_threshold(self):
        a = {"overall": 0.94, "per_position": [0.94], "prefix_len_mean": 1.0,
             "prefix_ratio": 1.0, "n_runs": 1}
        r = lp.recommend_draft_passes(a, threshold=0.90, proposed_p=1)
        self.assertTrue(r["recommend"])
        self.assertEqual(r["p"], 1)
        self.assertEqual(r["label"], "draft only, every kept token verified at full depth")

    def test_fallback_below_threshold(self):
        a = {"overall": 0.5, "per_position": [0.5], "prefix_len_mean": 0.0,
             "prefix_ratio": 0.0, "n_runs": 1}
        r = lp.recommend_draft_passes(a, threshold=0.90, proposed_p=1)
        self.assertFalse(r["recommend"])
        self.assertIsNone(r["p"])
        self.assertIn("n-gram", r["reason"])
        self.assertEqual(r["label"], "draft only, every kept token verified at full depth")

    def test_bad_inputs(self):
        a = {"overall": 0.9}
        with self.assertRaises(ValueError):
            lp.recommend_draft_passes(a, threshold=0.0)
        with self.assertRaises(ValueError):
            lp.recommend_draft_passes(a, threshold=0.9, proposed_p=0)


class LoopedKSet(unittest.TestCase):
    def test_looped_trims(self):
        ks, reason = lp.looped_k_set(True)
        self.assertEqual(ks, (0, 1, 2, 3))
        self.assertIn("looped", reason)

    def test_not_looped_keeps_default(self):
        ks, reason = lp.looped_k_set(False)
        self.assertEqual(ks, (0, 1, 2, 3, 4, 5, 7))
        self.assertIn("not looped", reason)

    def test_custom_k_set(self):
        ks, _ = lp.looped_k_set(True, k_set=(0, 1, 5))
        self.assertEqual(ks, (0, 1))

    def test_k_set_usable_by_policy(self):
        from saint_observer import spec_policy
        ks, _ = lp.looped_k_set(True)
        pol = spec_policy.KPolicy(k_set=ks)
        self.assertIn(pol.best(), ks)


if __name__ == "__main__":
    unittest.main()
