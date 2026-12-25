"""Tests for saint_observer.output_labels. Label arithmetic on
caller-supplied lists; nothing is measured, applied, written, or deleted.
"""
import math
import unittest

from saint_observer import knobs
from saint_observer import output_labels as ol
from saint_observer import basalt_tune, engine_recommender, update2_findings
from saint_observer.engines import catalog as engine_catalog


class HiddenUnlessOptedIn(unittest.TestCase):
    def test_default_hides_every_changes_output_option(self):
        opts = ol.options()
        self.assertTrue(opts)
        for o in opts:
            self.assertFalse(o["label"].startswith("changes output"), o)
        self.assertEqual([o for o in opts if o["name"] in
                          ("cache_type_k", "cache_type_v", "loop_kv_sharing",
                           "quant_file")], [])

    def test_opt_in_shows_them_with_the_label(self):
        opts = ol.options(include_output_changing=True)
        by_name = dict((o["name"], o) for o in opts)
        for name in ("cache_type_k", "cache_type_v", "loop_kv_sharing",
                     "quant_file"):
            self.assertIn(name, by_name)
            self.assertEqual(by_name[name]["label"], "changes output")

    def test_loop_kv_sharing_is_not_in_these_builds(self):
        opts = ol.options(include_output_changing=True)
        loop = next(o for o in opts if o["name"] == "loop_kv_sharing")
        self.assertFalse(loop["available"])
        self.assertEqual(loop["note"], "not in these builds")

    def test_kv_quant_note_names_f16_as_neutral(self):
        opts = ol.options(include_output_changing=True)
        ctk = next(o for o in opts if o["name"] == "cache_type_k")
        self.assertIn("f16", ctk["note"])
        self.assertIn("--cache-type-k", ctk["flags"])

    def test_neutral_options_gain_no_delta(self):
        opts = ol.options(baseline_tokens=[1, 2], candidate_tokens=[1, 2])
        for o in opts:
            self.assertNotIn("quality_delta", o)


class Agreements(unittest.TestCase):
    def test_prefix_agreement(self):
        self.assertAlmostEqual(ol.prefix_agreement([1, 2, 3], [1, 2, 9]), 2 / 3.0)
        self.assertEqual(ol.prefix_agreement([], []), 1.0)
        self.assertEqual(ol.prefix_agreement([1], []), 0.0)

    def test_positionwise_agreement(self):
        self.assertAlmostEqual(
            ol.positionwise_agreement([1, 2, 3, 4], [1, 9, 3, 9]), 0.5)
        self.assertEqual(ol.positionwise_agreement([1, 2], []), 0.0)
        self.assertEqual(ol.positionwise_agreement([], []), 1.0)

    def test_mean_kl(self):
        p = [{"a": 0.5, "b": 0.5}, {"a": 1.0}]
        q = [{"a": 0.5, "b": 0.5}, {"a": 0.5, "b": 0.5}]
        got = ol.mean_kl(p, q)
        self.assertAlmostEqual(got, (0.0 + math.log(2.0)) / 2.0)

    def test_mean_kl_infinite_when_candidate_forbids_a_token(self):
        p = [{"a": 0.5}]
        q = [{"b": 1.0}]
        self.assertEqual(ol.mean_kl(p, q), math.inf)

    def test_mean_kl_none_without_probs(self):
        self.assertIsNone(ol.mean_kl([], []))

    def test_quality_delta_shape(self):
        d = ol.quality_delta([1, 2, 3], [1, 2, 9],
                             baseline_probs=[{"a": 1.0}],
                             candidate_probs=[{"a": 1.0}])
        self.assertEqual(set(d), {"prefix_agreement",
                                  "positionwise_agreement", "mean_kl"})
        self.assertEqual(d["mean_kl"], 0.0)
        d2 = ol.quality_delta([1], [2])
        self.assertIsNone(d2["mean_kl"])


class DeltaOnOptions(unittest.TestCase):
    def test_shown_output_changing_options_carry_the_delta(self):
        opts = ol.options(include_output_changing=True,
                          baseline_tokens=[1, 2, 3],
                          candidate_tokens=[1, 2, 9])
        for o in opts:
            if o["label"] == "changes output" and o.get("available", True):
                self.assertIn("quality_delta", o, o["name"])
                self.assertAlmostEqual(o["quality_delta"]["prefix_agreement"],
                                       2 / 3.0)

    def test_unavailable_options_get_no_delta(self):
        opts = ol.options(include_output_changing=True,
                          baseline_tokens=[1], candidate_tokens=[1])
        loop = next(o for o in opts if o["name"] == "loop_kv_sharing")
        self.assertNotIn("quality_delta", loop)


class DefaultProposalRefusal(unittest.TestCase):
    def test_refuses_changes_output_options(self):
        proposal = []
        ctk = knobs.knob("cache_type_k")
        with self.assertRaises(ol.OutputChangingRefused):
            ol.put_default(proposal, ctk)
        self.assertEqual(proposal, [])

    def test_refuses_the_extra_output_changing_options(self):
        for extra in (ol.LOOP_KV_SHARING, ol.QUANT_FILE):
            with self.assertRaises(ol.OutputChangingRefused):
                ol.put_default([], extra)

    def test_accepts_output_neutral_options(self):
        proposal = []
        k = knobs.knob("threads")
        out = ol.put_default(proposal, k)
        self.assertIs(out, proposal)
        self.assertEqual(proposal, [k])

    def test_refusal_is_a_value_error(self):
        self.assertTrue(issubclass(ol.OutputChangingRefused, ValueError))


class OptionRowOutputLabels(unittest.TestCase):
    @staticmethod
    def _assert_output_label(test, row, name):
        label = row.get("output_label", row.get("label"))
        test.assertIsInstance(label, str, name)
        test.assertTrue(
            label == "lossless" or "changes output" in label
            or "advice only" in label,
            "%s has unapproved output label %r" % (name, label))

    def test_all_option_rows_have_output_labels(self):
        machine = {"gpu_name": "NVIDIA Blackwell", "vram_mb": 32768,
                   "ram_mb": 65536, "compute_cap": "12.0",
                   "platform": "linux"}
        model = {"file_name": "Qwen4-35B-A3B-Q4_K_M.gguf",
                 "architecture": "qwen4exp", "quant": "Q4_K_M",
                 "file_size": 30 * 2 ** 30}
        advice_cases = [
            (machine, model, None),
            ({}, {"file_name": "Qwen3-8B-Q4_K_M.gguf"},
             ["Qwen3-0.6B-Q4_K_M.gguf"]),
            ({}, {"file_name": "Qwen3-30B-A3B-Q4_K_M.gguf"}, None),
            ({"vram_mb": 16384, "pcie_width": 8}, {}, None),
        ]
        for advice_machine, advice_model, files in advice_cases:
            for row in engine_recommender.advice_rows(
                    advice_machine, advice_model, available_files=files):
                self._assert_output_label(self, row, row["id"])
        for row in update2_findings.VERIFIED_LAPLACE_ROWS:
            self._assert_output_label(self, row, row["id"])
        for row in update2_findings.BASALT_ROWS:
            self._assert_output_label(self, row, row["id"])
        for row in update2_findings.BASALT_KNOB_SWEEP_ROWS:
            self._assert_output_label(self, row, row["config"])
        for row in update2_findings.NEAR_OPTIMAL_ROWS:
            self._assert_output_label(self, row, row["source"])
        for row in update2_findings.MOE_CACHE_MIB_ROWS["rows"]:
            self._assert_output_label(self, row, row["engine"])
        self._assert_output_label(self, update2_findings.INKLING_AUTOFIT_ROW,
                                  update2_findings.INKLING_AUTOFIT_ROW["id"])
        for row in update2_findings.INKLING_AUTOFIT_ROW["rows"]:
            self._assert_output_label(self, row, row["config"])
        for row in basalt_tune.KNOBS:
            self._assert_output_label(self, row, row["name"])
        for row in engine_catalog.CATALOG:
            self._assert_output_label(self, row, row["name"])

    def test_rendered_measured_top1_percentages_use_top1_format(self):
        findings_text = update2_findings.render_text()
        for row in update2_findings.BASALT_ROWS:
            if row.get("top1_pct") is not None:
                rendered = "top-1 %.1f%%" % row["top1_pct"]
                self.assertIn(rendered, findings_text)

        machine = {"gpu_name": "NVIDIA Blackwell", "vram_mb": 32768,
                   "ram_mb": 65536, "compute_cap": "12.0",
                   "platform": "linux"}
        model = {"file_name": "Qwen4-35B-A3B-Q4_K_M.gguf",
                 "architecture": "qwen4exp", "quant": "Q4_K_M",
                 "file_size": 30 * 2 ** 30}
        result = engine_recommender.recommend(
            machine, model, detected=[], include_timing_plan=False)
        for row in update2_findings.BASALT_ROWS:
            if row.get("top1_pct") is not None:
                self.assertIn("top-1 %.1f%%" % row["top1_pct"],
                              result["text"])
        for row in result["advice_rows"]:
            self._assert_output_label(self, row, row["id"])


if __name__ == "__main__":
    unittest.main()
