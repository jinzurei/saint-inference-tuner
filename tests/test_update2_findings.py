"""Tests for saint_observer.update2_findings.

These tests check the recorded Update 2 numbers, the --defer-ple advice rule,
the TensorFold-inspired advice hints, the plain-English lay terms, and that the
module source stays free of anything that could touch the machine. Nothing here
deletes, moves or writes anything except one scratch summary.json under a
tempdir that TMPDIR points at, which is left in place on purpose.
"""

import json
import os
import tempfile
import unittest

from saint_observer import hints
from saint_observer import update2_findings as uf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LAY_KEYS = (
    "hint:defer_ple",
    "hint:expert_telemetry",
    "hint:next_layer_prefetch",
    "hint:layer_major_prefill",
)


class TestDeferPleHint(unittest.TestCase):
    def test_applies_for_ik_nvfp4_with_separate_ple_table(self):
        out = uf.defer_ple_hint("ik_llama.cpp", "NVFP4", True)
        self.assertTrue(out["applies"])
        self.assertEqual(out["flag"], "--defer-ple")
        self.assertFalse(out["changes_output"])
        self.assertEqual(out["advice"], hints.ADVICE_ONLY)
        self.assertEqual(out["measured"]["peak_gib"], 8.93)
        self.assertEqual(out["measured"]["resident_after_gib"], 0.07)
        self.assertTrue(out["reason"])
        self.assertIsInstance(out["reason"], str)

    def test_fits_cap_true_and_false_and_none(self):
        applies = uf.defer_ple_hint("ik_llama.cpp", "NVFP4", True)
        self.assertIsNone(applies["fits_cap"])

        roomy = uf.defer_ple_hint("ik_llama.cpp", "NVFP4", True, cgroup_cap_gib=10)
        self.assertTrue(roomy["fits_cap"])

        tight = uf.defer_ple_hint("ik_llama.cpp", "NVFP4", True, cgroup_cap_gib=8)
        self.assertFalse(tight["fits_cap"])

    def test_does_not_apply_for_wrong_engine_quant_or_missing_table(self):
        cases = [
            ("llama.cpp", "NVFP4", True),
            ("ik_llama.cpp", "Q4_K_M", True),
            ("ik_llama.cpp", "NVFP4", False),
        ]
        for engine, quant, table in cases:
            out = uf.defer_ple_hint(engine, quant, table)
            self.assertFalse(out["applies"], (engine, quant, table))
            self.assertTrue(out["reason"])
            self.assertIsInstance(out["reason"], str)
            self.assertNotIn("flag", out)

    def test_bad_caps_raise_value_error(self):
        for bad in (True, "10", 0, -1):
            with self.assertRaises(ValueError):
                uf.defer_ple_hint("ik_llama.cpp", "NVFP4", True, cgroup_cap_gib=bad)

    def test_lay_block_matches_hints(self):
        out = uf.defer_ple_hint("ik_llama.cpp", "NVFP4", True)
        self.assertEqual(out["lay"], hints.lay("hint:defer_ple"))


class TestLayTerms(unittest.TestCase):
    def test_every_lay_key_is_complete(self):
        for key in LAY_KEYS:
            block = hints.lay(key)
            self.assertIsNotNone(block, key)
            for field in ("what", "pros", "cons", "who"):
                self.assertIn(field, block, key)
                self.assertIsInstance(block[field], str, (key, field))
                self.assertGreaterEqual(len(block[field]), hints.LAY_MIN_LEN, (key, field))

    def test_hints_module_reports_no_problems(self):
        self.assertEqual(hints.lay_problems(), [])


class TestTensorFoldHints(unittest.TestCase):
    def test_ids_order_and_content(self):
        items = uf.tensorfold_hints()
        self.assertEqual([item["id"] for item in items], list(uf.TENSORFOLD_HINT_IDS))
        for item in items:
            self.assertEqual(item["advice"], hints.ADVICE_ONLY)
            self.assertFalse(item["changes_output"])
            self.assertIn("Update 3", item["update3_note"])
            lay = item["lay"]
            self.assertIsNotNone(lay, item["id"])
            for field in ("what", "pros", "cons", "who"):
                self.assertIn(field, lay, item["id"])
                self.assertIsInstance(lay[field], str, (item["id"], field))
                self.assertGreaterEqual(len(lay[field]), hints.LAY_MIN_LEN, (item["id"], field))


class TestVerifiedRows(unittest.TestCase):
    def test_ids_groups_and_changes_output(self):
        ids = [row["id"] for row in uf.VERIFIED_LAPLACE_ROWS]
        self.assertEqual(
            ids,
            [
                "base",
                "update1",
                "update2-ik-q4km",
                "nvfp4-llamacpp-ncm12",
                "nvfp4-ik-deferple-ncm14",
                "nvfp4-dflash2-ncm18",
            ],
        )
        by_id = {row["id"]: row for row in uf.VERIFIED_LAPLACE_ROWS}
        self.assertFalse(by_id["base"]["changes_output"])
        self.assertFalse(by_id["update1"]["changes_output"])
        for row_id in (
            "update2-ik-q4km",
            "nvfp4-llamacpp-ncm12",
            "nvfp4-ik-deferple-ncm14",
            "nvfp4-dflash2-ncm18",
        ):
            self.assertTrue(by_id[row_id]["changes_output"], row_id)
        for row_id in ("base", "update1", "update2-ik-q4km"):
            self.assertEqual(by_id[row_id]["group"], "same-file", row_id)
        for row_id in (
            "nvfp4-llamacpp-ncm12",
            "nvfp4-ik-deferple-ncm14",
            "nvfp4-dflash2-ncm18",
        ):
            self.assertEqual(by_id[row_id]["group"], "engine-swap", row_id)

    def test_exact_numbers(self):
        by_id = {row["id"]: row for row in uf.VERIFIED_LAPLACE_ROWS}
        expected = {
            "base": (33.7, 331.0, None),
            "update1": (38.09, 471.1, None),
            "update2-ik-q4km": (63.47, 1014.2, 63.46),
            "nvfp4-llamacpp-ncm12": (55.99, 1233.5, 57.39),
            "nvfp4-ik-deferple-ncm14": (59.03, 1008.7, 59.10),
            "nvfp4-dflash2-ncm18": (49.36, 472.6, 69.43),
        }
        for row_id, (decode, prefill, svgjs) in expected.items():
            row = by_id[row_id]
            self.assertEqual(row["decode_tps"], decode, row_id)
            self.assertEqual(row["long_prefill_tps"], prefill, row_id)
            self.assertEqual(row["svgjs_tps"], svgjs, row_id)


class TestSpeedups(unittest.TestCase):
    def test_speedup_values(self):
        out = uf.speedups()
        self.assertEqual(out["u2_vs_u1_decode_pct"], 66.6)
        self.assertEqual(out["u2_vs_u1_prefill_x"], 2.15)
        self.assertEqual(out["u2_vs_base_decode_pct"], 88.3)
        self.assertEqual(out["u2_vs_base_prefill_x"], 3.06)
        self.assertEqual(out["nvfp4_prefill_vs_u1_x"], 2.62)
        self.assertEqual(out["dflash2_svgjs_vs_ik_pct"], 9.4)


class TestCheckAgainstBench(unittest.TestCase):
    def test_missing_bench_files_are_not_a_problem_when_lenient(self):
        self.assertEqual(uf.check_against_bench(ROOT), [])

    def test_mismatched_summary_is_reported(self):
        tmpdir = os.environ.get("TMPDIR") or tempfile.gettempdir()
        root = tempfile.mkdtemp(dir=tmpdir)
        base = uf._row_by_id("base")
        rel = base["source"]
        target = os.path.join(root, rel)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8") as handle:
            json.dump(
                {"decode_tps_median_all": 30.0, "prompt_tps_median_long": 331.0},
                handle,
            )
        problems = uf.check_against_bench(root)
        self.assertTrue(problems)
        self.assertTrue(
            any("base" in text for text in problems),
            problems,
        )
        self.assertTrue(
            any("decode_tps_median_all" in text for text in problems),
            problems,
        )


class TestRendering(unittest.TestCase):
    def test_render_text_content(self):
        text = uf.render_text()
        for needle in (
            "--defer-ple",
            "changes output",
            "what:",
            "pros:",
            "cons:",
            "who it suits:",
            "Update 2 bounded evidence (not accepted yet)",
            "22, 23, 24: Saint-spec identity (bounded, not accepted) (not accepted yet)",
            "33: Looped-model storage A/B (bounded, not accepted) (not accepted yet)",
            "35: Adapter for fawn's engine (bounded smoke test, not accepted) (not accepted yet)",
            "roadmap: Roadmap bounded status (not accepted as complete) (not accepted yet)",
            "not a completed general identity claim; not a speedup claim",
            "not a speed win",
            "not a speed claim; not an identity claim",
            "not a speedup claim; not a llama.cpp ternary integration; not engine runtime pooling",
        ):
            self.assertIn(needle, text)
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)

    def test_as_json_keys(self):
        data = json.loads(uf.as_json())
        for key in ("rows", "speedups", "defer_ple", "tensorfold_hints", "bounded_open_evidence"):
            self.assertIn(key, data)


class TestStackView(unittest.TestCase):
    def test_recorded_pieces_ratios_and_labels(self):
        rows = {row["id"]: row for row in uf.build_stack_rows()}
        expected = {
            "u2-nodraft-decode": (39.74, 1.04, "lossless"),
            "u2-nodraft-long-prefill": (469.6, 1.00, "lossless"),
            "ik-q4km-decode": (63.47, 1.67, "changes output"),
            "ik-q4km-long-prefill": (1014.2, 2.15, "changes output"),
            "basalt-nvfp4-long-prefill": (1780.0, 3.78, "changes output"),
            "basalt-stq-structured": (400.0, 10.50, "changes output"),
            "basalt-stq-decode": (328.2, 8.62, "changes output"),
            "basalt-stq-svgjs-spec12": (325.7, 8.55, "changes output"),
        }
        for row_id, (value, ratio, label) in expected.items():
            row = rows[row_id]
            self.assertEqual(row["value"], value, row_id)
            self.assertEqual(row["ratio"], ratio, row_id)
            self.assertEqual(row["label"], label, row_id)
            self.assertEqual(row["unit"], "tok/s", row_id)
            self.assertEqual(row["u1_unit"], "tok/s", row_id)
            self.assertIn("Update 1", row["u1_comparison"], row_id)

        conc = rows["basalt-stq-concurrent-4"]
        self.assertEqual(conc["piece"], "concurrent aggregate")
        self.assertIsNone(conc["ratio"])
        self.assertIsNone(conc["u1_value"])
        self.assertIn("608.7", conc["measured"])
        self.assertIn("155", conc["measured"])
        self.assertEqual(conc["label"], "changes output")

        snap = rows["disk-snapshot-ttft"]
        self.assertEqual(snap["piece"], "time to first token")
        self.assertEqual(snap["unit"], "ms")
        self.assertIsNone(snap["ratio"])
        self.assertIn("50x", snap["u1_comparison"])
        self.assertIn("108x", snap["u1_comparison"])

    def test_missing_sweep_rows_omit_dependent_stack_rows(self):
        saved = list(uf.BASALT_KNOB_SWEEP_ROWS)
        try:
            uf.BASALT_KNOB_SWEEP_ROWS[:] = [
                r for r in saved
                if r["config"] not in ("U1-stq275-adapt-2-256-070",
                                       "C2-stq275-maxrun4")
            ]
            rows = {row["id"]: row for row in uf.build_stack_rows()}
            self.assertNotIn("basalt-stq-decode", rows)
            self.assertNotIn("basalt-stq-concurrent-4", rows)
            self.assertIn("basalt-stq-svgjs-spec12", rows)
            text = uf.render_text()
            self.assertNotIn("Basalt STQ 2.75-bit decode (P32 U1)", text)
            data = json.loads(uf.as_json())
            stack_ids = {r["id"] for r in data["stack_rows"]}
            self.assertNotIn("basalt-stq-decode", stack_ids)
            self.assertNotIn("basalt-stq-concurrent-4", stack_ids)
        finally:
            uf.BASALT_KNOB_SWEEP_ROWS[:] = saved

    def test_unmeasured_sweep_rows_omit_dependent_stack_rows(self):
        saved = list(uf.BASALT_KNOB_SWEEP_ROWS)
        try:
            uf.BASALT_KNOB_SWEEP_ROWS[:] = [
                dict(r, decode_tps_median=None, conc=None)
                if r["config"] in ("U1-stq275-adapt-2-256-070",
                                   "C2-stq275-maxrun4") else r
                for r in saved
            ]
            rows = {row["id"]: row for row in uf.build_stack_rows()}
            self.assertNotIn("basalt-stq-decode", rows)
            self.assertNotIn("basalt-stq-concurrent-4", rows)
        finally:
            uf.BASALT_KNOB_SWEEP_ROWS[:] = saved

    def test_render_stack_text_has_no_combined_claim_or_dashes(self):
        text = uf.render_stack_text()
        self.assertIn(uf.STACK_NO_COMBINED_SPEEDUP, text)
        self.assertIn("never multiplied", text)
        self.assertNotIn("combined speedup of", text.lower())
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)

    def test_stack_view_os_notes(self):
        from saint_observer import oslayer
        cases = [
            ("Linux", "x86_64", "Saint detected Linux."),
            ("Windows", "AMD64", "Saint detected Windows."),
            ("Darwin", "arm64", "Saint detected macOS"),
            ("Plan9", "x86_64", oslayer.UNKNOWN_PHRASE),
        ]
        for system, machine, phrase in cases:
            sensor = oslayer.detect(platform_system=system, machine=machine,
                                    env={}, which=lambda n: None,
                                    read_text=lambda p: None)
            text = uf.render_stack_text(os_sensor=sensor)
            self.assertIn(phrase, text)
            for token in ("Linux:", "Windows:", "macOS:", "real Windows machine",
                          "real macOS machine"):
                self.assertIn(token, text)


class TestSourceHygiene(unittest.TestCase):
    def test_source_has_no_dangerous_calls(self):
        path = os.path.abspath(uf.__file__)
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
        for needle in (
            "subprocess",
            "urllib",
            "socket",
            "os.remove",
            "unlink",
            "rmtree",
            "os.system",
        ):
            self.assertNotIn(needle, text)


if __name__ == "__main__":
    unittest.main()
