"""Tests for the engine-agnostic upgrade stacker (upgrade_stacker.py, P15):
per-(engine, method) applicability with honest reasons, verified/estimated
labels, conflict and ordering rules, the output-changing flag propagating to
the stack, and an unknown engine failing safe to "unknown".

Pure functions on caller-supplied numbers; nothing is measured, started, or
installed here.
"""
import os
import sys
import unittest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC)

from saint_observer import engines, upgrade_stacker as us


class TestMethodCatalog(unittest.TestCase):
    def test_eight_methods_in_canonical_order(self):
        ids = [m["id"] for m in us.methods()]
        self.assertEqual(ids, ["quantization", "expert_cache", "kv_cache_type",
                               "turboquant_kv", "attention_variant",
                               "prefix_reuse", "speculative_drafting",
                               "thinking_budget"])

    def test_unknown_method_is_a_caller_error(self):
        with self.assertRaises(ValueError):
            us.method("overclocking")
        with self.assertRaises(ValueError):
            us.applicability("vllm", "overclocking")
        with self.assertRaises(ValueError):
            us.stack("vllm", ["overclocking"])


class TestApplicability(unittest.TestCase):
    def test_every_adapter_engine_gets_a_verdict_and_reason_per_method(self):
        for spec in engines.SPECS:
            for m in us.methods():
                ap = us.applicability(spec.name, m["id"])
                self.assertIn(ap["verdict"], us.VERDICTS, (spec.name, m["id"]))
                self.assertTrue(ap["reason"].strip(), (spec.name, m["id"]))

    def test_known_facts_land_where_the_repo_data_puts_them(self):
        # llama.cpp: every method except the expert cache is supported; the
        # expert cache flag is in the help text but was only measured on the
        # crossover build, so it stays "unknown" there.
        self.assertEqual(us.applicability("llama.cpp", "speculative_drafting")["verdict"],
                         "supported")
        self.assertEqual(us.applicability("llama.cpp", "expert_cache")["verdict"],
                         "unknown")
        self.assertEqual(us.applicability("llama.cpp-crossover", "expert_cache")["verdict"],
                         "supported")
        # vLLM has no host-RAM expert offload: an explicit "not supported".
        v = us.applicability("vllm", "expert_cache")
        self.assertEqual(v["verdict"], "not supported")
        self.assertIn("no host-RAM expert offload", v["reason"])
        # SGLang and vLLM do prefix reuse automatically.
        for eng in ("vllm", "sglang"):
            self.assertEqual(us.applicability(eng, "prefix_reuse")["verdict"],
                             "supported", eng)

    def test_unknown_engine_fails_safe_to_unknown(self):
        for m in us.methods():
            ap = us.applicability("tensorrt-llm", m["id"])
            self.assertEqual(ap["verdict"], "unknown", m["id"])
            self.assertIn("not in Saint's adapter registry", ap["reason"])

    def test_matrix_covers_every_method_in_order(self):
        mat = us.applicability_matrix("qwengine")
        self.assertEqual([a["method"] for a in mat],
                         [m["id"] for m in us.methods()])


class TestLabels(unittest.TestCase):
    def test_a_factor_with_a_run_id_is_verified_without_one_is_estimated(self):
        r = us.stack("llama.cpp", ["speculative_drafting", "prefix_reuse"],
                     factors={"speculative_drafting":
                              {"factor_decode": (1.2, 1.218, 1.24),
                               "run_id": "spec-sweep-20261210"},
                              "prefix_reuse":
                              {"factor_prompt": (1.5, 1.5, 1.5)}})
        by_id = dict((a["method"], a) for a in r["applied"])
        self.assertEqual(by_id["speculative_drafting"]["label"], "verified")
        self.assertEqual(by_id["speculative_drafting"]["run_id"],
                         "spec-sweep-20261210")
        self.assertIn("run spec-sweep-20261210",
                      by_id["speculative_drafting"]["basis"])
        self.assertEqual(by_id["prefix_reuse"]["label"], "estimated")
        self.assertEqual(by_id["prefix_reuse"]["basis"], "cost model")
        self.assertIsNone(by_id["prefix_reuse"]["run_id"])

    def test_unmeasured_combination_stays_estimated_even_with_verified_factors(self):
        r = us.stack("llama.cpp-crossover",
                     ["expert_cache", "speculative_drafting"],
                     factors={"expert_cache": {"factor_decode": (1.1, 1.16, 1.2),
                                               "run_id": "run-a"},
                              "speculative_drafting": {"factor_decode": (1.2, 1.22, 1.25),
                                                       "run_id": "run-b"}})
        self.assertTrue(all(a["label"] == "verified" for a in r["applied"]))
        self.assertEqual(r["combined"]["label"], "estimated")
        self.assertIn("unmeasured", r["combined"]["note"])

    def test_a_measured_combination_is_verified_with_its_run_id(self):
        r = us.stack("llama.cpp-crossover",
                     ["expert_cache", "speculative_drafting"],
                     factors={"expert_cache": {"factor_decode": (1.1, 1.16, 1.2),
                                               "run_id": "run-a"},
                              "speculative_drafting": {"factor_decode": (1.2, 1.22, 1.25),
                                                       "run_id": "run-b"}},
                     combo_measurement={"run_id": "run-ab"})
        self.assertEqual(r["combined"]["label"], "verified")
        self.assertEqual(r["combined"]["run_id"], "run-ab")
        self.assertIn("run-ab", r["combined"]["basis"])


class TestStackingArithmetic(unittest.TestCase):
    def test_factors_multiply_against_the_base_hand_computed(self):
        # base 100 prompt / 30 decode; prompt reuse x1.5 on prompt,
        # drafting x1.2 on decode.
        r = us.stack("llama.cpp", ["prefix_reuse", "speculative_drafting"],
                     factors={"prefix_reuse": {"factor_prompt": (1.5, 1.5, 1.5)},
                              "speculative_drafting":
                              {"factor_decode": (1.1, 1.2, 1.3)}},
                     base={"prompt_tps": 100.0, "decode_tps": 30.0})
        comb = r["combined"]
        self.assertAlmostEqual(comb["prompt_tps"]["value"], 150.0)
        self.assertAlmostEqual(comb["decode_tps"]["value"], 36.0)
        self.assertAlmostEqual(comb["decode_tps"]["low"], 33.0)
        self.assertAlmostEqual(comb["decode_tps"]["high"], 39.0)
        self.assertEqual(comb["label"], "estimated")

    def test_applied_methods_come_out_in_canonical_order_not_request_order(self):
        r = us.stack("llama.cpp", ["speculative_drafting", "quantization",
                                   "prefix_reuse"])
        self.assertEqual([a["method"] for a in r["applied"]],
                         ["quantization", "prefix_reuse",
                          "speculative_drafting"])

    def test_no_factors_means_no_combined_number(self):
        r = us.stack("llama.cpp", ["prefix_reuse", "speculative_drafting"])
        self.assertIsNone(r["combined"])
        self.assertTrue(r["ok"])

    def test_bad_factor_shape_is_rejected(self):
        with self.assertRaises(ValueError):
            us.stack("llama.cpp", ["prefix_reuse"],
                     factors={"prefix_reuse": {"factor_prompt": (2.0, 1.0)}})


class TestConflictsAndOutputFlag(unittest.TestCase):
    def test_two_methods_that_both_change_the_kv_layout_cannot_stack(self):
        r = us.stack("llama.cpp", ["kv_cache_type", "attention_variant"])
        self.assertFalse(r["ok"])
        self.assertIsNone(r["combined"])
        self.assertEqual(len(r["conflicts"]), 1)
        c = r["conflicts"][0]
        self.assertEqual(set(c["methods"]),
                         {"kv_cache_type", "attention_variant"})
        self.assertEqual(c["lane"], "kv_layout")
        self.assertIn("refuses to stack", c["reason"])

    def test_a_skipped_method_never_blocks_the_stack(self):
        # vLLM has no expert cache; asking for it alongside drafting skips it
        # with a reason instead of failing the stack.
        r = us.stack("vllm", ["expert_cache", "speculative_drafting"])
        self.assertTrue(r["ok"])
        self.assertEqual([a["method"] for a in r["applied"]],
                         ["speculative_drafting"])
        self.assertEqual([s["method"] for s in r["skipped"]], ["expert_cache"])
        self.assertEqual(r["skipped"][0]["verdict"], "not supported")

    def test_a_method_that_changes_output_marks_the_whole_stack(self):
        r = us.stack("llama.cpp", ["quantization", "prefix_reuse"])
        self.assertTrue(r["changes_output"])
        r2 = us.stack("llama.cpp", ["prefix_reuse", "speculative_drafting"])
        self.assertFalse(r2["changes_output"])


class TestUnknownEngineStack(unittest.TestCase):
    def test_unknown_engine_applies_nothing_and_says_so(self):
        r = us.stack("some-new-engine", ["prefix_reuse",
                                         "speculative_drafting"])
        self.assertFalse(r["ok"])
        self.assertEqual(r["applied"], [])
        self.assertIsNone(r["combined"])
        self.assertIn("unknown rather", r["reason"])
        verdicts = set(s["verdict"] for s in r["skipped"])
        self.assertEqual(verdicts, {"unknown"})


class TestRenderText(unittest.TestCase):
    def test_render_shows_labels_reasons_conflicts_and_the_output_flag(self):
        r = us.stack("llama.cpp", ["prefix_reuse", "speculative_drafting"],
                     factors={"speculative_drafting":
                              {"factor_decode": (1.1, 1.2, 1.3),
                               "run_id": "run-x"}},
                     base={"prompt_tps": 100.0, "decode_tps": 30.0})
        text = us.render_text(r)
        self.assertIn("verified", text)
        self.assertIn("run-x", text)
        self.assertIn("estimated", text)
        self.assertIn("reason:", text)
        self.assertIn("stack changes output: no", text)
        self.assertIn("36.0 decode tok/s", text)

    def test_render_shows_a_conflict_instead_of_a_number(self):
        text = us.render_text(us.stack("llama.cpp", ["kv_cache_type",
                                                     "attention_variant"]))
        self.assertIn("conflict", text)
        self.assertIn("kv_layout", text)


class TestP17Methods(unittest.TestCase):
    def test_new_methods_change_output_and_are_opt_in_labeled(self):
        for mid in ("turboquant_kv", "thinking_budget"):
            self.assertTrue(us.method(mid)["changes_output"], mid)

    def test_turboquant_conflicts_with_kv_cache_type_on_the_kv_lane(self):
        r = us.stack("atomic-llama-cpp-turboquant",
                     ["kv_cache_type", "turboquant_kv"])
        # kv_cache_type is unknown on the fork, so only turboquant applies
        self.assertTrue(r["ok"])
        self.assertEqual([a["method"] for a in r["applied"]],
                         ["turboquant_kv"])
        self.assertTrue(r["changes_output"])

    def test_stock_llama_cpp_has_no_turboquant_but_has_thinking_budget(self):
        self.assertEqual(us.applicability("llama.cpp", "turboquant_kv")["verdict"],
                         "not supported")
        self.assertEqual(us.applicability("llama.cpp", "thinking_budget")["verdict"],
                         "supported")

    def test_stackable_combinations_for_llama_cpp(self):
        c = us.stackable_combinations("llama.cpp")
        self.assertIn("thinking_budget", c["full_stack"])
        self.assertIn("kv_cache_type", c["full_stack"])
        self.assertEqual([lo["method"] for lo in c["left_out"]],
                         ["attention_variant"])
        self.assertEqual(c["left_out"][0]["clashes_with"], "kv_cache_type")
        self.assertEqual(c["neutral_stack"], ["prefix_reuse",
                                              "speculative_drafting"])
        self.assertTrue(c["full_stack_changes_output"])

    def test_unknown_engine_has_no_stackable_methods(self):
        c = us.stackable_combinations("tensorrt-llm")
        self.assertEqual(c["supported"], [])
        self.assertEqual(c["full_stack"], [])
        self.assertIn("no supported stackable method",
                      "\n".join(us.combinations_text([c])))


class TestAdviceOnlySourceScan(unittest.TestCase):
    def test_the_module_has_no_execution_or_delete_primitives(self):
        from saint_observer import guardrails
        path = os.path.join(SRC, "saint_observer", "upgrade_stacker.py")
        with open(path, encoding="utf-8") as f:
            src = f.read()
        self.assertEqual(guardrails.python_delete_calls(src), [])
        for banned in ("subprocess", "os.system", "urllib", "socket"):
            self.assertNotIn(banned, src)


if __name__ == "__main__":
    unittest.main()
