"""Tests for saint_observer.knobs.

The reference help files of Jin's two llama-server builds are read from
bench/kimi-prompts/ref/ and every flag string in the catalog is checked
against them. Nothing is written or deleted.
"""
import os
import unittest

from saint_observer import knobs as kb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_DIR = os.path.join(ROOT, "bench", "kimi-prompts", "ref")
REF_FILES = ("llama-server-b12977-help.txt",
             "llama-server-crossover-0c602eb6-help.txt")


def _ref_texts():
    texts = {}
    for fn in REF_FILES:
        with open(os.path.join(REF_DIR, fn), encoding="utf-8") as f:
            texts[fn] = f.read()
    return texts


class CatalogShape(unittest.TestCase):
    def test_required_fields_and_classes(self):
        for k in kb.KNOBS:
            self.assertIn(k["klass"], kb.CLASSES, k["name"])
            self.assertTrue(k["label"].startswith(("output-neutral", "changes output")),
                            k["name"])
            self.assertIsInstance(k["description"], str)
            self.assertTrue(k["description"], k["name"])
            self.assertIn("type", k["domain"], k["name"])

    def test_names_are_unique(self):
        names = [k["name"] for k in kb.KNOBS]
        self.assertEqual(len(names), len(set(names)))

    def test_per_token_knobs_have_no_flag(self):
        for k in kb.KNOBS:
            if k["klass"] == "per-token":
                self.assertEqual(k["flags"], (), k["name"])
                self.assertIsNone(k["field"], k["name"])

    def test_per_request_knobs_have_field_not_flag(self):
        fields = {}
        for k in kb.KNOBS:
            if k["klass"] == "per-request":
                self.assertEqual(k["flags"], (), k["name"])
                self.assertTrue(k["field"], k["name"])
                fields[k["name"]] = k["field"]
        self.assertEqual(fields, {"cache_prompt": "cache_prompt",
                                  "n_cache_reuse": "n_cache_reuse",
                                  "id_slot": "id_slot"})

    def test_restart_knobs_have_flags(self):
        for k in kb.KNOBS:
            if k["klass"] == "restart":
                self.assertTrue(k["flags"], k["name"])

    def test_expected_knobs_present(self):
        names = set(k["name"] for k in kb.KNOBS)
        expected = {"verify_width", "drafter", "early_stop",
                    "cache_prompt", "n_cache_reuse", "id_slot",
                    "load_mode", "moe_cache_mib", "moe_cache_cpu_share",
                    "cpu_moe", "n_cpu_moe", "threads", "threads_batch",
                    "numa", "batch_size", "ubatch_size", "flash_attn",
                    "cache_type_k", "cache_type_v", "tensor_split",
                    "split_mode", "model_draft", "spec_type",
                    "spec_draft_n_max", "ctx_size"}
        self.assertEqual(names, expected)

    def test_verify_width_domain_is_0_to_7(self):
        d = kb.knob("verify_width")["domain"]
        self.assertEqual((d["min"], d["max"]), (0, 7))

    def test_drafter_label_and_choices(self):
        k = kb.knob("drafter")
        self.assertEqual(k["label"], "output-neutral, verified at full depth")
        self.assertEqual(k["domain"]["values"], ("dflash2", "ngram", "loop-pass"))

    def test_flash_attention_label(self):
        self.assertEqual(kb.knob("flash_attn")["label"],
                         "output-neutral, identity-checked")

    def test_kv_type_knobs_change_output(self):
        for name in ("cache_type_k", "cache_type_v"):
            k = kb.knob(name)
            self.assertEqual(k["label"], "changes output")
            self.assertTrue(kb.changes_output(k))


class FlagsAgainstRefHelp(unittest.TestCase):
    def test_every_flag_appears_in_at_least_one_ref_file(self):
        texts = _ref_texts()
        for k in kb.KNOBS:
            for flag in k["flags"]:
                self.assertTrue(
                    any(flag in t for t in texts.values()),
                    "flag %s of knob %s is in neither ref help file"
                    % (flag, k["name"]))

    def test_no_mmap_is_not_in_the_refs_so_not_in_the_catalog(self):
        texts = _ref_texts()
        for t in texts.values():
            self.assertNotIn("--no-mmap", t)
        for k in kb.KNOBS:
            self.assertNotIn("--no-mmap", k["flags"])

    def test_ref_files_are_identical_so_no_single_build_flags(self):
        texts = _ref_texts()
        a, b = (texts[fn] for fn in REF_FILES)
        # The two builds' help outputs are byte-identical today; if a future
        # ref update makes them differ, list any catalog flag that became
        # single-build so it can be noted.
        if a != b:
            for k in kb.KNOBS:
                for flag in k["flags"]:
                    if (flag in a) != (flag in b):
                        self.fail("flag %s of knob %s exists in only one build"
                                  % (flag, k["name"]))


class OptInGate(unittest.TestCase):
    def test_default_hides_output_changing_knobs(self):
        names = set(k["name"] for k in kb.knobs_for())
        self.assertNotIn("cache_type_k", names)
        self.assertNotIn("cache_type_v", names)
        self.assertIn("flash_attn", names)  # identity-checked neutral stays

    def test_opt_in_shows_them(self):
        names = set(k["name"] for k in kb.knobs_for(include_output_changing=True))
        self.assertIn("cache_type_k", names)
        self.assertIn("cache_type_v", names)
        self.assertEqual(len(names), len(kb.KNOBS))

    def test_every_knob_appears_in_exactly_one_side_of_the_gate(self):
        hidden = set(k["name"] for k in kb.KNOBS) - set(
            k["name"] for k in kb.knobs_for())
        self.assertEqual(hidden, {"cache_type_k", "cache_type_v"})


class Validate(unittest.TestCase):
    def test_int_domain(self):
        self.assertEqual(kb.validate("verify_width", 7), 7)
        self.assertEqual(kb.validate("verify_width", 0), 0)
        with self.assertRaises(ValueError):
            kb.validate("verify_width", 8)
        with self.assertRaises(ValueError):
            kb.validate("verify_width", -1)
        with self.assertRaises(ValueError):
            kb.validate("verify_width", True)  # bool is not an int here

    def test_choice_domain(self):
        self.assertEqual(kb.validate("drafter", "loop-pass"), "loop-pass")
        with self.assertRaises(ValueError):
            kb.validate("drafter", "eagle")
        with self.assertRaises(ValueError):
            kb.validate("load_mode", "swap")

    def test_bool_domain(self):
        self.assertTrue(kb.validate("cache_prompt", True))
        with self.assertRaises(ValueError):
            kb.validate("cache_prompt", 1)

    def test_float_domain(self):
        self.assertEqual(kb.validate("moe_cache_cpu_share", 0.5), 0.5)
        self.assertEqual(kb.validate("moe_cache_cpu_share", 0), 0)
        with self.assertRaises(ValueError):
            kb.validate("moe_cache_cpu_share", 1.5)

    def test_string_domain(self):
        self.assertEqual(kb.validate("model_draft", "/models/draft.gguf"),
                         "/models/draft.gguf")
        with self.assertRaises(ValueError):
            kb.validate("model_draft", "")

    def test_unknown_knob(self):
        with self.assertRaises(ValueError):
            kb.validate("no_such_knob", 1)
        with self.assertRaises(ValueError):
            kb.knob("no_such_knob")


class RenderFlags(unittest.TestCase):
    def test_restart_knobs_render_in_catalog_order(self):
        argv = kb.render_flags({"threads": 8, "ctx_size": 32768,
                                "load_mode": "dio", "cpu_moe": True})
        self.assertEqual(argv, ["--load-mode", "dio", "--cpu-moe",
                                "--threads", "8", "--ctx-size", "32768"])

    def test_bool_flag_false_emits_nothing(self):
        self.assertEqual(kb.render_flags({"cpu_moe": False}), [])

    def test_per_token_and_per_request_produce_no_argv(self):
        argv = kb.render_flags({"verify_width": 5, "drafter": "dflash2",
                                "early_stop": True, "cache_prompt": True,
                                "n_cache_reuse": 256, "id_slot": 0})
        self.assertEqual(argv, [])

    def test_unknown_knob_rejected(self):
        with self.assertRaises(ValueError):
            kb.render_flags({"not_a_knob": 1})

    def test_invalid_value_rejected(self):
        with self.assertRaises(ValueError):
            kb.render_flags({"verify_width": 9})
        with self.assertRaises(ValueError):
            kb.render_flags({"numa": "spread"})

    def test_canonical_long_flag_is_used(self):
        self.assertEqual(kb.render_flags({"batch_size": 2048}),
                         ["--batch-size", "2048"])
        self.assertEqual(kb.render_flags({"flash_attn": "on"}),
                         ["--flash-attn", "on"])

    def test_output_changing_knobs_still_render_when_given_explicitly(self):
        self.assertEqual(kb.render_flags({"cache_type_k": "q8_0"}),
                         ["--cache-type-k", "q8_0"])


if __name__ == "__main__":
    unittest.main()
