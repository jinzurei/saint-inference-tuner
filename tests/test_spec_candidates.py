"""Tests for saint_observer.spec_candidates. The --spec-type list and the flag
spellings come from the real reference help files in bench/kimi-prompts/ref/;
headroom numbers are synthetic. Nothing is measured, written, or deleted.
"""
import os
import unittest

from saint_observer import headroom
from saint_observer import spec_candidates as sc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(ROOT, "bench", "kimi-prompts", "ref")
MIB = 1 << 20

MTP = {"path": "/models/mtp-Qwen4-35B-A3B-Q4_K_M.gguf", "size_bytes": 300 * MIB}
DF2 = {"path": "/models/Qwen4-35B-A3B-DFlash2-Q8_0.gguf",
       "size_bytes": headroom.QWEN4_DFLASH2_Q8_0_BYTES}


def ref_help(name="llama-server-b12977-help.txt"):
    with open(os.path.join(REF, name), encoding="utf-8") as f:
        return f.read()


class ParseSpecTypes(unittest.TestCase):
    def test_real_help_list(self):
        types = sc.parse_spec_types(ref_help())
        self.assertEqual(types[0], "none")
        for t in ("draft-mtp", "draft-dflash2", "ngram-mod", "ngram-cache"):
            self.assertIn(t, types)
        self.assertEqual(len(types), 13)

    def test_both_ref_builds_agree(self):
        a = sc.parse_spec_types(ref_help("llama-server-b12977-help.txt"))
        b = sc.parse_spec_types(ref_help("llama-server-crossover-0c602eb6-help.txt"))
        self.assertEqual(a, b)  # the two files are byte-identical

    def test_missing_line(self):
        self.assertEqual(sc.parse_spec_types("--help\n--threads N\n"), ())

    def test_flags_used_exist_in_both_ref_helps(self):
        for name in ("llama-server-b12977-help.txt",
                     "llama-server-crossover-0c602eb6-help.txt"):
            text = ref_help(name)
            for flag in ("-md", "--spec-type", "--spec-draft-n-max"):
                self.assertIn(flag, text, (name, flag))


class DraftKind(unittest.TestCase):
    def test_kinds(self):
        self.assertEqual(sc.draft_kind(MTP["path"]), "mtp")
        self.assertEqual(sc.draft_kind(DF2["path"]), "dflash2")
        self.assertIsNone(sc.draft_kind("/models/Qwen4-35B-A3B-Q4_K_M.gguf"))


class BuildCandidates(unittest.TestCase):
    def test_full_list_with_plenty_of_vram(self):
        out = sc.build_candidates(ref_help(), [MTP, DF2], 8192)
        names = [c["name"] for c in out["candidates"]]
        self.assertEqual(names, ["none", "draft-mtp-n1", "draft-mtp-n2",
                                 "draft-mtp-n3", "draft-dflash2-n3",
                                 "draft-dflash2-n7", "ngram-mod",
                                 "draft-mtp,ngram-mod",
                                 "draft-dflash2,ngram-mod"])
        self.assertEqual(out["dropped"], [])

    def test_argv_and_labels(self):
        out = sc.build_candidates(ref_help(), [MTP, DF2], 8192)
        by_name = dict((c["name"], c) for c in out["candidates"])
        self.assertEqual(by_name["none"]["argv"], ["--spec-type", "none"])
        self.assertEqual(by_name["draft-mtp-n2"]["argv"],
                         ["-md", MTP["path"], "--spec-type", "draft-mtp",
                          "--spec-draft-n-max", "2"])
        self.assertEqual(by_name["ngram-mod"]["argv"],
                         ["--spec-type", "ngram-mod"])
        self.assertEqual(by_name["draft-mtp,ngram-mod"]["argv"],
                         ["-md", MTP["path"], "--spec-type",
                          "draft-mtp,ngram-mod", "--spec-draft-n-max", "3"])
        self.assertEqual(by_name["draft-dflash2,ngram-mod"]["n_max"], 7)
        for c in out["candidates"]:
            self.assertEqual(c["label"], "output-neutral, identity-checked")

    def test_headroom_drops_the_big_drafter(self):
        # MTP fits (300 + 256 + 512 + 512 = 1580 MiB); DFlash2 does not
        # (411 + 1280 > 1650 MiB).
        out = sc.build_candidates(ref_help(), [MTP, DF2], 1650)
        names = [c["name"] for c in out["candidates"]]
        self.assertIn("draft-mtp-n1", names)
        self.assertIn("draft-mtp,ngram-mod", names)
        self.assertNotIn("draft-dflash2-n3", names)
        self.assertNotIn("draft-dflash2,ngram-mod", names)
        dropped = [d for d in out["dropped"] if d["drafter"] == "dflash2"]
        self.assertEqual(len(dropped), 1)
        self.assertIn("short", dropped[0]["reason"])

    def test_tight_vram_drops_every_drafter(self):
        out = sc.build_candidates(ref_help(), [MTP, DF2], 600)
        names = [c["name"] for c in out["candidates"]]
        self.assertEqual(names, ["none", "ngram-mod"])
        self.assertEqual(sorted(d["drafter"] for d in out["dropped"]),
                         ["dflash2", "mtp"])

    def test_type_missing_from_help_yields_no_candidates(self):
        help_text = "--spec-type none,draft-mtp,ngram-mod\n"
        out = sc.build_candidates(help_text, [MTP, DF2], 8192)
        names = [c["name"] for c in out["candidates"]]
        self.assertNotIn("draft-dflash2-n3", names)
        self.assertNotIn("draft-dflash2,ngram-mod", names)
        self.assertIn("draft-mtp,ngram-mod", names)
        self.assertEqual(out["spec_types"], ["none", "draft-mtp", "ngram-mod"])

    def test_no_draft_file_is_a_drop_with_reason(self):
        out = sc.build_candidates(ref_help(), [DF2], 8192)
        names = [c["name"] for c in out["candidates"]]
        self.assertNotIn("draft-mtp-n1", names)
        self.assertNotIn("draft-mtp,ngram-mod", names)
        reasons = [d["reason"] for d in out["dropped"] if d["drafter"] == "mtp"]
        self.assertEqual(reasons, ["no mtp draft file supplied"])

    def test_unrecognized_and_duplicate_files(self):
        extra = {"path": "/models/weights-Q4_K_M.gguf", "size_bytes": MIB}
        dup = {"path": "/models/other-mtp.gguf", "size_bytes": MIB}
        out = sc.build_candidates(ref_help(), [MTP, extra, dup], 8192)
        kinds = [(d["drafter"], d["file"]) for d in out["dropped"]]
        self.assertIn((None, extra["path"]), kinds)
        self.assertIn(("mtp", dup["path"]), kinds)
        names = [c["name"] for c in out["candidates"]]
        self.assertEqual(names.count("draft-mtp-n1"), 1)


if __name__ == "__main__":
    unittest.main()
