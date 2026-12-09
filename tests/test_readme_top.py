"""Tests for the top of the README: the dated claim sentence stays on line 7, under the title, with the banner above
the title and a reduced-motion fallback, and no text file in the tree has en dashes or em dashes."""
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLAIM = ("To our knowledge, Saint is the first automatic, regime-aware, quality-gated tuning layer for local "
         "inference (as of December 2026).")


class ReadmeTopTests(unittest.TestCase):
    def setUp(self):
        with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
            self.text = f.read()
        self.lines = self.text.split("\n")

    def test_claim_sentence_is_exactly_line_7(self):
        self.assertEqual(self.lines[6], CLAIM)
        self.assertEqual(self.text.count(CLAIM), 1)

    def test_title_is_above_the_claim_and_banner_is_above_the_title(self):
        title = self.lines.index("# Saint: automatic regime-aware tuning layer for local inference")
        self.assertLess(title, 6)
        self.assertIn("saint-banner", "\n".join(self.lines[:title]))

    def test_banner_keeps_the_reduced_motion_fallback_and_alt_text(self):
        top = "\n".join(self.lines[:2])
        self.assertIn('<source media="(prefers-reduced-motion: reduce)" srcset="assets/saint-banner-still.png">', top)
        self.assertIn('src="assets/saint-banner-960-25fps.gif"', top)
        self.assertRegex(top, r'alt="[^"]{40,}"')
        for name in ("saint-banner-960-25fps.gif", "saint-banner-still.png"):
            self.assertTrue(os.path.exists(os.path.join(ROOT, "assets", name)))

    def test_only_the_chosen_banner_variant_and_not_the_8_mb_original_is_in_the_tree(self):
        assets = sorted(os.listdir(os.path.join(ROOT, "assets")))
        self.assertNotIn("saint-banner.gif", assets)           # the 8 MB original stays out of the repository
        self.assertNotIn("saint-banner-960.gif", assets)       # the 12.5 fps variant is not shipped
        size = os.path.getsize(os.path.join(ROOT, "assets", "saint-banner-960-25fps.gif"))
        self.assertLess(size, 5 * 1000 * 1000)

    def test_no_related_work_section_and_one_outward_pointer_in_the_readme(self):
        self.assertNotRegex(self.text, r"(?im)^#+\s*(related work|prior art)")
        self.assertNotIn("PRIOR_ART", self.text)
        self.assertIn("issuecomment-7518287949", self.text)

    def text_files(self):
        # Every text file in the tree: docs/, src/ and tests/ in full, plus *.md, *.py, *.toml, *.txt, *.yml anywhere.
        exts = (".md", ".py", ".toml", ".txt", ".yml", ".yaml", ".json", ".svg", ".sh", ".csv", ".ini", ".cfg")
        found = []
        for base, dirs, files in os.walk(ROOT):
            dirs[:] = [d for d in dirs if d not in ("__pycache__", ".ruff_cache", ".pytest_cache", ".git")]
            for name in files:
                path = os.path.join(base, name)
                rel = os.path.relpath(path, ROOT)
                if rel.split(os.sep)[0] in ("docs", "src", "tests") or name.endswith(exts) or name in (
                        "Makefile", "NOTICE", "LICENSE", ".gitignore"):
                    found.append(path)
        return found

    def test_no_em_or_en_dashes_in_any_text_file(self):
        files = self.text_files()
        rels = {os.path.relpath(f, ROOT) for f in files}
        for must in ("README.md", "CHANGELOG.md", "CONTRIBUTING.md", "docs/AGENT_INTERFACE.md",
                     "src/saint_observer/observer.py", "tests/test_tail_offset.py", "pyproject.toml",
                     ".github/workflows/tests.yml"):
            self.assertIn(must, rels)
        self.assertGreater(len(files), 30)
        for path in files:
            with open(path, "rb") as f:
                raw = f.read()
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue                                # not a text file (images and the like)
            rel = os.path.relpath(path, ROOT)
            self.assertNotIn("\u2014", text, rel)
            self.assertNotIn("\u2013", text, rel)


if __name__ == "__main__":
    unittest.main()
