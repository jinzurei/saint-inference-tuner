"""Tests for the top of the README: the dated claim sentence stays on line 7, under the title, with the banner above
the title and a reduced-motion fallback, and no text file in the tree has en dashes or em dashes."""
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLAIM = 'To our knowledge, Saint is the first tool to do each of these for local AI:'


class ReadmeTopTests(unittest.TestCase):
    def setUp(self):
        with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
            self.text = f.read()
        self.lines = self.text.split("\n")

    def test_claim_sentence_is_exactly_line_7(self):
        self.assertEqual(self.lines[6], CLAIM)
        self.assertEqual(self.text.count(CLAIM), 1)
        self.assertEqual(self.lines[6:13], ['To our knowledge, Saint is the first tool to do each of these for local AI:', '', '- **Tune a running engine safely (since v0.1.0, December 9, 2026).** Saint watches the engine you already run and suggests a change when its logs show that a measured setting applies. It asks before every change and undoes it automatically if a fixed test prompt produces different output.', '- **Share a language model setup as a picture (since v0.2.0).** Saint turns your engine settings into a card with a scannable QR code. The settings are inside the code itself, so anyone can scan or copy it and import the setup offline.', '', 'The card is a 1200x1200 PNG with a name you choose and a checksummed SAINT1 code. It includes hardware specs only if you opt in, and Saint runs safety checks on import; importing only inspects the setup and applies nothing.', ''])
        self.assertEqual(self.text.lower().count('to our knowledge'), 1)

    def test_title_is_above_the_claim_and_banner_is_above_the_title(self):
        title = self.lines.index("# Saint: automatic regime-aware tuning layer for local inference")
        self.assertLess(title, 6)
        self.assertIn("saint-banner", "\n".join(self.lines[:title]))

    def test_top_banner_is_a_small_static_png_with_alt_text_and_the_animation_is_linked_lower(self):
        # rc14 (README rewrite): the GitHub mobile app showed a broken image for the 4.5 MB animated GIF inside a
        # <picture> element. The top image is now a plain markdown image of a small static PNG; the animated file
        # is only linked, further down. The originals stay in assets/ unchanged.
        top = self.lines[0]
        self.assertRegex(top, r"^!\[[^\]]{40,}\]\(assets/saint-banner-top-960x540\.png\)$")
        self.assertNotIn("<picture", "\n".join(self.lines[:6]))
        path = os.path.join(ROOT, "assets", "saint-banner-top-960x540.png")
        self.assertTrue(os.path.exists(path))
        self.assertLess(os.path.getsize(path), 400 * 1000)
        with open(path, "rb") as f:
            head = f.read(24)
        self.assertEqual(head[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual((int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")), (960, 540))
        for name in ("saint-banner-960-25fps.gif", "saint-banner-still.png"):
            self.assertTrue(os.path.exists(os.path.join(ROOT, "assets", name)))
        self.assertIn("](assets/saint-banner-960-25fps.gif)", "\n".join(self.lines[20:]))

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


class ReadmeStructureTests(unittest.TestCase):
    """The README is a launch write-up that links its long sections out to pages under docs/."""

    def setUp(self):
        with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
            self.text = f.read()
        self.lines = self.text.split("\n")

    def titles(self):
        return [ln for ln in self.lines if ln.startswith("## ")]

    def test_section_order(self):
        want = ["## Abstract", "## The problem", "## What Saint does", "## How it works", "## Results",
                "## What it costs to run", "## Quickstart", "## Compatibility", "## Limits", "## Reproduce",
                "## Share your results", "## Contributing", "## Cite", "## License"]
        self.assertEqual(self.titles(), want)

    def test_the_split_pages_exist_and_are_linked_near_the_top(self):
        top = "\n".join(self.lines[:30])
        for page in ("docs/PRIVACY.md", "docs/SAFETY.md", "docs/HOW_IT_WORKS.md", "CONTRIBUTING.md"):
            self.assertTrue(os.path.exists(os.path.join(ROOT, page)), page)
            self.assertIn("(" + page + ")", top, page)
        self.assertTrue(os.path.exists(os.path.join(ROOT, "docs", "CONFIGURATION.md")))
        self.assertIn("(#quickstart)", top)

    def test_contributing_is_teased_near_the_top_and_has_its_own_section(self):
        top = "\n".join(self.lines[:30])
        self.assertIn("discussions/1", top)
        self.assertIn("(#contributing)", top)
        start = self.text.index("## Contributing")
        sec = self.text[start:self.text.index("\n## ", start + 5)]
        for part in ("discussions/1", "(CONTRIBUTING.md)", "adapter", "issues", "docs"):
            self.assertIn(part, sec)

    def test_contributing_page_keeps_its_rules_and_the_figures_check_line(self):
        with open(os.path.join(ROOT, "CONTRIBUTING.md"), encoding="utf-8") as f:
            text = f.read()
        self.assertIn("Figure-touching pull requests must run " + chr(96) + "make figures-check" + chr(96) + " locally, because CI skips the figure checks.", text)
        for n in range(1, 7):
            self.assertIn(f"\n{n}. ", text)
        self.assertIn("## Ways to help", text)
        self.assertIn("## Good first ideas", text)

    def test_model_names_appear_only_on_the_tested_on_line(self):
        hits = [ln for ln in self.lines if "qwen" in ln.lower()]
        self.assertTrue(hits)
        for ln in hits:
            self.assertTrue(ln.startswith("**Tested on:**"), ln[:80])
        for page in ("docs/PRIVACY.md", "docs/SAFETY.md", "docs/HOW_IT_WORKS.md", "CONTRIBUTING.md"):
            with open(os.path.join(ROOT, page), encoding="utf-8") as f:
                self.assertNotIn("qwen", f.read().lower(), page)

    def test_every_relative_link_in_the_readme_and_the_docs_resolves(self):
        import re
        files = [os.path.join(ROOT, "README.md"), os.path.join(ROOT, "CONTRIBUTING.md")]
        docs = os.path.join(ROOT, "docs")
        files += [os.path.join(docs, n) for n in sorted(os.listdir(docs)) if n.endswith(".md")]
        for path in files:
            with open(path, encoding="utf-8") as f:
                text = f.read()
            for target in re.findall(r"\]\(([^)\s]+)\)", text):
                if target.startswith(("http://", "https://", "#", "mailto:")):
                    continue
                rel = target.split("#")[0]
                self.assertTrue(os.path.exists(os.path.normpath(os.path.join(os.path.dirname(path), rel))),
                                os.path.relpath(path, ROOT) + " -> " + target)


if __name__ == "__main__":
    unittest.main()
