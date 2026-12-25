import os
import unittest

from saint_observer import guardrails as g

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class NoDeleteRule(unittest.TestCase):
    def test_no_new_delete_calls_anywhere_in_shipped_code(self):
        self.assertEqual(g.new_delete_hits(ROOT), {}, "delete-nothing rule: a new delete call was added")

    def test_preexisting_allowlist_is_exactly_the_v010_logrotate_calls(self):
        found = g.scan_repo(ROOT)
        self.assertEqual(found.get(("src/saint_observer/logrotate.py", "os.remove"), 0), 2)

    def test_scanner_is_not_vacuous(self):
        cases = {
            "import os\nos.remove('a')\n": "os.remove",
            "import os\nos.unlink('a')\n": "os.unlink",
            "import shutil\nshutil.rmtree('a')\n": "shutil.rmtree",
            "from pathlib import Path\nPath('a').unlink()\n": "Path.unlink",
            "from os import remove\n": "os.remove",
            "import subprocess\nsubprocess.run('rm -rf x', shell=True)\n": "string:rm -",
            "import subprocess\nsubprocess.run(['git clean -fdx'])\n": "string:git clean",
        }
        for src, want in cases.items():
            hits = g.python_delete_calls(src)
            self.assertTrue(any(want in h for h in hits), (src, hits))
        self.assertIn("std::filesystem::remove", g.text_delete_hits("std::filesystem::remove(p);"))
        self.assertTrue(g.text_delete_hits("rm -rf build"))
        self.assertEqual(g.python_delete_calls("xs = [1]\nxs.remove(1)\n"), [])


class OtherRules(unittest.TestCase):
    def test_refuse_root(self):
        with self.assertRaises(g.RootRefused):
            g.refuse_root(lambda: 0)
        g.refuse_root(lambda: 1000)

    def test_never_enable_on_boot(self):
        self.assertEqual(g.enable_on_boot_hits(ROOT), [])

    def test_readme_line7_byte_identical(self):
        self.assertEqual(g.readme_line7_md5(os.path.join(ROOT, "README.md")), g.README_LINE7_MD5)

    def test_safety_sentence_verbatim(self):
        for p in ("README.md", "docs/SAFETY.md"):
            with open(os.path.join(ROOT, p), encoding="utf-8") as f:
                self.assertTrue(g.safety_sentence_present(f.read()), p)


if __name__ == "__main__":
    unittest.main()
