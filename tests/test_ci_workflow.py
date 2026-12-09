"""Tests for the CI workflow file: every action is pinned to an exact commit SHA with a tag comment, and the check names
that branch protection depends on ("tests (3.9)" and "tests (3.12)") are intact. Standard library only (no YAML parser)."""
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKFLOW = os.path.join(ROOT, ".github", "workflows", "tests.yml")


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        with open(WORKFLOW, encoding="utf-8") as f:
            self.text = f.read()

    def test_every_uses_line_is_pinned_to_a_40_hex_sha_with_a_tag_comment(self):
        uses = [l.strip() for l in self.text.splitlines() if l.strip().startswith("- uses:") or l.strip().startswith("uses:")]
        self.assertGreaterEqual(len(uses), 4)
        for line in uses:
            self.assertRegex(line, r"^(- )?uses: [\w.-]+/[\w.-]+@[0-9a-f]{40} # [\w.-]+/[\w.-]+ v\d+\.\d+\.\d+$", line)

    def test_required_check_names_are_intact(self):
        self.assertIn("    name: tests\n", self.text)                              # job name "tests" gives "tests (<version>)"
        self.assertIn('python-version: ["3.9", "3.12"]', self.text)               # exactly the two required versions
        self.assertIn("jobs:\n  tests:\n", self.text)

    def test_python_3_14_is_an_extra_job_not_part_of_the_required_matrix(self):
        self.assertIn("    name: tests (3.14)\n", self.text)
        matrix = re.search(r"matrix:\n\s+python-version: (\[.*\])", self.text).group(1)
        self.assertNotIn("3.14", matrix)

    def test_read_only_token(self):
        self.assertIn("permissions:\n  contents: read\n", self.text)

    def test_the_documented_support_line_matches_the_tested_versions(self):
        with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
            readme = f.read()
        self.assertIn("Python 3.9+, standard library only. The test suite is run on Python 3.9, 3.12 and 3.14.", readme)
        for version in ("3.9", "3.12", "3.14"):
            self.assertIn(version, self.text)
        with open(os.path.join(ROOT, "pyproject.toml"), encoding="utf-8") as f:
            self.assertIn('requires-python = ">=3.9"', f.read())


if __name__ == "__main__":
    unittest.main()
