"""The crossover evidence bundle reproduces figures/data/crossover.csv (standard library only, no inference).

evidence/crossover/reproduce_csv.py recomputes every row and column of the CSV from the shipped run records with the
shipped analysis code and compares them with the committed file. The second test is a small hygiene check on the
bundle's text files (no home-directory paths, no internal ticket ids, no em dashes).
"""
import os
import re
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUNDLE = os.path.join(ROOT, "evidence", "crossover")
TEXT_SUFFIXES = (".py", ".sh", ".md", ".json", ".jsonl", ".txt", ".log", ".final")


@unittest.skipUnless(os.path.isdir(BUNDLE), "evidence/crossover is not present")
class EvidenceBundleTest(unittest.TestCase):
    def test_bundle_reproduces_crossover_csv(self):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        env.pop("XOVER_ROOT", None)
        proc = subprocess.run([sys.executable, "-B", os.path.join(BUNDLE, "reproduce_csv.py")], cwd=ROOT, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("OK: 12 rows, 15 columns each, all equal to figures/data/crossover.csv", proc.stdout)

    def test_bundle_text_has_no_home_paths_ticket_ids_or_em_dashes(self):
        bad = [re.compile(r"/hom[e]/"), re.compile(r"/User[s]/"), re.compile(r"\bt[56]\d\d[a-z]?u\b"), re.compile("\u2014")]
        hits = []
        for dirpath, _, names in os.walk(BUNDLE):
            for name in names:
                if not name.endswith(TEXT_SUFFIXES):
                    continue
                path = os.path.join(dirpath, name)
                with open(path, encoding="utf-8") as f:
                    for number, line in enumerate(f, 1):
                        if any(rx.search(line) for rx in bad):
                            hits.append(f"{os.path.relpath(path, ROOT)}:{number}")
        self.assertEqual(hits, [], "unexpected paths, ticket ids or em dashes: " + ", ".join(hits[:10]))


if __name__ == "__main__":
    unittest.main()

