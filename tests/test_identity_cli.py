import json
import os
import subprocess
import sys
import tempfile
import unittest

from saint_observer import identity_cli

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "src")


class IdentityCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(
            prefix="saint-identity-test-",
            dir=os.environ.get("TMPDIR", tempfile.gettempdir()))
        print("PERSISTENT_IDENTITY_TEST_TEMP_PATH=%s" % self.tmp,
              file=sys.stderr, flush=True)

    def write_json(self, name, data):
        path = os.path.join(self.tmp, name)
        with open(path, "w", encoding="utf-8") as target:
            json.dump(data, target)
        return path

    def run_cli(self, *args):
        env = dict(os.environ, PYTHONPATH=SRC, PYTHONDONTWRITEBYTECODE="1")
        return subprocess.run(
            [sys.executable, "-m", "saint_observer.cli", "identity", *args],
            cwd=self.tmp, env=env, capture_output=True, text=True,
            timeout=30, check=False)

    def test_compares_supplied_files_and_labels_each_prompt(self):
        baseline = self.write_json("baseline.json", {
            "same": {"tokens": [10, 11], "text": "same text"},
            "different": {"tokens": [20, 21]},
        })
        candidate = self.write_json("candidate.json", {
            "same": {"tokens": [10, 11]},
            "different": {"tokens": [20, 99]},
        })

        result = self.run_cli("--baseline", baseline,
                              "--candidate", candidate)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Label: changes output", result.stdout)
        self.assertIn("same: output unchanged (token ids identical)", result.stdout)
        self.assertIn("different: changes output (first token divergence at 1)",
                      result.stdout)
        self.assertIn("No speedup was measured or is claimed.", result.stdout)
        self.assertIn("Linux:", result.stdout)
        self.assertIn("Windows:", result.stdout)
        self.assertIn("macOS:", result.stdout)
        identical = self.write_json("identical.json", {
            "same": {"tokens": [10, 11]},
            "different": {"tokens": [20, 21]},
        })
        passed = self.run_cli("--baseline", baseline,
                              "--candidate", identical)
        self.assertEqual(passed.returncode, 0, passed.stderr)
        self.assertIn("Label: output unchanged", passed.stdout)

    def test_empty_token_lists_are_unverifiable(self):
        base = self.write_json("base.json", {"p": {"tokens": [], "text": "a"}})
        cand = self.write_json("cand.json", {"p": {"tokens": [], "text": "b"}})
        result = self.run_cli("--baseline", base, "--candidate", cand)
        self.assertEqual(result.returncode, 2)
        self.assertIn("no token IDs", result.stderr)
        self.assertNotIn("output unchanged", result.stdout)

    def test_missing_and_unreadable_inputs_exit_two_with_os_explanation(self):
        for args in ((), ("--baseline", "/missing/baseline.json",
                          "--candidate", "/missing/candidate.json")):
            with self.subTest(args=args):
                result = self.run_cli(*args)
                self.assertEqual(result.returncode, 2)
                self.assertIn("needs --baseline PATH and --candidate PATH",
                              result.stderr)
                self.assertIn("OS detected:", result.stderr)
                for platform in ("Linux:", "Windows:", "macOS:"):
                    self.assertIn(platform, result.stderr)
                self.assertEqual(result.stdout, "")

    def test_usage_error_prints_os_explanation(self):
        result = self.run_cli("--unknown-option")
        self.assertEqual(result.returncode, 2)
        self.assertIn("Output identity comparison", result.stderr)
        self.assertIn("OS detected:", result.stderr)
        for platform in ("Linux:", "Windows:", "macOS:"):
            self.assertIn(platform, result.stderr)

    def test_unknown_os_uses_exact_unconfirmed_phrase_and_platform_matrix(self):
        baseline = self.write_json("baseline.json", {"p": {"tokens": [1]}})
        candidate = self.write_json("candidate.json", {"p": {"tokens": [1]}})
        from types import SimpleNamespace
        import io

        out = io.StringIO()
        err = io.StringIO()
        code = identity_cli.cmd_identity(
            SimpleNamespace(baseline=baseline, candidate=candidate),
            os_sensor={"os": "unknown"}, out=out, err=err)
        phrase = ("Saint could not confirm support on this machine, so it will "
                  "not recommend this.")
        self.assertEqual(code, 0)
        self.assertIn("\n" + phrase + "\n", out.getvalue())
        for platform in ("Linux:", "Windows:", "macOS:"):
            self.assertIn(platform, out.getvalue())
        self.assertEqual(err.getvalue(), "")

    def test_invalid_json_exits_two_with_feature_os_explanation(self):
        baseline = os.path.join(self.tmp, "broken.json")
        with open(baseline, "w", encoding="utf-8") as target:
            target.write("{")
        candidate = self.write_json("candidate.json", {"p": {"tokens": [1]}})

        result = self.run_cli("--baseline", baseline,
                              "--candidate", candidate)

        self.assertEqual(result.returncode, 2)
        self.assertIn("identity:", result.stderr)
        self.assertIn("needs --baseline PATH and --candidate PATH",
                      result.stderr)
        for platform in ("Linux:", "Windows:", "macOS:"):
            self.assertIn(platform, result.stderr)


if __name__ == "__main__":
    unittest.main()
