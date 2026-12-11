"""CLI tests for saint-tuner route and export-results (items 27 and 34).

Advice only and opt-in: route prints a decision, export-results only writes to a NEW file named with --out and never uploads.
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import cli

MEASUREMENT = {
    "hardware": {"gpu": "RTX 5070 Ti", "vram_mib": 12288, "cpu_model": "Ryzen", "cpu_threads": 16, "ram_gib": 32, "os_family": "linux"},
    "engine": {"name": "llama.cpp", "version": "b1", "commit": "59b7165"},
    "model": {"file_name": "/home/someone/models/q.gguf", "quant": "Q4_K_M", "sha256": "a" * 64},
    "flags": ["-m", "/home/someone/models/q.gguf", "-c", "8192", "--host", "10.1.2.3"],
    "results": [{"name": "code", "prompt_tokens": 100, "decode_tps": 39.7, "prompt_tps": 469.6,
                 "output_md5": "b" * 32, "deterministic": True, "reps": 3}],
    "identical_to_reference": True,
    "output_changing": False,
}


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = cli.main(argv)
        except SystemExit as e:
            rc = e.code
    return rc, out.getvalue(), err.getvalue()


def fresh_dir():
    return tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))


class TestRouteCommand(unittest.TestCase):
    def test_code_long_goes_to_long_draft(self):
        rc, out, _ = run(["route", "--workload", "code", "--max-tokens", "512"])
        self.assertEqual(rc, 0)
        self.assertIn("backend: long-draft", out)
        for label in ("what:", "pros:", "cons:", "who:", "advice only"):
            self.assertIn(label, out)

    def test_json_and_down_fallback(self):
        rc, out, _ = run(["route", "--workload", "code", "--down", "long-draft", "--json"])
        self.assertEqual(rc, 0)
        d = json.loads(out)
        self.assertEqual(d["backend"], "short-draft")
        self.assertTrue(d["fallback"])
        self.assertFalse(d["changes_output"])

    def test_bad_workload_exits_2(self):
        rc, _, err = run(["route", "--workload", "bogus"])
        self.assertEqual(rc, 2)
        self.assertIn("unknown workload", err)

    def test_both_down_exits_2(self):
        rc, _, err = run(["route", "--down", "short-draft", "--down", "long-draft"])
        self.assertEqual(rc, 2)
        self.assertIn("down", err)

    def test_config_file_remote_host_refused(self):
        d = fresh_dir()
        path = os.path.join(d, "pair.json")
        with open(path, "w") as f:
            json.dump({"short": {"name": "a", "url": "http://203.0.113.9:1", "draft_k": 1},
                       "long": {"name": "b", "url": "http://127.0.0.1:2", "draft_k": 4},
                       "long_workloads": ["code"], "min_tokens_for_long": 8}, f)
        rc, _, err = run(["route", "--config", path])
        self.assertEqual(rc, 2)
        self.assertIn("loopback", err)

    def test_missing_config_file_exits_2(self):
        rc, _, _ = run(["route", "--config", os.path.join(fresh_dir(), "nope.json")])
        self.assertEqual(rc, 2)


class TestExportResultsCommand(unittest.TestCase):
    def _input(self):
        d = fresh_dir()
        path = os.path.join(d, "m.json")
        with open(path, "w") as f:
            json.dump(MEASUREMENT, f)
        return d, path

    def test_preview_writes_nothing(self):
        d, path = self._input()
        before = sorted(os.listdir(d))
        rc, out, _ = run(["export-results", path])
        self.assertEqual(rc, 0)
        self.assertIn("preview only", out)
        self.assertEqual(sorted(os.listdir(d)), before)
        self.assertNotIn("/home/someone", out)
        self.assertNotIn("10.1.2.3", out)

    def test_out_writes_new_file_and_refuses_overwrite(self):
        d, path = self._input()
        dest = os.path.join(d, "bundle.json")
        rc, out, _ = run(["export-results", path, "--out", dest])
        self.assertEqual(rc, 0)
        self.assertIn("Nothing was uploaded", out)
        with open(dest) as f:
            text = f.read()
        bundle = json.loads(text)
        self.assertFalse(bundle["privacy"]["auto_upload"])
        self.assertNotIn("/home/someone", text)
        rc2, _, err2 = run(["export-results", path, "--out", dest])
        self.assertEqual(rc2, 2)
        self.assertIn("refusing to overwrite", err2)
        with open(dest) as f:
            self.assertEqual(f.read(), text)

    def test_markdown_format_and_private_text(self):
        d, path = self._input()
        dest = os.path.join(d, "bundle.md")
        rc, _, _ = run(["export-results", path, "--out", dest, "--format", "md", "--private", "RTX"])
        self.assertEqual(rc, 0)
        with open(dest) as f:
            md = f.read()
        self.assertIn("Nothing was uploaded. You choose whether to share this file.", md)
        self.assertNotIn("RTX", md)

    def test_bad_input_exits_2(self):
        d = fresh_dir()
        bad = os.path.join(d, "bad.json")
        with open(bad, "w") as f:
            f.write("{not json")
        rc, _, _ = run(["export-results", bad])
        self.assertEqual(rc, 2)
        rc, _, _ = run(["export-results", os.path.join(d, "missing.json")])
        self.assertEqual(rc, 2)

    def test_describe_lists_new_commands(self):
        rc, out, _ = run(["describe"])
        self.assertEqual(rc, 0)
        self.assertIn("export-results", out)
        self.assertIn('"route"', out)


if __name__ == "__main__":
    unittest.main()

