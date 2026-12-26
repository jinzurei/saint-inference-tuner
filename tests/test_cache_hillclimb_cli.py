import io
import json
import sys
import unittest
from pathlib import Path
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from saint_observer import cli  # noqa: E402


def run(data, *options):
    out, err = io.StringIO(), io.StringIO()
    with patch("sys.stdin", io.StringIO(data)), redirect_stdout(out), redirect_stderr(err):
        code = cli.main(["prompt-cache", "--replay", "-", *options])
    return code, out.getvalue(), err.getvalue()


class CacheReplayCli(unittest.TestCase):
    def setUp(self):
        row = dict(id="a", kind="tool", prompt_tokens=18, cached_tokens=12,
                   ttft_ms=120, tokens=[123456], tool_ok=True, text="private")
        self.data = json.dumps(dict(baseline="ref", runs={
            "ref": [row],
            "unsafe": [dict(row, ttft_ms=1, tool_ok=False)],
            "changed": [dict(row, ttft_ms=2, tokens=[42])],
            "warm": [dict(row, ttft_ms=30)],
        }))

    def test_json_and_text_report(self):
        code, out, err = run(self.data, "--json")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(json.loads(out)["winner"], "warm")
        self.assertNotIn("private", out)
        self.assertEqual(json.loads(out)["candidates"]["changed"]["divergence_diff"]["baseline_token"], 123456)
        code, out, err = run(self.data)
        self.assertEqual(code, 0)
        self.assertIn("replay: warm", out)
        self.assertIn("token index 0", out)
        self.assertIn("unverified tool turns: a", out)
        self.assertIn("12/18 prompt tokens cached", out)

    def test_invalid_inputs_do_not_print_verdict(self):
        for data, opts in [('{"a":1,"a":2}', []), ('{', []),
                           (self.data, ["--prompt", "x"]), (self.data, ["--restarts-seen", "1"])]:
            with self.subTest(opts=opts):
                code, out, err = run(data, *opts)
                self.assertEqual((code, out), (2, ""))
                self.assertIn("prompt-cache replay", err)

    def test_file_input(self):
        with patch("saint_observer.cache_hillclimb_cli.open", return_value=io.StringIO(self.data)):
            with redirect_stdout(io.StringIO()) as out:
                result = cli.main(["prompt-cache", "--replay", "record.json", "--json"])
        self.assertEqual(result, 0)
        self.assertEqual(json.loads(out.getvalue())["winner"], "warm")
