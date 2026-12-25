"""CLI tests for reporting saved completion response timing."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

from saint_observer import time_to_answer as tta
from saint_observer.cli import main
from saint_observer.time_to_answer_cmd import build_report


ROOT = Path(__file__).resolve().parents[1]
KEPT_FIXTURE_LOG = ROOT / "docs" / "notes" / "scratch" / ".kept-test-fixtures.log"


def new_fixture_dir():
    parent = os.environ.get("TMPDIR", str(ROOT.parent))
    root = Path(tempfile.mkdtemp(prefix="saint-time-to-answer-", dir=parent))
    with KEPT_FIXTURE_LOG.open("a", encoding="utf-8") as fixture_log:
        fixture_log.write(str(root) + "\n")
    return root


def write_response(root, name, response):
    path = root / name
    path.write_text(json.dumps(response), encoding="utf-8")
    return path


class TimeToAnswerCommandTests(unittest.TestCase):
    def test_llamacpp_and_openai_files_use_existing_response_parsers(self):
        root = new_fixture_dir()
        llama_path = write_response(root, "llama.json", {
            "content": "<think>ponder</think>Answer.",
            "timings": {"prompt_ms": 400, "predicted_ms": 2000,
                        "predicted_n": 100},
        })
        openai_path = write_response(root, "openai.json", {
            "choices": [{"message": {
                "content": "Answer.",
                "reasoning_content": "ponder",
            }}],
            "usage": {"completion_tokens": 10,
                      "completion_tokens_details": {"reasoning_tokens": 2}},
            "wall_s": 1.75,
        })
        unknown_path = write_response(root, "unknown.json", {
            "choices": [{"message": {"content": "Answer."}}],
        })

        report = build_report([str(llama_path), str(openai_path), str(unknown_path)])
        self.assertEqual(len(report["responses"]), 3)
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["responses"][0]["record"],
                         tta.from_llamacpp_completion(json.loads(llama_path.read_text())))
        self.assertEqual(report["responses"][1]["record"],
                         tta.from_openai_response(json.loads(openai_path.read_text()),
                                                  wall_s=1.75))
        self.assertIn("not measured (thinking unknown)",
                      report["responses"][2]["formatted"])

    def test_printed_total_matches_existing_module_on_same_fixture(self):
        root = new_fixture_dir()
        response = {
            "content": "<think>0123456789abcdef</think>Answer.",
            "timings": {"prompt_ms": 400, "predicted_ms": 2000,
                        "predicted_n": 100},
        }
        path = write_response(root, "measured.json", response)
        expected = tta.format_record(tta.from_llamacpp_completion(response))

        stdout = StringIO()
        with redirect_stdout(stdout):
            result = main(["time-to-answer", str(path)])

        self.assertEqual(result, 0)
        self.assertIn(expected, stdout.getvalue())
        self.assertIn("2.40 s", stdout.getvalue())

    def test_missing_and_unreadable_responses_are_reported_without_traceback(self):
        root = new_fixture_dir()
        missing = root / "missing.json"
        stdout, stderr = StringIO(), StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            result = main(["time-to-answer", str(missing)])
        self.assertEqual(result, 2)
        self.assertIn(str(missing), stdout.getvalue())
        self.assertNotIn("Traceback", stdout.getvalue() + stderr.getvalue())
        self.assertIn("cannot read", stdout.getvalue())

    def test_json_output_contains_records_and_file_errors(self):
        root = new_fixture_dir()
        valid = write_response(root, "response.json", {
            "content": "Answer.",
            "timings": {"prompt_ms": 100, "predicted_ms": 500},
        })
        missing = root / "absent.json"
        stdout = StringIO()
        with redirect_stdout(stdout):
            result = main(["time-to-answer", str(valid), str(missing), "--json"])
        report = json.loads(stdout.getvalue())
        self.assertEqual(result, 2)
        self.assertEqual(len(report["responses"]), 1)
        self.assertEqual(report["responses"][0]["record"]["total_s"], 0.6)
        self.assertEqual(report["errors"][0]["file"], str(missing))


if __name__ == "__main__":
    unittest.main()
