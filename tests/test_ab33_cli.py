"""Tests for the read-only saint-tuner item 33 replay command."""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_tmproot  # noqa: F401,E402 keeps test scratch below TMPDIR
from saint_observer import cli  # noqa: E402


def recorded_result():
    runs = []
    for pair_index, b_decode in enumerate((110.0, 90.0, 110.0, 90.0)):
        for arm in ("A", "B"):
            decode = 100.0 if arm == "A" else b_decode
            runs.append({
                "arm": arm, "status": "complete",
                "run_id": "pair-%d-%s" % (pair_index + 1, arm),
                "result": {"decode_tps": decode, "prompt_tps": decode * 10},
                "prompt_token_md5": {
                    prompt_id: "same-%s" % prompt_id
                    for prompt_id in (
                        "code", "math", "json", "prose", "agentic", "long")},
            })
    return {"runs": runs}


def test_saint_tuner_replays_saved_item33_result_without_mutating_input(
        tmp_path, capsys):
    source = tmp_path / "ab_result.json"
    original = json.dumps(recorded_result())
    source.write_text(original, encoding="utf-8")

    exit_code = cli.main(["ab33-replay", str(source)])
    output = capsys.readouterr().out

    assert exit_code == 0
    assert "output identity across arms: identical" in output
    assert "storage decision: inconclusive" in output
    assert "speed measurement verdict: inconclusive" in output
    assert "decode:" in output
    assert source.read_text(encoding="utf-8") == original


def test_saint_tuner_replays_multiple_saved_results_together(tmp_path, capsys):
    sources = []
    command = (
        "/home/jin/llama.cpp/opt/llama-b12977/llama-server "
        "-m /models/test.gguf -c 8192 -n-cpu-moe 6 -lm "
    )
    for folder in ("first", "second"):
        output = tmp_path / folder
        output.mkdir()
        source = output / "ab_result.json"
        source.write_text(json.dumps(recorded_result()), encoding="utf-8")
        (output / "launch.log").write_text(
            "run-001-A: %smmap\nrun-001-B: %sdio\n"
            % (command, command),
            encoding="utf-8")
        sources.append(str(source))

    exit_code = cli.main(["ab33-replay"] + sources)
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Pooled complete pairs: 8 from 2 records" in captured.out
    assert "pairs completed: 8" in captured.out
    assert captured.err == ""


@pytest.mark.parametrize(
    "contents", ["{", '{"runs": [{"arm": "A", "status": "complete"}]}'])
def test_saint_tuner_reports_bad_recorded_results(contents, tmp_path, capsys):
    source = tmp_path / "invalid-ab-result.json"
    source.write_text(contents, encoding="utf-8")

    exit_code = cli.main(["ab33-replay", str(source)])
    captured = capsys.readouterr()

    assert exit_code == 2
    assert "cannot replay saved A/B result:" in captured.err
    assert captured.out == ""
