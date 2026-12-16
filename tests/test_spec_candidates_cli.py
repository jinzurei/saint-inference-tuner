"""Read-only spec-candidates CLI tests using supplied inputs only."""
import contextlib
import io
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_tmproot  # noqa: F401,E402
from saint_observer import cli, oslayer, spec_candidates_cli  # noqa: E402

UNKNOWN = ("Saint could not confirm support on this machine, "
           "so it will not recommend this.")
MIB = 1 << 20
HELP = "--spec-type none,draft-mtp,draft-dflash2,ngram-mod\n"


def sensor(name):
    system, machine = {
        "linux": ("Linux", "x86_64"),
        "windows": ("Windows", "AMD64"),
        "macos": ("Darwin", "arm64"),
        "unknown": ("Plan9", "x86_64"),
    }[name]
    return oslayer.detect(platform_system=system, machine=machine, env={},
                          which=lambda _name: None,
                          read_text=lambda _path: None,
                          run=lambda _argv: None)


def sample_inputs():
    return {
        "help_text": HELP,
        "draft_files": [
            {"path": "/models/mtp-draft.gguf", "size_bytes": 300 * MIB},
        ],
        "free_vram_mib": 8192,
    }


def write_inputs(directory, data=None):
    path = directory / "spec-inputs.json"
    path.write_text(json.dumps(sample_inputs() if data is None else data),
                    encoding="utf-8")
    print("PERSISTENT_SPEC_CANDIDATES_INPUTS_PATH=%s" % path,
          file=sys.stderr, flush=True)
    return path


def test_command_reports_only_candidates_computed_from_supplied_inputs(tmp_path):
    path = write_inputs(tmp_path)
    out, err = io.StringIO(), io.StringIO()
    rc = spec_candidates_cli.cmd_spec_candidates(
        type("Args", (), {"inputs": str(path)})(),
        sensor=sensor("linux"), out=out, err=err)
    text = out.getvalue()
    assert rc == 0
    assert "draft-mtp-n1" in text
    assert "draft-mtp,ngram-mod" in text
    assert "No llama-server was run" in text
    assert "no speedup was measured" in text
    for phrase in ("Saint detected Linux.", "Linux:", "Windows:", "macOS:"):
        assert phrase in text
    assert err.getvalue() == ""


def test_cli_loads_inputs_and_lists_dropped_drafters(tmp_path, monkeypatch):
    path = write_inputs(tmp_path)
    linux = sensor("linux")
    monkeypatch.setattr(oslayer, "detect", lambda **_kwargs: linux)
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli.main(["spec-candidates", "--inputs", str(path)])
    assert rc == 0
    text = out.getvalue()
    assert "draft-mtp-n2" in text
    assert "no dflash2 draft file supplied" in text
    assert err.getvalue() == ""


def test_unknown_os_withholds_recommendation_and_prints_exact_sentence(tmp_path):
    path = write_inputs(tmp_path)
    out = io.StringIO()
    rc = spec_candidates_cli.cmd_spec_candidates(
        type("Args", (), {"inputs": str(path)})(),
        sensor=sensor("unknown"), out=out, err=io.StringIO())
    text = out.getvalue()
    assert rc == 0
    assert text.count(UNKNOWN) == 1
    assert "no candidate is recommended" in text
    assert "Detected OS: unknown." in text


def test_missing_inputs_explains_and_does_not_invent_candidates():
    err = io.StringIO()
    rc = spec_candidates_cli.cmd_spec_candidates(
        type("Args", (), {"inputs": None})(),
        sensor=sensor("unknown"), out=io.StringIO(), err=err)
    text = err.getvalue()
    assert rc == 2
    assert "Inputs needed" in text
    assert "help_text" in text
    assert "draft_files" in text
    assert "free_vram_mib" in text
    assert "Detected OS: unknown." in text
    assert text.count(UNKNOWN) == 1
    assert all(name + ":" in text for name in ("Linux", "Windows", "macOS"))
    assert "draft-mtp-n1" not in text


@pytest.mark.parametrize("data", [
    "not-json",
    json.dumps([]),
    json.dumps({"help_text": 3, "draft_files": [], "free_vram_mib": 1}),
    json.dumps({"help_text": HELP, "draft_files": [{"path": 1}],
                "free_vram_mib": 1}),
    json.dumps({"help_text": HELP,
                "draft_files": [{"path": "/models/mtp.gguf",
                                 "size_bytes": "big"}],
                "free_vram_mib": 1}),
    json.dumps({"help_text": HELP, "draft_files": [],
                "free_vram_mib": "lots"}),
])
def test_invalid_inputs_exit_two_with_os_explanation(tmp_path, data):
    path = write_inputs(tmp_path, data=data)
    out, err = io.StringIO(), io.StringIO()
    rc = spec_candidates_cli.cmd_spec_candidates(
        type("Args", (), {"inputs": str(path)})(),
        sensor=sensor("unknown"), out=out, err=err)
    assert rc == 2
    assert "spec-candidates:" in err.getvalue()
    assert err.getvalue().count(UNKNOWN) == 1
    assert all(name + ":" in err.getvalue()
               for name in ("Linux", "Windows", "macOS"))
    assert out.getvalue() == ""


def test_missing_file_and_usage_error_exit_two_with_os_notes(tmp_path, monkeypatch):
    unknown = sensor("unknown")
    monkeypatch.setattr(oslayer, "detect", lambda **_kwargs: unknown)
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
        assert cli.main(["spec-candidates", "--inputs",
                         str(tmp_path / "missing.json")]) == 2
    assert UNKNOWN in stderr.getvalue()
    assert all(name + ":" in stderr.getvalue()
               for name in ("Linux", "Windows", "macOS"))

    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr), pytest.raises(SystemExit) as exc:
        cli.main(["spec-candidates", "--unknown-option"])
    assert exc.value.code == 2
    assert UNKNOWN in stderr.getvalue()
    assert all(name + ":" in stderr.getvalue()
               for name in ("Linux", "Windows", "macOS"))
