"""Read-only draft-policy CLI tests using supplied records only."""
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
from saint_observer import cli, draft_policy_cli, oslayer  # noqa: E402

UNKNOWN = ("Saint could not confirm support on this machine, "
           "so it will not recommend this.")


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


def sample_records(candidate_md5="same"):
    records = []
    for prompt_id in ("p1", "p2"):
        records.extend([
            {"config": {"spec_type": "none"}, "prompt_id": prompt_id,
             "class": "short", "tokens_md5": "same", "decode_tps": 10.0},
            {"config": {"spec_type": "draft-mtp", "n_max": 2,
                        "draft_file": "/models/draft.gguf"},
             "prompt_id": prompt_id, "class": "short",
             "tokens_md5": candidate_md5, "decode_tps": 12.0,
             "draft_n": 10, "draft_accepted": 8},
        ])
    return records


def write_records(directory, records):
    path = directory / "sweep-records.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    print("PERSISTENT_DRAFT_POLICY_RECORDS_PATH=%s" % path,
          file=sys.stderr, flush=True)
    return path


def test_command_reports_only_policy_computed_from_supplied_records(tmp_path):
    path = write_records(tmp_path, sample_records())
    out, err = io.StringIO(), io.StringIO()
    rc = draft_policy_cli.cmd_draft_policy(
        type("Args", (), {"records": str(path), "min_gain_pct": None})(),
        sensor=sensor("linux"), out=out, err=err)
    text = out.getvalue()
    assert rc == 0
    assert "draft-mtp n_max=2 draft.gguf" in text
    assert "beats the baseline by 20.0%" in text
    assert "No sweep was run" in text
    assert "no new speedup was measured" in text
    for phrase in ("Saint detected Linux.", "Linux:", "Windows:", "macOS:"):
        assert phrase in text
    assert err.getvalue() == ""


def test_cli_loads_records_and_applies_optional_gain_floor(tmp_path, monkeypatch):
    path = write_records(tmp_path, sample_records())
    linux = sensor("linux")
    monkeypatch.setattr(oslayer, "detect", lambda **_kwargs: linux)
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli.main(["draft-policy", "--records", str(path),
                       "--min-gain-pct", "25"])
    assert rc == 0
    assert "below the 25.0% floor" in out.getvalue()
    assert err.getvalue() == ""


def test_identity_mismatch_remains_excluded_by_shared_policy_builder(tmp_path):
    path = write_records(tmp_path, sample_records(candidate_md5="different"))
    out = io.StringIO()
    rc = draft_policy_cli.cmd_draft_policy(
        type("Args", (), {"records": str(path), "min_gain_pct": None})(),
        sensor=sensor("windows"), out=out, err=io.StringIO())
    text = out.getvalue()
    assert rc == 0
    assert "short: none" in text
    assert "output differs" in text
    assert "Saint detected Windows." in text


def test_missing_records_explains_inputs_and_unknown_os_without_inventing():
    out = io.StringIO()
    rc = draft_policy_cli.cmd_draft_policy(
        type("Args", (), {"records": None, "min_gain_pct": None})(),
        sensor=sensor("unknown"), out=out, err=io.StringIO())
    text = out.getvalue()
    assert rc == 0
    assert "caller-supplied JSON array" in text
    assert "Detected OS: unknown." in text
    assert text.count(UNKNOWN) == 1
    assert all(name + ":" in text for name in ("Linux", "Windows", "macOS"))
    assert "short:" not in text


@pytest.mark.parametrize("records", [
    "not-json",
    json.dumps({"records": []}),
    json.dumps([]),
    json.dumps([{"class": "missing fields"}]),
    json.dumps([{"config": None, "prompt_id": "p1", "class": "short",
                 "tokens_md5": "same", "decode_tps": 10.0}]),
])
def test_invalid_records_exit_two_with_os_explanation(tmp_path, records):
    path = tmp_path / "invalid-records.json"
    path.write_text(records, encoding="utf-8")
    print("PERSISTENT_DRAFT_POLICY_INVALID_PATH=%s" % path,
          file=sys.stderr, flush=True)
    out, err = io.StringIO(), io.StringIO()
    rc = draft_policy_cli.cmd_draft_policy(
        type("Args", (), {"records": str(path), "min_gain_pct": None})(),
        sensor=sensor("unknown"), out=out, err=err)
    assert rc == 2
    assert "draft-policy:" in err.getvalue()
    assert err.getvalue().count(UNKNOWN) == 1
    assert all(name + ":" in err.getvalue()
               for name in ("Linux", "Windows", "macOS"))


def test_missing_file_and_usage_error_exit_two_with_os_notes(tmp_path, monkeypatch):
    unknown = sensor("unknown")
    monkeypatch.setattr(oslayer, "detect", lambda **_kwargs: unknown)
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
        assert cli.main(["draft-policy", "--records",
                         str(tmp_path / "missing.json")]) == 2
    assert UNKNOWN in stderr.getvalue()
    assert all(name + ":" in stderr.getvalue()
               for name in ("Linux", "Windows", "macOS"))

    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr), pytest.raises(SystemExit) as exc:
        cli.main(["draft-policy", "--unknown-option"])
    assert exc.value.code == 2
    assert UNKNOWN in stderr.getvalue()
    assert all(name + ":" in stderr.getvalue()
               for name in ("Linux", "Windows", "macOS"))
