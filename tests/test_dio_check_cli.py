"""Tests for read-only replay of caller-supplied direct I/O measurements."""
import contextlib
import io
import json
import os
import sys
import tempfile
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)

import test_tmproot  # noqa: F401,E402
from saint_observer import cli, oslayer  # noqa: E402


def persistent_dir():
    path = tempfile.mkdtemp(prefix="saint-dio-check-")
    print("PERSISTENT_DIO_CHECK_TEST_TEMP_PATH=%s" % path,
          file=sys.stderr, flush=True)
    return path


def sensor(system):
    platform_system = {"linux": "Linux", "windows": "Windows",
                       "macos": "Darwin", "unknown": "Plan9"}[system]
    return oslayer.detect(platform_system=platform_system, machine="x86_64",
                          env={}, which=lambda _name: None,
                          read_text=lambda _path: None)


def strong_pairs(identity_ok=True):
    return [
        {"current": {"prompt_tps": 100.0, "decode_tps": 5.0},
         "direct_io": {"prompt_tps": 100.0, "decode_tps": 12.0},
         "identity_ok": identity_ok}
        for _ in range(12)
    ]


def write_measurements(pairs):
    path = os.path.join(persistent_dir(), "pairs.json")
    with open(path, "x", encoding="utf-8") as file:
        json.dump({"pairs": pairs}, file)
    return path


def run_command(argv, os_sensor):
    out, err = io.StringIO(), io.StringIO()
    with mock.patch.object(oslayer, "detect", return_value=os_sensor), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli.main(argv)
    return rc, out.getvalue(), err.getvalue()


def test_replays_recorded_pairs_and_reports_metrics_separately():
    path = write_measurements(strong_pairs())
    rc, out, err = run_command(
        ["dio-check", "--measurements", path], sensor("linux"))
    assert rc == 0
    assert not err
    assert "decode" in out and "prompt" in out
    assert "decode +140.0%" in out
    assert "prompt +0.0%" in out
    assert "Decision: keep" in out
    assert "Reason: decode faster, prompt not worse" in out
    assert "no benchmark run" in out
    assert "No setting was applied" in out
    assert "Saint detected Linux." in out


def test_unknown_os_withholds_keep_and_explains_each_platform():
    path = write_measurements(strong_pairs())
    rc, out, _ = run_command(
        ["dio-check", "--measurements", path], sensor("unknown"))
    assert rc == 0
    assert "Decision: ask" in out
    assert "keep withheld" in out
    assert "Saint could not confirm support on this machine, so it will not recommend this." in out
    for platform in ("Linux:", "Windows:", "macOS:"):
        assert platform in out


def test_unsupported_known_os_withholds_keep():
    path = write_measurements(strong_pairs())
    for system, detected in (("windows", "Saint detected Windows."),
                             ("macos", "Saint detected macOS")):
        rc, out, _ = run_command(
            ["dio-check", "--measurements", path], sensor(system))
        assert rc == 0
        assert detected in out
        assert "Decision: ask" in out
        assert "does not support this direct I/O feature" in out
        assert "Linux:" in out and "Windows:" in out and "macOS:" in out


def test_identity_failure_reverts():
    path = write_measurements(strong_pairs(identity_ok=False))
    rc, out, _ = run_command(
        ["dio-check", "--measurements", path], sensor("linux"))
    assert rc == 0
    assert "Decision: revert" in out
    assert "output changed with direct I/O" in out


def test_missing_or_incomplete_measurements_exit_two_with_os_notes():
    missing_path = os.path.join(persistent_dir(), "missing.json")
    for args in (["dio-check"], ["dio-check", "--measurements", missing_path]):
        rc, out, err = run_command(args, sensor("unknown"))
        assert rc == 2
        assert not out
        assert "3 to 12 recorded pairs" in err
        assert oslayer.UNKNOWN_PHRASE in err
        assert all(label in err for label in ("Linux:", "Windows:", "macOS:"))


def test_usage_error_still_prints_feature_os_notes():
    out, err = io.StringIO(), io.StringIO()
    with mock.patch.object(oslayer, "detect", return_value=sensor("unknown")), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            cli.main(["dio-check", "--not-an-option"])
        except SystemExit as exc:
            assert exc.code == 2
        else:
            raise AssertionError("usage error should exit 2")
    assert oslayer.UNKNOWN_PHRASE in err.getvalue()
    assert all(label in err.getvalue() for label in ("Linux:", "Windows:", "macOS:"))


def test_rejects_malformed_pairs_without_claiming_a_speedup():
    incomplete = [{"current": {"prompt_tps": 100, "decode_tps": 5},
                   "identity_ok": True}
                  for _ in range(3)]
    path = write_measurements(incomplete)
    rc, out, err = run_command(
        ["dio-check", "--measurements", path], sensor("linux"))
    assert rc == 2
    assert "missing the direct_io measurements" in err
    assert "Linux:" in err and "Windows:" in err and "macOS:" in err
    assert "speedup" not in out


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__]))
