"""Tests for parsing caller-supplied metrics and timing logs without network access."""
import contextlib
import io
import os
import sys
import tempfile
from unittest import mock

import pytest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import cli, metrics_source, metrics_source_cli, oslayer

PROMETHEUS = '# HELP requests_total Requests\nrequests_total{method="GET"} 7\n'
TIMINGS = (
    "prompt eval time = 100.00 ms / 10 tokens (10.00 ms per token, 100.00 tokens per second)\n"
    "eval time = 200.00 ms / 40 tokens (5.00 ms per token, 200.00 tokens per second)\n"
)
UNKNOWN_PHRASE = (
    "Saint could not confirm support on this machine, so it will not recommend this."
)
TEST_ROOT = tempfile.mkdtemp(prefix="saint-metrics-source-cli-",
                             dir=os.environ.get("TMPDIR"))
print("PERSISTENT_METRICS_SOURCE_TEST_TEMP_PATH=%s" % TEST_ROOT,
      file=sys.stderr, flush=True)


def simulated_sensor(system):
    return oslayer.detect(platform_system=system, machine="x86_64", env={},
                          which=lambda _name: None, read_text=lambda _path: None)


def invoke(args, sensor):
    out, err = io.StringIO(), io.StringIO()
    with mock.patch.object(oslayer, "detect", return_value=sensor), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli.main(args)
    return rc, out.getvalue(), err.getvalue()


def local_file(name, text):
    path = os.path.join(TEST_ROOT, name)
    with open(path, "x", encoding="utf-8") as file:
        file.write(text)
    return path


def test_cli_parses_both_caller_files_and_prints_ordered_fallbacks():
    metrics_path = local_file("sample.metrics", PROMETHEUS)
    log_path = local_file("sample.log", TIMINGS)
    sensor = simulated_sensor("Linux")
    with mock.patch.dict(os.environ, {"SAINT_METRICS_PATH": "/custom/metrics"}), \
            mock.patch.object(metrics_source, "default_fetch",
                              side_effect=AssertionError("network fetch called")), \
            mock.patch.object(metrics_source, "fetch_metrics",
                              side_effect=AssertionError("fetch helper called")):
        rc, out, err = invoke([
            "metrics-source", "--metrics-file", metrics_path, "--log-file", log_path,
        ], sensor)
    assert rc == 0, err
    expected_order = [
        "  1. /metrics",
        "  2. /custom/metrics",
        "  3. /v1/metrics",
        "  4. /api/metrics",
        "  5. /llama/metrics",
        "  6. /server/metrics",
    ]
    assert [out.index(path) for path in expected_order] == sorted(
        out.index(path) for path in expected_order)
    assert "requests_total{method=\"GET\"} 7.0" in out
    assert "timing lines: 2" in out
    assert "prompt: 10 tokens" in out
    assert "decode: 40 tokens" in out
    assert "Saint detected Linux." in out
    assert all(name in out for name in ("Linux:", "Windows:", "macOS:"))
    assert "No server was contacted" in out


@pytest.mark.parametrize("kind", ["metrics", "log"])
def test_either_caller_file_can_be_parsed_alone(kind):
    sensor = simulated_sensor("Windows")
    if kind == "metrics":
        path = local_file("metrics-only.metrics", PROMETHEUS)
        args = ["metrics-source", "--metrics-file", path]
        expected = 'requests_total{method="GET"} 7.0'
        absent = "llama.cpp timing log:"
    else:
        path = local_file("log-only.log", TIMINGS)
        args = ["metrics-source", "--log-file", path]
        expected = "timing lines: 2"
        absent = "Prometheus metrics file:"
    rc, out, err = invoke(args, sensor)
    assert rc == 0, err
    assert expected in out
    assert absent not in out
    assert "Saint detected Windows." in out


def test_missing_files_and_unreadable_file_exit_two_with_os_explanation():
    sensor = simulated_sensor("Plan9")
    rc, out, err = invoke(["metrics-source"], sensor)
    assert rc == 2
    assert out == ""
    assert "needs at least one of --metrics-file PATH or --log-file PATH" in err
    assert UNKNOWN_PHRASE in err
    assert all(name in err for name in ("Linux:", "Windows:", "macOS:"))
    assert "  1. /metrics" in err

    rc, out, err = invoke([
        "metrics-source", "--metrics-file", os.path.join(TEST_ROOT, "absent.metrics"),
    ], sensor)
    assert rc == 2
    assert out == ""
    assert "could not read caller-supplied file" in err
    assert UNKNOWN_PHRASE in err
    assert all(name in err for name in ("Linux:", "Windows:", "macOS:"))


def test_usage_error_still_prints_feature_os_explanation():
    out, err = io.StringIO(), io.StringIO()
    with mock.patch.object(oslayer, "detect",
                           return_value=simulated_sensor("Darwin")), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
            pytest.raises(SystemExit) as raised:
        cli.main(["metrics-source", "--metrics-file"])
    assert raised.value.code == 2
    assert "Saint detected macOS" in err.getvalue()
    assert all(name in err.getvalue() for name in ("Linux:", "Windows:", "macOS:"))


@pytest.mark.parametrize("system,expected", [
    ("Linux", "Saint detected Linux."),
    ("Windows", "Saint detected Windows."),
    ("Darwin", "Saint detected macOS on Intel."),
    ("Plan9", UNKNOWN_PHRASE),
])
def test_feature_os_explanation_names_detection_and_all_platform_differences(system, expected):
    text = metrics_source_cli.os_explanation(simulated_sensor(system))
    assert expected in text
    assert all(name in text for name in ("Linux:", "Windows:", "macOS:"))
    if system == "Plan9":
        assert text.count(UNKNOWN_PHRASE) == 1
