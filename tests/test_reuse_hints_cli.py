"""Read-only CLI tests for the n-gram RAM residency and prefix reuse hints."""
import contextlib
import io
import os
import sys
from unittest import mock

import pytest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "src")
sys.path.insert(0, SRC)

from saint_observer import cli, describe, oslayer, reuse_hints_cli

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE


def sensor(name):
    return {"os": name, "features": {}, "chip": "apple_silicon"}


@pytest.mark.parametrize("name,detected", [
    ("linux", "Saint detected Linux."),
    ("windows", "Saint detected Windows."),
    ("macos", "Saint detected macOS on Apple Silicon."),
    ("unknown", UNKNOWN_PHRASE),
])
def test_report_reuses_both_hint_functions_and_explains_each_os(name, detected):
    report = reuse_hints_cli.build_report(
        spec_type="ngram-mod", agent_loop=True, shared_prefix_tokens=1200,
        sensor=sensor(name))
    text = reuse_hints_cli.render_text(report)
    assert report["ngram_ram_residency_hint"]["applies"] is True
    assert report["prefix_reuse_hint"]["applies"] is True
    assert text.count(detected) == 2
    for feature in ("OS support for ngram RAM residency:",
                    "OS support for prefix reuse:"):
        assert feature in text
    for os_label in ("Linux:", "Windows:", "macOS:"):
        assert text.count(os_label) == 2
    assert "Nothing is started or changed" in text
    assert "no measured speedup is claimed" in text
    if name == "unknown":
        assert report["recommendation_withheld"] is True
        assert text.count(UNKNOWN_PHRASE) == 2
        assert "No hint is recommended on this machine." in text
        assert "Hint:" not in text
    else:
        assert report["recommendation_withheld"] is False
        assert "keep the n-gram table resident in RAM" in text
        assert "enable prompt-prefix caching" in text
        assert "output-neutral" in text


def test_nonstandard_os_name_is_unconfirmed():
    report = reuse_hints_cli.build_report(
        spec_type="ngram-mod", agent_loop=True, shared_prefix_tokens=900,
        sensor=sensor("Darwin"))
    assert report["os_confirmed"] is False
    assert reuse_hints_cli.render_text(report).count(UNKNOWN_PHRASE) == 2


def test_parser_and_describe_include_options_and_examples():
    parser = cli.build_parser("saint-tuner")
    command = next(action for action in parser._actions
                   if action.dest == "command").choices["reuse-hints"]
    flags = {flag for action in command._actions for flag in action.option_strings}
    assert {"--spec-type", "--agent-loop", "--shared-prefix-tokens",
            "--min-prefix-tokens"} <= flags
    help_text = command.format_help()
    assert "examples:" in help_text
    assert "saint-tuner reuse-hints" in help_text
    entry = next(item for item in describe.build_manifest(parser)["subcommands"]
                 if item["name"] == "reuse-hints")
    assert {flag["name"] for flag in entry["flags"]} >= {
        "--spec-type", "--agent-loop", "--shared-prefix-tokens",
        "--min-prefix-tokens"}


@pytest.mark.parametrize("name", ["linux", "windows", "macos", "unknown"])
def test_usage_error_keeps_each_feature_os_explanation_and_exits_two(name):
    out, err = io.StringIO(), io.StringIO()
    with mock.patch.object(oslayer, "detect", return_value=sensor(name)), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
            pytest.raises(SystemExit) as exc:
        cli.main(["reuse-hints", "--shared-prefix-tokens", "not-a-number"])
    assert exc.value.code == 2
    text = err.getvalue()
    assert "OS support for ngram RAM residency:" in text
    assert "OS support for prefix reuse:" in text
    for os_label in ("Linux:", "Windows:", "macOS:"):
        assert os_label in text
    if name == "unknown":
        assert text.count(UNKNOWN_PHRASE) == 2


@pytest.mark.parametrize("option", ["--shared-prefix-tokens", "--min-prefix-tokens"])
@pytest.mark.parametrize("name", ["linux", "windows", "macos", "unknown"])
def test_negative_token_count_is_usage_error_with_os_notes(option, name):
    err = io.StringIO()
    with mock.patch.object(oslayer, "detect", return_value=sensor(name)), \
            contextlib.redirect_stderr(err), pytest.raises(SystemExit) as exc:
        cli.main(["reuse-hints", option, "-1"])
    assert exc.value.code == 2
    assert "OS support for ngram RAM residency:" in err.getvalue()
    assert "OS support for prefix reuse:" in err.getvalue()


def test_cli_prints_both_applicable_hints_and_output_labels(monkeypatch):
    monkeypatch.setattr(oslayer, "detect", lambda: sensor("linux"))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert cli.main([
            "reuse-hints", "--spec-type", "ngram-mod", "--agent-loop",
            "--shared-prefix-tokens", "1200",
        ]) == 0
    text = out.getvalue()
    assert "Hint (observed single-run community result, not a guarantee)" in text
    assert "Hint (output-neutral)" in text
    assert "changes output" not in text


def test_hint_functions_are_called_with_the_cli_arguments(monkeypatch):
    calls = []

    def ngram(spec_type=None):
        calls.append(("ngram", spec_type))
        return {"applies": False, "reason": "not applicable"}

    def prefix(agent_loop=False, shared_prefix_tokens=0,
               min_prefix_tokens=512):
        calls.append(("prefix", agent_loop, shared_prefix_tokens,
                      min_prefix_tokens))
        return {"applies": False, "reason": "not applicable"}

    monkeypatch.setattr(reuse_hints_cli.hints, "ngram_ram_residency_hint",
                        ngram)
    monkeypatch.setattr(reuse_hints_cli.hints, "prefix_reuse_hint", prefix)
    report = reuse_hints_cli.build_report(
        spec_type="ngram-mod", agent_loop=True, shared_prefix_tokens=900,
        min_prefix_tokens=640, sensor=sensor("linux"))
    assert calls == [
        ("ngram", "ngram-mod"),
        ("prefix", True, 900, 640),
    ]
    assert report["measured_speedup"] is None
