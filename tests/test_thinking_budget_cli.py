"""Read-only CLI wiring tests for the P17 thinking-budget hint."""

import io
import types

import pytest

from saint_observer import cli, oslayer, thinking_budget_cmd


def simulated_os(system="Linux", machine="x86_64"):
    return oslayer.detect(platform_system=system, machine=machine, env={},
                          which=lambda _name: None,
                          read_text=lambda _path: None)


@pytest.mark.parametrize("system,machine,detected", [
    ("Linux", "x86_64", "Saint detected Linux."),
    ("Windows", "AMD64", "Saint detected Windows."),
    ("Darwin", "arm64", "Saint detected macOS"),
])
def test_command_shows_opt_in_hint_and_platform_explanation(
        system, machine, detected, monkeypatch, capsys):
    sensor = simulated_os(system, machine)
    monkeypatch.setattr(oslayer, "detect", lambda: sensor)

    rc = cli.main([
        "thinking-budget", "--reasoning-model", "--budget-tokens", "1024",
        "--think-end-token-id", "42", "--bias", "-2.0",
        "--n-ctx", "8192", "--prompt-tokens", "4000", "--answer-reserve", "512",
    ])
    output = capsys.readouterr().out

    assert rc == 0
    assert detected in output
    assert "Label: changes output; opt-in." in output
    assert "Remaining reasoning-token budget: 3680." in output
    assert "--reasoning-budget 1024" in output
    assert "--logit-bias 42-2.0" in output
    assert "Saint does not apply them" in output
    assert "wall-clock time to a finished answer, not tokens per second" in output
    assert "No measured speedup is claimed" in output
    assert "Stock weights only" in output
    assert all(platform in output for platform in ("Linux:", "Windows:", "macOS:"))


def test_unmarked_model_says_hint_does_not_apply(monkeypatch, capsys):
    sensor = simulated_os()
    monkeypatch.setattr(oslayer, "detect", lambda: sensor)
    rc = cli.main(["thinking-budget"])
    output = capsys.readouterr().out

    assert rc == 0
    assert "hint does not apply" in output
    assert "is not marked as a reasoning model" in output
    assert "Label: changes output; opt-in." not in output
    assert "Saint detected Linux." in output


def test_unknown_os_prints_exact_phrase_and_withholds_recommendation(
        monkeypatch, capsys):
    sensor = simulated_os("Plan9", "x86_64")
    monkeypatch.setattr(oslayer, "detect", lambda: sensor)
    rc = cli.main(["thinking-budget", "--reasoning-model"])
    output = capsys.readouterr().out

    assert rc == 0
    assert output.count(oslayer.UNKNOWN_PHRASE) == 1
    assert "Detected OS: unknown." in output
    assert "Recommendation withheld" in output
    assert all(platform in output for platform in ("Linux:", "Windows:", "macOS:"))
    assert "Suggested flags" not in output


def test_runtime_error_keeps_os_explanation_and_returns_two(monkeypatch, capsys):
    sensor = simulated_os("Windows", "AMD64")
    monkeypatch.setattr(oslayer, "detect", lambda: sensor)
    rc = cli.main(["thinking-budget", "--reasoning-model", "--bias", "1.5"])
    captured = capsys.readouterr()

    assert rc == 2
    assert "bias requires think_end_token_id" in captured.err
    assert "Saint detected Windows." in captured.err
    assert all(platform in captured.err for platform in ("Linux:", "Windows:", "macOS:"))


@pytest.mark.parametrize("system,machine,detected", [
    ("Darwin", "arm64", "Saint detected macOS"),
    ("Plan9", "x86_64", oslayer.UNKNOWN_PHRASE),
])
def test_usage_error_keeps_os_explanation_and_returns_two(
        system, machine, detected, monkeypatch, capsys):
    sensor = simulated_os(system, machine)
    monkeypatch.setattr(oslayer, "detect", lambda: sensor)
    with pytest.raises(SystemExit) as exc:
        cli.main(["thinking-budget", "--budget-tokens", "not-an-int"])
    captured = capsys.readouterr()

    assert exc.value.code == 2
    assert detected in captured.err
    assert all(platform in captured.err for platform in ("Linux:", "Windows:", "macOS:"))


def test_partial_context_inputs_return_two_with_os_notes():
    args = types.SimpleNamespace(
        reasoning_model=True, budget_tokens=None, think_end_token_id=None,
        bias=None, n_ctx=4096, prompt_tokens=None, answer_reserve=None)
    out, err = io.StringIO(), io.StringIO()
    rc = thinking_budget_cmd.cmd_thinking_budget(
        args, sensor=simulated_os(), out=out, err=err)

    assert rc == 2
    assert "--n-ctx, --prompt-tokens, and --answer-reserve" in err.getvalue()
    assert "Saint detected Linux." in err.getvalue()
    assert "Windows:" in err.getvalue() and "macOS:" in err.getvalue()
