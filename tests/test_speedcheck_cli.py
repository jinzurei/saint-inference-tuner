"""Tests for the read-only speedcheck CLI replay of caller-supplied pairs."""
import io
import json
import os
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_tmproot  # noqa: F401,E402
from saint_observer import cli, cli_ui, oslayer, speedcheck, speedcheck_cli  # noqa: E402

UNKNOWN_PHRASE = "Saint could not confirm support on this machine, so it will not recommend this."


def _sensor(system="Linux", machine="x86_64"):
    return oslayer.detect(platform_system=system, machine=machine, env={},
                          which=lambda _name: None,
                          read_text=lambda _path: None,
                          run=lambda _argv: None)


def _log_tmp(tmp_path):
    print("PERSISTENT_SPEEDCHECK_TEST_TEMP_PATH=%s" % tmp_path,
          file=sys.stderr, flush=True)


def _pair(prompt_a=100.0, prompt_b=105.0, decode_a=30.0, decode_b=31.5):
    return {"A": {"prompt_tps": prompt_a, "decode_tps": decode_a},
            "B": {"prompt_tps": prompt_b, "decode_tps": decode_b}}


def _write_json(tmp_path, data, name="pairs.json"):
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def _args(inputs=None, metric="decode_tps"):
    return types.SimpleNamespace(inputs=inputs, metric=metric)


def test_list_input_replays_through_existing_confidence_sequence(tmp_path, monkeypatch):
    _log_tmp(tmp_path)
    path = _write_json(tmp_path, [_pair() for _ in range(6)])
    updates = []
    original_update = speedcheck.ConfidenceSequence.update

    def spy_update(self, d):
        updates.append(d)
        return original_update(self, d)

    monkeypatch.setattr(speedcheck.ConfidenceSequence, "update", spy_update)
    monkeypatch.setattr(oslayer, "_default_run",
                        lambda *_a, **_kw: pytest.fail("GPU/subprocess probe was called"))
    out, err = io.StringIO(), io.StringIO()
    rc = speedcheck_cli.cmd_speedcheck(_args(path), sensor=_sensor(), out=out, err=err)

    text = out.getvalue()
    assert rc == 0
    assert not err.getvalue()
    assert len(updates) == 12  # 6 pairs x 2 metrics
    assert all(abs(d - 0.05) < 1e-9 for d in updates)
    assert "Speed check replay of caller-supplied recorded pairs" in text
    assert "no new measurement was run" in text
    assert "Pairs replayed: 6" in text
    assert "Verdict from caller-supplied pairs:" in text
    assert "No benchmark was run, no server was started, no GPU was touched" in text
    assert "Saint detected Linux." in text
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in text


@pytest.mark.parametrize("payload", [
    [_pair(decode_a=30.0, decode_b=30.0)] * 5,
    {"pairs": [_pair(decode_a=30.0, decode_b=30.0)] * 5, "metric": "decode_tps"},
    {"pair-1": _pair(decode_a=30.0, decode_b=30.0),
     "pair-2": _pair(decode_a=30.0, decode_b=30.0)},
])
def test_list_and_object_input_shapes(tmp_path, payload):
    _log_tmp(tmp_path)
    path = _write_json(tmp_path, payload)
    out, err = io.StringIO(), io.StringIO()
    rc = speedcheck_cli.cmd_speedcheck(_args(path), sensor=_sensor(), out=out, err=err)

    assert rc == 0
    assert not err.getvalue()
    assert "Verdict from caller-supplied pairs: no clear win, keep current" in out.getvalue()


def test_metric_option_selects_decode_or_prompt(tmp_path):
    _log_tmp(tmp_path)
    pairs = [_pair(prompt_a=100.0, prompt_b=120.0, decode_a=30.0, decode_b=28.0)
             for _ in range(24)]
    path = _write_json(tmp_path, pairs)

    decode_out, decode_err = io.StringIO(), io.StringIO()
    assert speedcheck_cli.cmd_speedcheck(
        _args(path, metric="decode_tps"), sensor=_sensor(),
        out=decode_out, err=decode_err) == 0
    assert "Verdict from caller-supplied pairs: A faster" in decode_out.getvalue()

    prompt_out, prompt_err = io.StringIO(), io.StringIO()
    assert speedcheck_cli.cmd_speedcheck(
        _args(path, metric="prompt_tps"), sensor=_sensor(),
        out=prompt_out, err=prompt_err) == 0
    assert "Metric: prompt_tps" in prompt_out.getvalue()
    assert "Verdict from caller-supplied pairs: B faster" in prompt_out.getvalue()


def test_missing_inputs_explains_needs_and_exits_2_without_inventing_pairs(capsys):
    assert cli.main(["speedcheck"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "--inputs PATH" in captured.err
    assert "invents pairs" in captured.err
    assert "Speed check (paired A/B replay) OS notes:" in captured.err
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in captured.err


@pytest.mark.parametrize("payload", [
    [],
    {"pairs": []},
    {"pairs": "not-a-list"},
    42,
    [{"A": {"prompt_tps": 100.0, "decode_tps": 30.0}}],
    [{"A": {"prompt_tps": 100.0}, "B": {"prompt_tps": 110.0, "decode_tps": 33.0}}],
    [{"A": {"prompt_tps": 0, "decode_tps": 30.0},
      "B": {"prompt_tps": 110.0, "decode_tps": 33.0}}],
    [{"A": {"prompt_tps": True, "decode_tps": 30.0},
      "B": {"prompt_tps": 110.0, "decode_tps": 33.0}}],
    [{"A": {"prompt_tps": float("nan"), "decode_tps": 30.0},
      "B": {"prompt_tps": 110.0, "decode_tps": 33.0}}],
    [{"A": {"prompt_tps": "100", "decode_tps": 30.0},
      "B": {"prompt_tps": 110.0, "decode_tps": 33.0}}],
])
def test_invalid_pair_payloads_exit_2_with_os_notes(tmp_path, payload):
    _log_tmp(tmp_path)
    path = _write_json(tmp_path, payload)
    out, err = io.StringIO(), io.StringIO()
    rc = speedcheck_cli.cmd_speedcheck(_args(path), sensor=_sensor(), out=out, err=err)

    assert rc == 2
    assert out.getvalue() == ""
    assert "speedcheck:" in err.getvalue()
    assert "--inputs PATH" in err.getvalue()
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in err.getvalue()


def test_missing_file_and_invalid_metric_exit_2(tmp_path):
    _log_tmp(tmp_path)
    missing_out, missing_err = io.StringIO(), io.StringIO()
    rc = speedcheck_cli.cmd_speedcheck(
        _args(str(tmp_path / "missing.json")), sensor=_sensor(),
        out=missing_out, err=missing_err)
    assert rc == 2
    assert "inputs file not found" in missing_err.getvalue()

    path = _write_json(tmp_path, [_pair()])
    metric_out, metric_err = io.StringIO(), io.StringIO()
    rc = speedcheck_cli.cmd_speedcheck(
        _args(path, metric="ttft"), sensor=_sensor(),
        out=metric_out, err=metric_err)
    assert rc == 2
    assert "metric must be one of: decode_tps, prompt_tps" in metric_err.getvalue()


@pytest.mark.parametrize("system,machine,label", [
    ("Linux", "x86_64", "Linux"),
    ("Windows", "AMD64", "Windows"),
    ("Darwin", "arm64", "macOS"),
])
def test_confirmed_os_names_detected_os(tmp_path, system, machine, label):
    _log_tmp(tmp_path)
    path = _write_json(tmp_path, [_pair()])
    out, err = io.StringIO(), io.StringIO()
    rc = speedcheck_cli.cmd_speedcheck(
        _args(path), sensor=_sensor(system, machine), out=out, err=err)

    assert rc == 0
    assert not err.getvalue()
    assert "OS detected: %s" % label in out.getvalue()
    assert UNKNOWN_PHRASE not in out.getvalue()


@pytest.mark.parametrize("sensor", [
    {"os": "unknown", "features": {}},
    {"os": "freebsd", "features": {}},
])
def test_unconfirmed_os_prints_exact_sentence_and_withholds_recommendation(tmp_path, sensor):
    _log_tmp(tmp_path)
    path = _write_json(tmp_path, [_pair(decode_a=30.0, decode_b=33.0)] * 6)
    out, err = io.StringIO(), io.StringIO()
    rc = speedcheck_cli.cmd_speedcheck(_args(path), sensor=sensor, out=out, err=err)

    text = out.getvalue()
    assert rc == 0
    assert not err.getvalue()
    assert UNKNOWN_PHRASE in text.splitlines()
    assert "Recommendation withheld: OS support is unconfirmed." in text
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in text


def test_argparse_usage_error_prints_os_notes_and_never_probes_gpu(monkeypatch, capsys):
    monkeypatch.setattr(oslayer, "_default_run",
                        lambda *_a, **_kw: pytest.fail("subprocess probe was called"))
    monkeypatch.setattr(oslayer, "_default_which",
                        lambda *_a, **_kw: pytest.fail("PATH probe was called"))
    with pytest.raises(SystemExit) as exc:
        cli.main(["speedcheck", "--metric", "bogus"])

    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "Speed check (paired A/B replay) OS notes:" in err
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in err


def test_end_to_end_cli_main_replays_file(tmp_path, capsys):
    _log_tmp(tmp_path)
    path = _write_json(tmp_path, {"pairs": [_pair() for _ in range(5)]})
    assert cli.main(["speedcheck", "--inputs", path, "--metric", "prompt_tps"]) == 0
    out = capsys.readouterr().out
    assert "Pairs replayed: 5" in out
    assert "Metric: prompt_tps" in out
    assert "caller-supplied pairs" in out


def test_expert_handler_speedcheck_replay_and_missing_input(tmp_path):
    _log_tmp(tmp_path)
    path = _write_json(tmp_path, [_pair() for _ in range(4)])
    plan = {"hardware": {}, "cpu": {}, "memory": {}, "models_found": 0,
            "chosen_model": {}, "actions": [], "notes": [], "os_notes": []}
    sensor = _sensor()
    deps = cli_ui.CliUiDeps(plan_fn=lambda: plan, os_sensor=sensor)
    out = io.StringIO()
    ui = cli_ui.CliUi(stdin=io.StringIO(), stdout=out, stderr=io.StringIO(),
                      deps=deps, is_tty=lambda: True)

    answers = iter([path, "prompt_tps"])
    ui.ask = lambda prompt: next(answers)
    ui.show_speedcheck()
    text = out.getvalue()
    assert "Speed check replay of caller-supplied recorded pairs" in text
    assert "Metric: prompt_tps" in text
    assert text.count("Speed check (paired A/B replay) OS notes:") == 1

    out2 = io.StringIO()
    ui2 = cli_ui.CliUi(stdin=io.StringIO(), stdout=out2, stderr=io.StringIO(),
                       deps=deps, is_tty=lambda: True)
    ui2.ask = lambda prompt: ""
    ui2.show_speedcheck()
    assert "--inputs PATH" in out2.getvalue()
    assert out2.getvalue().count("Speed check (paired A/B replay) OS notes:") == 1


def test_expert_handler_speedcheck_unknown_os(tmp_path):
    _log_tmp(tmp_path)
    path = _write_json(tmp_path, [_pair()])
    plan = {"hardware": {}, "cpu": {}, "memory": {}, "models_found": 0,
            "chosen_model": {}, "actions": [], "notes": [], "os_notes": []}
    deps = cli_ui.CliUiDeps(plan_fn=lambda: plan, os_sensor=_sensor("Plan9"))
    out = io.StringIO()
    ui = cli_ui.CliUi(stdin=io.StringIO(), stdout=out, stderr=io.StringIO(),
                      deps=deps, is_tty=lambda: True)
    answers = iter([path, ""])
    ui.ask = lambda prompt: next(answers)
    ui.show_speedcheck()
    assert UNKNOWN_PHRASE in out.getvalue().splitlines()
    assert "Recommendation withheld" in out.getvalue()
    assert UNKNOWN_PHRASE in speedcheck_cli.os_explanation(None).splitlines()
