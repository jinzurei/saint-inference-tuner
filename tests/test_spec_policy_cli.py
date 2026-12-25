"""Read-only spec-policy CLI tests using caller-supplied observations only."""
import contextlib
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
from saint_observer import cli, cli_ui, oslayer, spec_policy, spec_policy_cli  # noqa: E402

UNKNOWN = "Saint could not confirm support on this machine, so it will not recommend this."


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


def _args(inputs=None, as_json=False):
    return types.SimpleNamespace(inputs=inputs, json=as_json)


def write_inputs(tmp_path, data, name="spec-policy-inputs.json"):
    path = tmp_path / name
    path.write_text(data if isinstance(data, str) else json.dumps(data),
                    encoding="utf-8")
    print("PERSISTENT_SPEC_POLICY_INPUTS_PATH=%s" % path, file=sys.stderr, flush=True)
    return path


def run_handler(data, tmp_path, os_name="linux", as_json=False):
    path = write_inputs(tmp_path, data)
    out, err = io.StringIO(), io.StringIO()
    rc = spec_policy_cli.show_spec_policy(
        _args(str(path), as_json), sensor=sensor(os_name), out=out, err=err)
    return rc, out.getvalue(), err.getvalue(), path


def good_acceptance_payload():
    return {
        "policy": {"calib_steps": 2, "explore_every": 0},
        "observations": [
            {"k": 0, "n_accepted": 0, "seconds": 0.030},
            {"k": 0, "n_accepted": 0, "seconds": 0.030},
            {"k": 3, "n_accepted": 3, "seconds": 0.032},
            {"k": 3, "n_accepted": 3, "seconds": 0.032},
            {"k": 3, "n_accepted": 3, "seconds": 0.032},
            {"k": 3, "n_accepted": 3, "seconds": 0.032},
        ],
    }


def low_utility_payload():
    return {
        "policy": {"calib_steps": 0, "explore_every": 0},
        "switch": {"window": 2, "n_bad": 2, "backoff0": 4},
        "observations": [
            {"k": 2, "n_accepted": 0, "seconds": 0.05,
             "tokens": 1.0, "t_k": 1.5, "t_0": 1.0}
            for _ in range(4)
        ],
    }


def test_replay_prints_chosen_k_and_report_only_notice(tmp_path):
    path = write_inputs(tmp_path, good_acceptance_payload())
    before = path.read_bytes()
    out, err = io.StringIO(), io.StringIO()
    rc = spec_policy_cli.show_spec_policy(
        _args(str(path)), sensor=sensor("linux"), out=out, err=err)
    text = out.getvalue()
    assert rc == 0
    assert err.getvalue() == ""
    assert path.read_bytes() == before
    assert "Observations replayed: 6" in text
    assert "Chosen K for next step: 3" in text
    assert "Drafting stays on: yes" in text
    assert ("Items 23 and 24 stay open for Jin: this command reports the "
            "policy calculation only and does not accept the bounded "
            "identity claims.") in text
    assert "Off by default: this is a report of the policy calculation, not a change to generation." in text
    assert "No engine was started, nothing was measured, no setting was changed, and no weights were edited." in text
    assert "Stock weights only, and no speedup was measured or is claimed." in text
    assert "Changes output: live K>0 drafting is opt-in" in text
    assert "lossless fixed K=0" in text
    assert "Spec policy OS notes" in text
    assert "Saint detected Linux." in text
    for phrase in ("\u2014", "\u2013"):
        assert phrase not in text


def test_replay_prints_drafting_off_and_zero_chosen_k(tmp_path):
    rc, out, err, _ = run_handler(low_utility_payload(), tmp_path)
    assert rc == 0
    assert err == ""
    assert "Drafting stays on: no" in out
    assert "Chosen K for next step: 0" in out
    assert "Session switch events: off" in out
    assert "Last completed window utility: 0.6667" in out


def test_replay_uses_engine_defaults_and_order():
    payload = {
        "policy": {"k_set": [0, 1, 2], "calib_steps": 1, "explore_every": 0,
                   "prior_accept": 0.5, "ema": 0.5},
        "switch": {"window": 1, "n_bad": 1},
        "observations": [
            {"k": 0, "n_accepted": 0, "seconds": 0.02},
            {"k": 2, "n_accepted": 2, "seconds": 0.03},
        ],
    }
    report = spec_policy_cli.replay(payload)
    expected_pol = spec_policy.KPolicy(k_set=(0, 1, 2), calib_steps=1,
                                       explore_every=0, prior_accept=0.5, ema=0.5)
    expected_sw = spec_policy.SessionSwitch(window=1, n_bad=1)
    expected_pol.observe(0, 0, 0.02)
    expected_sw.observe(1, 0, expected_pol.step_time(0), expected_pol.step_time(0))
    expected_pol.observe(2, 2, 0.03)
    expected_sw.observe(3, 2, expected_pol.step_time(2), expected_pol.step_time(0))
    assert report["chosen_k"] == expected_pol.choose()
    assert report["drafting"] is expected_sw.drafting()
    assert report["acceptance"] == pytest.approx(expected_pol.acc)
    assert report["expected_tokens"]["2"] == pytest.approx(expected_pol.expected_tokens(2))


def test_top_level_list_of_observations_is_accepted(tmp_path):
    rc, out, err, _ = run_handler(
        [{"k": 0, "n_accepted": 0, "seconds": 0.03}], tmp_path)
    assert rc == 0
    assert err == ""
    assert "Observations replayed: 1" in out
    assert "Chosen K for next step: 0" in out


def test_empty_observations_list_does_not_invent_steps(tmp_path):
    rc, out, err, _ = run_handler({"observations": []}, tmp_path)
    assert rc == 0
    assert err == ""
    assert "Observations replayed: 0" in out
    assert "Chosen K for next step: 0" in out
    assert "Drafting stays on: yes" in out


def test_missing_inputs_explains_needs_and_exits_2_without_inventing():
    out, err = io.StringIO(), io.StringIO()
    rc = spec_policy_cli.show_spec_policy(
        _args(None), sensor=sensor("unknown"), out=out, err=err)
    text = err.getvalue()
    assert rc == 2
    assert out.getvalue() == ""
    assert "Inputs needed: --inputs PATH" in text
    assert "Saint does not start an engine, measure, or invent observations." in text
    assert UNKNOWN in text
    assert "Chosen K for next step" not in text


@pytest.mark.parametrize("os_name", ["linux", "windows", "macos", "unknown"])
def test_per_feature_os_explanation_on_success(tmp_path, os_name):
    rc, out, err, _ = run_handler(good_acceptance_payload(), tmp_path, os_name=os_name)
    assert rc == 0
    assert err == ""
    assert "Per-step draft length policy (KPolicy):" in out
    assert "Live early stop (SessionSwitch):" in out
    for label in ("Linux:", "Windows:", "macOS:"):
        assert out.count(label) == 2
    if os_name == "unknown":
        assert UNKNOWN in [line.strip() for line in out.splitlines()]
    else:
        assert UNKNOWN not in out


@pytest.mark.parametrize("system", ["Plan9", "FreeBSD", "Haiku", ""])
def test_unconfirmed_platforms_print_exact_unknown_sentence(tmp_path, system):
    detected = oslayer.detect(platform_system=system, machine="x86_64", env={},
                              which=lambda _n: None, read_text=lambda _p: None,
                              run=lambda _a: None)
    assert detected["os"] == "unknown"
    rc, out, err, _ = run_handler({"observations": []}, tmp_path)
    notes = spec_policy_cli.os_explanation(detected)
    assert UNKNOWN in [line.strip() for line in notes.splitlines()]

    out, err = io.StringIO(), io.StringIO()
    path = write_inputs(tmp_path, {"observations": []}, "unconfirmed.json")
    rc = spec_policy_cli.show_spec_policy(
        _args(str(path)), sensor=detected, out=out, err=err)
    assert rc == 0
    assert err.getvalue() == ""
    assert UNKNOWN in [line.strip() for line in out.getvalue().splitlines()]


def test_arbitrary_os_name_in_sensor_is_unconfirmed():
    notes = spec_policy_cli.os_explanation({"os": "solaris", "features": {}})
    assert UNKNOWN in [line.strip() for line in notes.splitlines()]
    assert "OS detected: unknown." in notes


@pytest.mark.parametrize("data", [
    "not-json",
    "{}",
    '{"observations": "nope"}',
    '[{"k": 3, "n_accepted": 4, "seconds": 0.03}]',
    '[{"k": -1, "n_accepted": 0, "seconds": 0.03}]',
    '[{"k": 99, "n_accepted": 0, "seconds": 0.03}]',
    '[{"k": 1, "n_accepted": 0, "seconds": -0.01}]',
    '[{"k": true, "n_accepted": 0, "seconds": 0.03}]',
    '[{"k": 1, "n_accepted": 0}]',
    '[{"k": 1, "n_accepted": 0, "seconds": 0.03, "t_0": 0}]',
    '{"policy": {"k_set": [1, 2]}, "observations": []}',
    '{"policy": {"typo": 1}, "observations": []}',
    '{"switch": {"window": 0}, "observations": []}',
    '{"switch": {"backoff0": 8, "backoff_max": 4}, "observations": []}',
    '{"policy": {"prior_accept": 1.5}, "observations": []}',
    '{"policy": {"ema": 1.5}, "observations": []}',
    '{"policy": {"ema": 0.0}, "observations": []}',
])
def test_invalid_inputs_exit_2_with_os_notes(tmp_path, data):
    path = write_inputs(tmp_path, data)
    out, err = io.StringIO(), io.StringIO()
    rc = spec_policy_cli.show_spec_policy(
        _args(str(path)), sensor=sensor("unknown"), out=out, err=err)
    text = err.getvalue()
    assert rc == 2
    assert out.getvalue() == ""
    assert "spec-policy:" in text
    assert "Inputs needed:" in text
    assert "Per-step draft length policy (KPolicy):" in text
    assert "Live early stop (SessionSwitch):" in text
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in text
    assert UNKNOWN in text


def test_missing_file_exits_2_with_os_notes(tmp_path):
    out, err = io.StringIO(), io.StringIO()
    rc = spec_policy_cli.show_spec_policy(
        _args(str(tmp_path / "does-not-exist.json")),
        sensor=sensor("macos"), out=out, err=err)
    assert rc == 2
    assert out.getvalue() == ""
    assert "spec-policy:" in err.getvalue()
    assert "Saint detected macOS on Apple Silicon." in err.getvalue()


@pytest.mark.parametrize("argv", [
    ["spec-policy", "--bogus"],
    ["spec-policy", "--inputs"],
])
def test_usage_error_prints_per_feature_os_notes_and_exits_2(argv, monkeypatch, capsys):
    unknown = sensor("unknown")
    monkeypatch.setattr(oslayer, "detect", lambda **_kw: unknown)
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2
    text = capsys.readouterr().err
    assert "Spec policy OS notes" in text
    assert "Per-step draft length policy (KPolicy):" in text
    assert "Live early stop (SessionSwitch):" in text
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in text
    assert UNKNOWN in text


def test_cli_main_replay_and_json_output(tmp_path, monkeypatch, capsys):
    linux = sensor("linux")
    monkeypatch.setattr(oslayer, "detect", lambda **_kw: linux)
    path = write_inputs(tmp_path, good_acceptance_payload())
    capsys.readouterr()
    assert cli.main(["spec-policy", "--inputs", str(path)]) == 0
    captured = capsys.readouterr()
    assert "Chosen K for next step: 3" in captured.out
    assert captured.err == ""

    assert cli.main(["spec-policy", "--inputs", str(path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["chosen_k"] == 3
    assert payload["drafting"] is True
    assert payload["steps_replayed"] == 6
    assert payload["os"] == "linux"
    assert payload["measured_speedup"] is False
    assert payload["accepted_bounded_identity_claims"] is False
    assert payload["changes_output_vs_no_draft"] is True
    assert payload["last_utility"] is None
    assert "Changes output: live K>0 drafting is opt-in" in payload["report_only"]
    assert "does not accept the bounded identity claims" in payload["report_only"]
    assert "Spec policy OS notes" in payload["os_explanation"]


def test_cli_main_missing_inputs_returns_2(monkeypatch, capsys):
    linux = sensor("linux")
    monkeypatch.setattr(oslayer, "detect", lambda **_kw: linux)
    assert cli.main(["spec-policy"]) == 2
    err = capsys.readouterr().err
    assert "Inputs needed:" in err
    assert "Saint detected Linux." in err


def test_expert_ui_show_spec_policy_replays_file(tmp_path):
    path = write_inputs(tmp_path, good_acceptance_payload(), "ui-spec-policy.json")
    linux = sensor("linux")
    deps = cli_ui.CliUiDeps(plan_fn=lambda: {
        "hardware": {}, "cpu": {}, "memory": {}, "models_found": 0,
        "chosen_model": {}, "actions": [], "notes": [], "os_notes": [],
    }, os_sensor=linux)
    back = len(cli_ui.EXPERT_FEATURES) + 1
    quit_expert = len(cli_ui.EXPERT_FEATURES) + 2
    index = next(i for i, (fid, _) in enumerate(cli_ui.EXPERT_FEATURES, 1)
                 if fid == "spec-policy")
    ui = cli_ui.CliUi(
        stdin=io.StringIO("1\n%d\n%s\n%d\n4\n" % (index, path, back)),
        stdout=io.StringIO(), stderr=io.StringIO(), deps=deps, is_tty=lambda: True)
    assert ui.run() == 0
    text = ui.out.getvalue()
    assert "Chosen K for next step: 3" in text
    assert "Drafting stays on: yes" in text
    assert "does not accept the bounded identity claims" in text
    assert "Saint detected Linux." in text
