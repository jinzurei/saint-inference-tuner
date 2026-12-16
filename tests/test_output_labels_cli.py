"""CLI and expert-menu tests for the read-only output-labels command (item 21).

Reuses output_labels.options; all quality inputs are caller-supplied, no GPU
is queried, no engine is started, and nothing is written or deleted.
"""
import ast
import contextlib
import io
import json
import os
import sys

import pytest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "src")
sys.path.insert(0, SRC)

from saint_observer import cli, cli_ui, guardrails, oslayer, output_labels_cli  # noqa: E402

_REAL_DETECT = oslayer.detect
UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE
DETECTED_PHRASE = {
    "linux": "Saint detected Linux.",
    "windows": "Saint detected Windows.",
    "macos": "Saint detected macOS on Apple Silicon.",
    "unknown": UNKNOWN_PHRASE,
}


def _sensor(os_name="linux"):
    platform = {"linux": "Linux", "windows": "Windows",
                "macos": "Darwin", "unknown": "Plan9"}[os_name]
    arch = "arm64" if os_name == "macos" else "x86_64"
    return _REAL_DETECT(platform_system=platform, machine=arch, env={},
                        which=lambda _name: None, run=lambda _argv: None,
                        read_text=lambda _p: None)


def _run_cli(monkeypatch, args, sensor=None):
    seen = {}
    default_sensor = sensor if sensor is not None else _sensor()

    def detect(**kwargs):
        seen.update(kwargs)
        if "which" in kwargs:
            assert kwargs["which"]("nvidia-smi") is None
            assert kwargs["run"](["nvidia-smi"]) is None
        return default_sensor

    monkeypatch.setattr(output_labels_cli.oslayer, "detect", detect)
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = cli.main(["output-labels", *args])
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue(), err.getvalue(), seen


def _menu_number(fid):
    return str(next(i for i, (name, _) in enumerate(cli_ui.EXPERT_FEATURES, 1)
                    if name == fid))


def test_parser_and_describe_manifest_include_output_labels():
    parser = cli.build_parser("saint-tuner")
    actions = next(action for action in parser._actions if action.dest == "command")
    command = actions.choices["output-labels"]
    flags = {option for action in command._actions for option in action.option_strings}
    assert {"--include-output-changing", "--baseline-tokens",
            "--candidate-tokens", "--baseline-probs", "--candidate-probs",
            "--json"} <= flags

    from saint_observer.describe import build_manifest
    manifest = build_manifest(parser)
    entry = next(s for s in manifest["subcommands"] if s["name"] == "output-labels")
    include = next(f for f in entry["flags"] if f["name"] == "--include-output-changing")
    assert include["type"] == "boolean"
    assert include["default"] is False
    codes = {item["code"]: item["subcommands"] for item in manifest["exit_codes"]}
    assert "output-labels" in codes[0]
    assert "output-labels" in codes[2]


@pytest.mark.parametrize("os_name", ["linux", "windows", "macos", "unknown"])
def test_os_explanation_and_usage_error_notes_cover_all_platforms(os_name, monkeypatch):
    sensor = _sensor(os_name)
    notes = output_labels_cli.os_explanation(sensor)
    assert DETECTED_PHRASE[os_name] in notes
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in notes
    assert notes.count(UNKNOWN_PHRASE) == (1 if os_name == "unknown" else 0)
    assert "\u2014" not in notes and "\u2013" not in notes

    monkeypatch.setattr(output_labels_cli.oslayer, "detect", lambda **_k: sensor)
    usage_notes = cli.usage_error_os_notes(["output-labels"])
    assert DETECTED_PHRASE[os_name] in usage_notes
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in usage_notes


def test_default_view_is_output_neutral(monkeypatch):
    code, out, err, calls = _run_cli(monkeypatch, [])
    assert code == 0, err
    assert err == ""
    assert "which" not in calls  # the command never asks for a GPU-reading probe
    for hidden in ("cache_type_k", "cache_type_v", "loop_kv_sharing",
                   "quant_file"):
        assert hidden not in out
    assert "are hidden. Pass --include-output-changing to list them." in out
    assert "put_default refuses" in out
    assert "No measured speedup is claimed." in out
    assert DETECTED_PHRASE["linux"] in out
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in out
    assert "\u2014" not in out and "\u2013" not in out

    data = json.loads(_run_cli(monkeypatch, ["--json"])[1])
    assert data["read_only"] is True
    assert data["stock_weights_only"] is True
    assert data["measured_speedup"] is None
    assert data["include_output_changing"] is False
    assert all(not o["label"].startswith("changes output")
               for o in data["options"])
    assert {o["name"] for o in data["options"]} == {
        o["name"] for o in output_labels_cli.output_labels.options()}


def test_opt_in_lists_changes_output_options(monkeypatch):
    code, out, err, _calls = _run_cli(monkeypatch, ["--include-output-changing"])
    assert code == 0, err
    for shown in ("cache_type_k", "cache_type_v", "loop_kv_sharing",
                  "quant_file"):
        assert shown in out
    assert "[changes output, opt-in]" in out
    assert "not in these builds; it can never be proposed." in out
    assert "put_default refuses" in out
    assert DETECTED_PHRASE["linux"] in out

    data = json.loads(_run_cli(
        monkeypatch, ["--include-output-changing", "--json"])[1])
    by_name = {o["name"]: o for o in data["options"]}
    for name in ("cache_type_k", "cache_type_v", "loop_kv_sharing",
                 "quant_file"):
        assert by_name[name]["label"] == "changes output"
    assert by_name["loop_kv_sharing"]["note"] == "not in these builds"
    assert data["output_changing_withheld"] is False


def test_caller_supplied_tokens_and_probs_feed_quality_delta(monkeypatch):
    code, out, err, _calls = _run_cli(monkeypatch, [
        "--include-output-changing",
        "--baseline-tokens", "101,102,103",
        "--candidate-tokens", "101,102,999",
    ])
    assert code == 0, err
    assert "prefix agreement: 0.667" in out
    assert "position-wise agreement: 0.667" in out
    assert "mean KL: not supplied" in out
    assert "measured quality delta: prefix agreement 0.667" in out

    code, out, err, _calls = _run_cli(monkeypatch, [
        "--baseline-tokens", "101, 102",
        "--candidate-tokens", '["101", "999"]',
        "--baseline-probs", '[{"a": 0.5, "b": 0.5}, {"a": 1.0}]',
        "--candidate-probs", '[{"a": 0.5, "b": 0.5}, {"a": 1.0}]',
    ])
    assert code == 0, err
    assert "prefix agreement: 0.500" in out
    assert "mean KL: 0.000000" in out

    data = json.loads(_run_cli(monkeypatch, [
        "--baseline-tokens", "101", "--candidate-tokens", "101",
        "--baseline-probs", '[{"a": 1.0}]',
        "--candidate-probs", '[{"a": 1.0}]', "--json"])[1])
    assert data["quality_delta"]["prefix_agreement"] == 1.0
    assert data["quality_delta"]["mean_kl"] == 0.0
    neutral = [o for o in data["options"]
               if not o["label"].startswith("changes output")]
    assert all("quality_delta" not in o for o in neutral)


@pytest.mark.parametrize("args,fragments", [
    (["--baseline-tokens", "1,2"], ["--candidate-tokens"]),
    (["--candidate-tokens", "1,2"], ["--baseline-tokens"]),
    (["--baseline-tokens", "1,2", "--candidate-tokens", "1,2",
      "--baseline-probs", '[{"a": 1.0}]'], ["--candidate-probs"]),
    (["--baseline-probs", '[{"a": 1.0}]',
      "--candidate-probs", '[{"a": 1.0}]'],
     ["--baseline-tokens"]),
    (["--baseline-tokens", "1,2", "--candidate-tokens", "1,2",
      "--baseline-probs", "not json",
      "--candidate-probs", '[{"a": 1.0}]'], ["not valid JSON"]),
    (["--baseline-tokens", "1,2", "--candidate-tokens", "1,2",
      "--baseline-probs", '[{"a": "x"}]',
      "--candidate-probs", '[{"a": 1.0}]'], ["must be numbers"]),
    (["--baseline-tokens", "1,2", "--candidate-tokens", "1,2",
      "--baseline-probs", '[{"a": -0.5}]',
      "--candidate-probs", '[{"a": 1.0}]'], [">= 0"]),
    (["--baseline-tokens", "1,2", "--candidate-tokens", "1,2",
      "--baseline-probs", '[[]]',
      "--candidate-probs", '[{"a": 1.0}]'], ["non-empty"]),
])
def test_bad_inputs_exit_two_with_os_notes(monkeypatch, args, fragments):
    code, out, err, _calls = _run_cli(monkeypatch, args)
    assert code == 2
    assert out == ""
    assert "error:" in err
    for fragment in fragments:
        assert fragment in err
    assert DETECTED_PHRASE["linux"] in err
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in err
    assert "\u2014" not in err


def test_argparse_unknown_option_prints_feature_os_notes(monkeypatch):
    code, out, err, _calls = _run_cli(monkeypatch, ["--bogus"])
    assert code == 2
    assert out == ""
    assert DETECTED_PHRASE["linux"] in err
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in err


@pytest.mark.parametrize("os_name", ["linux", "windows", "macos", "unknown"])
def test_success_output_names_detected_os(monkeypatch, os_name):
    code, out, err, _calls = _run_cli(
        monkeypatch, ["--include-output-changing"], sensor=_sensor(os_name))
    assert code == 0, err
    assert DETECTED_PHRASE[os_name] in out
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in out
    assert "\u2014" not in out and "\u2013" not in out


def test_unknown_os_withholds_output_changing_options(monkeypatch):
    code, out, err, _calls = _run_cli(
        monkeypatch, ["--include-output-changing"], sensor=_sensor("unknown"))
    assert code == 0, err
    assert out.count(UNKNOWN_PHRASE) >= 1
    assert "listed for information but not recommended here." in out
    assert "not recommended here: " + UNKNOWN_PHRASE in out

    data = json.loads(_run_cli(
        monkeypatch, ["--include-output-changing", "--json"],
        sensor=_sensor("unknown"))[1])
    assert data["os_confirmed"] is False
    assert data["output_changing_withheld"] is True
    for entry in data["options"]:
        if entry["label"].startswith("changes output"):
            assert entry["recommended"] is False
            assert entry["reason"] == UNKNOWN_PHRASE


def test_tokens_are_never_invented(monkeypatch):
    code, out, err, _calls = _run_cli(monkeypatch, ["--include-output-changing"])
    assert code == 0, err
    assert "quality delta" not in out
    assert "Measured quality delta" not in out


def test_ui_expert_entry_full_flow():
    sensor = _sensor("linux")
    plan = {"hardware": {}, "cpu": {}, "memory": {}, "models_found": 0,
            "chosen_model": {}, "actions": [], "notes": [], "os_notes": []}
    deps = cli_ui.CliUiDeps(plan_fn=lambda: plan, os_sensor=sensor)
    answers = "y\n101,102\n101,999\n[{\"a\": 1.0}]\n[{\"a\": 0.5, \"b\": 0.5}]\n"
    stdin = io.StringIO("1\n%s\n%s\n%s\n4\n" % (
        _menu_number("output-labels"), answers, len(cli_ui.EXPERT_FEATURES) + 1))
    out = io.StringIO()
    ui = cli_ui.CliUi(stdin=stdin, stdout=out, stderr=io.StringIO(),
                      deps=deps, is_tty=lambda: True)
    assert ui.run() == 0
    text = out.getvalue()
    assert "cache_type_k [changes output, opt-in]" in text
    assert "prefix agreement: 0.500" in text
    assert "not in these builds; it can never be proposed." in text
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in text
    assert "\u2014" not in text

    for bad_answers in ("n\n1,2\n\n", "n\n\n[oops]\n[oops]\n"):
        err_out = io.StringIO()
        err_ui = cli_ui.CliUi(
            stdin=io.StringIO(bad_answers), stdout=err_out, stderr=io.StringIO(),
            deps=deps, is_tty=lambda: True)
        err_ui.show_output_labels()
        err_text = err_out.getvalue()
        assert "error:" in err_text
        assert DETECTED_PHRASE["linux"] in err_text
        for label in ("Linux:", "Windows:", "macOS:"):
            assert label in err_text


def test_module_has_no_delete_calls_or_network_primitives():
    path = os.path.join(SRC, "saint_observer", "output_labels_cli.py")
    with open(path, encoding="utf-8") as source:
        src = source.read()
    assert guardrails.python_delete_calls(src) == []
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = {node.module.split(".")[0]}
        else:
            continue
        assert not names & {"subprocess", "socket", "urllib", "http", "shutil"}
