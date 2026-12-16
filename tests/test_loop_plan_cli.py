"""CLI and expert-menu tests for read-only shared-expert dedup loop planning.

All temporary folders are created inside TMPDIR, logged to stderr and left in
place. The tests read only synthetic GGUF headers and text logs; no weights,
engine files, services or GPU state are touched.
"""
import contextlib
import io
import json
import os
import sys
import tempfile

import pytest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "src")
sys.path.insert(0, SRC)

import test_tmproot  # noqa: F401,E402  keeps temp folders under TMPDIR
from saint_observer import cli, cli_ui, describe, gguf_bytes, loop_plan, loop_plan_cli, oslayer  # noqa: E402
from tests.test_gguf_bytes import _build_gguf  # noqa: E402

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE
DUP_LINE = "host: 8182.27 MiB for 28188.00 MiB of experts"
META_LOOPED = {
    "general.architecture": (8, "inkling2_loop"),
    "inkling2_loop.block_count": (4, 8),
    "inkling2_loop.loop.start": (4, 2),
    "inkling2_loop.loop.end": (4, 4),
    "inkling2_loop.loop.count": (4, 3),
}
TENSORS = [
    {"name": "blk.%d.attn_k.weight" % i, "dims": [25], "ggml_type": 0,
     "offset": i * 200, "size": 100}
    for i in range(8)
] + [
    {"name": "blk.%d.ffn_up_exps.weight" % i, "dims": [25], "ggml_type": 0,
     "offset": i * 200 + 100, "size": 100}
    for i in range(8)
]


def _sensor(os_name):
    platform = {"linux": "Linux", "windows": "Windows",
                "macos": "Darwin", "unknown": "Plan9"}[os_name]
    machine = "arm64" if os_name == "macos" else "x86_64"
    return oslayer.detect(platform_system=platform, machine=machine, env={},
                          which=lambda name: None,
                          read_text=lambda path: None,
                          run=lambda argv: None)


def _case_dir(label):
    path = tempfile.mkdtemp(prefix="saint-loop-plan-cli-" + label + "-")
    print("PERSISTENT_LOOP_PLAN_CLI_TEMP_PATH=%s" % path, file=sys.stderr,
          flush=True)
    return path


def _gguf(label="model"):
    path = os.path.join(_case_dir(label), "looped.gguf")
    _build_gguf(path, META_LOOPED, TENSORS)
    return path


def _run(monkeypatch, args, sensor):
    monkeypatch.setattr(loop_plan_cli.oslayer, "detect", lambda **_kwargs: sensor)
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = cli.main(["loop-plan", *args])
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue(), err.getvalue()


def _menu_number(fid):
    return str(next(i for i, (name, _) in enumerate(cli_ui.EXPERT_FEATURES, 1)
                    if name == fid))


def test_parser_describe_and_help_include_loop_plan():
    parser = cli.build_parser("saint-tuner")
    action = next(a for a in parser._actions if a.dest == "command")
    command = action.choices["loop-plan"]
    flags = {option for a in command._actions for option in a.option_strings}
    assert "--json" in flags
    assert "--engine-log" in flags
    manifest = describe.build_manifest(parser)
    entry = next(s for s in manifest["subcommands"] if s["name"] == "loop-plan")
    assert entry["help"]
    codes = {item["code"]: item["subcommands"] for item in manifest["exit_codes"]}
    assert "loop-plan" in codes[0]
    assert "loop-plan" in codes[2]


@pytest.mark.parametrize("os_name", ["linux", "windows", "macos", "unknown"])
def test_os_explanation_and_usage_notes_cover_all_platforms(os_name, monkeypatch):
    sensor = _sensor(os_name)
    notes = loop_plan_cli.os_explanation(sensor)
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in notes
    if os_name == "unknown":
        assert UNKNOWN_PHRASE in notes
    else:
        assert oslayer.detected_os_phrase(sensor) in notes
    assert "\u2014" not in notes and "\u2013" not in notes

    monkeypatch.setattr(loop_plan_cli.oslayer, "detect", lambda **_kwargs: sensor)
    usage_notes = cli.usage_error_os_notes(["loop-plan"])
    assert oslayer.detected_os_phrase(sensor) in usage_notes
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in usage_notes


@pytest.mark.parametrize("os_name", ["linux", "windows", "macos", "unknown"])
def test_usage_error_still_explains_os_and_exits_two(os_name, monkeypatch):
    code, out, err = _run(monkeypatch, ["--bad-flag"], _sensor(os_name))
    assert code == 2
    assert "Shared-expert dedup OS notes:" in err
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in err


@pytest.mark.parametrize("os_name", ["linux", "windows", "macos", "unknown"])
def test_missing_gguf_explains_inputs_os_and_invents_no_model(os_name, monkeypatch):
    code, out, err = _run(monkeypatch, [], _sensor(os_name))
    assert code == 2
    assert "caller-supplied GGUF path is required" in err
    assert "Saint never guesses a model" in err
    assert out == ""
    assert "Shared-expert dedup OS notes:" in err
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in err


@pytest.mark.parametrize("os_name", ["linux", "windows", "macos", "unknown"])
def test_missing_engine_log_explains_os_and_exits_two(os_name, monkeypatch):
    code, out, err = _run(monkeypatch, [_gguf("missing-log"), "--engine-log",
                                       "/no/such/log"], _sensor(os_name))
    assert code == 2
    assert "loop-plan:" in err
    assert out == ""
    assert "Shared-expert dedup OS notes:" in err
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in err


@pytest.mark.parametrize("os_name", ["linux", "windows", "macos"])
def test_report_reuses_loop_plan_helpers_and_labels_external_advice(os_name, monkeypatch):
    gguf = _gguf("report-" + os_name)
    log = os.path.join(_case_dir("report-log-" + os_name), "engine.log")
    with open(log, "w", encoding="utf-8") as handle:
        handle.write("load ok\n" + DUP_LINE + "\n")
    code, out, err = _run(monkeypatch, [gguf, "--engine-log", log, "--json"],
                         _sensor(os_name))
    assert code == 0, err
    assert err == ""
    report = json.loads(out)
    assert report["read_only"] is True
    assert report["stock_weights_only"] is True
    assert report["headers_only"] is True
    assert report["measured_speedup"] is None
    assert report["recommendation_withheld"] is False
    expected_layers = loop_plan.loop_report(gguf_bytes.parse_gguf(gguf))
    expected_layers["bytes_per_layer"] = {
        str(i): b for i, b in expected_layers["bytes_per_layer"].items()}
    expected_layers["passes"] = {
        str(i): p for i, p in expected_layers["passes"].items()}
    assert report["loop_report"] == expected_layers
    assert report["duplicate_cache_report"] == loop_plan.duplicate_cache_report(
        DUP_LINE)
    assert "15.6 to 25.8 tok/s" in report["duplicate_cache_report"]["advice"]
    assert "\u2014" not in out and "\u2013" not in out


@pytest.mark.parametrize("os_name", ["linux", "windows", "macos"])
def test_text_report_shows_layers_and_external_speed_result(os_name, monkeypatch):
    gguf = _gguf("text-" + os_name)
    log = os.path.join(_case_dir("text-log-" + os_name), "engine.log")
    with open(log, "w", encoding="utf-8") as handle:
        handle.write(DUP_LINE + "\n")
    code, out, err = _run(monkeypatch, [gguf, "--engine-log", log], _sensor(os_name))
    assert code == 0, err
    assert "Physical layers: 8; logical layers traversed: 12" in out
    assert "Repeated physical layers: 2, 3" in out
    assert "Duplicate host expert cache flagged." in out
    assert "External report (not a Saint measurement):" in out
    assert "15.6 to 25.8 tok/s" in out
    assert "No measured speedup is claimed." in out
    assert "GGUF headers only" in out
    assert "Shared-expert dedup OS notes:" in out


@pytest.mark.parametrize("os_name", ["unknown"])
def test_unknown_os_withholds_recommendation_with_exact_sentence(os_name, monkeypatch):
    gguf = _gguf("unknown")
    log = os.path.join(_case_dir("unknown-log"), "engine.log")
    with open(log, "w", encoding="utf-8") as handle:
        handle.write(DUP_LINE + "\n")
    code, out, err = _run(monkeypatch, [gguf, "--engine-log", log], _sensor(os_name))
    assert code == 0, err
    assert out.count(UNKNOWN_PHRASE) == 3
    assert "Advice withheld because OS support could not be confirmed." in out
    assert "No recommendation is made on this machine." in out
    assert "External report (not a Saint measurement):" in out
    code, out, err = _run(monkeypatch, [gguf, "--engine-log", log, "--json"],
                         _sensor(os_name))
    assert code == 0, err
    report = json.loads(out)
    assert report["recommendation_withheld"] is True
    assert report["unsupported_notice"] == UNKNOWN_PHRASE


def test_expert_menu_has_handler_and_prints_os_before_prompt():
    fid = "loop-plan"
    assert any(name == fid for name, _ in cli_ui.EXPERT_FEATURES)
    assert callable(getattr(cli_ui.CliUi, "show_" + fid.replace("-", "_"), None))
    sensor = _sensor("linux")
    deps = cli_ui.CliUiDeps(plan_fn=lambda: {}, os_sensor=sensor)
    out = io.StringIO()
    ui = cli_ui.CliUi(stdin=io.StringIO("\n\n"), stdout=out,
                      stderr=io.StringIO(), deps=deps, is_tty=lambda: True)
    ui.show_loop_plan()
    text = out.getvalue()
    assert "Shared-expert dedup OS notes:" in text
    assert "GGUF model path to inspect read-only" in text
    assert text.index("Shared-expert dedup OS notes:") < text.index(
        "GGUF model path to inspect read-only")
    assert "Linux:" in text and "Windows:" in text and "macOS:" in text


def test_expert_entry_reads_caller_supplied_inputs(tmp_path):
    gguf = _gguf("ui")
    log = tmp_path / "ui-engine.log"
    log.write_text(DUP_LINE + "\n", encoding="utf-8")
    deps = cli_ui.CliUiDeps(plan_fn=lambda: {}, os_sensor=_sensor("linux"))
    out = io.StringIO()
    ui = cli_ui.CliUi(stdin=io.StringIO(gguf + "\n" + str(log) + "\n"),
                      stdout=out, stderr=io.StringIO(), deps=deps,
                      is_tty=lambda: True)
    ui.show_loop_plan()
    text = out.getvalue()
    assert "Physical layers: 8; logical layers traversed: 12" in text
    assert "Duplicate host expert cache flagged." in text
    assert "External report (not a Saint measurement):" in text
    assert "No measured speedup is claimed." in text
