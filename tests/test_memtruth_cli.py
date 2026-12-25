"""CLI and expert-menu tests for read-only looped-model memory truth.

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
from saint_observer import cli, cli_ui, describe, memtruth, memtruth_cli, oslayer  # noqa: E402
from tests.test_gguf_bytes import _build_gguf  # noqa: E402

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE
GIB = 1024 ** 3
DIO_LINE = "27.53 GiB of mmap'd host experts, 30.00 GiB of memory available, direct I/O on (LLAMA_MOE_CACHE_DIRECT_IO)"
SMALL_DIO_LINE = "0.00 GiB of mmap'd host experts, 30.00 GiB of memory available, direct I/O off"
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
    path = tempfile.mkdtemp(prefix="saint-memtruth-cli-" + label + "-")
    print("PERSISTENT_MEMTRUTH_CLI_TEMP_PATH=%s" % path, file=sys.stderr,
          flush=True)
    return path


def _gguf(label="model", meta=None):
    path = os.path.join(_case_dir(label), "model.gguf")
    _build_gguf(path, meta or META_LOOPED, TENSORS)
    return path


def _run(monkeypatch, args, sensor, avail_b=8 * GIB):
    monkeypatch.setattr(memtruth_cli.oslayer, "detect", lambda **_kwargs: sensor)
    monkeypatch.setattr(memtruth_cli, "_memory_available",
                        lambda os_name: avail_b)
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = cli.main(["memtruth", *args])
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue(), err.getvalue()


def test_parser_describe_and_help_include_memtruth():
    parser = cli.build_parser("saint-tuner")
    action = next(a for a in parser._actions if a.dest == "command")
    command = action.choices["memtruth"]
    flags = {option for a in command._actions for option in a.option_strings}
    assert "--model" in flags
    assert "--log-file" in flags
    assert "--json" in flags
    manifest = describe.build_manifest(parser)
    entry = next(s for s in manifest["subcommands"] if s["name"] == "memtruth")
    assert entry["help"]
    codes = {item["code"]: item["subcommands"] for item in manifest["exit_codes"]}
    assert "memtruth" in codes[0]
    assert "memtruth" in codes[2]


@pytest.mark.parametrize("os_name", ["linux", "windows", "macos", "unknown"])
def test_os_explanation_and_usage_notes_cover_all_platforms(os_name, monkeypatch):
    sensor = _sensor(os_name)
    notes = memtruth_cli.os_explanation(sensor)
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in notes
    if os_name == "unknown":
        assert UNKNOWN_PHRASE in notes
    else:
        assert oslayer.detected_os_phrase(sensor) in notes
    assert "\u2014" not in notes and "\u2013" not in notes

    monkeypatch.setattr(memtruth_cli.oslayer, "detect", lambda **_kwargs: sensor)
    usage_notes = cli.usage_error_os_notes(["memtruth"])
    assert oslayer.detected_os_phrase(sensor) in usage_notes
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in usage_notes


@pytest.mark.parametrize("os_name", ["linux", "windows", "macos", "unknown"])
def test_usage_error_still_explains_os_and_exits_two(os_name, monkeypatch):
    code, out, err = _run(monkeypatch, ["--bad-flag"], _sensor(os_name))
    assert code == 2
    assert "Looped-model memory truth OS notes:" in err
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in err


@pytest.mark.parametrize("os_name", ["linux", "windows", "macos", "unknown"])
def test_missing_model_explains_inputs_os_and_invents_no_model(os_name, monkeypatch):
    code, out, err = _run(monkeypatch, [], _sensor(os_name))
    assert code == 2
    assert "GGUF path is required" in err
    assert "Saint never guesses a model" in err
    assert out == ""
    assert "Looped-model memory truth OS notes:" in err
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in err


@pytest.mark.parametrize("os_name", ["linux", "windows", "macos", "unknown"])
def test_unreadable_model_file_exits_two_with_os_notes(os_name, monkeypatch):
    code, out, err = _run(monkeypatch, ["--model", "/no/such/model.gguf"],
                          _sensor(os_name))
    assert code == 2
    assert "memtruth:" in err
    assert out == ""
    assert "Looped-model memory truth OS notes:" in err
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in err


@pytest.mark.parametrize("os_name", ["linux", "windows", "macos", "unknown"])
def test_missing_engine_log_exits_two_with_os_notes(os_name, monkeypatch):
    code, out, err = _run(monkeypatch, ["--model", _gguf("missing-log"),
                                        "--log-file", "/no/such/log"],
                          _sensor(os_name))
    assert code == 2
    assert "memtruth:" in err
    assert out == ""
    assert "Looped-model memory truth OS notes:" in err
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in err


@pytest.mark.parametrize("os_name", ["linux", "windows", "macos"])
def test_text_report_shows_unique_bytes_looped_and_pressure(os_name, monkeypatch):
    code, out, err = _run(monkeypatch, ["--model", _gguf("text-" + os_name)],
                          _sensor(os_name), avail_b=8 * GIB)
    assert code == 0, err
    assert err == ""
    facts = memtruth.MemTruth().facts(_gguf("text-check-" + os_name))
    assert "Unique file bytes:" in out
    assert "Unique expert bytes:" in out
    assert "Looped model: yes (loop count: 3)" in out
    assert "Pressure against unique expert bytes:" in out
    assert "%.3f of available memory" % (facts["unique_expert_b"] / float(8 * GIB)) in out
    assert "No engine log supplied." in out
    assert "Looped-model memory truth OS notes:" in out
    assert "GGUF header only" in out
    assert "No measured speedup is claimed." in out
    assert "\u2014" not in out and "\u2013" not in out


@pytest.mark.parametrize("os_name", ["linux", "windows", "macos"])
def test_engine_log_mapped_size_and_overstatement(os_name, monkeypatch):
    gguf = _gguf("log-" + os_name)
    log = os.path.join(_case_dir("log-file-" + os_name), "engine.log")
    with open(log, "w", encoding="utf-8") as handle:
        handle.write("load ok\n" + DIO_LINE + "\n")
    code, out, err = _run(monkeypatch, ["--model", gguf, "--log-file", log],
                          _sensor(os_name))
    assert code == 0, err
    assert "Engine log mapped host-expert size: 27.53 GiB (direct I/O on)" in out
    assert "Mapped size / unique expert bytes: 30233060.95" not in out
    assert "overstates memory pressure compared" in out
    small = os.path.join(_case_dir("log-small-" + os_name), "engine.log")
    with open(small, "w", encoding="utf-8") as handle:
        handle.write(SMALL_DIO_LINE + "\n")
    code, out, err = _run(monkeypatch, ["--model", gguf, "--log-file", small],
                          _sensor(os_name))
    assert code == 0, err
    assert "does not overstate memory pressure compared" in out


@pytest.mark.parametrize("os_name", ["linux", "windows", "macos"])
def test_json_report_reuses_memtruth(os_name, monkeypatch):
    gguf = _gguf("json-" + os_name)
    code, out, err = _run(monkeypatch, ["--model", gguf, "--json"],
                          _sensor(os_name), avail_b=8 * GIB)
    assert code == 0, err
    report = json.loads(out)
    assert report["read_only"] is True
    assert report["stock_weights_only"] is True
    assert report["headers_only"] is True
    assert report["measured_speedup"] is None
    assert report["recommendation_withheld"] is False
    assert report["looped"] is True
    assert report["unique_expert_b"] > 0
    assert report["pressure_unique"] is not None
    assert report["mem_available_b"] == 8 * GIB
    assert "\u2014" not in out and "\u2013" not in out


@pytest.mark.parametrize("os_name", ["unknown"])
def test_unknown_os_withholds_recommendation_with_exact_sentence(os_name, monkeypatch):
    gguf = _gguf("unknown")
    code, out, err = _run(monkeypatch, ["--model", gguf], _sensor(os_name),
                          avail_b=None)
    assert code == 0, err
    assert out.count(UNKNOWN_PHRASE) == 2
    assert "No recommendation is made on this machine." in out
    code, out, err = _run(monkeypatch, ["--model", gguf, "--json"],
                          _sensor(os_name), avail_b=None)
    assert code == 0, err
    report = json.loads(out)
    assert report["recommendation_withheld"] is True
    assert report["unsupported_notice"] == UNKNOWN_PHRASE
    assert report["pressure_unique"] is None


def test_pressure_not_reported_when_memory_unreadable(monkeypatch):
    code, out, err = _run(monkeypatch, ["--model", _gguf("nomem")],
                          _sensor("linux"), avail_b=None)
    assert code == 0, err
    assert "Available memory: not read on this OS" in out
    assert "Pressure against" not in out


def test_expert_menu_has_handler_and_prints_os_before_prompt():
    fid = "memtruth"
    assert any(name == fid for name, _ in cli_ui.EXPERT_FEATURES)
    assert callable(getattr(cli_ui.CliUi, "show_" + fid.replace("-", "_"), None))
    sensor = _sensor("linux")
    deps = cli_ui.CliUiDeps(plan_fn=lambda: {}, os_sensor=sensor)
    out = io.StringIO()
    ui = cli_ui.CliUi(stdin=io.StringIO("\n\n"), stdout=out,
                      stderr=io.StringIO(), deps=deps, is_tty=lambda: True)
    ui.show_memtruth()
    text = out.getvalue()
    assert "Looped-model memory truth OS notes:" in text
    assert "GGUF model path to read the header of read-only" in text
    assert text.index("Looped-model memory truth OS notes:") < text.index(
        "GGUF model path to read the header of read-only")
    assert "Linux:" in text and "Windows:" in text and "macOS:" in text


def test_expert_entry_reads_caller_supplied_inputs(tmp_path, monkeypatch):
    gguf = _gguf("ui")
    log = tmp_path / "ui-engine.log"
    log.write_text(DIO_LINE + "\n", encoding="utf-8")
    deps = cli_ui.CliUiDeps(plan_fn=lambda: {}, os_sensor=_sensor("linux"))
    out = io.StringIO()
    ui = cli_ui.CliUi(stdin=io.StringIO(gguf + "\n" + str(log) + "\n"),
                      stdout=out, stderr=io.StringIO(), deps=deps,
                      is_tty=lambda: True)
    monkeypatch.setattr(memtruth_cli, "_memory_available", lambda os_name: 8 * GIB)
    ui.show_memtruth()
    text = out.getvalue()
    assert "Looped model: yes (loop count: 3)" in text
    assert "Engine log mapped host-expert size: 27.53 GiB (direct I/O on)" in text
    assert "overstates memory pressure compared" in text
    assert "No measured speedup is claimed." in text
