import io
import os
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_tmproot  # noqa: F401
from saint_observer import autofit_cli, cli, oslayer


def _sensor(system="Linux", machine="x86_64"):
    return oslayer.detect(platform_system=system, machine=machine, env={},
                          which=lambda _name: None,
                          read_text=lambda _path: None)


def _args(model=None, vram=16384, cap=14, total_ram=None, context=None):
    return types.SimpleNamespace(
        model=model, vram_mib=vram, cap_gib=cap,
        total_ram_mib=total_ram, context=context)


def test_autofit_uses_existing_planner_and_renderer_read_only(tmp_path, monkeypatch):
    print("PERSISTENT_AUTOFIT_TEST_TEMP_PATH=%s" % tmp_path,
          file=sys.stderr, flush=True)
    model = tmp_path / "caller-model.gguf"
    model.write_bytes(b"test fixture, parser injected")
    original = model.read_bytes()
    facts = {
        "name": model.name,
        "other_bytes": 1024,
        "layers": [{"index": 0, "expert_bytes": 1024, "passes": 1}],
        "kv": {"layers": 1, "kv_heads": 1, "head_dim": 1},
    }
    monkeypatch.setattr(autofit_cli.autofit, "model_facts_from_gguf",
                        lambda path: facts)
    out, err = io.StringIO(), io.StringIO()
    rc = autofit_cli.cmd_autofit(
        _args(str(model), total_ram=32768, context=4096),
        sensor=_sensor(), out=out, err=err)

    text = out.getvalue()
    assert rc == 0
    assert not err.getvalue()
    assert "auto-fit plan for caller-model.gguf" in text
    assert "Expert-layer split:" in text
    assert "KV type and context:" in text
    assert "Load mode and batch:" in text
    assert "Linux" in text and "Windows" in text and "macOS" in text
    assert "no engine launched, no measured run" in text
    assert "no measured speedup claimed" in text
    assert model.read_bytes() == original


def test_missing_required_inputs_prints_needs_and_os_explanation(tmp_path):
    print("PERSISTENT_AUTOFIT_TEST_TEMP_PATH=%s" % tmp_path,
          file=sys.stderr, flush=True)
    out, err = io.StringIO(), io.StringIO()
    rc = autofit_cli.cmd_autofit(
        _args(model=None, vram=None, cap=None), sensor=_sensor(),
        out=out, err=err)

    assert rc == 2
    assert not out.getvalue()
    assert "--model PATH" in err.getvalue()
    assert "--vram-mib MIB" in err.getvalue()
    assert "--cap-gib GIB" in err.getvalue()
    assert "Auto-fit planner OS notes" in err.getvalue()
    assert "Linux" in err.getvalue() and "Windows" in err.getvalue()
    assert "macOS" in err.getvalue()
    assert "auto-fit plan" not in err.getvalue()


def test_missing_model_file_still_prints_feature_os_explanation(tmp_path):
    print("PERSISTENT_AUTOFIT_TEST_TEMP_PATH=%s" % tmp_path,
          file=sys.stderr, flush=True)
    out, err = io.StringIO(), io.StringIO()
    rc = autofit_cli.cmd_autofit(
        _args(str(tmp_path / "missing.gguf")), sensor=_sensor(),
        out=out, err=err)

    assert rc == 2
    assert "GGUF model file is missing" in err.getvalue()
    assert "Expert-layer split:" in err.getvalue()
    assert "KV type and context:" in err.getvalue()
    assert "Load mode and batch:" in err.getvalue()
    assert "Windows" in err.getvalue() and "macOS" in err.getvalue()
    assert not out.getvalue()


def test_unknown_os_prints_exact_notice_and_withholds_plan(tmp_path, monkeypatch):
    print("PERSISTENT_AUTOFIT_TEST_TEMP_PATH=%s" % tmp_path,
          file=sys.stderr, flush=True)
    model = tmp_path / "not-read.gguf"
    model.write_bytes(b"fixture")
    monkeypatch.setattr(autofit_cli.autofit, "model_facts_from_gguf",
                        lambda _path: {})
    out, err = io.StringIO(), io.StringIO()
    rc = autofit_cli.cmd_autofit(
        _args(str(model)), sensor=_sensor("Plan9"),
        out=out, err=err)

    lines = out.getvalue().splitlines()
    assert rc == 0
    assert autofit_cli.UNKNOWN_PHRASE in lines
    assert "Linux" in out.getvalue() and "Windows" in out.getvalue()
    assert "macOS" in out.getvalue()
    assert "recommendation withheld" in out.getvalue()
    assert "auto-fit plan" not in out.getvalue()
    assert not err.getvalue()


def test_unknown_os_missing_file_still_exits_2_with_os_notes(tmp_path):
    print("PERSISTENT_AUTOFIT_TEST_TEMP_PATH=%s" % tmp_path,
          file=sys.stderr, flush=True)
    out, err = io.StringIO(), io.StringIO()
    rc = autofit_cli.cmd_autofit(
        _args(str(tmp_path / "missing.gguf")), sensor=_sensor("Plan9"),
        out=out, err=err)

    assert rc == 2
    assert "GGUF model file is missing" in err.getvalue()
    assert autofit_cli.UNKNOWN_PHRASE in err.getvalue()
    assert "Linux" in err.getvalue() and "Windows" in err.getvalue()
    assert "macOS" in err.getvalue()
    assert not out.getvalue()


def test_invalid_cli_usage_prints_autofit_os_explanation_and_exits_2(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["autofit", "--context", "not-a-number"])

    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "Auto-fit planner OS notes" in error
    assert "Expert-layer split:" in error
    assert "Linux" in error and "Windows" in error and "macOS" in error


def test_cli_missing_required_inputs_returns_2_with_os_explanation(
        monkeypatch, capsys):
    sensor = _sensor()
    monkeypatch.setattr(autofit_cli.oslayer, "detect", lambda: sensor)

    assert cli.main(["autofit"]) == 2
    error = capsys.readouterr().err
    assert "--model PATH" in error
    assert "--vram-mib MIB" in error
    assert "--cap-gib GIB" in error
    assert "Auto-fit planner OS notes" in error
    assert "Linux" in error and "Windows" in error and "macOS" in error
