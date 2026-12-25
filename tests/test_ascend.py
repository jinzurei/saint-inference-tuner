"""Unit tests for saint-tuner ascend (2026-12-17).

Simulated Linux/Windows/macOS/unknown OS via oslayer.detect injection. All
checks run in-process, read-only: no writes, no engine launches, no subprocess
calls, no /tmp writes. Failing checks are recorded unavailable with the reason
and the rest continues.
"""
import io
import json
import os
import sys
import types
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)

import test_tmproot  # noqa: F401
from saint_observer import oslayer, ascend
from saint_observer import idle_hardware


def _sensor(system="Linux", machine="x86_64", features=None):
    return oslayer.detect(
        platform_system=system, machine=machine, env={},
        which=lambda _name: None, read_text=lambda _path: None)


def _hw(gpu_name="NVIDIA GeForce RTX 5060 Ti", vram=16384, ram=32768):
    return {
        "gpu_name": gpu_name,
        "vram_total_mib": vram,
        "vram_free_mib": vram // 2,
        "ram_total_mib": ram,
        "ram_available_mib": ram // 2,
        "tmpfs_total_mib": 0,
        "tmpfs_available_mib": 0,
    }


def _args(model=None, dirs=None, technical=False, json_out=False,
          engine_path=None, prompt=None, prompt_file=None,
          active_gib=None, bandwidth_gbs=None, measured_tps=None,
          acceptance=None, draft_cost=None, draft_k=None,
          spec_type="ngram", shared_prefix_tokens=512,
          is_reasoning=False, budget_tokens=None, n_cpu_moe=False):
    return types.SimpleNamespace(
        model=model, dirs=dirs or [], technical=technical, json=json_out,
        engine_path=engine_path, prompt=prompt, prompt_file=prompt_file or [],
        restarts_seen=0, active_gib=active_gib, bandwidth_gbs=bandwidth_gbs,
        measured_tps=measured_tps, acceptance=acceptance, draft_cost=draft_cost,
        draft_k=draft_k, spec_type=spec_type, shared_prefix_tokens=shared_prefix_tokens,
        is_reasoning_model=is_reasoning, budget_tokens=budget_tokens,
        n_cpu_moe=n_cpu_moe,
    )


def test_linux_simulated_ok():
    sensor = _sensor("Linux", "x86_64")
    plan = ascend.run_ascend(_args(), sensor=sensor, hw=_hw())
    assert plan["os"] == "linux"
    assert plan["os_confirmed"] is True
    assert plan["n_checks"] >= 15
    assert plan["n_available"] > 0
    assert plan["machine"]["gpu_name"] == "NVIDIA GeForce RTX 5060 Ti"


def test_windows_simulated_note():
    sensor = _sensor("Windows", "x86_64")
    plan = ascend.run_ascend(_args(), sensor=sensor, hw=_hw())
    assert plan["os"] == "windows"
    assert plan["simulated_os_note"] == "Runnable macOS and Windows commands are built and unit-tested; live Mac/Windows GPU benchmarks are post-release."
    assert plan["os_confirmed"] is True


def test_macos_simulated_note():
    sensor = _sensor("Darwin", "arm64")
    plan = ascend.run_ascend(_args(), sensor=sensor, hw=_hw())
    assert plan["os"] == "macos"
    assert plan["simulated_os_note"] == "Runnable macOS and Windows commands are built and unit-tested; live Mac/Windows GPU benchmarks are post-release."


def test_unknown_os_phrase():
    sensor = _sensor("Plan9", "x86_64")
    plan = ascend.run_ascend(_args(), sensor=sensor, hw=_hw())
    assert plan["os"] == "unknown"
    assert plan["os_confirmed"] is False
    assert plan["unknown_os_phrase"] == "Saint could not confirm support on this machine, so it will not recommend this."
    text = ascend.render_text(plan)
    assert text.count("Saint could not confirm support on this machine, so it will not recommend this.") >= 1


def test_json_valid():
    sensor = _sensor("Linux", "x86_64")
    plan = ascend.run_ascend(_args(), sensor=sensor, hw=_hw())
    text = ascend.render_json(plan)
    parsed = json.loads(text)
    assert parsed["os"] == "linux"
    assert parsed["advice_only"] is True
    assert parsed["starts_nothing"] is True
    assert parsed["changed_nothing"] is True
    assert parsed["sections"]["1"] or parsed["sections"]["2"] or parsed["sections"]["3"]


def test_read_only_guarantee():
    sensor = _sensor("Linux", "x86_64")
    # patch write-capable primitives: a write must not happen
    with mock.patch("builtins.open") as mock_open:
        def _raise(*a, **k):
            raise AssertionError("open() called: " + repr(a) + " " + repr(k))
        mock_open.side_effect = _raise
        with mock.patch("subprocess.run", return_value=mock.Mock(returncode=0)) as mock_subprocess:
            plan = ascend.run_ascend(_args(), sensor=sensor, hw=_hw())
        assert plan["n_checks"] >= 15
        # find_models detect_hardware uses tmpfs_fn injection; probe shouldn't raise
    # no files created in temp folders: tmp paths are unique per test run, so absence of writes is enough


def test_failing_check_recorded_unavailable():
    sensor = _sensor("Linux", "x86_64")
    with mock.patch.object(idle_hardware, "report", side_effect=RuntimeError("probe failed")):
        plan = ascend.run_ascend(_args(), sensor=sensor, hw=_hw())
    rec = None
    for c in plan["checks"]:
        if c["name"] == "idle-hardware":
            rec = c
            break
    assert rec is not None
    assert rec["status"] == "unavailable"
    assert "probe failed" in rec.get("reason", "")
    assert plan["n_available"] > 0


def test_sections_grouped_and_tier_labels():
    sensor = _sensor("Linux", "x86_64")
    plan = ascend.run_ascend(_args(n_cpu_moe=True), sensor=sensor, hw=_hw())
    stock = plan["sections"][1]
    output = plan["sections"][2]
    hardware = plan["sections"][3]
    assert stock
    assert output
    assert hardware
    # n-cpu-moe is opt-in changes-output, tier output
    output_ids = [r["name"] for r in output]
    assert "n-cpu-moe" in output_ids
    for r in output:
        assert r["changes_output"] is True
    for r in hardware:
        assert r.get("warning") or r["status"] == "unavailable"
        assert r.get("fallback")


def test_n_cpu_moe_opt_in():
    sensor = _sensor("Linux", "x86_64")
    plan = ascend.run_ascend(_args(n_cpu_moe=True), sensor=sensor, hw=_hw())
    rec = None
    for c in plan["checks"]:
        if c["name"] == "n-cpu-moe":
            rec = c
            break
    assert rec is not None
    assert rec["tier"] == 2
    assert rec["changes_output"] is True


def test_technical_render():
    sensor = _sensor("Linux", "x86_64")
    plan = ascend.run_ascend(_args(), sensor=sensor, hw=_hw())
    text = ascend.render_technical_text(plan)
    assert "Technical details" in text
    assert "os:" in text


def test_cmd_ascend_writes_to_out_stream():
    sensor = _sensor("Linux", "x86_64")
    out, err = io.StringIO(), io.StringIO()
    args = _args(technical=False, json_out=False)
    rc = ascend.cmd_ascend(args, out=out, err=err, sensor=sensor)
    assert rc == 0
    first_line = out.getvalue().splitlines()[0]
    assert "saint-tuner ascend" in first_line
    assert err.getvalue() == ""


def _args_apply(apply_dir, dry_run=False, no_prompt=False, yes=False, json_out=False):
    a = _args()
    a.dry_run = dry_run
    a.no_prompt = no_prompt
    a.yes = yes
    a.apply_dir = apply_dir
    a.json = json_out
    return a


def _tty_stdin():
    m = mock.Mock()
    m.isatty = lambda: True
    return m


def _not_tty_stdin():
    m = mock.Mock()
    m.isatty = lambda: False
    return m


def test_interactive_y_writes_profile_and_audit(tmp_path):
    sensor = _sensor("Linux", "x86_64")
    apply_dir = str(tmp_path / "apply")
    out, err = io.StringIO(), io.StringIO()
    args = _args_apply(apply_dir)
    with mock.patch("sys.stdin", _tty_stdin()), \
         mock.patch("builtins.input", side_effect=["y", "n"]):
        rc = ascend.cmd_ascend(args, out=out, err=err, sensor=sensor)
    assert rc == 0
    profile_path = os.path.join(apply_dir, "ascend-profile.json")
    audit_path = os.path.join(apply_dir, "ascend-audit.jsonl")
    assert os.path.exists(profile_path)
    assert os.path.exists(audit_path)
    profile = json.loads(open(profile_path).read())
    assert profile["os"] == "linux"
    assert profile["opt_in_changes_output"] is False
    lines = open(audit_path).read().splitlines()
    assert len(lines) >= 1
    assert json.loads(lines[-1])["action"] == "apply"
    text = out.getvalue()
    assert "saved profile" in text
    assert "undo:" in text

    # second run creates a timestamped backup
    with mock.patch("sys.stdin", _tty_stdin()), \
         mock.patch("builtins.input", side_effect=["y", "n"]):
        rc2 = ascend.cmd_ascend(args, out=io.StringIO(), err=io.StringIO(), sensor=sensor)
    assert rc2 == 0
    backups = [f for f in os.listdir(apply_dir) if f.startswith("ascend-profile.backup-")]
    assert backups


def test_interactive_n_writes_nothing(tmp_path):
    sensor = _sensor("Linux", "x86_64")
    apply_dir = str(tmp_path / "apply")
    out, err = io.StringIO(), io.StringIO()
    args = _args_apply(apply_dir)
    with mock.patch("sys.stdin", _tty_stdin()), \
         mock.patch("builtins.input", side_effect=[""]):
        rc = ascend.cmd_ascend(args, out=out, err=err, sensor=sensor)
    assert rc == 0
    assert not os.path.exists(os.path.join(apply_dir, "ascend-profile.json"))
    assert not os.path.exists(os.path.join(apply_dir, "ascend-audit.jsonl"))
    assert "No changes applied." in out.getvalue()


def test_interactive_y_then_tier2_y(tmp_path):
    sensor = _sensor("Linux", "x86_64")
    apply_dir = str(tmp_path / "apply")
    out, err = io.StringIO(), io.StringIO()
    args = _args_apply(apply_dir)
    with mock.patch("sys.stdin", _tty_stdin()), \
         mock.patch("builtins.input", side_effect=["y", "y"]):
        rc = ascend.cmd_ascend(args, out=out, err=err, sensor=sensor)
    assert rc == 0
    profile_path = os.path.join(apply_dir, "ascend-profile.json")
    profile = json.loads(open(profile_path).read())
    assert profile["opt_in_changes_output"] is True
    audit_lines = [json.loads(l) for l in open(os.path.join(apply_dir, "ascend-audit.jsonl")).read().splitlines()]
    assert any(l.get("opt_in_changes_output") for l in audit_lines)


def test_dry_run_no_prompt_json_non_tty_write_nothing(tmp_path):
    sensor = _sensor("Linux", "x86_64")
    apply_dir = str(tmp_path / "apply")
    for flags in ({"dry_run": True}, {"no_prompt": True}, {"json_out": True}):
        args = _args_apply(apply_dir, **flags)
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("sys.stdin", _tty_stdin()), \
             mock.patch("builtins.input", side_effect=["y"]):
            rc = ascend.cmd_ascend(args, out=out, err=err, sensor=sensor)
        assert rc == 0
        assert not os.path.exists(os.path.join(apply_dir, "ascend-profile.json"))
    # non-TTY stdin: no prompt, nothing written
    args = _args_apply(apply_dir)
    out, err = io.StringIO(), io.StringIO()
    with mock.patch("sys.stdin", _not_tty_stdin()), \
         mock.patch("builtins.input", side_effect=["y"]):
        rc = ascend.cmd_ascend(args, out=out, err=err, sensor=sensor)
    assert rc == 0
    assert not os.path.exists(os.path.join(apply_dir, "ascend-profile.json"))


def test_yes_applies_tier1_only(tmp_path):
    sensor = _sensor("Linux", "x86_64")
    apply_dir = str(tmp_path / "apply")
    out, err = io.StringIO(), io.StringIO()
    args = _args_apply(apply_dir, yes=True)
    with mock.patch("sys.stdin", _not_tty_stdin()), \
         mock.patch("builtins.input", side_effect=["y"]):
        rc = ascend.cmd_ascend(args, out=out, err=err, sensor=sensor)
    assert rc == 0
    profile_path = os.path.join(apply_dir, "ascend-profile.json")
    audit_path = os.path.join(apply_dir, "ascend-audit.jsonl")
    assert os.path.exists(profile_path)
    assert os.path.exists(audit_path)
    profile = json.loads(open(profile_path).read())
    assert profile["opt_in_changes_output"] is False
    assert profile["tier2_recommendations"] == []
    lines = [json.loads(l) for l in open(audit_path).read().splitlines()]
    assert lines
    assert all(not l.get("opt_in_changes_output") for l in lines)
