"""Tests for one-command ascend progress, Best of Saint summary, and safe apply/launch.

Every engine launch is guarded by an autouse launch-runner mock. Temporary folders
are kept forever (never deleted) and their paths are appended to a log outside
--basetemp as well as printed for the test runner output.
"""
import contextlib
import io
import json
import os
import sys
import types
from pathlib import Path
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_tmproot  # noqa: F401,E402
import pytest  # noqa: E402

from saint_observer import (  # noqa: E402
    ascend, ascend_summary, autofit, cli, cli_ui, cold_expert_tuner,
    cpu_topology, engine_recommender, find_models, gpu_unlock, idle_hardware,
    memory_cap, oslayer, speed_levers,
)

MIB = 1 << 20
GIB = 1 << 30
MODEL_PATH = "/fake/models/BestModel-Q4_K_M.gguf"
_ORIGINAL_SPAWN_ENGINE = ascend._spawn_engine
FAKE_BINARY = "/fake/engine-bin/llama-server"
NO_DASH = ("\u2014", "\u2013")


class TtyBuffer(io.StringIO):
    def isatty(self):
        return True


class NonTtyBuffer(io.StringIO):
    def isatty(self):
        return False


def _sensor(system="Linux", machine="x86_64"):
    return oslayer.detect(
        platform_system=system, machine=machine, env={},
        which=lambda _name: None, read_text=lambda _path: None)


def _hw(vram=16384, ram=32768):
    return {
        "gpu_name": "NVIDIA GeForce RTX 5060 Ti",
        "vram_total_mib": vram, "vram_free_mib": vram // 2,
        "ram_total_mib": ram, "ram_free_mib": ram // 2,
        "ram_available_mib": ram // 2, "tmpfs_ram_bytes": 0,
    }


def _args(**kw):
    base = dict(
        model=None, dirs=[], goal=None, big_moe=False, context=None,
        dry_run=True, no_prompt=False, no_progress=False, yes=False,
        launch=False, full=False, json=False, technical=False,
        engine_path=None, prompt=None, prompt_file=[], restarts_seen=0,
        active_gib=None, bandwidth_gbs=None, measured_tps=None,
        acceptance=None, draft_cost=None, draft_k=None, spec_type="ngram",
        shared_prefix_tokens=512, is_reasoning_model=False,
        budget_tokens=None, n_cpu_moe=False, apply_dir=None,
    )
    base.update(kw)
    return types.SimpleNamespace(**base)


def _moe_facts(name="BestModel-Q4_K_M.gguf", path=MODEL_PATH, size_gib=20.0,
               other_gib=4.0, n_layers=40):
    total = int(size_gib * GIB)
    other = int(other_gib * GIB)
    exp_each = max(0, total - other) / n_layers
    return {
        "name": name, "path": path, "architecture": "llama",
        "file_bytes": total, "other_bytes": other, "host_table_bytes": 0,
        "active_share": 0.2,
        "layers": [{"index": i, "expert_bytes": exp_each, "passes": 1}
                   for i in range(n_layers)],
        "looped": False,
        "loop": {"start": None, "end": None, "count": None},
        "kv": {"layers": n_layers, "kv_heads": 4, "head_dim": 128,
               "guessed": False},
    }


def _engine_model_facts(path=MODEL_PATH, size_bytes=20 * GIB):
    return {
        "format": "gguf", "file_name": os.path.basename(path),
        "name": "BestModel", "architecture": "llama", "quant": "Q4_K_M",
        "file_size": size_bytes, "unique_total_b": size_bytes,
        "unique_expert_b": int(size_bytes * 0.8), "looped": False,
    }


def _fm(path, size, fmt="gguf"):
    return find_models.FoundModel(
        path=path, size_bytes=size, format=fmt, source="custom",
        label=os.path.basename(path), fit={"verdict": "fits", "reason": "fits test budget"})


def _install_model(monkeypatch, model_path=MODEL_PATH, facts=None, searched=None):
    facts = facts or _moe_facts(path=model_path)
    models = [_fm(model_path, int(facts["file_bytes"]), model_path.rsplit(".", 1)[-1].lower())]
    scan = find_models.ScanResult(
        models=models,
        notes=["not found, skipped: /mnt/models"],
        searched=searched if searched is not None else [
            {"source": "mnt-models", "path": "/mnt/models", "exists": False},
        ],
        hardware=_hw(),
    )
    monkeypatch.setattr(find_models, "scan", lambda **kw: scan)
    monkeypatch.setattr(autofit, "model_facts_from_gguf", lambda _p: facts)
    monkeypatch.setattr(engine_recommender, "model_facts_from_gguf",
                        lambda p: _engine_model_facts(p, facts["file_bytes"]))
    monkeypatch.setattr(
        cold_expert_tuner, "analyze",
        lambda _p: types.SimpleNamespace(
            n_expert_used=8, n_moe_layers=40, expert_bytes_total=16 * GIB))
    return scan


def _assert_clean(text):
    for bad in NO_DASH:
        assert bad not in text
    assert "\x1b" not in text


@pytest.fixture(autouse=True)
def guard_processes_and_probes(monkeypatch, tmp_path):
    """Block every real engine Popen, keep deterministic probes, log tmp paths."""
    log_dir = Path(os.environ.get("TMPDIR") or str(tmp_path.parent))
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "ascend-onecmd-temp-paths.log"
    with open(str(log_file), "a", encoding="utf-8") as fh:
        fh.write(str(tmp_path) + "\n")
    print("ASCEND_ONECMD_TEMP=%s" % tmp_path, flush=True)

    popen_mock = mock.Mock(name="guarded_launch")
    popen_mock.return_value = types.SimpleNamespace(pid=43210)
    monkeypatch.setattr(ascend, "_spawn_engine", popen_mock)
    monkeypatch.setattr(find_models, "detect_hardware", lambda: _hw())
    monkeypatch.setattr(
        memory_cap, "machine_memory",
        lambda: {"total_mib": 32768, "total_gib": 32.0, "available_gib": 20.0,
                 "safe_max_gib": 24.0, "hard_ceiling_gib": 26.0,
                 "vram_total_gib": 16.0})
    monkeypatch.setattr(
        cpu_topology, "build_report",
        lambda sensor=None: {"topology": {"logical_cpus": 16, "physical_cores": 8,
                                          "is_hybrid": False}})
    monkeypatch.setattr(
        gpu_unlock, "preflight",
        lambda: {"ok": False, "reason": "test preflight: skipped hardware tweak"})
    monkeypatch.setattr(
        idle_hardware, "report",
        lambda sensor=None: {"items": [{"id": "igpu", "title": "iGPU",
                                        "status": idle_hardware.UNKNOWN,
                                        "detail": "not confirmed in test"}]})
    monkeypatch.setattr(speed_levers, "build_report",
                        lambda: {"levers": [], "os": "linux"})
    _install_model(monkeypatch)
    return popen_mock


# ---------------------------------------------------------------------------
# Progress bar
# ---------------------------------------------------------------------------

def test_progress_format_tty_refresh_and_non_tty_silent():
    text = ascend.format_progress_bar(25, 25, "Checking all stages")
    assert text == "[####################] 25/25  Checking all stages"
    partial = ascend.format_progress_bar(5, 25, "Checking autofit")
    assert partial.startswith("[####----------------] 5/25  Checking autofit")
    _assert_clean(text)
    _assert_clean(partial)

    tty = TtyBuffer()
    bar = ascend.AscendProgressBar(total=25, stream=tty)
    bar.advance("Checking OS")
    bar.advance("Checking hardware")
    bar.finish()
    raw = tty.getvalue()
    assert "\r" in raw and "\n" in raw and "25/25" in raw
    assert "\x1b" not in raw
    after_finish = tty.getvalue()
    bar.advance("late update")
    assert tty.getvalue() == after_finish

    piped = NonTtyBuffer()
    quiet_bar = ascend.AscendProgressBar(total=25, stream=piped)
    quiet_bar.advance("Checking OS")
    quiet_bar.finish()
    assert piped.getvalue() == ""


def test_run_ascend_progress_callback_and_direct_tty_output(monkeypatch):
    seen = []
    plan = ascend.run_ascend(
        _args(), sensor=_sensor(), hw=_hw(),
        progress=lambda done, total, label: seen.append((done, total, label)))
    assert len(seen) == len(ascend.PROGRESS_STAGES) == 25
    assert seen[0][0] == 1 and seen[-1][0] == 25 and seen[-1][1] == 25
    joined = " ".join(label for _, _, label in seen).lower()
    for needle in ("hardware", "operating system", "models", "engine", "memory cap",
                   "autofit", "ssd", "context vs quant", "cold experts",
                   "prompt cache", "roofline"):
        assert needle in joined, needle

    tty = TtyBuffer()
    monkeypatch.setattr(sys, "stdout", tty)
    ascend.run_ascend(_args(), sensor=_sensor(), hw=_hw())
    direct = tty.getvalue()
    assert "\r" in direct and "25/25" in direct and direct.endswith("\n")
    _assert_clean(direct)
    assert plan["n_checks"] == len(plan["checks"])


def test_cmd_progress_tty_nontty_no_progress_and_json_clean():
    tty = TtyBuffer()
    err = NonTtyBuffer()
    rc = ascend.cmd_ascend(_args(dry_run=True), out=tty, err=err,
                           sensor=_sensor(), stdin=NonTtyBuffer())
    assert rc == 0 and err.getvalue() == ""
    raw = tty.getvalue()
    assert "\r" in raw and "\x1b" not in raw
    last_cr_line = raw.split("\r")[-1].split("\n", 1)[0]
    assert "25/25" in last_cr_line
    assert "Ascend Summary" in raw.split("25/25")[-1]

    piped = NonTtyBuffer()
    ascend.cmd_ascend(_args(dry_run=True), out=piped, err=NonTtyBuffer(),
                      sensor=_sensor(), stdin=NonTtyBuffer())
    assert "\r" not in piped.getvalue()
    _assert_clean(piped.getvalue())

    no_prog = TtyBuffer()
    ascend.cmd_ascend(_args(dry_run=True, no_progress=True), out=no_prog,
                      err=NonTtyBuffer(), sensor=_sensor(), stdin=NonTtyBuffer())
    assert "\r" not in no_prog.getvalue() and "Ascend Summary" in no_prog.getvalue()

    json_tty = TtyBuffer()
    with mock.patch("builtins.input", side_effect=AssertionError("json prompted")):
        rc = ascend.cmd_ascend(_args(json=True, dry_run=False), out=json_tty,
                               err=NonTtyBuffer(), sensor=_sensor(),
                               stdin=TtyBuffer())
    assert rc == 0
    parsed = json.loads(json_tty.getvalue())
    assert parsed["n_checks"] == len(parsed["checks"]) and parsed["n_checks"] >= 15
    assert parsed["model_path"] == MODEL_PATH
    assert "\r" not in json_tty.getvalue() and "\x1b" not in json_tty.getvalue()
    _assert_clean(json_tty.getvalue())


# ---------------------------------------------------------------------------
# Dynamic Best of Saint summary across OSes and models
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("system", "os_id"), [
    ("Linux", "linux"), ("Windows", "windows"),
    ("Darwin", "macos"), ("Plan9", "unknown"),
])
def test_summary_dynamic_across_os(system, os_id):
    plan = ascend.run_ascend(_args(), sensor=_sensor(system), hw=_hw())
    text = ascend.render_text(plan)
    cmd_out = NonTtyBuffer()
    ascend.cmd_ascend(_args(dry_run=True), out=cmd_out, err=NonTtyBuffer(),
                      sensor=_sensor(system), stdin=NonTtyBuffer())
    piped = cmd_out.getvalue()
    assert plan["os"] == os_id
    os_needles = ("Ascend Summary", "GPU:", "VRAM:", "RAM:", "Best local engine:",
                   "why it helps:", "pros:", "cons:", "Memory cap:", "Autofit split:",
                   "dynamic context vs quant balance", "sweet spot",
                   'Opt-in "changes output" levers',
                   "Readiness:", "Plan ready to apply:", "changes output")
    if os_id != "unknown":
        os_needles += ("Ready-to-run command", "Linux", "Windows", "macOS")
    for needle in os_needles:
        assert needle in text, needle
        assert needle in piped, needle
    if os_id != "unknown":
        assert MODEL_PATH in text and "auto-selected from local models" in text
    assert "/mnt/models" in text or os_id == "unknown"
    if os_id == "linux":
        assert "Linux (live" in text and "Saint detected Linux." in text
    elif os_id in ("windows", "macos"):
        assert plan["simulated_os_note"] in text
        assert "unit-tested" in text.lower()
    else:
        assert plan["unknown_os_phrase"] in text
        assert "Plan ready to apply: no" in text
        for banned in ("Ready-to-run command", "ready-to-run command",
                       "Simulated macOS note"):
            assert banned not in text and banned not in piped
    assert "\r" not in piped
    _assert_clean(text)
    _assert_clean(piped)
    _assert_clean(ascend.render_text(plan, technical=True))
    _assert_clean(ascend.render_json(plan))


def test_no_model_and_unmounted_drive_guidance(monkeypatch):
    scan = find_models.ScanResult(
        models=[_fm("/fake/ggml-vocab.gguf", 50 * MIB)], notes=[], searched=[
            {"source": "mnt-models", "path": "/mnt/models", "exists": False},
        ], hardware=_hw())
    monkeypatch.setattr(find_models, "scan", lambda **kw: scan)
    plan = ascend.run_ascend(_args(), sensor=_sensor(), hw=_hw())
    text = ascend.render_text(plan)
    assert "No runnable local model was found" in text
    assert "Pass --model" in text and "--model" in text
    assert "/mnt/models" in text and "unmounted" in text.lower()
    assert "auto-selected from local models" not in text
    _assert_clean(text)


def test_dynamic_top_engine_from_catalog_and_adapters(monkeypatch):
    custom_result = {
        "general": (
            {"name": "vllm", "formats": "safetensors, GGUF experimental",
             "hardware": "NVIDIA CUDA", "wins_when": "high concurrency serving",
             "source": "https://example.invalid/vllm", "scope": "general"},
            {"name": "llama.cpp", "formats": "GGUF",
             "hardware": "CUDA, Metal, Vulkan", "wins_when": "baseline",
             "source": "https://example.invalid/llama", "scope": "general"},
        ),
        "specialized": (),
        "choice": {"engine": "vllm", "status": "compatible candidate",
                   "reason": "vllm adapter confirmed for this workload",
                   "changes_output": False},
        "recommendation": {
            "engine_rows": [
                {"engine": "vllm", "installed": True, "support": "yes",
                 "memory_fit": {"verdict": "yes"}, "changes_output": False},
                {"engine": "llama.cpp", "installed": True, "support": "yes",
                 "memory_fit": {"verdict": "yes"}, "changes_output": False},
            ],
            "os_blocked": {},
        },
    }
    picked = ascend_summary.choose_engine(
        _sensor("Linux"), {"gpu_name": "RTX", "vram_mb": 16384, "ram_mb": 32768},
        MODEL_PATH, "gguf", custom_result)
    assert picked["name"] == "vllm"
    assert picked["installed"] is True and picked["changes_output"] is False

    monkeypatch.setattr(engine_recommender, "semi_trusted_catalog",
                        lambda *a, **kw: custom_result)
    plan = ascend.run_ascend(_args(), sensor=_sensor(), hw=_hw())
    text = ascend.render_text(plan)
    assert plan["engine_pick"]["name"] == "vllm"
    assert "Top engine: vllm" in text
    assert "vllm adapter confirmed for this workload" in text
    _assert_clean(text)


def test_ssd_streaming_prominent_and_context_quant_sweet_spot(monkeypatch):
    huge = _moe_facts(name="HugeMoE.gguf", path="/fake/HugeMoE.gguf",
                      size_gib=96.0, other_gib=8.0, n_layers=48)
    huge["kv"] = {"layers": 48, "kv_heads": 4, "head_dim": 128}
    _install_model(monkeypatch, model_path="/fake/HugeMoE.gguf", facts=huge)
    plan = ascend.run_ascend(
        _args(), sensor=_sensor(), hw=_hw(vram=16384, ram=32768))
    assert plan["ssd_moe"]["active"] is True
    text = ascend.render_text(plan)
    assert "BIG-MoE SSD STREAMING: ACTIVE" in text
    assert "--n-cpu-moe" in text and "-lm mmap" in text and "--mmap" not in text
    assert "f16" in text and "No-slowdown sweet spot" in text
    assert "page cache" in text and "SSD" in text
    _assert_clean(text)


def test_context_sweet_spot_explicit_context():
    plan = ascend.run_ascend(_args(context=8192), sensor=_sensor(), hw=_hw())
    text = ascend.render_text(plan)
    assert "context 8192" in text
    _assert_clean(text)


# ---------------------------------------------------------------------------
# Read-only dry run and safe interactive apply / launch
# ---------------------------------------------------------------------------

def test_dry_run_100_percent_read_only(guard_processes_and_probes, tmp_path, monkeypatch):
    apply_dir = tmp_path / "must-never-exist"
    input_mock = mock.Mock(return_value="y")
    monkeypatch.setattr("builtins.input", input_mock)
    args = _args(dry_run=True, launch=True, yes=True, apply_dir=str(apply_dir))
    out = TtyBuffer()
    rc = ascend.cmd_ascend(args, out=out, err=NonTtyBuffer(),
                           sensor=_sensor(), stdin=TtyBuffer())
    assert rc == 0
    assert not apply_dir.exists()
    assert list(tmp_path.iterdir()) == []
    assert not guard_processes_and_probes.called
    assert not input_mock.called
    assert "Ascend Summary" in out.getvalue()


def test_interactive_apply_n_writes_and_launches_nothing(guard_processes_and_probes, tmp_path, monkeypatch):
    apply_dir = tmp_path / "apply-n"
    monkeypatch.setattr("builtins.input", mock.Mock(side_effect=["n"]))
    out = NonTtyBuffer()
    rc = ascend.cmd_ascend(
        _args(dry_run=False, apply_dir=str(apply_dir)), out=out,
        err=NonTtyBuffer(), sensor=_sensor(), stdin=TtyBuffer())
    assert rc == 0
    assert not apply_dir.exists()
    assert not guard_processes_and_probes.called
    assert "Apply? y/N" in out.getvalue() and "No changes applied." in out.getvalue()


def test_apply_y_launch_y_runs_exact_tuned_command(guard_processes_and_probes, tmp_path, monkeypatch):
    apply_dir = tmp_path / "apply-y"
    monkeypatch.setattr(ascend, "find_engine_binary",
                        lambda *a, **kw: FAKE_BINARY)
    input_mock = mock.Mock(side_effect=["y", "n", "y"])
    monkeypatch.setattr("builtins.input", input_mock)
    out = NonTtyBuffer()
    args = _args(dry_run=False, apply_dir=str(apply_dir))
    rc = ascend.cmd_ascend(args, out=out, err=NonTtyBuffer(),
                           sensor=_sensor(), stdin=TtyBuffer())
    assert rc == 0
    assert guard_processes_and_probes.call_count == 1
    launched_argv = list(guard_processes_and_probes.call_args.args[0])
    assert launched_argv[:4] == ["systemd-run", "--user", "--scope", "-p"]
    assert launched_argv[4].startswith("MemoryMax=")
    assert launched_argv[5] == FAKE_BINARY
    assert MODEL_PATH in launched_argv

    profile = json.loads((apply_dir / "ascend-profile.json").read_text())
    assert profile["opt_in_changes_output"] is False
    assert launched_argv[-len(profile["launch_argv"]):] == (
        [FAKE_BINARY] + profile["launch_argv"][1:])
    script_path = apply_dir / "ascend-launch.sh"
    assert script_path.exists()
    script_text = script_path.read_text()
    assert MODEL_PATH in script_text and "exec " in script_text
    audit = [json.loads(line) for line in (apply_dir / "ascend-audit.jsonl").read_text().splitlines()]
    assert audit[-1]["action"] == "apply"
    assert audit[-1]["launcher_path"] == str(script_path)

    text = out.getvalue()
    assert "Launch now? y/N" in text
    assert "Apply? y/N" in text and "saved profile:" in text and "undo:" in text
    assert profile["recommended_launch_command"] in text
    _assert_clean(text)


def test_launch_flag_after_apply_decline_and_launch_n(guard_processes_and_probes, tmp_path, monkeypatch):
    apply_dir = tmp_path / "launch-only"
    monkeypatch.setattr(ascend, "find_engine_binary", lambda *a, **kw: FAKE_BINARY)

    m1 = mock.Mock(side_effect=["n", "y"])
    monkeypatch.setattr("builtins.input", m1)
    out_n = NonTtyBuffer()
    args = _args(dry_run=False, launch=True, apply_dir=str(apply_dir))
    ascend.cmd_ascend(args, out=out_n, err=NonTtyBuffer(), sensor=_sensor(), stdin=TtyBuffer())
    assert not guard_processes_and_probes.called
    assert not (apply_dir / "ascend-profile.json").exists()
    assert m1.call_count == 1
    assert "Launch now? y/N" not in out_n.getvalue()
    assert "No changes applied." in out_n.getvalue()

    m2 = mock.Mock(side_effect=["n", "y"])
    monkeypatch.setattr("builtins.input", m2)
    out_y = NonTtyBuffer()
    ascend.cmd_ascend(args, out=out_y, err=NonTtyBuffer(), sensor=_sensor(), stdin=TtyBuffer())
    assert not guard_processes_and_probes.called
    assert m2.call_count == 1


def test_default_flow_launch_n_never_launches(guard_processes_and_probes, tmp_path, monkeypatch):
    apply_dir = tmp_path / "launch-n-default"
    monkeypatch.setattr(ascend, "find_engine_binary", lambda *a, **kw: FAKE_BINARY)
    monkeypatch.setattr("builtins.input", mock.Mock(side_effect=["y", "n", "n"]))
    out = NonTtyBuffer()
    ascend.cmd_ascend(_args(dry_run=False, apply_dir=str(apply_dir)), out=out,
                      err=NonTtyBuffer(), sensor=_sensor(), stdin=TtyBuffer())
    assert not guard_processes_and_probes.called
    assert (apply_dir / "ascend-profile.json").exists()
    assert "Exact command:" in out.getvalue()


def test_binary_missing_prints_exact_command_and_install_guidance(guard_processes_and_probes, tmp_path, monkeypatch):
    apply_dir = tmp_path / "missing-bin"
    monkeypatch.setattr(ascend, "find_engine_binary", lambda *a, **kw: None)
    input_mock = mock.Mock(side_effect=["y"])
    monkeypatch.setattr("builtins.input", input_mock)
    out = NonTtyBuffer()
    ascend.cmd_ascend(_args(dry_run=False, apply_dir=str(apply_dir)), out=out,
                      err=NonTtyBuffer(), sensor=_sensor(), stdin=TtyBuffer())
    assert not guard_processes_and_probes.called
    assert input_mock.call_count == 2  # Apply + tier2; no Launch prompt without binary
    text = out.getvalue()
    assert "not found on PATH" in text
    assert "Exact command" in text and "Install guidance:" in text
    assert "Linux" in text and "Windows" in text and "macOS" in text
    _assert_clean(text)


def test_noninteractive_stdin_never_prompts_applies_or_launches(guard_processes_and_probes, tmp_path, monkeypatch):
    apply_dir = tmp_path / "noninteractive"
    input_mock = mock.Mock(return_value="y")
    monkeypatch.setattr("builtins.input", input_mock)
    out = NonTtyBuffer()
    rc = ascend.cmd_ascend(
        _args(dry_run=False, apply_dir=str(apply_dir)), out=out,
        err=NonTtyBuffer(), sensor=_sensor(), stdin=NonTtyBuffer())
    assert rc == 0
    assert not input_mock.called
    assert not apply_dir.exists()
    assert not guard_processes_and_probes.called
    assert "\r" not in out.getvalue()
    assert "Standard input is not a terminal" in out.getvalue()


def test_unknown_os_never_prompts_applies_or_launches(guard_processes_and_probes, tmp_path, monkeypatch):
    apply_dir = tmp_path / "unknown-os"
    monkeypatch.setattr(ascend, "find_engine_binary", lambda *a, **kw: FAKE_BINARY)
    input_mock = mock.Mock(return_value="y")
    monkeypatch.setattr("builtins.input", input_mock)
    out = NonTtyBuffer()
    ascend.cmd_ascend(_args(dry_run=False, apply_dir=str(apply_dir)), out=out,
                      err=NonTtyBuffer(), sensor=_sensor("Plan9"), stdin=TtyBuffer())
    assert not input_mock.called
    assert not apply_dir.exists()
    assert not guard_processes_and_probes.called
    assert ascend.render_json and oslayer.UNKNOWN_PHRASE in out.getvalue()


@pytest.mark.parametrize(("system", "script_name", "token"), [
    ("Windows", "ascend-launch.ps1", "& "),
    ("Darwin", "ascend-launch.sh", "#!/bin/sh"),
])
def test_os_specific_launcher_scripts_and_backups(tmp_path, monkeypatch, system, script_name, token):
    monkeypatch.setattr(ascend, "find_engine_binary", lambda *a, **kw: None)
    monkeypatch.setattr(ascend, "_timestamp", lambda: "20261222-120000")
    apply_dir = tmp_path / ("apply-" + system)
    sensor = _sensor(system, "arm64" if system == "Darwin" else "x86_64")

    monkeypatch.setattr("builtins.input", mock.Mock(side_effect=["y", "n"]))
    out1 = NonTtyBuffer()
    ascend.cmd_ascend(_args(dry_run=False, apply_dir=str(apply_dir)), out=out1,
                      err=NonTtyBuffer(), sensor=sensor, stdin=TtyBuffer())
    script = apply_dir / script_name
    assert script.exists()
    assert token in script.read_text()
    if script_name.endswith(".sh"):
        assert os.stat(str(script)).st_mode & 0o111

    monkeypatch.setattr("builtins.input", mock.Mock(side_effect=["y", "n"]))
    out2 = NonTtyBuffer()
    ascend.cmd_ascend(_args(dry_run=False, apply_dir=str(apply_dir)), out=out2,
                      err=NonTtyBuffer(), sensor=sensor, stdin=TtyBuffer())
    backups = list(apply_dir.glob("ascend-profile.backup-*.json"))
    assert len(backups) == 1
    profile2 = json.loads((apply_dir / "ascend-profile.json").read_text())
    assert "undo:" in out2.getvalue() and profile2["rollback"]["restore_command"]

    # Third apply in the same second picks a fresh backup name and keeps the old one.
    first_backup_text = backups[0].read_text()
    monkeypatch.setattr("builtins.input", mock.Mock(side_effect=["y", "n"]))
    ascend.cmd_ascend(_args(dry_run=False, apply_dir=str(apply_dir)), out=NonTtyBuffer(),
                      err=NonTtyBuffer(), sensor=sensor, stdin=TtyBuffer())
    backups_after = list(apply_dir.glob("ascend-profile.backup-*.json"))
    assert len(backups_after) == 2
    assert backups[0].read_text() == first_backup_text
    _assert_clean(out1.getvalue())
    _assert_clean(out2.getvalue())


# ---------------------------------------------------------------------------
# CLI flags, JSON/technical compatibility, and bare saint menu integration
# ---------------------------------------------------------------------------

def test_cli_parser_flags_json_and_technical(monkeypatch):
    parser = cli.build_parser("saint-tuner")
    ns = parser.parse_args(["ascend", "--launch", "--no-progress", "--full", "--dry-run"])
    assert ns.launch and ns.no_progress and ns.full and ns.dry_run

    linux_sensor = _sensor("Linux")
    monkeypatch.setattr(oslayer, "detect", lambda **kw: linux_sensor)
    json_buf = io.StringIO()
    with contextlib.redirect_stdout(json_buf):
        rc = cli.main(["ascend", "--json"])
    assert rc == 0
    data = json.loads(json_buf.getvalue())
    for key in ("checks", "sections", "n_checks", "n_available", "n_unavailable",
                "os", "model_path", "launch_plan", "engine_pick"):
        assert key in data
    assert "\r" not in json_buf.getvalue()

    tech_buf = io.StringIO()
    with contextlib.redirect_stdout(tech_buf):
        rc = cli.main(["ascend", "--dry-run", "--technical"])
    assert rc == 0
    tech = tech_buf.getvalue()
    assert "Technical details" in tech and "checks:" in tech
    assert "autofit" in tech and "context-quant" in tech and MODEL_PATH in tech
    _assert_clean(tech_buf.getvalue())


def test_cli_ui_ascend_uses_live_bar_and_summary():
    sensor = _sensor("Linux")
    deps = cli_ui.CliUiDeps(os_sensor=sensor)
    tty_out = TtyBuffer()
    ui = cli_ui.CliUi(stdin=TtyBuffer(), stdout=tty_out, stderr=NonTtyBuffer(),
                      deps=deps, is_tty=lambda: True)
    with mock.patch("builtins.input", side_effect=[""]):
        ui.show_ascend()
    raw = tty_out.getvalue()
    assert "\r" in raw and "25/25" in raw and "Ascend Summary" in raw
    assert "Apply? y/N" in raw and "Linux" in raw and "Windows" in raw and "macOS" in raw
    _assert_clean(raw)

    plain_out = NonTtyBuffer()
    ui2 = cli_ui.CliUi(stdin=NonTtyBuffer(), stdout=plain_out, stderr=NonTtyBuffer(),
                       deps=deps, is_tty=lambda: False)
    ui2.show_ascend()
    assert "\r" not in plain_out.getvalue() and "Ascend Summary" in plain_out.getvalue()


def test_run_expert_ascend_has_no_duplicate_generic_explanation():
    sensor = _sensor("Linux")
    deps = cli_ui.CliUiDeps(os_sensor=sensor)
    idx = next(i for i, (fid, _) in enumerate(cli_ui.EXPERT_FEATURES) if fid == "ascend")
    quit_choice = str(len(cli_ui.EXPERT_FEATURES) + 2)
    out = io.StringIO()
    ui = cli_ui.CliUi(stdin=io.StringIO("%d\n%s\n" % (idx + 1, quit_choice)),
                      stdout=out, stderr=io.StringIO(), deps=deps, is_tty=lambda: True)
    assert ui.run_expert() == "quit"
    text = out.getvalue()
    assert text.count("Ascend Summary") == 1
    assert text.count("Why this plan helps:") == 1
    assert "It runs every upgrade check on the machine in one pass with a live progress bar and builds" not in text
    _assert_clean(text)


def test_launch_from_menu_returns_quit_signal(monkeypatch):
    monkeypatch.setattr(ascend, "find_engine_binary", lambda *a, **kw: FAKE_BINARY)
    deps = cli_ui.CliUiDeps(os_sensor=_sensor("Linux"))
    out = TtyBuffer()
    ui = cli_ui.CliUi(stdin=TtyBuffer("y\nn\ny\n"), stdout=out, stderr=NonTtyBuffer(),
                      deps=deps, is_tty=lambda: True)
    with mock.patch("builtins.input", side_effect=["y", "n", "y"]):
        should_leave = ui.show_ascend()
    assert should_leave is True



def test_spawn_engine_uses_foreground_subprocess_run():
    completed = __import__("subprocess").CompletedProcess(["x"], 0)
    with mock.patch("subprocess.run", return_value=completed) as run_mock:
        result = _ORIGINAL_SPAWN_ENGINE(["/fake/llama-server", "-m", "/fake/m.gguf"])
    assert result is completed
    run_mock.assert_called_once_with(["/fake/llama-server", "-m", "/fake/m.gguf"], check=False)
