"""Focused regression tests for the v0.2.0 gauntlet fixes (2026-12-22)."""
import contextlib
import io
import json
import os
import re
import types

import pytest

from saint_observer import (
    ascend,
    ascend_summary,
    cli,
    cli_ui,
    oslayer,
    share_profile,
    terminal_studio,
)

NO_DASH = ("\u2014", "\u2013")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def make_sensor(os_name):
    plat = {"linux": "Linux", "windows": "Windows", "macos": "Darwin",
            "unknown": "Plan9"}[os_name]
    return oslayer.detect(platform_system=plat, machine="x86_64", env={},
                          which=lambda n: None, read_text=lambda p: None,
                          run=lambda a: None)


LINUX_SENSOR = make_sensor("linux")
LAPTOP_HW = {"vram_gib": 15.9, "ram_gib": 14.72, "gpu_name": "RTX 5060 Ti",
             "os_name": "linux"}


def clean(text):
    for ch in NO_DASH:
        assert ch not in text


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    return str(path)


# ---------------------------------------------------------------------------
# 1. Engine binary selection: prefer newer llama-server build by --version
# ---------------------------------------------------------------------------

def test_parse_llama_build_number_formats():
    assert ascend_summary.parse_llama_build_number(
        "version: 1.1.1-dev (build 12977, commit 1579b0254)") == 12977
    assert ascend_summary.parse_llama_build_number("b12728") == 12728
    assert ascend_summary.parse_llama_build_number("no build here") is None


def test_read_llama_build_number_uses_version_only():
    calls = []

    def fake_runner(argv, **kw):
        calls.append(list(argv))
        return types.SimpleNamespace(
            returncode=0, stdout="version: 1.0.0-dev (build 12728, commit abc)\n",
            stderr="")

    assert ascend_summary.read_llama_build_number("/fake/bin", runner=fake_runner) == 12728
    assert calls == [["/fake/bin", "--version"]]


def test_prefer_newest_llama_server_with_fake_candidates(tmp_path):
    b12728 = touch(tmp_path / "llama.cpp" / "opt" / "llama-b12728" / "llama-server")
    b12977 = touch(tmp_path / "llama.cpp" / "opt" / "llama-b12977" / "llama-server")
    b12900 = touch(tmp_path / "llama.cpp" / "opt" / "llama-b12900" / "llama-server")
    local_bin = tmp_path / ".local" / "bin" / "llama-server"
    versions = {b12728: 12728, b12977: 12977, b12900: 12900}

    chosen, note = ascend_summary.prefer_newest_llama_server(
        current_path=str(local_bin),
        candidates=[str(local_bin), b12728, b12977, b12900],
        version_reader=lambda p: versions.get(p))
    assert chosen == b12977
    assert "b12977" in note and str(b12977) in note
    clean(note)

    chosen2, note2 = ascend_summary.prefer_newest_llama_server(
        current_path=b12977,
        candidates=[str(local_bin), b12728, b12977, b12900],
        version_reader=lambda p: versions.get(p))
    assert chosen2 == b12977 and note2 is None


def test_prefer_newest_engine_path_wins_without_probing(tmp_path):
    b12977 = touch(tmp_path / "llama-b12977" / "llama-server")
    probed = []

    def reader(p):
        probed.append(p)
        return 12977

    chosen, note = ascend_summary.prefer_newest_llama_server(
        current_path=b12977, engine_path="/explicit/custom-server",
        candidates=[b12977], version_reader=reader)
    assert chosen == "/explicit/custom-server" and note is None
    assert probed == []


def test_llama_server_candidates_discovers_standard_locations(tmp_path):
    home = tmp_path / "home"
    path_bin = touch(tmp_path / "pathbin" / "llama-server")
    local_bin = touch(home / ".local" / "bin" / "llama-server")
    opt_bin = touch(home / "llama.cpp" / "opt" / "llama-b13000" / "llama-server")
    build_bin = touch(home / "llama.cpp" / "build-cuda" / "bin" / "llama-server")
    found = ascend_summary.llama_server_candidates(
        home=str(home), which=lambda name: path_bin if name == "llama-server" else None)
    for expected in (path_bin, local_bin, opt_bin, build_bin):
        assert expected in found


def test_build_launch_plan_prefers_newer_build_and_keeps_moe_flags(tmp_path):
    older = touch(tmp_path / "b12728" / "llama-server")
    newer = touch(tmp_path / "b12977" / "llama-server")
    moe_argv = ["llama-server", "-m", "/models/moe.gguf", "-lm", "mmap",
                "--n-cpu-moe", "14", "-ngl", "99", "-c", "4096",
                "-ctk", "f16", "-ctv", "f16"]
    plan = {
        "os": "linux", "model_path": "/models/moe.gguf",
        "engine_pick": {"name": "llama.cpp"},
        "machine": {"ram_mb": 15050, "vram_mb": 16311},
        "memory_cap": {"cap_gib": 13.0, "active": True},
        "ssd_moe": {"active": True, "context": 4096, "launch_argv": moe_argv},
        "autofit_summary": {},
        "context_quant": {},
    }
    lp = ascend_summary.build_launch_plan(
        plan, types.SimpleNamespace(context=None), engine_path=None,
        binary_finder=lambda *a, **k: older,
        llama_selector=lambda cur, engine_path=None: (
            newer, "Chose build b12977 over older b12728"))
    assert lp["argv"][0] == newer
    assert lp["binary_path"] == newer
    assert lp["binary_installed"] is True
    assert lp["argv"][2:] == moe_argv[2:]
    assert lp["argv"][-10:] == [
        "-lm", "mmap", "--n-cpu-moe", "14", "-ngl", "99",
        "-c", "4096", "-ctk", "f16", "-ctv", "f16"][-10:]
    assert "12977" in lp["command_note"]
    assert lp["memory_cap_active"] is True

    lp_explicit = ascend_summary.build_launch_plan(
        plan, types.SimpleNamespace(context=None), engine_path="/custom/engine",
        binary_finder=lambda *a, **k: "/custom/engine",
        llama_selector=lambda *a, **k: pytest.fail("selector ran for engine_path"))
    assert lp_explicit["argv"][0] == "/custom/engine"


# ---------------------------------------------------------------------------
# 2. Dense share profile layer count and -ngl, zero --n-cpu-moe
# ---------------------------------------------------------------------------

def synthetic_dense_facts():
    return {
        "file_bytes": 5027783488,
        "other_bytes": 5027783488,
        "host_table_bytes": 0,
        "layers": [{"index": 0, "expert_bytes": 0, "passes": 1}],
        "kv": {"layers": 36, "kv_heads": 8, "head_dim": 128},
        "quant_label": "Q4_K_M",
    }


def test_dense_share_from_plan_uses_real_layers_and_no_cpu_moe(monkeypatch):
    from saint_observer import autofit
    monkeypatch.setattr(autofit, "model_facts_from_gguf",
                        lambda path: synthetic_dense_facts())
    monkeypatch.setattr(os.path, "isfile",
                        lambda p: str(p).endswith("Qwen3-8B-Q4_K_M.gguf") or os.path.isfile(p))
    plan = {
        "machine": {"vram_mb": 16311, "ram_mb": 15050},
        "model_selected_info": {
            "path": "/models/Qwen3-8B-Q4_K_M.gguf", "size_gib": 4.68},
        "model_path": "/models/Qwen3-8B-Q4_K_M.gguf",
        "ssd_moe": {"active": False, "split": {"n_layers": 1, "ngl": 1},
                    "model_path": "/models/Qwen3-8B-Q4_K_M.gguf"},
        "autofit_summary": {"top": None},
        "context_quant": {"stock_recommendation": {
            "context": 32768, "gpu_layers": 36, "cpu_layers": 0, "n_layers": 36,
            "moe": False}},
        "memory_cap": {"cap_gib": 13.0},
    }
    prof = share_profile.build_profile_from_plan(plan)
    assert prof["model_layers"] == 36
    assert prof["gpu_layers"] == 36
    assert prof["cpu_layers"] == 0
    flags = share_profile.profile_to_flags(prof)
    assert int(flags[flags.index("-ngl") + 1]) >= 37
    assert flags[flags.index("-ngl") + 1] == "99"
    assert "--n-cpu-moe" not in flags

    code = share_profile.encode_profile(prof)
    rep = share_profile.inspect_profile(code, local_hw=LAPTOP_HW)
    assert rep["flags"][rep["flags"].index("-ngl") + 1] == "99"
    assert rep["safe_flags"][rep["safe_flags"].index("-ngl") + 1] == "99"
    assert "--n-cpu-moe" not in rep["flags"]
    assert "--n-cpu-moe" not in rep["safe_flags"]


def test_dense_moe_profile_detection_unchanged():
    p = {
        "engine": "llama.cpp", "context_length": 4096, "gpu_layers": 26,
        "cpu_layers": 14, "memory_cap_gib": 13.0, "load_mode": "mmap",
        "kv_cache_k": "f16", "kv_cache_v": "f16", "quant_label": "Q4_K_M",
        "ssd_streaming": False, "stock_only": True, "opt_in_flags": [],
        "model_layers": 40, "expert_gib": 20.0,
    }
    flags = share_profile.profile_to_flags(p)
    assert flags[flags.index("-ngl") + 1] == "99"
    assert flags[flags.index("--n-cpu-moe") + 1] == "14"


# ---------------------------------------------------------------------------
# 3. Studio default model is an LLM (never .safetensors unless --model)
# ---------------------------------------------------------------------------

def studio_json(args):
    out, err = io.StringIO(), io.StringIO()
    rc = terminal_studio.cmd_studio(
        args, out=out, err=err, sensor=LINUX_SENSOR, local_hw=LAPTOP_HW)
    assert rc == 0, err.getvalue()
    return json.loads(out.getvalue())


def base_studio_args(**kw):
    d = dict(
        model=None, dirs=None, no_scan=False, moe=None, context=None,
        memory_cap_gib=None, kv_type=None, quant_label=None, gpu_layers=None,
        cpu_layers=None, engine=None, ssd_streaming=False, include_hardware=False,
        technical=False, summary=False, json=True, export_spec=False, qr=False,
        vram_gib=15.9, ram_gib=14.72)
    d.update(kw)
    return types.SimpleNamespace(**d)


def test_studio_default_model_prefers_ascend_autoselect():
    scanned = [
        {"path": "/models/RetroAnimeFluxV1.safetensors", "label": "lora", "size_gib": 0.2},
        {"path": "/models/dense.gguf", "label": "dense", "size_gib": 4.7},
    ]
    args = base_studio_args(
        auto_select_fn=lambda dirs=None: ({"path": "/models/Qwen4.gguf"}, None))
    # Inject models via scan_fn-shaped stub on scan_models for determinism.
    orig_scan = terminal_studio.scan_models
    terminal_studio.scan_models = lambda dirs=None, scan_fn=None: list(scanned)
    try:
        d = studio_json(args)
    finally:
        terminal_studio.scan_models = orig_scan
    assert d["model_label"] == "Qwen4.gguf"


def test_studio_default_model_falls_back_to_gguf_never_safetensors():
    orig_scan = terminal_studio.scan_models
    try:
        terminal_studio.scan_models = lambda dirs=None, scan_fn=None: [
            {"path": "/models/A-RetroAnimeFluxV1.safetensors", "label": "lora", "size_gib": 0.2},
            {"path": "/models/B-Qwen3.gguf", "label": "qwen", "size_gib": 4.7},
        ]
        args = base_studio_args(auto_select_fn=lambda dirs=None: None)
        d = studio_json(args)
        assert d["model_label"] == "B-Qwen3.gguf"

        terminal_studio.scan_models = lambda dirs=None, scan_fn=None: [
            {"path": "/models/A-RetroAnimeFluxV1.safetensors", "label": "lora", "size_gib": 0.2},
        ]
        d2 = studio_json(base_studio_args(auto_select_fn=lambda dirs=None: None))
        assert not d2["model_label"].endswith(".safetensors")
    finally:
        terminal_studio.scan_models = orig_scan

    # Explicit --model still honors a .safetensors path.
    d3 = studio_json(base_studio_args(
        model="/models/A-RetroAnimeFluxV1.safetensors", no_scan=True))
    assert d3["model_label"] == "A-RetroAnimeFluxV1.safetensors"


def test_default_model_choice_uses_real_ascend_autoselect_with_scan_fn():
    class M:
        def __init__(self, path, size):
            self.path = path
            self.size_bytes = size
            self.format = "gguf"
            self.label = os.path.basename(path)
            self.fit = {}

    class Res:
        models = [
            M("/fake/RetroAnime.safetensors", 99 * (1 << 30)),
            M("/fake/Bigger.gguf", 30 * (1 << 30)),
            M("/fake/Smaller.gguf", 4 * (1 << 30)),
        ]

    chosen = terminal_studio._default_model_choice(
        [{"path": m.path} for m in Res.models], scan_fn=lambda dirs: Res())
    assert chosen == "/fake/Bigger.gguf"


# ---------------------------------------------------------------------------
# 4 & 5. Studio dense layer default and MoE memory cap / load mode defaults
# ---------------------------------------------------------------------------

def test_studio_dense_full_offload_when_fits_vram():
    s = terminal_studio.StudioSession(
        model=None, is_moe=False, model_layers=36, size_gib=4.68,
        quant_label="Q4_K_M", local_hw=LAPTOP_HW, sensor=LINUX_SENSOR)
    assert s.model_layers == 36
    assert s.gpu_layers == 36
    assert s.partial_offload_note() is None
    flags = s.flags()
    assert int(flags[flags.index("-ngl") + 1]) >= 37
    assert flags[flags.index("-ngl") + 1] == "99"
    assert "--n-cpu-moe" not in flags
    assert s.output_badge() == terminal_studio.STOCK_BADGE
    assert "exact same output" not in s.output_badge()
    assert "puts all 36 dense blocks plus the output layer on GPU" in s.render()


def test_studio_dense_partial_offload_only_when_vram_requires_it():
    small = dict(LAPTOP_HW, vram_gib=3.0)
    s = terminal_studio.StudioSession(
        model=None, is_moe=False, model_layers=36, size_gib=4.68,
        quant_label="Q4_K_M", local_hw=small, sensor=LINUX_SENSOR)
    assert s.gpu_layers < 36
    note = s.partial_offload_note()
    assert note and "left on CPU" in note
    assert "speed" in note and "floating point" in note
    text = s.render(unicode_ok=False)
    assert note in text
    assert s.flags()[s.flags().index("-ngl") + 1] == str(s.gpu_layers)
    assert "--n-cpu-moe" not in s.flags()


def test_studio_moe_defaults_match_ascend_cap_and_load_mode():
    s = terminal_studio.StudioSession(
        model=None, is_moe=True, model_layers=40, size_gib=33.53, expert_gib=30.0,
        nonexpert_gib=1.5, local_hw=LAPTOP_HW, sensor=LINUX_SENSOR)
    assert s.memory_cap_gib == 13.0
    prof = s.profile()
    assert prof["load_mode"] == "mmap"
    assert prof["memory_cap_gib"] == 13.0
    flags = s.flags()
    assert "-lm" in flags and flags[flags.index("-lm") + 1] == "mmap"
    assert "--n-cpu-moe" in flags
    text = s.render(unicode_ok=False)
    assert "MemoryMax 13.00 GiB" in text

    custom = terminal_studio.StudioSession(
        model=None, is_moe=True, model_layers=40, size_gib=33.53, expert_gib=30.0,
        local_hw=LAPTOP_HW, sensor=LINUX_SENSOR,
        memory_cap_gib=11.5, load_mode="mmap+mlock")
    assert custom.memory_cap_gib == 11.5
    assert custom.profile()["load_mode"] == "mmap+mlock"


# ---------------------------------------------------------------------------
# 6. Menu panel width clamped to terminal width, wrapping, silent q/quit
# ---------------------------------------------------------------------------

def minimal_menu_plan():
    return {
        "hardware": {"gpu_name": "RTX Test GPU", "vram_total_mib": 16311},
        "cpu": {}, "memory": {"cap_gib": 13, "recommended_gib": 13,
                             "safe_max_gib": 13.0, "hard_ceiling_gib": 14.0},
        "models_found": 1,
        "chosen_model": {"label": "Qwen4-35B-A3B-Q4_K_M.gguf", "size_human": "33.5 GiB",
                         "path": "/home/someuser/models/qwen4/" + "nested-" * 20 + "model.gguf",
                         "fit": {"verdict": "tight"}},
        "actions": [{"step": 1, "title": "Run the setup with a long explanatory title that must wrap cleanly inside the border",
                     "command": "llama-server --model " + "/very/long/path/" * 15 + "model.gguf",
                     "plain": "Keep stock weights and check memory", "changes_output": False}],
        "notes": ["A note explaining things at length so that it exceeds a narrow terminal line width and wraps"],
        "os_notes": [],
    }


@pytest.mark.parametrize("cols", [40, 80, 120])
def test_simple_view_panel_width_clamped_and_q_silent(monkeypatch, cols):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setattr(cli_ui.shutil, "get_terminal_size",
                        lambda *a, **k: os.terminal_size((cols, 24)))
    out = io.StringIO()
    deps = cli_ui.CliUiDeps(plan_fn=minimal_menu_plan, os_sensor=LINUX_SENSOR)
    ui = cli_ui.CliUi(stdin=io.StringIO("q\n"), stdout=out, stderr=io.StringIO(),
                      deps=deps, is_tty=lambda: True)
    assert ui.run() == 0
    text = out.getvalue()
    clean(text)
    assert "Saint CLI UI - Simple view" in text
    assert "╔" in text or "+" in text
    assert "Please enter a number from 1 to 7." not in text
    assert "No selection made" not in text
    plain_lines = [ANSI_RE.sub("", l) for l in text.splitlines()]
    frame_lines = [l for l in plain_lines if l.startswith(("║", "╔", "╚", "+", "|"))]
    assert frame_lines
    assert max(len(l) for l in frame_lines) <= cols
    simple_start = text.index("Saint CLI UI - Simple view")
    simple_panel = text[simple_start:]
    simple_frame_lines = [
        l for l in (ANSI_RE.sub("", l) for l in simple_panel.splitlines())
        if l.startswith(("║", "╔", "╚", "+", "|"))
    ]
    assert max(len(l) for l in simple_frame_lines) <= cols


@pytest.mark.parametrize("token", ["q", "quit", "Q", "QUIT"])
def test_menu_quit_tokens_exit_silently(token):
    out = io.StringIO()
    deps = cli_ui.CliUiDeps(plan_fn=minimal_menu_plan, os_sensor=LINUX_SENSOR)
    ui = cli_ui.CliUi(stdin=io.StringIO(token + "\n"), stdout=out,
                      deps=deps, is_tty=lambda: True)
    assert ui.run() == 0
    assert "Please enter a number" not in out.getvalue()


def test_menu_invalid_number_still_explains_and_4_quits_normally():
    out = io.StringIO()
    deps = cli_ui.CliUiDeps(plan_fn=minimal_menu_plan, os_sensor=LINUX_SENSOR)
    ui = cli_ui.CliUi(stdin=io.StringIO("99\n"), stdout=out, deps=deps, is_tty=lambda: True)
    assert ui.run() == 0
    assert "Please enter a number from 1 to 7." in out.getvalue()

    out2 = io.StringIO()
    ui2 = cli_ui.CliUi(stdin=io.StringIO("4\n"), stdout=out2,
                       deps=cli_ui.CliUiDeps(plan_fn=minimal_menu_plan, os_sensor=LINUX_SENSOR),
                       is_tty=lambda: True)
    assert ui2.run() == 0
    assert "Goodbye" in out2.getvalue()


# ---------------------------------------------------------------------------
# 7. Unknown OS never calls itself macOS and never presents a ready-to-run cmd
# ---------------------------------------------------------------------------

def unknown_plan():
    return {
        "os": "unknown", "os_confirmed": False, "os_phrase": oslayer.UNKNOWN_PHRASE,
        "unknown_os_phrase": oslayer.UNKNOWN_PHRASE, "simulated_os_note": "",
        "machine": {"gpu_name": "Mystery GPU", "vram_mb": 16311, "ram_mb": 15050},
        "model_path": "/models/m.gguf", "model_auto_selected": False,
        "model_selected_info": {"size_gib": 5.0},
        "engine_pick": {"name": None, "why": oslayer.UNKNOWN_PHRASE,
                        "pros": "Withholding avoids a bad recommendation.",
                        "cons": "No engine pick.", "reason": oslayer.UNKNOWN_PHRASE},
        "autofit_summary": {"split": "split", "fits": True, "context": 4096,
                            "top": {"n_gpu_layers": 20, "n_cpu_layers": 0}},
        "context_quant": {}, "ssd_moe": {},
        "memory_cap": {"cap_gib": 12.0, "active": True, "safe_max_gib": 12.0},
        "checks": [], "sections": {1: [], 2: [], 3: []}, "os_notes": [],
        "advice": "advice only", "n_available": 0, "n_unavailable": 1,
        "launch_plan": {
            "command": "llama-server -m /models/m.gguf", "ready": False,
            "command_note": "sketch",
            "memory_cap_note": ascend_summary.memory_cap_note(
                {"os": "unknown", "memory_cap": {"cap_gib": 12.0, "active": True}}),
            "memory_cap_active": True, "capped_command": "llama-server",
            "os_note": ascend_summary.os_launch_note("unknown"),
        },
    }


def test_unknown_os_memory_cap_and_launch_notes_not_macos():
    note = ascend_summary.memory_cap_note(
        {"os": "unknown", "memory_cap": {"cap_gib": 12.0, "active": True}})
    assert note == oslayer.UNKNOWN_PHRASE
    assert "macOS" not in note and "Simulated" not in note
    assert ascend_summary.os_launch_note("unknown") == oslayer.UNKNOWN_PHRASE


def test_unknown_os_summary_and_full_have_no_ready_command():
    plan = unknown_plan()
    summary = ascend_summary.render_summary(plan)
    assert oslayer.UNKNOWN_PHRASE in summary
    assert "Simulated macOS" not in summary and "macOS note" not in summary
    assert "Linux" in summary and "Windows" in summary and "macOS" in summary
    assert "Ready-to-run" not in summary and "ready-to-run" not in summary
    clean(summary)

    full = ascend._render_full_text(plan, technical=True)
    assert "ready-to-run command" not in full
    clean(full)


def test_unknown_os_cmd_ascend_integration(monkeypatch):
    sensor = make_sensor("unknown")
    monkeypatch.setattr(ascend, "find_engine_binary", lambda *a, **k: None)
    args = types.SimpleNamespace(
        model=None, dirs=[], prompt=None, prompt_file=None, engine_path=None,
        restarts_seen=0, active_gib=None, bandwidth_gbs=None, measured_tps=None,
        acceptance=None, draft_cost=None, draft_k=None, json=False, technical=False,
        full=False, dry_run=True, no_prompt=True, no_progress=True, yes=False,
        launch=False, apply_dir=None, goal=None, big_moe=False, context=None,
        spec_type="ngram", shared_prefix_tokens=512, is_reasoning_model=False,
        budget_tokens=None, n_cpu_moe=False, memory_cap=None, memory_cap_gib=None)
    out, err = io.StringIO(), io.StringIO()
    rc = ascend.cmd_ascend(args, out=out, err=err, sensor=sensor, stdin=io.StringIO(""))
    assert rc == 0
    text = out.getvalue()
    assert oslayer.UNKNOWN_PHRASE in text
    assert "Ready-to-run" not in text and "ready-to-run" not in text
    assert "Simulated macOS" not in text
    clean(text)


# ---------------------------------------------------------------------------
# 8. Compact OS line by default, full block with --technical, pros/cons/why kept
# ---------------------------------------------------------------------------

def test_compact_os_notes_helpers():
    short = share_profile.os_share_notes(LINUX_SENSOR)
    assert len(short) <= 2 and short[0] == "Saint detected Linux."
    full = share_profile.os_share_notes(LINUX_SENSOR, technical=True)
    assert len(full) > 25
    assert any("Linux:" in l for l in full)
    assert any("Windows:" in l for l in full)
    assert any("macOS:" in l for l in full)

    s_short = terminal_studio.os_studio_notes(LINUX_SENSOR)
    assert 1 <= len(s_short) <= 2
    s_full = terminal_studio.os_studio_notes(LINUX_SENSOR, technical=True)
    assert len(s_full) > 25


def test_cli_summaries_compact_os_default_full_on_technical(monkeypatch):
    from saint_observer import why_coverage
    monkeypatch.setattr(oslayer, "detect", lambda *a, **k: LINUX_SENSOR)
    monkeypatch.setattr(why_coverage, "os_sensor", lambda *a, **k: LINUX_SENSOR)
    code = share_profile.encode_profile(share_profile.default_share_profile(LAPTOP_HW))

    for default_argv, tech_argv in (
        (["studio", "--summary", "--no-scan"], ["studio", "--summary", "--no-scan", "--technical"]),
        (["share", "--no-plan"], ["share", "--no-plan", "--technical"]),
        (["import", code], ["import", code, "--technical"]),
    ):
        for argv, expect_full in ((default_argv, False), (tech_argv, True)):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = cli.main(list(argv))
            assert rc == 0
            text = out.getvalue()
            clean(text)
            here_count = text.count("here:")
            if expect_full:
                assert here_count >= 5
                assert "OS notes (Saint detected: Linux)" in text
            else:
                assert here_count == 0
                assert "OS notes (Saint detected:" not in text
                assert text.count("Saint detected Linux.") <= 2
            assert "Why it helps:" in text
            assert "Pros:" in text
            assert "Cons:" in text


def test_changed_sources_have_no_em_or_en_dashes():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for rel in (
        "src/saint_observer/ascend.py",
        "src/saint_observer/ascend_summary.py",
        "src/saint_observer/share_profile.py",
        "src/saint_observer/terminal_studio.py",
        "src/saint_observer/cli_ui.py",
        "src/saint_observer/cli.py",
        "tests/test_gauntlet_fixes_20261222.py",
    ):
        with open(os.path.join(root, rel), encoding="utf-8") as fh:
            text = fh.read()
        clean(text)
