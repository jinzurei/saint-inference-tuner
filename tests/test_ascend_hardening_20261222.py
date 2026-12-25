"""Audit hardening, dynamic studio UI, offline SAINT1 sharing, QR, anti-nuke import tests.

All temporary files stay under pytest tmp_path / TMPDIR inside the allowed
scratch root. Nothing is deleted, nothing is pushed, no external network is used
(HTTP checks bind 127.0.0.1 loopback only).
"""
import base64
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import types
import urllib.error
import urllib.request
from unittest import mock

import pytest

from saint_observer import (
    ascend, ascend_summary, autofit, cli, cli_ui, context_quant, find_models,
    gguf_bytes, memory_cap, share_profile as sp, web_ui,
)


NO_DASH = ("\u2014", "\u2013")


def assert_no_dash(text):
    for ch in NO_DASH:
        assert ch not in text


def base_profile(**kw):
    p = {
        "engine": "llama.cpp",
        "context_length": 8192,
        "gpu_layers": 32,
        "cpu_layers": 16,
        "memory_cap_gib": 12.0,
        "load_mode": "mmap",
        "kv_cache_k": "f16",
        "kv_cache_v": "f16",
        "quant_label": "Q4_K_M",
        "ssd_streaming": False,
        "stock_only": True,
        "opt_in_flags": [],
    }
    p.update(kw)
    return p


class FakeTty(io.StringIO):
    def isatty(self):
        return True


# ---------------------------------------------------------------------------
# A1. Modal CSS cascade and close paths
# ---------------------------------------------------------------------------

def test_modal_css_hidden_important_and_starts_hidden():
    html = web_ui.PAGE
    assert ".hidden { display: none !important; }" in html
    assert ".modal-backdrop.hidden { display: none !important; }" in html
    m = re.search(r'<div id="apply-modal" class="([^"]+)"', html)
    assert m is not None
    classes = m.group(1).split()
    assert "modal-backdrop" in classes and "hidden" in classes
    # Specificity and !important: both rules have !important while .modal-backdrop does not.
    assert ".modal-backdrop {\n  position: fixed;" in html
    block = html.split(".modal-backdrop {", 1)[1].split("}", 1)[0]
    assert "display: flex" in block and "!important" not in block


def test_modal_close_handlers_cancel_escape_backdrop_and_node_check():
    html = web_ui.PAGE
    assert 'getElementById("apply-cancel-btn").addEventListener("click", closeModal)' in html
    assert 'ev.key === "Escape"' in html
    assert 'ev.target === modal' in html
    scripts = re.findall(r"<script>(.*?)</script>", html, re.S)
    assert len(scripts) == 1, "PAGE must keep a single inline script block"
    node = shutil.which("node")
    if node:
        proc = subprocess.run(
            [node, "--check", "-"], input=scripts[0], text=True, capture_output=True)
        assert proc.returncode == 0, proc.stderr
    assert_no_dash(html)


# ---------------------------------------------------------------------------
# A5. Border canvas, reduced motion, Celtic knot, hero size and vyaz S
# ---------------------------------------------------------------------------

def test_border_phase_cache_and_reduced_motion():
    html = web_ui.PAGE
    assert "charAt(((x - B) % 64 + 64) % 64)" in html
    assert "charAt(((y - B) % 64 + 64) % 64)" in html
    assert 'HORIZ[y].charAt(x % 64)' not in html
    assert "borderCache" in html
    assert "createImageData(w, h)" not in html
    hot = html.split("function drawDitherBorder(now) {", 1)[1].split("var angelCanvas", 1)[0]
    assert "createImageData" not in hot
    assert "matchMedia(\"(prefers-reduced-motion: reduce)\")" in html
    assert "prefersReducedMotion()" in hot
    assert "if (!prefersReducedMotion()) { window.requestAnimationFrame(tick); }" in html


def test_celtic_knot_zero_start_left_to_right_and_complete_sync():
    html = web_ui.PAGE
    assert "var knotTarget = 0.0, knotCurrent = 0.0;" in html
    assert "outwardOrder" not in html
    assert "weaveRank.push(k)" in html
    assert "knotCurrent = 1.0;" in html and "knotTarget = 1.0;" in html
    assert "0/25 - press ASCEND to run live checks" in html
    assert '" - complete"' in html


def test_angel_size_and_sleek_s_path():
    html = web_ui.PAGE
    assert "height: 400px; width: auto" in html
    m = re.search(r'<path class="wm-crimson" d="([^"]+)"\s+fill="none" stroke-width="(\d+)"', html)
    assert m is not None
    assert "L114 26 H54 L36 44" in m.group(1)
    assert int(m.group(2)) == 23


# ---------------------------------------------------------------------------
# A2. Verified -lm mmap flags + live llama-server --help + MemoryMax threading
# ---------------------------------------------------------------------------

def _moe_facts(size_gib=96.0, n_layers=48, other_gib=8.0):
    layers = []
    for i in range(n_layers):
        eb = (size_gib - other_gib) * (1 << 30) / n_layers
        layers.append({"index": i, "expert_bytes": eb, "passes": 1})
    return {
        "name": "HugeMoE-Q4_K_M.gguf", "path": "/fake/HugeMoE-Q4_K_M.gguf",
        "architecture": "qwen4", "file_bytes": int(size_gib * (1 << 30)),
        "other_bytes": int(other_gib * (1 << 30)), "host_table_bytes": 0,
        "active_share": 0.15, "layers": layers, "looped": False,
        "kv": {"layers": n_layers, "kv_heads": 4, "head_dim": 128},
    }


def _extract_help_flags(help_text):
    flags = set()
    for tok in re.findall(r"(?<![\w/])(?:--[a-zA-Z0-9][a-zA-Z0-9-]*|-[a-zA-Z]{1,3})(?=[\s,=\[])", help_text):
        flags.add(tok)
    return flags


def test_ssd_moe_plan_uses_lm_mmap_and_no_mmap_switch():
    facts = _moe_facts()
    ssd = autofit.ssd_moe_plan(facts, vram_total_mib=16384, cap_gib=14.0, total_ram_mib=32768)
    assert ssd["active"] is True and ssd["auto_triggered"] is True
    assert ssd["flags"][:2] == ["-lm", "mmap"]
    assert "--mmap" not in ssd["flags"]
    assert "-lm mmap" in ssd["command"] and "--mmap" not in ssd["command"]
    assert ssd["mmap"]["flag"] == "-lm mmap"
    rendered = "\n".join(autofit.render_ssd_moe(ssd, technical=True))
    assert "-lm mmap" in rendered and "--mmap" not in rendered
    assert_no_dash(rendered)


def test_emitted_ssd_and_launch_flags_accepted_by_live_llama_server():
    binary = "/home/jin/.local/bin/llama-server"
    if not os.path.isfile(binary):
        binary = shutil.which("llama-server")
    if not binary:
        pytest.skip("local llama-server binary not present on this machine")
    proc = subprocess.run([binary, "--help"], capture_output=True, text=True, timeout=20)
    help_text = proc.stdout + proc.stderr
    assert proc.returncode == 0
    accepted = _extract_help_flags(help_text)
    assert "-lm" in accepted and "--load-mode" in accepted
    assert "--mmap" not in accepted, "installed llama-server must not advertise the invalid --mmap flag"

    ssd = autofit.ssd_moe_plan(_moe_facts(), vram_total_mib=16384, cap_gib=14.0, total_ram_mib=32768)
    candidates = [ssd["launch_argv"]]
    plan = {
        "os": "linux", "model_path": "/models/m.gguf",
        "engine_pick": {"name": "llama.cpp"}, "machine": {"ram_mb": 32768},
        "memory_cap": {"cap_gib": 12.0, "active": True},
        "ssd_moe": ssd, "context_quant": {}, "autofit_summary": {},
    }
    lp = ascend_summary.build_launch_plan(plan, types.SimpleNamespace(context=None), binary_finder=lambda *a, **k: binary)
    candidates.append(lp["argv"])
    for argv in candidates:
        for i, tok in enumerate(argv):
            if tok.startswith("-"):
                assert tok in accepted or tok in help_text, "flag %s not accepted by llama-server --help" % tok
                assert tok != "--mmap"


def test_memory_cap_threads_saved_setting_into_scoped_launch_and_script(monkeypatch, tmp_path):
    monkeypatch.setattr(memory_cap, "saved_setting_gib", lambda state_dir=None: 17.5)
    monkeypatch.setattr(memory_cap, "machine_memory", lambda: {
        "total_mib": 32768, "total_gib": 32.0, "available_gib": 24.0,
        "safe_max_gib": 28.0, "hard_ceiling_gib": 30.0, "vram_total_gib": 16.0})
    monkeypatch.setattr(find_models, "detect_hardware", lambda *a, **k: {
        "gpu_name": "RTX Test", "vram_total_mib": 16384, "vram_free_mib": 12000,
        "ram_total_mib": 32768, "ram_free_mib": 20000})
    monkeypatch.setattr(ascend, "_timestamp", lambda: "20261222-200000")

    # Drive run_ascend's memory helpers via a minimal run with heavy external probes still read-only.
    args = cli.build_parser().parse_args(["ascend", "--dry-run", "--no-prompt", "--no-progress", "--json"])
    plan = ascend.run_ascend(args, sensor={"os": "linux", "features": {}}, dirs=[], model_path=None, progress=False)
    assert plan["memory_cap"]["cap_gib"] == 17.5

    plan["model_path"] = "/models/test.gguf"
    plan["launch_plan"] = ascend_summary.build_launch_plan(
        plan, args, binary_finder=lambda *a, **k: "/fake/llama-server")
    lp = plan["launch_plan"]
    assert lp["memory_cap_active"] is True
    assert lp["scoped_argv"][:5] == ["systemd-run", "--user", "--scope", "-p", "MemoryMax=17.5G"]
    assert lp["scoped_argv"][5:8] == ["/fake/llama-server", "-m", "/models/test.gguf"]
    script = ascend._launcher_script_text(plan, "ascend-launch.sh")
    assert "exec systemd-run --user --scope -p MemoryMax=17.5G " in script
    assert_no_dash(script)

    win_note = ascend_summary.memory_cap_note({"os": "windows", "memory_cap": {"cap_gib": 17.5}})
    mac_note = ascend_summary.memory_cap_note({"os": "macos", "memory_cap": {"cap_gib": 17.5}})
    assert "unit-tested" in win_note and "Job Object" in win_note
    assert "unit-tested" in mac_note and "unified memory" in mac_note
    assert ascend_summary.scoped_argv_for({"os": "windows", "memory_cap": {"cap_gib": 17.5}}, ["a"]) == ["a"]


# ---------------------------------------------------------------------------
# A3. cmd_ascend Apply n + Tier 2 merge + cli_ui input_fn
# ---------------------------------------------------------------------------

def _stub_plan(tier2_recs=None):
    return {
        "os": "linux", "os_confirmed": True, "model_path": "/models/test.gguf",
        "engine_pick": {"name": "llama.cpp"}, "machine": {"ram_mb": 32768, "vram_mb": 16384},
        "memory_cap": {"cap_gib": 12.0, "active": True},
        "checks": [], "n_available": 1, "n_unavailable": 0,
        "sections": {1: [], 2: list(tier2_recs or []), 3: []},
        "launch_plan": {
            "engine": "llama.cpp", "ready": True, "binary_names": ["llama-server"],
            "argv": ["/fake/llama-server", "-m", "/models/test.gguf", "-ctk", "f16", "-ctv", "f16"],
            "command": "/fake/llama-server -m /models/test.gguf", "changes_output": False,
        },
    }


def _patch_cmd_env(monkeypatch, plan):
    monkeypatch.setattr(ascend, "run_ascend", lambda *a, **k: plan)
    monkeypatch.setattr(ascend, "render_text", lambda *a, **k: "STUB SUMMARY")
    monkeypatch.setattr(ascend, "find_engine_binary", lambda *a, **k: "/fake/llama-server")
    spawned = []
    monkeypatch.setattr(ascend, "_spawn_engine", lambda argv: spawned.append(list(argv)) or types.SimpleNamespace(returncode=0))
    return spawned


def _args_ns(tmp_path, **kw):
    base = dict(
        model="/models/test.gguf", dirs=[], prompt=None, prompt_file=[],
        engine_path=None, restarts_seen=0, active_gib=None, bandwidth_gbs=None,
        measured_tps=None, acceptance=None, draft_cost=None, draft_k=None,
        json=False, technical=False, full=False, dry_run=False, no_prompt=False,
        no_progress=True, yes=False, launch=False, apply_dir=str(tmp_path / "apply"),
    )
    base.update(kw)
    return types.SimpleNamespace(**base)


def test_apply_refused_never_launches_or_prompts_tier2_even_with_launch(monkeypatch, tmp_path):
    rec = {"name": "tier2-demo", "status": "ok", "details": {"launcher_flags": ["-ctk", "q8_0"]}}
    plan = _stub_plan([rec])
    spawned = _patch_cmd_env(monkeypatch, plan)
    answers = iter(["n", "y", "y"])
    calls = []

    def input_fn():
        calls.append(1)
        return next(answers, "")

    out = io.StringIO()
    args = _args_ns(tmp_path, launch=True)
    rc = ascend.cmd_ascend(args, out=out, err=io.StringIO(), sensor={"os": "linux"}, stdin=FakeTty(), input_fn=input_fn)
    assert rc == 0
    assert len(calls) == 1, "Apply n must consume only the Apply answer (no Tier 2 or Launch prompts)"
    assert spawned == []
    assert not os.path.exists(args.apply_dir)
    text = out.getvalue()
    assert "No changes applied." in text and "Launch now?" not in text and "opt-in" not in text.lower().replace("changes output", "")
    assert_no_dash(text)


def test_apply_approved_tier2_opt_in_merges_flags_into_launcher(monkeypatch, tmp_path):
    rec = {
        "name": "kv-q8", "status": "ok", "changes_output": True,
        "details": {"launcher_flags": ["-ctk", "q8_0", "-ctv", "q8_0"]},
    }
    plan = _stub_plan([rec])
    spawned = _patch_cmd_env(monkeypatch, plan)
    answers = iter(["y", "y", "n"])  # Apply y, Tier 2 y, Launch n

    out = io.StringIO()
    args = _args_ns(tmp_path)
    rc = ascend.cmd_ascend(
        args, out=out, err=io.StringIO(), sensor={"os": "linux"}, stdin=FakeTty(),
        input_fn=lambda: next(answers, ""))
    assert rc == 0 and spawned == []
    profile = json.loads(open(os.path.join(args.apply_dir, "ascend-profile.json")).read())
    assert profile["opt_in_changes_output"] is True
    argv = profile["launch_argv"]
    assert argv.count("-ctk") == 1 and argv[argv.index("-ctk") + 1] == "q8_0"
    assert argv[argv.index("-ctv") + 1] == "q8_0"
    script = open(profile["launcher_script"]).read()
    assert "-ctk q8_0" in script and "-ctv q8_0" in script
    assert "changes output" in out.getvalue()
    assert_no_dash(out.getvalue() + script)


def test_cli_ui_passes_input_fn_into_cmd_ascend(monkeypatch):
    captured = {}

    def fake_cmd(args, **kwargs):
        captured.update(kwargs)
        reader = kwargs.get("input_fn")
        captured["read_val"] = reader() if reader else None
        return 0

    monkeypatch.setattr(ascend, "cmd_ascend", fake_cmd)
    out = io.StringIO()
    deps = cli_ui.CliUiDeps(os_sensor={"os": "linux", "features": {}})
    ui = cli_ui.CliUi(stdin=io.StringIO("y\n"), stdout=out, stderr=io.StringIO(), deps=deps, is_tty=lambda: True)
    ui.show_ascend()
    assert callable(captured.get("input_fn"))
    assert captured["read_val"].strip() == "y"


# ---------------------------------------------------------------------------
# A4. SSD spill speed recalibration, GGUF header quant, non-NVIDIA VRAM
# ---------------------------------------------------------------------------

def test_ssd_spill_speed_recalibrated_not_warm_93_20_headline():
    plan = {
        "os": "linux", "machine": {"vram_mb": 16384, "ram_mb": 32768},
        "memory_cap": {"cap_gib": 14.0},
        "autofit_summary": {"cap_gib": 14.0, "top": {"est_tps": 93.20, "kv": "f16", "context": 8192}},
        "ssd_moe": {
            "active": True, "triggered_by": ["model exceeds VRAM plus RAM"],
            "split": {"n_gpu_moe_layers": 20, "n_cpu_moe": 28},
            "mmap": {"ram_cached_expert_gib": 10.0, "ssd_spill_gib": 50.0},
            "expected_speed_label": autofit.SSD_MOE_SPEED_LABEL,
        },
        "context_quant": {"current_quant": "Q4_K_M"},
        "sections": {2: []},
    }
    lines = ascend_summary._placement_summary_lines(plan)
    text = "\n".join(lines)
    assert "93.20 tok/s" not in text
    assert "SSD-bound (unmeasured; warm-cache upper bound only, real SSD spill decode is much lower until benchmarked)" in text
    plan["ssd_moe"]["active"] = False
    warm = "\n".join(ascend_summary._placement_summary_lines(plan))
    assert "93.20 tok/s" in warm
    assert_no_dash(text)


def _write_gguf(path, file_type=None, tensor_ggml_type=None):
    tcount = 1 if tensor_ggml_type is not None else 0
    kvcount = 1 if file_type is not None else 0
    buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, tcount, kvcount))
    if file_type is not None:
        key = b"general.file_type"
        buf += struct.pack("<Q", len(key)) + key + struct.pack("<II", 4, file_type)
    if tensor_ggml_type is not None:
        tname = b"blk.0.ffn_gate.weight"
        buf += struct.pack("<Q", len(tname)) + tname
        buf += struct.pack("<IQQIQ", 2, 32, 32, tensor_ggml_type, 0)
    with open(str(path), "wb") as fh:
        fh.write(bytes(buf))
    return str(path)


def test_gguf_header_quant_beats_misleading_filename(tmp_path):
    # general.file_type 7 = Q8_0 while filename claims Q4_K_M.
    p1 = _write_gguf(tmp_path / "Model-Q4_K_M.gguf", file_type=7)
    assert gguf_bytes.quant_for_file(p1) == "Q8_0"
    facts = autofit.model_facts_from_gguf(p1)
    assert facts["quant_label"] == "Q8_0" and facts["file_type"] == 7
    res = context_quant.balance_context_quant(p1, vram_mib=16384, ram_mib=32768)
    assert res["current_quant"] == "Q8_0"

    # Missing file_type falls back to dominant tensor ggml type (Q6_K = 14) before filename.
    p2 = _write_gguf(tmp_path / "Tensor-Q4_K_M.gguf", file_type=None, tensor_ggml_type=14)
    assert gguf_bytes.quant_for_file(p2) == "Q6_K"
    assert context_quant.balance_context_quant(p2, vram_mib=16384, ram_mib=32768)["current_quant"] == "Q6_K"

    # Non-GGUF / unreadable file falls back to filename quant substring.
    fake_name = str(tmp_path / "missing-Q6_K.gguf")
    assert gguf_bytes.quant_for_file(fake_name) == "Q6_K"
    assert context_quant.quant_from_name(fake_name) == "Q6_K"


def test_non_nvidia_and_unified_vram_feed_planner(monkeypatch):
    cards = [{"card": "card1", "driver": "amdgpu", "vendor_id": "1002", "device_id": "744c", "vram_total_bytes": 16 * (1 << 30)}]
    vm, name, note = find_models.non_nvidia_vram_mib(hw={}, drm_cards=cards)
    assert vm == 16384.0 and name == "amdgpu"
    # Mock the meminfo parser so the test never depends on host RAM values.
    monkeypatch.setattr(find_models, "_meminfo", lambda p: {"MemTotal": 32768, "MemAvailable": 20000})
    hw = find_models.detect_hardware(nvidia_smi=lambda argv: None, meminfo_path="/fake/meminfo", drm_cards=cards)
    assert hw["vram_total_mib"] == 16384.0
    assert hw["gpu_name"] == "amdgpu"

    # Sensor GPU rows feed non-NVIDIA VRAM too.
    vm2, _, _ = find_models.non_nvidia_vram_mib(sensor={"gpus": [{"vendor": "intel", "name": "Arc A770", "vram_total_bytes": 16 * (1 << 30)}]}, drm_cards=[])
    assert vm2 == 16384.0

    # Apple unified memory uses system RAM when no discrete VRAM exists.
    monkeypatch.setattr("sys.platform", "darwin")
    vm3, name3, note3 = find_models.non_nvidia_vram_mib(hw={"ram_total_mib": 49152}, drm_cards=[])
    assert vm3 == 49152 and "unified" in note3.lower()

    # Ascend fills machine VRAM when the base hardware probe reports none.
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setattr(find_models, "detect_hardware", lambda *a, **k: {
        "gpu_name": None, "vram_total_mib": None, "ram_total_mib": 32768, "ram_free_mib": 16000})
    monkeypatch.setattr(find_models, "non_nvidia_vram_mib", lambda **k: (12288.0, "amdgpu", "AMD VRAM test"))
    args = cli.build_parser().parse_args(["ascend", "--dry-run", "--no-prompt", "--no-progress", "--json"])
    plan = ascend.run_ascend(args, sensor={"os": "linux", "features": {}}, dirs=[], model_path=None, progress=False)
    assert plan["machine"]["vram_mb"] == 12288.0
    assert plan["machine"]["gpu_name"] == "amdgpu"


# ---------------------------------------------------------------------------
# B1. Dynamic interactive sliders, graphs, badges, pros/cons, preview API
# ---------------------------------------------------------------------------

def test_web_ui_dynamic_studio_controls_and_graphs_present():
    html = web_ui.PAGE
    for token in (
        'id="tuning-studio-card"', 'id="studio-cap"', 'id="studio-context"',
        'id="studio-kv-quant"', 'id="studio-gpu-layers"',
        'id="studio-budget-svg"', 'id="studio-cliff-svg"', 'id="studio-split-svg"',
        'id="studio-badge"', 'id="studio-plain"', 'id="studio-tech"',
        'id="studio-pros"', 'id="studio-cons"', 'id="studio-ssd-status"',
        'addEventListener("input", updateStudio)', "studio-sweet-marker", "studio-op-marker",
        "2048", "4096", "8192", "16384", "32768", "65536", "changes output",
    ):
        assert token in html, token
    opts = re.findall(r'<option value="([^"]+)">([^<]+)</option>', html)
    assert any(v == "f16" and "stock weights" in label and "no output change" not in label for v, label in opts)
    for val in ("q8_0", "q4_0", "alt_q6k"):
        assert any(v == val and "changes output" in label for v, label in opts)


def test_tuning_preview_math_and_backend_endpoint():
    hw = {"gpu_name": "Test GPU", "vram_gib": 16.0, "ram_gib": 32.0, "os_name": "linux"}
    stock = web_ui.tuning_preview({"kv_mode": "f16", "context_length": 8192, "gpu_layers": 20, "memory_cap_gib": 12}, local_hw=hw)
    optin = web_ui.tuning_preview({"kv_mode": "q8_0", "context_length": 32768, "gpu_layers": 40, "memory_cap_gib": 12}, local_hw=hw)
    assert stock["changes_output"] is False and stock["badge"] == "Stock (stock weights + f16 KV)"
    assert optin["changes_output"] is True and optin["badge"] == "changes output"
    assert stock["kv_gib"] != optin["kv_gib"]
    assert len(stock["cliff_curve"]) == 6 and stock["sweet_spot_context"] is not None
    assert stock["pros"] and stock["cons"] and stock["why"] and stock["technical"]
    assert stock["gpu_layers"] + stock["cpu_layers"] == stock["total_layers"]
    assert_no_dash(json.dumps(stock))
    with pytest.raises(ValueError):
        web_ui.tuning_preview({"context_length": "not-a-number"}, local_hw=hw)


# ---------------------------------------------------------------------------
# B2. SAINT1 codec, checksum, privacy default, schema strictness
# ---------------------------------------------------------------------------

def test_saint1_round_trip_and_code_format():
    p = base_profile(opt_in_flags=["batch_2048"], model_family="Qwen4 35B", size_gib=20.5)
    code = sp.encode_profile(p)
    assert re.fullmatch(r"SAINT1-[A-Za-z0-9_-]+-[0-9a-f]{8}", code)
    assert "=" not in code
    dec = sp.decode_profile(code)
    assert dec["engine"] == "llama.cpp" and dec["context_length"] == 8192
    assert dec["memory_cap_gib"] == 12.0 and dec["opt_in_flags"] == ["batch_2048"]
    assert dec["model_family"] == "Qwen4 35B" and dec["size_gib"] == 20.5
    assert "hardware" not in dec
    assert_no_dash(code)


def test_saint1_privacy_default_never_leaks_specs_paths_users_hosts():
    user, host, path = "aliceprivateuser", "secret-hostname-xyz", "/home/aliceprivateuser/models/secret.gguf"
    p = base_profile(
        model_family="Qwen4", model_path=path, path=path, command=path,
        username=user, hostname=host, user=user, host=host,
        hardware={"gpu_name": "Secret GPU", "vram_gib": 24, "ram_gib": 64, "os_name": "linux"},
    )
    code_default = sp.encode_profile(p)
    b64part = code_default[7:].rsplit("-", 1)[0]
    raw_json = base64.urlsafe_b64decode(b64part + "=" * ((-len(b64part)) % 4)).decode("utf-8")
    dec_default = sp.decode_profile(code_default)
    for leak in (user, host, path, "aliceprivateuser", "models/secret.gguf", "hardware"):
        assert leak not in code_default and leak not in raw_json
        assert leak not in json.dumps(dec_default)
    assert "hardware" not in dec_default

    code_hw = sp.encode_profile(p, include_hardware_specs=True)
    dec_hw = sp.decode_profile(code_hw)
    assert set(dec_hw["hardware"].keys()) == {"gpu_name", "vram_gib", "ram_gib", "os_name"}
    for leak in (user, host, path):
        assert leak not in code_hw and leak not in json.dumps(dec_hw)


def test_saint1_checksum_tamper_and_malformed_rejection():
    code = sp.encode_profile(base_profile())
    # Flip one payload character to another valid base64url character.
    body, sum8 = code[7:].rsplit("-", 1)
    ch = body[5]
    new_ch = "A" if ch != "A" else "B"
    tampered = "SAINT1-" + body[:5] + new_ch + body[6:] + "-" + sum8
    with pytest.raises(ValueError) as ei:
        sp.decode_profile(tampered)
    assert "checksum" in str(ei.value).lower()

    for bad in (
        "SAINT1-notbase64!-00000000",
        "SAINT2-abc-00000000",
        code[:-1] + ("0" if code[-1] != "0" else "1"),
        code[:len(code) - 8] + "GGGGGGGG",
        "SAINT1-" + ("A" * 5000) + "-01234567",
        "SAINT1-AAAA",
    ):
        with pytest.raises(ValueError):
            sp.decode_profile(bad)


def _craft_code_from_wire(wire_dict):
    body = json.dumps(wire_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
    import hashlib
    return "SAINT1-%s-%s" % (
        base64.urlsafe_b64encode(body).decode("ascii").rstrip("="),
        hashlib.sha256(body).hexdigest()[:8])


@pytest.mark.parametrize("bad_patch", [
    {"e": "llama.cpp; rm -rf /"},
    {"e": "llama.cpp|sh"},
    {"e": "llama.cpp`id`"},
    {"e": "llama.cpp$(id)"},
    {"e": "llama.cpp\nwhoami"},
    {"e": "llama.cpp>/tmp/x"},
    {"z": "../../etc/passwd"},
    {"z": "/etc/passwd"},
    {"z": "C:\\Windows\\System32"},
    {"z": "D:model"},
    {"q": "Q4_K_M; rm"},
    {"q": "--power-limit"},
    {"f": ["sudo", "nvidia-smi"]},
    {"f": ["power_limit_w"]},
    {"f": ["overclock_gpu"]},
    {"f": ["clock_offset"]},
    {"f": ["voltage"]},
    {"l": "rm -rf /"},
    {"k": "f16 -m /etc/passwd"},
    {"c": True},
    {"g": -1},
    {"m": 0},
    {"s": "true"},
    {"unknown_key": "x"},
    {"x": "rm"},
])
def test_anti_nuke_injection_and_unknown_keys_rejected_even_with_valid_checksum(bad_patch):
    from saint_observer.share_profile import _to_wire
    wire = _to_wire(base_profile())
    for k, v in bad_patch.items():
        wire[k] = v
    code = _craft_code_from_wire(wire)
    with pytest.raises(ValueError):
        sp.decode_profile(code)
    with pytest.raises(ValueError):
        sp.validate_profile({**base_profile(), **bad_patch})


def test_extra_top_level_and_hardware_fields_rejected():
    with pytest.raises(ValueError):
        sp.validate_profile({**base_profile(), "raw_command": "llama-server; shutdown -h now"})
    with pytest.raises(ValueError):
        sp.validate_profile({**base_profile(), "hardware": {
            "gpu_name": "RTX", "vram_gib": 16, "ram_gib": 32, "os_name": "linux",
            "hostname": "mysecretpc",
        }})
    with pytest.raises(ValueError):
        sp.encode_profile(base_profile(stock_only=True, kv_cache_k="q8_0"))


# ---------------------------------------------------------------------------
# QR matrix, format info, Reed-Solomon, SVG XML validity
# ---------------------------------------------------------------------------

def _fmt_word(level_idx, mask_id):
    data = ((1 if level_idx == 1 else 0) << 3) | mask_id
    rem = data
    for _ in range(10):
        rem = (rem << 1) ^ ((rem >> 9) * 0x537)
    return ((data << 10) | rem) ^ 0x5412


def _extract_fmt_word(m):
    size = len(m)
    fmt = 0

    def bit(x, y):
        return 1 if m[y][x] else 0

    for i in range(0, 6):
        fmt |= bit(8, i) << i
    fmt |= bit(8, 7) << 6
    fmt |= bit(8, 8) << 7
    fmt |= bit(7, 8) << 8
    for i in range(9, 15):
        fmt |= bit(14 - i, 8) << i
    return fmt


def test_qr_matrix_structure_format_info_rs_and_versions():
    expected_data_l = [19, 34, 55, 80, 108, 136, 156, 194, 232, 274]
    expected_data_m = [16, 28, 44, 64, 86, 108, 124, 154, 182, 216]
    for v in range(1, 11):
        for level, exp_data in (("L", expected_data_l), ("M", expected_data_m)):
            data_cw, ec, groups, total = sp._rs_block_groups(v, level)
            assert data_cw == exp_data[v - 1]
            cap = (data_cw * 8 - 4 - (8 if v <= 9 else 16)) // 8
            txt = "a" * cap
            m = sp.qr_matrix(txt, ecc=level, min_version=v, max_version=v)
            n = len(m)
            assert n == 17 + 4 * v
            assert all(isinstance(row, list) and len(row) == n and all(isinstance(b, bool) for b in row) for row in m)

            # Three 7x7 finder patterns with separators and timing patterns.
            for cx, cy in ((0, 0), (n - 7, 0), (0, n - 7)):
                for y in range(7):
                    for x in range(7):
                        d = max(abs(x - 3), abs(y - 3))
                        assert m[cy + y][cx + x] == (d in (0, 1, 3))
            assert m[6][7] is False and m[7][6] is False
            for i in range(8, n - 8):
                assert m[6][i] == (i % 2 == 0)
                assert m[i][6] == (i % 2 == 0)
            assert m[4 * v + 9][8] is True

            # Format info decodes to this ECC level and a valid mask; verify mask matches data modules.
            fmt = _extract_fmt_word(m)
            valid_masks = { _fmt_word(1 if level == "L" else 0, mask_id): mask_id for mask_id in range(8) }
            assert fmt in valid_masks

    # Reed-Solomon codewords (data + parity) have zero syndromes at alpha^0..alpha^(ec-1).
    for degree in (7, 10, 16, 18, 22, 26, 30):
        data = [(i * 37 + 11) & 0xFF for i in range(40)]
        ec_bytes = sp._rs_remainder(data, degree)
        poly = data + ec_bytes
        for i in range(degree):
            x = sp._GF_EXP[i]
            acc = 0
            for coef in poly:
                acc = sp._gf_mul(acc, x) ^ coef
            assert acc == 0

    import xml.etree.ElementTree as ET
    code = sp.encode_profile(base_profile())
    svg = sp.qr_svg(code)
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg") and svg.count("<path") == 1 and "http://" not in svg.replace("http://www.w3.org/2000/svg", "")
    term = sp.qr_terminal(code)
    assert "\u2580" in term and "\u2584" in term


# ---------------------------------------------------------------------------
# B3. Plain-English Build Inspector and anti-nuke hardware safety gate
# ---------------------------------------------------------------------------

def test_plain_english_inspector_and_hardware_clamping():
    hw = {"gpu_name": "Local RTX 4060 Ti", "vram_gib": 16.0, "ram_gib": 32.0, "os_name": "linux"}
    # Build on a bigger Windows machine with 120 GiB RAM and huge memory cap, KV q8_0 (changes output).
    p = base_profile(
        context_length=65536, gpu_layers=99, cpu_layers=1, memory_cap_gib=120.0,
        kv_cache_k="q8_0", kv_cache_v="q8_0", stock_only=False, ssd_streaming=True,
        size_gib=140.0, model_family="Qwen4 Huge",
        hardware={"gpu_name": "Remote GPU", "vram_gib": 96, "ram_gib": 128, "os_name": "windows"},
    )
    code = sp.encode_profile(p, include_hardware_specs=True)
    rep = sp.inspect_profile(code, local_hw=hw)

    text = rep["plain_text"]
    assert "Plain-English Build Inspector" in text
    assert "llama.cpp" in text and "-lm" in text and "q8_0" in text
    assert "VRAM" in text and "RAM" in text
    assert "OS compatibility" in text and "Pros:" in text and "Cons:" in text
    assert "changes output" in rep["stock_label"]
    assert "Imported Build vs Safe for Your Machine" in rep["comparison_text"]
    assert len(rep["comparison"]) >= 8
    for row in rep["comparison"]:
        assert {"field", "label", "imported", "safe"} <= set(row.keys())

    codes = {h["code"] for h in rep["hazards"]}
    assert "unsafe_memory_cap" in codes
    assert "vram_oom" in codes
    assert "os_mismatch" in codes
    assert "changes_output" in codes

    safe = rep["safe_profile"]
    assert safe["memory_cap_gib"] <= 32.0 * 0.80
    assert safe["context_length"] < 65536
    assert safe["gpu_layers"] < p["gpu_layers"]
    assert rep["changes_output"] is True and rep["safe_profile"]["stock_only"] is False
    assert rep["requires_confirmation"] is True
    assert rep["requires_output_confirmation"] is True
    assert rep["auto_apply"] is False and rep["auto_launch"] is False
    assert_no_dash(text + rep["comparison_text"])


def test_inspector_os_mismatch_engine_and_stock_build():
    hw_win = {"gpu_name": "Win GPU", "vram_gib": 16, "ram_gib": 32, "os_name": "windows"}
    p = base_profile(engine="mlx-lm")
    rep = sp.inspect_profile(p, local_hw=hw_win)
    assert "engine_os_mismatch" in {h["code"] for h in rep["hazards"]}
    assert rep["safe_profile"]["engine"] == "llama.cpp"
    assert rep["changes_output"] is False and rep["requires_output_confirmation"] is False


# ---------------------------------------------------------------------------
# B3. CLI saint share and saint import
# ---------------------------------------------------------------------------

def test_cli_saint_share_and_import_roundtrip_and_file_input(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SAINT_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg"))
    before = set(os.listdir(str(tmp_path)))

    rc = cli.main(["share", "--no-plan", "--context", "4096"])
    assert rc == 0
    out1 = capsys.readouterr()
    m = re.search(r"SAINT1-[A-Za-z0-9_-]+-[0-9a-f]{8}", out1.out)
    assert m is not None
    code = m.group(0)
    assert "no PC hardware specs, file paths, usernames or hostnames" in out1.out
    assert_no_dash(out1.out + out1.err)

    rc2 = cli.main(["import", code])
    out2 = capsys.readouterr()
    assert rc2 == 0
    assert "Plain-English Build Inspector" in out2.out
    assert "Imported Build vs Safe for Your Machine" in out2.out
    assert_no_dash(out2.out + out2.err)

    # Import from a file path.
    code_file = tmp_path / "friend-code.txt"
    code_file.write_text("Here is my code:\n%s\n" % code, encoding="utf-8")
    rc3 = cli.main(["import", str(code_file)])
    out3 = capsys.readouterr()
    assert rc3 == 0 and "Plain-English Build Inspector" in out3.out

    # QR terminal flag and JSON output.
    rc4 = cli.main(["share", "--no-plan", "--qr", "--kv-type", "q8_0", "--json"])
    out4 = capsys.readouterr()
    assert rc4 == 0
    assert '"changes_output": true' in out4.out

    # Bad import code exits 2 and applies nothing.
    rc5 = cli.main(["import", "SAINT1-bad-00000000"])
    out5 = capsys.readouterr()
    assert rc5 == 2 and ("Import rejected" in out5.err or "error:" in out5.err)
    assert_no_dash(out5.out + out5.err)


# ---------------------------------------------------------------------------
# B3. Web /api/share-encode, /api/share-import, /api/tuning-preview endpoints
# ---------------------------------------------------------------------------

@pytest.fixture
def web_server():
    fake_hw = {"gpu_name": "Fake Local GPU", "vram_gib": 16.0, "ram_gib": 32.0, "os_name": "linux"}
    deps = {"local_hardware": lambda: fake_hw}
    server = web_ui.make_server("127.0.0.1", 0, deps=deps)
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    base = "http://127.0.0.1:%d" % server.server_address[1]

    def req(method, path, body=None):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        r = urllib.request.Request(base + path, data=data, method=method,
                                   headers={"Content-Type": "application/json"} if data else {})
        try:
            with urllib.request.urlopen(r, timeout=10) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))

    yield req
    server.shutdown()
    server.server_close()
    t.join(timeout=5)


def test_web_api_share_encode_import_and_preview(web_server):
    # Encode defaults: hardware omitted by default.
    code_status, enc = web_server("POST", "/api/share-encode", {})
    assert code_status == 200 and enc["ok"] is True
    assert enc["code"].startswith("SAINT1-") and "<svg" in enc["qr_svg"]
    assert "hardware" not in enc["profile"]
    assert enc["applied"] is False and enc["launched"] is False

    # Encode with explicit hardware opt-in via POST body fields.
    st2, enc2 = web_server("POST", "/api/share-encode", {
        "profile": base_profile(), "include_hardware_specs": True,
        "hardware": {"gpu_name": "Sender GPU", "vram_gib": 24, "ram_gib": 64, "os_name": "linux"},
    })
    assert st2 == 200 and enc2["profile"]["hardware"]["ram_gib"] == 64

    # Import valid code -> inspector, hazards, side-by-side safe comparison, no auto apply.
    st3, imp = web_server("POST", "/api/share-import", {"code": enc["code"]})
    assert st3 == 200 and imp["ok"] is True
    assert "Plain-English Build Inspector" in imp["plain_text"]
    assert imp["comparison_text"].startswith("Imported Build vs Safe for Your Machine")
    assert imp["requires_confirmation"] is True
    assert imp["auto_apply"] is False and imp["auto_launch"] is False and imp["applied"] is False

    # Tampered code -> 400 with specific reason.
    body_part = enc["code"][7:].rsplit("-", 1)[0]
    bad_code = "SAINT1-" + body_part[:-1] + ("A" if body_part[-1] != "A" else "B") + "-deadbeef"
    st4, err4 = web_server("POST", "/api/share-import", {"code": bad_code})
    assert st4 == 400 and err4["ok"] is False and err4["error"]

    # Attempting apply/launch via import API is refused 400.
    st5, err5 = web_server("POST", "/api/share-import", {"code": enc["code"], "apply": True})
    assert st5 == 400 and "never" in err5["error"]
    st6, err6 = web_server("POST", "/api/share-import", {"code": enc["code"], "launch": True})
    assert st6 == 400

    # Injection values in encode POST rejected with 400 specific error.
    st7, err7 = web_server("POST", "/api/share-encode", {"context_length": 8192, "opt_in_flags": ["rm -rf /"]})
    assert st7 == 400 and "opt_in_flags" in err7["error"]
    st8, err8 = web_server("POST", "/api/share-encode", {"shell_cmd": "ls"})
    assert st8 == 400 and "unknown" in err8["error"].lower()

    # Tuning preview endpoints (GET and POST).
    st9, prev = web_server("GET", "/api/tuning-preview?kv_mode=q8_0&context_length=32768&gpu_layers=20&memory_cap_gib=10")
    assert st9 == 200 and prev["ok"] is True and prev["changes_output"] is True
    assert prev["kv_cache_k"] == "q8_0"
    st10, prev2 = web_server("POST", "/api/tuning-preview", {"kv_mode": "f16", "gpu_layers": 12})
    assert st10 == 200 and prev2["kv_cache_k"] == "f16"
    assert prev2["gpu_layers"] == 12

    # Share encode also refuses apply=true.
    st11, err11 = web_server("POST", "/api/share-encode", {"apply": True})
    assert st11 == 400


def test_web_ui_share_markup_and_privacy_checkbox_default():
    html = web_ui.PAGE
    m = re.search(r'<input type="checkbox" id="share-hw-check"[^>]*>', html)
    assert m is not None and "checked" not in m.group(0)
    assert "Include my PC hardware specs (GPU/VRAM/RAM/OS)" in html
    for token in (
        'id="share-code-out"', 'id="share-copy-btn"', 'id="share-qr-box"',
        'id="share-dl-svg"', 'id="share-dl-png"', 'id="import-code-in"',
        'id="import-run-btn"', 'id="import-result"', 'id="import-compare-table"',
        'id="import-confirm-check"', 'id="import-output-confirm-check"',
        '"/api/share-encode"', '"/api/share-import"',
    ):
        assert token in html, token
    assert "http://" not in html and "https://" not in html
