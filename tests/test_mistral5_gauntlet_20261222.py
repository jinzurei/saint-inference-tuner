"""Mistral 5 sparse-fixture gauntlet regressions (A1-A5, smaller quant, Part B).

Fixtures here are self-contained sparse GGUF v3 headers (logical tens of GiB,
almost zero disk blocks) under pytest tmp_path. Nothing is ever deleted.
"""
import io
import json
import os
import struct
import types

import pytest

from saint_observer import (
    autofit, ascend, ascend_summary, cli_ui, engine_recommender, gguf_bytes,
    oslayer, share_profile as sp, terminal_studio as ts,
)

GIB = float(1 << 30)
MIB = float(1 << 20)
NO_DASH = ("\u2014", "\u2013")
LAPLACE_HW = {"vram_gib": 15.93, "ram_gib": 14.72, "gpu_name": "RTX 5060 Ti", "os_name": "linux"}
LAPLACE_MACHINE = {"gpu_name": "NVIDIA GeForce RTX 5060 Ti", "vram_mb": 16311.0, "ram_mb": 15078.0}
LINUX_SENSOR = {"os": "linux", "features": {}}
SPEC_DIR = "/home/jin/saint-update2-20261210-1905/mistral5-spec-20261222/models"


def _no_dash(text):
    for d in NO_DASH:
        assert d not in text


def _write_sparse_moe_gguf(path, expert_total_gib, nonexpert_gib=2.0625,
                           file_type=15, kv_heads=8):
    """Write a valid sparse GGUF header whose logical expert bytes match."""
    exp_layer_bytes = int(round(expert_total_gib * GIB / 48.0))
    n_blocks = exp_layer_bytes // 144  # Q4_K ggml type 12: 256 el, 144 B
    assert n_blocks * 144 == exp_layer_bytes
    nonexp_bytes = int(round(nonexpert_gib * GIB))
    nonexp_elems = nonexp_bytes // 4  # F32 type 0: 4 B per element
    assert nonexp_elems * 4 == nonexp_bytes

    tensors = [("nonexpert.weight", 1, [nonexp_elems], 0, 0)]
    off = nonexp_bytes
    for i in range(48):
        tensors.append(("blk.%d.ffn_gate_exps.weight" % i, 2, [256, n_blocks], 12, off))
        off += exp_layer_bytes
    total_data = off

    buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 8))
    for key, val in (("general.file_type", file_type),
                     ("mistral5.block_count", 48),
                     ("mistral5.attention.head_count_kv", kv_heads),
                     ("mistral5.attention.key_length", 128),
                     ("mistral5.expert_count", 128),
                     ("mistral5.expert_used_count", 8)):
        kb = key.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, val)
    for key, val in (("general.architecture", "mistral5"),
                     ("general.name", "Mistral-5-Nano-95B-A6B")):
        kb, vb = key.encode("utf-8"), val.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb + struct.pack("<IQ", 8, len(vb)) + vb
    for name, nd, dims, gt, offset in tensors:
        nb = name.encode("utf-8")
        buf += struct.pack("<Q", len(nb)) + nb
        buf += struct.pack("<I", nd) + b"".join(struct.pack("<Q", d) for d in dims)
        buf += struct.pack("<IQ", gt, offset)
    pad = (32 - (len(buf) % 32)) % 32
    buf += b"\x00" * pad
    with open(str(path), "wb") as fh:
        fh.write(bytes(buf))
        fh.truncate(len(buf) + total_data)
    return str(path)


def _studio_summary(model_path, cpu_layers=None, hw=None):
    out = io.StringIO()
    args = types.SimpleNamespace(
        model=model_path, summary=True, json=False, export_spec=False,
        include_hardware=False, technical=False, qr=False,
        memory_cap_gib=None, gpu_layers=None, cpu_layers=cpu_layers,
        quant_label=None, engine=None, ssd_streaming=False,
        load_mode=None, kv_type=None, context=None, moe=None,
        dirs=None, no_scan=True, scan_models=False, interactive_scan=False,
        vram_gib=None, ram_gib=None)
    rc = ts.cmd_studio(args, out=out, err=out,
                       sensor=dict(LINUX_SENSOR),
                       local_hw=dict(hw or LAPLACE_HW))
    assert rc == 0
    return out.getvalue()


# ---------------------------------------------------------------------------
# A1: Studio MoE default comes from Ascend fit/SSD-streaming math
# ---------------------------------------------------------------------------

def test_a1_studio_default_moe_split_no_oom_hazard_and_user_override(tmp_path):
    q4 = _write_sparse_moe_gguf(
        tmp_path / "Mistral-5-Nano-95B-A6B-Q4_K_M.gguf", expert_total_gib=60.75)
    q2 = _write_sparse_moe_gguf(
        tmp_path / "Mistral-5-Nano-95B-A6B-Q2_K.gguf", expert_total_gib=35.4375)

    text_q4 = _studio_summary(q4)
    text_q2 = _studio_summary(q2)
    for text, expected in ((text_q4, 39), (text_q2, 33)):
        _no_dash(text)
        assert "--n-cpu-moe %d, -ngl 99" % expected in text
        assert "OOM HAZARD" not in text
        assert "Speed: SSD-bound (unmeasured" in text
    assert "--n-cpu-moe 39" in text_q4
    assert "--n-cpu-moe 33" in text_q2

    override = _studio_summary(q4, cpu_layers=14)
    assert "--n-cpu-moe 14, -ngl 99" in override


def test_a1_studio_sparse_default_equals_autofit_ssd_plan(tmp_path):
    p = _write_sparse_moe_gguf(
        tmp_path / "Mistral-5-Nano-95B-A6B-Q4_K_M.gguf", expert_total_gib=60.75)
    facts = autofit.model_facts_from_gguf(p)
    sp_plan = autofit.ssd_moe_plan(
        facts, vram_total_mib=LAPLACE_HW["vram_gib"] * 1024.0,
        cap_gib=13.0, total_ram_mib=LAPLACE_HW["ram_gib"] * 1024.0)
    session = ts.StudioSession(
        model=p, local_hw=dict(LAPLACE_HW), sensor=dict(LINUX_SENSOR))
    assert session.cpu_layers == sp_plan["split"]["n_cpu_moe"]
    assert session.metrics()["vram_hazard"] is False


@pytest.mark.skipif(not os.path.isfile(os.path.join(SPEC_DIR, "Mistral-5-Nano-95B-A6B-Q4_K_M.gguf")),
                    reason="Laplace Mistral 5 spec fixtures not present")
def test_a1_real_spec_fixtures_match_ascend_ncm():
    q4 = os.path.join(SPEC_DIR, "Mistral-5-Nano-95B-A6B-Q4_K_M.gguf")
    q2 = os.path.join(SPEC_DIR, "Mistral-5-Nano-95B-A6B-Q2_K.gguf")
    assert "--n-cpu-moe 39" in _studio_summary(q4)
    assert "--n-cpu-moe 33" in _studio_summary(q2)
    assert "OOM HAZARD" not in _studio_summary(q4)
    assert "OOM HAZARD" not in _studio_summary(q2)


# ---------------------------------------------------------------------------
# A2: Ascend summary never contradicts SSD streaming plan
# ---------------------------------------------------------------------------

def test_a2_ascend_summary_plain_resident_autofit_and_ssd_plan(tmp_path):
    plan = {
        "machine": {"vram_mb": 16311.0, "ram_mb": 15078.0},
        "memory_cap": {"cap_gib": 13.0, "safe_max_gib": 13.0},
        "autofit_summary": {
            "fits": False, "split": None, "context": None, "n_fitting": 0,
            "over_limit_message": (
                "over the limit: m.gguf does not fit this card and memory "
                "setting in any layout Saint tried"),
        },
        "ssd_moe": {
            "active": True, "triggered_by": ["model exceeds VRAM plus RAM"],
            "expected_speed_label": "SSD-bound (unmeasured)",
            "split": {"n_gpu_moe_layers": 9, "n_cpu_moe": 39},
            "mmap": {"ram_cached_expert_gib": 3.04, "ssd_spill_gib": 46.32},
            "why": "streams cold experts", "pros": "runs huge MoE", "cons": "slow",
        },
        "context_quant": {"current_quant": "Q4_K_M", "contexts": [4096]},
    }
    lines = ascend_summary._placement_summary_lines(plan)
    text = "\n".join(lines)
    _no_dash(text)
    assert "Autofit split: resident auto-fit does not fit" in text
    assert "Plan instead: big-MoE SSD streaming" in text
    assert "layout split unavailable" not in text
    assert "BIG-MoE SSD STREAMING: ACTIVE" in text


# ---------------------------------------------------------------------------
# A3: engine-recommender recommends installed llama.cpp SSD streaming
# ---------------------------------------------------------------------------

def test_a3_engine_recommender_big_moe_ssd_streaming_advice(tmp_path):
    p = _write_sparse_moe_gguf(
        tmp_path / "Mistral-5-Nano-95B-A6B-Q4_K_M.gguf", expert_total_gib=60.75)
    facts = engine_recommender.model_facts_from_gguf(p)
    detected = {
        "llama.cpp": {"engine": "llama.cpp", "installed": True,
                      "binaries": [{"name": "llama-server", "path": "/fake/llama-server"}],
                      "install_hint": None},
        "llama.cpp-crossover": {"engine": "llama.cpp-crossover", "installed": False,
                                "install_hint": "build"},
    }
    res = engine_recommender.recommend(
        LAPLACE_MACHINE, facts, detected=detected, os_sensor=dict(LINUX_SENSOR))
    assert res["choice"]["engine"] == "llama.cpp"
    assert res["choice"]["changes_output"] is False
    ssd = res["ssd_streaming"]
    assert ssd and ssd["active"] is True and ssd["speed_measured"] is False
    assert ssd["n_cpu_moe"] == 39
    assert "mmap" in ssd["flags"] and "--n-cpu-moe" in ssd["flags"]
    assert "SSD-bound" in ssd["speed_label"] and "unmeasured" in ssd["speed_label"]

    text = engine_recommender.render_text(res)
    _no_dash(text)
    assert "advice-only engine choice withheld" not in text
    assert "advice-only engine choice: llama.cpp" in text
    assert "SSD-bound and unmeasured" in text
    assert "Strata v0.2.38" in text
    assert "Basalt 0.9.0" in text
    assert "about 47 GB" in text and "does not fit" in text
    assert "reported, not measured by Saint" in text
    ll_row = next(r for r in res["engine_rows"] if r["engine"] == "llama.cpp")
    assert ll_row["memory_fit"]["verdict"] != "no"


def test_a3_observed_running_fit_verdict_preserved(tmp_path):
    p = _write_sparse_moe_gguf(
        tmp_path / "Mistral-5-Nano-95B-A6B-Q4_K_M.gguf", expert_total_gib=60.75)
    facts = engine_recommender.model_facts_from_gguf(p)
    detected = {"llama.cpp": {"engine": "llama.cpp", "installed": True, "install_hint": None}}
    res = engine_recommender.recommend(
        LAPLACE_MACHINE, facts, detected=detected,
        measured_current={"prompt_tps": 50.0, "decode_tps": 5.0})
    row = next(r for r in res["engine_rows"] if r["engine"] == "llama.cpp")
    assert row["memory_fit"]["verdict"] == "yes"
    assert "running" in row["memory_fit"]["detail"]


def test_a3_engine_recommender_unknown_os_still_withholds(tmp_path):
    p = _write_sparse_moe_gguf(
        tmp_path / "Mistral-5-Nano-95B-A6B-Q4_K_M.gguf", expert_total_gib=60.75)
    facts = engine_recommender.model_facts_from_gguf(p)
    detected = {"llama.cpp": {"engine": "llama.cpp", "installed": True, "install_hint": None}}
    res = engine_recommender.recommend(
        LAPLACE_MACHINE, facts, detected=detected,
        os_sensor={"os": "unknown", "features": {}})
    assert res["choice"]["engine"] is None
    assert res["choice"]["reason"] == oslayer.UNKNOWN_PHRASE
    assert res["ssd_streaming"] is None
    assert oslayer.UNKNOWN_PHRASE in engine_recommender.render_text(res)


def test_a3_engine_recommender_missing_os_sensor_not_overridden(tmp_path):
    p = _write_sparse_moe_gguf(
        tmp_path / "Mistral-5-Nano-95B-A6B-Q4_K_M.gguf", expert_total_gib=60.75)
    facts = engine_recommender.model_facts_from_gguf(p)
    detected = {"llama.cpp": {"engine": "llama.cpp", "installed": True, "install_hint": None}}
    res = engine_recommender.recommend(
        LAPLACE_MACHINE, facts, detected=detected, os_sensor=None)
    assert res["choice"]["engine"] is None
    assert res["choice"]["reason"] == oslayer.UNKNOWN_PHRASE


# ---------------------------------------------------------------------------
# A4: share/import keeps fitting Ascend split, explains changes, no OOM/RAM false alarm
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("expert_gib,expected_ncm", [(60.75, 39), (35.4375, 33)])
def test_a4_share_import_keeps_ascend_split_and_explains_cap(tmp_path, expert_gib, expected_ncm):
    p = _write_sparse_moe_gguf(
        tmp_path / "model.gguf", expert_total_gib=expert_gib)
    plan = {
        "machine": {"vram_mb": 16311.0, "ram_mb": 15078.0},
        "model_selected_info": {"path": p, "size_gib": 62.81 if expert_gib > 50 else 37.5},
        "model_path": p,
        "ssd_moe": {
            "active": True, "model_path": p, "context": 4096,
            "split": {"n_layers": 48, "n_cpu_moe": expected_ncm,
                      "n_gpu_moe_layers": 48 - expected_ncm, "ngl": 99},
        },
        "autofit_summary": {"fits": False, "top": None},
        "context_quant": {"current_quant": "Q4_K_M"},
        "memory_cap": {"cap_gib": 13.0},
    }
    prof = sp.build_profile_from_plan(plan)
    assert prof["cpu_layers"] == expected_ncm
    code = sp.encode_profile(prof)
    rep = sp.inspect_profile(code, local_hw=LAPLACE_HW)
    codes = {h["code"] for h in rep["hazards"]}
    assert "ram_exhaustion" not in codes
    assert "vram_oom" not in codes
    assert rep["safe_profile"]["cpu_layers"] == expected_ncm
    assert rep["flags"] == rep["safe_flags"] or (
        sp.profile_to_flags(rep["safe_profile"]) == rep["safe_flags"])
    if rep["safe_flags"] != rep["flags"]:
        assert "Safe Auto-Adapted Build for your machine changes:" in rep["plain_text"]
    if rep["safe_profile"] != rep["profile"]:
        assert "changes:" in rep["plain_text"]
    _no_dash(rep["plain_text"])

    safe_need = sp.moe_vram_need_gib(
        rep["safe_profile"], 48, rep["safe_profile"]["cpu_layers"])
    assert safe_need <= LAPLACE_HW["vram_gib"] * 0.95


def test_a4_import_still_fixes_true_vram_oom_with_explanation(tmp_path):
    p = _write_sparse_moe_gguf(
        tmp_path / "Mistral-5-Nano-95B-A6B-Q4_K_M.gguf", expert_total_gib=60.75)
    bad = {
        "engine": "llama.cpp", "context_length": 4096, "gpu_layers": 99,
        "cpu_layers": 14, "model_layers": 48, "memory_cap_gib": 13.0,
        "load_mode": "mmap", "kv_cache_k": "f16", "kv_cache_v": "f16",
        "quant_label": "Q4_K_M", "ssd_streaming": True, "stock_only": True,
        "opt_in_flags": [], "expert_gib": 60.75, "nonexpert_gib": 2.0625,
        "size_gib": 62.81,
    }
    rep = sp.inspect_profile(sp.encode_profile(bad), local_hw=LAPLACE_HW)
    safe = rep["safe_profile"]
    assert safe["cpu_layers"] > 14
    assert rep["safe_flags"][rep["safe_flags"].index("--n-cpu-moe") + 1] == str(safe["cpu_layers"])
    assert sp.moe_vram_need_gib(safe, 48, safe["cpu_layers"]) <= LAPLACE_HW["vram_gib"] * 0.95
    assert "Adjusted MoE expert offload" in rep["plain_text"]
    assert "14" in rep["plain_text"] and str(safe["cpu_layers"]) in rep["plain_text"]


# ---------------------------------------------------------------------------
# A5 and smaller quant on disk
# ---------------------------------------------------------------------------

def test_a5_header_file_type_15_is_q4_k_m_even_in_q2_k_filename(tmp_path):
    p = _write_sparse_moe_gguf(
        tmp_path / "Mistral-5-Nano-95B-A6B-Q2_K.gguf", expert_total_gib=35.4375, file_type=15)
    assert gguf_bytes.quant_for_file(p) == "Q4_K_M"
    assert gguf_bytes.quant_label(15, "x-Q2_K.gguf") == "Q4_K_M"
    assert gguf_bytes.quant_label(10, "x-Q4_K_M.gguf") == "Q2_K"


def test_smaller_quant_suggested_only_below_usable_speed_and_opt_in(tmp_path):
    q4 = _write_sparse_moe_gguf(
        tmp_path / "Mistral-5-Nano-95B-A6B-Q4_K_M.gguf", expert_total_gib=60.75)
    _write_sparse_moe_gguf(
        tmp_path / "Mistral-5-Nano-95B-A6B-Q2_K.gguf", expert_total_gib=35.4375)
    cands = autofit.smaller_quant_files_on_disk(q4)
    assert len(cands) == 1 and cands[0]["quant"] == "Q2_K"

    slow = autofit.smaller_quant_suggestion_line(q4, nvme_upper_tps=1.13)
    assert slow is not None
    assert "changes output" in slow and "opt-in" in slow
    assert "Q2_K" in slow and "never switches files without your opt-in" in slow
    assert autofit.smaller_quant_suggestion_line(q4, nvme_upper_tps=4.0) is None
    _no_dash(slow)


# ---------------------------------------------------------------------------
# Part B: bare menu intro wraps to terminal width on an 80-column terminal
# ---------------------------------------------------------------------------

def test_part_b_menu_intro_wrapped_at_80_columns(monkeypatch):
    class TtyStringIO(io.StringIO):
        encoding = "utf-8"

        def isatty(self):
            return True

    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setenv("LINES", "50")
    out = TtyStringIO()
    ui = cli_ui.CliUi(stdin=TtyStringIO("4\n"), stdout=out, stderr=out, is_tty=True)
    ui.build_plan = lambda: {}
    ui.render_simple = lambda plan: "Saint CLI UI - Simple view\nMock body"
    assert ui.run() == 0
    lines = out.getvalue().splitlines()
    intro_lines = [l for l in lines if l.startswith(("Linux is verified live", "unit-tested", "default; every changes"))]
    assert len(intro_lines) >= 2
    for l in intro_lines:
        assert len(l) <= 80
    joined = " ".join(intro_lines)
    assert joined == (
        "Linux is verified live; runnable macOS and Windows commands are built and unit-tested, with live GPU benchmarks post-release. "
        "Stock weights stay the default; every changes output option is opt-in.")
    for l in lines:
        if l.startswith(("╔", "║", "╚")):
            assert len(l) <= 80
