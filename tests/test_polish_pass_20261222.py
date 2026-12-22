"""Focused tests for the Dec 22 polish pass: Q6_K balance labels and MoE wording.

Pure CPU tests; no server, model load, or network access.
"""
import io
from saint_observer import (
    ascend_summary, autofit, context_quant, oslayer, share_profile,
    terminal_studio as ts, web_ui,
)

EM_DASH = "\u2014"
EN_DASH = "\u2013"


def _assert_no_dashes(text):
    assert EM_DASH not in text and EN_DASH not in text


def _moe_facts():
    gib = float(1 << 30)
    return {
        "name": "synthetic-qwen4-Q4_K_M.gguf",
        "path": "synthetic-qwen4-Q4_K_M.gguf",
        "file_bytes": 20.2 * gib,
        "other_bytes": 4.0 * gib,
        "quant_label": "Q4_K_M",
        "layers": [{"index": i, "expert_bytes": 0.32 * gib, "passes": 1}
                   for i in range(40)],
        "kv": {"layers": 40, "kv_heads": 4, "head_dim": 128},
        "moe": True,
        "is_moe": True,
    }


def _linux_sensor():
    return oslayer.detect(
        platform_system="Linux", machine="x86_64", env={},
        which=lambda n: "/usr/bin/nvidia-smi" if n == "nvidia-smi" else None,
        read_text=lambda p: None)


def test_q6_k_appears_in_autofit_balance_with_cliff_and_changes_output():
    plan = autofit.plan(_moe_facts(), 15901, 13, total_ram_mib=15078)
    ctxq = plan["context_quant"]
    assert "Q6_K" in ctxq["quants"]
    q6_rows = [r for r in ctxq["candidates"] if r["quant"] == "Q6_K"]
    assert len(q6_rows) == len(ctxq["contexts"])
    assert all(r["changes_output"] is True for r in q6_rows)
    assert ctxq["stock_recommendation"]["quant"] == "Q4_K_M"
    assert ctxq["stock_recommendation"]["changes_output"] is False

    lines = autofit.render_plan(plan)
    text = "\n".join(lines)
    _assert_no_dashes(text)
    assert "dynamic context vs quant balance" in text
    q6_lines = [l for l in lines if "Q6_K @" in l]
    assert len(q6_lines) == len(ctxq["contexts"])
    for line in q6_lines:
        assert "changes output" in line
        assert ("cliff" in line.lower() or "slowdown" in line.lower()
                or "fast side" in line.lower())
    assert any("Q6_K" in l and ("slowdown" in l.lower() or "cliff" in l.lower())
               and ("CPU" in l or "context" in l) for l in lines)


def test_q6_k_balance_labels_track_current_stock_quant():
    res = context_quant.balance_context_quant(
        _moe_facts(), vram_mib=15901, cap_gib=13, ram_mib=15078,
        current_quant="Q4_K_M")
    for row in res["candidates"]:
        if row["quant"] == "Q6_K":
            assert row["changes_output"] is True
            assert "changes output" in row["weight_quant_note"]
            assert row["cliff"] or row["decode_slowdown"] or row["fast_side"]
    same_q = context_quant.balance_context_quant(
        _moe_facts(), vram_mib=15901, cap_gib=13, ram_mib=15078,
        current_quant="Q6_K")
    q6_lines = [l for l in context_quant.render_context_quant(same_q)
                if "Q6_K @" in l]
    assert q6_lines
    assert all("stock quant file" in l for l in q6_lines)


def test_studio_moe_stock_badge_and_render_no_exact_output_claim():
    sensor = _linux_sensor()
    session = ts.StudioSession(
        model="/models/moe.gguf", is_moe=True, model_layers=40,
        size_gib=20.0, quant_label="Q4_K_M", native_quant="Q4_K_M",
        context=4096, kv_type="f16", cpu_layers=14,
        local_hw={"gpu_name": "Test GPU", "vram_gib": 15.6, "ram_gib": 14.7},
        sensor=sensor)
    badge = session.output_badge()
    assert "exact same output" not in badge
    assert "stock weights" in badge.lower() and "f16 KV" in badge
    assert session.changes_output() is False

    text = session.render(unicode_ok=False)
    _assert_no_dashes(text)
    assert "exact same output" not in text
    assert share_profile.MOE_PLACEMENT_NOTE in text
    assert "--n-cpu-moe" in text and "floating-point" in text
    assert "GPU" in share_profile.MOE_PLACEMENT_NOTE and "CPU" in share_profile.MOE_PLACEMENT_NOTE

    manifest = session.manifest()
    assert "exact same output" not in manifest["output_status"]
    assert manifest["changes_output"] is False


def test_share_import_and_web_and_ascend_summary_moe_wording():
    prof = share_profile.default_share_profile(
        {"gpu_name": "GPU", "vram_gib": 16.0, "ram_gib": 16.0, "os_name": "linux"})
    prof.update({"context_length": 4096, "gpu_layers": 38, "cpu_layers": 14,
                 "kv_cache_k": "f16", "kv_cache_v": "f16",
                 "load_mode": "mmap", "model_layers": 40})
    hw = {"gpu_name": "GPU", "vram_gib": 16.0, "ram_gib": 15.0, "os_name": "linux"}
    rep = share_profile.inspect_profile(prof, local_hw=hw)
    assert "no output change" not in rep["stock_label"]
    assert "changes output" not in rep["stock_label"]
    import json
    blob = json.dumps(rep)
    _assert_no_dashes(blob)
    assert share_profile.MOE_PLACEMENT_NOTE in rep["plain_text"]
    assert "GPU vs CPU" in rep["plain_text"] or "floating-point" in rep["plain_text"]

    prev = web_ui.tuning_preview({"kv_mode": "f16", "context_length": 4096,
                                  "gpu_layers": 26, "cpu_layers": 14},
                                 local_hw=hw)
    assert prev["changes_output"] is False
    assert prev["badge"] == "Stock (stock weights + f16 KV)"
    assert "no output change" not in json.dumps(prev)
    assert share_profile.MOE_PLACEMENT_NOTE in prev["cons"]
    assert "tokens are unchanged" not in prev["why"]


def test_ascend_summary_placement_lines_drop_lossless_claim():
    plan = {
        "machine": {"vram_mb": 15901, "ram_mb": 15078},
        "memory_cap": {"cap_gib": 13.0, "safe_max_gib": 13.0},
        "autofit_summary": {"fits": True, "context": 4096, "split": "25 GPU / 15 CPU"},
        "context_quant": {"current_quant": "Q4_K_M",
                          "stock_recommendation": {"quant": "Q4_K_M", "context": 4096,
                                                   "gpu_layers": 25, "cpu_layers": 15}},
        "sections": {},
    }
    lines = ascend_summary._placement_summary_lines(plan)
    text = "\n".join(lines)
    _assert_no_dashes(text)
    assert "Memory and placement (stock weights and f16 KV defaults):" in lines[0]
    assert "lossless" not in text.lower()
    assert share_profile.MOE_PLACEMENT_NOTE in text


def test_studio_dense_vs_moe_split_badge_wording(capsys):
    from saint_observer import cli

    sensor = _linux_sensor()
    hw = {"gpu_name": "Test GPU", "vram_gib": 15.9, "ram_gib": 32.0}
    dense = ts.StudioSession(
        model="/models/Qwen3-8B-Q4_K_M.gguf", is_moe=False, model_layers=36,
        size_gib=4.68, quant_label="Q4_K_M", native_quant="Q4_K_M",
        context=4096, kv_type="f16", local_hw=hw, sensor=sensor)
    assert dense.output_badge() == ts.STOCK_BADGE
    assert dense.output_badge() == "STOCK: stock weights and f16 KV"
    assert "greedy output not guaranteed" not in dense.output_badge()
    dense_text = dense.render(unicode_ok=False)
    _assert_no_dashes(dense_text)
    assert "Output badge: STOCK: stock weights and f16 KV" in dense_text
    assert "greedy output not guaranteed" not in dense_text
    assert share_profile.MOE_PLACEMENT_NOTE not in dense_text
    dense_manifest = dense.manifest()
    assert dense_manifest["output_status"] == "stock weights and f16 KV"
    assert dense_manifest["placement_output_note"] is None

    moe = ts.StudioSession(
        model="/models/Qwen4-MoE-Q4_K_M.gguf", is_moe=True, model_layers=40,
        size_gib=20.0, quant_label="Q4_K_M", native_quant="Q4_K_M",
        context=4096, kv_type="f16", cpu_layers=14, local_hw=hw, sensor=sensor)
    assert moe.has_cpu_moe_split() is True
    assert moe.output_badge() == ts.MOE_STOCK_BADGE
    assert moe.output_badge() == (
        "STOCK: stock weights and f16 KV (greedy output not guaranteed)")
    moe_text = moe.render(unicode_ok=False)
    _assert_no_dashes(moe_text)
    assert "Output badge: " + ts.MOE_STOCK_BADGE in moe_text
    assert share_profile.MOE_PLACEMENT_NOTE in moe_text
    moe_manifest = moe.manifest()
    assert "greedy output not guaranteed" in moe_manifest["output_status"]
    assert moe_manifest["placement_output_note"] == share_profile.MOE_PLACEMENT_NOTE

    moe_no_split = ts.StudioSession(
        model="/models/Qwen4-MoE-Q4_K_M.gguf", is_moe=True, model_layers=40,
        size_gib=20.0, quant_label="Q4_K_M", native_quant="Q4_K_M",
        context=4096, kv_type="f16", cpu_layers=0, local_hw=hw, sensor=sensor)
    assert moe_no_split.has_cpu_moe_split() is False
    assert moe_no_split.output_badge() == ts.STOCK_BADGE
    assert share_profile.MOE_PLACEMENT_NOTE not in moe_no_split.render(unicode_ok=False)
    assert moe_no_split.manifest()["placement_output_note"] is None

    moe_quant_opt_in = ts.StudioSession(
        model="/models/Qwen4-MoE.gguf", is_moe=True, model_layers=40,
        size_gib=20.0, quant_label="Q8_0", native_quant="Q4_K_M",
        context=4096, kv_type="f16", cpu_layers=14, local_hw=hw, sensor=sensor)
    assert moe_quant_opt_in.output_badge() == ts.OPT_IN_BADGE

    rc = cli.main([
        "studio", "--model", "/models/Qwen3-8B-Q4_K_M.gguf", "--dense",
        "--summary", "--no-scan", "--vram-gib", "15.9", "--ram-gib", "32",
    ])
    assert rc == 0
    dense_cli = capsys.readouterr().out
    assert "Output badge: " + ts.STOCK_BADGE in dense_cli
    assert "greedy output not guaranteed" not in dense_cli

    rc = cli.main([
        "studio", "--model", "/models/Qwen4-MoE.gguf", "--moe",
        "--cpu-layers", "14", "--summary", "--no-scan",
        "--vram-gib", "15.9", "--ram-gib", "32",
    ])
    assert rc == 0
    moe_cli = capsys.readouterr().out
    assert "Output badge: " + ts.MOE_STOCK_BADGE in moe_cli
    assert share_profile.MOE_PLACEMENT_NOTE in moe_cli


def test_share_import_and_ascend_dense_caveat_scope():
    hw = {"gpu_name": "GPU", "vram_gib": 16.0, "ram_gib": 16.0, "os_name": "linux"}
    base = share_profile.default_share_profile(hw)
    base.update({"context_length": 4096, "gpu_layers": 32, "cpu_layers": 0,
                 "kv_cache_k": "f16", "kv_cache_v": "f16",
                 "load_mode": "mmap", "model_layers": 32})
    dense_rep = share_profile.inspect_profile(base, local_hw=hw)
    assert "CPU MoE placement" not in dense_rep["stock_label"]
    assert share_profile.MOE_PLACEMENT_NOTE not in dense_rep["plain_text"]
    assert "greedy output" not in dense_rep["plain_text"]
    assert "CPU MoE expert placement" not in dense_rep["plain_text"]

    dense_enc = web_ui.encode_share_response(
        dict(base, engine="llama.cpp"), local_hw=hw)
    assert "CPU MoE placement" not in dense_enc["stock_label"]

    moe_split = dict(base, model_layers=40, gpu_layers=99, cpu_layers=14,
                     expert_gib=11.0)
    moe_rep = share_profile.inspect_profile(moe_split, local_hw=hw)
    assert "CPU MoE placement can change greedy output" in moe_rep["stock_label"]
    assert share_profile.MOE_PLACEMENT_NOTE in moe_rep["plain_text"]
    moe_enc = web_ui.encode_share_response(moe_split, local_hw=hw)
    assert "CPU MoE placement can change greedy output" in moe_enc["stock_label"]

    moe_unsplit = dict(moe_split, cpu_layers=0)
    moe_unsplit_rep = share_profile.inspect_profile(moe_unsplit, local_hw=hw)
    assert "greedy output" not in moe_unsplit_rep["stock_label"]
    assert share_profile.MOE_PLACEMENT_NOTE not in moe_unsplit_rep["plain_text"]

    dense_plan = {
        "machine": {"vram_mb": 16000, "ram_mb": 32000},
        "autofit_summary": {"fits": True, "split": "32 GPU / 0 CPU"},
        "context_quant": {"stock_recommendation": {
            "quant": "Q4_K_M", "context": 4096, "gpu_layers": 32, "cpu_layers": 0}},
        "sections": {},
    }
    dense_ascend = "\n".join(ascend_summary._placement_summary_lines(dense_plan))
    assert share_profile.MOE_PLACEMENT_NOTE not in dense_ascend
    dense_plan["context_quant"]["stock_recommendation"]["cpu_layers"] = 14
    moe_ascend = "\n".join(ascend_summary._placement_summary_lines(dense_plan))
    assert share_profile.MOE_PLACEMENT_NOTE in moe_ascend
