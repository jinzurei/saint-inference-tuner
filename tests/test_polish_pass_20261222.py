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
