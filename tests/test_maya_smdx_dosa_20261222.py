"""Focused tests for Project Maya, LLM-SMDX, DoSA++ and 80-column bare menu.

Advice-only catalog/recommender checks plus menu width checks. All inputs are
local; nothing touches the network, installs, launches or deletes anything.
"""
import io
import json
import os
from unittest import mock

import pytest

from saint_observer import engine_recommender, hints, oslayer, terminal_studio
from saint_observer import cli_ui
from saint_observer.engines import catalog

EM_DASH = "\u2014"
EN_DASH = "\u2013"
SPEC_MODELS = "/home/jin/saint-update2-20261210-1905/mistral5-spec-20261222/models"
LAPLACE = {"gpu_name": "NVIDIA GeForce RTX 5060 Ti", "vram_mb": 16311.0, "ram_mb": 15078.0}
LINUX = {"os": "linux", "features": {"llama_cpp_cuda": True, "cuda_server_engines": True}}


def _no_dash(text):
    assert EM_DASH not in text
    assert EN_DASH not in text


def _sensor(system):
    machine = "arm64" if system == "Darwin" else "x86_64"
    return oslayer.detect(platform_system=system, machine=machine, env={},
                          which=lambda n: None, read_text=lambda p: None,
                          run=lambda a: None)


class TestProjectMayaRow:
    def test_row_fields_lay_source_and_label(self):
        row = catalog.by_name("project-maya")
        assert row is catalog.by_name("Project Maya")
        assert row is catalog.by_name("Maya Engine")
        assert row["label"] == "changes output"
        assert row["source"] == "https://github.com/mw00/project-maya"
        assert row["version"] == "v1.2.35"
        lay = row["lay"]
        for field in ("what", "why", "pros", "cons", "who"):
            assert isinstance(lay.get(field), str) and len(lay[field]) >= 24, field
        for field in ("what", "pros", "cons", "who"):
            assert len(lay[field]) >= hints.LAY_MIN_LEN
        blob = " ".join(str(row[k]) for k in row if k != "update_check")
        for needle in (
            "v1.2.35", "Maya-XS", "Maya-M", "Maya-L", "MXFP4", "DSpark", "TP=2",
            "q8 KV", "MTP", "Volta V100", "RTX 50", "Linux and Windows",
            "PRs", "Mistral 5 Nano", "NemoChonk 95B-A7B",
            "DeepSeek V4.1 Flash 1214", "748B", "32.0 tok/s", "1,094 tok/s",
            "128K context", "PR #1812", "RTX 5070 12 GB", "DDR4-2666",
            "IQ3_S", "Q8_0", "78 to 96.5", "32K to 256K", "72.4 tok/s",
            "512K", "59.96 GB", "2x V100 32 GB", "107 tok/s", "105 tok/s",
            "81 tok/s", "20K", "250K", "500K", "changes output", "opt-in",
            "stock lossless", "spills to SSD", "Maya-XS or Maya-M",
            "RAM is upgraded", "30.7 GiB", "14.7 GiB", "16 GB VRAM",
            "not live-verified by Saint",
        ):
            assert needle in blob, needle
        assert "reported" in blob and "not measured by Saint" in blob
        _no_dash(blob)
        _no_dash(catalog.catalog_text())

    def test_catalog_text_renders_maya_and_llm_smdx_adjacent(self):
        names = [r["name"] for r in catalog.CATALOG]
        i_maya = names.index("project-maya")
        assert names[i_maya + 1] == "llm-smdx"
        assert len(catalog.CATALOG) == 44
        text = catalog.catalog_text()
        assert "project-maya" in text and "llm-smdx" in text
        assert "why it helps:" in text
        for key in ("engine:project-maya", "engine:llm-smdx"):
            assert key in hints.LAY_EXPLANATIONS
            assert hints.lay(key) is not None
        assert hints.lay_problems() == []


class TestLlmSmdxRowAndOsNotes:
    def test_row_facts_and_caveats(self):
        row = catalog.by_name("LLM-SMDX")
        assert row["name"] == "llm-smdx"
        assert row["label"] == "changes output"
        assert row["source"] == "https://github.com/qingcaimaomao/LLM-SMDX"
        blob = " ".join(str(row[k]) for k in row if k != "update_check")
        for needle in (
            "4.6 MB", "pure-C", "zero-dependency", "zero Python/PyTorch",
            "GGUF", ".mtmd", "llm-smdx-cli", "llm-smdx-http",
            "llm-smdx-completion", "llm-smdx-mm", "Linux (x86_64)",
            "Android/Termux", "CUDA", "Vulkan", "OpenGL", "OpenGL ES",
            "prebuilt/ x86_64 Linux GPU libs", "technical preview",
            "non-production service", "386 tok/s", "332", "161", "5 cores",
            "author-reported", "unverified by Saint", "no official Windows or macOS build",
            "advice only",
        ):
            assert needle in blob, needle
        _no_dash(blob)

    def test_os_notes_for_windows_macos_linux_and_unknown(self):
        win = engine_recommender.semi_trusted_catalog(_sensor("Windows"))
        joined_win = "\n".join(win["os_notes"])
        assert "no official LLM-SMDX build is listed for Windows" in joined_win
        assert "simulated" in joined_win.lower()
        assert EM_DASH not in joined_win and EN_DASH not in joined_win

        mac = engine_recommender.semi_trusted_catalog(_sensor("Darwin"))
        joined_mac = "\n".join(mac["os_notes"])
        assert "no official LLM-SMDX build is listed for macOS" in joined_mac
        assert "simulated" in joined_mac.lower()

        lin = engine_recommender.semi_trusted_catalog(_sensor("Linux"))
        assert "LLM-SMDX" in "\n".join(lin["os_notes"])

        unk_sensor = _sensor("Plan9")
        unk = engine_recommender.semi_trusted_catalog(unk_sensor)
        assert oslayer.UNKNOWN_PHRASE in unk["text"]


class TestDosaPlusPlusAdvice:
    @pytest.mark.parametrize("engine", ["sglang", "vllm"])
    def test_dosa_note_label_scope_and_not_standalone(self, engine):
        row = catalog.by_name(engine)
        assert row["label"] == "changes output"
        d = row["dosa"]
        assert d["label"] == "changes output"
        assert d["changes_output"] is True and d["opt_in"] is True
        assert d["standalone_engine"] is False
        assert d["scope"] == "DeepSeek Sparse Attention (DSA) models on CUDA/Linux"
        note = d["note"] + " " + row["note"]
        for needle in (
            "DoSA++", "flash-indexer", "changes output", "opt-in",
            "99.9%", "DeepSeek Sparse Attention", "CUDA/Linux", "1M tokens",
            "17.5x", "6.04x", "no retraining required", "author-reported",
            "unverified by Saint", "not official upstream releases",
            "does not claim", "merged", "dosa-sglang" if engine == "sglang" else "dosa-vllm",
            "dosapp-artifact", "github.com/llm-sys/flash-indexer",
            "not a standalone engine".replace("not", "NOT"),
        ):
            assert needle.lower() in note.lower(), needle
        pr = "44439" if engine == "sglang" else "63381"
        assert pr in note
        _no_dash(note)

    def test_dosa_not_an_engine_row_or_counted_engine(self):
        names = [r["name"] for r in catalog.CATALOG]
        assert not any("dosa" in n.lower() or "flash-indexer" in n.lower() for n in names)
        assert not any("dosa" in n.lower() or "flash-indexer" in n.lower()
                       for n in terminal_studio.ENGINE_NAMES)
        assert len(catalog.CATALOG) == 44
        assert "dosa" not in catalog.UPDATE_METADATA
        assert "DoSA" in " ".join(catalog.UPDATE_METADATA["sglang"]["notes"])
        assert "DoSA" in " ".join(catalog.UPDATE_METADATA["vllm"]["notes"])

    def test_dosa_in_recommender_and_os_scope(self):
        model = {"format": "safetensors", "file_name": "deepseek-v4-model.safetensors",
                 "architecture": "deepseek", "file_size": 40 * (1 << 30),
                 "is_moe": True}
        det = {"llama.cpp": {"engine": "llama.cpp", "installed": True, "install_hint": None}}
        res = engine_recommender.recommend(
            LAPLACE, model, detected=det, os_sensor=dict(LINUX),
            include_output_changing=True)
        for eng in ("sglang", "vllm"):
            er = next(r for r in res["engine_rows"] if r["engine"] == eng)
            assert er["dosa"]["label"] == "changes output"
            assert "DoSA++" in er["note"]
            assert "CUDA/Linux" in er["note"]
        assert res["engine_rows"] and not any(
            r["engine"].lower().startswith("dosa") for r in res["engine_rows"])
        text = engine_recommender.render_text(res)
        assert "DoSA++" in text and "CUDA/Linux" in text and "changes output" in text
        _no_dash(text)

        for sys_name in ("Windows", "Darwin"):
            s = _sensor(sys_name)
            notes = " ".join(catalog.os_advice_notes(s))
            assert "CUDA/Linux" in notes and "not recommended" in notes
        non_cuda = dict(LINUX, gpu_backend="rocm", features={})
        assert "non-CUDA" in " ".join(catalog.os_advice_notes(non_cuda))


class TestMayaRecommenderIntegration:
    def test_mistral5_spec_fixture_triggers_maya_and_spill_caveat(self):
        if not os.path.isdir(SPEC_MODELS):
            pytest.skip("Mistral 5 spec fixtures not present")
        files = sorted(f for f in os.listdir(SPEC_MODELS) if f.endswith(".gguf"))
        assert files, "expected Mistral 5 spec fixtures on disk"
        path = os.path.join(SPEC_MODELS, files[0])
        facts = engine_recommender.model_facts_from_gguf(path)
        det = {
            "llama.cpp": {"engine": "llama.cpp", "installed": True, "install_hint": None},
            "llama.cpp-crossover": {"engine": "llama.cpp-crossover", "installed": False, "install_hint": None},
        }
        res = engine_recommender.recommend(
            LAPLACE, facts, detected=det, os_sensor=dict(LINUX),
            include_output_changing=False)
        maya = next(r for r in res["engine_rows"] if r["engine"] == "project-maya")
        assert maya["changes_output"] is True and maya["label"] == "changes output"
        assert maya["advice_only"] is True and maya["reported_external"] is True
        assert maya["no_estimate"]
        assert "reported/external" in maya["note"]
        assert "spills to SSD" in maya["note"] and "30.7" in maya["note"]
        assert "59.96 GB" in maya["note"] and "Maya-XS or Maya-M" in maya["note"]
        assert res["choice"]["engine"] != "project-maya"

        text = engine_recommender.render_text(res)
        assert "Project Maya" in text and "changes output" in text
        assert "reported/external" in text and "spills to SSD" in text
        assert "Strata v0.2.38" in text and "Muse-Glimmer 1.5 30B" in text
        _no_dash(text)

        opted = engine_recommender.recommend(
            LAPLACE, facts, detected=det, os_sensor=dict(LINUX),
            include_output_changing=True)
        ladder_row = next(r for r in opted["ladder"]["rows"]
                          if r["name"] == "engine: project-maya")
        assert ladder_row["changes_output"] is True and ladder_row["no_estimate"]
        assert "reported/external" in ladder_row["note"]
        _no_dash(engine_recommender.render_text(opted))

    def test_nemochonk_also_gets_maya_and_laplace_ram_upgrade_caveat(self):
        model = {"file_name": "NemoChonk-95B-A7B-Q4_K_M.gguf", "architecture": "moe",
                 "file_size": 55 * (1 << 30), "is_moe": True}
        res = engine_recommender.recommend(
            LAPLACE, model, detected=[], os_sensor=dict(LINUX))
        names = [r["engine"] for r in res["engine_rows"]]
        assert "project-maya" in names
        maya = next(r for r in res["engine_rows"] if r["engine"] == "project-maya")
        assert "performance tanks" in maya["spill_caveat"]
        assert "RAM is upgraded" in maya["spill_caveat"]
        # Rich machine that exceeds 59.96 GB gets an on-paper note, not a fake fit claim
        rich = {"gpu_name": "2x V100", "vram_mb": 64 * 1024, "ram_mb": 128 * 1024}
        rich_res = engine_recommender.recommend(
            rich, model, detected=[], os_sensor=dict(LINUX))
        rmaya = next(r for r in rich_res["engine_rows"] if r["engine"] == "project-maya")
        assert "exceeds the 59.96 GB" in rmaya["spill_caveat"]
        assert "not live-verified by Saint" in rmaya["spill_caveat"]


def test_bare_menu_all_lines_at_most_80_columns(monkeypatch):
    class Tty(io.StringIO):
        encoding = "utf-8"
        def isatty(self):
            return True

    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setenv("LINES", "50")
    out = Tty()
    ui = cli_ui.CliUi(stdin=Tty("4\n"), stdout=out, stderr=out, is_tty=True)
    ui.build_plan = lambda: {}
    ui.render_simple = lambda plan: (
        "Saint CLI UI - Simple view\nA fairly long body line that must wrap "
        "cleanly inside the framed simple view panel at eighty columns or less.")
    assert ui.run() == 0
    lines = out.getvalue().splitlines()
    assert any("Saint CLI UI (standard library only)" in l for l in lines)
    intro_idx = next(i for i, l in enumerate(lines)
                     if "Saint CLI UI (standard library only)" in l)
    following = lines[intro_idx + 1:intro_idx + 5]
    assert any("Linux is verified live" in l for l in following)
    for line in lines:
        plain = cli_ui._plain(line)
        assert len(plain) <= 80, (len(plain), plain)
    _no_dash("\n".join(lines))
