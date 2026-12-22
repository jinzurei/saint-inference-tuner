"""Tests for the refreshed TensorFold v1.4.8 advice-only catalog row and scanner metadata.

All upstream fetches are mocked or absent; nothing is installed, launched or deleted.
"""
import json
from unittest import mock

from saint_observer import hints
from saint_observer import engine_updates
from saint_observer.engines import catalog

EM_DASH = "\u2014"
EN_DASH = "\u2013"


def _no_dash(text):
    assert EM_DASH not in text
    assert EN_DASH not in text


def _scan_with_latest(tmp_path, latest, installed_versions=None):
    fetched = {
        "latest_version": latest,
        "latest_date": "2026-12-21T23:21:04Z",
        "latest_url": "https://github.com/ashhart/TensorFold/releases/tag/" + latest,
        "via": "github-release",
    }
    with mock.patch.object(engine_updates, "fetch_latest", return_value=fetched):
        return engine_updates.scan(
            refresh=True, cache_file=str(tmp_path / "tf-cache.json"),
            metadata={"tensorfold": catalog.UPDATE_METADATA["tensorfold"]},
            catalog_rows=[{"name": "tensorfold"}],
            installed_versions=installed_versions,
            local_probe_fn=lambda n, m: None,
            os_sensor={"os": "linux", "features": {}}, now=100.0)


def test_single_tensorfold_row_refreshed_and_metadata_aligned():
    names = [r["name"] for r in catalog.CATALOG]
    assert len(catalog.CATALOG) == 44
    assert names.count("tensorfold") == 1
    row = catalog.by_name("tensorfold")
    assert row["version"] == "v1.4.8"
    assert row["label"] == "stock weights by default (advice only)"
    assert row["source"] == "https://github.com/ashhart/TensorFold"
    assert row["update_check"] is catalog.UPDATE_METADATA["tensorfold"]
    meta = catalog.UPDATE_METADATA["tensorfold"]
    assert meta["kind"] == "github"
    assert meta["repo"] == "ashhart/TensorFold"
    assert meta["owner"] == "ashhart"
    assert meta["name"] == "TensorFold"
    assert meta["baseline"] == "v1.4.8"
    assert meta["catalog_version"] == "v1.4.8"
    assert meta["release_url"] == "https://github.com/ashhart/TensorFold/releases"
    assert "1.3.10" not in json.dumps(row)
    assert "v1.3.10" not in catalog.UPDATE_METADATA["tensorfold"]["baseline"]


def test_tensorfold_verified_facts_and_honest_output_label():
    row = catalog.by_name("tensorfold")
    assert "stock" in row["label"]
    blob = " ".join(str(row[k]) for k in row if k != "update_check")
    for needle in (
        "v1.4.8", "2026-12-21", "Apache-2.0", "Zig", "Metal", "CUDA", "HIP",
        "ROCm", "Vulkan", "Apple Silicon", "M1 to M5", "sm_80", "sm_86",
        "sm_120", "sm_121", "sm_89", "Hopper", "sm_90", "Windows",
        "source", "glibc 2.28+", "R580+", "CUDA 13.0", "Homebrew",
        "macos-arm64", "linux-x86_64", "linux-aarch64", "BF16", "FP8", "NVFP4",
        "TFQ3", "TFQ v6", ".tffp6", "GGUF", "not live-verified by Saint",
        "Advice only", "does not install", "TENSORFOLD_API_KEY",
        "/v1/chat/completions", "/v1/messages", "stock weights by default",
        "changes output", "opt-in", "MTP", "DFlash2", "DSpark", "--no-drafts",
        "DeepSeek-V4.1", "NemoChonk Flash-422B", "Gemma 4 26B-A4B", "#827",
        "project-reported", "not Saint measurements",
    ):
        assert needle in blob, needle
    lay = row["lay"]
    for field in ("what", "why", "technical", "pros", "cons", "who"):
        assert isinstance(lay.get(field), str) and len(lay[field]) >= hints.LAY_MIN_LEN, field
    assert hints.lay_problems() == []
    _no_dash(blob)


def test_tensorfold_catalog_and_lay_rendering_without_dashes():
    text = catalog.catalog_text()
    start = text.index("\ntensorfold [")
    end = text.index("\nqengine [", start)
    section = text[start:end]
    for needle in (
        "version: v1.4.8", "label: stock weights by default", "requirements:",
        "hardware:", "weight formats:", "why it helps:", "pros:", "cons:",
        "who it suits:", "https://github.com/ashhart/TensorFold",
        "not live-verified by Saint",
    ):
        assert needle in section, needle
    _no_dash(section)
    _no_dash(text)
    _no_dash("\n".join(hints.lay_lines("engine:tensorfold", technical=True)))
    payload = json.loads(catalog.catalog_json())
    tf = [r for r in payload["engines"] if r["name"] == "tensorfold"]
    assert len(tf) == 1 and tf[0]["version"] == "v1.4.8"
    _no_dash(json.dumps(tf))


def test_tensorfold_scanner_statuses_and_render(tmp_path):
    rep = _scan_with_latest(tmp_path, "v1.4.8")
    row = rep["results"]["tensorfold"]
    assert row["status"] == "up to date"
    assert row["catalog_version"] == "v1.4.8"
    assert row["latest_version"] == "v1.4.8"
    assert row["latest_date"] == "2026-12-21T23:21:04Z"
    assert row["latest_url"].endswith("/releases/tag/v1.4.8")
    text = engine_updates.render_text(rep, width=1000)
    assert "tensorfold [up to date]" in text
    assert "https://github.com/ashhart/TensorFold/releases/tag/v1.4.8" in text
    _no_dash(text)

    behind = _scan_with_latest(tmp_path, "v1.5.0")["results"]["tensorfold"]
    assert behind["status"] == "catalog behind"
    assert "v1.4.8" in behind["detail"] and "v1.5.0" in behind["detail"]

    local_old = _scan_with_latest(
        tmp_path, "v1.4.8", installed_versions={"tensorfold": "v1.4.7"}
    )["results"]["tensorfold"]
    assert local_old["status"] == "update available"
    assert local_old["installed_version"] == "v1.4.7"

    rep_txt = engine_updates.render_text(_scan_with_latest(tmp_path, "v1.5.0"), width=80)
    assert all(len(line) <= 80 for line in rep_txt.splitlines())
    _no_dash(rep_txt)
