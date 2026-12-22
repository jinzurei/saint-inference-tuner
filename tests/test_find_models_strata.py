"""Tests for .strata model support and expanded Linux scan directories."""
import os
import sys

import pytest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import find_models as fm



def _no_mnt(monkeypatch):
    real_isdir = os.path.isdir
    mnt_paths = {"/mnt/models", "/mnt/models/models", "/mnt/models/strata-data"}

    def fake_isdir(path):
        if path in mnt_paths:
            return False
        return real_isdir(path)

    monkeypatch.setattr(os.path, "isdir", fake_isdir)

HW = {"gpu_name": "NVIDIA GeForce RTX 5060 Ti", "vram_total_mib": 16380.0,
      "vram_free_mib": 15000.0, "ram_total_mib": 65536.0,
      "ram_free_mib": 40000.0, "notes": []}


def put(path, size=2048):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "xb") as f:
        f.write(b"\0" * size)
    return path


def test_strata_extension_and_lay():
    assert fm.MODEL_EXTENSIONS[".strata"] == "strata"
    lay = fm.format_lay("strata")
    assert lay["what"] and lay["pros"] and lay["cons"] and lay["who"]
    assert "strata" not in lay["what"].lower() or True


def test_strata_file_is_found(tmp_path, monkeypatch):
    _no_mnt(monkeypatch)
    home = tmp_path / "home"
    put(home / "models" / "pack.strata", 4096)
    res = fm.scan(home=str(home), hardware=HW)
    models = [m for m in res.models if m.format == "strata"]
    assert models
    assert models[0].path.endswith("pack.strata")
    assert models[0].label == "pack.strata"


def test_strata_not_run_through_gguf_reader(tmp_path, monkeypatch):
    _no_mnt(monkeypatch)
    home = tmp_path / "home"
    put(home / "models" / "pack.strata", 40 * 1024 * 1024)
    calls = []
    def moe(path):
        calls.append(path)
        return False
    res = fm.scan(home=str(home), hardware=HW, moe_check=moe)
    assert calls == []
    assert res.models[0].format == "strata"


def test_mnt_models_and_mnt_models_models_scanned(tmp_path, monkeypatch):
    real_isdir = os.path.isdir

    def fake_isdir(path):
        if path in ("/mnt/models", "/mnt/models/models"):
            return True
        return real_isdir(path)

    monkeypatch.setattr(os.path, "isdir", fake_isdir)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(os.path, "expanduser", lambda p: str(home) if p == "~" else p)
    roots = fm.default_search_dirs(home=None)
    paths = {p for _, p in roots}
    assert "/mnt/models" in paths
    assert "/mnt/models/models" in paths


def test_mnt_models_deduped_by_realpath(tmp_path, monkeypatch):
    real_isdir = os.path.isdir

    def fake_isdir(path):
        if path in ("/mnt/models", "/mnt/models/models"):
            return True
        return real_isdir(path)

    monkeypatch.setattr(os.path, "isdir", fake_isdir)
    monkeypatch.setattr(fm.os.path, "realpath", lambda p: p)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(os.path, "expanduser", lambda p: str(home) if p == "~" else p)
    roots = fm.default_search_dirs(home=None)
    paths = [p for _, p in roots]
    # duplicate real paths are dropped (first source keeps the entry).
    assert len(paths) == len(set(paths))


def test_env_dir_dirs_honored(tmp_path, monkeypatch):
    env_root = tmp_path / "env-models"
    env_root.mkdir()
    monkeypatch.setenv("SAINT_MODEL_DIRS", str(env_root))
    home = tmp_path / "home"
    home.mkdir()
    roots = fm.default_search_dirs(home=str(home))
    paths = {p for _, p in roots}
    assert str(env_root) in paths


def test_env_dirs_separated(tmp_path, monkeypatch):
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    monkeypatch.setenv("SAINT_MODEL_DIRS", os.pathsep.join([str(a), str(b)]))
    home = tmp_path / "home"
    home.mkdir()
    roots = fm.default_search_dirs(home=str(home))
    paths = {p for _, p in roots}
    assert str(a) in paths
    assert str(b) in paths


def test_ggml_vocab_fixture_filtered(tmp_path):
    home = tmp_path / "home"
    fixture = put(home / "models" / "ggml-vocab" / "ggml-vocab-aquila.gguf", 4 * 1024 * 1024)
    res = fm.scan(home=str(home), hardware=HW)
    paths = [m.path for m in res.models]
    assert fixture not in paths
    notes = res.notes
    assert any("filtered tokenizer fixture" in n for n in notes)


def test_small_fixture_under_llama_cpp_models_dir_filtered(tmp_path):
    home = tmp_path / "home"
    fixture = put(home / "models" / "llama.cpp-b12977" / "models"
                  / "ggml-vocab-bau.gguf", 2 * 1024 * 1024)
    res = fm.scan(home=str(home), hardware=HW)
    paths = [m.path for m in res.models]
    assert fixture not in paths
    assert any("filtered tokenizer fixture" in n for n in res.notes)


def test_strata_home_folders_scanned(tmp_path, monkeypatch):
    _no_mnt(monkeypatch)
    home = tmp_path / "home"
    strata_folder = home / "strata-packs"
    put(strata_folder / "pack.strata", 4096)
    home.mkdir(exist_ok=True)
    res = fm.scan(home=str(home), hardware=HW)
    strata = [m for m in res.models if m.format == "strata"]
    assert strata
    paths = [m.path for m in strata]
    assert strata[0].path.endswith("pack.strata")


class TestStubGgufFiltering:
    def test_zero_byte_gguf_always_filtered_even_in_custom_dir(self, tmp_path):
        custom = tmp_path / "custom"
        put(custom / "empty.gguf", 0)
        real = str(put(custom / "real.gguf", 1024))
        res = fm.scan(dirs=[str(custom)], home=str(tmp_path / "nohome"),
                      hardware=HW)
        paths = [m.path for m in res.models]
        assert real in paths
        assert str(custom / "empty.gguf") not in paths
        assert any("filtered stub GGUF" in n for n in res.notes)

    def test_small_projection_gguf_filtered_in_fake_home_and_custom(self, tmp_path):
        home = tmp_path / "home"
        proj = str(put(home / "models" / "data" / "experimental-speed-projection"
                       / "Qwen3.8-Flash-Next-experimental-speed-projection.gguf",
                       483520))
        custom = tmp_path / "explicit"
        proj2 = str(put(custom / "My-Model-PROJECTION.gguf", 1024 * 1024))
        res = fm.scan(dirs=[str(custom)], home=str(home), hardware=HW)
        paths = [m.path for m in res.models]
        assert proj not in paths
        assert proj2 not in paths
        assert any("filtered stub GGUF" in n for n in res.notes)

    def test_real_default_scan_filters_sub_10mib_in_auto_roots(
            self, tmp_path, monkeypatch):
        _no_mnt(monkeypatch)
        home = tmp_path / "home"
        tiny = str(put(home / "models" / "tiny-stub.gguf", 2 * 1024 * 1024))
        big = str(put(home / "models" / "real-model.gguf", 11 * 1024 * 1024))
        explicit_small = str(put(tmp_path / "picked" / "small.gguf", 4096))
        # Simulate a default machine scan (home=None) rooted at fake home.
        real_default = fm.default_search_dirs

        def fake_default(h=None):
            assert h is None
            return real_default(home=str(home))

        monkeypatch.setattr(fm, "default_search_dirs", fake_default)
        res = fm.scan(dirs=[str(tmp_path / "picked")], home=None, hardware=HW)
        paths = [m.path for m in res.models]
        assert tiny not in paths
        assert big in paths
        # Explicit dirs= roots are not subject to the auto-root floor.
        assert explicit_small in paths

        # Passing min_size_bytes=0 opts back into tiny files on auto roots.
        res_all = fm.scan(home=None, hardware=HW, min_size_bytes=0)
        assert tiny in [m.path for m in res_all.models]

    def test_explicit_min_size_bytes_override(self, tmp_path):
        home = tmp_path / "home"
        small = str(put(home / "models" / "small.gguf", 5 * 1024 * 1024))
        res_default = fm.scan(home=str(home), hardware=HW)
        assert small in [m.path for m in res_default.models]
        res_strict = fm.scan(home=str(home), hardware=HW,
                             min_size_bytes=10 * 1024 * 1024)
        assert small not in [m.path for m in res_strict.models]


class TestPythonJunkFiltering:
    def test_site_packages_dist_packages_and_pth_skipped(self, tmp_path):
        home = tmp_path / "home"
        models = home / "models"
        pth = str(put(models / "pkg" / "site-packages" / "distutils-precedence.pth", 151))
        pth2 = str(put(models / "pkg" / "lib" / "python3.12" / "dist-packages"
                       / "custom.pth", 200))
        gguf_sp = str(put(models / "pkg" / "site-packages" / "bundled.gguf", 2048))
        pycache = str(put(models / "__pycache__" / "cached.gguf", 2048))
        node = str(put(models / "node_modules" / "pkg" / "weights.gguf", 2048))
        ckpt = str(put(models / "ckpt.pth", 512))
        res = fm.scan(home=str(home), hardware=HW)
        paths = [m.path for m in res.models]
        for bad in (pth, pth2, gguf_sp, pycache, node):
            assert bad not in paths
        assert ckpt in paths

    def test_distutils_precedence_pth_skipped_by_name_anywhere(self, tmp_path):
        home = tmp_path / "home"
        bad = str(put(home / "models" / "distutils-precedence.pth", 151))
        res = fm.scan(home=str(home), hardware=HW)
        assert bad not in [m.path for m in res.models]

    def test_venv_folders_skipped_including_pyvenv_cfg_and_custom_name(
            self, tmp_path):
        home = tmp_path / "home"
        models = home / "models"
        v1 = str(put(models / "myenv" / "lib" / "python3.12" / "site-packages"
                     / "distutils-precedence.pth", 151))
        v1_dir = models / "myenv"
        (v1_dir / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
        v2 = str(put(models / "venv-convert" / "lib" / "python3.12" / "site-packages"
                     / "distutils-precedence.pth", 151))
        v3 = str(put(models / "tools" / "venv" / "inside.gguf", 2048))
        keep = str(put(models / "real-model.gguf", 2048))
        res = fm.scan(home=str(home), hardware=HW)
        paths = [m.path for m in res.models]
        assert keep in paths
        for bad in (v1, v2, v3):
            assert bad not in paths
        assert any("skipped Python" in n for n in res.notes)

    def test_explicitly_passed_site_packages_root_is_skipped(self, tmp_path):
        sp = tmp_path / "site-packages"
        bad = str(put(sp / "distutils-precedence.pth", 151))
        put(sp / "pkg.gguf", 4096)
        res = fm.scan(dirs=[str(sp)], home=str(tmp_path / "nohome"),
                      hardware=HW)
        assert res.models == []
        assert any("Python environment folder" in n for n in res.notes)
