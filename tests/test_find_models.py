"""Tests for saint_observer.find_models (Phase 22).

Fake model trees are built under pytest's tmp_path and left in place
(nothing is deleted; the unreadable folder stays unreadable). Hardware
is always injected, so no test calls nvidia-smi or reads real /proc.
"""
import json
import os
import stat
import sys

import pytest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import cli, find_models as fm

HW = {"gpu_name": "NVIDIA GeForce RTX 5060 Ti", "vram_total_mib": 16380.0,
      "vram_free_mib": 15000.0, "ram_total_mib": 65536.0,
      "ram_free_mib": 40000.0, "notes": []}


def put(path, size):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "xb") as f:
        f.write(b"\0" * size)
    return path


def fake_home(tmp_path):
    home = tmp_path / "home"
    # Ollama: a manifest resolving to a blob.
    digest = "a" * 64
    blob = put(home / ".ollama" / "models" / "blobs" / ("sha256-" + digest), 4096)
    manifest = {"layers": [
        {"mediaType": "application/vnd.ollama.image.license", "digest": "sha256:" + "b" * 64},
        {"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:" + digest}]}
    mpath = home / ".ollama" / "models" / "manifests" / "library" / "qwen3" / "8b"
    os.makedirs(mpath.parent, exist_ok=True)
    with open(mpath, "x", encoding="utf-8") as f:
        json.dump(manifest, f)
    # LM Studio (both layouts), Hugging Face cache, models dir, Downloads.
    put(home / ".cache" / "lm-studio" / "models" / "acme" / "tiny" / "tiny.gguf", 2048)
    put(home / ".lmstudio" / "models" / "acme" / "st" / "model.safetensors", 3072)
    put(home / ".cache" / "huggingface" / "hub" / "models--a--b" / "snapshots" / "x" / "pytorch_model.bin", 1024)
    put(home / "models" / "big.gguf", 100 * 1024 * 1024)
    put(home / "Downloads" / "installer.bin", 512)          # .bin outside a cache: not a model
    put(home / "Downloads" / "chat.gguf", 8192)
    put(home / "Downloads" / "weights.pt", 512)             # .pt in Downloads: not counted
    put(home / "models" / "ckpt.pth", 512)                  # .pth in a models dir: counted
    # Multi-part GGUF shards.
    put(home / "models" / "sharded-00001-of-00002.gguf", 5000)
    put(home / "models" / "sharded-00002-of-00002.gguf", 7000)
    return home, blob


def listing(root):
    out = {}
    for d, _, files in os.walk(root):
        for n in files:
            p = os.path.join(d, n)
            st = os.stat(p)
            out[os.path.relpath(p, root)] = (st.st_size, st.st_mtime_ns)
    return out


class TestScan(object):
    def test_finds_every_source_and_groups_shards(self, tmp_path):
        home, blob = fake_home(tmp_path)
        res = fm.scan(home=str(home), hardware=HW)
        by_label = {m.label: m for m in res.models}
        # Ollama manifest resolved to the blob.
        assert by_label["library/qwen3:8b"].path == str(blob)
        assert by_label["library/qwen3:8b"].size_bytes == 4096
        assert by_label["library/qwen3:8b"].source == "ollama"
        assert by_label["library/qwen3:8b"].format == "gguf"
        # Sources tagged correctly.
        assert by_label["tiny.gguf"].source == "lm-studio"
        assert by_label["model.safetensors"].source == "lm-studio"
        assert by_label["pytorch_model.bin"].source == "huggingface"
        assert by_label["big.gguf"].source == "models-dir"
        assert by_label["chat.gguf"].source == "downloads"
        assert by_label["ckpt.pth"].source == "models-dir"
        # .bin in Downloads and .pt in Downloads are not models.
        labels = set(by_label)
        assert "installer.bin" not in labels
        assert "weights.pt" not in labels
        # Shards are one model with summed size.
        sharded = by_label["sharded-(00002 parts)"]
        assert sharded.size_bytes == 12000
        assert len(sharded.parts) == 2
        assert sharded.fit["verdict"] == "fits-gpu"
        # The 100 MiB model fits the fake 16 GiB GPU.
        assert by_label["big.gguf"].fit["verdict"] == "fits-gpu"

    def test_missing_and_unreadable_dirs_are_notes_not_errors(self, tmp_path):
        home, _ = fake_home(tmp_path)
        locked = home / "models" / "locked"
        os.makedirs(locked)
        put(locked / "hidden.gguf", 64)
        locked.chmod(0)     # left in place; never deleted
        missing = tmp_path / "nope"
        try:
            res = fm.scan(dirs=[str(missing)], home=str(home), hardware=HW)
        finally:
            pass            # the chmod-000 folder stays as created
        text = "\n".join(res.notes)
        assert "not found" in text and str(missing) in text
        assert "hidden.gguf" not in {m.label for m in res.models}
        if os.geteuid() != 0:
            assert "could not read" in text

    def test_nothing_is_modified(self, tmp_path):
        home, _ = fake_home(tmp_path)
        before = listing(str(home))
        fm.scan(home=str(home), hardware=HW)
        fm.scan(dirs=[str(home / "models")], home=str(home), hardware=HW)
        assert listing(str(home)) == before

    def test_max_depth_limits_the_walk(self, tmp_path):
        deep = tmp_path / "deep"
        put(deep / "a" / "b" / "c" / "m.gguf", 64)
        shallow = fm.scan(dirs=[str(deep)], home=str(tmp_path / "nohome"),
                          max_depth=1, hardware=HW)
        assert shallow.models == []
        res = fm.scan(dirs=[str(deep)], home=str(tmp_path / "nohome"),
                      max_depth=6, hardware=HW)
        assert [m.label for m in res.models] == ["m.gguf"]
        assert res.models[0].source == "custom"


class TestFitVerdicts(object):
    def test_all_verdicts_with_injected_hardware(self):
        gib = fm.GIB
        assert fm.fit_verdict(int(10 * gib), HW)[0] == "fits-gpu"
        assert fm.fit_verdict(int(20 * gib), HW)[0] == "fits-with-cpu-offload"
        only_ram = {"ram_total_mib": 65536.0}
        assert fm.fit_verdict(int(20 * gib), only_ram)[0] == "fits-ram-only"
        assert fm.fit_verdict(int(60 * gib), only_ram)[0] == "too-big"
        assert fm.fit_verdict(int(1 * gib), {})[0] == "unknown"
        for size, hw in ((10 * gib, HW), (1 * gib, {})):
            verdict, reason = fm.fit_verdict(int(size), hw)
            assert verdict in fm.VERDICTS
            assert reason.strip()

    def test_detect_hardware_uses_injected_tools(self):
        hw = fm.detect_hardware(
            nvidia_smi=lambda argv: "Fake GPU, 8192, 7000",
            meminfo_path="/proc/meminfo")
        assert hw["gpu_name"] == "Fake GPU"
        assert hw["vram_total_mib"] == 8192.0
        hw2 = fm.detect_hardware(nvidia_smi=lambda argv: None,
                                 meminfo_path="/proc/meminfo")
        assert hw2["gpu_name"] is None
        assert any("nvidia-smi" in n for n in hw2["notes"])


class TestLayTerms(object):
    def test_lay_dicts_have_exactly_the_four_keys(self):
        for name, lay in [("top", fm.FIND_MODELS_LAY)] + list(fm.FORMAT_LAY.items()):
            assert set(lay) == {"what", "pros", "cons", "who"}, name
            for k, v in lay.items():
                assert isinstance(v, str) and len(v.strip()) >= 24, (name, k)

    def test_every_model_carries_its_lay_dict(self, tmp_path):
        home, _ = fake_home(tmp_path)
        res = fm.scan(home=str(home), hardware=HW)
        for m in res.models:
            assert set(m.lay) == {"what", "pros", "cons", "who"}
            assert all(m.lay[k].strip() for k in m.lay)


class TestRenderAndCli(object):
    def test_json_output_shape(self, tmp_path):
        home, _ = fake_home(tmp_path)
        d = json.loads(fm.render_json(fm.scan(home=str(home), hardware=HW)))
        assert d["read_only"] is True
        assert set(d["lay"]) == {"what", "pros", "cons", "who"}
        for m in d["models"]:
            for key in ("path", "size_bytes", "size_human", "format",
                        "source", "fit", "lay"):
                assert key in m
            assert m["fit"]["verdict"] in fm.VERDICTS

    def test_text_output_has_saint_headings(self, tmp_path):
        home, _ = fake_home(tmp_path)
        text = fm.render_text(fm.scan(home=str(home), hardware=HW), color=False)
        assert "Saint found your models" in text
        assert "-- Your hardware --" in text
        assert "read only" in text
        assert "\x1b" not in text          # no colour codes off a terminal

    def test_cli_json(self, tmp_path, capsys):
        home, _ = fake_home(tmp_path)
        rc = cli.main(["find-models", "--dirs", str(home / "models"), "--json"])
        out = capsys.readouterr().out
        d = json.loads(out)
        assert rc == 0
        assert any(m["label"] == "big.gguf" for m in d["models"])

    def test_cli_bad_max_depth_exits_2(self, capsys):
        rc = cli.main(["find-models", "--max-depth", "0"])
        assert rc == 2
