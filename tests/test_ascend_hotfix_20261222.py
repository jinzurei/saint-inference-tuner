"""Surgical hotfix regressions for 2026-12-22 (border alpha, QR V40, JSON, MoE split, cap launch, SSD label)."""
import io
import json
import os
import re
import shutil
import struct
import subprocess
import types
import zlib

import pytest

from saint_observer import ascend, cli, share_profile as sp, visual_assets, web_ui


def _write_qr_png(path, matrix, scale=5, margin=4):
    n = len(matrix)
    dim = (n + 2 * margin) * scale
    raw = bytearray()
    for y in range(-margin, n + margin):
        row = bytearray([0])
        for x in range(-margin, n + margin):
            dark = 0 <= y < n and 0 <= x < n and matrix[y][x]
            v = 0 if dark else 255
            row.extend([v, v, v] * scale)
        raw.extend(row * scale)
    def chunk(typ, payload):
        body = typ + payload
        return struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", dim, dim, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(bytes(raw)))
           + chunk(b"IEND", b""))
    path.write_bytes(png)


def _zbar_decode(matrix, tmp_path, name="qr.png"):
    zbar = shutil.which("zbarimg")
    if not zbar:
        pytest.skip("zbarimg not installed")
    p = tmp_path / name
    _write_qr_png(p, matrix)
    proc = subprocess.run([zbar, "-q", "--raw", str(p)], capture_output=True, timeout=30)
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    return proc.stdout.decode("utf-8").rstrip("\r\n")


def test_qr_version_40_tables_alignment_and_reference_decode(tmp_path):
    assert sp._ALIGNMENT_POS[20] == (6, 34, 62, 90)
    assert sp._ALIGNMENT_POS[32] == (6, 34, 60, 86, 112, 138)
    m20 = sp.qr_matrix("A" * 600, ecc="L", min_version=20)
    v20 = (len(m20) - 17) // 4
    assert v20 >= 15
    assert _zbar_decode(m20, tmp_path, "qr-v20.png") == "A" * 600

    payload = "B" * 2500
    m40 = sp.qr_matrix(payload, ecc="L")
    v = (len(m40) - 17) // 4
    assert 7 <= v <= 40 and len(m40) == 17 + 4 * v
    assert _zbar_decode(m40, tmp_path, "qr-high.png") == payload

    with pytest.raises(ValueError):
        sp.qr_matrix("C" * 4000, ecc="L")


def test_share_include_hardware_cli_and_web_size_gib_qr(tmp_path, capsys):
    rc = cli.main(["share", "--include-hardware"])
    out = capsys.readouterr()
    assert rc == 0, out.err
    m = re.search(r"SAINT1-[A-Za-z0-9_-]+-[0-9a-f]{8}", out.out)
    assert m is not None
    code = m.group(0)
    mat = sp.qr_matrix(code, ecc="L")
    assert _zbar_decode(mat, tmp_path, "hw-share-qr.png") == code

    rc2 = cli.main(["share", "--include-hardware", "--json"])
    out2 = capsys.readouterr()
    assert rc2 == 0, out2.err
    doc = json.loads(out2.out)
    assert doc["ok"] is True and doc["qr_svg"].startswith("<svg")
    assert "hardware" in doc["profile"] and isinstance(doc["os_notes"], list)
    assert _zbar_decode(sp.qr_matrix(doc["code"], ecc="L"), tmp_path, "hw-json-qr.png") == doc["code"]

    for hw in (False, True):
        resp = web_ui.encode_share_response(
            {"size_gib": 21.37, "include_hardware_specs": hw},
            local_hw={"vram_gib": 16.0, "ram_gib": 32.0, "gpu_name": "Test GPU"})
        assert resp["ok"] is True and resp["profile"]["size_gib"] == 21.37
        assert resp["qr_svg"] and resp["qr_svg"].startswith("<svg")


def test_json_outputs_are_single_valid_documents(capsys):
    assert cli.main(["share", "--json"]) == 0
    d1 = json.loads(capsys.readouterr().out)
    assert d1["ok"] is True and isinstance(d1["os_notes"], list) and d1["qr_svg"].startswith("<svg")

    assert cli.main(["share", "--include-hardware", "--json"]) == 0
    d2 = json.loads(capsys.readouterr().out)
    code = d2["code"]
    assert d2["ok"] is True and isinstance(d2["os_notes"], list)

    assert cli.main(["import", code, "--json"]) == 0
    d3 = json.loads(capsys.readouterr().out)
    assert d3["ok"] is True and isinstance(d3["os_notes"], list)
    assert d3["auto_apply"] is False and d3["auto_launch"] is False


def test_moe_ngl99_n_cpu_moe_roundtrip_no_false_oom():
    hw = sp.local_hardware_summary({
        "vram_gib": 16.0, "ram_gib": 32.0,
        "gpu_name": "NVIDIA GeForce RTX 5060 Ti", "os_name": "linux"})
    p = sp.default_share_profile(hw)
    p.update({"gpu_layers": 99, "cpu_layers": 14, "model_layers": 40, "expert_gib": 10.0, "nonexpert_gib": 1.0})
    code = sp.encode_profile(p, include_hardware_specs=True, hardware=hw)
    rep = sp.inspect_profile(code, local_hw=hw)
    assert rep["profile"]["gpu_layers"] == 26 and rep["profile"]["cpu_layers"] == 14
    assert rep["safe_profile"]["gpu_layers"] == 26 and rep["safe_profile"]["cpu_layers"] == 14
    assert "vram_oom" not in {h["code"] for h in rep["hazards"]}
    assert "VRAM OOM" not in " ".join(rep["hazard_messages"])
    for flags in (rep["flags"], rep["safe_flags"]):
        ncm = int(flags[flags.index("--n-cpu-moe") + 1])
        assert 0 < ncm <= 40

    # Legacy SAINT1 code with gpu_layers=99 and no model_layers still decodes and clamps sanely.
    legacy = sp.default_share_profile(hw)
    legacy.update({"gpu_layers": 99, "cpu_layers": 14})
    lcode = sp.encode_profile(legacy)
    ldec = sp.decode_profile(lcode)
    assert ldec["gpu_layers"] == 99
    lrep = sp.inspect_profile(lcode, local_hw=hw)
    for flags in (lrep["flags"], lrep["safe_flags"]):
        if "--n-cpu-moe" in flags:
            assert int(flags[flags.index("--n-cpu-moe") + 1]) <= 40
    assert lrep["safe_profile"]["gpu_layers"] + lrep["safe_profile"]["cpu_layers"] <= 40


@pytest.mark.skipif(not os.path.isfile("/home/jin/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf"),
                    reason="Laplace Qwen4 GGUF not present")
def test_laplace_own_share_roundtrip_zero_false_vram_oom():
    hw = sp.local_hardware_summary()
    ns = types.SimpleNamespace(
        model=None, dirs=None, goal=None, big_moe=False, context=None,
        spec_type="ngram", shared_prefix_tokens=512, is_reasoning_model=False,
        budget_tokens=None, n_cpu_moe=False)
    plan = ascend.run_ascend(ns, progress=False)
    prof = sp.build_profile_from_plan(plan)
    assert prof.get("model_layers") == 40
    code = sp.encode_profile(prof, include_hardware_specs=True, hardware=hw)
    rep = sp.inspect_profile(code, local_hw=hw)
    assert "vram_oom" not in {h["code"] for h in rep["hazards"]}
    assert rep["profile"]["gpu_layers"] == 26 and rep["profile"]["cpu_layers"] == 14
    assert "--n-cpu-moe" in rep["safe_flags"]
    assert int(rep["safe_flags"][rep["safe_flags"].index("--n-cpu-moe") + 1]) <= 40


def test_offer_launch_uses_memory_max_scoped_command(monkeypatch):
    plan = {
        "os": "linux",
        "os_confirmed": True,
        "memory_cap": {"cap_gib": 13, "active": True},
        "launch_plan": {
            "engine": "llama.cpp",
            "binary_names": ["llama-server"],
            "ready": True,
            "memory_cap_active": True,
            "argv": ["llama-server", "-m", "/models/m.gguf", "-c", "4096"],
            "scoped_argv": ["systemd-run", "--user", "--scope", "-p", "MemoryMax=13G",
                            "llama-server", "-m", "/models/m.gguf", "-c", "4096"],
            "command": "llama-server -m /models/m.gguf -c 4096",
        },
    }
    monkeypatch.setattr(ascend, "find_engine_binary", lambda *a, **kw: "/usr/local/bin/llama-server")
    seen = []
    monkeypatch.setattr(ascend, "_spawn_engine",
                        lambda argv: (seen.append(list(argv)) or types.SimpleNamespace(returncode=0)))
    out = io.StringIO()
    ok = ascend._offer_launch(plan, types.SimpleNamespace(), out, input_fn=lambda: "y")
    assert ok is True and len(seen) == 1
    assert seen[0][:6] == ["systemd-run", "--user", "--scope", "-p", "MemoryMax=13G", "/usr/local/bin/llama-server"]
    assert seen[0][5:] == ["/usr/local/bin/llama-server", "-m", "/models/m.gguf", "-c", "4096"]
    assert "MemoryMax=13G" in out.getvalue()


def test_border_interior_alpha_zero_in_node():
    page = web_ui.PAGE
    assert page.count("<script>") == 1
    def extract(name):
        m = re.search(r"  function %s\(.*?\n  \}\n" % name, page, re.S)
        assert m is not None, name
        return m.group(0)

    js = "\n".join([
        "const CORNER = %s;" % json.dumps(visual_assets.BORDER_CORNER_28X28),
        "const HORIZ = %s;" % json.dumps(visual_assets.BORDER_HORIZ_64X28),
        "const BAYER4 = [[0,8,2,10],[12,4,14,6],[3,11,1,9],[15,7,13,5]];",
        "const cCrimson = [1,2,3], cGold = [4,5,6], cInk = [7,8,9];",
        "const root = { dataset: { theme: 'dark' } };",
        "const document = { hidden: false };",
        "function prefersReducedMotion() { return false; }",
        "let lastBorderMs = 0;",
        "let borderCache = { w: 0, h: 0, light: null, img: null };",
        "let lastPut = null;",
        "const borderCanvas = { width: 0, height: 0 };",
        "const bctx = { putImageData(img) { lastPut = img; } };",
        "globalThis.window = { innerWidth: 320, innerHeight: 240 };",
        "globalThis.ImageData = class { constructor(w, h) { this.width = w; this.height = h; this.data = new Uint8ClampedArray(w * h * 4); } };",
        extract("borderBitAt"),
        extract("ensureBorderCache"),
        extract("drawDitherBorder"),
        "drawDitherBorder(1000);",
        "const w = window.innerWidth, h = window.innerHeight, B = 28;",
        "const alphaAt = (x, y) => lastPut.data[(y * w + x) * 4 + 3];",
        "if (alphaAt(w >> 1, h >> 1) !== 0) throw new Error('center alpha not 0');",
        "if (alphaAt(B, B) !== 0 || alphaAt(w - B - 1, h - B - 1) !== 0) throw new Error('inner corner alpha not 0');",
        "if (alphaAt(10, 10) !== 255 || alphaAt(w - 5, h - 5) !== 255) throw new Error('strip alpha not 255');",
        "console.log('border-ok');",
    ])
    proc = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    assert "border-ok" in proc.stdout


def test_studio_current_point_label_ssd_bound():
    snippet = (
        "function labelFor(m) { var pros = []; "
        + re.search(r"    var curPointLabel = .*?\n    pros\.push\([^\n]+\);", web_ui.PAGE).group(0)
        + " return pros[0]; }"
        + "console.log(labelFor({ssdActive: true, curSpd: 12.34, sweet: 8192}));"
        + "console.log(labelFor({ssdActive: false, curSpd: 45.0, sweet: 16384}));"
    )
    proc = subprocess.run(["node", "-e", snippet], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.strip().splitlines()
    assert "SSD-bound" in lines[0] and "warm-cache estimate" not in lines[0]
    assert "warm-cache estimate" in lines[1]

    prev = web_ui.tuning_preview({"memory_cap_gib": 2.0, "size_gib": 40.0, "gpu_layers": 30},
                                 local_hw={"vram_gib": 8.0, "ram_gib": 16.0})
    assert prev["ssd_active"] and "SSD-bound" in prev["speed_label"]
