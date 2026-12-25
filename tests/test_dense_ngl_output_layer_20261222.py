"""Dense full-GPU offload includes the output layer via -ngl 99 (or >= block_count + 1)."""
import contextlib
import io
import json
import os
import re
import types

import pytest

from saint_observer import (
    ascend, autofit, cli, oslayer, share_profile as sp, terminal_studio as ts,
)

NO_DASH = ("\u2014", "\u2013")
LINUX_SENSOR = oslayer.detect(platform_system="Linux", machine="x86_64", env={},
                              which=lambda n: None, read_text=lambda p: None,
                              run=lambda a: None)
LAPTOP_HW = {"vram_gib": 15.93, "ram_gib": 14.72,
             "gpu_name": "RTX 5060 Ti", "os_name": "linux"}
QWEN3_MODEL = "/models/Qwen3-8B-Q4_K_M.gguf"
QWEN3_BLOCKS = 36
FULL_NGL = 99


def ngl_of(flags):
    return int(flags[flags.index("-ngl") + 1])


def qwen3_dense_facts():
    return {
        "name": "Qwen3-8B-Q4_K_M.gguf",
        "path": QWEN3_MODEL,
        "file_bytes": int(4.68 * (1 << 30)),
        "other_bytes": int(4.35 * (1 << 30)),
        "host_table_bytes": 0,
        "layers": [{"index": 0, "expert_bytes": 0, "passes": 1}],
        "kv": {"layers": 36, "kv_heads": 8, "head_dim": 128},
        "architecture": "qwen3",
        "quant_label": "Q4_K_M",
    }


def qwen3_model_info():
    return {
        "path": QWEN3_MODEL,
        "filename": "Qwen3-8B-Q4_K_M.gguf",
        "label": "Qwen3-8B-Q4_K_M.gguf",
        "family": "Qwen3-8B-Q4_K_M",
        "is_moe": False,
        "model_layers": 36,
        "size_gib": 4.68,
        "expert_gib": None,
        "nonexpert_gib": None,
        "quant_label": "Q4_K_M",
    }


def dense_plan():
    return {
        "machine": {"vram_mb": 16311, "ram_mb": 15050},
        "model_selected_info": {"path": QWEN3_MODEL, "size_gib": 4.68},
        "model_path": QWEN3_MODEL,
        "ssd_moe": {"active": False, "split": {"n_layers": 1, "ngl": 1},
                    "model_path": QWEN3_MODEL},
        "autofit_summary": {"top": None},
        "context_quant": {"stock_recommendation": {
            "context": 4096, "gpu_layers": 36, "cpu_layers": 0,
            "n_layers": 36, "moe": False}},
        "memory_cap": {"cap_gib": 13.0},
    }


def studio_args(**kw):
    d = dict(
        model=QWEN3_MODEL, dirs=None, no_scan=True, moe=None, context=None,
        memory_cap_gib=None, kv_type=None, quant_label=None, gpu_layers=None,
        cpu_layers=None, engine=None, ssd_streaming=False, include_hardware=False,
        technical=False, summary=True, json=False, export_spec=False, qr=False,
        vram_gib=LAPTOP_HW["vram_gib"], ram_gib=LAPTOP_HW["ram_gib"],
        load_mode=None)
    d.update(kw)
    return types.SimpleNamespace(**d)


def test_studio_36_block_full_offload_flags_and_text(monkeypatch):
    monkeypatch.setattr(ts, "_model_info_from_path",
                        lambda path: qwen3_model_info())
    s = ts.StudioSession(model=QWEN3_MODEL, local_hw=LAPTOP_HW,
                         sensor=LINUX_SENSOR)
    assert s.is_moe is False
    assert s.model_layers == QWEN3_BLOCKS
    assert s.gpu_layers == QWEN3_BLOCKS
    assert s.partial_offload_note() is None
    flags = s.flags()
    assert ngl_of(flags) == FULL_NGL
    assert ngl_of(flags) >= QWEN3_BLOCKS + 1
    assert "--n-cpu-moe" not in flags
    text = s.render(unicode_ok=False)
    assert ("Exact flags: -c 4096 -ngl 99 -lm auto -ctk f16 -ctv f16") in text
    assert "puts all 36 dense blocks plus the output layer on GPU" in text
    assert "-ngl 36 " not in text
    m = s.manifest()
    assert m["flags"] == flags
    assert "output layer" in m["why_it_helps"]
    assert ngl_of(m["launch_argv"]) == FULL_NGL
    assert "-ngl 99" in m["launch_command"]
    code = s.export_code()
    dec = sp.decode_profile(code)
    assert sp.profile_to_flags(dec) == flags


def test_studio_cli_summary_36_block_emits_ngl99(monkeypatch):
    monkeypatch.setattr(ts, "_model_info_from_path",
                        lambda path: qwen3_model_info())
    out, err = io.StringIO(), io.StringIO()
    rc = ts.cmd_studio(studio_args(), out=out, err=err,
                       sensor=LINUX_SENSOR, local_hw=dict(LAPTOP_HW))
    assert rc == 0, err.getvalue()
    text = out.getvalue()
    assert "-c 4096 -ngl 99 -lm auto -ctk f16 -ctv f16" in text
    assert "puts all 36 dense blocks plus the output layer on GPU" in text
    assert "-ngl 36 " not in text
    for ch in NO_DASH:
        assert ch not in text


@pytest.mark.parametrize("explicit", [36, 37, 99])
def test_studio_dense_explicit_full_gpu_layers_emit_ngl99(explicit):
    s = ts.StudioSession(is_moe=False, model_layers=36, size_gib=4.68,
                         gpu_layers=explicit, quant_label="Q4_K_M",
                         local_hw=LAPTOP_HW, sensor=LINUX_SENSOR)
    flags = s.flags()
    assert ngl_of(flags) >= QWEN3_BLOCKS + 1
    assert ngl_of(flags) == FULL_NGL
    assert "--n-cpu-moe" not in flags


def test_studio_dense_partial_offload_stays_vram_driven():
    small = dict(LAPTOP_HW, vram_gib=3.0)
    s = ts.StudioSession(is_moe=False, model_layers=36, size_gib=4.68,
                         quant_label="Q4_K_M", local_hw=small,
                         sensor=LINUX_SENSOR)
    assert 0 < s.gpu_layers < QWEN3_BLOCKS
    flags = s.flags()
    assert ngl_of(flags) == s.gpu_layers
    assert ngl_of(flags) < QWEN3_BLOCKS
    assert "--n-cpu-moe" not in flags
    assert s.partial_offload_note() is not None
    assert "output layer" not in s.manifest()["why_it_helps"]

    manual = ts.StudioSession(is_moe=False, model_layers=36, size_gib=4.68,
                              gpu_layers=20, quant_label="Q4_K_M",
                              local_hw=LAPTOP_HW, sensor=LINUX_SENSOR)
    assert ngl_of(manual.flags()) == 20
    assert "--n-cpu-moe" not in manual.flags()


def test_share_plan_and_import_roundtrip_dense_36(monkeypatch):
    monkeypatch.setattr(autofit, "model_facts_from_gguf",
                        lambda path: qwen3_dense_facts())
    real_isfile = os.path.isfile
    monkeypatch.setattr(os.path, "isfile",
                        lambda p: str(p) == QWEN3_MODEL or real_isfile(p))
    prof = sp.build_profile_from_plan(dense_plan())
    assert prof["model_layers"] == QWEN3_BLOCKS
    assert prof["gpu_layers"] == QWEN3_BLOCKS
    assert prof["cpu_layers"] == 0
    flags = sp.profile_to_flags(prof)
    assert ngl_of(flags) == FULL_NGL
    assert ngl_of(flags) >= QWEN3_BLOCKS + 1
    assert "--n-cpu-moe" not in flags

    code = sp.encode_profile(prof)
    dec = sp.decode_profile(code)
    assert dec["gpu_layers"] == QWEN3_BLOCKS and dec["model_layers"] == QWEN3_BLOCKS
    assert sp.profile_to_flags(dec) == flags

    rep = sp.inspect_profile(code, local_hw=LAPTOP_HW)
    assert ngl_of(rep["flags"]) == FULL_NGL
    assert ngl_of(rep["safe_flags"]) >= QWEN3_BLOCKS + 1
    assert "--n-cpu-moe" not in rep["flags"]
    assert "--n-cpu-moe" not in rep["safe_flags"]
    assert "all 36 dense blocks plus the output layer on GPU" in rep["plain_text"]
    assert rep["auto_apply"] is False and rep["auto_launch"] is False


def test_share_and_import_cli_dense_flag_lines(monkeypatch):
    plan = dense_plan()
    monkeypatch.setattr(ascend, "run_ascend", lambda ns, progress=False: plan)
    monkeypatch.setattr(autofit, "model_facts_from_gguf",
                        lambda path: qwen3_dense_facts())
    real_isfile = os.path.isfile
    monkeypatch.setattr(os.path, "isfile",
                        lambda p: str(p) == QWEN3_MODEL or real_isfile(p))
    monkeypatch.setattr(sp, "local_hardware_summary",
                        lambda hw=None, os_name=None: dict(LAPTOP_HW))

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli.main(["share", "--model", QWEN3_MODEL])
    assert rc == 0, err.getvalue()
    text = out.getvalue()
    m = re.search(r"SAINT1-[A-Za-z0-9_-]+-[0-9a-f]{8}", text)
    assert m is not None
    flag_lines = [ln for ln in text.splitlines() if ln.startswith("Exact flags")]
    assert flag_lines and "-ngl 99" in flag_lines[0]
    assert "--n-cpu-moe" not in flag_lines[0]

    out_json = io.StringIO()
    with contextlib.redirect_stdout(out_json), contextlib.redirect_stderr(io.StringIO()):
        assert cli.main(["share", "--model", QWEN3_MODEL, "--json"]) == 0
    sj = json.loads(out_json.getvalue())
    assert ngl_of(sj["flags"]) == FULL_NGL
    assert "--n-cpu-moe" not in sj["flags"]

    code = m.group(0)
    imp_out = io.StringIO()
    with contextlib.redirect_stdout(imp_out), contextlib.redirect_stderr(io.StringIO()):
        assert cli.main(["import", code]) == 0
    imp_text = imp_out.getvalue()
    imp_flag_lines = [ln for ln in imp_text.splitlines()
                      if "Exact flags and parameters:" in ln or "Safe Auto-Adapted flags:" in ln]
    assert len(imp_flag_lines) == 2
    for ln in imp_flag_lines:
        assert "-ngl 99" in ln and "--n-cpu-moe" not in ln
    assert "all 36 dense blocks plus the output layer on GPU" in imp_text

    imp_json_out = io.StringIO()
    with contextlib.redirect_stdout(imp_json_out), contextlib.redirect_stderr(io.StringIO()):
        assert cli.main(["import", code, "--json"]) == 0
    ij = json.loads(imp_json_out.getvalue())
    assert ngl_of(ij["flags"]) >= QWEN3_BLOCKS + 1
    assert ngl_of(ij["safe_flags"]) >= QWEN3_BLOCKS + 1


def legacy_dense_profile(**over):
    p = {
        "engine": "llama.cpp", "context_length": 4096,
        "gpu_layers": QWEN3_BLOCKS, "cpu_layers": 0,
        "memory_cap_gib": 13.0, "load_mode": "auto",
        "kv_cache_k": "f16", "kv_cache_v": "f16", "quant_label": "Q4_K_M",
        "ssd_streaming": False, "stock_only": True, "opt_in_flags": [],
        "model_layers": QWEN3_BLOCKS, "size_gib": 4.68,
    }
    p.update(over)
    return p


def test_older_imported_code_with_ngl_equal_block_count_handled():
    legacy_code = sp.encode_profile(legacy_dense_profile())
    rep = sp.inspect_profile(legacy_code, local_hw=LAPTOP_HW)
    assert ngl_of(rep["flags"]) == FULL_NGL >= QWEN3_BLOCKS + 1
    assert ngl_of(rep["safe_flags"]) == FULL_NGL >= QWEN3_BLOCKS + 1
    assert "--n-cpu-moe" not in rep["flags"]
    assert "--n-cpu-moe" not in rep["safe_flags"]
    assert "all 36 dense blocks plus the output layer on GPU" in rep["plain_text"]

    no_ml = legacy_dense_profile(gpu_layers=20)
    del no_ml["model_layers"]
    assert ngl_of(sp.profile_to_flags(no_ml)) == 20

    partial = legacy_dense_profile(gpu_layers=20)
    pflags = sp.profile_to_flags(partial)
    assert ngl_of(pflags) == 20 and "--n-cpu-moe" not in pflags


def test_import_vram_reduction_for_dense_never_adds_n_cpu_moe():
    tight_hw = {"vram_gib": 4.0, "ram_gib": 16.0, "gpu_name": "Small GPU",
                "os_name": "linux"}
    code = sp.encode_profile(legacy_dense_profile())
    rep = sp.inspect_profile(code, local_hw=tight_hw)
    assert rep["safe_profile"]["gpu_layers"] < QWEN3_BLOCKS
    assert rep["safe_profile"]["cpu_layers"] == 0
    assert ngl_of(rep["safe_flags"]) == rep["safe_profile"]["gpu_layers"]
    assert "--n-cpu-moe" not in rep["safe_flags"]
    assert "--n-cpu-moe" not in rep["flags"]


def test_antinuke_import_gate_still_rejects_bad_dense_codes():
    good = legacy_dense_profile()
    code = sp.encode_profile(good)
    with pytest.raises(sp.ShareProfileError):
        sp.decode_profile(code[:-1] + ("0" if code[-1] != "0" else "1"))

    bad_family = legacy_dense_profile(model_family="qwen3; touch pwned")
    with pytest.raises(sp.ShareProfileError):
        sp.encode_profile(bad_family)

    bad_flag = legacy_dense_profile(opt_in_flags=["clock_power_override"])
    with pytest.raises(sp.ShareProfileError):
        sp.encode_profile(bad_flag)

    bad_layers = legacy_dense_profile(gpu_layers=5000)
    with pytest.raises(sp.ShareProfileError):
        sp.encode_profile(bad_layers)


def test_ssd_moe_plan_dense_full_uses_99_and_real_block_count():
    facts = qwen3_dense_facts()
    full = autofit.ssd_moe_plan(facts, vram_total_mib=16 * 1024,
                                cap_gib=13.0, total_ram_mib=15 * 1024,
                                context=4096, big_moe=True)
    assert full["split"]["n_layers"] == QWEN3_BLOCKS
    assert full["split"]["ngl"] == FULL_NGL
    assert ngl_of(full["launch_flags"]) == FULL_NGL
    assert "--n-cpu-moe" not in full["launch_flags"]
    text = "\n".join(autofit.render_ssd_moe(full))
    assert "output layer" in text

    tight = autofit.ssd_moe_plan(facts, vram_total_mib=3 * 1024,
                                 cap_gib=13.0, total_ram_mib=15 * 1024,
                                 context=4096)
    assert 0 <= tight["split"]["ngl"] < QWEN3_BLOCKS
    assert ngl_of(tight["launch_flags"]) == tight["split"]["ngl"]
    assert "--n-cpu-moe" not in tight["launch_flags"]


def test_moe_offload_flags_and_autofit_advice_hygiene():
    moe = {
        "engine": "llama.cpp", "context_length": 4096, "gpu_layers": 99,
        "cpu_layers": 14, "memory_cap_gib": 13.0, "load_mode": "mmap",
        "kv_cache_k": "f16", "kv_cache_v": "f16", "quant_label": "Q4_K_M",
        "ssd_streaming": False, "stock_only": True, "opt_in_flags": [],
        "model_layers": 40, "expert_gib": 20.0,
    }
    mflags = sp.profile_to_flags(moe)
    assert ngl_of(mflags) == 99
    assert mflags[mflags.index("--n-cpu-moe") + 1] == "14"

    advice = "\n".join(autofit._dense_advice())
    assert "-ngl 99" in advice and "output layer" in advice

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    changed = (
        "src/saint_observer/share_profile.py",
        "src/saint_observer/terminal_studio.py",
        "src/saint_observer/autofit.py",
        "src/saint_observer/llama_cpp_tune.py",
        "src/saint_observer/cli.py",
        "tests/test_gauntlet_fixes_20261222.py",
        "tests/test_dense_ngl_output_layer_20261222.py",
    )
    for rel in changed:
        with open(os.path.join(root, rel), encoding="utf-8") as fh:
            body = fh.read()
        for ch in NO_DASH:
            assert ch not in body, rel
