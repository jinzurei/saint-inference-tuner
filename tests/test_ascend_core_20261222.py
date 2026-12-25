"""Unit tests for ascend core upgrades (2026-12-22):

1. ascend auto-model selection (find_models.scan, largest eligible model).
2. big-MoE SSD streaming mode (auto trigger, --goal ssd-moe, --big-moe).
3. dynamic context vs quant balancer (tiers, --context, Q6_K/Q8_0 cliffs).
4. zero em/en dashes in all new output.
"""
import io
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_tmproot  # noqa: F401
from saint_observer import ascend, autofit, autofit_cli, cli, context_quant
from saint_observer import cold_expert_tuner, find_models, oslayer

MIB = 1024 * 1024
GIB = 1024 * MIB


def _sensor(system="Linux", machine="x86_64"):
    return oslayer.detect(
        platform_system=system, machine=machine, env={},
        which=lambda _name: None, read_text=lambda _path: None)


def _hw(vram=16384, ram=65536):
    return {
        "gpu_name": "NVIDIA GeForce RTX 5060 Ti",
        "vram_total_mib": vram,
        "vram_free_mib": vram // 2,
        "ram_total_mib": ram,
        "ram_free_mib": ram // 2,
        "tmpfs_ram_bytes": 0,
    }


def _args(model=None, dirs=None, goal=None, big_moe=False, context=None,
          dry_run=True, technical=False):
    return types.SimpleNamespace(
        model=model, dirs=dirs or [], goal=goal, big_moe=big_moe,
        context=context, dry_run=dry_run, no_prompt=True, yes=False,
        json=False, technical=technical, engine_path=None, prompt=None,
        prompt_file=[], restarts_seen=0, active_gib=None, bandwidth_gbs=None,
        measured_tps=None, acceptance=None, draft_cost=None, draft_k=None,
        spec_type="ngram", shared_prefix_tokens=512, is_reasoning_model=False,
        budget_tokens=None, n_cpu_moe=False, apply_dir=None,
    )


def _moe_facts(name="FakeMoE-Q4_K_M.gguf", path="/fake/FakeMoE-Q4_K_M.gguf",
               size_gib=24.0, n_layers=40, other_gib=4.0):
    total = size_gib * GIB
    other = other_gib * GIB
    exp_each = max(0, total - other) / n_layers
    return {
        "name": name, "path": path, "architecture": "llama",
        "file_bytes": int(total), "other_bytes": int(other),
        "host_table_bytes": 0, "active_share": 0.2,
        "layers": [{"index": i, "expert_bytes": exp_each, "passes": 1}
                   for i in range(n_layers)],
        "looped": False,
        "loop": {"start": None, "end": None, "count": None},
        "kv": {"layers": n_layers, "kv_heads": 4, "head_dim": 128,
               "guessed": False},
    }


def _fm(path, size, fmt="gguf"):
    return find_models.FoundModel(
        path=path, size_bytes=size, format=fmt, source="custom",
        label=os.path.basename(path), fit={"verdict": "unknown", "reason": "fake"})


def _install_fake_model_readers(monkeypatch, facts_by_path=None, default_facts=None):
    def fake_facts(path):
        if facts_by_path and str(path) in facts_by_path:
            return facts_by_path[str(path)]
        if default_facts is not None:
            return default_facts
        return _moe_facts(name=os.path.basename(str(path)), path=str(path))

    def fake_cold(path, *args, **kwargs):
        assert str(path), "cold-experts must receive the model path"
        return types.SimpleNamespace(
            n_expert_used=8, n_moe_layers=40, expert_bytes_total=18 * GIB)

    monkeypatch.setattr(autofit, "model_facts_from_gguf", fake_facts)
    monkeypatch.setattr(cold_expert_tuner, "analyze", fake_cold)


def _assert_no_dash(text):
    assert "\u2014" not in text
    assert "\u2013" not in text


def _check(plan, name):
    return next(r for r in plan["checks"] if r["name"] == name)


# ---------------------------------------------------------------------------
# 1. Auto-model selection
# ---------------------------------------------------------------------------

def test_select_local_model_filters_junk_and_picks_largest():
    items = [
        _fm("/models/small.gguf", 5 * MIB),
        _fm("/models/mid.gguf", 12 * GIB),
        _fm("/models/big.gguf", 20 * GIB),
        _fm("/models/biggest.strata", 25 * GIB, "strata"),
        _fm("/models/pack.basalt", 18 * GIB, "basalt"),
        _fm("/models/ggml-vocab-huge.gguf", 90 * GIB),
        _fm("/models/zero.gguf", 0),
        _fm("/models/checkpoint.pth", 99 * GIB),
        _fm("/models/.venv/lib/junk.gguf", 99 * GIB),
        _fm("/opt/venv/models/junk.gguf", 99 * GIB),
        _fm("/models/weights.safetensors", 99 * GIB),
    ]
    picked = ascend.select_local_model(items)
    assert picked["path"] == "/models/biggest.strata"
    assert picked["format"] == "strata"
    rest = [m for m in items if not str(m.path).endswith(".strata")]
    picked2 = ascend.select_local_model(types.SimpleNamespace(models=rest))
    assert picked2["path"] == "/models/big.gguf"
    assert ascend.select_local_model([]) is None


def test_ascend_auto_selects_model_and_completes_model_checks(monkeypatch):
    models = [
        _fm("/fake/alpha.gguf", 18 * GIB, "gguf"),
        _fm("/fake/omega.gguf", 30 * GIB, "gguf"),
        _fm("/fake/ggml-vocab.gguf", 50 * GIB, "gguf"),
        _fm("/fake/empty.gguf", 0, "gguf"),
        _fm("/fake/junk.pth", 80 * GIB, "pytorch"),
    ]
    scan_result = find_models.ScanResult(
        models=models, notes=[], searched=[], hardware=_hw())
    calls = []

    def fake_scan(dirs=None, hardware=None, **kw):
        calls.append({"dirs": dirs, "hardware": hardware})
        return scan_result

    monkeypatch.setattr(find_models, "scan", fake_scan)
    _install_fake_model_readers(monkeypatch)
    args = _args(dry_run=True)
    plan = ascend.run_ascend(args, sensor=_sensor(), hw=_hw())

    assert plan["model_path"] == "/fake/omega.gguf"
    assert plan["model_auto_selected"] is True
    assert "auto-selected from local models" in plan["model_note"]
    assert calls, "find_models.scan must run when --model is omitted"

    for name in ("autofit", "cold-experts", "cuda-runtime-check",
                 "prompt-cache", "roofline"):
        rec = _check(plan, name)
        assert rec["status"] == "ok", (name, rec["reason"])
        assert rec["details"]["model_path"] == "/fake/omega.gguf"
        assert rec["details"]["model_auto_selected"] is True
        assert "auto-selected" in rec["technical"]

    text = ascend.render_text(plan)
    tech = ascend.render_text(plan, technical=True)
    assert "auto-selected from local models" in text
    assert "/fake/omega.gguf" in text
    _assert_no_dash(text)
    _assert_no_dash(tech)
    _assert_no_dash(ascend.render_json(plan))


def test_ascend_real_scan_discovers_gguf_strata_basalt(tmp_path, monkeypatch):
    def make(name, mib):
        p = tmp_path / name
        with open(str(p), "wb") as fh:
            fh.truncate(mib * MIB)
        return str(p)

    big_strata = make("largest.strata", 40)
    make("mid.gguf", 30)
    make("pack.basalt", 20)
    make("ggml-vocab-big.gguf", 200)
    make("zero.gguf", 0)
    make("tiny.gguf", 2)
    make("weights.pth", 300)
    venv_dir = tmp_path / ".venv" / "lib"
    venv_dir.mkdir(parents=True)
    with open(str(venv_dir / "venv-model.gguf"), "wb") as fh:
        fh.truncate(400 * MIB)

    monkeypatch.setattr(
        find_models, "default_search_dirs",
        lambda home=None: [("custom", str(tmp_path))])
    _install_fake_model_readers(monkeypatch)
    plan = ascend.run_ascend(_args(dirs=[str(tmp_path)]), sensor=_sensor(), hw=_hw())
    assert plan["model_path"] == big_strata
    assert plan["model_auto_selected"] is True
    _assert_no_dash(ascend.render_text(plan))


def test_ascend_explicit_model_not_overridden(monkeypatch):
    explicit = "/fake/chosen.gguf"
    monkeypatch.setattr(
        find_models, "scan",
        lambda **kw: find_models.ScanResult(
            models=[_fm("/fake/other.gguf", 90 * GIB)], hardware=_hw()))
    _install_fake_model_readers(monkeypatch)
    plan = ascend.run_ascend(_args(model=explicit), sensor=_sensor(), hw=_hw())
    assert plan["model_path"] == explicit
    assert plan["model_auto_selected"] is False
    assert "from --model" in ascend.render_text(plan)


def test_ascend_no_models_gives_helpful_message_and_dry_run_writes_nothing(
        monkeypatch, tmp_path):
    monkeypatch.setattr(
        find_models, "scan",
        lambda **kw: find_models.ScanResult(
            models=[_fm("/fake/ggml-vocab.gguf", 50 * GIB),
                    _fm("/fake/tiny.gguf", 1 * MIB),
                    _fm("/fake/stub.pth", 40 * GIB)],
            hardware=_hw()))
    plan = ascend.run_ascend(_args(dry_run=True), sensor=_sensor(), hw=_hw())
    assert plan["model_path"] is None
    assert plan["model_auto_selected"] is False
    assert plan["no_model_message"]
    assert "--model" in plan["no_model_message"]
    assert "~/models" in plan["no_model_message"]
    text = ascend.render_text(plan)
    assert "Pass --model" in text
    assert "No runnable local model was found" in text
    assert "auto-selected from local models" not in text
    _assert_no_dash(text)

    out, err = io.StringIO(), io.StringIO()
    apply_dir = tmp_path / "must-not-exist"
    args = _args(dry_run=True)
    args.apply_dir = str(apply_dir)
    rc = ascend.cmd_ascend(args, out=out, err=err, sensor=_sensor())
    assert rc == 0
    assert not os.path.exists(str(apply_dir))
    assert "--model" in out.getvalue()
    _assert_no_dash(out.getvalue())


def test_cli_parser_accepts_new_flags_and_end_to_end_dry_run(monkeypatch):
    parser = cli.build_parser("saint-tuner")
    ns = parser.parse_args([
        "ascend", "--dry-run", "--goal", "ssd-moe", "--big-moe",
        "--context", "16384"])
    assert ns.goal == "ssd-moe" and ns.big_moe is True and ns.context == 16384
    af = parser.parse_args([
        "autofit", "--model", "x.gguf", "--vram-mib", "16384", "--cap-gib", "14",
        "--goal", "ssd-moe", "--big-moe", "--context", "8192"])
    assert af.goal == "ssd-moe" and af.big_moe is True and af.context == 8192

    target = "/fake/cli-auto.gguf"
    monkeypatch.setattr(
        find_models, "scan",
        lambda **kw: find_models.ScanResult(
            models=[_fm(target, 20 * GIB)], hardware=_hw()))
    _install_fake_model_readers(monkeypatch)
    sensor = _sensor()
    monkeypatch.setattr(oslayer, "detect", lambda **kw: sensor)
    out, err = io.StringIO(), io.StringIO()
    old = sys.stdout
    sys.stdout = out
    try:
        rc = cli.main(["ascend", "--dry-run"])
    finally:
        sys.stdout = old
    assert rc == 0
    text = out.getvalue()
    assert "auto-selected from local models" in text
    assert target in text
    assert "[unavailable] autofit" not in text
    assert "[unavailable] cold-experts" not in text
    assert "[unavailable] cuda-runtime-check" not in text
    assert "[unavailable] prompt-cache" not in text
    assert "[unavailable] roofline" not in text
    _assert_no_dash(text)


# ---------------------------------------------------------------------------
# 2. Big-MoE SSD streaming mode
# ---------------------------------------------------------------------------

def _huge_ssd_facts():
    facts = _moe_facts(name="HugeMoE-Q4_K_M.gguf",
                       path="/fake/HugeMoE-Q4_K_M.gguf",
                       size_gib=96.0, n_layers=48, other_gib=8.0)
    facts["kv"] = {"layers": 48, "kv_heads": 4, "head_dim": 128}
    return facts


def _assert_ssd_launch_text(text):
    for needle in ("-lm mmap", "--n-cpu-moe", "-c", "-ctk", "llama-server",
                   "why it helps", "pros:", "cons:", "technical",
                   "Linux", "Windows", "macOS", "unified memory",
                   "page cache", "changes output", "laptop"):
        assert needle in text, needle
    assert "Saint never silently launches your server" in text
    assert "low tok/s" in text
    _assert_no_dash(text)


def test_autofit_ssd_moe_auto_triggered_when_over_vram_plus_ram():
    facts = _huge_ssd_facts()
    plan = autofit.plan(facts, 16384, 12.0, total_ram_mib=32768)
    ssd = plan["ssd_moe"]
    assert ssd["auto_triggered"] is True
    assert ssd["active"] is True
    assert ssd["changes_output"] is False
    assert ssd["kv"]["type"] == "f16"
    assert ssd["kv"]["opt_in_q8_0"]["changes_output"] is True
    assert ssd["split"]["n_cpu_moe"] > 0
    assert ssd["flags"][:2] == ["-lm", "mmap"]
    assert "--mmap" not in ssd["flags"]
    assert "--n-cpu-moe" in ssd["flags"]
    assert ssd["mmap"]["ssd_spill_gib"] > 0
    text = "\n".join(autofit.render_plan(plan, technical=True))
    _assert_ssd_launch_text(text)


def test_autofit_ssd_moe_explicit_goal_and_big_moe_flag():
    facts = _moe_facts(size_gib=20.0, other_gib=4.0)
    for kw in ({"goal": "ssd-moe"}, {"big_moe": True}):
        plan = autofit.plan(facts, 16384, 14.0, total_ram_mib=65536, **kw)
        ssd = plan["ssd_moe"]
        assert ssd["active"] is True
        assert ssd["auto_triggered"] is False
        assert ssd["explicit"] is True
        assert ssd["kv"]["label"] is None
        text = "\n".join(autofit.render_plan(plan, technical=True))
        _assert_ssd_launch_text(text)


def test_autofit_cli_goal_ssd_moe_and_big_moe(tmp_path, monkeypatch):
    model = tmp_path / "huge.gguf"
    model.write_bytes(b"fake gguf header replaced by monkeypatch")
    facts = _huge_ssd_facts()
    monkeypatch.setattr(autofit_cli.autofit, "model_facts_from_gguf",
                        lambda _p: facts)
    base = dict(model=str(model), vram_mib=16384, cap_gib=12.0,
                total_ram_mib=32768, context=8192, technical=True)

    args_goal = types.SimpleNamespace(goal="ssd-moe", big_moe=False, **base)
    out, err = io.StringIO(), io.StringIO()
    rc = autofit_cli.cmd_autofit(args_goal, sensor=_sensor(), out=out, err=err)
    assert rc == 0, err.getvalue()
    _assert_ssd_launch_text(out.getvalue())

    args_flag = types.SimpleNamespace(goal=None, big_moe=True, **base)
    out2, err2 = io.StringIO(), io.StringIO()
    rc2 = autofit_cli.cmd_autofit(args_flag, sensor=_sensor(), out=out2, err=err2)
    assert rc2 == 0, err2.getvalue()
    _assert_ssd_launch_text(out2.getvalue())

    args_bad = types.SimpleNamespace(goal="unknown-goal", big_moe=False, **base)
    out3, err3 = io.StringIO(), io.StringIO()
    rc3 = autofit_cli.cmd_autofit(args_bad, sensor=_sensor(), out=out3, err=err3)
    assert rc3 == 2
    assert "ssd-moe" in err3.getvalue()


def test_ascend_ssd_moe_auto_and_explicit(monkeypatch):
    huge = _huge_ssd_facts()
    monkeypatch.setattr(
        find_models, "scan",
        lambda **kw: find_models.ScanResult(
            models=[_fm(huge["path"], int(huge["file_bytes"]))], hardware=_hw(vram=16384, ram=32768)))
    _install_fake_model_readers(monkeypatch, default_facts=huge)

    auto_plan = ascend.run_ascend(_args(), sensor=_sensor(), hw=_hw(vram=16384, ram=32768))
    assert auto_plan["ssd_moe"]["active"] is True
    assert auto_plan["ssd_moe"]["auto_triggered"] is True
    rec = _check(auto_plan, "ssd-moe")
    assert rec["status"] == "ok" and rec["changes_output"] is False
    assert rec["details"]["model_path"] == huge["path"]
    _assert_ssd_launch_text(ascend.render_text(auto_plan, technical=True))

    smaller = _moe_facts(size_gib=18.0)
    monkeypatch.setattr(find_models, "scan", lambda **kw: find_models.ScanResult(models=[], hardware=_hw()))
    _install_fake_model_readers(monkeypatch, default_facts=smaller)
    for kw in ({"goal": "ssd-moe"}, {"big_moe": True}):
        p = ascend.run_ascend(_args(model="/fake/small.gguf", **kw),
                              sensor=_sensor(), hw=_hw(vram=16384, ram=32768))
        assert p["ssd_moe"]["active"] is True
        assert p["ssd_moe"]["explicit"] is True
        _assert_ssd_launch_text(ascend.render_text(p, technical=True))


# ---------------------------------------------------------------------------
# 3. Dynamic context vs quant balancing
# ---------------------------------------------------------------------------

def _cliff_facts():
    facts = _moe_facts(name="CliffMoE-Q4_K_M.gguf", size_gib=22.0,
                       n_layers=40, other_gib=4.0)
    facts["kv"] = {"layers": 40, "kv_heads": 4, "head_dim": 128}
    return facts


def test_context_quant_default_tiers_and_context_option():
    res = context_quant.balance_context_quant(
        _cliff_facts(), vram_mib=16384, ram_mib=65536)
    assert res["contexts"] == [4096, 8192, 16384, 32768]
    assert set(r["quant"] for r in res["candidates"]) == set(context_quant.QUANTS)
    assert len(res["candidates"]) == 16

    targeted = context_quant.balance_context_quant(
        _cliff_facts(), vram_mib=16384, ram_mib=65536, context=16384)
    assert targeted["contexts"] == [16384]
    assert all(r["context"] == 16384 for r in targeted["candidates"])


def test_context_quant_flags_q6k_q8k_cpu_cliff_and_recommends_fast_side():
    res = context_quant.balance_context_quant(
        _cliff_facts(), vram_mib=16384, ram_mib=65536)
    heavy_flagged = [r for r in res["candidates"]
                     if r["quant"] in ("Q6_K", "Q8_0") and r["quant_offload_cliff"]]
    assert heavy_flagged, "expected Q6_K or Q8_0 to push extra layers to CPU"
    for r in heavy_flagged:
        assert r["cpu_layers"] > r["reference_q4_cpu_layers"]
        assert r["decode_slowdown"] is True
        assert r["fast_side"] is False
        assert r["cliff_reasons"]

    assert res["heavy_quant_warnings"]
    assert any("Q6_K" in w or "Q8_0" in w for w in res["heavy_quant_warnings"])
    rec = res["recommendation"]
    assert rec is not None and rec["fast_side"] is True and rec["fits"] is True
    stock = res["stock_recommendation"]
    assert stock is not None and stock["quant"] == res["current_quant"]
    assert stock["changes_output"] is False
    for r in res["candidates"]:
        if r["quant"] != res["current_quant"]:
            assert r["changes_output"] is True
            assert "changes output" in r["weight_quant_note"]

    text = "\n".join(context_quant.render_context_quant(res, technical=True))
    assert "dynamic context vs quant balance" in text
    assert "cliff" in text and "decode slowdown" in text
    assert "Q6_K" in text and "Q8_0" in text
    assert "changes output" in text
    assert "stock" in text and "pros:" in text and "cons:" in text
    assert "Linux" in text and "Windows" in text and "macOS" in text
    _assert_no_dash(text)


def test_context_quant_wired_into_autofit_and_ascend(monkeypatch):
    facts = _cliff_facts()
    aplan = autofit.plan(facts, 16384, 24.0, requested_context=16384)
    assert aplan["context_quant"]["contexts"] == [16384]
    text = "\n".join(autofit.render_plan(aplan, technical=True))
    assert "dynamic context vs quant balance" in text
    assert "heavy-quant cliff warning" in text or "cliff warning" in text
    _assert_no_dash(text)

    monkeypatch.setattr(
        find_models, "scan",
        lambda **kw: find_models.ScanResult(
            models=[_fm("/fake/cliff.gguf", int(facts["file_bytes"]))],
            hardware=_hw()))
    _install_fake_model_readers(monkeypatch, default_facts=facts)
    p = ascend.run_ascend(_args(context=32768), sensor=_sensor(), hw=_hw())
    rec = _check(p, "context-quant")
    assert rec["status"] == "ok"
    assert rec["changes_output"] is False
    assert p["context_quant"]["contexts"] == [32768]
    out_text = ascend.render_text(p)
    assert "dynamic context vs quant balance" in out_text
    assert "context 32768" in out_text
    _assert_no_dash(out_text)


def test_autofit_cli_renders_context_quant_with_context(tmp_path, monkeypatch):
    model = tmp_path / "cliff.gguf"
    model.write_bytes(b"header stub")
    monkeypatch.setattr(autofit_cli.autofit, "model_facts_from_gguf",
                        lambda _p: _cliff_facts())
    args = types.SimpleNamespace(
        model=str(model), vram_mib=16384, cap_gib=24.0, total_ram_mib=65536,
        context=32768, technical=False, goal=None, big_moe=False)
    out, err = io.StringIO(), io.StringIO()
    rc = autofit_cli.cmd_autofit(args, sensor=_sensor(), out=out, err=err)
    assert rc == 0, err.getvalue()
    text = out.getvalue()
    assert "dynamic context vs quant balance" in text
    assert "@ 32768" in text
    assert "changes output" in text
    _assert_no_dash(text)
