"""Polish tests for 2026-12-22: split consistency, Celtic-knot bars, boot menu.

Covers items 1-4 of the boot-up web start menu and polish pass. No test deletes
files, writes to /tmp, pushes, or applies engine settings without confirmation.
"""
import hashlib
import io
import json
import os
import re
import sys
import threading
import types
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
for _p in (SRC, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pytest  # noqa: E402
import test_tmproot  # noqa: F401,E402

from saint_observer import (  # noqa: E402
    ascend, ascend_summary, autofit, cli, cold_expert_tuner, context_quant,
    cpu_topology, engine_recommender, find_models, gpu_unlock, idle_hardware,
    memory_cap, oslayer, speed_levers, visual_assets, web_ui,
)

try:
    import tomllib
except ImportError:  # Python 3.9 compatibility path
    tomllib = None

MIB = 1024 * 1024
GIB = 1024 * MIB
MODEL_PATH = "/fake/models/Qwen4-35B-A3B-Q4_K_M.gguf"
LAPTOP_GGUF = "/home/jin/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf"
NO_DASHES = ("\u2014", "\u2013")
ASSET_MD5 = "49b201b06b38e4fcab88f3fbe7a616fc"


class TtyUtf8(io.StringIO):
    @property
    def encoding(self):
        return "utf-8"

    def isatty(self):
        return True


class TtyAscii(io.StringIO):
    @property
    def encoding(self):
        return "ascii"

    def isatty(self):
        return True


class NonTty(io.StringIO):
    @property
    def encoding(self):
        return "utf-8"

    def isatty(self):
        return False


def _assert_clean(text):
    for dash in NO_DASHES:
        assert dash not in text
    assert "\x1b" not in text


def _sensor():
    return oslayer.detect(
        platform_system="Linux", machine="x86_64", env={},
        which=lambda _n: None, read_text=lambda _p: None)


def _hw(vram=16384, ram=65536):
    return {
        "gpu_name": "NVIDIA GeForce RTX 5060 Ti",
        "vram_total_mib": vram, "vram_free_mib": vram // 2,
        "ram_total_mib": ram, "ram_free_mib": ram // 2,
        "ram_available_mib": ram // 2, "tmpfs_ram_bytes": 0,
    }


def _args(**kw):
    base = dict(
        model=MODEL_PATH, dirs=[], goal=None, big_moe=False, context=4096,
        dry_run=True, no_prompt=True, no_progress=False, yes=False,
        launch=False, full=False, json=False, technical=False,
        engine_path=None, prompt=None, prompt_file=[], restarts_seen=0,
        active_gib=None, bandwidth_gbs=None, measured_tps=None,
        acceptance=None, draft_cost=None, draft_k=None, spec_type="ngram",
        shared_prefix_tokens=512, is_reasoning_model=False,
        budget_tokens=None, n_cpu_moe=False, apply_dir=None,
    )
    base.update(kw)
    return types.SimpleNamespace(**base)


def _laplace_like_facts():
    pattern = [
        498, 498, 498, 498, 498, 432, 432, 498, 432, 432,
        498, 432, 432, 498, 432, 432, 498, 432, 432, 498,
        432, 432, 498, 432, 432, 498, 432, 432, 498, 432,
        432, 498, 432, 432, 498, 498, 498, 498, 498, 498,
    ]
    layers = [{"index": i, "expert_bytes": int(pattern[i] * MIB), "passes": 1}
              for i in range(40)]
    other = int(2028.48 * MIB)
    exp_total = sum(l["expert_bytes"] for l in layers)
    return {
        "name": "Qwen4-35B-A3B-Q4_K_M.gguf", "path": MODEL_PATH,
        "architecture": "qwen4exp", "file_bytes": int(other + exp_total),
        "other_bytes": other, "host_table_bytes": int(13700.85 * MIB),
        "active_share": 0.2, "layers": layers, "looped": False,
        "loop": {"start": None, "end": None, "count": None},
        "kv": {"layers": 40, "kv_heads": 2, "head_dim": 256, "guessed": False},
    }


@pytest.fixture
def fake_machine(monkeypatch):
    facts = _laplace_like_facts()

    def fake_plan_data():
        return facts

    monkeypatch.setattr(autofit, "model_facts_from_gguf", lambda _p: fake_plan_data())
    monkeypatch.setattr(find_models, "detect_hardware", lambda: _hw())
    monkeypatch.setattr(find_models, "scan", lambda **kw: find_models.ScanResult(
        models=[find_models.FoundModel(
            path=MODEL_PATH, size_bytes=int(facts["file_bytes"]), format="gguf",
            source="custom", label=os.path.basename(MODEL_PATH),
            fit={"verdict": "fits", "reason": "test fit"})],
        notes=[], searched=[], hardware=_hw()))
    monkeypatch.setattr(
        engine_recommender, "model_facts_from_gguf",
        lambda p: {"format": "gguf", "file_name": os.path.basename(str(p)),
                   "name": "Qwen4-35B-A3B", "architecture": "qwen4exp",
                   "quant": "Q4_K_M", "file_size": int(facts["file_bytes"]),
                   "unique_total_b": int(facts["file_bytes"]),
                   "unique_expert_b": int(facts["file_bytes"] * 0.8),
                   "looped": False})
    monkeypatch.setattr(
        cold_expert_tuner, "analyze",
        lambda _p: types.SimpleNamespace(
            n_expert_used=8, n_moe_layers=40, expert_bytes_total=18 * GIB))
    monkeypatch.setattr(memory_cap, "machine_memory", lambda: {
        "total_mib": 65536, "total_gib": 64.0, "available_gib": 40.0,
        "safe_max_gib": 24.0, "hard_ceiling_gib": 28.0, "vram_total_gib": 16.0})
    monkeypatch.setattr(memory_cap, "saved_setting_gib", lambda: 20.0)
    monkeypatch.setattr(cpu_topology, "build_report", lambda sensor=None: {
        "topology": {"logical_cpus": 16, "physical_cores": 8, "is_hybrid": False}})
    monkeypatch.setattr(gpu_unlock, "preflight", lambda: {"ok": False, "reason": "test skip"})
    monkeypatch.setattr(idle_hardware, "report", lambda sensor=None: {"items": []})
    monkeypatch.setattr(speed_levers, "build_report", lambda: {"levers": [], "os": "linux"})
    monkeypatch.setattr(ascend, "_spawn_engine", mock.Mock())
    return facts


# ---------------------------------------------------------------------------
# 1. Consistent GPU/CPU layer split
# ---------------------------------------------------------------------------

def test_autofit_and_context_quant_share_layer_budget_math():
    facts = _laplace_like_facts()
    aplan = autofit.plan(facts, 16384, 20.0, requested_context=4096, total_ram_mib=65536)
    cand = aplan["active_budget_candidate"]
    stock = aplan["context_quant"]["stock_recommendation"]
    assert stock["context"] == 4096 == cand["context"]
    assert stock["gpu_layers"] == len(cand["gpu_layers"])
    assert stock["cpu_layers"] == len(cand["cpu_layers"])

    direct = context_quant.balance_context_quant(
        facts, vram_mib=16384, cap_gib=20.0, ram_mib=65536, context=4096)
    dstock = direct["stock_recommendation"]
    assert (dstock["gpu_layers"], dstock["cpu_layers"]) == (
        stock["gpu_layers"], stock["cpu_layers"])


def test_ascend_summary_never_contradicts_layer_split(fake_machine):
    for ctx in (4096, None, 8192):
        args = _args(context=ctx)
        plan = ascend.run_ascend(args, sensor=_sensor(), hw=_hw(), progress=False)
        af_top = plan["autofit_summary"]["top"]
        stock = plan["context_quant"]["stock_recommendation"]
        assert stock["context"] == af_top["context"]
        assert stock["gpu_layers"] == af_top["n_gpu_layers"]
        assert stock["cpu_layers"] == af_top["n_cpu_layers"]

        text = ascend_summary.render_summary(plan)
        _assert_clean(text)
        af_line = next(l for l in text.splitlines() if l.strip().startswith("Autofit split:"))
        sweet_line = next(l for l in text.splitlines() if "No-slowdown sweet spot" in l)
        m_af = re.search(r"(\d+) GPU / (\d+) CPU", af_line)
        m_sw = re.search(r"\((\d+) GPU / (\d+) CPU layers\)", sweet_line)
        if stock.get("context") == af_top.get("context") and m_af and m_sw:
            assert m_af.groups() == m_sw.groups()
        if ctx == 4096 or ctx is None:
            assert "context 4096" in text


def test_laplace_qwen4_4096_exact_split_when_model_present():
    if os.path.isfile(LAPTOP_GGUF):
        facts = autofit.model_facts_from_gguf(LAPTOP_GGUF)
        aplan = autofit.plan(facts, 16384, 20.0, requested_context=4096, total_ram_mib=65536)
        stock = aplan["context_quant"]["stock_recommendation"]
        assert stock["gpu_layers"] == 26 and stock["cpu_layers"] == 14
    else:
        cand = context_quant.balance_context_quant(
            _laplace_like_facts(), vram_mib=16384, cap_gib=20.0,
            ram_mib=65536, context=4096)["stock_recommendation"]
        assert cand["gpu_layers"] + cand["cpu_layers"] == 40


# ---------------------------------------------------------------------------
# 2. Growing Celtic-knot loading bars
# ---------------------------------------------------------------------------

def test_celtic_knot_bar_unicode_tty_grows_and_finishes():
    line0 = ascend.format_celtic_knot_bar(0, 5, "start", width=5, unicode_knot=True)
    line1 = ascend.format_celtic_knot_bar(1, 5, "one", width=5, unicode_knot=True)
    line3 = ascend.format_celtic_knot_bar(3, 5, "three", width=5, unicode_knot=True)
    line5 = ascend.format_celtic_knot_bar(5, 5, "done", width=5, unicode_knot=True)
    assert "⟡" in line1 and "◈" in line1
    assert line1.count("◈") < line3.count("◈") < line5.count("◈")
    assert "⟡" not in line5 and line5.count("◈") == line5.count("═") == 5
    assert "3/5" in line3 and "done" in line5
    assert "\r" not in line3 and "\x1b" not in line3
    for line in (line0, line1, line3, line5):
        _assert_clean(line)

    tty = TtyUtf8()
    bar = ascend.AscendProgressBar(total=5, stream=tty, width=5)
    for i in range(1, 6):
        bar.update(i, 5, "stage %d" % i)
    bar.finish()
    raw = tty.getvalue()
    assert "\r" in raw and "\n" in raw and "5/5" in raw
    assert "◈" in raw and "⟡" in raw
    _assert_clean(raw)


def test_celtic_knot_bar_ascii_fallback():
    tty = TtyAscii()
    bar = ascend.AscendProgressBar(total=4, stream=tty, width=4)
    assert bar.unicode_knot is False
    bar.update(1, 4, "weave")
    bar.advance("weave more")
    bar.finish()
    raw = tty.getvalue()
    assert all(ord(ch) < 128 for ch in raw)
    assert ("<>" in raw or "><" in raw) and "+" in raw and "-" in raw
    assert "4/4" in raw and "◈" not in raw and "⟡" not in raw
    assert "#" not in raw
    _assert_clean(raw)


def test_celtic_knot_progress_clean_piped_json_and_no_progress(fake_machine):
    piped = NonTty()
    quiet = ascend.AscendProgressBar(total=5, stream=piped)
    quiet.advance("checking")
    quiet.finish()
    assert piped.getvalue() == ""

    json_tty = TtyUtf8()
    rc = ascend.cmd_ascend(
        _args(json=True, no_progress=False, dry_run=True), out=json_tty,
        err=NonTty(), sensor=_sensor(), stdin=NonTty())
    assert rc == 0
    raw_json = json_tty.getvalue()
    assert "\r" not in raw_json
    _assert_clean(raw_json)
    parsed = json.loads(raw_json)
    assert parsed["model_path"] == MODEL_PATH

    no_prog_tty = TtyUtf8()
    rc = ascend.cmd_ascend(
        _args(json=False, no_progress=True, dry_run=True), out=no_prog_tty,
        err=NonTty(), sensor=_sensor(), stdin=NonTty())
    assert rc == 0
    assert "\r" not in no_prog_tty.getvalue()
    assert "Ascend Summary" in no_prog_tty.getvalue()

    plain_pipe = NonTty()
    ascend.cmd_ascend(
        _args(json=False, no_progress=False, dry_run=True), out=plain_pipe,
        err=NonTty(), sensor=_sensor(), stdin=NonTty())
    assert "\r" not in plain_pipe.getvalue()


def test_saint_ascend_subcommand_tty_shows_celtic_bar(fake_machine):
    tty = TtyUtf8()
    rc = ascend.cmd_ascend(
        _args(no_progress=False, dry_run=True), out=tty, err=NonTty(),
        sensor=_sensor(), stdin=NonTty())
    assert rc == 0
    raw = tty.getvalue()
    assert "◈" in raw and "25/25" in raw and "\r" in raw
    _assert_clean(raw)


# ---------------------------------------------------------------------------
# 3. saint / Saint entrypoints and boot routing
# ---------------------------------------------------------------------------

def test_pyproject_has_saint_and_capital_saint_scripts():
    assert tomllib is not None
    root = Path(SRC).parent / "pyproject.toml"
    with open(str(root), "rb") as fh:
        data = tomllib.load(fh)
    scripts = data["project"]["scripts"]
    assert scripts["saint"] == "saint_observer.cli:main"
    assert scripts["Saint"] == "saint_observer.cli:main"


def test_graphical_desktop_helper_rules():
    fn = cli._graphical_desktop_from_env
    assert fn({"DISPLAY": ":0"}, "linux") is True
    assert fn({"WAYLAND_DISPLAY": "wayland-1"}, "linux") is True
    assert fn({}, "linux") is False
    assert fn({}, "darwin") is True
    assert fn({"SSH_CONNECTION": "1.2.3.4 22"}, "darwin") is False
    assert fn({"SSH_CONNECTION": "1.2.3.4 22", "DISPLAY": ":10"}, "darwin") is True


@pytest.mark.parametrize("program", ["saint", "Saint"])
def test_bare_gui_invocation_boots_web_menu_and_opens_browser(monkeypatch, program, capsys):
    monkeypatch.setattr(sys, "argv", [program])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(cli, "_graphical_desktop_available", lambda: True)
    seen = {}

    class FakeServer:
        server_address = ("127.0.0.1", 8765)

        def serve_forever(self, poll_interval):
            raise KeyboardInterrupt

        def server_close(self):
            pass

    opened = []
    monkeypatch.setattr(web_ui, "make_server", lambda *a, **kw: FakeServer())
    monkeypatch.setattr(web_ui, "default_deps", lambda dirs=None: {})
    monkeypatch.setattr(web_ui, "open_browser", lambda url: opened.append(url))
    rc = cli.main(None)
    assert rc == 0
    out = capsys.readouterr().out
    assert "http://127.0.0.1:8765/" in out
    assert "Press Ctrl+C to stop" in out
    assert opened == ["http://127.0.0.1:8765/"]


@pytest.mark.parametrize("argv", [["--cli"], ["--no-browser"], ["Saint"]])
def test_bare_cli_flags_and_headless_fallback_to_cli_ui(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["Saint"] + (argv if argv != ["Saint"] else []))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(cli, "_graphical_desktop_available", lambda: False)
    seen = []
    monkeypatch.setattr(cli, "_main", lambda a=None: seen.append(list(a)) or 0)
    assert cli.main(None) == 0
    assert seen == [["cli-ui"]]

    # Even when a desktop display exists, explicit --cli or --no-browser wins.
    for flag in ("--cli", "--no-browser"):
        seen.clear()
        monkeypatch.setattr(cli, "_graphical_desktop_available", lambda: True)
        assert cli.main([flag]) == 0
        assert seen == [["cli-ui"]]


def test_bare_gui_serve_flag_and_subcommand_ascend_direct(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["Saint"])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(cli, "_graphical_desktop_available", lambda: True)
    served = []
    monkeypatch.setattr(web_ui, "serve", lambda args, out=None: served.append(args) or 0)
    assert cli.main(None) == 0
    assert len(served) == 1
    assert served[0].host == "127.0.0.1"
    assert served[0].launch_browser is True and served[0].no_browser is False

    from saint_observer import why_coverage
    assert "ascend" in why_coverage.SELF_EXPLAINED
    called = []
    monkeypatch.setattr(ascend, "cmd_ascend", lambda a: called.append(a) or 0)
    assert cli.main(["ascend", "--dry-run"]) == 0
    assert len(called) == 1


# ---------------------------------------------------------------------------
# 4. Embedded visual assets, Web UI design, and /api/ascend
# ---------------------------------------------------------------------------

def test_visual_assets_exact_and_self_contained():
    src_text = Path(visual_assets.__file__).read_text(encoding="utf-8")
    assert "/home/jin" not in src_text and "open(" not in src_text
    exact = {
        "version": visual_assets.VERSION,
        "palette": visual_assets.PALETTE,
        "lattice": visual_assets.LATTICE,
        "angel_map": visual_assets.ANGEL_MAP,
        "angel_cols": visual_assets.ANGEL_COLS,
        "angel_rows": visual_assets.ANGEL_ROWS,
        "border_corner_28x28": visual_assets.BORDER_CORNER_28X28,
        "border_horiz_64x28": visual_assets.BORDER_HORIZ_64X28,
    }
    digest = hashlib.md5(
        json.dumps(exact, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == ASSET_MD5
    assert visual_assets.LATTICE == {
        "px": 19.313, "py": 36.437, "dim_dy": 7, "r_big": 6.5, "r_dim": 2.85}
    assert len(visual_assets.ANGEL_MAP) == 42
    assert all(len(r) == 48 for r in visual_assets.ANGEL_MAP)
    assert len(visual_assets.BORDER_CORNER_28X28) == 28
    assert all(len(r) == 28 for r in visual_assets.BORDER_CORNER_28X28)
    assert all(len(r) == 64 for r in visual_assets.BORDER_HORIZ_64X28)


def test_boot_menu_html_assets_knot_canvas_and_safety():
    html = web_ui.PAGE
    assert '<html lang="en" data-view="simple">' in html
    assert 'id="orthodox-dither-border"' in html and "<canvas" in html
    assert "BAYER4" in html and "bayer-4x4" in html
    for color in ("#C62828", "#C59B38", "#1A1715", "#161616", "#F3EFE6"):
        assert color in html
    assert visual_assets.BORDER_CORNER_28X28[0] in html
    assert visual_assets.BORDER_HORIZ_64X28[0] in html

    assert 'id="saint-wordmark"' in html and "<svg" in html
    assert "<title>SAINT</title>" in html
    assert "The Ascend Update" in html and "v0.2.0" in html

    assert 'id="angel-emblem-canvas"' in html
    assert "19.313" in html and "36.437" in html and "6.5" in html and "2.85" in html
    assert "#DC143C" in html and "dim_dy" in html
    assert 'id="celtic-knot-bar"' in html and "drawKnotBar" in html

    assert 'id="ascend-run"' in html and ">ASCEND</button>" in html
    assert 'id="apply-modal"' in html and "confirm: true" in html
    for label in ("Overview / Ascend", "Models", "Engines", "Memory Slider", "Technical Details"):
        assert label in html
    assert "Best of Saint" in html and "Stock (exact same output)" in html
    assert 'Opt-in ("changes output")' in html
    assert "Dark Charcoal / Warm Parchment" in html and "--bg: #161616" in html

    assert "http://" not in html and "https://" not in html
    assert "<link" not in html and "<script src" not in html
    assert not re.search(r"src\s*=\s*['\"]", html)
    for dash in NO_DASHES:
        assert dash not in html
    p = html.lower()
    assert not re.search(
        r"\b(god|lord|jesus|christ|amen|psalm|bible|scripture|holy|prayer|gospel|hallelujah)\b",
        p)


def _http_request(base, path, method="GET", body=None):
    req = urllib.request.Request(
        base + path, data=body, method=method,
        headers={"Content-Type": "application/json"} if body is not None else {})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_api_ascend_routes_and_no_silent_apply(monkeypatch):
    calls = []
    progress_state = {"running": False, "done": 25, "total": 25, "label": "Complete", "steps": []}

    def fake_ascend(params=None):
        calls.append(params or {})
        return {
            "ascend_summary": "Ascend Summary: 26 GPU / 14 CPU",
            "card": {"gpu_layers": 26, "cpu_layers": 14, "engine": "llama.cpp"},
            "progress": progress_state,
        }

    saved = []

    def fake_memory_save(cap):
        saved.append(cap)
        return {"old_gib": 16.0, "new_gib": cap}

    deps = {
        "ascend": fake_ascend,
        "ascend_progress": lambda: dict(progress_state),
        "memory_save": fake_memory_save,
    }
    server = web_ui.make_server("127.0.0.1", 0, deps=deps)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    base = "http://127.0.0.1:%d" % server.server_address[1]
    try:
        code, page_html = None, None
        with urllib.request.urlopen(base + "/", timeout=10) as r:
            assert r.status == 200
            page_html = r.read().decode("utf-8")
        assert 'id="saint-wordmark"' in page_html

        code, d = _http_request(base, "/api/ascend?context=4096")
        assert code == 200 and d["ok"] is True
        assert "ascend_summary" in d and "progress" in d

        code, d = _http_request(base, "/api/ascend", method="POST", body=b"{}")
        assert code == 200 and d["ok"] is True

        calls.clear()
        code, d = _http_request(
            base, "/api/ascend", method="POST",
            body=json.dumps({"apply": True}).encode("utf-8"))
        assert code == 400 and d["ok"] is False
        assert calls == [] and saved == []

        code, d = _http_request(base, "/api/ascend-progress")
        assert code == 200 and d["ok"] is True and d["done"] == 25

        code, _ = _http_request(base, "/api/memory", method="POST", body=b'{"cap_gib": 18}')
        assert code == 400 and saved == []
        code, d = _http_request(
            base, "/api/memory", method="POST",
            body=json.dumps({"cap_gib": 18, "confirm": True}).encode("utf-8"))
        assert code == 200 and d["ok"] is True and saved == [18]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


def test_web_ascend_payload_real_run_matches_summary(fake_machine):
    data = web_ui._web_ascend_payload({"context": 4096})
    assert data["applied"] is False and data["advice_only"] is True
    card = data["card"]
    assert card["gpu_layers"] is not None
    assert card["gpu_layers"] == card["sweet_spot"]["gpu_layers"]
    assert card["cpu_layers"] == card["sweet_spot"]["cpu_layers"]
    assert data["progress"]["done"] == data["progress"]["total"] == 25
    assert len(data["steps"]) == 25
    assert "Autofit split:" in data["ascend_summary"]
    for dash in NO_DASHES:
        assert dash not in json.dumps(data["summary_lines"])
