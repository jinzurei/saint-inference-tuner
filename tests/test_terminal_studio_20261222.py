"""Terminal-native v0.2.0 menu, Custom Build Studio, and MoE import fixes.

Offline tests with injected streams, sensors and hardware numbers. Nothing is
applied, launched or deleted, and no browser or local server is started.
"""
import io
import json
import os
import re
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
for _p in (SRC, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import test_tmproot  # noqa: F401,E402

from saint_observer import (  # noqa: E402
    cli, cli_ui, oslayer, share_profile as sp, terminal_studio as ts, web_ui,
)

NO_DASH = ("\u2014", "\u2013")
UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE
LEGACY_G99_CODE = (
    "SAINT1-eyJjIjo0MDk2LCJlIjoibGxhbWEuY3BwIiwiZiI6W10sImciOjk5LCJrIjoiZjE2IiwibCI6Im1tYXAiLCJtIjoxMy4wLCJuIjoxNCwibyI6dHJ1ZSwicSI6IlE0X0tfTSIsInMiOnRydWUsInYiOiJmMTYiLCJ3IjozMy41M30-a82b3ce9"
)
LAPTOP_HW = {"vram_gib": 15.9, "ram_gib": 14.7, "gpu_name": "RTX 5060 Ti", "os_name": "linux"}


class FakeTTY(io.StringIO):
    encoding = "utf-8"

    def isatty(self):
        return True

    def flush(self):
        pass


class AsciiTTY(io.StringIO):
    encoding = "ascii"

    def isatty(self):
        return True

    def flush(self):
        pass


def minimal_plan():
    return {
        "hardware": {}, "cpu": {}, "memory": {}, "models_found": 0,
        "chosen_model": {}, "actions": [], "notes": [], "os_notes": [],
    }


def make_sensor(name):
    plat = {"linux": "Linux", "windows": "Windows", "macos": "Darwin",
            "unknown": "Plan9"}[name]
    sysname = {"linux": "linux", "windows": "win32", "macos": "darwin",
               "unknown": "haiku"}[name]
    s = oslayer.detect(platform_system=plat, machine="x86_64", env={},
                       which=lambda n: None, read_text=lambda p: None,
                       run=lambda a: None)
    return s


def assert_clean_text(text):
    for ch in NO_DASH:
        assert ch not in text
    forbidden = ("ps" + "alm", "hy" + "mn", "pra" + "yer", "scrip" + "ture",
                 "bib" + "le", "gos" + "pel", "chu" + "rch", "li" + "turgy",
                 "bles" + "sing", "ortho" + "dox", "an" + "gel", "cr" + "oss")
    low = text.lower()
    for word in forbidden:
        assert not re.search(r"\b" + re.escape(word) + r"\b", low), word


def studio_args(**over):
    base = dict(
        model=None, dirs=None, no_scan=True, moe=None, context=None,
        memory_cap_gib=None, kv_type=None, quant_label=None,
        gpu_layers=None, cpu_layers=None, engine=None, ssd_streaming=False,
        include_hardware=False, technical=False, summary=False, json=False,
        export_spec=False, qr=False, vram_gib=15.9, ram_gib=14.7,
    )
    base.update(over)
    return type("StudioArgs", (), base)()


# ---------------------------------------------------------------------------
# 1. Bare saint and Saint are 100% terminal-native on TTY even with display set
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("program", ["saint", "Saint"])
@pytest.mark.parametrize("env_extra", [
    {"DISPLAY": ":0"},
    {"WAYLAND_DISPLAY": "wayland-1"},
    {"DISPLAY": ":1", "WAYLAND_DISPLAY": "wayland-1"},
])
def test_bare_saint_and_saint_tty_never_web_or_browser(monkeypatch, program, env_extra):
    monkeypatch.setattr(sys, "argv", [program])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    for k, v in env_extra.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(cli, "_graphical_desktop_available", lambda: True)

    def forbidden(*a, **kw):
        raise AssertionError("web UI or browser launch attempted")

    monkeypatch.setattr(web_ui, "serve", forbidden)
    monkeypatch.setattr(web_ui, "open_browser", forbidden)
    monkeypatch.setattr(web_ui, "make_server", forbidden)
    import webbrowser
    monkeypatch.setattr(webbrowser, "open", forbidden)

    launched = []
    monkeypatch.setattr(cli_ui, "cmd_cli_ui",
                        lambda a: launched.append(a.command) or 0)
    assert cli.main(None) == 0
    assert launched == ["cli-ui"]


@pytest.mark.parametrize("program", ["saint", "Saint"])
def test_bare_saint_non_tty_prints_clean_cli_help(monkeypatch, program, capsys):
    monkeypatch.setattr(sys, "argv", [program])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(web_ui, "serve",
                        lambda *a, **kw: pytest.fail("web serve called"))
    rc = cli.main(None)
    out = capsys.readouterr().out
    assert rc == 0
    assert "usage:" in out and "studio" in out and "ascend" in out
    assert "web ui" not in out.lower() and "browser" not in out.lower()
    assert_clean_text(out)


def test_cli_flag_kept_and_top_help_has_no_web_recommendation(monkeypatch, capsys):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    launched = []
    monkeypatch.setattr(cli_ui, "cmd_cli_ui",
                        lambda a: launched.append(a.command) or 0)
    assert cli.main(["--cli"]) == 0
    assert launched == ["cli-ui"]
    assert cli.main(["--help"]) == 0
    top_help = capsys.readouterr().out
    assert "--web" not in top_help
    assert "web ui" not in top_help.lower()
    assert "browser-launch" not in top_help.lower()
    assert "Custom Build Studio" in top_help or "studio" in top_help
    assert_clean_text(top_help)


# ---------------------------------------------------------------------------
# 2. Stylized terminal menu framing, wings, knotwork, flagship workflows
# ---------------------------------------------------------------------------

def test_menu_has_flagship_items_framing_and_zero_web(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    out = FakeTTY()
    deps = cli_ui.CliUiDeps(
        plan_fn=minimal_plan,
        os_sensor=make_sensor("linux"),
        scan_fn=lambda dirs: type("S", (), {"models": [], "hardware": {},
                                            "searched": [], "notes": []})())
    stdin = io.StringIO("4\n")
    ui = cli_ui.CliUi(stdin=stdin, stdout=out, stderr=io.StringIO(),
                      deps=deps, is_tty=lambda: True)
    assert ui.run() == 0
    text = out.getvalue()
    assert "Auto-Ascend" in text
    assert "Custom Build Studio" in text
    assert "Import" in text and "Inspect" in text
    assert "The Ascend Update (v0.2.0)" in text
    assert "╔" in text and "║" in text
    assert "◈═◈" in text or "◈" in text
    assert "/\\" in text
    assert "█" in text  # tall SAINT block lettering
    assert "web ui" not in text.lower() and "browser" not in text.lower()
    assert_clean_text(text)


def test_menu_ascii_fallback_and_ascii_bars(monkeypatch):
    monkeypatch.setenv("TERM", "xterm-256color")
    out = AsciiTTY()
    lines = cli_ui._hermes_header("SAINT", "The Ascend Update (v0.2.0)", out)
    text = "\n".join(lines)
    assert all(ord(ch) < 128 for ch in text)
    assert "╔" not in text and "◈" not in text
    assert "The Ascend Update (v0.2.0)" in text
    assert "/\\" in text and "<><>" in text
    bar = ts.vram_tradeoff_bar(14.0, 15.9, unicode_ok=False)
    assert "#" in bar and "░" not in bar and "█" not in bar
    assert_clean_text(text + "\n" + bar)


def test_menu_flagship_handlers_dispatch(monkeypatch):
    calls = []

    def fake_ascend(args, **kw):
        calls.append("ascend")
        return 0

    def fake_studio(args, **kw):
        calls.append("studio")
        return 0

    def fake_import(args, **kw):
        calls.append(("import", args.code))
        return 0

    from saint_observer import ascend, share_profile
    monkeypatch.setattr(ascend, "cmd_ascend", fake_ascend)
    monkeypatch.setattr(ts, "cmd_studio", fake_studio)
    monkeypatch.setattr(share_profile, "cmd_import", fake_import)
    deps = cli_ui.CliUiDeps(plan_fn=minimal_plan, os_sensor=make_sensor("linux"))
    stdin = io.StringIO("5\n6\n7\nSAINT1-testcode\n4\n")
    ui = cli_ui.CliUi(stdin=stdin, stdout=io.StringIO(), stderr=io.StringIO(),
                      deps=deps, is_tty=lambda: True)
    assert ui.run() == 0
    assert calls == ["ascend", "studio", ("import", "SAINT1-testcode")]


# ---------------------------------------------------------------------------
# 3. Studio flags, tradeoff bars, honest labels, deterministic export, privacy
# ---------------------------------------------------------------------------

def run_cli_json(argv, monkeypatch=None, sensor=None):
    import contextlib
    out, err = io.StringIO(), io.StringIO()
    cm = contextlib.redirect_stdout(out)
    with cm, contextlib.redirect_stderr(err):
        if sensor is not None:
            from unittest import mock
            with mock.patch.object(oslayer, "detect", return_value=sensor):
                rc = cli.main(argv)
        else:
            rc = cli.main(argv)
    assert rc == 0, err.getvalue() + out.getvalue()
    return json.loads(out.getvalue())


def test_dense_studio_zero_moe_flags_and_stock_badge():
    d = run_cli_json([
        "studio", "--model", "/private/home/alice/dense-custom.gguf",
        "--dense", "--gpu-layers", "21", "--json", "--no-scan",
        "--vram-gib", "15.9", "--ram-gib", "14.7",
    ])
    assert d["is_moe"] is False
    assert d["flags"][d["flags"].index("-ngl") + 1] == "21"
    assert "--n-cpu-moe" not in d["flags"]
    assert d["changes_output"] is False
    assert d["output_badge"] == ts.STOCK_BADGE
    assert "exact same output" not in d["output_badge"]
    assert d["launch_command"].startswith("systemd-run --user --scope -p MemoryMax=")
    decoded = sp.decode_profile(d["code"])
    assert "hardware" not in decoded and "cpu_layers" in decoded
    assert decoded["cpu_layers"] == 0
    assert "/private/home" not in json.dumps(d)
    assert "alice" not in d["code"]


def test_moe_studio_ngl99_ncm_and_opt_in_quant_badges():
    d = run_cli_json([
        "studio", "--model", "/models/big-moe.gguf", "--moe",
        "--cpu-layers", "14", "--context", "8192", "--kv-type", "q8_0",
        "--memory-cap-gib", "12", "--json", "--no-scan",
    ], sensor=make_sensor("linux"))
    assert d["is_moe"] is True
    assert d["flags"][d["flags"].index("-ngl") + 1] == "99"
    assert d["flags"][d["flags"].index("--n-cpu-moe") + 1] == "14"
    assert d["changes_output"] is True
    assert d["output_badge"] == "OPT-IN: changes output"
    assert "changes output" in d["output_status"]
    decoded = sp.decode_profile(d["code"])
    assert decoded["kv_cache_k"] == "q8_0" and decoded["stock_only"] is False

    q = run_cli_json([
        "studio", "--model", "/models/plain.gguf", "--dense",
        "--quant-label", "Q8_0", "--json", "--no-scan",
    ])
    assert q["changes_output"] is True and "changes output" in q["output_badge"]


def test_summary_bars_ssd_label_qr_and_technical(capsys):
    rc = cli.main([
        "studio", "--model", "/models/huge-moe.gguf", "--moe",
        "--memory-cap-gib", "6", "--context", "32768", "--ssd-streaming",
        "--summary", "--qr", "--technical", "--no-scan",
        "--vram-gib", "15.9", "--ram-gib", "14.7",
    ])
    out = capsys.readouterr().out
    assert rc == 0
    for needle in ("VRAM fit bar", "RAM pressure & SSD spill bar",
                   "Context-vs-Quant tradeoff / cliff graph",
                   "SSD-bound (unmeasured", ts.MOE_STOCK_BADGE,
                   "Why it helps", "Pros:", "Cons:", "sweet spot",
                   "Technical detail"):
        assert needle in out, needle
    assert "\u2580" in out or "\u2584" in out or "\u2588" in out
    assert "tok/s" in out  # speed statement is explicit about not claiming a number
    assert_clean_text(out)


def test_deterministic_manifest_digest_and_export_spec_and_qr_json():
    argv = [
        "studio", "--model", "/models/moe.gguf", "--moe", "--cpu-layers", "12",
        "--context", "4096", "--engine", "koboldcpp", "--json", "--no-scan",
        "--vram-gib", "15.9", "--ram-gib", "14.7",
    ]
    d1 = run_cli_json(argv, sensor=make_sensor("linux"))
    d2 = run_cli_json(argv, sensor=make_sensor("linux"))
    assert d1 == d2
    assert re.fullmatch(r"[0-9a-f]{64}", d1["spec_sha256"])
    assert len(d1["code"].split("-")[0]) == 6
    assert d1["engine"] == "koboldcpp"
    assert d1["profile"]["engine"] == "koboldcpp"
    assert d1["os"]["name"] == "linux" and "live" in d1["os"]["framing"]

    base_args = ["studio", "--model", "/models/moe.gguf", "--moe",
                 "--cpu-layers", "12", "--no-scan"]
    exp = run_cli_json(base_args + ["--export-spec", "--qr"])
    exp_json = run_cli_json(base_args + ["--json"])
    assert exp["code"] == exp_json["code"]
    assert exp["spec_sha256"] == exp_json["spec_sha256"]
    assert exp["code"].startswith("SAINT1-") and "qr_terminal" in exp


def test_privacy_default_vs_include_hardware_opt_in():
    d0 = run_cli_json(["studio", "--model", "/models/Qwen4-MoE.gguf", "--moe",
                       "--json", "--no-scan", "--vram-gib", "15.9",
                       "--ram-gib", "14.7"], sensor=make_sensor("linux"))
    dec0 = sp.decode_profile(d0["code"])
    assert "hardware" not in dec0 and "hardware" not in d0
    blob0 = json.dumps(dec0, sort_keys=True)
    assert "RTX" not in blob0 and "vram_gib" not in blob0 and "/" not in blob0

    d1 = run_cli_json(["studio", "--model", "/models/Qwen4-MoE.gguf", "--moe",
                       "--include-hardware", "--json", "--no-scan",
                       "--vram-gib", "15.9", "--ram-gib", "14.7"],
                      sensor=make_sensor("linux"))
    dec1 = sp.decode_profile(d1["code"])
    assert "hardware" in dec1
    assert dec1["hardware"]["os_name"] == "linux"


@pytest.mark.parametrize("os_name,simulated", [
    ("linux", False), ("windows", True), ("macos", True), ("unknown", True),
])
def test_studio_os_framing_in_json_and_simulated_caps(os_name, simulated):
    s = make_sensor(os_name)
    out = io.StringIO()
    rc = ts.cmd_studio(studio_args(json=True, memory_cap_gib=12),
                       out=out, err=io.StringIO(), sensor=s, local_hw=LAPTOP_HW)
    assert rc == 0
    d = json.loads(out.getvalue())
    if os_name == "unknown":
        assert UNKNOWN_PHRASE in d["os"]["framing"]
        assert UNKNOWN_PHRASE in " ".join(d["os_notes"])
        assert "systemd-run" not in d["launch_command"]
    elif simulated:
        assert "unit-tested" in d["os"]["framing"].lower()
        assert "systemd-run" not in d["launch_command"]
        assert "Saint detected" in " ".join(d["os_notes"])
    else:
        assert "Linux" in d["os"]["framing"]
        assert "systemd-run" in d["launch_command"]
        assert "Saint detected Linux." in " ".join(d["os_notes"])
    assert_clean_text(json.dumps(d))


def test_engine_catalog_has_44_engines_and_studio_supports_selection():
    assert len(ts.ENGINE_NAMES) == 44
    d = run_cli_json(["studio", "--engine", "vllm", "--dense", "--json",
                      "--no-scan", "--vram-gib", "24", "--ram-gib", "32"])
    assert d["engine"] == "vllm"
    assert sp.decode_profile(d["code"])["engine"] == "llama.cpp"


def test_interactive_studio_redraws_on_knob_change_and_toggles():
    out = io.StringIO()
    script = "k q8_0\nc 16384\ng 10\nt\nq\n"
    rc = ts.cmd_studio(
        studio_args(model="/models/moe.gguf", moe=True),
        out=out, err=io.StringIO(), stdin=io.StringIO(script),
        sensor=make_sensor("linux"), local_hw=LAPTOP_HW, is_tty=True)
    text = out.getvalue()
    assert rc == 0
    assert text.index(ts.MOE_STOCK_BADGE) < text.index("OPT-IN: changes output")
    assert "--n-cpu-moe 10" in text
    assert "16384" in text
    assert "Technical detail" in text
    assert "Final SAINT1 export: SAINT1-" in text
    assert_clean_text(text)


def test_interactive_studio_numbered_controls_and_dense_split():
    out = io.StringIO()
    script = "4\nq4_0\n5\n12\n6\n9\n8\n10\n"
    rc = ts.cmd_studio(
        studio_args(model="/models/dense.gguf", moe=False, gpu_layers=30),
        out=out, err=io.StringIO(), stdin=io.StringIO(script),
        sensor=make_sensor("linux"), local_hw=LAPTOP_HW, is_tty=True)
    text = out.getvalue()
    assert rc == 0
    assert "-ngl 12" in text and "--n-cpu-moe 12" not in text
    assert "OPT-IN: changes output" in text
    assert "engine llama.cpp" in text or "koboldcpp" in text
    assert_clean_text(text)


def test_celtic_knot_loading_bar_grows_in_both_modes():
    u0 = ts.knot_loading_bar(0, 10, "scan", unicode_ok=True)
    u1 = ts.knot_loading_bar(5, 10, "scan", unicode_ok=True)
    u2 = ts.knot_loading_bar(10, 10, "scan", unicode_ok=True)
    assert "⟡" in u1 and "⟡" not in u2 and "◈" in u2
    assert "··" in u0 and "·" not in u1.split("]")[0][:1]
    a1 = ts.knot_loading_bar(5, 10, "scan", unicode_ok=False)
    assert "<>" in a1 and all(ord(ch) < 128 for ch in a1)
    assert_clean_text(u0 + u1 + u2 + a1)


# ---------------------------------------------------------------------------
# 4 and 5. Caveat A and Caveat B import flag and VRAM behavior
# ---------------------------------------------------------------------------

def moe_profile(**over):
    p = {
        "engine": "llama.cpp", "context_length": 4096, "gpu_layers": 26,
        "cpu_layers": 14, "memory_cap_gib": 12.0, "load_mode": "mmap",
        "kv_cache_k": "f16", "kv_cache_v": "f16", "quant_label": "Q4_K_M",
        "ssd_streaming": True, "stock_only": True, "opt_in_flags": [],
        "model_layers": 40, "size_gib": 20.1, "expert_gib": 18.164,
        "nonexpert_gib": 0.0,
    }
    p.update(over)
    return p


def test_caveat_a_moe_and_dense_profile_to_flags():
    mflags = sp.profile_to_flags(moe_profile())
    assert mflags[mflags.index("-ngl") + 1] == "99"
    assert mflags[mflags.index("--n-cpu-moe") + 1] == "14"

    dflags = sp.profile_to_flags(moe_profile(
        cpu_layers=0, gpu_layers=20, ssd_streaming=False, expert_gib=0.0))
    assert dflags[dflags.index("-ngl") + 1] == "20"
    assert "--n-cpu-moe" not in dflags


def test_caveat_a_import_cli_moe_and_dense(monkeypatch):
    monkeypatch.setattr(sp, "local_hardware_summary", lambda hw=None, os_name=None: dict(LAPTOP_HW))
    mcode = sp.encode_profile(moe_profile())
    d = run_cli_json(["import", mcode, "--json"])
    assert d["flags"][d["flags"].index("-ngl") + 1] == "99"
    assert d["flags"][d["flags"].index("--n-cpu-moe") + 1] == "14"
    assert d["safe_flags"][d["safe_flags"].index("-ngl") + 1] == "99"
    assert d["safe_flags"][d["safe_flags"].index("--n-cpu-moe") + 1] == "14"

    dense = moe_profile(cpu_layers=0, gpu_layers=19, ssd_streaming=False,
                        expert_gib=0.0, nonexpert_gib=0.0)
    dcode = sp.encode_profile(dense)
    dd = run_cli_json(["import", dcode, "--json"])
    assert dd["flags"][dd["flags"].index("-ngl") + 1] == "19"
    assert "--n-cpu-moe" not in dd["flags"]
    assert "--n-cpu-moe" not in dd["safe_flags"]
    assert "--n-cpu-moe" not in dd["plain_text"]

    import contextlib
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert cli.main(["import", mcode]) == 0
    text = out.getvalue()
    assert "-ngl 99" in text and "--n-cpu-moe 14" in text
    assert "Imported Build vs Safe for Your Machine" in text
    assert_clean_text(text)


def test_caveat_b_exact_legacy_g99_code_on_laplace(monkeypatch):
    rep = sp.inspect_profile(LEGACY_G99_CODE, local_hw=LAPTOP_HW)
    codes = {h["code"] for h in rep["hazards"]}
    assert "vram_oom" not in codes
    assert "VRAM OOM" not in " ".join(rep["hazard_messages"])
    for flags in (rep["flags"], rep["safe_flags"]):
        assert flags[flags.index("-ngl") + 1] == "99"
        assert flags[flags.index("--n-cpu-moe") + 1] == "14"
    assert rep["safe_profile"]["cpu_layers"] == 14

    monkeypatch.setattr(sp, "local_hardware_summary",
                        lambda hw=None, os_name=None: dict(LAPTOP_HW))
    d = run_cli_json(["import", LEGACY_G99_CODE, "--json"])
    assert "vram_oom" not in {h["code"] for h in d["hazards"]}
    assert d["flags"][d["flags"].index("-ngl") + 1] == "99"
    assert d["flags"][d["flags"].index("--n-cpu-moe") + 1] == "14"
    assert "--n-cpu-moe 14" in d["plain_text"]
    assert "-ngl 99" in d["plain_text"]


# ---------------------------------------------------------------------------
# 6. Hygiene on new and changed sources
# ---------------------------------------------------------------------------

def test_new_and_changed_files_have_no_dashes_or_religious_text():
    root = os.path.dirname(HERE)
    for rel in (
        "src/saint_observer/terminal_studio.py",
        "src/saint_observer/share_profile.py",
        "src/saint_observer/cli_ui.py",
        "tests/test_terminal_studio_20261222.py",
    ):
        with open(os.path.join(root, rel), encoding="utf-8") as fh:
            text = fh.read()
        assert "\u2014" not in text and "\u2013" not in text, rel
        for word in ("ps" + "alm", "hy" + "mn", "pra" + "yer", "scrip" + "ture",
                     "bib" + "le", "gos" + "pel", "chu" + "rch", "li" + "turgy",
                     "bles" + "sing", "ortho" + "dox", "an" + "gel"):
            assert word not in text.lower(), (rel, word)
