"""Focused tests for saint_observer.cli_ui (Update 2 interactive terminal UI).

Uses injected hardware, model scans, OS sensors and terminal streams. No GPU,
server or model process is started, no file is deleted, and Windows/macOS are
simulated sensors only, never claimed as real-machine tests.
"""
import ast
import io
import json
import os
import sys

import pytest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import cli, cli_ui, find_models as fm, guided_start as gs, oslayer

HW = {"gpu_name": "NVIDIA GeForce RTX 5060 Ti", "vram_total_mib": 16380.0,
      "vram_free_mib": 15000.0, "ram_total_mib": 65536.0,
      "ram_free_mib": 40000.0, "notes": []}

CPU_ONLY_HW = {"gpu_name": None, "vram_total_mib": None, "vram_free_mib": None,
               "ram_total_mib": 32768.0, "ram_free_mib": 20000.0, "notes": []}

OVER_PLAN = {
    "model": "demo.gguf", "fits": False, "top": None, "candidates": [],
    "n_fitting": 0, "rejected": [], "split": None, "cap_gib": 10.0,
    "vram_total_mib": 0.0, "notes": [],
    "over_limit": {
        "message": ("over the limit: demo.gguf does not fit this "
                    "card and memory setting in any layout Saint tried"),
        "closest_vram_mib": None,
        "fixes": [
            "a smaller quant of this model, or a smaller pack, reads fewer bytes per token",
            "a lower context size shrinks the KV cache",
        ],
    },
}

GPU_PREFLIGHT_OK = {
    "ok": True, "name": "NVIDIA GeForce RTX 5060 Ti", "driver_version": "570.00",
    "power_limit_w": 150.0, "power_default_limit_w": 150.0,
    "power_max_limit_w": 180.0, "clocks_max_sm_mhz": 3000.0,
    "clocks_max_mem_mhz": 3000.0,
}


def make_oversized_plan(hw=None):
    path = "/fake/models/demo.gguf"
    found = fm.FoundModel(
        path=path, size_bytes=30 * 1024 ** 3, format="gguf", source="models-dir",
        label="demo.gguf", parts=[path],
        fit={"verdict": "too-big", "reason": "30.0 GiB file is larger than the limit"},
        lay=fm.format_lay("gguf"))
    scan = fm.ScanResult(models=[found], hardware=hw or HW,
                         searched=["/fake/models"], notes=[])
    gdeps = gs.Deps(
        hardware=hw or HW, scan_fn=lambda dirs: scan,
        recommend_fn=lambda machine, model: {"engine_rows": [], "not_installed": []},
        cpu_fn=lambda: {}, has_tty=lambda: False,
        clock=lambda: ("20261215-230000", "2026-12-15T23:00:00Z"),
        autofit_fn=lambda chosen, h, cap: dict(OVER_PLAN))
    return gs.build_plan(deps=gdeps, os_sensor=oslayer.detect(
        platform_system="Linux", machine="x86_64", env={},
        which=lambda name: None, read_text=lambda p: None))


def run_ui(inputs, deps=None, tty=True):
    out = io.StringIO()
    err = io.StringIO()
    stdin = io.StringIO("".join(line + "\n" for line in inputs))
    ui = cli_ui.CliUi(stdin=stdin, stdout=out, stderr=err, deps=deps,
                      is_tty=(lambda: tty))
    rc = ui.run()
    return rc, out.getvalue(), err.getvalue()


class TestSimpleView:
    def test_simple_view_is_default_and_shows_hardware_models_and_plan(self, tmp_path):
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan,
                                os_sensor=oslayer.detect(
                                    platform_system="Linux", machine="x86_64",
                                    env={}, which=lambda n: None,
                                    read_text=lambda p: None))
        rc, out, _ = run_ui(["4"], deps)
        assert rc == 0
        assert "Saint CLI UI - Simple view" in out
        assert "Your hardware:" in out
        assert "RTX 5060 Ti" in out
        assert "Your models (1 found):" in out
        assert "demo.gguf" in out
        assert "Your guided plan (advice only):" in out
        assert "1. Open expert settings" in out
        assert "4. Quit" in out
        assert "Expert settings (advice only" not in out

    def test_expert_menu_lists_every_required_feature_and_returns_to_simple(self, tmp_path):
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan)
        # 1 opens expert settings, 12 goes back to simple view, 4 quits.
        rc, out, _ = run_ui(["1", "12", "4"], deps)
        assert rc == 0
        for title in (
            "Operating system notes",
            "Memory setting",
            "Basalt knobs",
            "Benchmarks: base vs update 1 vs update 2",
            "Slow-spot review (existing measurements only)",
            "Semi-trusted engine catalog (advice only)",
            "Roofline and drafting break-even (advice only)",
            "Cliff log replay (report only)",
            "GPU unlock (opt-in, at your own risk, prints commands only)",
            "Idle hardware (advice only)",
            "Export a result (sanitize and preview, no upload)",
            "Back to simple view",
        ):
            assert title in out
        # Returning to the simple view renders the simple header a second time.
        assert out.count("Saint CLI UI - Simple view") == 2

    def test_model_that_does_not_fit_shows_plain_what_to_try_on_small_gpu_and_cpu_only(self):
        small_gpu = make_oversized_plan()
        assert "what to try if it does not fit:" in cli_ui.CliUi(
            stdin=io.StringIO(), stdout=io.StringIO()).render_simple(small_gpu)
        cpu_only = make_oversized_plan(CPU_ONLY_HW)
        text = cli_ui.CliUi(stdin=io.StringIO(), stdout=io.StringIO()).render_simple(cpu_only)
        assert "what to try if it does not fit:" in text
        assert "this PC" in text
        assert "this card" not in text
        assert "a smaller quant" in text
        assert "a lower context size" in text


class TestOsNotes:
    def test_unknown_os_prints_exact_unconfirmed_phrase(self):
        sensor = oslayer.detect(platform_system="Plan9", machine="x86_64",
                                env={}, which=lambda n: None,
                                read_text=lambda p: None)
        deps = cli_ui.CliUiDeps(plan_fn=make_oversized_plan,
                                os_sensor=sensor)
        rc, out, _ = run_ui(["1", "1", "12", "4"], deps)
        assert rc == 0
        assert "Saint could not confirm support on this machine, so it will not recommend this." in out

    @pytest.mark.parametrize("system,machine", [
        ("Linux", "x86_64"),
        ("Windows", "AMD64"),
        ("Darwin", "arm64"),
    ])
    def test_os_notes_explain_platform_differences_on_simulated_systems(self, system, machine):
        sensor = oslayer.detect(platform_system=system, machine=machine,
                                env={}, which=lambda n: None,
                                read_text=lambda p: None)
        deps = cli_ui.CliUiDeps(plan_fn=make_oversized_plan, os_sensor=sensor)
        rc, out, _ = run_ui(["1", "1", "12", "4"], deps)
        assert rc == 0
        assert "Linux" in out and "Windows" in out and "macOS" in out


class TestGpuUnlockGate:
    def test_commands_are_hidden_before_confirmation_and_never_executed(self):
        calls = []

        def fake_run(argv):
            calls.append(list(argv))
            return "NVIDIA GeForce RTX 5060 Ti, 570.00, 150.00, 150.00, 180.00, 3000, 3000"

        sensor = oslayer.detect(platform_system="Linux", machine="x86_64",
                                env={}, which=lambda n: "/usr/bin/nvidia-smi",
                                read_text=lambda p: "",
                                run=lambda argv: type("R", (), {"returncode": 0, "stdout": "NVIDIA GeForce RTX 5060 Ti"})())
        assert sensor["features"]["gpu_unlock"] is True
        deps = cli_ui.CliUiDeps(plan_fn=make_oversized_plan,
                                os_sensor=sensor, gpu_run=fake_run)
        # Open expert settings (1), open GPU unlock (9), decline warning (n), back (12), quit (4).
        rc, out, _ = run_ui(["1", "9", "n", "12", "4"], deps)
        assert rc == 0
        assert "WARNING: Changing GPU power limits" in out
        assert "Not confirmed. No commands were shown." in out
        assert "nvidia-smi -pl" not in out
        assert "To rollback changes, run:" not in out
        assert calls == []

        # Accept the warning: commands and rollback appear, still only printed.
        rc2, out2, _ = run_ui(["1", "9", "y", "", "", "12", "4"], deps)
        assert rc2 == 0
        assert "nvidia-smi -pl 180" in out2
        assert "To rollback changes, run:" in out2
        assert "Saint did not run any of these." in out2
        # Only the read-only preflight query was ever passed to the runner.
        assert len(calls) == 1
        assert "--query-gpu=" in calls[0][1]

    def test_unknown_os_gpu_unlock_is_not_recommended(self):
        sensor = oslayer.detect(platform_system="Plan9", machine=None,
                                env={}, which=lambda n: None,
                                read_text=lambda p: None)
        deps = cli_ui.CliUiDeps(plan_fn=make_oversized_plan, os_sensor=sensor)
        rc, out, _ = run_ui(["1", "9", "12", "4"], deps)
        assert rc == 0
        assert "Saint could not confirm support on this machine, so it will not recommend this." in out
        assert "nvidia-smi -pl" not in out


class TestNonTerminalAndWrites:
    def test_non_terminal_stdin_prints_simple_plan_and_exits_without_waiting(self):
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan)
        rc, out, _ = run_ui([], deps, tty=False)
        assert rc == 0
        assert "Saint guided start" in out
        assert "Standard input is not a terminal" in out
        assert "Enter a number" not in out

    def test_cli_main_non_tty_exits_zero(self, monkeypatch):
        monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
        rc = cli.main(["cli-ui", "--model", "/nonexistent/model.gguf"])
        assert rc == 0

    def test_memory_and_profile_writes_need_explicit_y(self, tmp_path):
        plan = make_oversized_plan()
        state_dir = tmp_path / "state"
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan, state_dir=str(state_dir))
        # Decline the profile save: no profile file is created.
        rc, out, _ = run_ui(["2", "n", "4"], deps)
        assert rc == 0
        assert "Not saved. Nothing was written." in out
        assert not (state_dir / "profiles").exists()

        # Approve the profile save: exclusive new file plus backup and audit log.
        rc2, out2, _ = run_ui(["2", "y", "4"], deps)
        assert rc2 == 0
        assert "Saved the plan as" in out2
        profiles = list((state_dir / "profiles").glob("guided-profile-*.json"))
        assert len(profiles) == 1

    def test_export_previews_sanitized_bundle_without_upload_or_overwrite(self, tmp_path):
        measurement = tmp_path / "measurement.json"
        measurement.write_text(json.dumps({
            "host": "my-secret-host", "path": "/home/jin/models/demo.gguf",
            "decode_tps": 40.0,
        }), encoding="utf-8")
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan)
        # Open expert settings (1), export (11), decline write (blank), back (12), quit (4).
        rc, out, _ = run_ui(
            ["1", "11", str(measurement), "my-secret-host", "", "12", "4"], deps)
        assert rc == 0
        assert "preview only: nothing was written or uploaded." in out
        assert "my-secret-host" not in out

    def test_cli_ui_uses_only_standard_library_imports(self):
        path = os.path.join(SRC, "saint_observer", "cli_ui.py")
        with open(path, encoding="utf-8") as f:
            tree = ast.parse(f.read())
        allowed = set(sys.stdlib_module_names) | {"saint_observer"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] in allowed
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    assert node.module.split(".")[0] in allowed
