"""Focused tests for saint_observer.cli_ui (Update 2 interactive terminal UI).

Uses injected hardware, model scans, OS sensors and terminal streams. No GPU,
server or model process is started, no file is deleted, and Windows/macOS are
simulated sensors only, never claimed as real-machine tests.
"""
import ast
import io
import json
import os
import socket
import struct
import sys

import pytest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import cli, cli_ui, find_models as fm, gpu_unlock, guided_start as gs, oslayer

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


BACK = str(len(cli_ui.EXPERT_FEATURES) + 1)
QUIT_EXPERT = str(len(cli_ui.EXPERT_FEATURES) + 2)


def menu_number(fid):
    return str(next(i for i, (name, _) in enumerate(cli_ui.EXPERT_FEATURES, 1)
                    if name == fid))


def unknown_sensor():
    return oslayer.detect(platform_system="Plan9", machine="x86_64",
                          env={}, which=lambda n: None,
                          read_text=lambda p: None)


def write_tiny_moe_gguf(path):
    from saint_observer import gguf_bytes as gb
    meta = {
        "general.architecture": (8, "qwen3moe"),
        "qwen3moe.block_count": (4, 2),
        "qwen3moe.expert_count": (4, 4),
        "qwen3moe.expert_used_count": (4, 2),
        "general.alignment": (4, 32),
    }
    tensors = [
        ("blk.0.ffn_gate_exps.weight", [32, 4, 4], 0),
        ("blk.0.ffn_up_exps.weight", [32, 4, 4], 0),
        ("blk.0.ffn_down_exps.weight", [32, 4, 4], 0),
        ("blk.1.ffn_gate_exps.weight", [32, 4, 4], 0),
        ("blk.0.attn_q.weight", [8, 8], 0),
    ]

    def put_str(f, text):
        data = text.encode("utf-8")
        f.write(struct.pack("<Q", len(data)))
        f.write(data)

    with open(path, "xb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, len(tensors), len(meta)))
        for key, (vt, val) in meta.items():
            put_str(f, key)
            f.write(struct.pack("<I", vt))
            if vt == 8:
                put_str(f, val)
            else:
                f.write(struct.pack("<" + gb.GGUF_VALUE_FMT[vt], val))
        offset = 0
        for name, dims, ggml_type in tensors:
            block_size, block_bytes = gb.GGML_BLOCK[ggml_type]
            n_el = 1
            for d in dims:
                n_el *= d
            size = ((n_el + block_size - 1) // block_size) * block_bytes
            put_str(f, name)
            f.write(struct.pack("<I", len(dims)))
            for d in dims:
                f.write(struct.pack("<Q", d))
            f.write(struct.pack("<IQ", ggml_type, offset))
            offset += size
        header_end = f.tell()
        f.write(b"\x00" * ((32 - header_end % 32) % 32))
        f.write(b"\x00" * offset)
    return str(path)


def run_ui(inputs, deps=None, tty=True, technical=False):
    out = io.StringIO()
    err = io.StringIO()
    stdin = io.StringIO("".join(line + "\n" for line in inputs))
    ui = cli_ui.CliUi(stdin=stdin, stdout=out, stderr=err, deps=deps,
                      is_tty=(lambda: tty), technical=technical)
    rc = ui.run()
    return rc, out.getvalue(), err.getvalue()


class TestAb33ReplayExpertMenu:
    def test_multiple_saved_results_keep_incompatible_runs_separate(
            self, tmp_path):
        results = []
        command = (
            "/home/jin/llama.cpp/opt/llama-b12977/llama-server "
            "-m /models/test.gguf -n-cpu-moe 6 "
        )
        for folder, context in (("record one", 8192), ("record two", 4096)):
            output = tmp_path / folder
            output.mkdir()
            source = output / "ab_result.json"
            runs = []
            for pair_index, b_decode in enumerate(
                    (110.0, 90.0, 110.0, 90.0)):
                for arm in ("A", "B"):
                    decode = 100.0 if arm == "A" else b_decode
                    runs.append({
                        "arm": arm, "status": "complete",
                        "run_id": "pair-%d-%s" % (pair_index + 1, arm),
                        "result": {
                            "decode_tps": decode, "prompt_tps": decode * 10},
                        "prompt_token_md5": {
                            prompt_id: "same-%s" % prompt_id
                            for prompt_id in (
                                "code", "math", "json", "prose", "agentic",
                                "long")},
                    })
            source.write_text(json.dumps({"runs": runs}), encoding="utf-8")
            (output / "launch.log").write_text(
                "run-001-A: %s-c %d -lm mmap\n"
                "run-001-B: %s-c %d -lm dio\n"
                % (command, context, command, context),
                encoding="utf-8")
            results.append(str(source))

        rc, out, err = run_ui(
            ["1", menu_number("ab33-replay"), results[0], results[1], "",
             BACK, "4"])

        assert rc == 0
        assert err == ""
        assert "Separate record 1" in out
        assert "Separate record 2" in out
        assert "launch configuration differs from other inputs" in out
        assert "Pooled complete pairs:" not in out
        assert out.count("storage decision: inconclusive") == 2
        assert out.count("speed measurement verdict: inconclusive") == 2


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
        # 1 opens expert settings, BACK returns to simple view, 4 quits.
        rc, out, _ = run_ui(["1", BACK, "4"], deps)
        assert rc == 0
        for title in (
            "Operating system notes",
            "Memory setting",
            "Basalt knobs",
            "Benchmarks: base vs update 1 vs update 2",
            "Update 2 findings and bounded open evidence (read-only, not accepted)",
            "Slow-spot review (existing measurements only)",
            "Semi-trusted engine catalog (advice only)",
            "Roofline and drafting break-even (advice only)",
            "Cliff log replay (report only)",
            "GPU unlock (opt-in, at your own risk, yes or no)",
            "Idle hardware (advice only)",
            "Export a result (sanitize and preview, no upload)",
            "Diagnose bottlenecks (advice first; memory fix asks y/N)",
            "Engine recommender and speed ladder (advice only)",
            "Speed levers past 350 tok/s (stock weights, advice only)",
            "TurboQuant KV support per engine (read-only, changes output, opt-in)",
            "Prompt cache reuse advice (read-only, output-neutral)",
            "Time to a finished answer (saved responses only)",
            "Warm-pair routing advice (short vs long draft)",
            "Reasoning context guard (advice only)",
            "Thinking-budget hint (changes output, opt-in)",
            "Spec policy: draft length and early stop (caller-supplied observations, read-only)",
            "Shared-expert dedup loop plan (caller-supplied GGUF header, read-only)",
            "Cold-expert cache plan (read-only GGUF advice)",
            "Bandwidth pool and expert-layer split (advice only)",
            "Tensor split (caller-supplied sizes, advice only)",
            "Head-to-head engine results and engine list",
            "GGUF integrity audit (read-only, stock weights)",
            "Weight-level tensor audit (report only, zero edits)",
            "Snapshot contents report (read-only, no server contact)",
            "Server adapter contract check (read-only GETs, PASS/FAIL report)",
            "Daily observer report (Markdown preview, optional unique save)",
            "Find local models (read-only)",
            "Rotate logs (dry-run preview only, no changes)",
            "One observer sample, printed (read-only, same as saint-tuner once)",
            "Snapshot verify (read-only, checks the saved file against the manifest SHA-256, no server contact)",
            "Snapshot speedup (cold ms vs warm ms ratio, prints the ratio only)",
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
        rc, out, _ = run_ui(["1", "1", BACK, "4"], deps)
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
        rc, out, _ = run_ui(["1", "1", BACK, "4"], deps)
        assert rc == 0
        assert "Linux" in out and "Windows" in out and "macOS" in out


class TestEngineCatalogMenu:
    def test_catalog_without_model_path_keeps_technical_detail_opt_in(self):
        deps = cli_ui.CliUiDeps(plan_fn=make_oversized_plan,
                                os_sensor=unknown_sensor())
        rc, out, _ = run_ui(
            ["1", menu_number("engine-catalog"), "", "n", BACK, "4"], deps)
        assert rc == 0
        assert "Semi-trusted engine catalog:" in out
        assert "Why it may help, with pros and cons:" in out
        assert "pros:" in out and "cons:" in out
        assert "trust" in out.lower() or "wide" in out.lower()
        assert "changes output" in out
        assert "Technical detail:" not in out
        assert "  hardware:" not in out
        assert "Operating system: Saint could not confirm support on this machine, so it will not recommend this." in out
        assert "Saint could not confirm support on this machine, so it will not recommend this." in out

    def test_catalog_with_model_path_shows_machine_aware_advice_and_detail(self, tmp_path):
        model = write_tiny_moe_gguf(tmp_path / "catalog-aware.gguf")
        deps = cli_ui.CliUiDeps(plan_fn=make_oversized_plan,
                                os_sensor=oslayer.detect(
                                    platform_system="Linux",
                                    machine="x86_64", env={},
                                    which=lambda name: None,
                                    read_text=lambda path: None))
        rc, out, _ = run_ui(
            ["1", menu_number("engine-catalog"), model, "y", BACK, "4"],
            deps)
        assert rc == 0
        assert "For catalog-aware.gguf on" in out
        assert "machine and model-aware" in out.lower()
        assert "Technical detail:" in out
        assert "  hardware:" in out
        assert "machine:" in out and "model:" in out
        assert "Saint never installs, starts, or switches" in out

    @pytest.mark.parametrize("system,machine,detected", [
        ("Linux", "x86_64", "Operating system: Saint detected Linux."),
        ("Windows", "AMD64", "Operating system: Saint detected Windows."),
        ("Darwin", "arm64", "Operating system: Saint detected macOS"),
        ("Plan9", "x86_64",
         "Operating system: Saint could not confirm support on this machine, so it will not recommend this."),
    ])
    def test_catalog_explains_os_differences(self, system, machine, detected):
        sensor = oslayer.detect(
            platform_system=system, machine=machine, env={},
            which=lambda name: None, read_text=lambda path: None)
        deps = cli_ui.CliUiDeps(plan_fn=make_oversized_plan,
                                os_sensor=sensor)
        rc, out, _ = run_ui(
            ["1", menu_number("engine-catalog"), "", "n", BACK, "4"], deps)
        assert rc == 0
        assert detected in out
        assert "Linux:" in out and "Windows:" in out and "macOS:" in out
        if system == "Plan9":
            assert "Saint could not confirm support on this machine, so it will not recommend this." in out


class TestGpuUnlockGate:
    AMD_IGPU_CARD = {"card": "card1", "driver": "amdgpu", "vendor": "amd",
                     "kind": "integrated",
                     "name": "AMD Radeon 610M (Granite Ridge iGPU)",
                     "device_id": "13c0"}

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
                                os_sensor=sensor, gpu_run=fake_run,
                                gpu_cards=[self.AMD_IGPU_CARD])
        # Open expert settings (1), open GPU unlock, decline warning (n), back, quit (4).
        rc, out, _ = run_ui(["1", menu_number("gpu-unlock"), "n", "n", "n", BACK, "4"], deps)
        assert rc == 0
        assert "Saint detected Linux." in out
        assert "WARNING: Changing GPU power limits" in out
        assert "You accept full responsibility for any hardware damage" in out
        assert "Saint and its authors are not liable" not in out
        assert "Stop the GPU workload before you undo a failed change." in out
        assert "If the display or driver is unresponsive, reboot the machine" in out
        assert "No. The power limit on GPU 1 was not changed." in out
        assert "Apply the power limit change on GPU 1" in out
        assert "Apply the core clock lock on GPU 1" in out
        assert "Apply a memory clock change on GPU 1" in out
        assert "nvidia-smi -pl" not in out
        assert "To rollback changes, run:" not in out
        assert "To apply changes, run:" not in out
        # Every GPU is listed, including the AMD integrated GPU, and the
        # headroom is labeled as headroom, never as a speed gain.
        assert "GPUs detected on this machine: 2" in out
        assert "NVIDIA GeForce RTX 5060 Ti" in out
        assert "AMD Radeon 610M" in out
        assert "gpu-unlock does not apply to this GPU" in out
        assert "power-limit headroom: 20.0%" in out
        assert "not a measured speed gain" in out
        assert gpu_unlock.NO_SPEED_MEASUREMENT in out
        # Published memory/core clock gains are shown before confirmation too,
        # labeled with what changed and their source URLs.
        assert "published memory clock (RTX 5060 Ti, Basalt 2x RTX 5060 Ti)" in out
        assert "about +10% at 3 sessions" in out
        assert "published mixed memory clock, core clock and power limit" in out
        assert "draft acceptance was also higher" in out
        assert "https://github.com/KimDaeHwan99/basalt-nvfp4-2x5060ti" in out
        # Only the read-only preflight query was ever passed to the runner.
        assert len(calls) == 1
        assert "--query-gpu=" in calls[0][1]

        # Yes applies through the injected apply step, never by printing a command.
        applied = []
        def fake_apply(watts):
            applied.append(watts)
            return True, "ok"
        deps.gpu_apply = fake_apply
        rc2, out2, _ = run_ui(["1", menu_number("gpu-unlock"), "y", "n", "n", "y", BACK, "4"], deps)
        assert rc2 == 0
        assert "Yes. The power limit on GPU 1 was set to 180 W." in out2
        assert "Yes. The power limit on GPU 1 was restored to 150 W." in out2
        assert "No. The core clock on GPU 1 was not changed." in out2
        assert "No. The memory clock on GPU 1 was not changed." in out2
        assert "Yes. The memory clock on GPU 1 was not changed." not in out2
        assert "Saint does not change the memory clock, so nothing was changed." not in out2
        assert applied == [180, 150]
        assert "nvidia-smi -pl" not in out2
        assert "To apply changes, run:" not in out2
        assert "To rollback changes, run:" not in out2
        # Still only read-only queries; nothing mutating was ever requested.
        assert len(calls) == 2
        assert all("--query-gpu=" in c[1] for c in calls)
        assert not any("-pl" in a or "-lgc" in a or "-rgc" in a
                       for c in calls for a in c)

    def test_unknown_os_gpu_unlock_is_not_recommended(self):
        sensor = oslayer.detect(platform_system="Plan9", machine=None,
                                env={}, which=lambda n: None,
                                read_text=lambda p: None)
        deps = cli_ui.CliUiDeps(plan_fn=make_oversized_plan, os_sensor=sensor)
        rc, out, _ = run_ui(["1", menu_number("gpu-unlock"), BACK, "4"], deps)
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
        # Open expert settings (1), export, decline write (blank), back, quit (4).
        rc, out, _ = run_ui(
            ["1", menu_number("export"), str(measurement), "my-secret-host",
             "", BACK, "4"], deps)
        assert rc == 0
        assert "preview only: nothing was written or uploaded." in out
        assert "my-secret-host" not in out

    def test_cli_ui_uses_only_standard_library_imports(self):
        path = os.path.join(SRC, "saint_observer", "cli_ui.py")
        with open(path, encoding="utf-8") as f:
            tree = ast.parse(f.read())
        stdlib = getattr(sys, "stdlib_module_names", None)
        if stdlib is None:
            # sys.stdlib_module_names exists from Python 3.10.
            import importlib.util
            import sysconfig
            stdlib_dir = sysconfig.get_path("stdlib")
            stdlib = set(sys.builtin_module_names)
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name.split(".")[0] for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    names = [node.module.split(".")[0]]
                for name in names:
                    if name == "saint_observer" or name in stdlib:
                        continue
                    spec = importlib.util.find_spec(name)
                    origin = getattr(spec, "origin", None) if spec is not None else None
                    if origin in (None, "built-in", "frozen"):
                        if spec is not None:
                            stdlib.add(name)
                    elif (stdlib_dir
                          and os.path.abspath(origin).startswith(os.path.abspath(stdlib_dir) + os.sep)
                          and "site-packages" not in origin):
                        stdlib.add(name)
        allowed = set(stdlib) | {"saint_observer"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] in allowed
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    assert node.module.split(".")[0] in allowed

    def test_cli_ui_never_launches_engines_or_processes(self):
        path = os.path.join(SRC, "saint_observer", "cli_ui.py")
        with open(path, encoding="utf-8") as f:
            tree = ast.parse(f.read())
        forbidden_imports = {"subprocess", "multiprocessing"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert not (set(a.name.split(".")[0] for a in node.names)
                            & forbidden_imports)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_imports
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert not (isinstance(node.func.value, ast.Name)
                            and node.func.value.id == "os"
                            and node.func.attr in ("system", "popen", "execv",
                                                   "execvp", "spawnl", "startfile"))


class TestNewExpertFeatures:
    @pytest.mark.parametrize(("reproducible_answer", "expected"), [
        ("yes", True),
        ("no", False),
        ("", False),
    ])
    def test_buckwell_menu_prints_matched_plan_without_running_engine(
            self, monkeypatch, reproducible_answer, expected):
        from saint_observer import buckwell_cli
        from saint_observer.engines import buckwell

        sensor = {"os": "linux", "features": {"basalt": True}}
        deps = cli_ui.CliUiDeps(os_sensor=sensor)
        out = io.StringIO()
        answers = ("yes\n/models/stock.basalt\n7,42\n24\n\n%s\n"
                   % reproducible_answer)
        ui = cli_ui.CliUi(stdin=io.StringIO(answers), stdout=out,
                          stderr=io.StringIO(), deps=deps,
                          is_tty=lambda: True)
        monkeypatch.setenv("SAINT_BUCKWELL_BIN", "/local/buckwell")
        monkeypatch.setattr(buckwell_cli.os.path, "isfile", lambda _path: True)
        monkeypatch.setattr(buckwell.os, "access", lambda *_args: True)
        monkeypatch.setattr(
            buckwell, "run_generation",
            lambda *_args, **_kwargs: pytest.fail("menu must never run Buckwell"))

        ui.show_buckwell()

        text = out.getvalue()
        assert "Matched comparison plan (read only; nothing is executed):" in text
        assert "Matched prompt token IDs: 7,42" in text
        assert "Matched max_new: 24" in text
        assert "Resident GEN request: GEN 24 7,42" in text
        assert "Path identity: not-claimed-identical" in text
        assert ("Reproducible requested for both launches: yes" if expected
                else "Reproducible requested for both launches: no") in text
        argv_lines = [line for line in text.splitlines()
                      if line.startswith(("One-shot argv:", "Resident --serve argv:"))]
        assert len(argv_lines) == 2
        assert all(("--reproducible" in line) is expected for line in argv_lines)
        assert all("--run" not in line for line in argv_lines)
        assert "Buckwell launch plan (advice only" in text
        assert "greedy requests replay the same text" in text
        assert "gives up measured-cost adaptation" in text
        assert "Technical details: --reproducible" in text

    @pytest.mark.parametrize(("os_name", "feature", "expected"), [
        ("linux", True, "Saint detected Linux."),
        ("windows", True, "Saint detected Windows."),
        ("macos", False, "Saint detected macOS"),
        ("unknown", "unknown",
         "Saint could not confirm support on this machine, so it will not recommend this."),
    ])
    def test_buckwell_menu_prints_cross_os_notes(
            self, monkeypatch, os_name, feature, expected):
        from saint_observer import buckwell_cli
        from saint_observer.engines import buckwell

        sensor = {"os": os_name, "features": {"basalt": feature}}
        deps = cli_ui.CliUiDeps(os_sensor=sensor)
        out = io.StringIO()
        answers = "yes\n/models/stock.basalt\n7,42\n24\n\nno\n"
        ui = cli_ui.CliUi(stdin=io.StringIO(answers), stdout=out,
                          stderr=io.StringIO(), deps=deps,
                          is_tty=lambda: True)
        monkeypatch.setenv("SAINT_BUCKWELL_BIN", "/local/buckwell")
        monkeypatch.setattr(buckwell_cli.os.path, "isfile", lambda _path: True)
        monkeypatch.setattr(buckwell.os, "access", lambda *_args: True)

        ui.show_buckwell()

        text = out.getvalue()
        assert expected in text
        assert "Linux:" in text and "Windows:" in text and "macOS:" in text

    @pytest.mark.parametrize(("tokens", "max_new", "message"), [
        ("", "24", "matched comparison requires explicit prompt token IDs"),
        ("7,42", "", "matched comparison requires explicit --max-new"),
    ])
    def test_buckwell_menu_requires_explicit_matched_inputs(
            self, tokens, max_new, message):
        sensor = {"os": "linux", "features": {"basalt": True}}
        deps = cli_ui.CliUiDeps(os_sensor=sensor)
        out = io.StringIO()
        answers = "yes\n/models/stock.basalt\n%s\n%s\n" % (tokens, max_new)
        ui = cli_ui.CliUi(stdin=io.StringIO(answers), stdout=out,
                          stderr=io.StringIO(), deps=deps,
                          is_tty=lambda: True)

        ui.show_buckwell()

        assert message in out.getvalue()
        assert "Matched comparison plan" not in out.getvalue()

    @pytest.mark.parametrize("system,machine,expected", [
        ("Linux", "x86_64", "Saint detected Linux."),
        ("Windows", "AMD64", "Saint detected Windows."),
        ("Darwin", "arm64", "Saint detected macOS"),
        ("Plan9", "x86_64", "Saint could not confirm support on this machine, "
         "so it will not recommend this."),
    ])
    def test_cliff_replay_experimental_latched_choice_is_opt_in(
            self, tmp_path, system, machine, expected):
        log = tmp_path / "cliff.json"
        log.write_text("[]", encoding="utf-8")
        sensor = oslayer.detect(platform_system=system, machine=machine,
                                env={}, which=lambda n: None,
                                read_text=lambda p: None)
        deps = cli_ui.CliUiDeps(plan_fn=make_oversized_plan,
                                os_sensor=sensor)

        for answer, should_show_experimental in (("", False), ("y", True)):
            rc, out, _ = run_ui(
                ["1", menu_number("cliff-replay"), str(log), answer,
                 BACK, "4"], deps)

            assert rc == 0
            assert "Also show the experimental latched replay result? [y/N]" in out
            assert "cliff replay of" in out
            assert "Linux:" in out and "Windows:" in out and "macOS:" in out
            assert expected in out
            assert ("experimental latched detector (opt-in;" in out) == should_show_experimental
            if should_show_experimental:
                assert "verdict (experimental)" in out

    @pytest.mark.parametrize("feature,prompts,explanation_module", [
        ("profile-slow", [], "profile_slow"),
        ("time-to-answer", [""], "time_to_answer_cmd"),
        ("route", ["", "", ""], "warm_router"),
        ("reasoning-guard", [""], "reasoning_guard"),
        ("autofit", [], "autofit_cli"),
        ("spec-policy", [""], "spec_policy_cli"),
    ])
    def test_expert_entry_prints_its_feature_os_explanation(
            self, feature, prompts, explanation_module, monkeypatch, tmp_path):
        from saint_observer import profile_slow

        modules = {
            "profile_slow": profile_slow,
        }
        from saint_observer import (autofit_cli, reasoning_guard,
                                    spec_policy_cli, time_to_answer_cmd,
                                    warm_router)
        modules.update({
            "autofit_cli": autofit_cli,
            "reasoning_guard": reasoning_guard,
            "spec_policy_cli": spec_policy_cli,
            "time_to_answer_cmd": time_to_answer_cmd,
            "warm_router": warm_router,
        })
        if feature == "profile-slow":
            monkeypatch.setattr(profile_slow, "build_report", lambda: {})
            monkeypatch.setattr(profile_slow, "render_text", lambda report: "")
        if feature == "autofit":
            model_path = write_tiny_moe_gguf(tmp_path / "expert-autofit.gguf")
            prompts = [model_path, "16384", "14", "", ""]

        sensor = oslayer.detect(platform_system="Linux", machine="x86_64",
                                env={}, which=lambda n: None,
                                read_text=lambda p: None)
        expected = modules[explanation_module].os_explanation(sensor)
        deps = cli_ui.CliUiDeps(plan_fn=make_oversized_plan,
                                os_sensor=sensor)
        rc, out, _ = run_ui(
            ["1", menu_number(feature), *prompts, BACK, "4"], deps)

        assert rc == 0
        assert expected in out

    @pytest.mark.parametrize("feature,explanation_module,inputs", [
        ("route", "warm_router", ["raise-os-error"]),
        ("reasoning-guard", "reasoning_guard", ["0", "100", "100", "0", "512"]),
        ("autofit", "autofit", ["", "", "", "", ""]),
        ("spec-policy", "spec_policy_cli", [""]),
    ])
    @pytest.mark.parametrize("system,machine", [
        ("Linux", "x86_64"),
        ("Windows", "AMD64"),
        ("Darwin", "arm64"),
        ("Plan9", "x86_64"),
    ])
    def test_expert_error_prints_feature_os_explanation_once(
            self, feature, explanation_module, inputs, system, machine,
            monkeypatch):
        from saint_observer import (autofit_cli, reasoning_guard,
                                    spec_policy_cli, warm_router)

        modules = {"reasoning_guard": reasoning_guard,
                   "warm_router": warm_router,
                   "autofit": autofit_cli,
                   "spec_policy_cli": spec_policy_cli}
        if feature == "route":
            def fail_to_load_config(path):
                raise OSError("simulated route config failure")

            monkeypatch.setattr(warm_router, "load_config_file",
                                fail_to_load_config)
        sensor = oslayer.detect(platform_system=system, machine=machine,
                                env={}, which=lambda n: None,
                                read_text=lambda p: None)
        expected = modules[explanation_module].os_explanation(sensor)
        deps = cli_ui.CliUiDeps(plan_fn=make_oversized_plan,
                                os_sensor=sensor)
        rc, out, _ = run_ui(
            ["1", menu_number(feature), *inputs, BACK, "4"], deps)

        assert rc == 0
        if feature == "autofit":
            assert "Missing required input:" in out
        elif feature == "spec-policy":
            assert "Inputs needed:" in out
        else:
            assert "error:" in out
        if feature == "route":
            assert "error: simulated route config failure" in out
        assert out.count(expected) == 1
        if sensor["os"] == "unknown":
            assert oslayer.UNKNOWN_PHRASE in expected
            assert "will not recommend this" in expected

    def test_diagnose_advice_and_unknown_os(self):
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan, os_sensor=unknown_sensor())
        rc, out, _ = run_ui(["1", menu_number("diagnose"), "2", BACK, "4"], deps)
        assert rc == 0
        assert "Saint diagnose: what is slowing the setup down" in out
        assert "Saint could not confirm support on this machine, so it will not recommend this." in out
        assert out.count("Saint CLI UI - Simple view") == 2

    def test_diagnose_memory_fix_declined_writes_nothing(self, tmp_path, monkeypatch):
        from saint_observer import diagnose
        monkeypatch.setattr(diagnose, "default_evidence",
                            lambda environ=None: {"cap_gib": 8.0,
                                                  "total_ram_mib": 32768.0})
        plan = make_oversized_plan()
        state_dir = tmp_path / "diag-state"
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan, state_dir=str(state_dir))
        rc, out, _ = run_ui(
            ["1", menu_number("diagnose"), "1", "memory_cap_low", "n", BACK, "4"],
            deps)
        assert rc == 0
        assert "the exact change: memory setting" in out
        assert "Not applied. Nothing was written." in out
        assert not state_dir.exists()

    def test_engine_recommender_and_speed_ladder(self, tmp_path):
        model = write_tiny_moe_gguf(tmp_path / "tiny.gguf")
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan, os_sensor=unknown_sensor())
        rc, out, _ = run_ui(
            ["1", menu_number("engine-recommender"), model, "", "1",
             BACK, "4"], deps)
        assert rc == 0
        assert "speed ladder" in out.lower()
        assert "technical detail dropdown:" in out
        assert "Technical detail dropdown: 1. Show technical detail" in out

    def test_engine_recommender_ladder_plain_words_before_dropdown(self, tmp_path):
        model = write_tiny_moe_gguf(tmp_path / "tiny.gguf")
        deps = cli_ui.CliUiDeps(plan_fn=lambda: make_oversized_plan(), os_sensor=unknown_sensor())
        rc, out, _ = run_ui(
            ["1", menu_number("engine-recommender"), model, "", "2", BACK, "4"], deps)
        assert rc == 0
        assert "speed ladder" in out.lower()
        assert "what:" in out
        assert "pros:" in out
        assert "cons:" in out
        assert "Technical detail dropdown: 1. Show technical detail" in out
        assert "llama.cpp" in out
        assert "basalt" in out.lower()
        assert "Saint could not confirm support on this machine, so it will not recommend this." in out

    def test_engine_recommender_technical_detail_is_opt_in(self, tmp_path):
        model = write_tiny_moe_gguf(tmp_path / "technical.gguf")
        deps = cli_ui.CliUiDeps(
            plan_fn=make_oversized_plan, os_sensor=unknown_sensor())
        rc, out, _ = run_ui(
            ["1", menu_number("engine-recommender"), model, "", "2",
             BACK, "4"], deps)
        assert rc == 0
        assert "Why it may help, with pros and cons:" in out
        assert "Technical detail:" not in out
        assert "prompt tok/s" not in out

    def test_engine_recommender_uses_recorded_ladder_results(self, tmp_path):
        model = write_tiny_moe_gguf(tmp_path / "recorded.gguf")
        recorded = tmp_path / "recorded.json"
        recorded.write_text(json.dumps({
            "measured_current": {"prompt_tps": 12, "decode_tps": 34},
            "upgrades": [{
                "id": "recorded-upgrade",
                "title": "Recorded upgrade",
                "factor_decode": [1.0, 1.5, 2.0],
                "basis": "cost model",
            }],
            "priors": {
                "llama.cpp-crossover": {
                    "prompt_tps": 56,
                    "decode_tps": 78,
                    "basis": "prior from similar hardware",
                },
            },
        }), encoding="utf-8")
        deps = cli_ui.CliUiDeps(
            plan_fn=make_oversized_plan, os_sensor=unknown_sensor())
        rc, out, _ = run_ui([
            "1", menu_number("engine-recommender"), model, str(recorded),
            "1", BACK, "4"], deps)
        assert rc == 0
        assert "Recorded upgrade" in out
        assert "12.0" in out and "34.0" in out
        assert "56.0" in out and "78.0" in out

    @pytest.mark.parametrize("recorded_contents,error", [
        (None, "Cannot read recorded results file"),
        ("{bad json", "Cannot read recorded results file"),
        ("[]", "expected a JSON object"),
        ('{"measured_current":{"prompt_tps":12}}',
         "measured_current must contain prompt_tps and decode_tps"),
    ])
    def test_engine_recommender_rejects_missing_or_invalid_recorded_results(
            self, tmp_path, recorded_contents, error):
        model = write_tiny_moe_gguf(tmp_path / "invalid-recorded.gguf")
        recorded = tmp_path / "bad-recorded.json"
        if recorded_contents is not None:
            recorded.write_text(recorded_contents, encoding="utf-8")
        deps = cli_ui.CliUiDeps(
            plan_fn=make_oversized_plan, os_sensor=unknown_sensor())
        rc, out, _ = run_ui([
            "1", menu_number("engine-recommender"), model, str(recorded),
            "2", BACK, "4"], deps)
        assert rc == 0
        assert error in out
        assert "Technical detail:" not in out

    @pytest.mark.parametrize("system,machine,expected,os_name", [
        ("Linux", "x86_64", "Saint detected: Linux", "Linux:"),
        ("Windows", "AMD64", "Saint detected: Windows", "Windows:"),
        ("Darwin", "arm64", "Saint detected: macOS", "macOS:"),
        ("Plan9", "x86_64",
         "Saint could not confirm support on this machine, so it will not recommend this.",
         "Linux:"),
    ])
    def test_engine_recommender_plain_os_notes(
            self, tmp_path, system, machine, expected, os_name):
        model = write_tiny_moe_gguf(tmp_path / ("os-%s.gguf" % system))
        sensor = oslayer.detect(
            platform_system=system, machine=machine, env={},
            which=lambda name: None, read_text=lambda path: None)
        deps = cli_ui.CliUiDeps(
            plan_fn=make_oversized_plan, os_sensor=sensor)
        rc, out, _ = run_ui([
            "1", menu_number("engine-recommender"), model, "", "2",
            BACK, "4"], deps)
        assert rc == 0
        assert expected in out
        assert os_name in out
        assert "Windows:" in out and "macOS:" in out

    def test_engine_recommender_technical_dropdown_and_flag(self, tmp_path):
        model = write_tiny_moe_gguf(tmp_path / "tiny.gguf")
        deps = cli_ui.CliUiDeps(
            plan_fn=lambda: make_oversized_plan(), os_sensor=unknown_sensor())

        rc, out, _ = run_ui(
            ["1", menu_number("engine-recommender"), model, "", "1", BACK, "4"],
            deps)
        assert rc == 0
        assert "technical detail dropdown:" in out

        args = cli.build_parser().parse_args(["cli-ui", "--technical"])
        assert args.technical
        out_stream = io.StringIO()
        rc = cli_ui.cmd_cli_ui(
            args,
            stdin=io.StringIO("".join(
                answer + "\n" for answer in
                ["1", menu_number("engine-recommender"), model, "", BACK, "4"])),
            stdout=out_stream, stderr=io.StringIO(), deps=deps,
            is_tty=lambda: True)
        out = out_stream.getvalue()
        assert rc == 0
        assert "  technical detail:" in out
        assert "Technical detail dropdown:" not in out

    @pytest.mark.parametrize("system,machine,expected", [
        ("Linux", "x86_64", "Saint detected Linux."),
        ("Windows", "AMD64", "Saint detected Windows."),
        ("Darwin", "arm64", "Saint detected macOS"),
        ("Plan9", "x86_64", "Saint could not confirm support on this machine, so it will not recommend this."),
    ])
    def test_benchmarks_stack_view_separate_results_and_os(
            self, system, machine, expected):
        sensor = oslayer.detect(platform_system=system, machine=machine,
                                env={}, which=lambda n: None,
                                read_text=lambda p: None)
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan, os_sensor=sensor)
        rc, out, _ = run_ui(["1", menu_number("benchmarks"), BACK, "4"], deps)
        assert rc == 0
        assert "Update 2 measured stack view" in out
        assert "never multiplied into one stacked speedup" in out
        assert "608.7 tok/s total (155 tok/s one chat)" in out
        assert "not compared: Update 1 ran one request at a time" in out
        assert "144.8 ms restored (15701.1 ms cold)" in out
        assert "changes output" in out
        assert expected in out
        assert "Linux:" in out and "Windows:" in out and "macOS:" in out
        assert "No speed in this stack view was measured on a real Windows machine." in out
        assert "No speed in this stack view was measured on a real macOS machine." in out
        assert "\u2014" not in out and "\u2013" not in out

    @pytest.mark.parametrize("system,machine", [
        ("Linux", "x86_64"),
        ("Windows", "AMD64"),
        ("Darwin", "arm64"),
        ("Plan9", "x86_64"),
    ])
    def test_findings_entry_prints_same_update2_findings_with_os_notes(
            self, system, machine):
        from saint_observer import update2_findings
        sensor = oslayer.detect(platform_system=system, machine=machine,
                                env={}, which=lambda n: None,
                                read_text=lambda p: None)
        deps = cli_ui.CliUiDeps(plan_fn=make_oversized_plan, os_sensor=sensor)
        rc, out, _ = run_ui(
            ["1", menu_number("findings"), BACK, "4"], deps)
        assert rc == 0
        expected = update2_findings.render_text(os_sensor=sensor)
        assert expected in out
        assert "OS notes for this stack view:" in expected
        assert "\u2014" not in out and "\u2013" not in out

    def test_speed_levers_labels_changes_output_and_unknown_os(self):
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan, os_sensor=unknown_sensor())
        rc, out, _ = run_ui(["1", menu_number("speed-levers"), BACK, "4"], deps)
        assert rc == 0
        assert "Speed levers to get past about 350 tokens per second" in out
        assert "changes output" in out
        assert "opt-in" in out
        assert "Saint could not confirm support on this machine, so it will not recommend this." in out

    def test_time_to_answer_reads_saved_responses(self, tmp_path):
        resp = tmp_path / "response.json"
        resp.write_text(json.dumps({
            "content": "Hello",
            "timings": {"prompt_ms": 400.0, "predicted_ms": 2000.0,
                        "predicted_n": 50},
        }), encoding="utf-8")
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan)
        rc, out, _ = run_ui(
            ["1", menu_number("time-to-answer"), str(resp), BACK, "4"], deps)
        assert rc == 0
        assert "time to a finished answer: 2.40 s" in out
        assert "prefill 0.40 s" in out

    def test_warm_pair_route_advice(self):
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan)
        rc, out, _ = run_ui(
            ["1", menu_number("route"), "", "code", "256", BACK, "4"], deps)
        assert rc == 0
        assert "backend: long-draft" in out
        assert "never forwards a request or changes a server" in out

    def test_os_notes_before_first_prompt_even_when_cancelled(self):
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan)
        cases = {
            "reasoning-guard": "Context size n_ctx in tokens",
            "roofline": "Weight bytes read per token in GiB",
            "cliff-replay": "Path to a measurement log to replay offline",
            "cold-experts": "GGUF model path",
            "loop-plan": "GGUF model path to inspect read-only",
            "bandwidth-pool": "VRAM MiB available for resident expert",
            "weight-audit": "Path to the GGUF file to inspect",
            "snapshot-describe": "Path to the saved snapshot file",
            "headroom": "Free VRAM after target model and KV, in bytes",
            "snapshot-restore-proof": "Original run token ids, comma-separated",
            "engine-recommender": "GGUF model path",
            "bench-engines": "Engine comparison:",
            "check": "Running server base URL",
            "report": "Day to report",
        }
        for fid, prompt in cases.items():
            rc, out, _ = run_ui(
                ["1", menu_number(fid), "", "", "", BACK, "4"], deps)
            assert rc == 0, fid
            start = out.find("Enter a number [1-%d]:" % (len(cli_ui.EXPERT_FEATURES) + 2))
            start = out.find("Enter a number [1-%s]:" % QUIT_EXPERT)
            assert start != -1, fid
            section = out[start:]
            prompt_at = section.find(prompt)
            assert prompt_at != -1, fid
            before = section[:prompt_at]
            assert ("OS notes" in before or "Saint detected" in before), fid

    def test_reasoning_guard_context_budget(self):
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan)
        rc, out, _ = run_ui(
            ["1", menu_number("reasoning-guard"), "4096", "1000", "1500",
             "200", "512", BACK, "4"], deps)
        assert rc == 0
        assert "remaining=1396" in out

    def test_cold_experts_plan(self, tmp_path):
        model = write_tiny_moe_gguf(tmp_path / "moe.gguf")
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan)
        rc, out, _ = run_ui(
            ["1", menu_number("cold-experts"), model, "2048", "8192", BACK, "4"],
            deps)
        assert rc == 0
        assert "cold" in out.lower()
        assert "advice only" in out.lower()

    def test_spec_policy_expert_replays_caller_observations(self, tmp_path):
        path = tmp_path / "spec-policy.json"
        path.write_text(json.dumps({
            "policy": {"calib_steps": 0, "explore_every": 0},
            "switch": {"window": 1, "n_bad": 1, "backoff0": 4},
            "observations": [
                {"k": 2, "n_accepted": 0, "seconds": 0.05,
                 "tokens": 1.0, "t_k": 1.5, "t_0": 1.0},
            ],
        }), encoding="utf-8")
        print("PERSISTENT_SPEC_POLICY_UI_INPUTS_PATH=%s" % path,
              file=sys.stderr, flush=True)
        deps = cli_ui.CliUiDeps(plan_fn=make_oversized_plan)
        rc, out, _ = run_ui(
            ["1", menu_number("spec-policy"), str(path), BACK, "4"], deps)
        assert rc == 0
        assert "Chosen K for next step: 0" in out
        assert "Drafting stays on: no" in out
        assert "does not accept the bounded identity claims" in out
        assert "Saint detected Linux." in out

    def test_bandwidth_pool_split_and_os_notes(self):
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan, os_sensor=unknown_sensor())
        rc, out, _ = run_ui(
            ["1", menu_number("bandwidth-pool"), "4000", BACK, "4"], deps)
        assert rc == 0
        assert "best split:" in out
        assert "OS notes:" in out
        assert "Saint could not confirm support on this machine, so it will not recommend this." in out

    def test_bench_engines_list_and_compare(self, tmp_path):
        results = tmp_path / "engines.json"
        results.write_text(json.dumps({
            "llama-server": [
                {"decode_tps": 20.0, "prefill_tps": 100.0,
                 "tokens_md5": "same", "n_predicted": 5},
            ],
            "ik_llama": [
                {"decode_tps": 30.0, "prefill_tps": 150.0,
                 "tokens_md5": "same", "n_predicted": 5},
            ],
        }), encoding="utf-8")
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan, os_sensor=unknown_sensor())
        rc, out, _ = run_ui(
            ["1", menu_number("bench-engines"), "1", BACK, "4"], deps)
        assert rc == 0
        assert "llama-server: Official llama.cpp HTTP server" in out
        assert "ik_llama:" in out
        assert "Saint could not confirm support on this machine, so it will not recommend this." in out

        rc2, out2, _ = run_ui(
            ["1", menu_number("bench-engines"), "2", str(results), "", BACK, "4"],
            deps)
        assert rc2 == 0
        assert "| engine |" in out2
        assert "1.50x" in out2
        assert "Saint could not confirm support on this machine, so it will not recommend this." in out2

    @pytest.mark.parametrize("system,machine,expected", [
        ("Linux", "x86_64", "Saint detected Linux."),
        ("Windows", "AMD64", "Saint detected Windows."),
        ("Darwin", "arm64", "Saint detected macOS"),
        ("Plan9", "x86_64", "Saint could not confirm support on this machine, so it will not recommend this."),
    ])
    def test_every_expert_feature_explains_os_in_its_own_output(
            self, tmp_path, system, machine, expected, monkeypatch):
        print("PERSISTENT_EXPERT_OS_TEST_TEMP_PATH=%s" % tmp_path,
              file=sys.stderr, flush=True)
        from saint_observer import prefix_snapshot
        from saint_observer import find_models, logrotate
        sensor = oslayer.detect(platform_system=system, machine=machine,
                                env={}, which=lambda n: None,
                                read_text=lambda p: None)
        model = write_tiny_moe_gguf(tmp_path / "every.gguf")
        profile_store_path = tmp_path / "profiles.jsonl"
        profile_store_path.write_text("", encoding="utf-8")
        snap = tmp_path / "every-snap.bin"
        with open(snap, "wb") as f:
            f.write(struct.pack("<III", prefix_snapshot.SEQ_STATE_MAGIC, 4, 1))
            f.write(struct.pack("<I", 0))
            f.write(b"\x00" * 16)
        results = tmp_path / "every-engines.json"
        results.write_text(json.dumps({
            "llama-server": [{"decode_tps": 20.0, "prefill_tps": 100.0,
                              "tokens_md5": "same", "n_predicted": 5}],
            "basalt": [{"decode_tps": 25.0, "prefill_tps": 120.0,
                        "tokens_md5": "same", "n_predicted": 5}],
        }), encoding="utf-8")
        identity_baseline = tmp_path / "identity-before.json"
        identity_candidate = tmp_path / "identity-after.json"
        identity_baseline.write_text(json.dumps({"prompt": {"tokens": [1, 2]}}),
                                     encoding="utf-8")
        identity_candidate.write_text(json.dumps({"prompt": {"tokens": [1, 2]}}),
                                      encoding="utf-8")
        speedcheck_pairs = tmp_path / "every-speedcheck-pairs.json"
        speedcheck_pairs.write_text(json.dumps([
            {"A": {"prompt_tps": 100.0, "decode_tps": 30.0},
             "B": {"prompt_tps": 105.0, "decode_tps": 31.5}}
        ]), encoding="utf-8")
        ab33_result = tmp_path / "every-ab33-result.json"
        ab33_runs = []
        for pair_index, b_decode in enumerate((110.0, 90.0)):
            for arm in ("A", "B"):
                decode = 100.0 if arm == "A" else b_decode
                ab33_runs.append({
                    "arm": arm, "status": "complete",
                    "run_id": "pair-%d-%s" % (pair_index + 1, arm),
                    "result": {"decode_tps": decode, "prompt_tps": decode * 10},
                    "prompt_token_md5": {
                        prompt_id: "same-%s" % prompt_id
                        for prompt_id in (
                            "code", "math", "json", "prose", "agentic", "long")},
                })
        ab33_result.write_text(json.dumps({"runs": ab33_runs}),
                               encoding="utf-8")
        spec_inputs = tmp_path / "spec-policy-inputs.json"
        spec_inputs.write_text(json.dumps({
            "observations": [{"k": 0, "n_accepted": 0, "seconds": 0.03}],
        }), encoding="utf-8")
        engine = tmp_path / "every-engine-llama-server"
        engine.write_text("", encoding="utf-8")
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan, os_sensor=sensor)
        inputs = {
            "os": [],
            "memory": ["3"],
            "basalt": ["3"],
            "benchmarks": [],
            "graph-bar": [],
            "findings": [],
            "profile-slow": [],
            "profile-store": [str(profile_store_path), ""],
            "specdecode": ["", ""],
            "draft-policy": [""],
            "cost-model": [""],
            "spec-candidates": [""],
            "spec-policy": [str(spec_inputs)],
            "spec-run": ["", "", "", "", "", "no"],
            "restart-manager": [""],
            "metrics-source": ["", ""],
            "dio-check": [""],
            "headroom": ["", "", "", "", "", "", ""],
            "engine-catalog": [],
            "engine-updates": [],
            "buckwell": ["no", "", "", "", ""],
            "ternary-kernel": [],
            "roofline": ["1.0", "400", "", "", ""],
            "cliff-replay": ["/nonexistent/cliff.jsonl"],
            "cache-miss-warning": ["/nonexistent/cache-miss.jsonl"],
            "cliff-sampler": [""],
            "gpu-unlock": ["n"],
            "idle-hardware": [],
            "igpu-check": [],
            "npu-check": [],
            "second-gpu": [],
            "cpu-topology": [],
            "nvfp4-hints": ["NVIDIA GeForce RTX 5090", "12.0",
                            "Qwen3-30B-A3B-Q4_K_M.gguf", "Q4_K_M",
                            "Qwen3-30B-A3B-NVFP4.gguf", ""],
            "loop-plan": [model, ""],
            "loop-drafting": ["3", "y"],
            "memtruth": [model, ""],
            "output-labels": ["n", "", "", "", ""],
            "identity": [str(identity_baseline), str(identity_candidate)],
            "tensor-split": [""],
            "launch-snippets": [],
            "optane-snapshot": [""],
            "optane-experts": [""],
            "idle-drafter": [],
            "export": [""],
            "diagnose": ["2"],
            "engine-recommender": [model, "2"],
            "speed-levers": [],
            "turboquant": [],
            "upgrade-stacker": ["llama.cpp", ""],
            "prompt-cache": [""],
            "reuse-hints": ["", "n", "", ""],
            "batch-tuning": ["", "", "", "n"],
            "time-to-answer": [""],
            "route": ["", "code", "256"],
            "reasoning-guard": ["4096", "100", "100", "0", "512"],
            "thinking-budget": ["", "", "", ""],
            "cold-experts": [model, "", ""],
            "cold-stream": [],
            "bandwidth-pool": [""],
            "bandwidth-runtime": [],
            "bench-engines": ["2", str(results), ""],
            "gguf-audit": [""],
            "weight-audit": [model],
            "weight-tune": [""],
            "snapshot-describe": [str(snap)],
            "check": [""],
            "report": [""],
            "find-models": [],
            "autofit": [model, "16384", "14", "", ""],
            "cuda-runtime-check": [str(engine), ""],
            "speedcheck": [str(speedcheck_pairs), "decode_tps"],
            "ab33-replay": [str(ab33_result), ""],
            "rotate-logs": [],
            "describe": [],
            "once": [],
            "snapshot-verify": [""],
            "snapshot-speedup": ["15701", "145"],
            "snapshot-restore-proof": ["101, 102", "101, 999"],
            "ascend": [],
        }
        assert set(inputs) == {fid for fid, _ in cli_ui.EXPERT_FEATURES}
        scan = find_models.ScanResult(models=[], hardware=HW,
                                      searched=[], notes=[])
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan, os_sensor=sensor,
                                scan_fn=lambda dirs: scan,
                                once_fn=lambda: print("one sample (injected)"))
        for fid, answers in inputs.items():
            out = io.StringIO()
            ui = cli_ui.CliUi(stdin=io.StringIO("".join(a + "\n" for a in answers)),
                              stdout=out, stderr=io.StringIO(), deps=deps,
                              is_tty=lambda: True)
            if fid == "rotate-logs":
                with monkeypatch.context() as patch:
                    patch.setattr(logrotate.oslayer, "detect",
                                  lambda: sensor)
                    getattr(ui, "show_" + fid.replace("-", "_"))()
            elif fid == "optane-snapshot":
                from saint_observer import optane_snapshot
                with monkeypatch.context() as patch:
                    patch.setattr(optane_snapshot, "report",
                                  lambda directory=None, sensor=None:
                                  optane_snapshot.build_report(
                                      [{"name": "nvme1n1", "model": "Optane"}],
                                      sensor, directory))
                    getattr(ui, "show_" + fid.replace("-", "_"))()
            elif fid == "optane-experts":
                from saint_observer import optane_experts
                with monkeypatch.context() as patch:
                    patch.setattr(optane_experts, "report",
                                  lambda directory=None, sensor=None:
                                  optane_experts.build_report(
                                      [{"name": "nvme1n1", "model": "Optane"}],
                                      sensor, directory))
                    getattr(ui, "show_" + fid.replace("-", "_"))()
            elif fid == "cuda-runtime-check":
                from saint_observer import cuda_runtime
                with monkeypatch.context() as patch:
                    patch.setattr(cuda_runtime, "check",
                              lambda engine, alt_lib_dirs=(),
                              runner=None, env=None: {
                                "status": "ok", "engine": engine,
                                "devices": [{"id": "CUDA0",
                                "name": "Fake GPU",
                                "total_mib": 24576, "free_mib": 8192}],
                                "system_cudart": None,
                                "system_runtime_version": None,
                                "driver_version": "550.54.15",
                                "bundled": [], "fallback": None,
                                "list_devices_output": ""})
                    getattr(ui, "show_cuda_runtime_check")()
            elif fid == "npu-check":
                from saint_observer import npu_check
                with monkeypatch.context() as patch:
                    patch.setattr(npu_check, "report",
                                  lambda sensor=None: npu_check.build_report(
                                      sensor, []))
                    getattr(ui, "show_" + fid.replace("-", "_"))()
            elif fid == "igpu-check":
                from saint_observer import igpu_check
                with monkeypatch.context() as patch:
                    patch.setattr(igpu_check, "report",
                                  lambda sensor=None: igpu_check.build_report(
                                      {"platform": "linux", "gpus": []},
                                      sensor))
                    getattr(ui, "show_" + fid.replace("-", "_"))()
            else:
                getattr(ui, "show_" + fid.replace("-", "_"))()
            text = out.getvalue()
            assert expected in text, fid
            assert "Linux" in text and "Windows" in text and "macOS" in text, fid
            if fid == "graph-bar":
                assert "Technical detail:" in text
            assert "\u2014" not in text and "\u2013" not in text, fid

    def test_specdecode_expert_compares_two_caller_files(self, tmp_path):
        previous = tmp_path / "previous.metrics"
        current = tmp_path / "current.metrics"
        previous.write_text(
            "llamacpp:spec_decode_num_draft_tokens 100\n"
            "llamacpp:spec_decode_num_accepted_tokens 60\n"
            "llamacpp:spec_decode_num_drafts 30\n",
            encoding="utf-8")
        current.write_text(
            "llamacpp:spec_decode_num_draft_tokens 150\n"
            "llamacpp:spec_decode_num_accepted_tokens 90\n"
            "llamacpp:spec_decode_num_drafts 40\n",
            encoding="utf-8")
        deps = cli_ui.CliUiDeps(plan_fn=make_oversized_plan,
                                os_sensor=oslayer.detect(platform_system="Linux",
                                                        machine="x86_64", env={},
                                                        which=lambda _name: None,
                                                        read_text=lambda _path: None))
        rc, out, _ = run_ui(
            ["1", menu_number("specdecode"), str(previous), str(current),
             BACK, "4"], deps)
        assert rc == 0
        assert "draft tokens: 50" in out
        assert "Acceptance rate: 60.0%" in out
        assert "Saint detected Linux." in out

    def test_rotate_logs_preview_does_not_remove_or_create_logs(
            self, tmp_path, monkeypatch):
        log_dir = tmp_path / "logs"
        log_dir.mkdir()
        previous = log_dir / "server.prev"
        previous.write_text("prior log contents", encoding="utf-8")
        compressed = log_dir / "server.prev.gz"
        monkeypatch.setenv("SAINT_LOG_DIR", str(log_dir))
        monkeypatch.setenv("SAINT_REMOVE_VERIFIED", "1")
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
        monkeypatch.delenv("SAINT_ROTATE_CONFIG", raising=False)
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan)

        rc, out, _ = run_ui(
            ["1", menu_number("rotate-logs"), BACK, "4"], deps)

        assert rc == 0
        assert "rotate-logs dry-run preview (no files changed)" in out
        assert "would gzip %s" % previous in out
        assert previous.read_text(encoding="utf-8") == "prior log contents"
        assert not compressed.exists()
        assert "--remove-verified" not in out

    def test_gguf_audit_read_only(self, tmp_path):
        model = write_tiny_moe_gguf(tmp_path / "audit.gguf")
        before = open(model, "rb").read()
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan)
        rc, out, _ = run_ui(
            ["1", menu_number("gguf-audit"), model, "", "y", BACK, "4"], deps)
        assert rc == 0
        assert "verdict: ok" in out
        assert "Saint never edits weights" in out
        assert open(model, "rb").read() == before

    def test_weight_audit_zero_edits_and_unknown_os(self, tmp_path):
        model = write_tiny_moe_gguf(tmp_path / "weights.gguf")
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan, os_sensor=unknown_sensor())
        rc, out, _ = run_ui(
            ["1", menu_number("weight-audit"), model, BACK, "4"], deps)
        assert rc == 0
        assert "Weight-level audit (report only)" in out
        assert "Saint makes zero weight edits." in out
        assert "blk.0.attn_q.weight" in out
        assert "Saint could not confirm support on this machine, so it will not recommend this." in out

    def test_snapshot_describe_is_report_only_and_honest(self, tmp_path):
        from saint_observer import prefix_snapshot
        snap = tmp_path / "snap.bin"
        with open(snap, "wb") as f:
            f.write(struct.pack("<III", prefix_snapshot.SEQ_STATE_MAGIC, 4, 5))
            for i in range(5):
                f.write(struct.pack("<I", i))
            f.write(b"\x00" * 40)
        before = open(snap, "rb").read()
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan)
        rc, out, _ = run_ui(
            ["1", menu_number("snapshot-describe"), str(snap), BACK, "4"],
            deps)
        assert rc == 0
        assert "Snapshot contents report" in out
        assert "Tokens captured: 5" in out
        assert "not confirmable" in out
        assert "No speedup is claimed" in out
        assert open(snap, "rb").read() == before

    def test_snapshot_describe_truncated_does_not_crash(self, tmp_path):
        from saint_observer import prefix_snapshot
        snap = tmp_path / "trunc.bin"
        with open(snap, "wb") as f:
            f.write(struct.pack("<III", prefix_snapshot.SEQ_STATE_MAGIC, 4, 50))
            f.write(b"\x00" * 8)
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan)
        rc, out, _ = run_ui(
            ["1", menu_number("snapshot-describe"), str(snap), BACK, "4"],
            deps)
        assert rc == 0
        assert "Snapshot contents report" in out
        assert "truncated" in out
        assert "No speedup is claimed" in out
        assert "not confirmable" in out


class TestOnceExpertEntry:
    def test_once_prints_os_notes_before_one_sample_and_writes_nothing(
            self, tmp_path):
        calls = []

        def fake_once():
            calls.append(1)
            print(json.dumps({"type": "once-sample",
                              "ident": {"unit_active": "unknown"}}))

        plan = make_oversized_plan()
        state_dir = tmp_path / "once-state"
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan,
                                state_dir=str(state_dir), once_fn=fake_once)
        rc, out, _ = run_ui(["1", menu_number("once"), BACK, "4"], deps)
        assert rc == 0
        assert "Saint detected Linux." in out
        notes_at = out.find("OS notes (Saint detected: Linux)")
        sample_at = out.find("One sample (same as saint-tuner once):")
        assert notes_at != -1 and sample_at != -1 and notes_at < sample_at
        assert '"once-sample"' in out
        assert "Linux:" in out and "Windows:" in out and "macOS:" in out
        # Exactly one sample: no poll loop, and no state file means no
        # observer history line and no setting change was written.
        assert calls == [1]
        assert not state_dir.exists()
        assert ("Read-only: no observer history line was written, the "
                "poll loop was not started, and no setting was changed."
                ) in out

    @pytest.mark.parametrize("system,machine,expected", [
        ("Linux", "x86_64", "Saint detected Linux."),
        ("Windows", "AMD64", "Saint detected Windows."),
        ("Darwin", "arm64", "Saint detected macOS"),
        ("Plan9", "x86_64", "Saint could not confirm support on this machine, so it will not recommend this."),
    ])
    def test_once_os_notes_follow_detected_os(self, system, machine, expected):
        sensor = oslayer.detect(platform_system=system, machine=machine,
                                env={}, which=lambda n: None,
                                read_text=lambda p: None)
        deps = cli_ui.CliUiDeps(plan_fn=make_oversized_plan, os_sensor=sensor,
                                once_fn=lambda: print("one sample"))
        rc, out, _ = run_ui(["1", menu_number("once"), BACK, "4"], deps)
        assert rc == 0
        assert expected in out
        assert "Linux:" in out and "Windows:" in out and "macOS:" in out
        assert "\u2014" not in out and "\u2013" not in out

    def test_once_default_path_prints_real_observer_sample(self, monkeypatch):
        # No once_fn injection: the handler calls observer.once itself and
        # prints the same payload as saint-tuner once.
        from saint_observer import observer
        printed = []

        def fake_once(args):
            printed.append(args)

        monkeypatch.setattr(observer, "once", fake_once)
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan)
        rc, out, _ = run_ui(["1", menu_number("once"), BACK, "4"], deps)
        assert rc == 0
        assert printed == [None]
        assert "One sample (same as saint-tuner once):" in out


class TestSnapshotVerifyAndSpeedupEntries:
    def _manifest_and_slot(self, tmp_path, content):
        from saint_observer import prefix_snapshot as ps
        slot = tmp_path / "slots"
        slot.mkdir()
        saved = slot / "long.bin"
        saved.write_bytes(content)
        manifest = tmp_path / "snapshots-manifest.jsonl"
        entry = {"name": "long.bin",
                 "prompt_sha256": "0" * 64,
                 "file_sha256": ps.sha256_file(str(saved)),
                 "n_tokens": 5, "bytes": len(content),
                 "created": "2026-12-15T00:00:00Z"}
        manifest.write_text(json.dumps(entry) + "\n", encoding="utf-8")
        return str(manifest), str(saved), str(slot)

    def test_snapshot_verify_matches_and_mismatches(self, tmp_path):
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan)
        manifest, _saved, slot = self._manifest_and_slot(tmp_path, b"prefix data")
        rc, out, _ = run_ui(
            ["1", menu_number("snapshot-verify"), manifest, "long.bin", slot,
             BACK, "4"], deps)
        assert rc == 0
        assert "verified: SHA-256 matches" in out
        assert "Read-only: no server was contacted" in out

        changed = tmp_path / "slots" / "long.bin"
        changed.write_bytes(b"tampered prefix data")
        rc2, out2, _ = run_ui(
            ["1", menu_number("snapshot-verify"), manifest, "long.bin", slot,
             BACK, "4"], deps)
        assert rc2 == 0
        assert "MISMATCH: file differs from the manifest" in out2

    def test_snapshot_verify_cancelled_and_unknown_os(self, tmp_path):
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan, os_sensor=unknown_sensor())
        rc, out, _ = run_ui(
            ["1", menu_number("snapshot-verify"), "", BACK, "4"], deps)
        assert rc == 0
        assert "Cancelled." in out
        assert "Saint could not confirm support on this machine, so it will not recommend this." in out
        assert "Linux" in out and "Windows" in out and "macOS" in out

    def test_snapshot_speedup_prints_ratio_and_explanation(self):
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan)
        rc, out, _ = run_ui(
            ["1", menu_number("snapshot-speedup"), "15701", "145",
             BACK, "4"], deps)
        assert rc == 0
        assert "Restored prefix is 108.3x faster to first token (15701 ms cold, 145 ms restored)." in out
        assert "the same on Linux, Windows and macOS" in out

    @pytest.mark.parametrize(
        "times", [("0",), ("-1",), ("15701", "0"), ("15701", "-1")])
    def test_snapshot_speedup_rejects_non_positive_times(self, times):
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan)
        rc, out, _ = run_ui(
            ["1", menu_number("snapshot-speedup"), *times, BACK, "4"],
            deps)
        assert rc == 0
        assert any(line.startswith("error: times must be positive numbers")
                   for line in out.splitlines())

    def test_snapshot_speedup_cancels(self):
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan)
        rc2, out2, _ = run_ui(
            ["1", menu_number("snapshot-speedup"), "", BACK, "4"], deps)
        assert rc2 == 0
        assert "Cancelled." in out2

    @pytest.mark.parametrize("manifest_contents", [None, "{invalid json"])
    def test_snapshot_verify_reports_manifest_errors(self, tmp_path,
                                                     manifest_contents):
        manifest = tmp_path / "manifest.jsonl"
        if manifest_contents is not None:
            manifest.write_text(manifest_contents, encoding="utf-8")
            (tmp_path / "long.bin").write_bytes(b"snapshot")
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan)
        rc, out, _ = run_ui(
            ["1", menu_number("snapshot-verify"), str(manifest), "long.bin",
             str(tmp_path), BACK, "4"], deps)
        assert rc == 0
        assert any(line.startswith("error: ") for line in out.splitlines())

    def test_snapshot_verify_reports_missing_snapshot_file(self, tmp_path):
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text(json.dumps({
            "name": "long.bin",
            "prompt_sha256": "0" * 64,
            "file_sha256": "0" * 64,
            "n_tokens": 5,
            "bytes": 1,
            "created": "2026-12-15T00:00:00Z",
        }) + "\n", encoding="utf-8")
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan)
        rc, out, _ = run_ui(
            ["1", menu_number("snapshot-verify"), str(manifest), "long.bin",
             str(tmp_path), BACK, "4"], deps)
        assert rc == 0
        assert any(line.startswith("error: ") for line in out.splitlines())

    def test_snapshot_verify_reports_directory_manifest(self, tmp_path):
        manifest = tmp_path / "manifest.jsonl"
        manifest.mkdir()
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan)
        rc, out, _ = run_ui(
            ["1", menu_number("snapshot-verify"), str(manifest), "long.bin",
             str(tmp_path), BACK, "4"], deps)
        assert rc == 0
        assert "manifest path is a directory, not a manifest file" in out
        assert "manifest file not found" not in out

    def test_snapshot_verify_reports_directory_snapshot_path(self, tmp_path):
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text(json.dumps({
            "name": "long.bin",
            "prompt_sha256": "0" * 64,
            "file_sha256": "0" * 64,
            "n_tokens": 5,
            "bytes": 1,
            "created": "2026-12-15T00:00:00Z",
        }) + "\n", encoding="utf-8")
        snapshot_path = tmp_path / "long.bin"
        snapshot_path.mkdir()
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan)
        rc, out, _ = run_ui(
            ["1", menu_number("snapshot-verify"), str(manifest), "long.bin",
             str(tmp_path), BACK, "4"], deps)
        assert rc == 0
        assert "snapshot path is a directory, not a snapshot file" in out
        assert "snapshot file not found" not in out

    def test_snapshot_verify_reports_name_absent_from_manifest(self, tmp_path):
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text(json.dumps({
            "name": "other.bin",
            "prompt_sha256": "0" * 64,
            "file_sha256": "0" * 64,
            "n_tokens": 5,
            "bytes": 1,
            "created": "2026-12-15T00:00:00Z",
        }) + "\n", encoding="utf-8")
        (tmp_path / "long.bin").write_bytes(b"snapshot")
        plan = make_oversized_plan()
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan)
        rc, out, _ = run_ui(
            ["1", menu_number("snapshot-verify"), str(manifest), "long.bin",
             str(tmp_path), BACK, "4"], deps)
        assert rc == 0
        assert "Snapshot name is not in the manifest: long.bin" in out
        assert "MISMATCH: file differs from the manifest" not in out


class TestRestartManagerApprovedMenuPath:
    def test_restart_manager_stays_report_only_without_explicit_opt_in(self):
        deps = cli_ui.CliUiDeps(
            plan_fn=make_oversized_plan, os_sensor={"os": "linux"})
        rc, out, _ = run_ui(
            ["1", menu_number("restart-manager"), "", "n", BACK, "4"], deps)
        assert rc == 0
        assert "Restart manager rules (read-only)" in out
        assert "Report-only mode. No server was started." in out
        assert "Starting only the llama-server process" not in out

    def test_restart_manager_reaches_approved_start_and_draft_length_restart(
            self, tmp_path, monkeypatch):
        from saint_observer import restart_manager_cli

        model = tmp_path / "model.gguf"
        model.write_bytes(b"test model placeholder")
        draft_model = tmp_path / "draft.gguf"
        draft_model.write_bytes(b"test draft model placeholder")
        run_dir = tmp_path / "fresh-run"
        managers = []

        class FakeHandle:
            def __init__(self, pid, port):
                self.pid = pid
                self.url = "http://127.0.0.1:%d" % port

        class FakeManager:
            def __init__(self, path, approve):
                self.approve = approve
                self.journal = os.path.join(path, "restarts.jsonl")
                self.starts = []
                self.restarts = []
                self.stops = []

            def start(self, argv, env, port, label, reason):
                assert self.approve("Saint wants to START the test server")
                self.starts.append(argv)
                return FakeHandle(1101, port)

            def restart(self, handle, argv, env, reason):
                if not self.approve("Saint wants to RESTART the test server"):
                    return None
                self.restarts.append((handle, argv))
                return FakeHandle(1102, int(argv[argv.index("--port") + 1]))

            def stop(self, handle):
                self.stops.append(handle)

        def make_manager(path, approve):
            manager = FakeManager(path, approve)
            managers.append(manager)
            return manager

        monkeypatch.setattr(restart_manager_cli, "RestartManager", make_manager)
        deps = cli_ui.CliUiDeps(
            plan_fn=make_oversized_plan, os_sensor={"os": "linux"})
        rc, out, _ = run_ui([
            "1", menu_number("restart-manager"), "", "y", str(model), "18193",
            "4", str(run_dir), "draft-dflash2", str(draft_model), "y",
            "restart 7", "n", "restart 7", "y",
            "quit", "y", BACK, "4",
        ], deps)

        assert rc == 0
        assert len(managers) == 1
        manager = managers[0]
        start_argv = manager.starts[0]
        restart_argv = manager.restarts[0][1]
        assert start_argv[start_argv.index("--spec-type") + 1] == "draft-dflash2"
        assert start_argv[start_argv.index("--model-draft") + 1] == str(draft_model)
        assert start_argv[start_argv.index("--spec-draft-n-max") + 1] == "4"
        assert restart_argv[restart_argv.index("--spec-type") + 1] == "draft-dflash2"
        assert restart_argv[restart_argv.index("--model-draft") + 1] == str(draft_model)
        assert restart_argv[restart_argv.index("--spec-draft-n-max") + 1] == "7"
        assert manager.stops[0].pid == 1102
        assert "Approve starting this server? [y/N]" in out
        assert out.count("Approve this restart?") == 2
        assert "Restart was skipped; the current server remains running." in out
        assert "Managed server stopped." in out

    def test_restart_manager_final_no_does_not_create_manager(self, tmp_path,
                                                                monkeypatch):
        from saint_observer import restart_manager_cli

        model = tmp_path / "model.gguf"
        model.write_bytes(b"test model placeholder")
        manager_calls = []
        monkeypatch.setattr(
            restart_manager_cli, "RestartManager",
            lambda *args: manager_calls.append(args))
        deps = cli_ui.CliUiDeps(
            plan_fn=make_oversized_plan, os_sensor={"os": "linux"})
        rc, out, _ = run_ui([
            "1", menu_number("restart-manager"), "", "y", str(model), "18194",
            "4", str(tmp_path / "fresh-run"), "", "", "n", BACK, "4",
        ], deps)

        assert rc == 0
        assert manager_calls == []
        assert "Start declined. No server was started." in out
        assert "speculative type none" in out

    @pytest.mark.parametrize(("port_text", "draft_text", "expected"), [
        ("not-an-integer", "4", "Port must be an integer"),
        ("8080", "4", "cannot be 8080"),
        ("18195", "not-an-integer", "Draft length must be an integer"),
        ("18195", "-1", "draft length must be a non-negative integer"),
    ])
    def test_restart_manager_invalid_port_or_draft_never_reaches_start_approval(
            self, tmp_path, monkeypatch, port_text, draft_text, expected):
        from saint_observer import restart_manager_cli

        if expected.startswith("Draft length") or expected.startswith("draft length"):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
                listener.bind(("127.0.0.1", 0))
                port_text = str(listener.getsockname()[1])
        model = tmp_path / "model.gguf"
        model.write_bytes(b"test model placeholder")
        manager_calls = []
        monkeypatch.setattr(
            restart_manager_cli, "RestartManager",
            lambda *args: manager_calls.append(args))
        deps = cli_ui.CliUiDeps(
            plan_fn=make_oversized_plan, os_sensor={"os": "linux"})
        rc, out, _ = run_ui([
            "1", menu_number("restart-manager"), "", "y", str(model),
            port_text, draft_text, BACK, "4",
        ], deps)

        assert rc == 0
        assert expected in out
        assert "Approve starting this server?" not in out
        assert manager_calls == []

    def test_restart_manager_refuses_occupied_port_before_start_approval(
            self, tmp_path, monkeypatch):
        from saint_observer import restart_manager_cli

        model = tmp_path / "model.gguf"
        model.write_bytes(b"test model placeholder")
        manager_calls = []
        monkeypatch.setattr(
            restart_manager_cli, "RestartManager",
            lambda *args: manager_calls.append(args))
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
            occupied_port = listener.getsockname()[1]
            assert occupied_port != 8080
            deps = cli_ui.CliUiDeps(
                plan_fn=make_oversized_plan, os_sensor={"os": "linux"})
            rc, out, _ = run_ui([
                "1", menu_number("restart-manager"), "", "y", str(model),
                str(occupied_port), "4", BACK, "4",
            ], deps)

        assert rc == 0
        assert "already in use" in out
        assert "Approve starting this server?" not in out
        assert manager_calls == []

    def test_restart_manager_draft_type_requires_explicit_draft_model(
            self, tmp_path, monkeypatch):
        from saint_observer import restart_manager_cli

        model = tmp_path / "model.gguf"
        model.write_bytes(b"test model placeholder")
        manager_calls = []
        monkeypatch.setattr(
            restart_manager_cli, "RestartManager",
            lambda *args: manager_calls.append(args))
        deps = cli_ui.CliUiDeps(
            plan_fn=make_oversized_plan, os_sensor={"os": "linux"})
        rc, out, _ = run_ui([
            "1", menu_number("restart-manager"), "", "y", str(model), "18197",
            "4", str(tmp_path / "fresh-run"), "draft-dflash2", "", BACK, "4",
        ], deps)

        assert rc == 0
        assert "require an existing draft model file" in out
        assert "Approve starting this server?" not in out
        assert manager_calls == []

    def test_restart_manager_defaults_speculation_to_off(self, tmp_path, monkeypatch):
        from saint_observer import restart_manager_cli

        model = tmp_path / "model.gguf"
        model.write_bytes(b"test model placeholder")
        managers = []

        class FakeHandle:
            pid = 1103
            url = "http://127.0.0.1:18196"

        class FakeManager:
            def __init__(self, path, approve):
                self.approve = approve
                self.journal = os.path.join(path, "restarts.jsonl")
                self.argv = None

            def start(self, argv, env, port, label, reason):
                assert self.approve("Saint wants to START the test server")
                self.argv = argv
                return FakeHandle()

            def stop(self, handle):
                assert handle.pid == 1103

        def make_manager(path, approve):
            manager = FakeManager(path, approve)
            managers.append(manager)
            return manager

        monkeypatch.setattr(restart_manager_cli, "RestartManager", make_manager)
        deps = cli_ui.CliUiDeps(
            plan_fn=make_oversized_plan, os_sensor={"os": "linux"})
        rc, out, _ = run_ui([
            "1", menu_number("restart-manager"), "", "y", str(model), "18196",
            "4", str(tmp_path / "fresh-run"), "", "", "y", "quit", "y",
            BACK, "4",
        ], deps)

        assert rc == 0
        assert len(managers) == 1
        argv = managers[0].argv
        assert argv[argv.index("--spec-type") + 1] == "none"
        assert "--model-draft" not in argv
        assert "speculative type none" in out
