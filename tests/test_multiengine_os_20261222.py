"""Multi-engine and macOS/Windows runnable-command coverage (2026-12-22)."""
import inspect
import io
import re
import sys

SRC = __file__.rsplit("/tests/", 1)[0] + "/src"
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from saint_observer import cli, engine_exec, osport

MODEL = "/models/demo.gguf"
EM = "\u2014"
EN = "\u2013"


# --- 1. 6-engine registry ---

def test_canonical_engines():
    assert engine_exec.CANONICAL_ENGINES == ("llama.cpp", "mlx_lm", "vllm", "sglang", "strata", "ik_llama.cpp")


def test_build_launch_all_engines():
    for name in engine_exec.CANONICAL_ENGINES:
        launch = engine_exec.build_launch(name, model=MODEL, os_name="linux")
        assert isinstance(launch, dict)
        assert launch.get("command") or launch.get("argv")


def test_build_launch_llama_cpp_details():
    launch = engine_exec.build_launch("llama.cpp", model=MODEL, os_name="linux")
    cmd = launch["command"]
    assert "llama-server" in cmd
    assert "-ngl 99" in cmd
    assert "-ctk f16" in cmd
    assert "-ctv f16" in cmd


def test_build_launch_vllm_starts_with_serve():
    launch = engine_exec.build_launch("vllm", model=MODEL, os_name="linux")
    assert launch["command"].startswith("vllm serve")


def test_build_launch_sglang_contains_launch_server():
    launch = engine_exec.build_launch("sglang", model=MODEL, os_name="linux")
    assert "sglang.launch_server" in launch["command"]


def test_build_launch_strata_contains_strata():
    launch = engine_exec.build_launch("strata", model=MODEL, os_name="linux")
    assert "strata" in launch["command"]


def test_build_launch_ik_llama_contains_llama_server():
    launch = engine_exec.build_launch("ik_llama.cpp", model=MODEL, os_name="linux")
    assert "llama-server" in launch["command"]


# --- 2. macOS Apple Silicon ---

def _macos_runner(argv):
    a = list(argv)
    if a[:2] == ["sysctl", "-n"] and a[2] == "hw.memsize":
        return "68719476736"
    if a[:2] == ["sysctl", "-n"] and a[2] == "iogpu.wired_limit_mb":
        return "6144"
    if a[:2] == ["sysctl", "-n"] and a[2] == "vm.swapusage":
        return "total = 4.00G"
    if a[:2] == ["sysctl", "-n"] and a[2] == "hw.pagesize":
        return "16384"
    if a[0] == "vm_stat":
        return "Pages free: 100000\nPages inactive: 200000\nPages speculative: 50000\nPages purgeable: 10000\n"
    return None


def test_macos_platform_launch_set_text():
    sensor = {"os": "macos", "chip": "apple_silicon", "features": {}}
    lset = engine_exec.platform_launch_set(sensor=sensor, model=MODEL, memory_runner=_macos_runner)
    text = engine_exec.render_platform_set_text(lset)
    assert "llama-server" in text
    assert "-ngl 99" in text
    assert "mlx_lm.server" in text
    assert "iogpu.wired_limit_mb" in text


def test_macos_launch_pair_returns_both():
    pair = engine_exec.macos_launch_pair(model=MODEL, sensor={"os": "macos", "chip": "apple_silicon"},
                                         memory_runner=_macos_runner)
    assert "llama_cpp_metal" in pair
    assert "mlx_lm" in pair
    assert pair["llama_cpp_metal"]["command"]
    assert pair["mlx_lm"]["command"]


def test_macos_unified_memory_plan_guidance():
    sig = inspect.signature(osport.macos_unified_memory_plan)
    assert "run" in sig.parameters
    plan = osport.macos_unified_memory_plan(run=_macos_runner, context_tokens=8192, model_bytes=None)
    assert isinstance(plan, dict)
    assert plan.get("guidance")


# --- 3. Windows ---

def test_windows_platform_launch_set_text():
    sensor = {"os": "windows", "chip": "x86_64", "features": {}}
    lset = engine_exec.platform_launch_set(sensor=sensor, model=MODEL,
                                           which=lambda n: None,
                                           run_probe=lambda argv: None)
    text = engine_exec.render_platform_set_text(lset)
    assert "llama-server.exe" in text
    assert "PowerShell" in text
    assert "CMD" in text
    assert ("Job Object" in text) or ("JOB_OBJECT_LIMIT_PROCESS_MEMORY" in text)


def test_job_object_powershell_wrapper():
    txt = engine_exec.job_object_powershell_wrapper(["llama-server.exe", "-m", MODEL])
    assert "JOB_OBJECT_LIMIT_PROCESS_MEMORY" in txt


def test_detect_windows_backend_finds_nothing_no_raise():
    res = engine_exec.detect_windows_backend(which=lambda n: None, run=lambda argv: None)
    assert res["backend"] == "cpu"


# --- 4. Unknown OS ---

def test_unknown_os_exact_phrase():
    lset = engine_exec.platform_launch_set(sensor={"os": "unknown", "features": {}}, model=MODEL)
    text = engine_exec.render_platform_set_text(lset)
    assert "Saint could not confirm support on this machine, so it will not recommend this." in text


# --- 5. CLI ---

def test_cli_engines_launch_commands(capsys):
    rc = cli.main(["engines", "--launch-commands"])
    out = capsys.readouterr().out
    assert rc == 0
    assert out.strip()


def test_cli_engines_launch_commands_mlx_lm(capsys):
    rc = cli.main(["engines", "--launch-commands", "--engine", "mlx_lm"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "mlx_lm.server" in out


def test_cli_engines_launch_commands_bogus_engine(capsys):
    rc = cli.main(["engines", "--launch-commands", "--engine", "bogus"])
    capsys.readouterr()
    assert rc == 2


def test_cli_engines_plain_catalog(capsys):
    rc = cli.main(["engines"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "44 catalog rows" in out


# --- 6. Safety ---

class _TTY:
    def __init__(self, answer):
        self.answer = answer
        self.calls = 0
    def isatty(self):
        return True
    def __call__(self, prompt=""):
        self.calls += 1
        return self.answer


def _launch():
    return engine_exec.build_launch("llama.cpp", model=MODEL, os_name="linux")


def test_execute_never_launches_without_approval():
    res = engine_exec.execute_with_approval(_launch(), approved=False,
                                            stdin=io.StringIO("y"))
    assert res["launched"] is False


def test_execute_dry_run_never_launches():
    res = engine_exec.execute_with_approval(_launch(), approved=True, dry_run=True,
                                            stdin=io.StringIO("y"))
    assert res["launched"] is False


def test_execute_piped_stdin_never_launches():
    res = engine_exec.execute_with_approval(_launch(), approved=True,
                                            stdin=io.StringIO("y"))
    assert res["launched"] is False


def test_execute_tty_no_answer_does_not_call_runner():
    fake = {"called": 0}
    class FakeTTY(io.StringIO):
        def isatty(self):
            return True
    def runner(argv):
        fake["called"] += 1
        return None
    res = engine_exec.execute_with_approval(_launch(), approved=True,
                                            stdin=FakeTTY(""),
                                            input_fn=lambda prompt="": "n",
                                            runner=runner)
    assert res["launched"] is False
    assert fake["called"] == 0


def test_execute_tty_yes_calls_runner_once():
    fake = {"called": 0}
    class FakeTTY(io.StringIO):
        def isatty(self):
            return True
    def runner(argv):
        fake["called"] += 1
        class R:
            returncode = 0
        return R()
    res = engine_exec.execute_with_approval(_launch(), approved=True,
                                            stdin=FakeTTY("y"),
                                            input_fn=lambda prompt="": "y",
                                            runner=runner)
    assert res["launched"] is True
    assert fake["called"] == 1


# --- 7. Honesty ---

def test_no_em_or_en_dashes():
    import os
    worktree = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    files = ["src/saint_observer/engine_exec.py",
             "src/saint_observer/osport.py",
             "tests/test_multiengine_os_20261222.py"]
    for rel in files:
        with open(os.path.join(worktree, rel), encoding="utf-8") as fh:
            content = fh.read()
        assert EM not in content, rel
        assert EN not in content, rel


def test_readme_line7_md5():
    import hashlib
    import os
    worktree = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(worktree, "README.md"), encoding="utf-8") as fh:
        lines = fh.read().splitlines(keepends=True)
    md5 = hashlib.md5(lines[6].encode("utf-8")).hexdigest()
    assert md5 == "8a06796ca325bdee3c76ed18866efabb"


def test_mac_win_built_note_wording():
    note = engine_exec.MAC_WIN_BUILT_NOTE
    assert "unit-tested" in note
    assert "post-release" in note


# --- 7. Active engine detection, Strata prefill chunk guard, CLI surfacing ---

def test_detect_active_engines_lms_does_not_match_films():
    result = engine_exec.detect_active_engines(
        process_reader=lambda: ["/usr/bin/films --play"],
        port_reader=lambda: [],
        which=lambda n: None,
        find_spec=lambda n: None,
    )
    assert "lmstudio" not in result["running"]
    assert result["running"] == []

def test_detect_active_engines_ik_llama_not_llama_cpp():
    result = engine_exec.detect_active_engines(
        process_reader=lambda: ["ik_llama-server --port 8080"],
        port_reader=lambda: [],
        which=lambda n: None,
        find_spec=lambda n: None,
    )
    assert "ik_llama.cpp" in result["running"]
    assert "llama.cpp" not in result["running"]

def test_render_active_engines_text_output():
    result = engine_exec.detect_active_engines(
        process_reader=lambda: ["llama-server --port 8080"],
        port_reader=lambda: [8080],
        which=lambda n: None,
        find_spec=lambda n: None,
    )
    text = engine_exec.render_active_engines_text(result)
    assert text.startswith("Engines in use right now:")
    assert text.rstrip().endswith("Saint optimizes the engine you already use first.")

def test_strata_prefill_chunk_guard_applies_at_threshold():
    guard = engine_exec.strata_prefill_chunk_guard(vram_mib=16384, context=131072)
    assert guard["applies"] is True
    assert guard["env"] == "GLIMMER_PREFILL_CHUNK=2048"

def test_strata_prefill_chunk_guard_rejects_high_vram():
    guard = engine_exec.strata_prefill_chunk_guard(vram_mib=24576, context=131072)
    assert guard["applies"] is False

def test_strata_prefill_chunk_guard_rejects_low_context():
    guard = engine_exec.strata_prefill_chunk_guard(vram_mib=16384, context=32768)
    assert guard["applies"] is False

def test_strata_chunk_guard_env_prefix_linux_macos():
    guard = engine_exec.strata_prefill_chunk_guard(vram_mib=16384, context=131072)
    assert engine_exec.strata_chunk_guard_env_prefix(guard, "linux") == "GLIMMER_PREFILL_CHUNK=2048 "
    assert engine_exec.strata_chunk_guard_env_prefix(guard, "darwin") == "GLIMMER_PREFILL_CHUNK=2048 "

def test_strata_chunk_guard_env_prefix_windows():
    guard = engine_exec.strata_prefill_chunk_guard(vram_mib=16384, context=131072)
    assert engine_exec.strata_chunk_guard_env_prefix(guard, "windows") == '$env:GLIMMER_PREFILL_CHUNK="2048"; '

def test_strata_chunk_guard_env_prefix_not_applicable():
    guard = engine_exec.strata_prefill_chunk_guard(vram_mib=24576, context=131072)
    assert engine_exec.strata_chunk_guard_env_prefix(guard, "linux") == ""

def test_detect_windows_backend_no_tools_returns_cpu():
    result = engine_exec.detect_windows_backend(which=lambda n: None, run=lambda argv: None)
    assert result["backend"] == "cpu"

def test_windows_platform_launch_set_text_mentions_llama_server_exe_and_powershell():
    sensor = {"os": "windows"}
    lset = engine_exec.platform_launch_set(
        sensor=sensor,
        model=MODEL,
        which=lambda n: None,
        run_probe=lambda argv: None,
    )
    text = engine_exec.render_platform_set_text(lset)
    assert "llama-server.exe" in text
    assert "PowerShell" in text

def test_studio_summary_rc_zero_and_engines_text(capsys):
    rc = cli.main(["studio", "--summary"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Engines in use right now:" in out

def test_ascend_dry_run_rc_zero_and_engines_text(capsys):
    rc = cli.main(["ascend", "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Engines in use right now:" in out
