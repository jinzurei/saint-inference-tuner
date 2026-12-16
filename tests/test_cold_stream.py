"""Tests for the in-process cold-expert streaming self-check (cold-stream).

No engine, GPU or model file is touched. Scratch folders for the subprocess
smoke test are created under TMPDIR, left in place and logged.
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_tmproot  # noqa: F401,E402  keeps any temp folders under TMPDIR
from saint_observer import cli, cli_ui, cold_stream as cs, oslayer  # noqa: E402


def simulate(name):
    plat = {"linux": "Linux", "windows": "Windows", "macos": "Darwin",
            "unknown": "Plan9"}[name]
    return oslayer.detect(
        platform_system=plat, machine="arm64" if name == "macos" else "x86_64",
        env={}, which=lambda _n: None, run=lambda _a: None,
        read_text=lambda _p: None)


def run_cli(argv, sensor):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
            pytest.MonkeyPatch.context() as mp:
        mp.setattr(oslayer, "detect", lambda: sensor)
        try:
            code = cli.main(argv)
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue(), err.getvalue()


def test_default_self_check_matches_exactly_and_counts_bytes_and_experts():
    report = cs.self_check()
    assert report["matched"] is True
    assert report["final_output_streamed"] == report["final_output_in_memory"]
    assert report["layers"] == 3
    assert report["top_k"] == 2
    assert report["experts_touched"] == 6
    assert report["experts_touched_in_memory"] == 6
    assert report["bytes_streamed"] == 3 * 2 * 8 * 8 * 4
    assert report["table_bytes"] == 3 * 4 * 8 * 8 * 4
    assert report["bytes_streamed"] < report["table_bytes"]
    assert len(report["active_experts_per_layer"]) == 3
    assert all(len(indices) == 2 for indices in report["active_experts_per_layer"])


@pytest.mark.parametrize("shape", [
    (1, 2, 1, 4, 4, "f"),
    (4, 8, 3, 16, 16, "d"),
    (2, 3, 2, 5, 5, "i"),
    (3, 5, 5, 7, 7, "f"),
])
def test_self_check_matches_across_shapes_and_pack_codes(shape):
    n_layers, n_experts, top_k, in_f, out_f, code = shape
    report = cs.self_check(n_layers, n_experts, top_k, in_f, out_f,
                           seed=99, pack_code=code)
    dtype_bytes = cs.PACK_CODES[code][1]
    assert report["matched"] is True
    assert report["bytes_streamed"] == n_layers * top_k * out_f * in_f * dtype_bytes
    assert report["experts_touched"] == n_layers * top_k
    assert report["table_bytes"] == n_layers * n_experts * out_f * in_f * dtype_bytes


def test_streaming_reads_only_selected_expert_slices():
    table, router, activations = cs.build_demo_table(n_layers=2, n_experts=5,
                                                     top_k=2, in_features=4,
                                                     out_features=4, seed=5)
    original = table.stream_expert_rows
    calls = []

    def spy(layer_index, expert_index):
        calls.append((layer_index, expert_index))
        return original(layer_index, expert_index)

    table.stream_expert_rows = spy
    out_stream, moved, touched = cs.run_streamed(table, router, activations, 2)
    out_mem, _ = cs.run_in_memory(table, router, activations, 2)
    expected_calls = [(layer, idx) for layer, row in enumerate(router)
                      for idx in cs.route(row, 2)]
    assert calls == expected_calls
    assert moved == 2 * 2 * 4 * 4 * 4
    assert touched == 4
    assert out_stream == out_mem


def test_resident_rows_are_untouched_by_reference_computation():
    table, router, activations = cs.build_demo_table()
    row_before = table.resident_expert(0, 0)
    row_id = id(row_before)
    cs.run_in_memory(table, router, activations, 2)
    assert id(table.resident_expert(0, 0)) == row_id
    assert table.resident_expert(0, 0) == row_before


def test_demo_model_is_deterministic():
    assert cs.self_check() == cs.self_check()


@pytest.mark.parametrize("kwargs", [
    {"n_layers": 0}, {"n_experts": 0}, {"top_k": 0}, {"in_features": -1},
    {"top_k": 5}, {"pack_code": "q"},
])
def test_self_check_rejects_bad_parameters(kwargs):
    with pytest.raises(ValueError):
        cs.self_check(**kwargs)


def test_route_and_matvec_validation():
    assert cs.route((5, 1, 5, 2), 2) == [0, 2]
    with pytest.raises(ValueError):
        cs.route((1, 2), 3)
    with pytest.raises(ValueError):
        cs.matvec([(1, 2)], [1, 2, 3])
    with pytest.raises(ValueError):
        cs.SyntheticExpertTable([[[(1, 2), (3,)]]])
    with pytest.raises(ValueError):
        cs.SyntheticExpertTable([[[(True, 1)]]], pack_code="i")
    with pytest.raises(ValueError):
        cs.SyntheticExpertTable([[[(2 ** 40, 1)]]], pack_code="i")


def test_mismatch_is_detected_when_cold_bytes_are_corrupted(monkeypatch):
    table, router, activations = cs.build_demo_table(pack_code="i")
    # Corrupt the first active expert's cold slice in layer 0.
    first_active = cs.route(router[0], 2)[0]
    offset, n_rows, width = table._cold_index[0][first_active]
    blob = bytearray(table._cold_blobs[0])
    blob[offset] ^= 0xFF
    table._cold_blobs = (bytes(blob),) + table._cold_blobs[1:]
    out_stream, _moved, _touched = cs.run_streamed(table, router, activations, 2)
    out_mem, _ = cs.run_in_memory(table, router, activations, 2)
    assert out_stream != out_mem

    real_stream = cs.run_streamed
    monkeypatch.setattr(cs, "run_streamed",
                        lambda *a, **k: real_stream(table, router, activations, 2))
    out = io.StringIO()
    assert cs.cmd_cold_stream(os_sensor=simulate("linux"), out=out) == 1
    assert "match exactly: NO" in out.getvalue()


@pytest.mark.parametrize("name,phrase", [
    ("linux", "Saint detected Linux."),
    ("windows", "Saint detected Windows."),
    ("macos", "Saint detected macOS on Apple Silicon."),
])
def test_cli_explains_detected_os_and_reports_no_speedup(name, phrase):
    code, out, err = run_cli(["cold-stream"], simulate(name))
    assert code == 0 and err == ""
    assert "match exactly: YES" in out
    assert "bytes streamed: 1536 of 3072 synthetic expert table bytes (float32)" in out
    assert "experts touched: 6 (2 per layer across 3 layers; table has 4 experts per layer)" in out
    assert "no engine was started" in out
    assert "GPU was not touched" in out
    assert "no speedup is claimed" in out
    assert "not an engine integration" in out
    assert phrase in out
    assert "Linux:" in out and "Windows:" in out and "macOS:" in out
    assert "\u2014" not in out and "\u2013" not in out


def test_cli_unknown_os_prints_exact_unknown_phrase():
    code, out, err = run_cli(["cold-stream"], simulate("unknown"))
    assert code == 0 and err == ""
    assert oslayer.UNKNOWN_PHRASE in out.splitlines()
    assert "will not recommend" in out
    assert "Linux:" in out and "Windows:" in out and "macOS:" in out


def test_cli_json_output_is_machine_readable():
    code, out, err = run_cli(["cold-stream", "--json"], simulate("windows"))
    assert code == 0 and err == ""
    data = json.loads(out)
    assert data["matched"] is True
    assert data["bytes_streamed"] == 1536
    assert data["experts_touched"] == 6
    assert data["os"] == "windows"
    assert any("Linux:" in line for line in data["os_notes"])
    assert "\u2014" not in out and "\u2013" not in out


def test_cli_usage_error_prints_os_notes_on_stderr():
    code, _out, err = run_cli(["cold-stream", "--bogus"], simulate("unknown"))
    assert code == 2
    assert oslayer.UNKNOWN_PHRASE in err
    assert "error:" in err


def test_expert_menu_runs_cold_stream_and_explains_unknown_os():
    sensor = simulate("unknown")
    feature_number = str(next(
        index for index, (feature, _title) in enumerate(cli_ui.EXPERT_FEATURES, 1)
        if feature == "cold-stream"))
    back = str(len(cli_ui.EXPERT_FEATURES) + 1)
    output = io.StringIO()
    ui = cli_ui.CliUi(stdin=io.StringIO("%s\n%s\n" % (feature_number, back)),
                      stdout=output, stderr=io.StringIO(),
                      deps=cli_ui.CliUiDeps(os_sensor=sensor), is_tty=True)
    ui.run_expert()
    text = output.getvalue()
    assert "Cold-expert streaming self-check (in-process, bytes streamed, no speed claim)" in text
    assert "match exactly: YES" in text
    assert "bytes streamed: 1536" in text
    assert "experts touched: 6" in text
    assert oslayer.UNKNOWN_PHRASE in text
    assert "Linux:" in text and "Windows:" in text and "macOS:" in text


def test_subprocess_cli_smoke_test_leaves_scratch_folder_empty(capsys):
    scratch = tempfile.mkdtemp(prefix="cold-stream-cli-", dir=os.environ["TMPDIR"])
    env = dict(os.environ, PYTHONPATH=SRC, PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run([sys.executable, "-m", "saint_observer.cli", "cold-stream"],
                          capture_output=True, text=True, env=env, cwd=scratch, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert "match exactly: YES" in proc.stdout
    assert os.listdir(scratch) == []
    print("kept cold-stream test scratch folder: %s" % scratch)
