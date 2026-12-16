"""Tests for the in-process bandwidth-runtime self-check (two schemes, bytes moved)."""
import io
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_tmproot  # noqa: F401,E402  keeps any temp folders under TMPDIR
from saint_observer import bandwidth_runtime as br
from saint_observer import cli, cli_ui, oslayer


def test_both_schemes_produce_exactly_equal_results():
    report = br.self_check()
    assert report["matched"] is True
    assert report["final_output_stream"] == report["final_output_ship"]
    assert len(report["final_output_stream"]) == 8


def test_schemes_match_for_other_shapes_and_dtypes():
    for shape in ((1, 2, 1, 4, 4, 1), (4, 8, 3, 16, 16, 2), (2, 3, 2, 5, 5, 8)):
        n_layers, n_experts, top_k, in_f, out_f, dtype = shape
        store, router, activations = br.build_demo_model(
            n_layers, n_experts, top_k, in_f, out_f, seed=7,
            dtype_bytes=dtype)
        out_stream, bytes_stream = br.run_scheme_stream(store, router,
                                                        activations, top_k)
        out_ship, bytes_ship = br.run_scheme_ship_activations(
            store, router, activations, top_k)
        assert out_stream == out_ship
        assert bytes_stream == n_layers * top_k * out_f * in_f * dtype
        assert bytes_ship == n_layers * (in_f + out_f) * dtype


def test_byte_counts_stream_weights_and_ship_activations():
    report = br.self_check()
    n_layers, top_k = report["layers"], report["top_k"]
    in_f = 8
    dtype = report["dtype_bytes"]
    assert report["bytes_stream"] == n_layers * top_k * in_f * in_f * dtype
    assert report["bytes_ship_activations"] == n_layers * 2 * in_f * dtype
    assert report["bytes_stream"] > report["bytes_ship_activations"]
    assert report["pinned_bytes"] == \
        n_layers * report["n_experts"] * in_f * in_f * dtype


def test_stream_moves_only_weight_bytes_ship_moves_only_activations():
    store, router, activations = br.build_demo_model(dtype_bytes=2)
    _, bytes_stream = br.run_scheme_stream(store, router, activations, 2)
    _, bytes_ship = br.run_scheme_ship_activations(store, router,
                                                   activations, 2)
    in_f = len(activations)
    n_experts = len(store.layers[0])
    # Streamed weight bytes are exactly the pinned bytes of the active
    # experts: pinned total scaled by top_k / n_experts.
    assert bytes_stream == store.pinned_bytes * 2 // n_experts
    # Shipped bytes are only activations in and combined partial sums out.
    assert bytes_ship == len(router) * 2 * in_f * 2
    assert bytes_ship < bytes_stream


def test_pinned_rows_are_held_immutably_and_never_copied_on_the_pinned_side():
    store, router, activations = br.build_demo_model()
    row_id = store.layers[0][0][0]
    br.run_scheme_ship_activations(store, router, activations, 2)
    assert store.layers[0][0][0] is row_id


def test_demo_model_is_deterministic():
    a = br.self_check()
    b = br.self_check()
    assert a == b


@pytest.mark.parametrize("kwargs", [
    {"n_layers": 0}, {"n_experts": 0}, {"top_k": 0}, {"in_features": -1},
])
def test_self_check_rejects_bad_shapes(kwargs):
    with pytest.raises(ValueError):
        br.self_check(**kwargs)


def test_route_picks_top_k_by_score_with_index_ties():
    assert br.route((5, 1, 5, 2), 2) == [0, 2]
    assert br.route((1, 2, 3), 3) == [2, 1, 0]
    with pytest.raises(ValueError):
        br.route((1, 2), 3)


def test_matvec_rejects_length_mismatch():
    with pytest.raises(ValueError):
        br.matvec([(1, 2)], [1, 2, 3])


def test_cli_runs_self_check_and_explains_os(monkeypatch, capsys):
    sensor = oslayer.detect(
        platform_system="Linux", machine="x86_64", env={},
        which=lambda _name: None, read_text=lambda _path: None)
    monkeypatch.setattr(oslayer, "detect", lambda: sensor)

    assert cli.main(["bandwidth-runtime"]) == 0
    output = capsys.readouterr().out
    assert "results match: YES" in output
    assert "bytes moved, scheme 1 stream weights: 768" in output
    assert "bytes moved, scheme 2 ship activations: 96" in output
    assert "pinned resident expert bytes" in output
    assert "no engine was started" in output
    assert "GPU was not touched" in output
    assert "no speedup" in output
    assert "Saint detected Linux." in output
    assert "Linux:" in output and "Windows:" in output and "macOS:" in output
    assert "speedup" not in output.split("no speedup")[0].lower()


def test_cli_and_ui_report_unknown_os_without_recommending(monkeypatch, capsys):
    sensor = oslayer.detect(platform_system="Plan9", machine="x86_64", env={},
                            which=lambda _name: None,
                            read_text=lambda _path: None)
    monkeypatch.setattr(oslayer, "detect", lambda: sensor)

    assert cli.main(["bandwidth-runtime"]) == 0
    unknown = oslayer.UNKNOWN_PHRASE
    assert unknown in capsys.readouterr().out

    feature_number = str(next(
        index for index, (feature, _title) in enumerate(cli_ui.EXPERT_FEATURES, 1)
        if feature == "bandwidth-runtime"))
    back = str(len(cli_ui.EXPERT_FEATURES) + 1)
    output = io.StringIO()
    ui = cli_ui.CliUi(stdin=io.StringIO("%s\n%s\n" % (feature_number, back)),
                      stdout=output, deps=cli_ui.CliUiDeps(os_sensor=sensor),
                      is_tty=True)
    ui.run_expert()

    text = output.getvalue()
    assert "Bandwidth runtime self-check (two schemes, bytes moved, read-only)" in text
    assert "results match: YES" in text
    assert "bytes moved, scheme 1 stream weights: 768" in text
    assert unknown in text
    assert "Linux:" in text and "Windows:" in text and "macOS:" in text


def test_usage_error_prints_the_runtime_os_notes(capsys):
    with pytest.raises(SystemExit) as cm:
        cli.main(["bandwidth-runtime", "--no-such-flag"])
    assert cm.value.code == 2
    err = capsys.readouterr().err
    assert "Saint detected Linux." in err or \
        "Saint could not confirm support on this machine" in err
