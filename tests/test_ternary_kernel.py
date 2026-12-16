import io
import os
import sys

import pytest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import cli, cli_ui, oslayer, ternary_kernel


@pytest.mark.parametrize("weights", [
    [],
    [1],
    [-1, 0, 1],
    [1, -1, 0, 1, 0],
    [0, 1, -1, 0, -1, 1, 1, 0, -1],
])
def test_pack_unpack_round_trip(weights):
    assert ternary_kernel.unpack_weights(
        ternary_kernel.pack_weights(weights)) == weights


@pytest.mark.parametrize("activations", [
    [3, -2, 5, 4],
    [0.5, -1.25, 2.0, 3.5],
])
def test_packed_matvec_matches_unpacked_reference(activations):
    matrix = [[1, 0, -1, 1], [-1, 1, 0, -1], [0, 0, 1, -1]]
    packed = [ternary_kernel.pack_weights(row) for row in matrix]

    assert ternary_kernel.matvec_packed(activations, packed) == \
        ternary_kernel.matvec_reference(activations, matrix)


@pytest.mark.parametrize("value", [2, -2, 0.5, None, "1", []])
def test_pack_rejects_non_ternary_weights(value):
    with pytest.raises(ValueError, match="must be -1, 0, or \\+1"):
        ternary_kernel.pack_weights([0, value])


def test_cli_runs_self_check_and_explains_os(monkeypatch, capsys):
    sensor = oslayer.detect(
        platform_system="Linux", machine="x86_64", env={},
        which=lambda _name: None, read_text=lambda _path: None)
    monkeypatch.setattr(oslayer, "detect", lambda: sensor)

    assert cli.main(["ternary-kernel"]) == 0
    output = capsys.readouterr().out
    assert "Packed and reference results match: YES" in output
    assert "integer activations: packed=" in output
    assert "float activations: packed=" in output
    assert "no model weights were read or changed" in output
    assert "no engine was started" in output
    assert "Saint detected Linux." in output
    assert "Linux:" in output and "Windows:" in output and "macOS:" in output
    assert "Why it helps:" in output
    assert "Pros:" in output and "Cons:" in output
    assert "Technical details:" in output
    assert "Kernel status: packed Python reference self-check only" in output
    assert "no native kernel is integrated" in output
    assert "llama.cpp" not in output
    assert "speedup" not in output.lower()


def test_cli_and_ui_report_unknown_os_without_recommending(monkeypatch, capsys):
    sensor = oslayer.detect(platform_system="Plan9", machine="x86_64", env={},
                            which=lambda _name: None,
                            read_text=lambda _path: None)
    monkeypatch.setattr(oslayer, "detect", lambda: sensor)

    assert cli.main(["ternary-kernel"]) == 0
    unknown = oslayer.UNKNOWN_PHRASE
    assert unknown in capsys.readouterr().out

    feature_number = str(next(
        index for index, (feature, _title) in enumerate(cli_ui.EXPERT_FEATURES, 1)
        if feature == "ternary-kernel"))
    back = str(len(cli_ui.EXPERT_FEATURES) + 1)
    output = io.StringIO()
    ui = cli_ui.CliUi(stdin=io.StringIO("%s\n%s\n" % (feature_number, back)),
                      stdout=output, deps=cli_ui.CliUiDeps(os_sensor=sensor),
                      is_tty=True)
    ui.run_expert()

    text = output.getvalue()
    assert "Ternary kernel self-check (read-only, no speed claim)" in text
    assert "Technical details:" in text
    assert "no native kernel is integrated" in text
    assert "Packed and reference results match: YES" in text
    assert unknown in text
    assert "Linux:" in text and "Windows:" in text and "macOS:" in text


def test_bool_is_not_a_ternary_weight():
    from saint_observer import ternary_kernel
    import pytest
    with pytest.raises(ValueError):
        ternary_kernel.pack_weights([True])
    with pytest.raises(ValueError):
        ternary_kernel.pack_weights([False])
