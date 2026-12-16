"""CLI and expert-menu tests for the simulated tensor-split advisor."""
import contextlib
import io
import json
import os
import sys
import tempfile

import pytest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "src")
sys.path.insert(0, SRC)

from saint_observer import cli, cli_ui, tensor_split_cli  # noqa: E402


def test_parser_and_describe_manifest_include_tensor_split():
    parser = cli.build_parser()
    actions = next(action for action in parser._actions
                   if action.dest == "command")
    command = actions.choices["tensor-split"]
    flags = {option for action in command._actions
             for option in action.option_strings}

    assert {"--gpu", "--model-bytes", "--kv-bytes", "--input-json"} <= flags
    from saint_observer.describe import subcommands_from_parser
    assert "tensor-split" in {
        entry["name"] for entry in subcommands_from_parser(parser)}


def _sensor(os_name="linux"):
    return {"os": os_name, "chip": "unknown", "features": {}}


def _run_cli(monkeypatch, args, sensor=None):
    seen = {}

    def detect(**kwargs):
        seen.update(kwargs)
        if "which" in kwargs:
            assert kwargs["which"]("nvidia-smi") is None
            assert kwargs["run"](["nvidia-smi"]) is None
        return sensor or _sensor()

    monkeypatch.setattr(tensor_split_cli.oslayer, "detect", detect)
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        result = cli.main(["tensor-split", *args])
    return result, output.getvalue(), seen


def test_no_arguments_explains_inputs_os_and_not_offered(monkeypatch):
    result, output, calls = _run_cli(monkeypatch, [])

    assert result == 0
    assert "Inputs needed:" in output
    assert "Tensor split not offered" in output
    assert "2 or more GPUs; 0 given" in output
    assert "no second GPU is assumed" in output
    assert "output-neutral; untested on hardware" in output
    assert "No measured speedup is claimed." in output
    assert "Linux:" in output and "Windows:" in output and "macOS:" in output
    assert calls["which"] and calls["run"]


def test_one_gpu_is_not_offered_without_requesting_sizes(monkeypatch):
    result, output, _calls = _run_cli(
        monkeypatch, ["--gpu", "Only GPU,24000,900"])

    assert result == 0
    assert "Tensor split not offered" in output
    assert "2 or more GPUs; 1 given" in output


def test_two_caller_supplied_gpus_produce_only_a_labeled_proposal(monkeypatch):
    result, output, _calls = _run_cli(monkeypatch, [
        "--gpu", "GPU A,24000,900",
        "--gpu", "GPU B,24000,900",
        "--model-bytes", "16777216000",
        "--kv-bytes", "2097152000",
    ])

    assert result == 0
    assert "Tensor split offered:" in output
    assert "Proposed --tensor-split: 1,1" in output
    assert "Default candidate: --split-mode layer" in output
    assert "output-neutral; untested on hardware" in output
    assert "No measured speedup is claimed." in output


def test_json_input_is_read_and_its_directory_is_preserved(monkeypatch):
    root = tempfile.mkdtemp(
        prefix="tensor-split-cli-",
        dir=os.environ.get("TMPDIR", tempfile.gettempdir()))
    path = os.path.join(root, "input.json")
    with open(path, "w", encoding="utf-8") as target:
        json.dump({
            "gpus": [
                {"name": "GPU A", "free_vram_mib": 24000,
                 "bandwidth_gbps": 900},
                {"name": "GPU B", "free_vram_mib": 24000,
                 "bandwidth_gbps": 900},
            ],
            "model_bytes": 16777216000,
            "kv_bytes": 2097152000,
        }, target)
    print("PERSISTENT_TENSOR_SPLIT_TEST_PATH=%s" % path)

    result, output, _calls = _run_cli(monkeypatch, ["--input-json", path])

    assert result == 0
    assert "Tensor split offered:" in output
    assert "Proposed --tensor-split: 1,1" in output
    assert os.path.isfile(path)


def test_unknown_os_prints_exact_unconfirmed_support_phrase(monkeypatch):
    unknown = _sensor("unknown")
    result, output, _calls = _run_cli(monkeypatch, [], sensor=unknown)

    assert result == 0
    assert output.count(
        "Saint could not confirm support on this machine, so it will not recommend this."
    ) == 1
    assert "Linux:" in output and "Windows:" in output and "macOS:" in output


def test_ui_entry_accepts_supplied_gpu_descriptions_without_gpu_detection(
        monkeypatch):
    monkeypatch.setattr(
        tensor_split_cli.oslayer, "detect",
        lambda **_kwargs: pytest.fail("UI tensor-split must use its injected OS"))
    inputs = (
        "GPU A,24000,900\nGPU B,24000,900\n\n"
        "16777216000\n2097152000\n")
    output = io.StringIO()
    deps = cli_ui.CliUiDeps(os_sensor=_sensor())
    ui = cli_ui.CliUi(
        stdin=io.StringIO(inputs), stdout=output, stderr=io.StringIO(),
        deps=deps, is_tty=lambda: True)

    ui.show_tensor_split()
    text = output.getvalue()

    assert "Proposed --tensor-split: 1,1" in text
    assert "output-neutral; untested on hardware" in text
    assert "Linux:" in text and "Windows:" in text and "macOS:" in text


def test_ui_reports_invalid_gpu_values_without_falling_back_to_detection(
        monkeypatch):
    monkeypatch.setattr(
        tensor_split_cli.oslayer, "detect",
        lambda **_kwargs: pytest.fail("UI tensor-split must use its injected OS"))
    output = io.StringIO()
    deps = cli_ui.CliUiDeps(os_sensor=_sensor())
    ui = cli_ui.CliUi(
        stdin=io.StringIO("GPU A,-1,900\n"), stdout=output,
        stderr=io.StringIO(), deps=deps, is_tty=lambda: True)

    ui.show_tensor_split()
    text = output.getvalue()

    assert "error:" in text
    assert "free_vram_mib must be >= 0" in text
    assert "Linux:" in text and "Windows:" in text and "macOS:" in text
