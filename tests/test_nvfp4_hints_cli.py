"""CLI and expert-menu tests for read-only NVFP4 file hints (item 20).

All inputs are caller-supplied; no GPU is queried, no network is used, and
no model file is edited or deleted.
"""
import ast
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

from saint_observer import cli, cli_ui, guardrails, nvfp4_hints, nvfp4_hints_cli, oslayer  # noqa: E402

_REAL_DETECT = oslayer.detect
UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE
DETECTED_PHRASE = {
    "linux": "Saint detected Linux.",
    "windows": "Saint detected Windows.",
    "macos": "Saint detected macOS on Apple Silicon.",
    "unknown": UNKNOWN_PHRASE,
}


def _sensor(os_name="linux", nvidia=True):
    platform = {"linux": "Linux", "windows": "Windows",
                "macos": "Darwin", "unknown": "Plan9"}[os_name]
    arch = "arm64" if os_name == "macos" else "x86_64"
    which = (lambda name: "/usr/bin/nvidia-smi" if nvidia else None)
    run = (lambda argv: type("R", (), {
        "returncode": 0 if nvidia else 1,
        "stdout": "NVIDIA GeForce RTX 5090\n" if nvidia else "",
    })())
    return _REAL_DETECT(platform_system=platform, machine=arch, env={},
                        which=which, run=run, read_text=lambda _p: None)


def _run_cli(monkeypatch, args, sensor=None):
    seen = {}
    default_sensor = sensor if sensor is not None else _sensor()

    def detect(**kwargs):
        seen.update(kwargs)
        if "which" in kwargs:
            assert kwargs["which"]("nvidia-smi") is None
            assert kwargs["run"](["nvidia-smi"]) is None
        return default_sensor

    monkeypatch.setattr(nvfp4_hints_cli.oslayer, "detect", detect)
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = cli.main(["nvfp4-hints", *args])
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue(), err.getvalue(), seen


def _hint_args(extra=()):
    return [
        "--gpu-name", "NVIDIA GeForce RTX 5090",
        "--compute-capability", "12.0",
        "--model-file", "Qwen3-30B-A3B-Q4_K_M.gguf",
        "--quant", "Q4_K_M",
        "--published-nvfp4", "Llama-3-8B-NVFP4.gguf",
        "--published-nvfp4", "Qwen3-30B-A3B-NVFP4.gguf",
        *extra,
    ]


def _menu_number(fid):
    return str(next(i for i, (name, _) in enumerate(cli_ui.EXPERT_FEATURES, 1)
                    if name == fid))


def test_parser_and_describe_manifest_include_nvfp4_hints():
    parser = cli.build_parser("saint-tuner")
    actions = next(action for action in parser._actions if action.dest == "command")
    command = actions.choices["nvfp4-hints"]
    flags = {option for action in command._actions for option in action.option_strings}
    assert {"--gpu-name", "--compute-capability", "--model-file",
            "--quant", "--published-nvfp4", "--json"} <= flags

    from saint_observer.describe import build_manifest
    manifest = build_manifest(parser)
    entry = next(s for s in manifest["subcommands"] if s["name"] == "nvfp4-hints")
    published = next(f for f in entry["flags"] if f["name"] == "--published-nvfp4")
    assert published["type"] == "string"
    codes = {item["code"]: item["subcommands"] for item in manifest["exit_codes"]}
    assert "nvfp4-hints" in codes[0]
    assert "nvfp4-hints" in codes[2]


@pytest.mark.parametrize("os_name", ["linux", "windows", "macos", "unknown"])
def test_os_explanation_and_usage_error_notes_cover_all_platforms(os_name, monkeypatch):
    sensor = _sensor(os_name, nvidia=(os_name == "linux"))
    notes = nvfp4_hints_cli.os_explanation(sensor)
    assert DETECTED_PHRASE[os_name] in notes
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in notes
    assert notes.count(UNKNOWN_PHRASE) == (1 if os_name == "unknown" else 0)
    assert "\u2014" not in notes and "\u2013" not in notes

    monkeypatch.setattr(nvfp4_hints_cli.oslayer, "detect", lambda **_kwargs: sensor)
    usage_notes = cli.usage_error_os_notes(["nvfp4-hints"])
    assert DETECTED_PHRASE[os_name] in usage_notes
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in usage_notes


@pytest.mark.parametrize("drop_flag", [None, "--gpu-name", "--compute-capability",
                                       "--model-file", "--quant"])
def test_missing_required_inputs_explain_needs_os_and_exit_two(monkeypatch, drop_flag):
    args = _hint_args() if drop_flag is not None else []
    if drop_flag is not None:
        index = args.index(drop_flag)
        del args[index:index + 2]
    code, out, err, calls = _run_cli(monkeypatch, args)

    assert code == 2
    assert out == ""
    assert "Inputs needed:" in err
    assert nvfp4_hints_cli.NEEDS_INPUTS in err
    for flag in nvfp4_hints_cli.REQUIRED_FLAGS:
        if drop_flag is None or flag == drop_flag:
            assert flag in err
    assert DETECTED_PHRASE["linux"] in err
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in err
    assert calls["which"] and calls["run"]


@pytest.mark.parametrize("bad_cc", ["abc", "12", "12.0.1", "-1.0", "12.x", ""])
def test_invalid_compute_capability_exits_two_with_os_notes(monkeypatch, bad_cc):
    code, out, err, _calls = _run_cli(
        monkeypatch, ["--gpu-name", "NVIDIA GeForce RTX 5090",
                      "--compute-capability", bad_cc,
                      "--model-file", "Qwen3-30B-A3B-Q4_K_M.gguf",
                      "--quant", "Q4_K_M"])
    assert code == 2
    assert out == ""
    assert "error:" in err
    assert "MAJOR.MINOR" in err
    assert DETECTED_PHRASE["linux"] in err
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in err


def test_argparse_unknown_option_prints_feature_os_notes(monkeypatch):
    code, out, err, _calls = _run_cli(monkeypatch, ["--bogus"])
    assert code == 2
    assert out == ""
    assert DETECTED_PHRASE["linux"] in err
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in err


def test_blackwell_with_matching_published_file_hints_and_keeps_caveat(monkeypatch):
    code, out, err, _calls = _run_cli(monkeypatch, _hint_args())
    assert code == 0, err
    assert "NVFP4 file hint [changes output]: Qwen3-30B-A3B-NVFP4.gguf" in out
    assert nvfp4_hints.CAVEAT in out
    assert "prompt speed" in out
    assert "decode win is not established" in out
    assert "outputs differ from the current quant" in out
    assert "No measured speedup is claimed." in out
    assert DETECTED_PHRASE["linux"] in out
    assert "\u2014" not in out and "\u2013" not in out

    code_json, out_json, _err, _calls = _run_cli(monkeypatch, _hint_args(["--json"]))
    assert code_json == 0
    data = json.loads(out_json)
    assert data["label"] == "changes output"
    assert data["caveat"] == nvfp4_hints.CAVEAT
    assert data["measured_speedup"] is None
    assert data["stock_weights_only"] is True
    assert data["result"]["hint"] is True
    assert data["result"]["matches"] == ["Qwen3-30B-A3B-NVFP4.gguf"]
    assert DETECTED_PHRASE["linux"] in data["os_explanation"]


@pytest.mark.parametrize("args,expected", [
    (["--gpu-name", "NVIDIA GeForce RTX 4090", "--compute-capability", "8.9",
      "--model-file", "Qwen3-30B-A3B-Q4_K_M.gguf", "--quant", "Q4_K_M",
      "--published-nvfp4", "Qwen3-30B-A3B-NVFP4.gguf"],
     "NVFP4 needs a Blackwell GPU"),
    (["--gpu-name", "NVIDIA RTX 6000 Blackwell", "--compute-capability", "10.0",
      "--model-file", "Qwen3-30B-A3B-Q4_K_M.gguf", "--quant", "Q4_K_M"],
     "no published NVFP4 file"),
    (["--gpu-name", "NVIDIA GeForce RTX 5090", "--compute-capability", "12.0",
      "--model-file", "Qwen3-30B-A3B-NVFP4.gguf", "--quant", "NVFP4",
      "--published-nvfp4", "Qwen3-30B-A3B-NVFP4.gguf"],
     "already is NVFP4"),
])
def test_no_hint_cases_still_print_label_caveat_and_os(monkeypatch, args, expected):
    code, out, err, _calls = _run_cli(monkeypatch, args)
    assert code == 0, err
    assert expected in out
    assert "label: changes output" in out
    assert nvfp4_hints.CAVEAT in out
    assert "No measured speedup is claimed." in out


def test_unknown_os_prints_exact_unconfirmed_phrase(monkeypatch):
    code, out, _err, _calls = _run_cli(monkeypatch, _hint_args(), sensor=_sensor("unknown"))
    assert code == 0
    assert out.count(UNKNOWN_PHRASE) == 1
    assert "Recommendation withheld because OS support could not be confirmed." in out
    assert "NVFP4 file hint [changes output]" not in out
    assert "Qwen3-30B-A3B-NVFP4.gguf" not in out.split("Current model:", 1)[-1]


def test_cli_does_not_probe_gpu_or_modify_model_file(monkeypatch):
    root = tempfile.mkdtemp(
        prefix="nvfp4-hints-cli-",
        dir=os.environ.get("TMPDIR", tempfile.gettempdir()))
    model_dir = os.path.join(root, "models")
    os.mkdir(model_dir)
    path = os.path.join(model_dir, "Qwen3-30B-A3B-Q4_K_M.gguf")
    payload = b"GGUF\r\n\x00\x00\x00\x00stock-test-weights"
    with open(path, "wb") as target:
        target.write(payload)
    before = os.stat(path)
    print("PERSISTENT_NVFP4_HINTS_TEST_PATH=%s" % path, file=sys.stderr, flush=True)

    args = _hint_args()
    index = args.index("--model-file")
    args[index + 1] = path
    code, out, err, calls = _run_cli(monkeypatch, args)
    assert code == 0, err
    assert calls["which"] and calls["run"]

    args[index + 1] = "/models/Qwen3-30B-A3B-Q4_K_M.gguf"
    code, out, err, _calls = _run_cli(monkeypatch, args)
    assert code == 0, err
    assert "NVFP4 file hint [changes output]: Qwen3-30B-A3B-NVFP4.gguf" in out
    with open(path, "rb") as source:
        assert source.read() == payload
    after = os.stat(path)
    assert after.st_mtime_ns == before.st_mtime_ns
    assert os.path.isfile(path)


def test_ui_expert_entry_full_flow_blank_and_invalid_inputs():
    sensor = _sensor("linux", nvidia=False)
    plan = {"hardware": {}, "cpu": {}, "memory": {}, "models_found": 0,
            "chosen_model": {}, "actions": [], "notes": [], "os_notes": []}
    deps = cli_ui.CliUiDeps(plan_fn=lambda: plan, os_sensor=sensor)
    answers = "\n".join(_hint_args()[1::2] + [""]) + "\n"
    stdin = io.StringIO("1\n%s\n%s\n%s\n4\n" % (
        _menu_number("nvfp4-hints"), answers, len(cli_ui.EXPERT_FEATURES) + 1))
    out = io.StringIO()
    ui = cli_ui.CliUi(stdin=stdin, stdout=out, stderr=io.StringIO(),
                      deps=deps, is_tty=lambda: True)
    assert ui.run() == 0
    text = out.getvalue()
    assert "NVFP4 file hint [changes output]: Qwen3-30B-A3B-NVFP4.gguf" in text
    assert nvfp4_hints.CAVEAT in text
    for label in ("Linux:", "Windows:", "macOS:"):
        assert label in text

    for bad_answers in ("\n\n\n\n\n", "RTX 5090\nnot-a-cc\nQwen3-30B-A3B-Q4_K_M.gguf\nQ4_K_M\n\n"):
        err_out = io.StringIO()
        err_ui = cli_ui.CliUi(
            stdin=io.StringIO(bad_answers), stdout=err_out, stderr=io.StringIO(),
            deps=deps, is_tty=lambda: True)
        err_ui.show_nvfp4_hints()
        err_text = err_out.getvalue()
        assert "error:" in err_text
        assert DETECTED_PHRASE["linux"] in err_text
        for label in ("Linux:", "Windows:", "macOS:"):
            assert label in err_text


def test_module_has_no_delete_calls_or_network_primitives():
    path = os.path.join(SRC, "saint_observer", "nvfp4_hints_cli.py")
    with open(path, encoding="utf-8") as source:
        src = source.read()
    assert guardrails.python_delete_calls(src) == []
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = {node.module.split(".")[0]}
        else:
            continue
        assert not names & {"subprocess", "socket", "urllib", "http", "shutil"}
