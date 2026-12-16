"""Approval-gate and argument tests for the live saint-spec runner."""
import io
import os
import sys
import tempfile
from types import SimpleNamespace

import pytest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "src")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_tmproot  # noqa: E402,F401
from saint_observer import cli, cli_ui, oslayer, spec_run_cli  # noqa: E402


@pytest.fixture
def persistent_dir():
    root = tempfile.mkdtemp(
        prefix="saint-spec-run-test-",
        dir=os.environ.get("TMPDIR"))
    print("PERSISTENT_SPEC_RUN_TEST_PATH=%s" % root,
          file=sys.stderr, flush=True)
    return root


def caller_files(root):
    model = os.path.join(root, "target.gguf")
    draft = os.path.join(root, "draft.gguf")
    engine = os.path.join(root, "saint-spec")
    for path in (model, draft):
        with open(path, "x", encoding="utf-8") as file:
            file.write("test placeholder; never loaded")
    with open(engine, "x", encoding="utf-8") as file:
        file.write("#!/bin/sh\nexit 0\n")
    os.chmod(engine, 0o755)
    return engine, model, draft


def test_cli_default_previews_k_zero_without_running(persistent_dir, monkeypatch):
    engine, model, _draft = caller_files(persistent_dir)
    calls = []
    monkeypatch.setattr(spec_run_cli.subprocess, "run",
                        lambda *args, **kwargs: calls.append((args, kwargs)))
    out, err = io.StringIO(), io.StringIO()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "stdout", out)
        patch.setattr(sys, "stderr", err)
        code = cli.main([
            "spec-run", "--engine", engine, "--model", model,
            "--prompt", "A caller prompt",
        ])
    assert code == 0
    assert calls == []
    assert "--saint-k 0 --saint-no-draft" in out.getvalue()
    assert "K=0; drafting is off." in out.getvalue()
    assert "add --yes" in out.getvalue()
    assert err.getvalue() == ""


def test_yes_runs_only_caller_binary_with_requested_model_and_prompt(
        persistent_dir, monkeypatch):
    engine, model, _draft = caller_files(persistent_dir)
    calls = []

    def run(argv, check):
        calls.append((argv, check))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(spec_run_cli.subprocess, "run", run)
    out = io.StringIO()
    args = SimpleNamespace(
        engine=engine, model=model, prompt="literal; not shell syntax",
        n_predict=9, k=0, enable_drafting=False, draft_model=None,
        spec_type=None, max_k=None, ctx_size=2048, threads=2,
        n_gpu_layers=0, yes=True)
    assert spec_run_cli.cmd_spec_run(args, out=out, err=io.StringIO()) == 0
    assert len(calls) == 1
    argv, check = calls[0]
    assert argv[0] == os.path.abspath(engine)
    assert argv[argv.index("-m") + 1] == os.path.abspath(model)
    assert argv[argv.index("-p") + 1] == "literal; not shell syntax"
    assert argv[argv.index("-n") + 1] == "9"
    assert argv[argv.index("--ctx-size") + 1] == "2048"
    assert argv[argv.index("--threads") + 1] == "2"
    assert argv[argv.index("--n-gpu-layers") + 1] == "0"
    assert "--saint-no-draft" in argv
    assert check is False
    assert "Running only the caller-supplied saint-spec" in out.getvalue()


@pytest.mark.parametrize(("changes", "message"), [
    ({"enable_drafting": False}, "explicit --enable-drafting"),
    ({"draft_model": None}, "requires --draft-model"),
    ({"spec_type": None}, "requires --spec-type"),
    ({"max_k": None}, "positive --max-k"),
    ({"max_k": 1}, "must not exceed --max-k"),
])
def test_positive_k_requires_every_gate_and_valid_limit(
        persistent_dir, changes, message):
    engine, model, draft = caller_files(persistent_dir)
    values = dict(
        engine=engine, model=model, prompt="hello", n_predict=8, k=2,
        enable_drafting=True, draft_model=draft, spec_type="draft-mtp",
        max_k=3, ctx_size=None, threads=None, n_gpu_layers=None, yes=False)
    values.update(changes)
    with pytest.raises(ValueError, match=message):
        spec_run_cli.build_command(SimpleNamespace(**values))


def test_positive_k_builds_gated_command_and_labels_output_change(persistent_dir):
    engine, model, draft = caller_files(persistent_dir)
    args = SimpleNamespace(
        engine=engine, model=model, prompt="hello", n_predict=8, k=2,
        enable_drafting=True, draft_model=draft, spec_type="draft-mtp",
        max_k=3, ctx_size=None, threads=None, n_gpu_layers=None, yes=False)
    command, changes_output = spec_run_cli.build_command(args)
    assert changes_output is True
    assert command[command.index("-md") + 1] == os.path.abspath(draft)
    assert command[command.index("--spec-type") + 1] == "draft-mtp"
    assert command[command.index("--spec-draft-n-max") + 1] == "3"
    assert command[command.index("--saint-k") + 1] == "2"
    assert "--saint-no-draft" not in command

    out = io.StringIO()
    assert spec_run_cli.cmd_spec_run(args, out=out, err=io.StringIO()) == 0
    assert "changes output" in out.getvalue()
    assert "general output identity is not guaranteed" in out.getvalue()

    args.yes = True
    executed = []
    out = io.StringIO()
    assert spec_run_cli.cmd_spec_run(
        args, out=out, err=io.StringIO(),
        runner=lambda argv, check: (
            executed.append((argv, check)), SimpleNamespace(returncode=0)
        )[1]) == 0
    assert len(executed) == 1
    assert executed[0][1] is False
    assert "-md" in executed[0][0]
    assert "--saint-k" in executed[0][0]
    assert "changes output" in out.getvalue()


def test_k_zero_rejects_draft_configuration(persistent_dir):
    engine, model, draft = caller_files(persistent_dir)
    args = SimpleNamespace(
        engine=engine, model=model, prompt="hello", n_predict=8, k=0,
        enable_drafting=False, draft_model=draft, spec_type=None,
        max_k=None, ctx_size=None, threads=None, n_gpu_layers=None, yes=False)
    with pytest.raises(ValueError, match="K=0 runs with drafting off"):
        spec_run_cli.build_command(args)


def test_expert_menu_spec_run_action_previews_and_requires_exact_yes(
        persistent_dir, monkeypatch):
    engine, model, _draft = caller_files(persistent_dir)
    calls = []
    monkeypatch.setattr(spec_run_cli.subprocess, "run",
                        lambda *args, **kwargs: calls.append(args))
    inputs = "\n".join((engine, model, "hello", "", "", "no")) + "\n"
    out = io.StringIO()
    sensor = oslayer.detect(
        platform_system="Linux", machine="x86_64", env={},
        which=lambda _name: None, read_text=lambda _path: None)
    ui = cli_ui.CliUi(
        stdin=io.StringIO(inputs), stdout=out, stderr=io.StringIO(),
        deps=cli_ui.CliUiDeps(os_sensor=sensor), is_tty=lambda: True)
    ui.show_spec_run()
    assert ("spec-run", "Run caller-supplied saint-spec "
            "(preview first; K>0 changes output)") in cli_ui.EXPERT_FEATURES
    assert calls == []
    assert "Preview only: nothing was run" in out.getvalue()


def test_expert_menu_requires_opt_in_and_yes_to_run_k_above_zero(
        persistent_dir, monkeypatch):
    engine, model, draft = caller_files(persistent_dir)
    calls = []

    def run(argv, check):
        calls.append((argv, check))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(spec_run_cli.subprocess, "run", run)
    sensor = oslayer.detect(
        platform_system="Linux", machine="x86_64", env={},
        which=lambda _name: None, read_text=lambda _path: None)
    values = "\n".join((
        engine, model, "hello", "8", "2", "yes", draft, "draft-mtp",
        "3", "yes",
    )) + "\n"
    out = io.StringIO()
    ui = cli_ui.CliUi(
        stdin=io.StringIO(values), stdout=out, stderr=io.StringIO(),
        deps=cli_ui.CliUiDeps(os_sensor=sensor), is_tty=lambda: True)
    ui.show_spec_run()
    assert len(calls) == 1
    argv, check = calls[0]
    assert check is False
    assert argv[argv.index("--saint-k") + 1] == "2"
    assert argv[argv.index("--spec-draft-n-max") + 1] == "3"
    assert "changes output" in out.getvalue()
    assert "general output identity is not guaranteed" in out.getvalue()

    no_opt_in = "\n".join((engine, model, "hello", "8", "2", "no")) + "\n"
    out = io.StringIO()
    denied = cli_ui.CliUi(
        stdin=io.StringIO(no_opt_in), stdout=out, stderr=io.StringIO(),
        deps=cli_ui.CliUiDeps(os_sensor=sensor), is_tty=lambda: True)
    denied.show_spec_run()
    assert len(calls) == 1
    assert "K>0 drafting was not enabled; nothing was run." in out.getvalue()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
