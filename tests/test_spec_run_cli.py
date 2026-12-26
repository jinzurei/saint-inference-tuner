"""Approval-gate and argument tests for the live saint-spec runner."""
import io
import json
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
def persistent_dir(monkeypatch):
    # saint-spec refuses result paths under /tmp. Keep this module's scratch
    # outside /tmp even when the suite TMPDIR is the usual system temp folder.
    base = os.environ.get("SAINT_SPEC_RUN_TEST_ROOT")
    if not base:
        base = os.path.join(os.path.expanduser("~"), ".cache", "saint-spec-run-tests")
    os.makedirs(base, exist_ok=True)
    root = tempfile.mkdtemp(prefix="saint-spec-run-test-", dir=base)
    print("PERSISTENT_SPEC_RUN_TEST_PATH=%s" % root,
          file=sys.stderr, flush=True)
    monkeypatch.chdir(root)
    monkeypatch.setenv("TMPDIR", root)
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


def test_default_result_path_uses_safe_existing_tmpdir(persistent_dir, monkeypatch):
    engine, model, _draft = caller_files(persistent_dir)
    monkeypatch.setenv("TMPDIR", persistent_dir)
    args = SimpleNamespace(
        engine=engine, model=model, prompt="hello", n_predict=8, k=0,
        enable_drafting=False, draft_model=None, spec_type=None, max_k=None,
        ctx_size=None, threads=None, n_gpu_layers=None, yes=False)

    command, changes_output = spec_run_cli.build_command(args)

    result_path = command[command.index("--saint-out") + 1]
    assert changes_output is False
    assert os.path.dirname(result_path) == persistent_dir
    assert not os.path.exists(result_path)


@pytest.mark.parametrize("tmpdir", ["/tmp", "/tmp/saint-spec-run-uncreated"])
def test_tmpdir_under_system_tmp_falls_back_to_cwd(
        persistent_dir, monkeypatch, tmpdir):
    engine, model, _draft = caller_files(persistent_dir)
    workdir = os.path.join(persistent_dir, "unsafe-tmpdir-workdir")
    os.mkdir(workdir)
    monkeypatch.chdir(workdir)
    monkeypatch.setenv("TMPDIR", tmpdir)
    args = SimpleNamespace(
        engine=engine, model=model, prompt="hello", n_predict=8, k=0,
        enable_drafting=False, draft_model=None, spec_type=None, max_k=None,
        ctx_size=None, threads=None, n_gpu_layers=None, yes=False)

    command, _changes_output = spec_run_cli.build_command(args)

    result_path = command[command.index("--saint-out") + 1]
    assert os.path.dirname(result_path) == os.path.join(
        workdir, "saint-spec-results")
    assert not os.path.exists(os.path.dirname(result_path))
    out = io.StringIO()
    assert spec_run_cli.cmd_spec_run(args, out=out, err=io.StringIO()) == 0
    assert "Preview only: nothing was run" in out.getvalue()
    assert not os.path.exists(os.path.dirname(result_path))
    args.yes = True
    executed = []
    assert spec_run_cli.cmd_spec_run(
        args, out=io.StringIO(), err=io.StringIO(),
        runner=lambda argv, check: (
            executed.append((argv, check)), SimpleNamespace(returncode=1)
        )[1]) == 1
    assert len(executed) == 1
    assert executed[0][1] is False
    approved_path = executed[0][0][executed[0][0].index("--saint-out") + 1]
    assert os.path.dirname(approved_path) == os.path.join(
        workdir, "saint-spec-results")
    assert not approved_path.startswith("/tmp/")
    assert os.path.isdir(os.path.dirname(approved_path))


def test_default_result_path_refuses_cwd_under_system_tmp(
        persistent_dir, monkeypatch):
    engine, model, _draft = caller_files(persistent_dir)
    monkeypatch.delenv("TMPDIR", raising=False)
    monkeypatch.setattr(spec_run_cli.os, "getcwd",
                        lambda: "/tmp/saint-spec-run-uncreated")
    args = SimpleNamespace(
        engine=engine, model=model, prompt="hello", n_predict=8, k=0,
        enable_drafting=False, draft_model=None, spec_type=None, max_k=None,
        ctx_size=None, threads=None, n_gpu_layers=None, yes=True)

    with pytest.raises(ValueError, match="set TMPDIR .* outside /tmp"):
        spec_run_cli.build_command(args)


def test_explicit_result_under_system_tmp_refuses_before_runner(
        persistent_dir, monkeypatch):
    engine, model, _draft = caller_files(persistent_dir)
    monkeypatch.delenv("TMPDIR", raising=False)
    args = SimpleNamespace(
        engine=engine, model=model, prompt="hello", n_predict=8, k=0,
        enable_drafting=False, draft_model=None, spec_type=None, max_k=None,
        ctx_size=None, threads=None, n_gpu_layers=None, yes=True,
        result="/tmp/saint-spec-result-uncreated.json")
    calls = []

    code = spec_run_cli.cmd_spec_run(
        args, out=io.StringIO(), err=io.StringIO(),
        runner=lambda argv, check: calls.append((argv, check)))

    assert code == 2
    assert calls == []


def test_default_result_path_without_tmpdir_uses_cwd_and_preview_creates_nothing(
        persistent_dir, monkeypatch):
    engine, model, _draft = caller_files(persistent_dir)
    workdir = os.path.join(persistent_dir, "preview-workdir")
    os.mkdir(workdir)
    monkeypatch.chdir(workdir)
    monkeypatch.delenv("TMPDIR", raising=False)
    args = SimpleNamespace(
        engine=engine, model=model, prompt="hello", n_predict=8, k=0,
        enable_drafting=False, draft_model=None, spec_type=None, max_k=None,
        ctx_size=None, threads=None, n_gpu_layers=None, yes=False)

    command, _changes_output = spec_run_cli.build_command(args)

    result_path = command[command.index("--saint-out") + 1]
    assert os.path.dirname(result_path) == os.path.join(workdir, "saint-spec-results")
    assert not result_path.startswith("/tmp/")
    assert not os.path.exists(os.path.dirname(result_path))

    out = io.StringIO()
    assert spec_run_cli.cmd_spec_run(args, out=out, err=io.StringIO()) == 0
    assert "Preview only: nothing was run" in out.getvalue()
    assert not os.path.exists(os.path.dirname(result_path))

    args.yes = True
    executed = []
    assert spec_run_cli.cmd_spec_run(
        args, out=io.StringIO(), err=io.StringIO(),
        runner=lambda argv, check: (
            executed.append((argv, check)), SimpleNamespace(returncode=1)
        )[1]) == 1
    assert len(executed) == 1
    assert executed[0][1] is False
    assert os.path.isdir(os.path.dirname(
        executed[0][0][executed[0][0].index("--saint-out") + 1]))


def test_result_path_refuses_existing_file(persistent_dir):
    engine, model, _draft = caller_files(persistent_dir)
    result_path = os.path.join(persistent_dir, "existing-result.json")
    with open(result_path, "x", encoding="utf-8") as file:
        file.write("preserve")
    args = SimpleNamespace(
        engine=engine, model=model, prompt="hello", n_predict=8, k=0,
        enable_drafting=False, draft_model=None, spec_type=None, max_k=None,
        ctx_size=None, threads=None, n_gpu_layers=None, yes=False,
        result=result_path)

    with pytest.raises(ValueError, match="--result already exists"):
        spec_run_cli.build_command(args)

    with open(result_path, encoding="utf-8") as file:
        assert file.read() == "preserve"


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
    assert "Engine result unavailable" in out.getvalue()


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
    inputs = "\n".join((engine, model, "hello", "", "no", "", "no")) + "\n"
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
    assert "Why it helps:" in out.getvalue()
    assert "Pros:" in out.getvalue()
    assert "Cons:" in out.getvalue()
    assert "Technical detail:" in out.getvalue()
    assert "Detected OS: Linux" in out.getvalue()
    assert "Linux commonly uses /tmp" in out.getvalue()
    assert "macOS may resolve /tmp through /private/tmp" in out.getvalue()
    assert "Windows normally uses %TEMP%" in out.getvalue()
    assert "Preview only: nothing was run" in out.getvalue()


def test_expert_menu_spec_run_uses_exact_unknown_os_phrase():
    sensor = oslayer.detect(
        platform_system="UnknownOS", machine="unknown", env={},
        which=lambda _name: None, read_text=lambda _path: None)
    out = io.StringIO()
    ui = cli_ui.CliUi(
        stdin=io.StringIO("\n".join(("", "", "", "", "", "no")) + "\n"),
        stdout=out, stderr=io.StringIO(),
        deps=cli_ui.CliUiDeps(os_sensor=sensor), is_tty=lambda: True)

    ui.show_spec_run()

    assert (oslayer.UNKNOWN_PHRASE + "\n") in out.getvalue()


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
        engine, model, "hello", "8", "no", "2", "yes", draft, "draft-mtp",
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

    no_opt_in = "\n".join(
        (engine, model, "hello", "8", "no", "2", "no")) + "\n"
    out = io.StringIO()
    denied = cli_ui.CliUi(
        stdin=io.StringIO(no_opt_in), stdout=out, stderr=io.StringIO(),
        deps=cli_ui.CliUiDeps(os_sensor=sensor), is_tty=lambda: True)
    denied.show_spec_run()
    assert len(calls) == 1
    assert "K>0 drafting was not enabled; nothing was run." in out.getvalue()


def test_adaptive_mode_passes_zero_in_k_set_and_reports_engine_result(
        persistent_dir):
    engine, model, draft = caller_files(persistent_dir)
    result_path = os.path.join(persistent_dir, "engine-result.json")
    args = SimpleNamespace(
        engine=engine, model=model, prompt="hello", n_predict=8, k=0,
        enable_drafting=False, draft_model=draft, spec_type="draft-mtp",
        max_k=3, mode="adaptive", k_set="0,1,3", result=result_path,
        ctx_size=None, threads=None, n_gpu_layers=0, yes=True)
    calls = []

    def run(argv, check):
        calls.append((argv, check))
        with open(argv[argv.index("--saint-out") + 1], "x",
                  encoding="utf-8") as file:
            json.dump({"k_hist": {"0": 4, "1": 2, "3": 1},
                       "switch_events": ["off", "probe"]}, file)
        return SimpleNamespace(returncode=0)

    out = io.StringIO()
    assert spec_run_cli.cmd_spec_run(
        args, out=out, err=io.StringIO(), runner=run) == 0
    argv, check = calls[0]
    assert check is False
    assert argv[argv.index("--saint-mode") + 1] == "adaptive"
    assert argv[argv.index("--saint-k-set") + 1] == "0,1,3"
    assert argv[argv.index("--saint-out") + 1] == result_path
    assert argv[argv.index("-md") + 1] == os.path.abspath(draft)
    assert "--saint-no-draft" not in argv
    assert "Observed draft-width counts: K=0: 4, K=1: 2, K=3: 1" in out.getvalue()
    assert "Live session early-stop events: off, probe" in out.getvalue()
    assert "Engine result retained at: %s" % result_path in out.getvalue()


def test_successful_run_prints_bounded_identity_labels_verbatim(persistent_dir):
    engine, model, _draft = caller_files(persistent_dir)
    result_path = os.path.join(persistent_dir, "identity-result.json")
    labels = {
        "vs_no_draft_k0": "bounded match: k0 recorded",
        "vs_no_draft_k_gt_0": "changes output: not established",
        "vs_stock_speculative_equal_width": "bounded match: equal width",
    }
    args = SimpleNamespace(
        engine=engine, model=model, prompt="hello", n_predict=8, k=0,
        enable_drafting=False, draft_model=None, spec_type=None, max_k=None,
        ctx_size=None, threads=None, n_gpu_layers=None, yes=True,
        result=result_path)

    def run(argv, check):
        with open(argv[argv.index("--saint-out") + 1], "x",
                  encoding="utf-8") as file:
            json.dump({"identity": labels}, file)
        return SimpleNamespace(returncode=0)

    out = io.StringIO()
    assert spec_run_cli.cmd_spec_run(
        args, out=out, err=io.StringIO(), runner=run) == 0
    text = out.getvalue()
    assert "Bounded identity evidence (not accepted):" in text
    for label, value in labels.items():
        assert "  %s: %s" % (label, value) in text
    assert "No general output identity or speedup is claimed." in text
    assert "Why it helps:" in text
    assert "Pros:" in text and "Cons:" in text
    assert "Technical detail:" in text
    assert any(label in text for label in ("Detected OS: Linux.", "Detected OS: macOS.", "Detected OS: Windows."))
    assert "OS differences:" in text


@pytest.mark.parametrize("payload", [
    {"k_hist": {}},
    {"identity": {
        "vs_no_draft_k0": "recorded",
        "vs_no_draft_k_gt_0": 3,
        "vs_stock_speculative_equal_width": "recorded",
    }},
])
def test_successful_run_reports_missing_or_malformed_identity_unavailable(
        persistent_dir, payload):
    engine, model, _draft = caller_files(persistent_dir)
    result_path = os.path.join(persistent_dir, "identity-result.json")
    args = SimpleNamespace(
        engine=engine, model=model, prompt="hello", n_predict=8, k=0,
        enable_drafting=False, draft_model=None, spec_type=None, max_k=None,
        ctx_size=None, threads=None, n_gpu_layers=None, yes=True,
        result=result_path)

    def run(argv, check):
        with open(argv[argv.index("--saint-out") + 1], "x",
                  encoding="utf-8") as file:
            json.dump(payload, file)
        return SimpleNamespace(returncode=0)

    out = io.StringIO()
    assert spec_run_cli.cmd_spec_run(
        args, out=out, err=io.StringIO(), runner=run) == 0
    assert "Identity labels unavailable: identity object is missing or malformed." \
        in out.getvalue()
    assert "No general output identity or speedup is claimed." in out.getvalue()


def test_engine_nonzero_exit_code_is_preserved(persistent_dir):
    engine, model, _draft = caller_files(persistent_dir)
    args = SimpleNamespace(
        engine=engine, model=model, prompt="hello", n_predict=8, k=0,
        enable_drafting=False, draft_model=None, spec_type=None, max_k=None,
        ctx_size=None, threads=None, n_gpu_layers=None, yes=True,
        result=os.path.join(persistent_dir, "failed-result.json"))
    out = io.StringIO()
    assert spec_run_cli.cmd_spec_run(
        args, out=out, err=io.StringIO(),
        runner=lambda argv, check: SimpleNamespace(returncode=7)) == 7
    assert "Bounded identity evidence" not in out.getvalue()


def test_unknown_os_note_uses_required_phrase(monkeypatch):
    from saint_observer import oslayer
    monkeypatch.setattr(
        oslayer, "detect",
        lambda *a, **k: {"os": "unknown", "features": {}})
    out = io.StringIO()
    spec_run_cli._report_identity(None, out)
    assert ("Saint could not confirm support on this machine, so it will not "
            "recommend this.") in out.getvalue().splitlines()


def test_cli_adaptive_mode_previews_without_running(persistent_dir, monkeypatch):
    engine, model, draft = caller_files(persistent_dir)
    calls = []
    monkeypatch.setattr(spec_run_cli.subprocess, "run",
                        lambda *args, **kwargs: calls.append((args, kwargs)))
    result_path = os.path.join(persistent_dir, "preview-result.json")
    out, err = io.StringIO(), io.StringIO()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "stdout", out)
        patch.setattr(sys, "stderr", err)
        code = cli.main([
            "spec-run", "--engine", engine, "--model", model, "--prompt", "hi",
            "--mode", "adaptive", "--k-set", "0,1", "--draft-model", draft,
            "--spec-type", "draft-mtp", "--max-k", "1", "--result",
            result_path,
        ])
    assert code == 0
    assert calls == []
    assert "--saint-mode adaptive" in out.getvalue()
    assert "--saint-k-set 0,1" in out.getvalue()
    assert "changes output" in out.getvalue()
    assert "add --yes" in out.getvalue()
    assert err.getvalue() == ""


@pytest.mark.parametrize(("changes", "message"), [
    ({"draft_model": None}, "requires --draft-model"),
    ({"spec_type": None}, "requires --spec-type"),
    ({"max_k": 0}, "positive --max-k"),
    ({"k_set": "1,2"}, "must include 0"),
    ({"k_set": "0"}, "positive --k-set width"),
    ({"k_set": "0,4"}, "positive --k-set width"),
    ({"k": 1}, "adaptive mode uses --k-set"),
])
def test_adaptive_mode_requires_valid_draft_and_zero_in_k_set(
        persistent_dir, changes, message):
    engine, model, draft = caller_files(persistent_dir)
    values = dict(
        engine=engine, model=model, prompt="hello", n_predict=8, k=0,
        enable_drafting=False, draft_model=draft, spec_type="draft-mtp",
        max_k=3, mode="adaptive", k_set="0,1,2", result=None,
        ctx_size=None, threads=None, n_gpu_layers=None, yes=False)
    values.update(changes)
    with pytest.raises(ValueError, match=message):
        spec_run_cli.build_command(SimpleNamespace(**values))


def test_expert_menu_adaptive_mode_is_explicit_and_runs_after_yes(
        persistent_dir, monkeypatch):
    engine, model, draft = caller_files(persistent_dir)
    calls = []

    def run(argv, check):
        calls.append((argv, check))
        with open(argv[argv.index("--saint-out") + 1], "x",
                  encoding="utf-8") as file:
            json.dump({"k_hist": {"0": 2}, "switch_events": []}, file)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(spec_run_cli.subprocess, "run", run)
    sensor = oslayer.detect(
        platform_system="Linux", machine="x86_64", env={},
        which=lambda _name: None, read_text=lambda _path: None)
    values = "\n".join((
        engine, model, "hello", "8", "yes", draft, "draft-mtp", "7", "",
        "yes",
    )) + "\n"
    out = io.StringIO()
    ui = cli_ui.CliUi(
        stdin=io.StringIO(values), stdout=out, stderr=io.StringIO(),
        deps=cli_ui.CliUiDeps(os_sensor=sensor), is_tty=lambda: True)
    ui.show_spec_run()
    assert len(calls) == 1
    argv, check = calls[0]
    assert check is False
    assert argv[argv.index("--saint-mode") + 1] == "adaptive"
    assert argv[argv.index("--saint-k-set") + 1] == "0,1,2,3,4,5,7"
    assert "Observed draft-width counts: K=0: 2" in out.getvalue()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
