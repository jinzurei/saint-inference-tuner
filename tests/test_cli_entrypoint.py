"""Tests for the "saint" console script entrypoint (v0.2.0).

The CLI is invoked through the installed script name: saint, saint-tuner
and saint-observer all map to saint_observer.cli:main. Only "saint" with
no subcommand launches cli-ui by default, and only when both stdin and
stdout are terminals. Non-TTY, -h/--help and saint-tuner/saint-observer/
python -m invocations keep the existing help/exit behavior.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import pytest
import toml_compat as tomllib

from saint_observer import cli


def fake_isatty(monkeypatch, flag, stream_name):
    setattr(getattr(sys, stream_name), "isatty", lambda: flag)
    # use monkeypatch to restore
    monkeypatch.setattr(getattr(sys, stream_name), "isatty", lambda: flag)


def record_main(monkeypatch):
    seen = []
    def fake(argv=None):
        seen.append(list(argv if argv is not None else []))
        return 0
    monkeypatch.setattr(cli, "_main", fake)
    return seen


def test_pyproject_scripts_mapping():
    path = os.path.join(os.path.dirname(SRC), "pyproject.toml")
    with open(path, "rb") as f:
        data = tomllib.load(f)
    scripts = data["project"]["scripts"]
    assert scripts["saint"] == "saint_observer.cli:main"
    assert scripts["saint-tuner"] == "saint_observer.cli:main"
    assert scripts["saint-observer"] == "saint_observer.cli:main"


def test_saint_no_subcommand_tty_launches_cli_ui(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["saint"])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    seen = record_main(monkeypatch)
    rc = cli.main(None)
    assert rc == 0
    assert seen == [["cli-ui"]]


def test_saint_no_subcommand_non_tty_keeps_help(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["saint"])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    seen = record_main(monkeypatch)
    rc = cli.main(None)
    assert rc == 0
    assert seen == [[]]


def test_saint_no_subcommand_non_tty_both_streams(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["saint"])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
    seen = record_main(monkeypatch)
    rc = cli.main(None)
    assert rc == 0
    assert seen == [[]]


def test_saint_with_help_keeps_help(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["saint", "--help"])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    seen = record_main(monkeypatch)
    rc = cli.main(None)
    assert rc == 0
    assert seen == [["--help"]]


def test_saint_with_h_keeps_help(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["saint", "-h"])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    seen = record_main(monkeypatch)
    rc = cli.main(None)
    assert rc == 0
    assert seen == [["-h"]]


def test_saint_tuner_no_subcommand_tty_keeps_help(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["saint-tuner"])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    seen = record_main(monkeypatch)
    rc = cli.main(None)
    assert rc == 0
    assert seen == [[]]


def test_saint_observer_no_subcommand_tty_keeps_help(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["saint-observer"])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    seen = record_main(monkeypatch)
    rc = cli.main(None)
    assert rc == 0
    assert seen == [[]]


def test_python_m_invocation_no_subcommand_keeps_help(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["cli.py"])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    seen = record_main(monkeypatch)
    rc = cli.main(None)
    assert rc == 0
    assert seen == [[]]


def test_explicit_saint_cli_ui_unchanged(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["saint", "cli-ui"])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    seen = record_main(monkeypatch)
    rc = cli.main(None)
    assert rc == 0
    assert seen == [["cli-ui"]]
