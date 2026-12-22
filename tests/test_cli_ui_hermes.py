"""Tests for the Hermes-style terminal layout in saint_observer.cli_ui.

Frames and banners appear in TTY color mode, are plain text when
NO_COLOR is set or the stream is not a terminal or TERM is "dumb", and
never carry scripture, prayer or religious text; no em or en dashes.
A non-UTF stream falls back to ASCII borders.
"""
import io
import os
import sys

import pytest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import cli_ui


class FakeTTY(io.StringIO):
    encoding = "utf-8"

    def isatty(self):
        return True

    def flush(self):
        pass


class Latin1TTY(io.StringIO):
    encoding = "latin-1"

    def isatty(self):
        return True

    def flush(self):
        pass


def color_mode(monkeypatch, stream):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    return stream


def plain_mode(monkeypatch, stream):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("TERM", "xterm-256color")
    return stream


def dumb_mode(monkeypatch, stream):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "dumb")
    return stream


def test_frame_has_double_line_box_and_ornaments(monkeypatch):
    out = color_mode(monkeypatch, FakeTTY())
    ui = cli_ui.CliUi(stdin=io.StringIO(""), stdout=out, is_tty=lambda: True)
    ui.simple_menu()
    text = out.getvalue()
    assert "╔" in text and "╗" in text and "╚" in text and "╝" in text
    assert "◆" in text and "║" in text
    assert "\033[" in text  # gold/amber color codes present
    assert "1. Open expert settings" in text
    assert "4. Quit" in text


def test_expert_panel_frames_all_lines(monkeypatch):
    out = color_mode(monkeypatch, FakeTTY())
    ui = cli_ui.CliUi(stdin=io.StringIO(""), stdout=out, is_tty=lambda: True)
    ui.expert_menu()
    text = out.getvalue()
    assert "Expert settings" in text
    assert "╔" in text and "╝" in text
    assert "\033[" in text


def test_header_banner_in_tty_color_mode(monkeypatch):
    out = color_mode(monkeypatch, FakeTTY())
    ui = cli_ui.CliUi(stdin=io.StringIO(""), stdout=out, is_tty=lambda: True)
    for line in cli_ui._hermes_header("SAINT", "The Ascend Update", out):
        ui.write(line)
    text = out.getvalue()
    assert "SAINT" in text
    assert "The Ascend Update" in text
    assert "╔" in text
    assert "\033[" in text


def test_no_ansi_escapes_when_no_color_set(monkeypatch):
    out = plain_mode(monkeypatch, FakeTTY())
    ui = cli_ui.CliUi(stdin=io.StringIO(""), stdout=out, is_tty=lambda: True)
    ui.simple_menu()
    text = out.getvalue()
    assert "\033[" not in text
    assert "1. Open expert settings" in text
    # Plain ASCII fallback for non-Unicode streams: terminator borders are ASCII.
    # (Unicode borders may still be drawn; the point is no color escapes.)
    assert "◆" in text or "*" in text


def test_no_ansi_escapes_when_term_dumb(monkeypatch):
    out = dumb_mode(monkeypatch, FakeTTY())
    ui = cli_ui.CliUi(stdin=io.StringIO(""), stdout=out, is_tty=lambda: True)
    ui.simple_menu()
    ui.expert_menu()
    text = out.getvalue()
    assert "\033[" not in text


def test_non_tty_plain(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    out = io.StringIO()
    ui = cli_ui.CliUi(stdin=io.StringIO(""), stdout=out, is_tty=lambda: False)
    ui.simple_menu()
    text = out.getvalue()
    assert "╔" not in text
    assert "\033[" not in text
    assert "1. Open expert settings" in text
    assert "4. Quit" in text


def test_ascii_fallback_when_encoding_not_utf8(monkeypatch):
    out = color_mode(monkeypatch, Latin1TTY())
    ui = cli_ui.CliUi(stdin=io.StringIO(""), stdout=out, is_tty=lambda: True)
    ui.simple_menu()
    text = out.getvalue()
    assert "╔" not in text
    assert "+" in text and "|" in text and "*" in text


def test_frames_have_no_religious_text_or_dashes(monkeypatch):
    out = color_mode(monkeypatch, FakeTTY())
    ui = cli_ui.CliUi(stdin=io.StringIO(""), stdout=out, is_tty=lambda: True)
    ui.simple_menu()
    ui.expert_menu()
    for line in cli_ui._hermes_header("SAINT", "The Ascend Update", out):
        ui.write(line)
    text = out.getvalue()
    for word in ("psalm", "hymn", "prayer", "scripture", "bible", "gospel",
                 "church", "cross", "liturgy", "blessing"):
        assert word not in text.lower()
    assert "\u2014" not in text
    assert "\u2013" not in text


def test_narrow_terminal_does_not_truncate_content(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setattr(cli_ui.shutil, "get_terminal_size", lambda *args, **kwargs: (40, 40))
    out = FakeTTY()
    ui = cli_ui.CliUi(stdin=io.StringIO(""), stdout=out, is_tty=lambda: True)
    ui.simple_menu()
    text = out.getvalue()
    assert "1. Open expert settings" in text
    assert "4. Quit" in text
