"""Shared Angel / Saint terminal theme for the Phase 22 commands.

A small, restrained helper: one halo banner line and plain section
headings for the text output of find-models and start. ANSI colour is
used only when the output stream is a real terminal and the NO_COLOR
environment variable is unset; otherwise everything is plain ASCII.

This module changes nothing; it only formats text.

Delete-nothing rule (verbatim): "nothing under the project directories
and nothing derived from measurements is ever deleted, and self-created
scratch is not deleted either. Leave it in place and let /tmp reap itself
on reboot. The rule stays absolute with zero cleanup actions."
"""
import os
import sys

# Halo gold, in the #d4af37 family, as a 256-colour ANSI code.
GOLD = "\033[38;5;178m"
BOLD = "\033[1m"
RESET = "\033[0m"


def use_color(stream=None):
    """True when colour should be drawn: the stream is a terminal and
    NO_COLOR is not set. stream defaults to sys.stdout."""
    if "NO_COLOR" in os.environ:
        return False
    stream = stream if stream is not None else sys.stdout
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError, OSError):
        return False


def _paint(text, code, color):
    return code + text + RESET if color else text


def halo(text, color=None):
    """The halo banner line for a section of Saint output: the text in
    halo gold (on a terminal) between two plain rules."""
    if color is None:
        color = use_color()
    rule = "=" * max(8, len(text) + 10)
    return _paint(rule, GOLD, color) + "\n" + \
        _paint("((( " + text + " )))", GOLD + BOLD, color) + "\n" + \
        _paint(rule, GOLD, color)


def section(title, color=None):
    """A plain section heading line, gold on a terminal, plain otherwise."""
    if color is None:
        color = use_color()
    return _paint("-- " + title + " --", GOLD, color)


def lay_lines(lay, indent="  "):
    """The four lay-terms lines of a lay dict (what, pros, cons, who)."""
    return [indent + "what: " + lay["what"],
            indent + "pros: " + lay["pros"],
            indent + "cons: " + lay["cons"],
            indent + "who: " + lay["who"]]
