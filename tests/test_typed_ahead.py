"""Typed-ahead clearing before the approval prompt, on simulated Linux, macOS and Windows consoles.

Linux and macOS discard what the terminal driver has queued, through termios.tcflush on the handle
the answer is read from. Windows has no terminal flush on a file handle, so Saint removes the key
events at the front of the console input buffer behind the opened CONIN$ handle and says in plain
language that this is best effort; when that cannot run it falls back to the C runtime key poll and
reports that too. Every platform here is simulated with injected flushes and a simulated console
buffer: no real Windows or macOS machine is used, and no test claims one was. Nothing is deleted;
temp folders are made with tempfile.mkdtemp, kept, and recorded in scratch-tmp-dirs.log.
"""
import inspect
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

from saint_observer import apply_portable, oslayer, typed_ahead as ta

TMP_LOG = os.path.join(ROOT, "docs", "notes", "scratch", "scratch-tmp-dirs.log")
KEY, MOUSE, FOCUS = ta.KEY_EVENT, ta.MOUSE_EVENT, ta.FOCUS_EVENT
WINDOW_SIZE, MENU = ta.WINDOW_BUFFER_SIZE_EVENT, ta.MENU_EVENT


def keep_dir(prefix):
    """A fresh temp folder under $TMPDIR, kept for good and recorded in the worktree log."""
    path = tempfile.mkdtemp(prefix=prefix)
    with open(TMP_LOG, "a", encoding="utf-8") as f:
        f.write(path + "\n")
    return path


class Handle:
    """Stands in for the file object the answer is read from."""
    def __init__(self, fd=11):
        self._fd = fd

    def fileno(self):
        return self._fd


class SimulatedConsole:
    """A console input buffer Saint can peek at and drop records from, like the Windows one."""
    def __init__(self, events, window=ta.PEEK_WINDOW, unreadable=False):
        self.events = list(events)
        self.window = window
        self.unreadable = unreadable

    def types(self):
        if self.unreadable:
            raise OSError(22, "simulated PeekConsoleInputW failure")
        return list(self.events[:self.window])

    def drop(self):
        if self.unreadable or not self.events:
            return False
        self.events.pop(0)
        return True


class SimulatedTermiosError(Exception):
    """termios.error is not an OSError, so the flush path has to catch it by name."""


class TerminalClearingTests(unittest.TestCase):
    def test_linux_and_macos_flush_the_handle_the_answer_is_read_from(self):
        for platform in ("linux", "macos"):
            calls = []
            result = ta.clear(platform, Handle(17), tcflush=lambda fd: calls.append(fd))
            with self.subTest(platform=platform):
                self.assertEqual(calls, [17])
                self.assertEqual((result.state, result.method), (ta.CLEARED, ta.METHOD_TERM))
                self.assertEqual(result.note, "")

    def test_a_flush_failure_names_the_detected_os_and_does_not_claim_it_worked(self):
        def boom(fd):
            raise SimulatedTermiosError(25, "simulated")
        for platform, name in (("linux", "Linux"), ("macos", "macOS")):
            result = ta.clear(platform, Handle(), tcflush=boom)
            with self.subTest(platform=platform):
                self.assertEqual(result.state, ta.FAILED)
                self.assertEqual(result.method, ta.METHOD_TERM)
                self.assertIn("Saint detected %s:" % name, result.note)
                self.assertIn("may still be read", result.note)
                self.assertNotIn("\u2014", result.note)
                self.assertNotIn("\u2013", result.note)

    def test_a_missing_termios_is_reported_as_unavailable(self):
        def missing(fd):
            raise ImportError("no termios on this machine")
        result = ta.clear("macos", Handle(), tcflush=missing)
        self.assertEqual(result.state, ta.UNAVAILABLE)
        self.assertIn("termios is missing", result.note)
        self.assertIn("Saint detected macOS:", result.note)

    def test_the_flush_runs_before_the_prompt_is_drawn_and_the_read_is_last(self):
        src = inspect.getsource(apply_portable.Console.ask)
        self.assertLess(src.index("_flush_typed_ahead"), src.index("out.write(text)"))
        self.assertLess(src.index("out.write(text)"), src.index("readline()"))

    def test_an_os_saint_could_not_confirm_says_so_and_recommends_nothing(self):
        result = ta.clear("plan9", Handle())
        self.assertEqual(result.state, ta.UNAVAILABLE)
        self.assertIn(oslayer.UNKNOWN_PHRASE, result.note)
        self.assertNotIn("recommend typed-ahead", result.note.lower())
        self.assertNotIn("propose", result.note)


class WindowsDrainTests(unittest.TestCase):
    def clear(self, events, **kw):
        console = SimulatedConsole(events, **kw)
        return ta.clear("windows", Handle(), console=console), console

    def test_queued_key_presses_are_removed_before_the_prompt_is_drawn(self):
        result, console = self.clear([KEY, KEY, KEY])
        self.assertEqual((result.state, result.method), (ta.CLEARED, ta.METHOD_WIN32))
        self.assertEqual(console.events, [])

    def test_the_windows_note_names_the_detected_os_and_never_claims_reliability(self):
        for events in ([KEY, KEY], [MOUSE], []):
            with self.subTest(events=events):
                result, _console = self.clear(events)
                self.assertIn("Saint detected Windows:", result.note)
                self.assertIn("best effort", result.note)
                self.assertIn("does not claim the buffer is empty", result.note)
                self.assertNotIn("reliable", result.note)
                self.assertNotIn("guaranteed", result.note)
                self.assertNotIn("\u2014", result.note)
                self.assertNotIn("\u2013", result.note)

    def test_a_mouse_event_stops_the_drain_and_is_itself_kept(self):
        result, console = self.clear([KEY, KEY, MOUSE, KEY])
        self.assertEqual(result.state, ta.PARTIAL)
        self.assertEqual(console.events, [MOUSE, KEY])
        self.assertIn("may still be read", result.note)

    def test_focus_and_window_size_events_are_never_removed(self):
        result, console = self.clear([FOCUS, WINDOW_SIZE, MENU, MOUSE])
        self.assertEqual(result.state, ta.CLEARED)
        self.assertEqual(console.events, [FOCUS, WINDOW_SIZE, MENU, MOUSE])

    def test_a_buffer_whose_tail_cannot_be_seen_is_reported_partial_not_guessed(self):
        result, console = self.clear([MOUSE] * 4, window=4)
        self.assertEqual(result.state, ta.PARTIAL)
        self.assertEqual(len(console.events), 4)
        result, console = self.clear([MOUSE], window=4)
        self.assertEqual(result.state, ta.CLEARED)
        self.assertEqual(console.events, [MOUSE])

    def test_a_buffer_that_cannot_be_read_is_reported_failed(self):
        result, console = self.clear([KEY], unreadable=True)
        self.assertEqual(result.state, ta.FAILED)
        self.assertEqual(result.method, ta.METHOD_WIN32)
        self.assertIn("Saint detected Windows:", result.note)
        self.assertIn("best effort", result.note)
        self.assertEqual(console.events, [KEY])            # nothing was touched

    def test_the_crt_poll_runs_when_the_win32_drain_cannot_be_built(self):
        polled = []
        result = ta.clear("windows", Handle(), console=None,
                          poll=lambda inp: polled.append(inp.fileno()))
        self.assertEqual((result.state, result.method), (ta.PARTIAL, ta.METHOD_CRT))
        self.assertEqual(polled, [11])
        self.assertIn("handle behind stdin", result.note)
        self.assertIn("best effort", result.note)

    def test_no_mechanism_at_all_is_reported_as_unavailable(self):
        def missing(inp):
            raise ImportError("no msvcrt")
        result = ta.clear("windows", Handle(), console=None, poll=missing)
        self.assertEqual((result.state, result.method), (ta.UNAVAILABLE, ta.METHOD_NONE))
        self.assertIn("neither the console key drain nor the C runtime key poll", result.note)

    def test_the_crt_poll_failing_after_a_failed_drain_says_both_failed(self):
        def boom(inp):
            raise OSError("simulated")
        result = ta.clear("windows", Handle(), console=SimulatedConsole([], unreadable=True),
                          poll=boom)
        self.assertEqual(result.state, ta.FAILED)
        self.assertIn("both failed", result.note)

    def test_the_crt_poll_is_bounded(self):
        calls = {"n": 0}

        def kbhit():
            calls["n"] += 1
            return True

        def getwch():
            return "y"

        self.assertEqual(ta._poll_keys(kbhit, getwch, limit=50), 50)
        self.assertEqual(calls["n"], 50)

    def test_the_drain_is_bounded_too(self):
        console = SimulatedConsole([KEY] * 9000, window=8)
        self.assertTrue(ta.drain_keys(console, limit=10))
        self.assertEqual(len(console.events), 8990)


class ConsolePromptTests(unittest.TestCase):
    """The portable console draws the note above the prompt and still reads the answer after it."""
    NOTE = ("Saint detected Windows: a mouse, focus or window size event sits in front of more typed "
            "input, so some input typed before this prompt may still be read. Clearing typed-ahead "
            "input on Windows is best effort; Saint does not claim the buffer is empty.")

    def setUp(self):
        self.tmp = keep_dir("saint-typed-ahead-")
        self.inp_path = os.path.join(self.tmp, "console-in.txt")
        self.out_path = os.path.join(self.tmp, "console-out.txt")
        with open(self.inp_path, "w", encoding="utf-8") as f:
            f.write("y\n")
        with open(self.out_path, "w", encoding="utf-8") as f:
            f.write("")
        patcher = mock.patch.dict(apply_portable.CONSOLE_PATHS,
                                 {"windows": (self.inp_path, self.out_path),
                                  "macos": (self.inp_path, self.out_path)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def prompt_text(self):
        with open(self.out_path, encoding="utf-8") as f:
            return f.read()

    def test_the_note_is_drawn_above_the_prompt_and_the_answer_is_still_read(self):
        result = ta.Result("windows", ta.METHOD_WIN32, ta.PARTIAL, self.NOTE)
        with mock.patch.object(apply_portable.typed_ahead, "clear", lambda platform, inp: result):
            console = apply_portable.Console("windows")
            answer = console.ask("Apply? [y/N] ")
        self.assertEqual(answer, "y\n")
        prompt = self.prompt_text()
        self.assertTrue(prompt.startswith(self.NOTE))
        self.assertTrue(prompt.endswith("Apply? [y/N] "))
        self.assertEqual(console.last_clear.state, ta.PARTIAL)

    def test_no_note_is_drawn_when_clearing_succeeded(self):
        result = ta.Result("macos", ta.METHOD_TERM, ta.CLEARED, "")
        with mock.patch.object(apply_portable.typed_ahead, "clear", lambda platform, inp: result):
            console = apply_portable.Console("macos")
            answer = console.ask("Apply? [y/N] ")
        self.assertEqual(answer, "y\n")
        self.assertEqual(self.prompt_text(), "Apply? [y/N] ")
        self.assertEqual(console.last_clear.note, "")

    def test_a_console_that_is_not_a_terminal_reports_the_real_flush_failure(self):
        # Regular files stand in for /dev/tty: the flush cannot work there, and the failure is
        # reported above the prompt instead of being swallowed (simulated platform).
        console = apply_portable.Console("macos")
        answer = console.ask("Apply? [y/N] ")
        self.assertEqual(answer, "y\n")
        prompt = self.prompt_text()
        self.assertTrue(prompt.startswith("Saint detected macOS:"), prompt)
        self.assertIn("Apply? [y/N] ", prompt)
        self.assertEqual(console.last_clear.state, ta.FAILED)

    def test_simulated_windows_without_a_console_drain_says_so_above_the_prompt(self):
        # On this machine there is no console input buffer to drain, so the note is drawn and the
        # result never claims the queue was cleared (simulated platform).
        console = apply_portable.Console("windows")
        answer = console.ask("Apply? [y/N] ")
        self.assertEqual(answer, "y\n")
        prompt = self.prompt_text()
        self.assertIn("Saint detected Windows:", prompt)
        self.assertIn("best effort", prompt)
        self.assertIn("Apply? [y/N] ", prompt)
        self.assertIn(console.last_clear.state, (ta.UNAVAILABLE, ta.PARTIAL, ta.FAILED))
        self.assertNotIn("reliable", prompt)


class OsExplanationTests(unittest.TestCase):
    """The per-feature explanation names the detected OS, gives Linux, Windows and macOS, and says
    why it may not work or may only warn here."""
    @staticmethod
    def sensor(system, machine="x86_64"):
        return oslayer.detect(platform_system=system, machine=machine, env={},
                              which=lambda n: None, run=lambda a: (1, ""),
                              read_text=lambda p: None)

    def notes(self, system, machine="x86_64"):
        sensor = self.sensor(system, machine)
        return "\n".join(oslayer.engine_notes(sensor, ("typed_ahead_clear",)))

    def test_linux_says_the_terminal_driver_discards_it(self):
        text = self.notes("Linux")
        self.assertIn("OS notes (Saint detected: Linux)", text)
        self.assertIn("Saint detected Linux.", text)
        self.assertIn("terminal driver", text)
        self.assertIn("only the exact answer y", text)
        self.assertIn("available", text)

    def test_macos_says_it_is_the_same_call_and_not_run_on_a_real_mac(self):
        text = self.notes("Darwin", "arm64")
        self.assertIn("OS notes (Saint detected: macOS on Apple Silicon)", text)
        self.assertIn("Saint detected macOS on Apple Silicon.", text)
        self.assertIn("/dev/tty", text)
        self.assertIn("the same terminal driver call as Linux", text)
        self.assertIn("not run this on a real macOS machine", text)

    def test_windows_says_best_effort_and_that_it_is_only_a_warning(self):
        text = self.notes("Windows", "AMD64")
        self.assertIn("OS notes (Saint detected: Windows)", text)
        self.assertIn("Saint detected Windows.", text)
        self.assertIn("no terminal flush on a file handle", text)
        self.assertIn("mouse, focus and window size events are never removed", text)
        self.assertIn("handle behind stdin", text)
        self.assertIn("best effort", text)
        self.assertIn("never claims the console buffer is empty", text)
        self.assertIn("warn only", text)

    def test_an_unknown_os_could_not_confirm_support_and_recommends_nothing(self):
        text = self.notes("Plan9", "x")
        self.assertIn("OS notes (Saint detected: unknown)", text)
        self.assertIn(oslayer.UNKNOWN_PHRASE, text)
        self.assertIn(oslayer.UNKNOWN_PHRASE, ta.unknown_note())
        self.assertIn("will not recommend", text)
        self.assertNotIn("recommend typed-ahead", text.lower())
        self.assertNotIn("propose", text.lower())

    def test_the_report_label_matches_the_explanation(self):
        for system, machine, label in (("Linux", "x86_64", "available"),
                                       ("Darwin", "arm64", "available"),
                                       ("Windows", "AMD64", "warn only"),
                                       ("Plan9", "x", "could not confirm")):
            report = oslayer.render_os_report(self.sensor(system, machine))
            with self.subTest(system=system):
                self.assertIn("typed_ahead_clear: " + label, report)

    def test_no_em_or_en_dashes_in_the_explanation(self):
        for system, machine in (("Linux", "x86_64"), ("Windows", "AMD64"),
                                ("Darwin", "arm64"), ("Plan9", "x")):
            text = self.notes(system, machine)
            self.assertNotIn("\u2014", text, system)
            self.assertNotIn("\u2013", text, system)


if __name__ == "__main__":
    unittest.main()
