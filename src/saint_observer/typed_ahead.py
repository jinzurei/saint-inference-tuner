"""Clearing input typed before the approval prompt is drawn, on each platform.

Linux and macOS use the terminal driver. Input typed at a terminal queues in the kernel for that
terminal, and termios.tcflush(fd, TCIFLUSH) on the handle Saint reads the answer from drops it.
apply.Tty.ask uses that call on /dev/tty on Linux (through apply.flush_pending_input), and the
portable console uses the same call here for macOS, so those two behave the same way.

Windows has no terminal flush on a file handle. The queue behind the opened CONIN$ handle (the
console input buffer) holds typed key presses together with mouse, focus and window size events,
and the C runtime key poll (msvcrt.kbhit) watches the handle behind stdin, which is not the
handle the answer is read from. Saint therefore removes key events from the opened handle itself
with PeekConsoleInputW and ReadConsoleInputW, one record at a time from the front, stopping at the
first record that is not a key event, so a mouse, focus or window size event is never removed.
When that path is unavailable Saint falls back to the C runtime key poll, which can only see the
handle behind stdin.

Honest limit: on Windows this is best effort. Saint can remove the key events it can see at the
front of that one buffer; it cannot show that nothing is left, and it never calls the queue empty.
FlushConsoleInputBuffer is deliberately not used, because it would discard mouse, focus and
window size events as well. The tests exercise this with simulated consoles only: no real Windows
or macOS machine is used, and no test claims one was.

Only the exact answer y approves, and the answer is still read only after the prompt is drawn.
"""
from collections import namedtuple

KEY_EVENT = 0x0000
MOUSE_EVENT = 0x0002
WINDOW_BUFFER_SIZE_EVENT = 0x0004
MENU_EVENT = 0x0008
FOCUS_EVENT = 0x0010

CLEARED = "cleared"
PARTIAL = "partial"
UNAVAILABLE = "unavailable"
FAILED = "failed"

METHOD_TERM = "termios-tcflush"
METHOD_WIN32 = "win32-key-drain"
METHOD_CRT = "crt-key-poll"
METHOD_NONE = "none"

WINDOWS = "windows"
LINUX = "linux"
MACOS = "macos"

# One pass looks at this many records of the console input buffer, and the drain never removes
# more than MAX_DROPS records in one prompt, so a stuck queue cannot spin forever. The window is
# wide enough that a buffer Saint cannot see all of is a case it reports rather than guesses at.
PEEK_WINDOW = 512
MAX_DROPS = 4096

Result = namedtuple("Result", ["platform", "method", "state", "note"])

WINDOWS_TAIL = (" Clearing typed-ahead input on Windows is best effort; Saint does not claim the "
                "buffer is empty.")

CLEARED_DETAIL = ("the key presses queued in the console input buffer Saint opened were removed "
                  "before this prompt.")
BLOCKED_DETAIL = ("a mouse, focus or window size event sits in front of more typed input, so some "
                  "input typed before this prompt may still be read.")
DRAIN_FAILED_DETAIL = ("the console key drain failed on the handle Saint opened, so input typed "
                       "before this prompt may still be read.")
NONE_DETAIL = ("neither the console key drain nor the C runtime key poll is available here, so "
               "input typed before this prompt may still be read.")
CRT_ONLY_DETAIL = ("only the C runtime key poll could run here, and it watches the handle behind "
                   "stdin rather than the console handle this prompt is read from, so input typed "
                   "before this prompt may still be read.")
CRT_FAILED_DETAIL = ("the console key drain is unavailable and the C runtime key poll failed, so "
                     "input typed before this prompt may still be read.")
DRAIN_THEN_CRT_DETAIL = ("the console key drain failed, so only the C runtime key poll could run; "
                         "it watches the handle behind stdin rather than the console handle this "
                         "prompt is read from, so input typed before this prompt may still be read.")
DRAIN_AND_CRT_FAILED_DETAIL = ("the console key drain and the C runtime key poll both failed, so "
                               "input typed before this prompt may still be read.")


def _detected(platform):
    """Plain language name of the OS this run detected, or None when it is not one of the three."""
    return {LINUX: "Linux", MACOS: "macOS", WINDOWS: "Windows"}.get(platform)


def _windows_note(detail):
    return "Saint detected Windows: " + detail + WINDOWS_TAIL


def _terminal_note(platform, detail):
    return "Saint detected %s: %s" % (_detected(platform), detail)


def unknown_note():
    """What Saint says when the OS is not one of the three: support could not be confirmed, and
    nothing about the feature is recommended."""
    return ("Saint could not confirm support for clearing typed-ahead input on this machine, so "
            "input typed before the prompt may still be read.")


def clear(platform, inp, console=None, tcflush=None, poll=None):
    """Discard input typed before the prompt is drawn. Returns a Result(platform, method, state, note).

    platform: "linux", "macos", "windows", or anything else (an OS Saint could not confirm).
    inp: the file object the answer will be read from.
    console: a Windows console input object; tests inject a simulated one, and the real one is
    built from the opened handle when it is None.
    tcflush: (fd) callable for the terminal flush; defaults to termios.tcflush with TCIFLUSH.
    poll: (inp) callable for the C runtime key poll fallback; defaults to msvcrt.kbhit/getwch.
    """
    if platform in (LINUX, MACOS):
        return _clear_terminal(platform, inp, tcflush)
    if platform == WINDOWS:
        return _clear_windows(inp, console, poll)
    return Result(platform, METHOD_NONE, UNAVAILABLE, unknown_note())


def _termios_flush(fd):
    import termios
    termios.tcflush(fd, termios.TCIFLUSH)


def _clear_terminal(platform, inp, tcflush):
    """The Linux and macOS path: one tcflush on the handle the answer is read from."""
    flush = tcflush if tcflush is not None else _termios_flush
    try:
        flush(inp.fileno())
    except ImportError:
        return Result(platform, METHOD_NONE, UNAVAILABLE,
                      _terminal_note(platform, "termios is missing here, so queued input cannot be "
                                                "discarded and input typed before this prompt may "
                                                "still be read."))
    except Exception:                       # termios.error is not an OSError
        return Result(platform, METHOD_TERM, FAILED,
                      _terminal_note(platform, "the terminal flush failed on the handle Saint reads "
                                               "the answer from, so input typed before this prompt "
                                               "may still be read."))
    return Result(platform, METHOD_TERM, CLEARED, "")


def drain_keys(console, limit=MAX_DROPS):
    """Remove the leading run of key events from a console input buffer.

    Returns False when nothing typed ahead can be left in the buffer Saint can see, True when key
    events may still be read as the answer (they sit behind an event that is not a key, or behind
    the peek window). Never removes a record that is not a key event, and raises when the buffer
    cannot be read at all.
    """
    dropped = 0
    while dropped < limit:
        kinds = console.types()
        if not kinds or kinds[0] != KEY_EVENT:
            break
        if not console.drop():
            break
        dropped += 1
    rest = console.types()
    if any(kind == KEY_EVENT for kind in rest):
        return True
    return len(rest) >= console.window       # records exist beyond the window Saint looks at


def _clear_windows(inp, console, poll):
    if console is None:
        console = _open_console_input(inp)
    drain_failed = False
    if console is not None:
        try:
            blocked = drain_keys(console)
        except Exception:
            blocked = None
        if blocked is False:
            return Result(WINDOWS, METHOD_WIN32, CLEARED, _windows_note(CLEARED_DETAIL))
        if blocked is True:
            return Result(WINDOWS, METHOD_WIN32, PARTIAL, _windows_note(BLOCKED_DETAIL))
        drain_failed = True
    fn = poll if poll is not None else _crt_poll
    try:
        fn(inp)
    except ImportError:
        if drain_failed:
            return Result(WINDOWS, METHOD_WIN32, FAILED, _windows_note(DRAIN_FAILED_DETAIL))
        return Result(WINDOWS, METHOD_NONE, UNAVAILABLE, _windows_note(NONE_DETAIL))
    except Exception:
        detail = DRAIN_AND_CRT_FAILED_DETAIL if drain_failed else CRT_FAILED_DETAIL
        return Result(WINDOWS, METHOD_CRT, FAILED, _windows_note(detail))
    detail = DRAIN_THEN_CRT_DETAIL if drain_failed else CRT_ONLY_DETAIL
    return Result(WINDOWS, METHOD_CRT, PARTIAL, _windows_note(detail))


def _open_console_input(inp):
    """The console input buffer behind the handle Saint opens, or None when it cannot be built."""
    try:
        import ctypes
        import msvcrt
        handle = msvcrt.get_osfhandle(inp.fileno())
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        return Win32ConsoleInput(handle, kernel32, ctypes)
    except (ImportError, OSError, AttributeError, ValueError, OverflowError):
        return None


class Win32ConsoleInput:
    """The console input buffer behind one opened handle, through PeekConsoleInputW and
    ReadConsoleInputW. Only the event type of each record is read; the rest of the record is left
    untouched. Built only on Windows, and never run by the tests on a real machine: the tests use
    a simulated buffer with the same three calls (window, types, drop)."""

    window = PEEK_WINDOW

    def __init__(self, handle, kernel32, ct):
        if handle < 0:
            handle += 1 << (ct.sizeof(ct.c_void_p) * 8)
        self._handle = ct.c_void_p(handle)
        record = self._input_record(ct)
        self._buffer = (record * self.window)()
        self._count = ct.c_ulong(0)
        for fn in (kernel32.PeekConsoleInputW, kernel32.ReadConsoleInputW):
            fn.argtypes = [ct.c_void_p, ct.POINTER(record), ct.c_ulong, ct.POINTER(ct.c_ulong)]
            fn.restype = ct.c_int
        self._peek = kernel32.PeekConsoleInputW
        self._read = kernel32.ReadConsoleInputW

    @staticmethod
    def _input_record(ct):
        # WORD EventType, 2 bytes of padding, then a 16 byte union (key, mouse, menu, focus and
        # window size records): 20 bytes in total, which is the stride of a real INPUT_RECORD.
        class INPUT_RECORD(ct.Structure):
            _fields_ = [("EventType", ct.c_ushort),
                        ("_pad", ct.c_ushort),
                        ("data", ct.c_byte * 16)]

        return INPUT_RECORD

    def types(self):
        """Event types at the front of the buffer, up to window of them, without removing any."""
        if not self._peek(self._handle, self._buffer, self.window, self._count):
            raise OSError(22, "PeekConsoleInputW failed on the console handle Saint opened")
        return [self._buffer[i].EventType for i in range(self._count.value)]

    def drop(self):
        """Remove the record at the front of the buffer. False when it could not be removed."""
        if not self._read(self._handle, self._buffer, 1, self._count):
            return False
        return self._count.value == 1


def _poll_keys(kbhit, getwch, limit=MAX_DROPS):
    """Consume keystrokes the C runtime reports, bounded so a stuck queue cannot spin forever."""
    dropped = 0
    while dropped < limit:
        if not kbhit():
            break
        getwch()
        dropped += 1
    return dropped


def _crt_poll(inp):
    """The Windows fallback: poll the C runtime, which watches the handle behind stdin rather than
    the console handle Saint reads the answer from, so it can only ever be best effort."""
    import msvcrt
    _poll_keys(msvcrt.kbhit, msvcrt.getwch)
