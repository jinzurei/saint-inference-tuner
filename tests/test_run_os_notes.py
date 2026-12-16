"""The run command prints per-feature OS notes before polling starts."""
import contextlib
import io
import os
import sys
import unittest
from unittest import mock

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import adapters, observer, oslayer


PLATFORMS = {
    "linux": ("Linux", "linux", "Saint detected Linux."),
    "windows": ("Windows", "win32", "Saint detected Windows."),
    "macos": ("Darwin", "darwin", "Saint detected macOS on Apple Silicon."),
    "unknown": ("Plan9", "plan9", oslayer.UNKNOWN_PHRASE),
}


class RunOsNotesTests(unittest.TestCase):
    def test_run_prints_notes_and_preserves_history_before_polling(self):
        for name, (system, sys_platform, expected) in PLATFORMS.items():
            with self.subTest(platform=name):
                sensor = oslayer.detect(
                    platform_system=system, machine="arm64" if name == "macos" else "x86_64",
                    env={}, which=lambda _: None, read_text=lambda _: None,
                    run=lambda _: None,
                )
                tail = mock.Mock()
                records = []
                out = io.StringIO()
                adapter = adapters.Adapter(log_source="journal")
                args = type("Args", (), {"interval": 0.2, "duration": 0, "gpu": False})()

                def stop_immediately(_sig, handler):
                    handler()

                with mock.patch.object(observer, "ADAPTER", adapter), \
                        mock.patch.object(observer, "set_adapter"), \
                        mock.patch.object(observer, "make_tail",
                                          return_value=(tail, "journal", "qwen4.service")), \
                        mock.patch.object(observer, "emit",
                                          side_effect=lambda record: records.append(record)), \
                        mock.patch.object(observer.signal, "signal",
                                          side_effect=stop_immediately), \
                        mock.patch("saint_observer.oslayer.detect", return_value=sensor), \
                        mock.patch("saint_observer.osport.platform_name",
                                   return_value=sys_platform), \
                        contextlib.redirect_stdout(out):
                    observer.run(args)

                text = out.getvalue()
                self.assertIn(expected, text)
                self.assertEqual(text.count("Linux:"), len(observer.OBSERVER_FEATURE_IDS))
                self.assertEqual(text.count("Windows:"), len(observer.OBSERVER_FEATURE_IDS))
                self.assertEqual(text.count("macOS:"), len(observer.OBSERVER_FEATURE_IDS))
                for fid in observer.OBSERVER_FEATURE_IDS:
                    self.assertIn(oslayer.EXPLAIN[fid]["title"] + ":", text)
                if name == "unknown":
                    self.assertIn("will not recommend", text)
                note_messages = [r["msg"] for r in records
                                 if r.get("type") == "note" and r.get("msg") != "observer start"
                                 and r.get("msg") != "observer stop"]
                self.assertEqual(len(note_messages), 0 if name == "linux" else 1)
                self.assertFalse(tail.poll.called)


if __name__ == "__main__":
    unittest.main()
