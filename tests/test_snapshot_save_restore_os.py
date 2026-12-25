"""Per-feature OS explanations in the printed result of snapshot save and
snapshot restore, on simulated Linux, Windows, macOS and unknown platforms.

snapshot speedup and snapshot verify already print OS notes; these tests pin
the same style of explanation into save and restore: which OS was detected,
how Linux, Windows and macOS differ for saving or restoring a slot snapshot,
and why it may not work. The server response is injected through a patched
urlopen and through the post callable, so no test contacts a server. All
existing server JSON fields are kept; os and os_notes keys are added. Every
temporary folder goes under the per-run test root in $TMPDIR and nothing is
deleted.
"""
import contextlib
import io
import json
import os
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_tmproot  # noqa: F401,E402  sets TMPDIR to the per-run test root
from saint_observer import cli, oslayer, prefix_snapshot as ps  # noqa: E402

UNKNOWN_PHRASE = ("Saint could not confirm support on this machine, so it will "
                  "not recommend this.")
SIMULATED_NOTE = ("Runnable macOS and Windows commands are built and unit-tested; "
                  "live Mac/Windows GPU benchmarks are post-release.")

EXPECTED_PHRASE = {
    "linux": "Saint detected Linux.",
    "windows": "Saint detected Windows.",
    "macos": "Saint detected macOS on Apple Silicon.",
    "unknown": UNKNOWN_PHRASE,
}

OS_WORDS = ("Linux", "Windows", "macOS")


def simulate(name, arch=None, wsl=False):
    plat = {"linux": "Linux", "windows": "Windows", "macos": "Darwin",
            "unknown": "Haiku"}[name]
    if arch is None:
        arch = "arm64" if name == "macos" else "x86_64"
    version = "Linux version 6.6.0-microsoft (WSL)" if wsl else None
    return oslayer.detect(
        platform_system=plat, machine=arch, env={},
        which=lambda tool: None,
        read_text=lambda p: version if p == "/proc/version" else None)


SENSORS = {
    "linux": simulate("linux"),
    "windows": simulate("windows"),
    "macos": simulate("macos"),
    "unknown": simulate("unknown"),
}


class FakeResp:
    """Minimal context manager standing in for an urllib response."""

    def __init__(self, payload):
        self._payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self._payload


class ModuleExplanationTests(unittest.TestCase):
    """save_os_explanation and restore_os_explanation per simulated OS."""

    def test_save_every_simulated_os(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                text = ps.save_os_explanation(sensor)
                self.assertTrue(text.startswith("OS notes: "))
                self.assertIn(EXPECTED_PHRASE[name], text)
                if name == "unknown":
                    self.assertEqual(text, "OS notes: " + UNKNOWN_PHRASE)
                    self.assertNotIn("Saint detected", text)
                else:
                    for word in OS_WORDS:
                        self.assertIn(word, text)
                    self.assertIn(SIMULATED_NOTE, text)
                    self.assertIn("save", text.lower())

    def test_restore_every_simulated_os(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                text = ps.restore_os_explanation(sensor)
                self.assertTrue(text.startswith("OS notes: "))
                self.assertIn(EXPECTED_PHRASE[name], text)
                if name == "unknown":
                    self.assertEqual(text, "OS notes: " + UNKNOWN_PHRASE)
                    self.assertNotIn("Saint detected", text)
                else:
                    for word in OS_WORDS:
                        self.assertIn(word, text)
                    self.assertIn(SIMULATED_NOTE, text)
                    self.assertIn("restore", text.lower())

    def test_save_and_restore_differ(self):
        sensor = SENSORS["linux"]
        self.assertNotEqual(ps.save_os_explanation(sensor),
                            ps.restore_os_explanation(sensor))
        self.assertIn("write", ps.save_os_explanation(sensor))
        self.assertIn("load", ps.restore_os_explanation(sensor))

    def test_wsl_and_intel_mac_detection_phrases(self):
        self.assertIn("Saint detected Linux under WSL.",
                      ps.save_os_explanation(simulate("linux", wsl=True)))
        self.assertIn("Saint detected macOS on Intel.",
                      ps.restore_os_explanation(simulate("macos", arch="x86_64")))

    def test_garbage_sensor_fails_safe_to_unknown_phrase(self):
        for sensor in ({}, {"os": "unknown"}, "haiku"):
            with self.subTest(sensor=sensor):
                self.assertEqual(ps.save_os_explanation(sensor),
                                 "OS notes: " + UNKNOWN_PHRASE)
                self.assertEqual(ps.restore_os_explanation(sensor),
                                 "OS notes: " + UNKNOWN_PHRASE)

    def test_no_em_or_en_dash_in_explanations(self):
        for sensor in SENSORS.values():
            for text in (ps.save_os_explanation(sensor),
                         ps.restore_os_explanation(sensor)):
                self.assertNotIn("\u2014", text)
                self.assertNotIn("\u2013", text)

    def test_simulated_note_only_when_os_known(self):
        for name, sensor in SENSORS.items():
            with self.subTest(platform=name):
                for text in (ps.save_os_explanation(sensor),
                             ps.restore_os_explanation(sensor)):
                    if name == "unknown":
                        self.assertNotIn(SIMULATED_NOTE, text)
                    else:
                        self.assertIn(SIMULATED_NOTE, text)

    def test_unknown_includes_exact_required_sentence(self):
        for text in (ps.save_os_explanation(SENSORS["unknown"]),
                     ps.restore_os_explanation(SENSORS["unknown"])):
            self.assertIn(UNKNOWN_PHRASE, text)


class SnapshotSaveRestoreCliTests(unittest.TestCase):
    """snapshot save and restore keep the server JSON and add os keys."""

    SERVER_JSON = {"status": "ok", "filename": "long.bin", "n_tokens": 42}

    def run_action(self, action, sensor, server_result=None, failure=None):
        captured = {}

        def fake_urlopen(req, *args, **kwargs):
            captured["url"] = req.full_url
            if failure is not None:
                raise failure
            payload = self.SERVER_JSON if server_result is None else server_result
            return FakeResp(json.dumps(payload).encode("utf-8"))

        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(oslayer, "detect", return_value=sensor), \
                mock.patch.object(ps.urllib.request, "urlopen", fake_urlopen), \
                contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            rc = cli.main(["snapshot", action, "--url", "http://127.0.0.1:18080",
                           "--slot", "0", "--filename", "long.bin"])
        return rc, out.getvalue(), err.getvalue(), captured

    def check_every_simulated_os(self, action):
        for name, sensor in SENSORS.items():
            with self.subTest(action=action, platform=name):
                rc, out, err, captured = self.run_action(action, sensor)
                self.assertEqual(rc, 0, err)
                self.assertIn("slots/0?action=%s" % action, captured["url"])
                result = json.loads(out)
                for key, value in self.SERVER_JSON.items():
                    self.assertEqual(result[key], value)
                self.assertEqual(result["os"], name)
                expl_fn = ps.save_os_explanation if action == "save" \
                    else ps.restore_os_explanation
                if name == "unknown":
                    self.assertEqual(result["os_notes"],
                                     "OS notes: " + UNKNOWN_PHRASE)
                else:
                    self.assertEqual(result["os_notes"], expl_fn(sensor))
                    for word in OS_WORDS:
                        self.assertIn(word, result["os_notes"])
                    self.assertIn(SIMULATED_NOTE, result["os_notes"])

    def test_save_every_simulated_os(self):
        self.check_every_simulated_os("save")

    def test_restore_every_simulated_os(self):
        self.check_every_simulated_os("restore")

    def test_no_em_or_en_dash_in_output(self):
        for sensor in SENSORS.values():
            for action in ("save", "restore"):
                with self.subTest(action=action):
                    _, out, _, _ = self.run_action(action, sensor)
                    self.assertNotIn("\u2014", out)
                    self.assertNotIn("\u2013", out)

    def test_non_dict_server_results_print_separately_from_os_notes(self):
        for action in ("save", "restore"):
            for server_result in ([1, "original"], "original"):
                with self.subTest(action=action, result=server_result):
                    rc, out, err, _ = self.run_action(
                        action, SENSORS["linux"], server_result=server_result)
                    self.assertEqual(rc, 0, err)
                    result_text, notes = out.split("\nOS notes: ", 1)
                    self.assertEqual(json.loads(result_text), server_result)
                    self.assertIn("Saint detected Linux.", "OS notes: " + notes)
                    self.assertIn(SIMULATED_NOTE, notes)

    def test_save_restore_errors_include_matching_os_notes(self):
        for action in ("save", "restore"):
            expl_fn = ps.save_os_explanation if action == "save" \
                else ps.restore_os_explanation
            for name, sensor in SENSORS.items():
                for error_type in (ValueError, OSError):
                    with self.subTest(action=action, platform=name,
                                      error=error_type.__name__):
                        rc, out, err, _ = self.run_action(
                            action, sensor, failure=error_type("injected failure"))
                        self.assertEqual(rc, 2)
                        self.assertEqual(out, "")
                        self.assertIn("snapshot: injected failure", err)
                        self.assertIn(expl_fn(sensor), err)
                        if name == "unknown":
                            self.assertIn(UNKNOWN_PHRASE, err)
                        else:
                            for word in OS_WORDS:
                                self.assertIn(word, err)
                            self.assertIn(SIMULATED_NOTE, err)


class InjectedServerResponseTests(unittest.TestCase):
    """The module post callable carries the injected response, no server."""

    def test_save_with_injected_post(self):
        def fake_post(url, data, headers):
            self.assertIn("action=save", url)
            return json.dumps({"status": "ok"}).encode("utf-8")

        result = ps.save_snapshot("http://localhost:8080", 1, "a.bin",
                                  post=fake_post)
        self.assertEqual(result, {"status": "ok"})

    def test_restore_with_injected_post(self):
        def fake_post(url, data, headers):
            self.assertIn("action=restore", url)
            return json.dumps({"status": "restored"}).encode("utf-8")

        result = ps.restore_snapshot("http://localhost:8080", 1, "a.bin",
                                     post=fake_post)
        self.assertEqual(result, {"status": "restored"})


if __name__ == "__main__":
    unittest.main()
