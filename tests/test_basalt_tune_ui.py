"""Tests for the Basalt knob controls in the web UI (t867u): the GET
table, the confirm-gated POST save and reset, validation against the
safe range, and the controls panel in the page. The server runs on
127.0.0.1 port 0 against injected deps; the state directory is a
throwaway folder. Nothing else is written anywhere.
"""
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from unittest import mock

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import basalt_tune as bt
from saint_observer import web_ui


def fake_deps(state_dir):
    deps = dict(web_ui.default_deps())
    deps["basalt_knobs"] = lambda: {
        "knobs": bt.show_rows(state_dir), "advice": bt.ADVICE_ONLY}

    def save(knob, value):
        k = bt.get_knob(knob)
        old = bt.saved_knobs(state_dir).get(k["name"])
        new = None if value is None else bt.validate_value(k, value)
        return bt.save_knob(k["name"], new, old, state_dir=state_dir,
                            via="reset" if new is None else "set")
    deps["basalt_knob_save"] = save
    return deps


class ServerFixture(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="bt-ui-")
        self.server = web_ui.make_server("127.0.0.1", 0,
                                         deps=fake_deps(self.dir))
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       kwargs={"poll_interval": 0.02},
                                       daemon=True)
        self.thread.start()
        self.base = "http://127.0.0.1:%d" % self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)

    def get(self, path):
        try:
            with urllib.request.urlopen(self.base + path, timeout=10) as r:
                return r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8", "replace")

    def post(self, path, body):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        req = urllib.request.Request(self.base + path, data=data,
                                     method="POST")
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8", "replace")


class TestBasaltKnobRoutes(ServerFixture):
    def test_get_lists_every_knob_with_its_fields(self):
        status, body = self.get("/api/basalt-knobs")
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertTrue(data["ok"])
        self.assertEqual(len(data["knobs"]), len(bt.KNOBS))
        row = next(k for k in data["knobs"] if k["name"] == "adapt-swaps")
        for field in ("name", "flag", "current", "current_is_auto",
                      "auto", "engine_default", "safe_range", "label",
                      "explain"):
            self.assertIn(field, row)
        self.assertEqual(row["label"], "changes output")
        self.assertEqual(row["current"], "auto")
        self.assertEqual(row["safe_range"], "0 to 512")

    def test_page_has_the_controls_panel(self):
        status, body = self.get("/")
        self.assertEqual(status, 200)
        self.assertIn("basalt-knobs-card", body)
        self.assertIn("reset to auto", body)
        self.assertIn("/api/basalt-knobs", body)

    def test_post_needs_the_confirm(self):
        status, body = self.post(
            "/api/basalt-knobs",
            json.dumps({"knob": "adapt-swaps", "value": "256"}))
        self.assertEqual(status, 400)
        self.assertIn("confirm", json.loads(body)["error"])
        self.assertEqual(bt.saved_knobs(self.dir), {})

    def test_post_set_saves_and_logs(self):
        status, body = self.post(
            "/api/basalt-knobs",
            json.dumps({"knob": "adapt-swaps", "value": "256",
                        "confirm": True}))
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertTrue(data["ok"])
        self.assertEqual(data["change"]["new_value"], 256)
        self.assertEqual(bt.saved_knobs(self.dir), {"adapt-swaps": 256})

    def test_post_validates_the_safe_range(self):
        status, body = self.post(
            "/api/basalt-knobs",
            json.dumps({"knob": "adapt-swaps", "value": "99999",
                        "confirm": True}))
        self.assertEqual(status, 400)
        self.assertIn("safe range", json.loads(body)["error"])
        self.assertEqual(bt.saved_knobs(self.dir), {})

    def test_post_unknown_knob_refused(self):
        status, body = self.post(
            "/api/basalt-knobs",
            json.dumps({"knob": "turbo", "value": "1", "confirm": True}))
        self.assertEqual(status, 400)
        self.assertIn("unknown Basalt knob", json.loads(body)["error"])

    def test_post_reset_goes_back_to_auto(self):
        bt.save_knob("adapt-swaps", 256, None, state_dir=self.dir)
        status, body = self.post(
            "/api/basalt-knobs",
            json.dumps({"knob": "adapt-swaps", "value": None,
                        "confirm": True}))
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertTrue(data["ok"])
        self.assertIsNone(data["change"]["new_value"])
        self.assertEqual(bt.saved_knobs(self.dir), {"adapt-swaps": None})
        with open(bt.knob_log_path(self.dir), encoding="utf-8") as f:
            events = [json.loads(x) for x in f if x.strip()]
        self.assertEqual([e["event"] for e in events],
                         ["basalt-knob-set", "basalt-knob-reset"])

    def test_missing_knob_field(self):
        status, body = self.post("/api/basalt-knobs",
                                 json.dumps({"confirm": True}))
        self.assertEqual(status, 400)

    def test_get_on_the_save_route_is_not_confused(self):
        status, body = self.get("/api/basalt-knobs")
        self.assertEqual(status, 200)   # GET is the table, not a save


if __name__ == "__main__":
    unittest.main()
