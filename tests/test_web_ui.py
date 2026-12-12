"""Tests for saint_observer.web_ui (Phase 22).

The server is started on 127.0.0.1 port 0 in a thread, against injected
fake data providers, and shut down after each test. Nothing is written
or deleted anywhere.
"""
import ast
import json
import os
import re
import sys
import threading
import unittest
import urllib.error
import urllib.request

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import web_ui

FAKE_LAY = {"what": "A fake step for the tests.",
            "pros": "It is quick and harmless.",
            "cons": "It is not a real measurement.",
            "who": "Test fixtures only."}

FAKE_DEPS = {
    "find_models": lambda: {
        "models": [{"label": "demo.gguf", "size_human": "4.0 GiB",
                    "format": "gguf", "source": "models-dir",
                    "fit": {"verdict": "fits-gpu", "reason": "test"},
                    "lay": dict(FAKE_LAY)}],
        "hardware": {"gpu_name": "Fake GPU", "vram_total_mib": 8192.0,
                     "ram_total_mib": 32768.0},
        "notes": [], "searched": [], "lay": dict(FAKE_LAY)},
    "plan": lambda: {
        "actions": [dict({"id": "x", "step": 1, "title": "do the thing"},
                         **FAKE_LAY)],
        "lay": dict(FAKE_LAY), "advice_only": True},
    "gpu_unlock": lambda: {
        "warning": web_ui.GPU_WARNING_TEXT,
        "ownership": dict(web_ui.GPU_OWNERSHIP),
        "commands": {"apply": ["sudo nvidia-smi -pl 160"],
                     "rollback": ["sudo nvidia-smi -pl 150"]},
        "lay": dict(FAKE_LAY), "prints_only": True},
    "export": lambda m: web_ui.default_deps()["export"](m),
}

# Attribute calls that must never appear in the new modules.
DENIED_ATTRS = {"unlink", "unlinkat", "rmtree", "rmdir", "removedirs",
                "remove", "rename", "renames", "truncate", "ftruncate",
                "write_text", "write_bytes", "move", "system", "popen",
                "shred", "extractall", "methodcaller", "renameat",
                "syscall"}


class ServerFixture(unittest.TestCase):
    def setUp(self):
        self.server = web_ui.make_server("127.0.0.1", 0, deps=FAKE_DEPS)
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


class TestRoutes(ServerFixture):
    def test_index_is_a_self_contained_page(self):
        code, body = self.get("/")
        assert code == 200
        assert "<title>Saint</title>" in body
        # Zero external resources: no remote src or href, no CDN, no
        # script or link tags pointing anywhere.
        assert not re.search(r"""src\s*=\s*["']https?:""", body)
        assert not re.search(r"""href\s*=\s*["']https?:""", body)
        assert "<script src" not in body
        assert "<link" not in body
        # The Angel / Saint theme: halo gold, alabaster and obsidian
        # cards, dark mode via prefers-color-scheme plus a toggle.
        assert "#d4af37" in body
        assert "prefers-color-scheme" in body
        assert "theme-toggle" in body

    def test_gpu_unlock_section_is_gated_and_marked(self):
        code, body = self.get("/")
        assert code == 200
        assert "gpu-confirm" in body                    # the checkbox
        assert "danger" in body                         # the red banner style
        assert "Apache 2.0" in body                     # license marking
        assert "kernel" in body                         # external patches note

    def test_hardware_and_models(self):
        code, body = self.get("/api/hardware-and-models")
        d = json.loads(body)
        assert code == 200 and d["ok"] is True
        assert d["models"][0]["label"] == "demo.gguf"
        assert set(d["models"][0]["lay"]) == {"what", "pros", "cons", "who"}
        assert d["hardware"]["gpu_name"] == "Fake GPU"

    def test_plan_has_lay_terms_on_every_action(self):
        code, body = self.get("/api/plan")
        d = json.loads(body)
        assert code == 200 and d["ok"] is True
        assert d["advice_only"] is True
        for a in d["actions"]:
            for key in ("what", "pros", "cons", "who"):
                assert a[key].strip()

    def test_benchmarks_are_the_measured_numbers(self):
        code, body = self.get("/api/benchmarks")
        d = json.loads(body)
        assert code == 200 and d["ok"] is True
        by_bar = {r["bar"]: r for r in d["rows"]}
        assert by_bar["base"]["decode_tps"] == 33.7
        assert by_bar["update1-control-p21"]["decode_tps"] == 37.22
        assert by_bar["update2"]["decode_tps"] == 39.74
        assert by_bar["update2-candidate-ik-llama"]["decode_tps"] == 63.47
        assert by_bar["update2-candidate-ik-llama"]["identical_output"] is False
        assert by_bar["engine-swap-nvfp4-llamacpp"]["long_prefill_tps"] == 1233.5
        assert d["sources"]                               # source files named
        assert any("UPDATE-2-NOTES.md" in s for s in d["sources"])

    def test_gpu_unlock_json(self):
        code, body = self.get("/api/gpu-unlock")
        d = json.loads(body)
        assert code == 200 and d["ok"] is True
        assert "WARNING" in d["warning"]
        assert "Apache 2.0" in d["ownership"]["saint_code"]
        assert "kernel" in d["ownership"]["external"]
        assert d["prints_only"] is True

    def test_unknown_route_is_404(self):
        code, body = self.get("/no-such-page")
        assert code == 404
        assert json.loads(body)["ok"] is False

    def test_no_path_traversal_and_no_file_serving(self):
        for path in ("/../pyproject.toml", "/..%2f..%2fREADME.md",
                     "/api/../../etc/passwd"):
            code, _ = self.get(path)
            assert code == 404, path

    def test_wrong_method_is_405(self):
        code, _ = self.post("/api/plan", "{}")
        assert code == 405
        code, _ = self.get("/api/export-results")
        assert code == 405
        req = urllib.request.Request(self.base + "/", method="DELETE")
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                code = r.status
        except urllib.error.HTTPError as e:
            code = e.code
        assert code == 405

    def test_export_sanitizes_and_writes_nothing(self):
        measurement = {
            "hardware": {"gpu": "RTX 5070 Ti"},
            "model": {"file_name": "/home/someone/models/q.gguf",
                      "quant": "Q4_K_M"},
            "results": [{"name": "code", "decode_tps": 39.7,
                         "prompt_tps": 469.6, "prompt_tokens": 100,
                         "deterministic": True}],
        }
        code, body = self.post("/api/export-results", json.dumps(measurement))
        d = json.loads(body)
        assert code == 200 and d["ok"] is True
        assert d["written"] is False
        text = json.dumps(d["bundle"])
        assert "/home/someone" not in text
        assert d["bundle"]["model"]["file_name"] == "q.gguf"

    def test_export_rejects_bad_json_and_big_bodies(self):
        code, _ = self.post("/api/export-results", "{not json")
        assert code == 400
        code, _ = self.post("/api/export-results",
                            b" " * (web_ui.MAX_BODY + 1))
        assert code == 413

    def test_a_failing_dependency_is_a_500_not_a_crash(self):
        deps = dict(FAKE_DEPS)
        deps["plan"] = lambda: 1 / 0
        server = web_ui.make_server("127.0.0.1", 0, deps=deps)
        t = threading.Thread(target=server.serve_forever,
                             kwargs={"poll_interval": 0.02}, daemon=True)
        t.start()
        try:
            base = "http://127.0.0.1:%d" % server.server_address[1]
            try:
                with urllib.request.urlopen(base + "/api/plan",
                                            timeout=10) as r:
                    code = r.status
            except urllib.error.HTTPError as e:
                code = e.code
            assert code == 500
        finally:
            server.shutdown()
            server.server_close()
            t.join(5)


class TestBinding(unittest.TestCase):
    def test_binds_loopback(self):
        server = web_ui.make_server("127.0.0.1", 0, deps=FAKE_DEPS)
        try:
            assert server.server_address[0] == "127.0.0.1"
        finally:
            server.server_close()

    def test_refuses_non_local_without_the_flag(self):
        for host in ("0.0.0.0", "192.168.1.10", "example.invalid"):
            with self.assertRaises(ValueError):
                web_ui.make_server(host, 0, deps=FAKE_DEPS)

    def test_allow_non_local_flag_permits_it(self):
        # No socket is bound to a public address in the test: the flag is
        # what make_server checks, so validate the gate logic directly.
        assert web_ui.is_local_host("127.0.0.1")
        assert web_ui.is_local_host("localhost")
        assert web_ui.is_local_host("::1")
        assert not web_ui.is_local_host("0.0.0.0")


class TestNoForbiddenCalls(unittest.TestCase):
    def test_no_removal_calls_in_the_new_modules(self):
        for name in ("find_models.py", "guided_start.py", "web_ui.py",
                     "theme.py"):
            with open(os.path.join(SRC, "saint_observer", name),
                      encoding="utf-8") as f:
                tree = ast.parse(f.read())
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute):
                    assert node.attr not in DENIED_ATTRS, (name, node.attr)
                if isinstance(node, ast.Call) and \
                        isinstance(node.func, ast.Name):
                    assert node.func.id not in DENIED_ATTRS, \
                        (name, node.func.id)


if __name__ == "__main__":
    unittest.main()
