"""Tests for saint_observer.web_ui (Phase 22).

The server is started on 127.0.0.1 port 0 in a thread, against injected
fake data providers, and shut down after each test. Any test log fixture
is kept in a logged persistent scratch directory.
"""
import ast
import io
import json
import os
import re
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from urllib.parse import quote
from unittest.mock import patch

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import cli, web_ui

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def new_logged_tempdir(prefix):
    path = tempfile.mkdtemp(prefix=prefix, dir=os.environ["TMPDIR"])
    with open(os.path.join(ROOT, "docs", "notes", "scratch", ".scratch-temp-paths.log"), "a",
              encoding="utf-8") as log:
        log.write(path + "\n")
    return path


def fake_cliff_replay(log_path):
    if not log_path:
        raise ValueError("provide a local log path as ?logfile=PATH")
    from saint_observer import cliff_warning
    replay = cliff_warning.replay(cliff_warning.parse_log(log_path))
    return {
        "replay": replay,
        "advice_only": True,
        "report_only": True,
        "real_log_acceptance": {
            "status": "failed",
            "note": "The real-log replay did not warn earlier than the current zram thresholds.",
        },
        "os_notes": ["Simulated Linux: live zram sampling uses Linux system files."],
        "os_explanation": (
            "Detected OS: Linux. Linux can expose live zram readings through /sys; "
            "Windows and macOS do not provide that Linux interface. Offline replay "
            "reads a log file and works on all three."),
    }


FAKE_LAY = {"what": "A fake step for the tests.",
            "pros": "It is quick and harmless.",
            "cons": "It is not a real measurement.",
            "who": "Test fixtures only."}
FAKE_PLAN_LAY = dict(FAKE_LAY,
                     why="It avoids repeating work on each request.",
                     technical="The cached prefix skips repeated prefill.")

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
                         **FAKE_PLAN_LAY,
                         expert="file size: 4.0 GiB; fit verdict: fits-gpu",
                         command="llama-server -m demo.gguf")],
        "lay": dict(FAKE_LAY), "advice_only": True},
    "gpu_unlock": lambda: {
        "warning": web_ui.GPU_WARNING_TEXT,
        "ownership": dict(web_ui.GPU_OWNERSHIP),
        "lay": dict(FAKE_LAY),
        "details_only": True,
        "never_uses_sudo": True,
        "memory_clock_changed": False,
        "safety_net": [
            "Stop the workload that is using the GPU.",
            "Open saint-tuner cli-ui and answer yes to undo the changed part.",
            "If the display or driver is unresponsive, reboot the machine.",
            "Saint never changes the memory clock, voltage, or firmware.",
        ],
        "no_measured_speedup": "No measured speedup."},
    "export": lambda m: web_ui.default_deps()["export"](m),
    "profile_slow": lambda: {
        "report": {"report_only": True, "new_profile_run": False},
        "text": "No new profile was run.", "advice_only": True},
    "engine_catalog": lambda: {
        "text": "advice only; engine catalog", "advice_only": True,
        "general": [], "specialized": []},
    "roofline": lambda query: {
        "result": {"inputs": query}, "text": "advice only; no supplied values",
        "advice_only": True},
    "cliff_replay": fake_cliff_replay,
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
        assert '<html lang="en" data-view="simple">' in body
        assert 'id="simple-view"' in body and 'aria-pressed="true"' in body
        assert 'id="expert-view"' in body
        assert 'html[data-view="simple"] .expert-only { display: none; }' in body
        assert 'function setView(mode)' in body
        assert 'setView("expert")' in body
        assert 'function drawPlan(d)' in body
        assert 'if (a.why)' in body
        assert "<b>Why it helps:</b>" in body
        assert '<summary>Why this step?</summary>' in body
        assert '<summary>Technical detail</summary>' in body
        assert 'technical detail is not written yet' in body
        assert 'if (a.expert)' in body
        assert 'Expert details</b>' in body
        assert 'Command (you run it; Saint never does)' in body
        assert 'id="memory-card"' in body
        assert 'id="basalt-knobs-card"' in body
        assert 'id="gpu-card"' in body
        assert 'id="os-card"' in body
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
        assert 'id="profile-slow-card"' in body
        assert 'id="engine-catalog-card"' in body
        assert 'id="roofline-card"' in body
        assert 'id="cliff-replay-card"' in body
        assert "Acceptance failed" in body
        assert "did not warn earlier than the current zram thresholds" in body
        assert "Saint could not confirm support on this machine, so it will not recommend this." in body

    def test_expert_view_keeps_existing_plan_details_and_control_links(self):
        code, body = self.get("/api/plan")
        d = json.loads(body)
        assert code == 200 and d["ok"] is True
        assert d["actions"][0]["expert"] == (
            "file size: 4.0 GiB; fit verdict: fits-gpu")
        assert d["actions"][0]["command"] == "llama-server -m demo.gguf"
        _, page = self.get("/")
        for label in ("Memory setting", "Basalt knobs",
                      "GPU unlock advice", "Operating system notes"):
            assert label in page
        assert 'class="card expert-only" id="memory-card"' in page
        assert 'class="card expert-only" id="basalt-knobs-card"' in page
        assert 'class="card expert-only" id="gpu-card"' in page
        assert 'class="card expert-only" id="os-card"' in page

    def test_view_choice_is_persisted_in_the_browser(self):
        code, body = self.get("/")
        assert code == 200
        # The choice is kept in the browser (localStorage), not on the
        # server: no API write, nothing deleted, default stays simple.
        assert 'var VIEW_KEY = "saint-view"' in body
        assert "localStorage.setItem(VIEW_KEY, mode)" in body
        assert "localStorage.getItem(VIEW_KEY)" in body
        # On load the saved choice wins, and anything else falls back to
        # the simple default.
        assert 'setView(recalledView() === "expert" ? "expert" : "simple")' \
            in body
        assert '<html lang="en" data-view="simple">' in body

    def test_plain_plan_advice_is_shown_outside_expert_only(self):
        # The page renders an action's "plain" advice in both views, not
        # inside the expert-only block that simple view hides.
        code, body = self.get("/")
        assert code == 200
        assert "if (a.plain)" in body
        assert 'esc(a.plain).replace(/\\n/g, "<br>")' in body

    def test_plan_json_passes_plain_advice_through(self):
        deps = dict(FAKE_DEPS)
        plan = dict(FAKE_DEPS["plan"]())
        actions = [dict(plan["actions"][0],
                        plain="demo.gguf does not fit this PC as-is.\n"
                              "Ways to try anyway:\n"
                              "- a smaller quant needs less room")]
        plan["actions"] = actions
        deps["plan"] = lambda: plan
        server = web_ui.make_server("127.0.0.1", 0, deps=deps)
        t = threading.Thread(target=server.serve_forever,
                             kwargs={"poll_interval": 0.02}, daemon=True)
        t.start()
        try:
            base = "http://127.0.0.1:%d" % server.server_address[1]
            with urllib.request.urlopen(base + "/api/plan", timeout=10) as r:
                d = json.loads(r.read().decode("utf-8"))
            assert d["ok"] is True
            assert "smaller quant" in d["actions"][0]["plain"]
        finally:
            server.shutdown()
            server.server_close()
            t.join(5)

    def test_gpu_unlock_section_is_gated_and_marked(self):
        code, body = self.get("/")
        assert code == 200
        assert "gpu-confirm" in body                    # the checkbox
        assert "danger" in body                         # the red banner style
        assert "Apache 2.0" in body                     # license marking
        assert "kernel" in body                         # external patches note
        assert "Saint never uses administrator privileges" in body
        assert "never changes memory clock, voltage, or firmware" in body
        assert "saint-tuner cli-ui" in body
        assert "sudo nvidia-smi -pl" not in body
        assert "suggested commands (you run these" not in body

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
            assert a["why"].strip()
            assert a["technical"].strip()

    def test_action_preserves_optional_lay_explanations(self):
        from saint_observer import guided_start

        lay = {
            "what": "A plain-language action.",
            "why": "It avoids repeating work on each request.",
            "technical": "The cached prefix skips repeated prefill.",
            "pros": "It saves work.",
            "cons": "It uses memory.",
            "who": "People with repeated prompts.",
        }
        action = guided_start._action(
            "example", "Example", guided_start._action_lay(lay))
        assert action["why"] == "It avoids repeating work on each request."
        assert action["technical"] == (
            "The cached prefix skips repeated prefill.")
        lay.pop("technical")
        action_without_technical = guided_start._action(
            "example", "Example", guided_start._action_lay(lay))
        assert "technical" not in action_without_technical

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

    def test_profile_slow_read_only_route(self):
        code, body = self.get("/api/profile-slow")
        d = json.loads(body)
        assert code == 200 and d["ok"] is True
        assert d["advice_only"] is True
        assert d["report"]["new_profile_run"] is False
        assert "No new profile was run." in d["text"]

    def test_engine_catalog_route_is_read_only(self):
        code, body = self.get("/api/engine-catalog")
        d = json.loads(body)
        assert code == 200 and d["ok"] is True
        assert d["advice_only"] is True
        assert "advice only" in d["text"]

    def test_roofline_route_uses_only_supplied_inputs(self):
        code, body = self.get(
            "/api/roofline?active_gib=2.5&bandwidth_gbs=448&measured_tps=40")
        d = json.loads(body)
        assert code == 200 and d["ok"] is True
        assert d["advice_only"] is True
        assert d["result"]["inputs"] == {
            "active_gib": ["2.5"], "bandwidth_gbs": ["448"],
            "measured_tps": ["40"]}
        assert "no supplied values" in d["text"]

    def test_cliff_replay_route_is_read_only_and_marks_failed_acceptance(self):
        root = new_logged_tempdir("saint-web-cliff-")
        log_path = os.path.join(root, "samples.json")
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump([], f)
        code, body = self.get("/api/cliff-replay?logfile=" + quote(log_path))
        d = json.loads(body)
        assert code == 200 and d["ok"] is True
        assert d["report_only"] is True
        assert d["replay"]["episodes"] == 0
        assert d["real_log_acceptance"]["status"] == "failed"
        assert "did not warn earlier" in d["real_log_acceptance"]["note"]
        assert "Windows and macOS" in d["os_explanation"]

    def test_cliff_replay_requires_log_path(self):
        code, body = self.get("/api/cliff-replay")
        assert code == 400
        assert "local log path" in json.loads(body)["error"]

    def test_gpu_unlock_json(self):
        code, body = self.get("/api/gpu-unlock")
        d = json.loads(body)
        assert code == 200 and d["ok"] is True
        assert "WARNING" in d["warning"]
        assert "Apache 2.0" in d["ownership"]["saint_code"]
        assert "kernel" in d["ownership"]["external"]
        assert d["details_only"] is True
        assert d["never_uses_sudo"] is True
        assert d["memory_clock_changed"] is False
        assert "commands" not in d
        assert "nvidia-smi -pl" not in body
        assert "nvidia-smi -lgc" not in body
        assert "nvidia-smi -rgc" not in body
        assert any("stop the workload" in line.lower() for line in d["safety_net"])
        assert any("undo" in line.lower() for line in d["safety_net"])
        assert any("reboot" in line.lower() for line in d["safety_net"])
        assert any("never changes the memory clock" in line.lower() for line in d["safety_net"])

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
        for path in ("/api/profile-slow", "/api/engine-catalog", "/api/roofline",
                     "/api/cliff-replay"):
            code, _ = self.post(path, "{}")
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

    def test_allow_non_local_flag_permits_binding_and_prints_warning(self):
        bound_server = type("BoundServer", (), {})()
        with patch.object(web_ui.http.server, "ThreadingHTTPServer",
                          return_value=bound_server) as bind:
            self.assertIs(web_ui.make_server(
                "0.0.0.0", 0, deps=FAKE_DEPS,
                allow_non_local=True), bound_server)
        self.assertEqual(bind.call_args.args[0], ("0.0.0.0", 0))

        class FakeServer:
            server_address = ("0.0.0.0", 8765)

            def serve_forever(self, poll_interval):
                raise KeyboardInterrupt

            def server_close(self):
                pass

        args = cli.build_parser().parse_args(
            ["ui", "--host", "0.0.0.0", "--allow-non-local"])
        out, err = io.StringIO(), io.StringIO()
        with patch.object(web_ui, "default_deps", return_value=FAKE_DEPS), \
                patch.object(web_ui, "make_server", return_value=FakeServer()) \
                as make_server:
            self.assertEqual(web_ui.serve(args, out=out, err=err), 0)
        self.assertTrue(make_server.call_args.kwargs["allow_non_local"])
        self.assertIn(
            "WARNING: the UI is listening on a non-local address (0.0.0.0). "
            "Anyone who can reach it can read the pages it serves.",
            err.getvalue())

    def test_loopback_names_are_allowed(self):
        assert web_ui.is_local_host("127.0.0.1")
        assert web_ui.is_local_host("localhost")
        assert web_ui.is_local_host("::1")
        assert not web_ui.is_local_host("0.0.0.0")


class TestDefaultAdvisoryProviders(unittest.TestCase):
    def test_existing_modules_supply_advisory_data_and_os_notes(self):
        from saint_observer import oslayer
        sensor = oslayer.detect(
            platform_system="Linux", machine="x86_64", which=lambda name: None,
            read_text=lambda path: None, run=lambda argv: None)
        with patch("saint_observer.oslayer.detect", return_value=sensor):
            deps = web_ui.default_deps()
            profile = deps["profile_slow"]()
            roof = deps["roofline"]({})

        assert profile["advice_only"] is True
        assert profile["report"]["new_profile_run"] is False
        assert "no new profile was run" in profile["text"].lower()
        assert roof["result"]["ceiling"] is None
        assert "ceiling: unknown" in roof["text"]
        assert "Linux:" in roof["text"]
        assert "Windows:" in roof["text"]
        assert "macOS:" in roof["text"]
        assert "supply your own bandwidth" in roof["os_explanation"]

    def test_cliff_provider_replays_existing_log_without_acceptance_claim(self):
        from saint_observer import oslayer
        root = new_logged_tempdir("saint-web-cliff-provider-")
        log_path = os.path.join(root, "samples.json")
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump([], f)
        sensor = oslayer.detect(
            platform_system="Linux", machine="x86_64", which=lambda name: None,
            read_text=lambda path: None, run=lambda argv: None)
        with patch("saint_observer.oslayer.detect", return_value=sensor):
            result = web_ui.default_deps()["cliff_replay"](log_path)

        assert result["replay"]["episodes"] == 0
        assert result["real_log_acceptance"]["status"] == "failed"
        assert "Linux:" in "\n".join(result["os_notes"])
        assert "Windows:" in "\n".join(result["os_notes"])
        assert "macOS:" in "\n".join(result["os_notes"])

    def test_unknown_os_does_not_recommend_os_specific_support(self):
        from saint_observer import oslayer
        sensor = oslayer.detect(
            platform_system="unknown", machine="unknown",
            which=lambda name: None, read_text=lambda path: None,
            run=lambda argv: None)
        root = new_logged_tempdir("saint-web-cliff-unknown-")
        log_path = os.path.join(root, "samples.json")
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump([], f)
        with patch("saint_observer.oslayer.detect", return_value=sensor):
            deps = web_ui.default_deps()
            roof = deps["roofline"]({})
            cliff = deps["cliff_replay"](log_path)

        assert "could not confirm support" in roof["os_explanation"]
        assert "will not recommend" in roof["os_explanation"]
        assert "could not confirm support" in cliff["os_explanation"]
        assert "will not recommend" in cliff["os_explanation"]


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
