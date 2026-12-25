"""Normal-output OS explanation coverage for every saint-tuner command and
every expert-menu entry, on simulated Linux, Windows, macOS and unknown OS.

This closes the review limit from REVIEW-20261216-1106.md: the earlier
coverage test pinned OS notes to usage errors and menu error paths only. Here
each command's NORMAL successful output is run (safe fixture inputs under a
kept TMPDIR folder; injected probes for anything needing a server, console,
memory or hardware probe; ui audited through its text-building payload), and
the combined output must name the detected OS, explain the Linux, Windows and
macOS differences, and print the exact unknown-OS phrase when unknown.

A command or menu entry that loses its normal-output explanation, and any new
command without a normal-output runner, fails this suite. No benchmark,
engine, GPU workload, model or network is touched; nothing is deleted.
"""
import contextlib
import hashlib
import io
import json
import os
import struct
import sys
import tempfile
import unittest
import urllib.error
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_tmproot  # noqa: F401,E402  keeps all temp folders under TMPDIR
import test_cli_os_notes as os_fixtures  # noqa: E402  gguf/cliff/response writers
import test_cli_ui as tui  # noqa: E402  make_oversized_plan, write_tiny_moe_gguf, HW
from saint_observer import cli, cli_ui, oslayer  # noqa: E402

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE
DETECTED = {"linux": "Saint detected Linux.",
            "windows": "Saint detected Windows.",
            "macos": "Saint detected macOS"}
SYSPLAT = {"linux": "linux", "windows": "win32", "macos": "darwin",
           "unknown": "haiku"}
SYSTEMS = ("linux", "windows", "macos", "unknown")


def make_sensor(name):
    system = {"linux": "Linux", "windows": "Windows",
              "macos": "Darwin", "unknown": "Plan9"}[name]
    machine = "arm64" if name == "macos" else "x86_64"
    return oslayer.detect(platform_system=system, machine=machine, env={},
                          which=lambda n: None, run=lambda a: None,
                          read_text=lambda p: None)


def assert_os_coverage(tc, text, os_name):
    tc.assertNotIn("\u2014", text)
    tc.assertNotIn("\u2013", text)
    if os_name == "unknown":
        tc.assertIn(UNKNOWN_PHRASE, text)
        return
    tc.assertIn(DETECTED[os_name], text)
    for label in ("Linux", "Windows", "macOS"):
        tc.assertIn(label, text)


def command_paths():
    parser = cli.build_parser("saint-tuner")
    for action in parser._actions:
        if hasattr(action, "choices") and action.dest == "command":
            # Bare `snapshot` requires an action and exits 2 by design; its
            # normal outputs are the six actions below (usage errors for the
            # bare form stay covered by tests/test_os_coverage_20261216.py).
            paths = [(c,) for c in action.choices if c != "snapshot"]
            paths.extend(("snapshot", a) for a in
                         ("describe", "verify", "speedup", "save", "restore",
                          "restore-proof"))
            return tuple(paths)
    raise AssertionError("saint-tuner parser has no subcommands")


def cmw_log(root):
    path = os.path.join(root, "cache-miss-log.jsonl")
    if not os.path.exists(path):
        with open(path, "x", encoding="utf-8") as f:
            f.write('{"label": "s", "prompt_n": 500, "cache_n": 0}\n')
            f.write('{"label": "s", "prompt_n": 9000, "cache_n": 0}\n')
    return path


class NormalOutputCoverageTests(unittest.TestCase):
    """Every command path x every simulated OS must explain the OS."""

    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp(prefix="os-normal-coverage-",
                                    dir=os.environ.get("TMPDIR"))
        print("PERSISTENT_OS_NORMAL_COVERAGE_TEMP_PATH=%s" % cls.root,
              file=sys.stderr, flush=True)
        cls.g = os_fixtures.write_gguf(os.path.join(cls.root, "model.gguf"))
        cls.cliff = os_fixtures.write_cliff_log(
            os.path.join(cls.root, "cliff.jsonl"))
        cls.resp = os_fixtures.write_response(
            os.path.join(cls.root, "resp.json"))
        cls.write_fixtures()

    @classmethod
    def write_json(cls, name, data):
        path = os.path.join(cls.root, name)
        with open(path, "x", encoding="utf-8") as f:
            json.dump(data, f)
        return path

    @classmethod
    def write_fixtures(cls):
        r = cls.root
        cls.pairs = cls.write_json("pairs.json", [
            {"A": {"prompt_tps": 100.0, "decode_tps": 30.0},
             "B": {"prompt_tps": 105.0, "decode_tps": 31.5}} for _ in range(6)])
        cls.dio = cls.write_json("dio.json", {"pairs": [
            {"current": {"prompt_tps": 100.0, "decode_tps": 5.0},
             "direct_io": {"prompt_tps": 100.0, "decode_tps": 12.0},
             "identity_ok": True} for _ in range(12)]})
        cls.records = cls.write_json("records.json", [
            {"config": {"spec_type": "none"}, "prompt_id": p, "class": "short",
             "tokens_md5": "same", "decode_tps": 10.0}
            for p in ("p1", "p2")] + [
            {"config": {"spec_type": "draft-mtp", "n_max": 2,
                        "draft_file": "/models/draft.gguf"},
             "prompt_id": p, "class": "short", "tokens_md5": "same",
             "decode_tps": 12.0, "draft_n": 10, "draft_accepted": 8}
            for p in ("p1", "p2")])
        mib = 1 << 20
        cls.spec_inputs = cls.write_json("spec-inputs.json", {
            "help_text": "--spec-type none,draft-mtp,draft-dflash2,ngram-mod\n",
            "draft_files": [{"path": "/models/mtp-draft.gguf",
                             "size_bytes": 300 * mib}],
            "free_vram_mib": 8192})
        cls.cost_inputs = cls.write_json("cost-inputs.json", {
            "decode": {"dense_bytes": 1000, "expert_bytes_active": 2000,
                       "gpu_expert_share": 0.5, "ram_hit_rate": 0.5,
                       "gpu_bw": 1000000, "ram_bw": 500000,
                       "disk_bw": 100000, "overlap": 0.0},
            "draft_length": {"acceptance": [0.8, 0.6],
                             "step_cost": [1.0, 1.2, 1.5]},
            "rank": {"candidates": [
                {"name": "slow", "predicted_tps": 10},
                {"name": "fast", "predicted_tps": 20},
                {"name": "skip", "predicted_tps": None}]}})
        cls.spec_policy = cls.write_json("spec-policy.json", {
            "observations": [{"k": 0, "n_accepted": 0, "seconds": 0.03}]})
        cls.ident_a = cls.write_json("identity-a.json",
                                     {"p1": {"tokens": [1, 2, 3]}})
        cls.ident_b = cls.write_json("identity-b.json",
                                     {"p1": {"tokens": [1, 2, 3]}})
        cls.measurement = cls.write_json("measurement.json", {
            "hardware": {"gpu": "NVIDIA RTX 4090", "vram_mib": 24576,
                         "cpu_model": "AMD Ryzen 9 7950X", "cpu_threads": 32,
                         "ram_gib": 64, "os_family": "linux"},
            "engine": {"name": "llama.cpp", "version": "b3200",
                       "commit": "abc1234"},
            "model": {"file_name": "llama-3-8b-q4_k_m.gguf", "quant": "Q4_K_M",
                      "sha256": "a" * 64},
            "flags": ["-c", "8192"],
            "results": [{"name": "prompt-eval", "prompt_tokens": 128,
                         "prompt_tps": 542.3, "decode_tps": 112.7,
                         "output_md5": "d" * 32, "deterministic": True}],
            "identical_to_reference": True, "output_changing": False,
            "notes": "coverage fixture"})
        cls.engine_opt_dir = os.path.join(r, "opt", "cuda-stub")
        os.makedirs(cls.engine_opt_dir)
        with open(os.path.join(cls.engine_opt_dir, "libcudart.so.12"), "x",
                  encoding="utf-8") as f:
            f.write("fake libcudart stub\n")
        cls.engine = os.path.join(cls.engine_opt_dir, "fake-engine-llama-server")
        with open(cls.engine, "x", encoding="utf-8") as f:
            f.write("fake llama engine stub\n")
        cls.metrics = os.path.join(r, "server.metrics")
        with open(cls.metrics, "x", encoding="utf-8") as f:
            f.write("llamacpp:spec_decode_num_draft_tokens 100\n"
                    "llamacpp:spec_decode_num_accepted_tokens 60\n"
                    "llamacpp:spec_decode_num_drafts 30\n")
        cls.metrics2 = os.path.join(r, "server2.metrics")
        with open(cls.metrics2, "x", encoding="utf-8") as f:
            f.write("llamacpp:spec_decode_num_draft_tokens 150\n"
                    "llamacpp:spec_decode_num_accepted_tokens 90\n"
                    "llamacpp:spec_decode_num_drafts 40\n")
        cls.engine_results = cls.write_json("engines.json", {
            "llama-server": [{"decode_tps": 20.0, "prefill_tps": 100.0,
                              "tokens_md5": "same", "n_predicted": 5}],
            "basalt": [{"decode_tps": 25.0, "prefill_tps": 120.0,
                        "tokens_md5": "same", "n_predicted": 5}]})
        cls.data_dir = os.path.join(r, "data")
        os.makedirs(cls.data_dir)
        with open(os.path.join(cls.data_dir, "observer-2026-12-15.jsonl"), "x") as f:
            f.write(json.dumps({"type": "ident", "t": 1765000000.0,
                                "identity_hash": "h", "unit_md5": "m",
                                "unit_active": "inactive",
                                "key_flags": {}}) + "\n")
            f.write(json.dumps({"type": "regime", "t": 1765000060.0,
                                "machine_use": "idle", "zram": "green",
                                "contaminated": False}) + "\n")
        cls.profiles = cls.write_json("profiles.json",
                                      {"schema_version": 1, "profiles": []})
        cls.store = os.path.join(r, "profiles.jsonl")
        with open(cls.store, "x", encoding="utf-8") as f:
            f.write("")
        from saint_observer import share_profile as sp
        cls.saint_code = sp.encode_profile(sp.default_share_profile())
        from saint_observer import prefix_snapshot as ps
        cls.snap = os.path.join(r, "snap.bin")
        with open(cls.snap, "xb") as f:
            f.write(struct.pack("<III", ps.SEQ_STATE_MAGIC, 4, 1))
            f.write(b"\x00" * 8)
        cls.slot_dir = os.path.join(r, "slots")
        os.makedirs(cls.slot_dir)
        snap_bytes = b"snapshot-bytes"
        with open(os.path.join(cls.slot_dir, "long.bin"), "xb") as f:
            f.write(snap_bytes)
        cls.manifest = os.path.join(r, "manifest.json")
        with open(cls.manifest, "x", encoding="utf-8") as f:
            f.write(json.dumps({
                "name": "long.bin", "prompt_sha256": "p" * 64,
                "file_sha256": hashlib.sha256(snap_bytes).hexdigest(),
                "n_tokens": 42, "bytes": len(snap_bytes),
                "created": 1765000000.0}) + "\n")
        cls.log_dir = os.path.join(r, "logs")
        os.makedirs(cls.log_dir)
        with open(os.path.join(cls.log_dir, "server.prev"), "x",
                  encoding="utf-8") as f:
            f.write("prior log contents")
        cls.state = os.path.join(r, "state")
        os.makedirs(cls.state)
        cls.empty = os.path.join(r, "empty")
        os.makedirs(cls.empty)
        os.makedirs(os.path.join(r, "config"))
        os.makedirs(os.path.join(r, "xdg-state"))

    def env(self):
        return {"SAINT_STATE_DIR": self.state, "SAINT_ADAPTER_CONF": "",
                "SAINT_LOG_DIR": self.log_dir,
                "XDG_CONFIG_HOME": os.path.join(self.root, "config"),
                "XDG_STATE_HOME": os.path.join(self.root, "xdg-state"),
                "XDG_CACHE_HOME": os.path.join(self.root, "cache")}

    def run_cli(self, argv, os_name, extra=()):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(oslayer, "detect",
                               return_value=make_sensor(os_name)), \
                mock.patch("sys.platform", SYSPLAT[os_name]), \
                mock.patch.dict(os.environ, self.env(), clear=False), \
                contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            for patcher in extra:
                patcher.start()
            try:
                rc = cli.main(argv)
            except SystemExit as e:
                rc = e.code
            finally:
                for patcher in extra:
                    patcher.stop()
        return rc, out.getvalue(), err.getvalue()

    # -- runners for paths that need mocks/injection ------------------------

    def run_observer_run(self, os_name):
        from saint_observer import adapters, observer
        out = io.StringIO()
        tail = mock.Mock()
        args = type("Args", (), {"interval": 0.2, "duration": 0,
                                 "gpu": False})()

        def stop_immediately(_sig, handler):
            handler()

        with mock.patch.object(observer, "ADAPTER",
                               adapters.Adapter(log_source="journal")), \
                mock.patch.object(observer, "set_adapter"), \
                mock.patch.object(observer, "make_tail",
                                  return_value=(tail, "journal", "qwen4.service")), \
                mock.patch.object(observer, "emit", side_effect=lambda r: None), \
                mock.patch.object(observer.signal, "signal",
                                  side_effect=stop_immediately), \
                mock.patch.object(oslayer, "detect",
                                  return_value=make_sensor(os_name)), \
                mock.patch("sys.platform", SYSPLAT[os_name]), \
                mock.patch.dict(os.environ, self.env(), clear=False), \
                contextlib.redirect_stdout(out):
            observer.run(args)
        return 0, out.getvalue(), ""

    def run_observer_once(self, os_name):
        from saint_observer import adapters, observer
        out = io.StringIO()
        with mock.patch("sys.platform", SYSPLAT[os_name]), \
                mock.patch.object(oslayer, "detect",
                                  return_value=make_sensor(os_name)), \
                mock.patch.object(adapters, "load",
                                  return_value=adapters.default_adapter()), \
                mock.patch.object(observer, "sh", return_value=""), \
                mock.patch.object(observer, "rd", return_value=None), \
                mock.patch.object(observer, "kv_file", return_value={}), \
                mock.patch.object(observer, "temps", return_value={}), \
                mock.patch.object(observer, "game_running", return_value=False), \
                mock.patch.object(observer, "zram_used_b", return_value=None), \
                mock.patch.object(observer, "zram_memused_b", return_value=None), \
                mock.patch.object(observer, "cliff_finding", return_value=None), \
                mock.patch.object(observer.memtruth.MemTruth, "sample",
                                  return_value=None), \
                mock.patch.object(observer.memtruth, "read_log_tail",
                                  return_value=[]), \
                mock.patch.object(observer, "emit"), \
                mock.patch.dict(os.environ, self.env(), clear=False), \
                contextlib.redirect_stdout(out):
            rc = cli.main(["once"])
        return rc, out.getvalue(), ""

    LOG_OFF = ("llama_moe_cache: 22.15 GiB of mmap'd host experts, 8.74 GiB "
               "of memory available, direct I/O off\n")
    LOG_ON = LOG_OFF.replace("off", "on (LLAMA_MOE_CACHE_DIRECT_IO)")
    TIMING = ("prompt eval time =     100.00 ms /    10 tokens "
              "(   10.00 ms per token,   100.00 tokens per second)\n")

    def run_server_cli(self, argv, os_name, adapter_flags=True):
        """check/apply/rollback/start with an injected server/console."""
        from saint_observer import apply as ap, apply_portable as pp
        out, err = io.StringIO(), io.StringIO()
        log = os.path.join(self.root, "engine-audit.log")
        with open(log, "a", encoding="utf-8") as f:
            f.write(self.LOG_OFF + self.TIMING)
        conf = os.path.join(self.root, "adapter.conf")
        if not os.path.exists(conf):
            with open(conf, "x", encoding="utf-8") as f:
                f.write("[adapter]\napply = enabled\n")

        def fake_http(base, path, *a, **k):
            if path.endswith("health"):
                return 200, {}
            if "slots" in path:
                return 200, [{"id": 0, "is_processing": False}]
            return 200, ("llamacpp:requests_processing 0\n"
                         "llamacpp:prompt_tokens_total 10\n"
                         "llamacpp:tokens_predicted_total 20\n")

        class NoTtyConsole:
            def ask(self, text):
                return None

            def wait(self, text):
                return "\n"

        engine_on = {"on": False}

        def fake_log(ad, unit, since=None):
            return self.LOG_ON if engine_on["on"] else self.LOG_OFF

        argv = list(argv)
        if adapter_flags:
            argv += ["--adapter-config", conf, "--backend", "http://127.0.0.1:9",
                     "--log-source", "file:" + log]
        with mock.patch("sys.platform", SYSPLAT[os_name]), \
                mock.patch.object(oslayer, "detect",
                                  return_value=make_sensor(os_name)), \
                mock.patch.object(ap, "health_ok", return_value=True), \
                mock.patch.object(ap, "gate_hash",
                                  side_effect=lambda *a, **k: "a" * 64), \
                mock.patch.object(ap.observer, "http_get", side_effect=fake_http), \
                mock.patch.object(ap, "read_engine_log", side_effect=fake_log), \
                mock.patch.object(pp, "open_console", return_value=NoTtyConsole()), \
                mock.patch.dict(os.environ, self.env(), clear=False), \
                contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            rc = cli.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def run_start(self, os_name):
        return self.run_server_cli(["start", "--state-dir", self.state],
                                   os_name, adapter_flags=False)

    def run_gpu_unlock(self, os_name):
        from saint_observer import gpu_unlock
        real_preflight = gpu_unlock.preflight

        def fake_run(argv):
            return ("NVIDIA GeForce RTX 4090, 550.54.15, 450.00, 450.00, "
                    "600.00, 2800, 1100\n")

        return self.run_cli(
            ["gpu-unlock"],
            os_name,
            [mock.patch.object(gpu_unlock, "preflight",
                               side_effect=lambda run=None, cards=None:
                               real_preflight(run=fake_run, cards=[]))])

    def run_snapshot_server(self, argv, os_name):
        from saint_observer import prefix_snapshot as ps

        class FakeResp:
            def __init__(self, payload):
                self._payload = payload

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return self._payload

        def fake_urlopen(req, *args, **kwargs):
            return FakeResp(json.dumps(
                {"status": "ok", "filename": "long.bin", "n_tokens": 42}
            ).encode())

        return self.run_cli(argv, os_name, [
            mock.patch.object(ps.urllib.request, "urlopen", fake_urlopen)])

    def run_ui_payload(self, os_name):
        from saint_observer import web_ui
        with mock.patch.object(oslayer, "detect",
                               return_value=make_sensor(os_name)), \
                mock.patch("sys.platform", SYSPLAT[os_name]):
            payload = web_ui.os_panel_payload()
        return 0, json.dumps(payload), ""

    def run_cli_ui_nontty(self, os_name):
        return self.run_cli(["cli-ui"], os_name)

    # -- the normal-path runner table ----------------------------------------

    def runners(self):
        g, r = self.g, self.root
        return {
            ("run",): self.run_observer_run,
            ("once",): self.run_observer_once,
            ("check",): lambda n: self.run_server_cli(["check", "--json"], n),
            ("report",): lambda n: self.run_cli(
                ["report", "--date", "2026-12-15", "--data-dir", self.data_dir,
                 "--profiles", self.profiles,
                 "--out-dir", os.path.join(r, "reports")], n),
            ("rotate-logs",): lambda n: self.run_cli(["rotate-logs", "--dry-run"], n),
            ("apply",): lambda n: self.run_server_cli(["apply"], n),
            ("rollback",): lambda n: self.run_server_cli(["rollback"], n),
            ("gguf-audit",): lambda n: self.run_cli(["gguf-audit", g], n),
            ("weight-audit",): lambda n: self.run_cli(["weight-audit", g], n),
            ("weight-tune",): lambda n: self.run_cli(["weight-tune", g], n),
            ("snapshot", "save"): lambda n: self.run_snapshot_server(
                ["snapshot", "save", "--filename", "long.bin"], n),
            ("snapshot", "restore"): lambda n: self.run_snapshot_server(
                ["snapshot", "restore", "--filename", "long.bin"], n),
            ("snapshot", "describe"): lambda n: self.run_cli(
                ["snapshot", "describe", "--file", self.snap], n),
            ("snapshot", "verify"): lambda n: self.run_cli(
                ["snapshot", "verify", "--filename", "long.bin",
                 "--manifest", self.manifest, "--slot-dir", self.slot_dir], n),
            ("snapshot", "speedup"): lambda n: self.run_cli(
                ["snapshot", "speedup", "--cold-ms", "15701",
                 "--warm-ms", "145"], n),
            ("snapshot", "restore-proof"): lambda n: self.run_cli(
                ["snapshot", "restore-proof", "--original", "101,102",
                 "--restored", "101,102"], n),
            ("reasoning-guard",): lambda n: self.run_cli(
                ["reasoning-guard", "--n-ctx", "8192",
                 "--prompt-tokens", "100"], n),
            ("thinking-budget",): lambda n: self.run_cli(
                ["thinking-budget", "--reasoning-model"], n),
            ("gpu-unlock",): self.run_gpu_unlock,
            ("bench-engines",): lambda n: self.run_cli(
                ["bench-engines", "--results", self.engine_results], n),
            ("route",): lambda n: self.run_cli(["route", "--workload", "prose"], n),
            ("export-results",): lambda n: self.run_cli(
                ["export-results", self.measurement], n),
            ("cold-experts",): lambda n: self.run_cli(
                ["cold-experts", "--model", g], n),
            ("cold-stream",): lambda n: self.run_cli(["cold-stream"], n),
            ("bandwidth-pool",): lambda n: self.run_cli(
                ["bandwidth-pool", "--no-silicon"], n),
            ("bandwidth-runtime",): lambda n: self.run_cli(
                ["bandwidth-runtime"], n),
            ("roofline",): lambda n: self.run_cli(
                ["roofline", "--bandwidth-gbs", "400", "--active-gib", "20"], n),
            ("find-models",): lambda n: self.run_cli(
                ["find-models", "--dirs", self.empty], n),
            ("autofit",): lambda n: self.run_cli(
                ["autofit", "--model", g, "--vram-mib", "16384",
                 "--cap-gib", "14"], n),
            ("cuda-runtime-check",): lambda n: self.run_cli(
                ["cuda-runtime-check", "--engine", self.engine], n,
                [mock.patch.object(self._cuda_runtime_module(), "check",
                                   side_effect=lambda engine,
                                   alt_lib_dirs=(), runner=None, env=None: {
                                       "status": "ok", "engine": engine,
                                       "devices": [{"id": "CUDA0",
                                                     "name": "Fake GPU",
                                                     "total_mib": 24576,
                                                     "free_mib": 8192}],
                                       "system_cudart": None,
                                       "system_runtime_version": None,
                                       "driver_version": "550.54.15",
                                       "bundled": [], "fallback": None,
                                       "list_devices_output": ""})]),
            ("speedcheck",): lambda n: self.run_cli(
                ["speedcheck", "--inputs", self.pairs], n),
            ("start",): self.run_start,
            ("ui",): self.run_ui_payload,
            ("findings",): lambda n: self.run_cli(["findings"], n),
            ("memory",): lambda n: self.run_cli(["memory"], n),
            ("diagnose",): lambda n: self.run_cli(["diagnose"], n),
            ("tune",): lambda n: self.run_cli(["tune", "basalt"], n),
            ("basalt",): lambda n: self.run_cli(["basalt", "show"], n),
            ("os",): lambda n: self.run_cli(["os"], n),
            ("idle-hardware",): lambda n: self.run_cli(["idle-hardware"], n),
            ("igpu-check",): lambda n: self.run_cli(["igpu-check"], n),
            ("npu-check",): lambda n: self.run_cli(["npu-check"], n),
            ("second-gpu",): lambda n: self.run_cli(["second-gpu"], n),
            ("tensor-split",): lambda n: self.run_cli(
                ["tensor-split", "--gpu", "GPU A,24000,900",
                 "--gpu", "GPU B,24000,900", "--model-bytes", "16777216000",
                 "--kv-bytes", "2097152000"], n),
            ("optane-snapshot",): lambda n: self.run_cli(["optane-snapshot"], n),
            ("cpu-topology",): lambda n: self.run_cli(["cpu-topology"], n),
            ("nvfp4-hints",): lambda n: self.run_cli(
                ["nvfp4-hints", "--gpu-name", "NVIDIA GeForce RTX 5090",
                 "--compute-capability", "12.0",
                 "--model-file", "Qwen3-30B-A3B-Q4_K_M.gguf",
                 "--quant", "Q4_K_M",
                 "--published-nvfp4", "Qwen3-30B-A3B-NVFP4.gguf"], n),
            ("loop-plan",): lambda n: self.run_cli(["loop-plan", g], n),
            ("loop-drafting",): lambda n: self.run_cli(
                ["loop-drafting", "--looped"], n),
            ("memtruth",): lambda n: self.run_cli(["memtruth", "--model", g], n),
            ("output-labels",): lambda n: self.run_cli(["output-labels"], n),
            ("identity",): lambda n: self.run_cli(
                ["identity", "--baseline", self.ident_a,
                 "--candidate", self.ident_b], n),
            ("optane-experts",): lambda n: self.run_cli(["optane-experts"], n),
            ("idle-drafter",): lambda n: self.run_cli(["idle-drafter"], n),
            ("cliff-replay",): lambda n: self.run_cli(["cliff-replay", self.cliff], n),
            ("ab33-replay",): lambda n: self.run_cli(["ab33-replay"], n),
            ("engine-recommender",): lambda n: self.run_cli(
                ["engine-recommender", self.g], n),
            ("profile-slow",): lambda n: self.run_cli(["profile-slow"], n),
            ("profile-store",): lambda n: self.run_cli(
                ["profile-store", "--store", self.store], n),
            ("specdecode",): lambda n: self.run_cli(
                ["specdecode", "--previous", self.metrics,
                 "--current", self.metrics2], n),
            ("draft-policy",): lambda n: self.run_cli(
                ["draft-policy", "--records", self.records], n),
            ("spec-candidates",): lambda n: self.run_cli(
                ["spec-candidates", "--inputs", self.spec_inputs], n),
            ("cost-model",): lambda n: self.run_cli(
                ["cost-model", "--inputs", self.cost_inputs], n),
            ("spec-policy",): lambda n: self.run_cli(
                ["spec-policy", "--inputs", self.spec_policy], n),
            ("restart-manager",): lambda n: self.run_cli(["restart-manager"], n),
            ("metrics-source",): lambda n: self.run_cli(
                ["metrics-source", "--metrics-file", self.metrics], n),
            ("dio-check",): lambda n: self.run_cli(
                ["dio-check", "--measurements", self.dio], n),
            ("headroom",): lambda n: self.run_cli(
                ["headroom", "--free-vram", "4294967296",
                 "--draft-weights", "536870912", "--draft-kv", "268435456",
                 "--verify-buffer", "134217728"], n),
            ("time-to-answer",): lambda n: self.run_cli(
                ["time-to-answer", self.resp], n),
            ("speed-levers",): lambda n: self.run_cli(["speed-levers"], n),
            ("turboquant",): lambda n: self.run_cli(["turboquant"], n),
            ("upgrade-stacker",): lambda n: self.run_cli(
                ["upgrade-stacker", "--engine", "llama.cpp"], n),
            ("prompt-cache",): lambda n: self.run_cli(
                ["prompt-cache", "--prompt", "hello world"], n),
            ("reuse-hints",): lambda n: self.run_cli(["reuse-hints"], n),
            ("graph-bar",): lambda n: self.run_cli(["graph-bar"], n),
            ("cache-miss-warning",): lambda n: self.run_cli(
                ["cache-miss-warning", cmw_log(self.root)], n),
            ("cliff-sampler",): lambda n: self.run_cli(["cliff-sampler"], n),
            ("spec-run",): lambda n: self.run_cli(
                ["spec-run", "--engine", "/bin/true", "--model", g, "--prompt", "hi"], n),
            ("buckwell",): lambda n: self.run_cli(["buckwell"], n),
            ("batch-tuning",): lambda n: self.run_cli(
                ["batch-tuning", "--p-cores", "8", "--e-cores", "8",
                 "--offload", "gpu"], n),
            ("engine-catalog",): lambda n: self.run_cli(["engine-catalog"], n),
            ("check-updates",): lambda n: self.run_cli(
                ["check-updates", "--refresh"], n,
                extra=[mock.patch(
                    "urllib.request.urlopen",
                    side_effect=urllib.error.URLError("offline test"))]),
            ("engines",): lambda n: self.run_cli(["engines"], n),
            ("ternary-kernel",): lambda n: self.run_cli(["ternary-kernel"], n),
            ("launch-snippets",): lambda n: self.run_cli(["launch-snippets"], n),
            ("cli-ui",): self.run_cli_ui_nontty,
            ("describe",): lambda n: self.run_cli(["describe"], n),
            ("ascend",): lambda n: self.run_cli(["ascend"], n),
            ("studio",): lambda n: self.run_cli(
                ["studio", "--summary", "--no-scan", "--model", g], n),
            ("share",): lambda n: self.run_cli(["share", "--no-plan"], n),
            ("import",): lambda n: self.run_cli(["import", self.saint_code], n),
        }

    def _cuda_runtime_module(self):
        from saint_observer import cuda_runtime
        return cuda_runtime

    def test_every_registered_command_has_a_normal_output_runner(self):
        have = set(self.runners())
        want = set(command_paths())
        self.assertEqual(want - have,
                         set(),
                         "commands missing a normal-output runner: %s"
                         % sorted(" ".join(p) for p in want - have))
        self.assertEqual(have - want,
                         set(),
                         "runners without a registered command: %s"
                         % sorted(" ".join(p) for p in have - want))

    def test_normal_output_explains_os_on_every_command_and_system(self):
        from saint_observer import (find_models, igpu_check, npu_check,
                                    optane_experts, optane_snapshot,
                                    osport, second_gpu)
        fake_mi = {"total": 16 * (1 << 30), "available": 8 * (1 << 30),
                   "swap_total": None, "swap_used": None,
                   "source": "simulated", "missing": []}
        runners = self.runners()
        with mock.patch.object(osport, "memory_info", return_value=fake_mi), \
                mock.patch.object(find_models, "detect_hardware",
                                  lambda *a, **k: {
                                      "ram_total_mib": 16384.0,
                                      "ram_free_mib": 8192.0,
                                      "gpu_name": None, "vram_total_mib": None,
                                      "vram_free_mib": None,
                                      "source": "simulated", "missing": []}), \
                mock.patch.object(igpu_check, "report",
                                  lambda probe_result=None, sensor=None, probe_fn=None:
                                  igpu_check.build_report(
                                      {"platform": "linux", "gpus": []},
                                      sensor if sensor is not None
                                      else oslayer.detect())), \
                mock.patch.object(npu_check, "report",
                                  lambda sensor=None, accel="read", sys_root="/sys":
                                  npu_check.build_report(
                                      sensor if sensor is not None
                                      else oslayer.detect(), [])), \
                mock.patch.object(second_gpu, "report",
                                  lambda probe_result=None, sensor=None, probe_fn=None:
                                  second_gpu.build_report(
                                      {"platform": "linux", "gpus": []},
                                      sensor if sensor is not None
                                      else oslayer.detect())), \
                mock.patch.object(optane_snapshot, "report",
                                  lambda directory=None, sensor=None,
                                  probe_result=None, runner=None:
                                  optane_snapshot.build_report(
                                      [{"name": "nvme1n1", "model": "Optane"}],
                                      sensor if sensor is not None
                                      else oslayer.detect(), directory)), \
                mock.patch.object(optane_experts, "report",
                                  lambda directory=None, sensor=None,
                                  probe_result=None, runner=None:
                                  optane_experts.build_report(
                                      [{"name": "nvme1n1", "model": "Optane"}],
                                      sensor if sensor is not None
                                      else oslayer.detect(), directory)):
            for os_name in SYSTEMS:
                for path in command_paths():
                    label = " ".join(path)
                    with self.subTest(command=label, os=os_name):
                        rc, out, err = runners[path](os_name)
                        self.assertIsInstance(rc, int)
                        assert_os_coverage(self, out + err, os_name)


def _cuda_runtime_menu():
    from saint_observer import cuda_runtime
    return cuda_runtime


class ExpertMenuNormalOutputCoverageTests(unittest.TestCase):
    """Every expert-menu entry's own normal output explains the OS."""

    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp(prefix="os-normal-menu-coverage-",
                                    dir=os.environ.get("TMPDIR"))
        print("PERSISTENT_OS_NORMAL_MENU_TEMP_PATH=%s" % cls.root,
              file=sys.stderr, flush=True)
        cls.model = tui.write_tiny_moe_gguf(
            os.path.join(cls.root, "every.gguf"))
        cls.profile_store_path = os.path.join(cls.root, "profiles.jsonl")
        with open(cls.profile_store_path, "x", encoding="utf-8") as f:
            f.write("")
        cls.snap = os.path.join(cls.root, "every-snap.bin")
        with open(cls.snap, "wb") as f:
            f.write(struct.pack("<III", 0x67676d66, 4, 1))
            f.write(struct.pack("<I", 0))
            f.write(b"\x00" * 16)
        cls.results = os.path.join(cls.root, "every-engines.json")
        with open(cls.results, "x", encoding="utf-8") as f:
            json.dump({
                "llama-server": [{"decode_tps": 20.0, "prefill_tps": 100.0,
                                  "tokens_md5": "same", "n_predicted": 5}],
                "basalt": [{"decode_tps": 25.0, "prefill_tps": 120.0,
                            "tokens_md5": "same", "n_predicted": 5}]}, f)
        cls.identity_a = os.path.join(cls.root, "identity-before.json")
        cls.identity_b = os.path.join(cls.root, "identity-after.json")
        for p in (cls.identity_a, cls.identity_b):
            with open(p, "x", encoding="utf-8") as f:
                json.dump({"prompt": {"tokens": [1, 2]}}, f)
        cls.speedcheck_pairs = os.path.join(cls.root, "pairs.json")
        with open(cls.speedcheck_pairs, "x", encoding="utf-8") as f:
            json.dump([{"A": {"prompt_tps": 100.0, "decode_tps": 30.0},
                        "B": {"prompt_tps": 105.0, "decode_tps": 31.5}}], f)
        cls.engine = os.path.join(cls.root, "fake-engine-llama-server")
        with open(cls.engine, "x", encoding="utf-8") as f:
            f.write("fake llama engine stub\n")
        cls.spec_inputs = os.path.join(cls.root, "spec-policy.json")
        with open(cls.spec_inputs, "x", encoding="utf-8") as f:
            json.dump({"observations": [{"k": 0, "n_accepted": 0,
                                         "seconds": 0.03}]}, f)

    def inputs(self):
        return {
            "os": [], "memory": ["3"], "basalt": ["3"], "benchmarks": [],
            "graph-bar": [], "findings": [], "profile-slow": [],
            "spec-run": ["/bin/true", self.model, "hi", "", "no", "", "no"],
            "cache-miss-warning": [cmw_log(self.root)],
            "cliff-sampler": [""],
            "buckwell": ["no", "", "", "", "", ""],
            "profile-store": [self.profile_store_path, ""],
            "specdecode": ["", ""], "draft-policy": [""], "cost-model": [""],
            "spec-candidates": [""], "spec-policy": [self.spec_inputs],
            "restart-manager": [""], "metrics-source": ["", ""],
            "dio-check": [""], "headroom": ["", "", "", "", "", "", ""],
            "engine-catalog": [], "engine-updates": [], "ternary-kernel": [],
            "roofline": ["1.0", "400", "", "", ""],
            "cliff-replay": ["/nonexistent/cliff.jsonl"], "ab33-replay": [""], "gpu-unlock": ["n"],
            "idle-hardware": [], "igpu-check": [], "npu-check": [],
            "second-gpu": [], "cpu-topology": [],
            "nvfp4-hints": ["NVIDIA GeForce RTX 5090", "12.0",
                            "Qwen3-30B-A3B-Q4_K_M.gguf", "Q4_K_M",
                            "Qwen3-30B-A3B-NVFP4.gguf", ""],
            "loop-plan": [self.model, ""], "loop-drafting": ["3", "y"],
            "memtruth": [self.model, ""], "output-labels": ["n", "", "", "", ""],
            "identity": [self.identity_a, self.identity_b],
            "tensor-split": [""], "launch-snippets": [],
            "optane-snapshot": [""], "optane-experts": [""],
            "idle-drafter": [], "export": [""], "diagnose": ["2"],
            "engine-recommender": [self.model], "speed-levers": [],
            "turboquant": [], "upgrade-stacker": ["llama.cpp", ""],
            "prompt-cache": [""], "reuse-hints": ["", "n", "", ""],
            "batch-tuning": ["", "", "", "n"], "time-to-answer": [""],
            "route": ["", "code", "256"],
            "reasoning-guard": ["4096", "100", "100", "0", "512"],
            "thinking-budget": ["", "", "", ""],
            "cold-experts": [self.model, "", ""], "cold-stream": [],
            "bandwidth-pool": [""], "bandwidth-runtime": [],
            "bench-engines": ["2", self.results, ""], "gguf-audit": [""],
            "weight-audit": [self.model], "weight-tune": [""],
            "snapshot-describe": [self.snap], "check": [""], "report": [""],
            "find-models": [], "autofit": [self.model, "16384", "14", "", ""],
            "cuda-runtime-check": [self.engine, ""],
            "speedcheck": [self.speedcheck_pairs, "decode_tps"],
            "rotate-logs": [], "describe": [], "once": [],
            "snapshot-verify": [""], "snapshot-speedup": ["15701", "145"],
            "snapshot-restore-proof": ["101, 102", "101, 999"],
            "ascend": [],
        }

    def test_every_expert_entry_is_listed_in_the_inputs(self):
        self.assertEqual(set(self.inputs()),
                         {fid for fid, _ in cli_ui.EXPERT_FEATURES})

    def test_every_expert_entry_normal_output_explains_os(self):
        from saint_observer import find_models, igpu_check, logrotate
        from saint_observer import npu_check, optane_experts, optane_snapshot
        plan = tui.make_oversized_plan()
        scan = find_models.ScanResult(models=[], hardware=tui.HW,
                                      searched=[], notes=[])
        for os_name in SYSTEMS:
            sensor = make_sensor(os_name)
            deps = cli_ui.CliUiDeps(plan_fn=lambda: plan, os_sensor=sensor,
                                    scan_fn=lambda dirs: scan,
                                    once_fn=lambda: print("one sample (injected)"))
            for fid, answers in self.inputs().items():
                with self.subTest(feature=fid, os=os_name):
                    out = io.StringIO()
                    ui = cli_ui.CliUi(
                        stdin=io.StringIO("".join(a + "\n" for a in answers)),
                        stdout=out, stderr=io.StringIO(), deps=deps,
                        is_tty=lambda: True)
                    if fid == "rotate-logs":
                        with mock.patch.object(logrotate.oslayer, "detect",
                                               return_value=sensor):
                            getattr(ui, "show_" + fid.replace("-", "_"))()
                    elif fid == "optane-snapshot":
                        with mock.patch.object(optane_snapshot, "report",
                                               lambda directory=None, sensor=None:
                                               optane_snapshot.build_report(
                                                   [{"name": "nvme1n1",
                                                     "model": "Optane"}],
                                                   sensor, directory)):
                            getattr(ui, "show_" + fid.replace("-", "_"))()
                    elif fid == "optane-experts":
                        with mock.patch.object(optane_experts, "report",
                                               lambda directory=None, sensor=None:
                                               optane_experts.build_report(
                                                   [{"name": "nvme1n1",
                                                     "model": "Optane"}],
                                                   sensor, directory)):
                            getattr(ui, "show_" + fid.replace("-", "_"))()
                    elif fid == "npu-check":
                        with mock.patch.object(npu_check, "report",
                                               lambda sensor=None:
                                               npu_check.build_report(sensor, [])):
                            getattr(ui, "show_" + fid.replace("-", "_"))()
                    elif fid == "cuda-runtime-check":
                        with mock.patch.object(
                                _cuda_runtime_menu(), "check",
                                side_effect=lambda engine,
                                alt_lib_dirs=(), runner=None, env=None: {
                                    "status": "ok", "engine": engine,
                                    "devices": [{"id": "CUDA0", "name": "Fake GPU",
                                                 "total_mib": 24576, "free_mib": 8192}],
                                    "system_cudart": None,
                                    "system_runtime_version": None,
                                    "driver_version": "550.54.15",
                                    "bundled": [], "fallback": None,
                                    "list_devices_output": ""}):
                            getattr(ui, "show_" + fid.replace("-", "_"))()
                    elif fid == "igpu-check":
                        with mock.patch.object(igpu_check, "report",
                                               lambda probe_result=None, sensor=None, probe_fn=None:
                                               igpu_check.build_report(
                                                   {"platform": "linux",
                                                    "gpus": []}, sensor)):
                            getattr(ui, "show_" + fid.replace("-", "_"))()
                    else:
                        getattr(ui, "show_" + fid.replace("-", "_"))()
                    assert_os_coverage(self, out.getvalue(), os_name)


if __name__ == "__main__":
    unittest.main()
