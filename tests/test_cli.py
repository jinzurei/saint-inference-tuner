"""CLI help, --version and describe manifest tests.

Each test uses a unique persistent working directory below TMPDIR; it is logged
and left in place, and the subprocesses do not touch real config or data.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
SUBCOMMANDS = ('run', 'once', 'check', 'report', 'rotate-logs', 'apply', 'rollback', 'gguf-audit', 'weight-audit', 'weight-tune', 'snapshot', 'reasoning-guard', 'thinking-budget', 'gpu-unlock', 'bench-engines', 'route', 'export-results', 'cold-experts', 'cold-stream', 'bandwidth-pool', 'bandwidth-runtime', 'roofline', 'find-models', 'autofit', 'cuda-runtime-check', 'speedcheck', 'ab33-replay', 'start', 'ui', 'findings', 'memory', 'diagnose', 'tune', 'basalt', 'os', 'idle-hardware', 'igpu-check', 'npu-check', 'second-gpu', 'tensor-split', 'optane-snapshot', 'cpu-topology', 'nvfp4-hints', 'loop-plan', 'loop-drafting', 'memtruth', 'output-labels', 'identity', 'optane-experts', 'idle-drafter', 'cliff-replay', 'profile-slow', 'profile-store', 'specdecode', 'draft-policy', 'spec-candidates', 'cost-model', 'spec-policy', 'spec-run', 'restart-manager', 'metrics-source', 'dio-check', 'headroom', 'time-to-answer', 'speed-levers', 'turboquant', 'upgrade-stacker', 'prompt-cache', 'reuse-hints', 'graph-bar', 'cache-miss-warning', 'cliff-sampler', 'batch-tuning', 'engine-catalog', 'check-updates', 'engines', 'ascend', 'studio', 'share', 'import', 'buckwell', 'engine-recommender', 'ternary-kernel', 'launch-snippets', 'cli-ui', 'describe')
TOP_FIELDS = ("schema_version", "program", "version", "subcommands", "environment",
              "files_written", "exit_codes", "engine_adapters", "safety")


def run_cli(*args, cwd=None):
    env = dict(os.environ, PYTHONPATH=SRC, PYTHONDONTWRITEBYTECODE="1")
    env["XDG_CONFIG_HOME"] = os.path.join(cwd or tempfile.gettempdir(), "noconf")
    return subprocess.run([sys.executable, "-m", "saint_observer.cli", *args],
                          capture_output=True, text=True, env=env, cwd=cwd, timeout=60,
                          check=False)


class HelpTests(unittest.TestCase):
    def setUp(self):
        path = tempfile.mkdtemp(prefix="saint-cli-test-",
                                dir=os.environ.get("TMPDIR",
                                                   tempfile.gettempdir()))
        print("PERSISTENT_CLI_TEST_TEMP_PATH=%s" % path, file=sys.stderr, flush=True)
        self.tmp = path

    def test_help_has_no_stale_usage_or_stray_command_line(self):
        for argv in (["--help"], ["report", "--help"]):
            self.assertNotIn("saint_report.py", run_cli(*argv, cwd=self.tmp).stdout)
        top = run_cli("--help", cwd=self.tmp).stdout
        self.assertNotIn("\n  <command>", top)
        self.assertIn("check", top)

    def test_top_help_lists_all_subcommands(self):
        for flag in ("--help", "-h"):
            p = run_cli(flag, cwd=self.tmp)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("usage:", p.stdout)
            for c in SUBCOMMANDS:
                self.assertIn(c, p.stdout)
            self.assertIn("examples:", p.stdout)
            self.assertNotIn("\u2014", p.stdout)

    def test_engine_recommender_help_and_manifest_flags(self):
        help_result = run_cli("engine-recommender", "--help", cwd=self.tmp)
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        self.assertIn("--technical", help_result.stdout)
        self.assertIn("speed ladder", help_result.stdout)

    def test_no_arguments_prints_help(self):
        p = run_cli(cwd=self.tmp)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("usage:", p.stdout)

    def test_each_subcommand_help(self):
        for c in SUBCOMMANDS:
            with self.subTest(command=c):
                p = run_cli(c, "--help", cwd=self.tmp)
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertIn("usage: saint-tuner " + c, p.stdout)
                self.assertIn("examples:", p.stdout)
                self.assertIn("saint-tuner " + c, p.stdout.split("examples:", 1)[1])
                self.assertNotIn("\u2014", p.stdout)

    def test_subcommand_help_shows_defaults(self):
        p = run_cli("run", "--help", cwd=self.tmp)
        self.assertIn("(default: 5.0)", p.stdout)
        p = run_cli("report", "--help", cwd=self.tmp)
        self.assertIn("(default: data)", " ".join(p.stdout.split()))

    def test_adapter_help_explains_unit_and_journal_os_limits(self):
        p = run_cli("check", "--help", cwd=self.tmp)
        text = " ".join(p.stdout.split())
        self.assertIn("Linux systemd user unit", text)
        self.assertIn("Windows services and macOS launchd are not inspected", text)
        self.assertIn("Windows and macOS have no systemd journal", text)
        self.assertIn("configure file:PATH there", text)

    def test_version(self):
        p = run_cli("--version", cwd=self.tmp)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout.strip(), "saint-tuner 0.2.1")

    def test_unknown_command_exits_2(self):
        p = run_cli("no-such-command", cwd=self.tmp)
        self.assertEqual(p.returncode, 2)

    def test_cpu_topology_usage_error_prints_feature_os_explanation(self):
        p = run_cli("cpu-topology", "--prio", "4", cwd=self.tmp)
        self.assertEqual(p.returncode, 2)
        self.assertIn("Saint detected", p.stderr)
        for system in ("Linux:", "Windows:", "macOS:"):
            self.assertIn(system, p.stderr)
        self.assertNotIn("\u2014", p.stderr)

    def test_cpu_topology_command_is_read_only_and_explains_platforms(self):
        p = run_cli("cpu-topology", cwd=self.tmp)
        self.assertEqual(p.returncode, 0, p.stderr)
        for expected in ("CPU topology and NUMA placement advice",
                         "Linux:", "Windows:", "macOS:",
                         "No speedup was measured or is claimed."):
            self.assertIn(expected, p.stdout)
        self.assertNotIn("\u2014", p.stdout)

    def test_report_without_data_exits_1(self):
        p = run_cli("report", "--date", "2000-01-01", cwd=self.tmp)
        self.assertEqual(p.returncode, 1)
        self.assertIn("no data", p.stderr)
        self.assertNotIn("Traceback", p.stderr)


class DescribeTests(unittest.TestCase):
    def setUp(self):
        path = tempfile.mkdtemp(prefix="saint-cli-test-",
                                dir=os.environ.get("TMPDIR",
                                                   tempfile.gettempdir()))
        print("PERSISTENT_CLI_TEST_TEMP_PATH=%s" % path, file=sys.stderr, flush=True)
        self.tmp = path

    def manifest(self):
        p = run_cli("describe", cwd=self.tmp)
        self.assertEqual(p.returncode, 0, p.stderr)
        return json.loads(p.stdout), p.stdout

    def test_describe_is_json_with_required_fields(self):
        m, _ = self.manifest()
        for f in TOP_FIELDS:
            self.assertIn(f, m)
        self.assertEqual(m["schema_version"], 1)
        self.assertEqual(m["program"], "saint-tuner")
        self.assertEqual(m["version"], "0.2.1")

    def test_describe_lists_every_subcommand_with_flag_fields(self):
        m, _ = self.manifest()
        self.assertEqual([s["name"] for s in m["subcommands"]], list(SUBCOMMANDS))
        for s in m["subcommands"]:
            self.assertTrue(s["help"])
            for f in s["flags"]:
                self.assertEqual(set(f), {"name", "type", "default", "required", "help"})
        report = next(s for s in m["subcommands"] if s["name"] == "report")
        date = next(f for f in report["flags"] if f["name"] == "--date")
        self.assertTrue(date["required"])

    def test_describe_engine_recommender_flags_and_exit_codes(self):
        manifest, _ = self.manifest()
        command = next(item for item in manifest["subcommands"]
                       if item["name"] == "engine-recommender")
        flags = {flag["name"]: flag for flag in command["flags"]}
        self.assertEqual(set(flags), {
            "model", "--recorded-results", "--json", "--technical",
            "--include-output-changing"})
        self.assertTrue(flags["model"]["required"])
        codes = {entry["code"]: entry["subcommands"]
                 for entry in manifest["exit_codes"]}
        self.assertIn("engine-recommender", codes[0])
        self.assertIn("engine-recommender", codes[2])

    def test_describe_specdecode_exit_codes(self):
        m, _ = self.manifest()
        codes = {entry["code"]: entry["subcommands"] for entry in m["exit_codes"]}
        self.assertIn("specdecode", codes[0])
        self.assertIn("specdecode", codes[2])
        self.assertIn("draft-policy", codes[0])
        self.assertIn("draft-policy", codes[2])
        self.assertIn("metrics-source", codes[0])
        self.assertIn("metrics-source", codes[2])

    def test_describe_draft_policy_flags(self):
        m, _ = self.manifest()
        command = next(s for s in m["subcommands"]
                       if s["name"] == "draft-policy")
        flags = {flag["name"]: flag for flag in command["flags"]}
        self.assertEqual(flags["--records"]["type"], "string")
        self.assertFalse(flags["--records"]["required"])
        self.assertEqual(flags["--min-gain-pct"]["default"], 3.0)

    def test_describe_identity_exit_codes_and_flags(self):
        m, _ = self.manifest()
        command = next(s for s in m["subcommands"] if s["name"] == "identity")
        flags = {flag["name"]: flag for flag in command["flags"]}
        self.assertEqual(set(flags), {"--baseline", "--candidate", "--technical"})
        self.assertIn("identity", {
            subcommand for entry in m["exit_codes"] if entry["code"] == 0
            for subcommand in entry["subcommands"]})
        self.assertIn("identity", {
            subcommand for entry in m["exit_codes"] if entry["code"] == 2
            for subcommand in entry["subcommands"]})

    def test_describe_metrics_source_flags(self):
        m, _ = self.manifest()
        command = next(s for s in m["subcommands"] if s["name"] == "metrics-source")
        self.assertEqual([flag["name"] for flag in command["flags"]],
                         ["--metrics-file", "--log-file", "--technical"])

    def test_describe_dio_check_exit_codes(self):
        m, _ = self.manifest()
        codes = {entry["code"]: entry["subcommands"] for entry in m["exit_codes"]}
        self.assertIn("dio-check", codes[0])
        self.assertIn("dio-check", codes[2])

    def test_describe_headroom_flags_and_exit_codes(self):
        m, _ = self.manifest()
        codes = {entry["code"]: entry["subcommands"] for entry in m["exit_codes"]}
        self.assertIn("headroom", codes[0])
        self.assertIn("headroom", codes[2])
        command = next(s for s in m["subcommands"] if s["name"] == "headroom")
        self.assertEqual(
            [flag["name"] for flag in command["flags"]],
            ["--free-vram", "--draft-weights", "--draft-kv",
             "--verify-buffer", "--safety-margin", "--direct-io",
             "--page-cache-churn", "--technical"])

    def test_describe_cuda_runtime_check_flags_and_exit_codes(self):
        manifest, _ = self.manifest()
        command = next(s for s in manifest["subcommands"]
                       if s["name"] == "cuda-runtime-check")
        self.assertEqual(
            [flag["name"] for flag in command["flags"]],
            ["--engine", "--bundled", "--technical"])
        codes = {entry["code"]: entry["subcommands"]
                 for entry in manifest["exit_codes"]}
        self.assertIn("cuda-runtime-check", codes[0])
        self.assertIn("cuda-runtime-check", codes[2])

    def test_describe_autofit_flags_and_exit_codes(self):
        manifest, _ = self.manifest()
        command = next(s for s in manifest["subcommands"]
                       if s["name"] == "autofit")
        self.assertEqual(
            [flag["name"] for flag in command["flags"]],
            ["--model", "--vram-mib", "--cap-gib",
             "--total-ram-mib", "--context", "--goal", "--big-moe",
             "--technical"])
        codes = {entry["code"]: entry["subcommands"]
                 for entry in manifest["exit_codes"]}
        self.assertIn("autofit", codes[0])
        self.assertIn("autofit", codes[2])

    def test_describe_speedcheck_flags_and_exit_codes(self):
        manifest, _ = self.manifest()
        command = next(s for s in manifest["subcommands"]
                       if s["name"] == "speedcheck")
        flags = {flag["name"]: flag for flag in command["flags"]}
        self.assertEqual(set(flags), {"--inputs", "--metric", "--technical"})
        self.assertFalse(flags["--inputs"]["required"])
        self.assertEqual(flags["--metric"]["default"], "decode_tps")
        codes = {entry["code"]: entry["subcommands"]
                 for entry in manifest["exit_codes"]}
        self.assertIn("speedcheck", codes[0])
        self.assertIn("speedcheck", codes[2])

    def test_describe_ab33_replay_positional_input_and_exit_codes(self):
        manifest, _ = self.manifest()
        command = next(s for s in manifest["subcommands"]
                       if s["name"] == "ab33-replay")
        self.assertEqual(command["flags"][0]["name"], "inputs")
        self.assertTrue(command["flags"][0]["required"])
        codes = {entry["code"]: entry["subcommands"]
                 for entry in manifest["exit_codes"]}
        self.assertIn("ab33-replay", codes[0])
        self.assertIn("ab33-replay", codes[2])
    def test_describe_spec_policy_flags_and_exit_codes(self):
        manifest, _ = self.manifest()
        command = next(s for s in manifest["subcommands"]
                       if s["name"] == "spec-policy")
        self.assertEqual([flag["name"] for flag in command["flags"]],
                         ["--inputs", "--json", "--technical"])
        codes = {entry["code"]: entry["subcommands"]
                 for entry in manifest["exit_codes"]}
        self.assertIn("spec-policy", codes[0])
        self.assertIn("spec-policy", codes[2])

    def test_describe_flag_help_has_defaults_expanded(self):
        _, out = self.manifest()
        self.assertNotIn("%(default)", out)

    def test_describe_environment_and_adapters(self):
        m, _ = self.manifest()
        env = {entry["name"]: entry for entry in m["environment"]}
        names = {e["name"] for e in m["environment"]}
        for n in ("SAINT_UNIT", "SAINT_SESSIONS_DIR", "SAINT_LAB_LOCK_FILE", "SAINT_SESSION_LABELS",
                  "XDG_CONFIG_HOME", "SAINT_DATA_DIR", "QWEN4_LOG_FILE"):
            self.assertIn(n, names)
        self.assertIn("Windows services and macOS launchd are not inspected",
                      env["SAINT_UNIT"]["meaning"])
        self.assertIn("Windows and macOS have no systemd journal",
                      env["SAINT_LOG_SOURCE"]["meaning"])
        self.assertIn("platform-specific defaults",
                      env["SAINT_STATE_DIR"]["meaning"])
        self.assertIn("session_source stays none",
                      env["SAINT_SESSIONS_DIR"]["meaning"])
        self.assertEqual([a["id"] for a in m["engine_adapters"]], ["llama-server-compatible"])
        ad = m["engine_adapters"][0]
        self.assertEqual(set(ad["verification"]), {"status", "date"})
        self.assertFalse(ad["read_only"])        # apply and rollback can write one drop-in, after an explicit y
        self.assertIn("explicit y", ad["writes"])
        self.assertEqual(ad["config"]["precedence"], ["flag", "environment", "adapter config file", "built-in default"])
        keys = [k["name"] for k in ad["config"]["keys"]]
        for k in ("backend", "unit", "health_path", "slots_path", "metrics_path", "extra_skip_paths", "log_source",
                  "timing_pattern", "timing_builtin", "required_metrics", "[metric_map]"):
            self.assertIn(k, keys)
        self.assertIn(4, [e["code"] for e in m["exit_codes"]])
        names = [e["name"] for e in m["environment"]]
        for v in ("SAINT_ADAPTER_CONF", "SAINT_LOG_SOURCE", "SAINT_METRIC_MAP", "SAINT_METRICS_PATH", "SAINT_EXTRA_SKIP_PATHS"):
            self.assertIn(v, names)
        self.assertNotIn("SAINT_ADAPTER", names)

    def test_describe_has_no_expanded_home_or_em_dash(self):
        _, out = self.manifest()
        self.assertNotIn(os.path.expanduser("~") + "/", out)
        self.assertNotIn("\u2014", out)


if __name__ == "__main__":
    unittest.main()
