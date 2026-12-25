"""CPU-only checks for the saint-spec C++ engine (items 22, 23, 24).

Compiles and runs engine/saint-spec/policy_test.cpp into a persistent folder under
$TMPDIR, checks source invariants (lossless default, shared SpecLoop, replay
accounting, decode return checks), and validates CLI flag parsing on built
binaries without loading any model or touching the GPU. Nothing is deleted.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ENGINE = os.path.join(ROOT, "engine", "saint-spec")
sys.path.insert(0, HERE)
import test_tmproot  # noqa: F401,E402

LLAMA_SRC = "/home/jin/saint-update2-20261210-1905/llama-loop-src"
BUILT_BINARIES = []


def _run(cmd, timeout=120):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _working_cxx():
    """Return a C++ compiler that can find the standard library headers."""
    seen = []
    for name in ("c++", "g++", "clang++"):
        cxx = shutil.which(name)
        if not cxx or cxx in seen:
            continue
        seen.append(cxx)
        probe = subprocess.run(
            [cxx, "-std=c++17", "-x", "c++", "-c", "-", "-o", os.devnull],
            input="#include <algorithm>\nint saint_cxx_probe;\n",
            capture_output=True, text=True, timeout=30)
        if probe.returncode == 0:
            return cxx
    return None


def read_engine(name):
    with open(os.path.join(ENGINE, name), encoding="utf-8") as f:
        return f.read()


class EngineSourceInvariants(unittest.TestCase):
    def test_cli_uses_shared_loop_and_defaults_to_lossless_k0(self):
        src = read_engine("saint-spec.cpp")
        self.assertIn("saint::SpecLoop engine(params, lp, err);", src)
        self.assertNotIn("while (n_predict <", src)
        self.assertIn('std::string mode = "fixed", out_path, kset_str = "0,1,2,3,4,5,7";', src)
        self.assertIn("int fixed_k = 0;", src)
        self.assertIn('j["changes_output"] = engine.changes_output_vs_no_draft();', src)
        self.assertIn("std::fopen(out_path.c_str(), \"wx\")", src)
        self.assertIn("common_token_to_piece(engine.ctx(), token, false)", src)

    def test_shared_loop_accounts_for_checkpoint_replays_and_decode_errors(self):
        src = read_engine("saint_loop.h")
        self.assertIn("SpecStepAccount acct;", src)
        self.assertIn("acct.record_verify((int) n_draft, (int) ids.size() - 1, true);", src)
        self.assertIn("sw.observe((double) acct.tokens, acct.k, pol.switch_t_k(acct.k), pol.step_time(0));", src)
        self.assertNotIn("!replay", src)
        self.assertIn("const int rc = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get());", src)
        self.assertIn("res.context_full = true;", src)

    def test_early_stop_trigger_and_off_state_fast_path(self):
        # The switch must fire when the policy parks at K=0 because drafting loses (switch_t_k),
        # probe windows must re-test drafting at the best K>0 (probe_k), and while the switch is
        # off the loop skips all drafter bookkeeping (dft_on / dft_synced resync on probe).
        src = read_engine("saint_loop.h")
        self.assertIn("sw.probing ? pol.probe_k()", src)
        self.assertIn("const bool dft_on = spec != nullptr && (lp.mode == \"fixed\" || sw.drafting());", src)
        self.assertIn("bool dft_synced = dft_feed;", src)
        self.assertIn("failed to resync draft model after early stop", src)
        policy = read_engine("saint_policy.h")
        self.assertIn("double best_draft_utility() const", policy)
        self.assertIn("int probe_k() const", policy)
        self.assertIn("double switch_t_k(int k) const", policy)

    def test_server_defaults_to_lossless_and_accepts_no_draft(self):
        src = read_engine("saint-spec-server.cpp")
        self.assertIn('std::string mode = "fixed", kset_str = "0,1,2,3,4,5,7";', src)
        self.assertIn("int fixed_k = 0;", src)
        self.assertIn('a == "--saint-no-draft"', src)
        self.assertIn('j["changes_output"] = engine.changes_output_vs_no_draft();', src)
        self.assertIn("repeat_penalty", src)
        self.assertIn("logit_bias", src)

    def test_server_rejects_malformed_max_tokens_in_both_endpoints(self):
        # Every present value must be an in-range integer; null and oversized
        # unsigned JSON integers must not fall back or overflow.
        src = read_engine("saint-spec-server.cpp")
        self.assertIn("max_tokens must be an integer >= 1", src)
        self.assertIn("static bool parse_max_tokens(", src)
        self.assertIn("value.is_number_unsigned()", src)
        self.assertEqual(src.count("parse_max_tokens(body, params.n_predict, max_tokens)"), 2)

    def test_engine_warns_when_fixed_k_is_clamped_to_n_max(self):
        src = read_engine("saint_loop.h")
        self.assertIn("exceeds --spec-draft-n-max", src)
        self.assertIn("clamping to", src)


class PolicyTestBinary(unittest.TestCase):
    def test_policy_test_compiles_and_passes(self):
        cxx = _working_cxx()
        if not cxx:
            self.skipTest("no C++ compiler available")
        work = tempfile.mkdtemp(prefix="saint-policy-test-")
        print("PERSISTENT_SPEC_ENGINE_TEST_DIR=%s" % work, file=sys.stderr, flush=True)
        binary = os.path.join(work, "policy_test")
        cp = _run([cxx, "-std=c++17", "-O2", "-Wall", "-Wextra",
                   "-I", ENGINE, os.path.join(ENGINE, "policy_test.cpp"), "-o", binary])
        self.assertEqual(cp.returncode, 0, cp.stderr)
        run = _run([binary])
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("policy_test: all passed", run.stdout)


@unittest.skipUnless(os.path.exists(os.path.join(LLAMA_SRC, "bld", "bin", "libllama.so.1.1.0")),
                     "llama-loop-src prebuilt libraries not present")
class EngineCliValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = tempfile.mkdtemp(prefix="saint-engine-cli-")
        print("PERSISTENT_SPEC_ENGINE_CLI_DIR=%s" % work, file=sys.stderr, flush=True)
        cls.bin_dir = os.path.join(work, "bin")
        os.makedirs(cls.bin_dir)
        env = dict(os.environ, TMPDIR=work)
        for script, out in (("build.sh", "saint"), ("build-server.sh", "server")):
            target = os.path.join(cls.bin_dir, out)
            cp = subprocess.run(["bash", os.path.join(ENGINE, script), target],
                                capture_output=True, text=True, timeout=180, env=env)
            if cp.returncode != 0:
                raise AssertionError("%s failed: %s" % (script, cp.stderr))
            BUILT_BINARIES.append(os.path.join(target, "saint-spec" if out == "saint" else "saint-spec-server"))
        cls.saint = BUILT_BINARIES[-2]
        cls.server = BUILT_BINARIES[-1]

    def test_cli_rejects_bad_saint_flags_before_model_load(self):
        for args, expected in (
            (["--saint-k", "abc"], "--saint-k needs an integer"),
            (["--saint-k", "-2"], "--saint-k must be >= 0"),
            (["--saint-mode"], "--saint-mode needs a value"),
            (["--saint-mode", "turbo"], "--saint-mode must be adaptive or fixed"),
            (["--saint-k-set", "0,abc"], "--saint-k-set needs a comma list of integers"),
            (["--saint-dump-logits", "-1"], "--saint-dump-logits position must be an integer >= 0"),
        ):
            with self.subTest(args=args):
                cp = _run([self.saint] + args)
                self.assertEqual(cp.returncode, 1)
                self.assertIn(expected, cp.stderr)

    def test_server_rejects_bad_port_and_flags(self):
        for args, expected in (
            (["--saint-port", "99999"], "--saint-port needs an integer in 1..65535"),
            (["--saint-port"], "--saint-port needs a value"),
            (["--saint-k", "two"], "--saint-k needs an integer"),
        ):
            with self.subTest(args=args):
                cp = _run([self.server] + args)
                self.assertEqual(cp.returncode, 1)
                self.assertIn(expected, cp.stderr)


if __name__ == "__main__":
    unittest.main()
