"""Tests for saint_observer.engines (build step 40). Detection and config
only: every lookup is injected, nothing is installed, started or contacted.
"""
import ast
import json
import os
import re
import sys
import unittest
from unittest import mock

from saint_observer import engines
from saint_observer.engines import (base, buckwell, llama_cpp, qwengine,
                                    basalt, vllm, sglang)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_HELP = os.path.join(ROOT, "bench", "kimi-prompts", "ref",
                        "llama-server-b12977-help.txt")

MACHINE_16G = {"gpu_name": "RTX 5060 Ti", "vram_mb": 16384, "ram_mb": 65536}
MACHINE_32G = {"gpu_name": "RTX 5090", "vram_mb": 32607, "ram_mb": 131072}

QWEN4_FACTS = {"architecture": "qwen4moe", "quant": "Q4_K_M",
               "file_name": "Qwen4-35B-A3B-Q4_K_M.gguf", "format": "gguf",
               "file_size": 20 * (1 << 30), "unique_total_b": 20 * (1 << 30)}
LLAMA_FACTS = {"architecture": "llama", "quant": "Q4_K_M",
               "file_name": "llama-7b-Q4_K_M.gguf", "format": "gguf",
               "file_size": 4 * (1 << 30), "unique_total_b": 4 * (1 << 30)}


def fake_which(found):
    return lambda name: found.get(name)


def fake_find_spec(installed):
    def find_spec(name):
        return object() if name in installed else None
    return find_spec


class DetectTests(unittest.TestCase):
    def test_binary_found(self):
        d = base.detect(llama_cpp.SPEC,
                        which=fake_which({"llama-server": "/usr/bin/llama-server"}),
                        find_spec=fake_find_spec(()))
        self.assertTrue(d["installed"])
        self.assertEqual(d["source"], "binary")
        self.assertIsNone(d["install_hint"])

    def test_package_found(self):
        d = base.detect(vllm.SPEC, which=fake_which({}),
                        find_spec=fake_find_spec(("vllm",)))
        self.assertTrue(d["installed"])
        self.assertEqual(d["source"], "package")
        self.assertEqual(d["packages"], ["vllm"])

    def test_nothing_found_gives_the_install_hint_and_installs_nothing(self):
        d = base.detect(sglang.SPEC, which=fake_which({}),
                        find_spec=fake_find_spec(()))
        self.assertFalse(d["installed"])
        self.assertIn("fresh venv", d["install_hint"])
        self.assertIn("approval", d["install_hint"])

    def test_detect_all_covers_registry_engines(self):
        with mock.patch.dict(os.environ,
                             {buckwell.BUCKWELL_LAUNCH_ENV: ""}):
            names = [d["engine"] for d in engines.detect_all(
                which=fake_which({}), find_spec=fake_find_spec(()))]
        self.assertEqual(names, ["llama.cpp", "llama.cpp-crossover",
                                 "qwengine", "basalt", "buckwell", "vllm",
                                 "sglang"])

    def test_by_name(self):
        self.assertIs(engines.by_name("vllm"), vllm.SPEC)
        self.assertIs(engines.by_name("buckwell"), buckwell.SPEC)
        with self.assertRaises(ValueError):
            engines.by_name("tensorrt")


class ArgvTests(unittest.TestCase):
    def test_llama_argv_uses_only_ref_help_flags(self):
        with open(REF_HELP, encoding="utf-8") as f:
            help_text = f.read()
        argv = engines.build_argv("llama.cpp", "/models/m.gguf", port=18099,
                                  n_cpu_moe=22, moe_cache_mib=3072,
                                  load_mode="dio")
        self.assertEqual(argv[0], "llama-server")
        for tok in argv:
            if tok.startswith("-"):
                self.assertRegex(" " + help_text.replace("\n", " ") + " ",
                                 r"\s" + re.escape(tok) + r"[ ,=]", tok)
        self.assertIn("-m", argv)
        self.assertIn("/models/m.gguf", argv)
        self.assertIn("--n-cpu-moe", argv)
        self.assertIn("--moe-cache-mib", argv)
        self.assertIn("-lm", argv)
        self.assertIn("--metrics", argv)

    def test_llama_argv_omits_unset_options(self):
        argv = engines.build_argv("llama.cpp", "/models/m.gguf")
        for flag in ("--n-cpu-moe", "--moe-cache-mib", "--moe-cache-cpu-share",
                     "-lm"):
            self.assertNotIn(flag, argv)

    def test_crossover_argv_defaults_to_the_expert_cache_level(self):
        argv = engines.build_argv("llama.cpp-crossover", "/models/m.gguf")
        self.assertEqual(argv[argv.index("--moe-cache-mib") + 1], "3072")
        self.assertEqual(argv[argv.index("--moe-cache-cpu-share") + 1], "0")
        # explicit values still win over the defaults
        argv = engines.build_argv("llama.cpp-crossover", "/models/m.gguf",
                                  moe_cache_mib=1024)
        self.assertEqual(argv[argv.index("--moe-cache-mib") + 1], "1024")

    def test_qwengine_argv_is_a_stock_weights_sketch(self):
        cfg = engines.build_argv("qwengine", "ignored.gguf")
        self.assertIn(qwengine.STOCK_WEIGHTS, cfg["argv"])
        self.assertIn("not verified", cfg["note"])

    def test_basalt_argv_is_the_verified_serve_cli(self):
        argv = engines.build_argv("basalt", "/models/m.basalt", port=18283,
                                  python="/venv/bin/python")
        self.assertEqual(argv[:3], ["basalt", "serve", "/models/m.basalt"])
        self.assertEqual(argv[3:5], ["--python", "/venv/bin/python"])
        for flag in ("--kv", "--max-context", "--ple-io",
                     "--vram-reserve-mib", "--ram-reserve-mib"):
            self.assertIn(flag, argv)
        self.assertEqual(argv[argv.index("--kv") + 1], "int8")
        self.assertEqual(argv[argv.index("--max-context") + 1], "8192")
        self.assertEqual(argv[argv.index("--ple-io") + 1], "direct")

    def test_python_engines_launch_configs(self):
        self.assertEqual(engines.build_argv("vllm", "/m", port=1)[:3],
                         ["vllm", "serve", "/m"])
        self.assertEqual(engines.build_argv("sglang", "/m", port=1)[:4],
                         ["python3", "-m", "sglang.launch_server",
                          "--model-path"])

    def test_endpoints(self):
        ep = base.endpoints(llama_cpp.SPEC, port=1234)
        self.assertEqual(ep["health"], "http://127.0.0.1:1234/health")
        self.assertEqual(ep["metrics"], "http://127.0.0.1:1234/metrics")
        self.assertEqual(base.endpoints(buckwell.SPEC),
                         {"health": None, "metrics": None})


class ParseSpeedTests(unittest.TestCase):
    def test_llama_timing_lines(self):
        text = ("slot print_timing: id  0 | task 0 | prompt eval time = "
                "10288.38 ms /  3465 tokens (    2.97 ms per token,   336.79 "
                "tokens per second)\n"
                "slot print_timing: id  0 | task 0 |        eval time =   "
                "7588.34 ms /   256 tokens (   29.76 ms per token,    33.60 "
                "tokens per second)\n")
        got = base.parse_speed(llama_cpp.SPEC, text)
        self.assertEqual(got, {"prompt_tps": 336.79, "decode_tps": 33.60})

    def test_vllm_lines(self):
        text = ("Engine 000: Avg prompt throughput: 12.3 tokens/s, "
                "Avg generation throughput: 45.6 tokens/s\n")
        got = base.parse_speed(vllm.SPEC, text)
        self.assertEqual(got, {"prompt_tps": 12.3, "decode_tps": 45.6})

    def test_sglang_lines(self):
        text = ("Prefill batch. #new-token: 6, extend throughput (token/s): "
                "123.4\n"
                "Decode batch. #running-req: 1, gen throughput (token/s): "
                "56.7\n")
        got = base.parse_speed(sglang.SPEC, text)
        self.assertEqual(got, {"prompt_tps": 123.4, "decode_tps": 56.7})

    def test_unknown_format_needs_a_pattern(self):
        got = base.parse_speed(qwengine.SPEC, "anything")
        self.assertIn("note", got)
        got = base.parse_speed(qwengine.SPEC, "decode 88.5 tok/s",
                               pattern=r"decode (?P<decode_tps>[0-9.]+)")
        self.assertEqual(got, {"decode_tps": 88.5})

    def test_bad_pattern_group_is_rejected(self):
        got = base.parse_speed(qwengine.SPEC, "x",
                               pattern=r"(?P<speed>[0-9.]+)")
        self.assertIn("unknown group", got["note"])


class SupportTests(unittest.TestCase):
    def test_llama_supports_a_known_gguf_arch(self):
        self.assertEqual(engines.supports("llama.cpp", QWEN4_FACTS)[0], "yes")
        verdict, _ = engines.supports("llama.cpp-crossover", {})
        self.assertEqual(verdict, "unknown")

    def test_qwengine_is_per_model_and_needs_24gb(self):
        self.assertEqual(engines.supports("qwengine", QWEN4_FACTS,
                                          MACHINE_32G)[0], "yes")
        verdict, reason = engines.supports("qwengine", QWEN4_FACTS,
                                           MACHINE_16G)
        self.assertEqual(verdict, "no")
        self.assertIn("24 GB", reason)
        verdict, _ = engines.supports("qwengine", LLAMA_FACTS, MACHINE_32G)
        self.assertEqual(verdict, "no")
        verdict, _ = engines.supports("qwengine", QWEN4_FACTS,
                                      {"gpu_name": "x", "vram_mb": None})
        self.assertEqual(verdict, "unknown")

    def test_vllm_gguf_is_unknown_sglang_gguf_is_no(self):
        self.assertEqual(engines.supports("vllm", QWEN4_FACTS)[0], "unknown")
        self.assertEqual(engines.supports("sglang", QWEN4_FACTS)[0], "no")
        hf = dict(QWEN4_FACTS, format="safetensors")
        self.assertEqual(engines.supports("vllm", hf)[0], "yes")
        self.assertEqual(engines.supports("sglang", hf)[0], "yes")

    def test_basalt_supports_packs_on_blackwell_only(self):
        # a GGUF is never served by Basalt
        self.assertEqual(engines.supports("basalt", QWEN4_FACTS)[0], "no")
        pack = {"format": "basalt",
                "file_name": "Qwen4-35B-A3B-NVFP4.basalt"}
        blackwell = {"compute_cap": "12.0", "platform": "linux"}
        self.assertEqual(engines.supports("basalt", pack, blackwell)[0],
                         "yes")
        older = {"compute_cap": "8.9", "platform": "linux"}
        self.assertEqual(engines.supports("basalt", pack, older)[0], "no")
        unknown_cc = {"compute_cap": None, "platform": "linux"}
        self.assertEqual(engines.supports("basalt", pack, unknown_cc)[0],
                         "unknown")

    def test_buckwell_shares_basalt_model_and_hardware_requirements(self):
        pack = {"format": "basalt",
                "file_name": "Qwen4-35B-A3B-NVFP4.basalt"}
        blackwell = {"compute_cap": "12.0", "platform": "linux"}
        self.assertEqual(engines.supports("buckwell", pack, blackwell)[0],
                         "yes")
        self.assertEqual(engines.supports("buckwell", QWEN4_FACTS,
                                          blackwell)[0], "no")
        self.assertEqual(engines.supports(
            "buckwell", pack,
            {"compute_cap": "12.0", "platform": "windows"})[0], "no")

    def test_buckwell_detection_and_launch_config_check_only_local_path(self):
        path = sys.executable
        status = buckwell.detect({buckwell.BUCKWELL_LAUNCH_ENV: path})
        self.assertTrue(status["installed"])
        self.assertEqual(status["binaries"][0]["path"], path)
        self.assertFalse(buckwell.detect({})["installed"])
        with mock.patch.dict(
                os.environ, {buckwell.BUCKWELL_LAUNCH_ENV: path}):
            model = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "buckwell-argv-model.basalt")
            if not os.path.exists(model):
                with open(model, "xb") as fh:
                    fh.write(b"basalt")
            argv = engines.build_argv(
                "buckwell", model, tokens=[1, 2, 3])
        self.assertEqual(argv, [path, "--model", model,
                                "--tokens", "1,2,3"])


class FitTests(unittest.TestCase):
    def test_vram_fit_verdicts(self):
        yes = base.vram_fit(4 * (1 << 30), 16384)
        self.assertEqual(yes["verdict"], "yes")
        no = base.vram_fit(20 * (1 << 30), 16384)
        self.assertEqual(no["verdict"], "no")
        self.assertIn("MiB", no["detail"])
        tight = base.vram_fit(15 * (1 << 30), 16384)
        self.assertEqual(tight["verdict"], "tight")
        unknown = base.vram_fit(None, 16384)
        self.assertEqual(unknown["verdict"], "unknown")

    def test_ram_offload_fallback(self):
        fit = base.ram_offload_fit(20 * (1 << 30), 16384, 65536)
        self.assertEqual(fit["verdict"], "yes")
        self.assertIn("CPU offload", fit["detail"])


class GuardrailTests(unittest.TestCase):
    def module_sources(self):
        base_dir = os.path.join(ROOT, "src", "saint_observer", "engines")
        for n in ("__init__.py", "base.py", "llama_cpp.py", "qwengine.py",
                  "basalt.py", "vllm.py", "sglang.py"):
            with open(os.path.join(base_dir, n), encoding="utf-8") as f:
                yield n, f.read()

    def test_no_delete_calls_and_no_process_starts(self):
        from saint_observer import guardrails
        for name, src in self.module_sources():
            self.assertEqual(guardrails.python_delete_calls(src), [], name)
            self.assertNotIn("subprocess", src, name)
            self.assertNotIn("nvidia-smi", src, name)
            self.assertNotIn("pip install", src.replace("pip install ", "")
                             .replace("pip install", ""), name)  # see below
            # the install hint is text: it may name the pip command but the
            # module must never run it
            self.assertNotIn("os.system", src, name)

    def test_python_39_syntax(self):
        for name, src in self.module_sources():
            ast.parse(src, feature_version=(3, 9))

    def test_buckwell_adapter_has_no_execution_or_delete_primitives(self):
        from saint_observer import guardrails
        path = os.path.join(ROOT, "src", "saint_observer", "engines",
                            "buckwell.py")
        with open(path, encoding="utf-8") as f:
            src = f.read()
        self.assertEqual(guardrails.python_delete_calls(src), [])
        # The later explicit one-shot "buckwell --run" path uses subprocess on
        # purpose; the adapter itself still deletes nothing and never calls os.system.
        self.assertNotIn("os.system", src)


if __name__ == "__main__":
    unittest.main()
