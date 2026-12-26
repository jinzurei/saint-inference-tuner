"""Console entry point: saint-tuner (alias: saint-observer).

Subcommands: run, once, check, report, rotate-logs, apply, rollback, gguf-audit, weight-audit, weight-tune, route, export-results, snapshot, reasoning-guard, thinking-budget, gpu-unlock, bench-engines, graph-bar, cold-experts, cold-stream, bandwidth-pool, bandwidth-runtime, roofline, find-models, autofit, speedcheck, ab33-replay, start, ui, findings, memory, diagnose, tune, basalt, describe, os, idle-hardware, igpu-check, npu-check, idle-drafter, second-gpu, tensor-split, cpu-topology, nvfp4-hints, loop-plan, loop-drafting, memtruth, output-labels, identity, optane-snapshot, optane-experts, cliff-replay, profile-slow, profile-store, specdecode, restart-manager, metrics-source, dio-check, headroom, draft-policy, spec-candidates, cost-model, spec-policy, spec-run, time-to-answer, speed-levers, turboquant, upgrade-stacker, prompt-cache, reuse-hints, batch-tuning, engine-catalog, check-updates, engines, ternary-kernel, launch-snippets, buckwell, cli-ui, cuda-runtime-check, ascend, studio. Run "saint-tuner <command> --help"
for a command's flags, defaults and examples, or "saint-tuner describe" for a JSON manifest.
"""
import argparse
import contextlib
import io
import json
import os
import sys

from . import __version__, adapters
from .branding import PRODUCT_NAME
from .knobs import SPEC_TYPES


class _SaintParser(argparse.ArgumentParser):
    """ArgumentParser that prints the feature's OS explanation on a usage error."""

    _saint_argv = None
    _saint_notes_printed = False

    def parse_known_args(self, args=None, namespace=None):
        if args is None:
            args = sys.argv[1:]
        # Subparsers see only the remaining arguments. Keep the original list
        # from the top-level parse so the command name is still available.
        if type(self)._saint_argv is None or self.prog.count(" ") == 0:
            type(self)._saint_argv = list(args)
        return super().parse_known_args(args, namespace)

    def error(self, message):
        already = getattr(sys, "_saint_usage_notes_printed", False) or type(self)._saint_notes_printed
        if not already:
            notes = usage_error_os_notes(type(self)._saint_argv or [])
            if notes:
                print(notes, file=sys.stderr)
        type(self)._saint_notes_printed = False
        sys._saint_usage_notes_printed = False
        super().error(message)


class _Fmt(argparse.RawDescriptionHelpFormatter):
    """Raw description and epilog; lists the subcommands without a separate metavar line."""
    def _format_action(self, action):
        if isinstance(action, argparse._SubParsersAction):
            return "".join(self._format_action(a) for a in action._get_subactions())
        return super()._format_action(action)


def add_adapter_arguments(p):
    """Adapter settings shared by run, once and check. Precedence: flag, environment, adapter config file, default."""
    g = p.add_argument_group("adapter settings (flag > environment > adapter config file > built-in default)")
    g.add_argument("--adapter-config", default=None, metavar="PATH",
                   help="adapter config file (default: $SAINT_ADAPTER_CONF, else ~/.config/saint-inference-tuner/adapter.conf if it exists)")
    g.add_argument("--backend", default=None, metavar="URL",
                   help="server base URL (default: $SAINT_BACKEND or http://127.0.0.1:18080)")
    g.add_argument("--unit", default=None, metavar="UNIT",
                   help="Linux systemd user unit to watch; Windows services and macOS launchd are not inspected, so status only warns there (default: $SAINT_UNIT or qwen4.service)")
    g.add_argument("--log-source", default=None, metavar="SOURCE",
                   help="timing source: Linux systemd journal or file:PATH; Windows and macOS have no systemd journal, so configure file:PATH there (default: $SAINT_LOG_SOURCE, else the default log file)")
    g.add_argument("--metrics-path", default=None, metavar="PATH",
                   help="metrics path, query string allowed (default: $SAINT_METRICS_PATH or /metrics)")
    g.add_argument("--extra-skip-path", action="append", default=None, metavar="PATH",
                   help="a path that is never requested, added to the built-in skip list; repeatable (also $SAINT_EXTRA_SKIP_PATHS)")

SNAPSHOT_EXAMPLES = """examples:
  saint-tuner snapshot save --url http://127.0.0.1:18080 --filename long.bin
  saint-tuner snapshot restore --filename long.bin
  saint-tuner snapshot describe --file /path/to/long.bin
  saint-tuner snapshot speedup --cold-ms 15701 --warm-ms 145
  saint-tuner snapshot restore-proof --original "101,102,103" --restored "101,102,103"
"""
REASONING_GUARD_EXAMPLES = """examples:
  saint-tuner reasoning-guard --n-ctx 8192 --prompt-tokens 4000 --reasoning-tokens 3000
"""
GPU_UNLOCK_EXAMPLES = """examples:
  saint-tuner gpu-unlock
  saint-tuner gpu-unlock --i-accept-the-risk --power-limit 160
"""
IDLE_HARDWARE_EXAMPLES = """examples:
  saint-tuner idle-hardware
  saint-tuner idle-hardware --json
"""
NPU_CHECK_EXAMPLES = """examples:
  saint-tuner npu-check
"""
IGPU_CHECK_EXAMPLES = """examples:
  saint-tuner igpu-check
"""
SECOND_GPU_EXAMPLES = """examples:
  saint-tuner second-gpu
  saint-tuner second-gpu --json
"""
OPTANE_SNAPSHOT_EXAMPLES = """examples:
  saint-tuner optane-snapshot
  saint-tuner optane-snapshot /var/lib/llama-server/slot-cache
"""
OPTANE_EXPERTS_EXAMPLES = """examples:
  saint-tuner optane-experts
  saint-tuner optane-experts /var/lib/cold-experts
"""

IDLE_DRAFTER_EXAMPLES = """examples:
  saint-tuner idle-drafter
"""

SPEED_LEVERS_EXAMPLES = """examples:
  saint-tuner speed-levers
  saint-tuner speed-levers --json
"""

TURBOQUANT_EXAMPLES = """examples:
  saint-tuner turboquant
  saint-tuner turboquant --json
"""

UPGRADE_STACKER_EXAMPLES = """examples:
  saint-tuner upgrade-stacker --engine llama.cpp
  saint-tuner upgrade-stacker --engine llama.cpp-crossover --methods prefix_reuse,speculative_drafting
  saint-tuner upgrade-stacker --engine qwengine --json
"""

PROMPT_CACHE_EXAMPLES = """examples:
  saint-tuner prompt-cache --prompt "system prompt question one" --prompt "system prompt question two"
  saint-tuner prompt-cache --prompt-file recent-prompts.txt
  saint-tuner prompt-cache --prompt-file recent-prompts.txt --restarts-seen 2 --json
"""

BATCH_TUNING_EXAMPLES = """examples:
  saint-tuner batch-tuning --p-cores 6 --e-cores 8 --offload cpu_experts
  saint-tuner batch-tuning --offload gpu
  saint-tuner batch-tuning --p-cores 6 --e-cores 8 --offload partial --json
"""

ENGINE_CATALOG_EXAMPLES = """examples:
  saint-tuner engine-catalog
  saint-tuner engine-catalog ~/models/model.gguf
  saint-tuner engine-catalog --json
"""

BUCKWELL_EXAMPLES = """examples:
  saint-tuner buckwell
  saint-tuner buckwell --model PATH --tokens 1,2,3 --max-new 32
  saint-tuner buckwell --model PATH --tokens 1,2,3 --max-new 32 --kv int8 --seed 7
  saint-tuner buckwell --model PATH --tokens 1,2,3 --max-new 32 --run
  saint-tuner buckwell --model PATH --tokens 1,2,3 --max-new 32 --matched-plan --reproducible
  saint-tuner buckwell --model PATH --tokens 1,2,3 --json
"""

ASCEND_EXAMPLES = """examples:
  saint-tuner ascend
  saint-tuner ascend --model ~/models/model.gguf
  saint-tuner ascend --goal ssd-moe --big-moe --context 8192
  saint-tuner autofit --model ~/models/model.gguf --vram-mib 16384 --cap-gib 14 --goal ssd-moe
  saint-tuner ascend --dirs ~/models --json
  saint-tuner ascend --technical
  saint-tuner ascend --model ~/models/model.gguf --active-gib 2.0 --measured-tps 40
  saint-tuner ascend --dry-run
  saint-tuner ascend --no-prompt
  saint-tuner ascend --launch
  saint-tuner ascend --no-progress
  saint-tuner ascend --full
  saint-tuner ascend --yes
  saint-tuner ascend --yes --apply-dir ~/.config/saint-tuner/ascend
"""

SHARE_EXAMPLES = """examples:
  saint-tuner share --model ~/models/model.gguf
  saint-tuner share --no-plan --context 8192 --memory-cap-gib 13
  saint-tuner share --include-hardware --qr
  saint-tuner share --kv-type q8_0 --json
  saint-tuner share --card
  saint-tuner share --card --card-title "16GB MoE Daily"
"""

IMPORT_EXAMPLES = """examples:
  saint-tuner import SAINT1-eyJjIjoxNjM4NH0-01234567
  saint-tuner import ./friend-code.txt
  saint-tuner import SAINT1-eyJjIjoxNjM4NH0-01234567 --json --qr
"""

ENGINE_RECOMMENDER_EXAMPLES = """examples:
  saint-tuner engine-recommender ~/models/model.gguf
  saint-tuner engine-recommender ~/models/model.gguf --technical
  saint-tuner engine-recommender ~/models/model.gguf --json
  saint-tuner engine-recommender ~/models/model.gguf --recorded-results results.json
"""

SPEC_POLICY_EXAMPLES = """examples:
  saint-tuner spec-policy --inputs policy-observations.json
  saint-tuner spec-policy --inputs policy-observations.json --json
"""

OS_EXAMPLES = """examples:
  saint-tuner os
  saint-tuner os --json
"""
BENCH_ENGINES_EXAMPLES = """examples:
  saint-tuner bench-engines --list
  saint-tuner bench-engines --results runs.json --baseline llama-server
"""
ROUTE_EXAMPLES = """examples:
  saint-tuner route --workload code --max-tokens 512
  saint-tuner route --config warm-pair.json --workload prose --json
  saint-tuner route --workload code --max-tokens 512 --down long-draft
"""

EXPORT_EXAMPLES = """examples:
  saint-tuner export-results measurement.json
  saint-tuner export-results measurement.json --out results-2026-12-11.md --format md --private myhostname
"""

COLD_EXPERTS_EXAMPLES = """examples:
  saint-tuner cold-experts --model ~/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf
  saint-tuner cold-experts --model model.gguf --vram-free-mib 4000 --ram-free-mib 40000 --json
"""

COLD_STREAM_EXAMPLES = """examples:
  saint-tuner cold-stream
  saint-tuner cold-stream --json
"""

BANDWIDTH_POOL_EXAMPLES = """examples:
  saint-tuner bandwidth-pool
  saint-tuner bandwidth-pool --pcie-gen 4 --pcie-lanes 8 --vram-budget-mib 4000 --json
"""

BANDWIDTH_RUNTIME_EXAMPLES = """examples:
  saint-tuner bandwidth-runtime
"""

FINDINGS_EXAMPLES = """examples:
  saint-tuner findings
  saint-tuner findings --json
  saint-tuner findings --check /path/to/repo
"""

MEMORY_EXAMPLES = """examples:
  saint-tuner memory
  saint-tuner memory --model ~/models/Qwen4-35B-A3B-NVFP4.basalt
  saint-tuner memory --set 13.5
  saint-tuner memory --reset
"""

DIAGNOSE_EXAMPLES = """examples:
  saint-tuner diagnose
  saint-tuner diagnose --json
  saint-tuner diagnose --fix memory_cap_low
"""

TUNE_EXAMPLES = """examples:
  saint-tuner tune basalt --pack ~/models/Qwen4-35B-A3B-NVFP4.basalt
  saint-tuner tune basalt --knobs adapt-swaps,adapt-decay --reps 5
  saint-tuner tune basalt --apply
  saint-tuner tune llamacpp --dry-run
  saint-tuner tune llamacpp --model ~/models/qwen4/model.gguf --technical
  saint-tuner tune llamacpp --model ~/models/qwen4/model.gguf --reps 3 --max-new 256
"""

BASALT_EXAMPLES = """examples:
  saint-tuner basalt show
  saint-tuner basalt set adapt-swaps 256
  saint-tuner basalt reset adapt-swaps
"""

ROOFLINE_EXAMPLES = """examples:
  saint-tuner roofline --active-gib 2.0 --gpu "NVIDIA GeForce RTX 5060 Ti" --measured-tps 63
  saint-tuner roofline --active-gib 2.0 --bandwidth-gbs 448 --measured-tps 40 --json
  saint-tuner roofline --acceptance 0.45 --draft-cost 0.2 --draft-k 3
"""

NVFP4_HINTS_EXAMPLES = """examples:
  saint-tuner nvfp4-hints --gpu-name "NVIDIA GeForce RTX 5090" --compute-capability 12.0 --model-file Qwen3-30B-A3B-Q4_K_M.gguf --quant Q4_K_M --published-nvfp4 Qwen3-30B-A3B-NVFP4.gguf
  saint-tuner nvfp4-hints --gpu-name "NVIDIA RTX 6000 Blackwell" --compute-capability 10.0 --model-file Qwen3-30B-A3B-Q4_K_M.gguf --quant Q4_K_M --json
"""

LOOP_PLAN_EXAMPLES = """examples:
  saint-tuner loop-plan /models/looped.gguf
  saint-tuner loop-plan /models/looped.gguf --engine-log engine.log
  saint-tuner loop-plan /models/looped.gguf --engine-log engine.log --json
"""

LOOP_DRAFTING_EXAMPLES = """examples:
  saint-tuner loop-drafting --gguf /models/looped.gguf
  saint-tuner loop-drafting --looped
  saint-tuner loop-drafting --inputs pass-agreement.json --json
"""

MEMTRUTH_EXAMPLES = """examples:
  saint-tuner memtruth --model /models/looped.gguf
  saint-tuner memtruth --model /models/looped.gguf --log-file engine.log
  saint-tuner memtruth --model /models/looped.gguf --log-file engine.log --json
"""

OUTPUT_LABELS_EXAMPLES = """examples:
  saint-tuner output-labels
  saint-tuner output-labels --include-output-changing
  saint-tuner output-labels --include-output-changing --baseline-tokens "101,102,103" --candidate-tokens "101,102,999" --json
"""

FIND_MODELS_EXAMPLES = """examples:
  saint-tuner find-models
  saint-tuner find-models --dirs /data/models --json
  saint-tuner find-models --max-depth 3
"""

START_EXAMPLES = """examples:
  saint-tuner start
  saint-tuner start --expert --model ~/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf
  saint-tuner start --apply --yes
"""

UI_EXAMPLES = """examples:
  saint-tuner cli-ui
  saint-tuner studio
  saint-tuner ui --port 9000
"""

STUDIO_EXAMPLES = """examples:
  saint-tuner studio
  saint-tuner studio --model ~/models/model.gguf --summary
  saint-tuner studio --model ~/models/moe.gguf --moe --context 8192 --cpu-layers 14 --json
  saint-tuner studio --model ~/models/dense.gguf --dense --gpu-layers 28 --export-spec
  saint-tuner studio --include-hardware --qr --summary
"""

CLI_UI_EXAMPLES = """examples:
  saint-tuner cli-ui
  saint-tuner cli-ui --dirs ~/models
  saint-tuner cli-ui --model ~/models/Qwen4-35B-A3B-Q4_K_M.gguf
"""

LAUNCH_SNIPPETS_EXAMPLES = """examples:
  saint-tuner launch-snippets
"""


def _ex(text, prog):
    """Examples text with the invoked program name."""
    return text.replace("saint-tuner", prog)


def prog_name():
    """Invoked command name when it is one of the installed commands, else saint-tuner."""
    base = os.path.basename(sys.argv[0] or "")
    return base if base in ("saint-tuner", "saint-observer") else "saint-tuner"


TOP_DESCRIPTION = """Saint (v0.2.0): terminal-native multi-engine, multi-OS tool for local inference.

Run saint or Saint on a terminal to open the interactive terminal menu (Auto-Ascend,
Custom Build Studio via 'saint studio', and offline Import and Inspect via 'saint import').
When stdin or stdout is not a terminal, bare saint prints this CLI help and exits.
Multi-engine: Saint recommends and checks engines through the engine recommender, the
engine catalog and the engine adapters, not only llama.cpp. Linux is verified live; runnable macOS and Windows commands are built and unit-tested, with live GPU benchmarks post-release, and Saint says so.
Saint changes no engine setting without your explicit approval each time; every change is logged and reversible.
The observer, check and report never send inference requests and never reconfigure or restart the engine;
the observer and check read only the engine's read-only HTTP endpoints (/health, /slots, /metrics) and local
OS and log sources, and report reads only the observer's files.
Only apply sends inference (its fixed test prompt), and only after an explicit y on the terminal.
"""

TOP_EXAMPLES = """examples:
  saint-tuner run --interval 5 --duration 120
  saint-tuner once
  saint-tuner check --backend http://127.0.0.1:18080
  saint-tuner report --date 2026-12-08
  saint-tuner apply --adapter-config ~/.config/saint-inference-tuner/adapter.conf
  saint-tuner rollback
  saint-tuner describe
  saint-tuner launch-snippets
  saint-tuner buckwell --model PATH --tokens 1,2,3
"""

RUN_EXAMPLES = """examples:
  saint-tuner run
  saint-tuner run --interval 5 --duration 120 --gpu
  saint-tuner run --adapter-config ~/.config/saint-inference-tuner/adapter.conf
"""

ONCE_EXAMPLES = """examples:
  saint-tuner once
"""


GGUF_AUDIT_EXAMPLES = """examples:
  saint-tuner gguf-audit ~/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf
  saint-tuner gguf-audit model.gguf --pin 0123abcd...64 hex chars... --json
  saint-tuner gguf-audit model.gguf --no-hash --row-pins trusted-rows.json
"""



def usage_error_os_notes(argv):
    """Return the existing per-feature OS explanation for a command-line usage error."""
    argv = list(argv or [])
    command = None
    for token in argv:
        if token.startswith("-"):
            continue
        command = token
        break
    try:
        from . import oslayer
        if command in ("npu-check", "igpu-check", "cpu-topology", "nvfp4-hints",
                       "loop-plan", "loop-drafting", "output-labels", "identity", "headroom", "draft-policy", "cost-model", "autofit", "spec-candidates", "speedcheck", "ab33-replay", "spec-policy", "reuse-hints", "graph-bar", "cuda-runtime-check", "ascend", "studio", "share", "import"):
            sensor = oslayer.detect(which=lambda _name: None,
                                    read_text=lambda _path: None,
                                    run=lambda _argv: None)
        else:
            sensor = oslayer.detect()
    except Exception:
        sensor = {"os": "unknown", "features": {}}

    def joined(lines):
        if isinstance(lines, str):
            return lines
        return "\n".join(lines)

    try:
        if command == "report":
            from . import report
            return joined(report.os_notes(sensor))
        if command == "rotate-logs":
            from . import logrotate
            return logrotate.os_explanation(sensor)
        if command == "cliff-replay":
            from . import cliff_warning
            return joined(cliff_warning.replay_os_notes(sensor))
        if command == "cold-experts":
            from . import cold_expert_tuner
            return joined(cold_expert_tuner.os_notes(sensor))
        if command == "cold-stream":
            from . import cold_stream
            return cold_stream.os_explanation(sensor)
        if command == "route":
            from . import warm_router
            return joined(oslayer.engine_notes(sensor, warm_router.ROUTE_OS_FEATURES)) + "\n" + warm_router.os_explanation(sensor)
        if command == "reasoning-guard":
            from . import reasoning_guard
            return joined(oslayer.engine_notes(sensor, reasoning_guard.REASONING_GUARD_OS_FEATURES)) + "\n" + reasoning_guard.os_explanation(sensor)
        if command == "thinking-budget":
            from . import thinking_budget_cmd
            return thinking_budget_cmd.os_explanation(sensor)
        if command == "roofline":
            from . import roofline_cmd
            return joined(roofline_cmd.os_notes(sensor))
        if command == "bandwidth-pool":
            from . import bandwidth_pool
            return joined(bandwidth_pool.os_notes(sensor))
        if command == "bandwidth-runtime":
            from . import bandwidth_runtime
            return bandwidth_runtime.os_explanation(sensor)
        if command == "bench-engines":
            return joined(oslayer.engine_notes(sensor))
        if command == "export-results":
            from . import results_export
            return results_export.os_notes_text(sensor)
        if command == "profile-slow":
            from . import profile_slow
            return joined(oslayer.engine_notes(sensor, profile_slow.PROFILE_SLOW_OS_FEATURES)) + "\n" + profile_slow.os_explanation(sensor)
        if command == "profile-store":
            from . import profile_store_cli
            return profile_store_cli.os_explanation(
                sensor.get("os") if isinstance(sensor, dict) else None)
        if command == "restart-manager":
            from . import restart_manager_cli
            return restart_manager_cli.os_explanation(sensor)
        if command == "specdecode":
            from . import specdecode_cli
            return (specdecode_cli.missing_files_message() + "\n"
                    + specdecode_cli.os_explanation(sensor))
        if command == "metrics-source":
            from . import metrics_source_cli
            return (metrics_source_cli.missing_files_message() + "\n"
                    + metrics_source_cli.fallback_paths_text() + "\n"
                    + metrics_source_cli.os_explanation(sensor))
        if command == "dio-check":
            from . import dio_check_cli
            return (dio_check_cli.missing_measurements_message() + "\n"
                    + dio_check_cli.os_explanation(sensor))
        if command == "headroom":
            from . import headroom_cli
            return headroom_cli.os_explanation(sensor)
        if command == "memory":
            from . import memory_cap
            return joined(oslayer.engine_notes(sensor, memory_cap.MEMORY_OS_FEATURES))
        if command == "diagnose":
            from . import diagnose
            return joined(oslayer.engine_notes(sensor, diagnose.DIAGNOSE_OS_FEATURES))
        if command == "find-models":
            from . import find_models
            return joined(oslayer.engine_notes(sensor, find_models.FIND_MODELS_OS_FEATURES))
        if command == "speed-levers":
            from . import speed_levers
            return joined(speed_levers.os_notes(sensor))
        if command == "turboquant":
            from . import turboquant
            return turboquant.os_explanation(sensor) + "\n" + joined(oslayer.engine_notes(sensor, turboquant.OS_FEATURES))
        if command == "upgrade-stacker":
            from . import upgrade_stacker_cli
            return upgrade_stacker_cli.os_explanation(sensor)
        if command == "prompt-cache":
            from . import prompt_cache
            return prompt_cache.os_explanation(sensor) + "\n" + joined(oslayer.engine_notes(sensor, prompt_cache.OS_FEATURES))
        if command == "reuse-hints":
            from . import reuse_hints_cli
            return reuse_hints_cli.os_explanation(sensor)
        if command == "graph-bar":
            from . import graph_bar_cli
            return graph_bar_cli.os_explanation(sensor)
        if command in ("cache-miss-warning", "cliff-sampler"):
            from . import cliff_cli
            return cliff_cli.os_explanation(sensor)
        if command == "batch-tuning":
            from . import batch_tuning
            return batch_tuning.os_explanation(sensor)
        if command == "tensor-split":
            from . import tensor_split_cli
            return "\n".join(tensor_split_cli.os_explanation(tensor_split_cli.os_sensor_without_gpu_probe(sensor)))
        if command == "engine-catalog":
            return joined(oslayer.engine_notes(sensor))
        if command in ("check-updates", "engines"):
            return joined([oslayer.detected_os_phrase(sensor)]
                          + list(oslayer.engine_notes(sensor)))
        if command == "ascend":
            return joined(oslayer.engine_notes(sensor))
        if command == "studio":
            from . import terminal_studio
            return joined(terminal_studio.os_studio_notes(sensor))
        if command in ("share", "import"):
            return joined([oslayer.detected_os_phrase(sensor)] + list(oslayer.engine_notes(sensor)))
        if command == "buckwell":
            return joined(oslayer.engine_notes(sensor, ("basalt",)))
        if command == "engine-recommender":
            return joined(oslayer.engine_notes(sensor))
        if command in ("gguf-audit",):
            from . import gguf_audit, osport
            return joined(gguf_audit.os_notes(sensor.get("os", "unknown") if isinstance(sensor, dict) else "unknown"))
        if command == "weight-audit":
            from . import weight_audit
            platform = sensor.get("os", "unknown") if isinstance(sensor, dict) else "unknown"
            return weight_audit.os_explanation(platform)
        if command == "weight-tune":
            from . import weight_tune
            platform = sensor.get("os", "unknown") if isinstance(sensor, dict) else "unknown"
            return weight_tune.os_explanation(platform)
        if command == "time-to-answer":
            from . import time_to_answer_cmd
            return time_to_answer_cmd.os_explanation(sensor)
        if command == "ternary-kernel":
            from . import ternary_kernel
            return ternary_kernel.os_explanation(sensor)
        if command == "launch-snippets":
            from . import launch_snippets
            return launch_snippets.os_explanation(sensor)
        if command == "check":
            from . import check
            return joined(check.os_notes(sensor))
        if command in ("run", "once"):
            from . import observer
            return joined(observer.os_support_notes(sensor))
        if command in ("apply", "rollback"):
            return joined(oslayer.engine_notes(sensor, ("systemd_dropin_settings",)))
        if command in ("tune", "basalt"):
            return joined(oslayer.engine_notes(sensor, ("basalt",)))
        if command in ("start", "cli-ui"):
            from . import guided_start
            return joined(oslayer.engine_notes(sensor, guided_start.GUIDED_OS_FEATURES))
        if command == "findings":
            from . import update2_findings
            return joined(oslayer.engine_notes(sensor, update2_findings.FINDINGS_OS_FEATURES))
        if command == "gpu-unlock":
            from . import gpu_unlock
            return joined(gpu_unlock.os_gate(sensor)["lines"])
        if command == "idle-hardware":
            from . import idle_hardware
            return joined(idle_hardware._os_notes(sensor))
        if command == "igpu-check":
            return joined(oslayer.engine_notes(sensor, ("idle_hardware_probe",)))
        if command == "npu-check":
            return joined(oslayer.engine_notes(sensor, ("npu_check",)))
        if command == "optane-snapshot":
            from . import optane_snapshot
            return joined(optane_snapshot.os_notes(sensor))
        if command == "optane-experts":
            from . import optane_experts
            return joined(optane_experts.os_notes(sensor))
        if command == "idle-drafter":
            from . import idle_drafter
            return "\n".join(idle_drafter.os_explanation(sensor))
        if command == "cpu-topology":
            from . import cpu_topology
            return cpu_topology.usage_error_os_explanation(sensor)
        if command == "nvfp4-hints":
            from . import nvfp4_hints_cli
            return nvfp4_hints_cli.os_explanation(sensor)
        if command == "loop-plan":
            from . import loop_plan_cli
            return loop_plan_cli.os_explanation(sensor)
        if command == "loop-drafting":
            from . import loop_drafting_cli
            return loop_drafting_cli.NEEDS_INPUTS + "\n" + loop_drafting_cli.os_explanation(sensor)
        if command == "autofit":
            from . import autofit_cli
            return autofit_cli.os_explanation(sensor)
        if command == "speedcheck":
            from . import speedcheck_cli
            return speedcheck_cli.os_explanation(sensor)
        if command == "ab33-replay":
            from . import ab33_cli
            return ab33_cli.os_explanation(sensor)
        if command == "memtruth":
            from . import memtruth_cli
            return memtruth_cli.os_explanation(sensor)
        if command == "output-labels":
            from . import output_labels_cli
            return output_labels_cli.os_explanation(sensor)
        if command == "identity":
            from . import identity_cli
            return identity_cli.missing_files_message() + "\n" + identity_cli.os_explanation(sensor)
        if command == "draft-policy":
            from . import draft_policy_cli
            return draft_policy_cli.NEEDS_INPUTS + "\n" + draft_policy_cli.os_explanation(sensor)
        if command == "cost-model":
            from . import cost_model_cli
            return cost_model_cli.NEEDS_INPUTS + "\n" + cost_model_cli.os_explanation(sensor)
        if command == "spec-candidates":
            from . import spec_candidates_cli
            return spec_candidates_cli.NEEDS_INPUTS + "\n" + spec_candidates_cli.os_explanation(sensor)
        if command == "spec-policy":
            from . import spec_policy_cli
            return spec_policy_cli.NEEDS_INPUTS + "\n" + spec_policy_cli.os_explanation(sensor)
        if command == "second-gpu":
            from . import second_gpu
            return joined(second_gpu.os_notes(sensor))
        if command in ("os", "describe", "ui", None):
            return oslayer.render_os_report(sensor)
        if command == "snapshot":
            from . import prefix_snapshot as ps
            action = None
            seen = False
            for token in argv:
                if token == "snapshot":
                    seen = True
                    continue
                if seen and not token.startswith("-"):
                    action = token
                    break
            if action == "verify":
                return ps.verify_os_explanation(sensor)
            if action == "speedup":
                return ps.speedup_os_explanation(sensor)
            if action == "save":
                return ps.save_os_explanation(sensor)
            if action == "restore":
                return ps.restore_os_explanation(sensor)
            if action == "restore-proof":
                return ps.restore_proof_os_explanation(sensor)
            if action == "describe":
                platform = sensor.get("os", "unknown") if isinstance(sensor, dict) else "unknown"
                return ps.os_explanation(platform)
            platform = sensor.get("os", "unknown") if isinstance(sensor, dict) else "unknown"
            return ps.os_explanation(platform)
        return oslayer.render_os_report(sensor)
    except Exception:
        return ""


def build_parser(prog=None):
    """Top-level parser with every subcommand registered (also the source for describe)."""
    from . import apply, batch_tuning, logrotate, report
    from .check import CHECK_EXAMPLES
    from .describe import DESCRIBE_EXAMPLES
    prog = prog or prog_name()
    ap = _SaintParser(prog=prog, description=TOP_DESCRIPTION, epilog=_ex(TOP_EXAMPLES, prog),
                      formatter_class=_Fmt)
    ap.add_argument("--version", action="version", version=f"{prog} {__version__}",
                    help="show the program name and version and exit")
    sp = ap.add_subparsers(dest="command", metavar="<command>", title="commands")

    r = sp.add_parser("run", help="poll loop: append records to the daily observer JSONL",
                      description="Poll loop. Appends records to data/observer-YYYY-MM-DD.jsonl "
                                  "(or $SAINT_DATA_DIR). Stop with Ctrl-C / SIGTERM (writes a note record).",
                      epilog=_ex(RUN_EXAMPLES, prog), formatter_class=_Fmt)
    r.add_argument("--interval", type=float, default=5.0,
                   help="OS sampling interval in seconds (default: %(default)s)")
    r.add_argument("--duration", type=float, default=0,
                   help="stop after this many seconds; 0 runs until stopped (default: %(default)s)")
    r.add_argument("--gpu", action="store_true",
                   help="also query nvidia-smi, only while the engine unit is active")
    add_adapter_arguments(r)

    o = sp.add_parser("once", help="take one sample of everything and print it to stdout",
                      description="Take one sample of everything and print it to stdout. Changes nothing.",
                      epilog=_ex(ONCE_EXAMPLES, prog), formatter_class=_Fmt)
    add_adapter_arguments(o)

    c = sp.add_parser("check", help="probe a running server against the adapter contract",
                      description="Probe a running server against the adapter contract and print one PASS or FAIL "
                                  "line per requirement: health, slots, metrics, timing, skip_list. It makes only "
                                  "the read-only GETs the observer makes and never sends an inference request. "
                                  "Each run appends one line to check-log.jsonl in the state directory "
                                  "(SAINT_STATE_DIR). Exit 0 only if every requirement passes.",
                      epilog=_ex(CHECK_EXAMPLES, prog), formatter_class=_Fmt)
    add_adapter_arguments(c)
    c.add_argument("--json", action="store_true", help="print the results as JSON instead of text lines")

    rp = sp.add_parser("report", help="build the daily Markdown and JSON report for one day",
                       description=report.__doc__, epilog=_ex(report.REPORT_EXAMPLES, prog),
                       formatter_class=_Fmt)
    report.add_report_arguments(rp)

    rl = sp.add_parser("rotate-logs", help="never-delete archive rotation of the .prev logs",
                       description=logrotate.__doc__, epilog=_ex(logrotate.ROTATE_EXAMPLES, prog),
                       formatter_class=_Fmt)
    logrotate.add_rotate_arguments(rl)

    ap_ = sp.add_parser("apply", help="propose the one evidence-backed setting and apply it only after your y",
                        description="Approval-gated apply of exactly one setting, LLAMA_MOE_CACHE_DIRECT_IO=1, as a "
                                    "Linux systemd user drop-in (saint-direct-io.conf, Environment= only), or as a "
                                    "state-folder setting and launcher on detected Windows or macOS. Saint explains "
                                    "these OS paths in the approval prompt; unknown OS support is not confirmed, so "
                                    "the setting is not recommended there. It proposes it "
                                    "only when the engine log shows direct I/O off at a ratio of at least 1.40 with "
                                    "the expert cache already configured, else prints 'no change proposed'. It shows "
                                    "the exact diff and asks y/N on the terminal (/dev/tty) every time; anything but "
                                    "y exits 2 with nothing written. Off unless the adapter config file has "
                                    "'apply = enabled'. Quality gate: the fixed greedy prompt is hashed before and "
                                    "after the restart, health must be 200 and the log must say direct I/O on; any "
                                    "failure rolls back automatically (exit 5). Every change is logged and reversible "
                                    "with saint-tuner rollback.",
                        epilog=_ex(apply.APPLY_EXAMPLES, prog), formatter_class=_Fmt)
    add_adapter_arguments(ap_)
    apply.add_apply_arguments(ap_)

    rb = sp.add_parser("rollback", help="undo an applied change after your y (renames aside, deletes nothing)",
                       description="Undo a change made by saint-tuner apply. It shows the reverse diff and asks y/N "
                                   "on the detected platform's console; anything but y exits 2 with nothing written. "
                                   "Linux uses a systemd drop-in; Windows and macOS use Saint's state-folder setting "
                                   "and launcher files. The approval prompt explains those platform differences. "
                                   "The applied file is renamed aside and kept, and a prior setting is restored from "
                                   "the rollback record. Unknown OS support is not confirmed, so rollback is refused. "
                                   "Nothing is deleted.",
                       epilog=_ex(apply.ROLLBACK_EXAMPLES, prog), formatter_class=_Fmt)
    add_adapter_arguments(rb)
    apply.add_rollback_arguments(rb)

    ga = sp.add_parser("gguf-audit", help="read-only check of a GGUF model file: SHA-256 pin, header and control-token scan",
                       description="Strictly read-only. Computes the SHA-256 of a local GGUF file (compared with a pin you "
                                   "supply), checks the header, tensor bounds and tokenizer metadata, and fingerprints the "
                                   "weight rows of control tokens such as the end-of-thinking tag. It never writes, edits "
                                   "or repairs a model file. Exit code: 0 ok, 1 warnings, 2 alerts.",
                       epilog=_ex(GGUF_AUDIT_EXAMPLES, prog), formatter_class=_Fmt)
    ga.add_argument("path", help="the GGUF file to audit")
    ga.add_argument("--pin", default=None, metavar="SHA256",
                    help="expected SHA-256 of the whole file (from a source you trust)")
    ga.add_argument("--row-pins", default=None, metavar="FILE",
                    help="JSON file mapping token id to the expected SHA-256 of that token's weight row")
    ga.add_argument("--no-hash", action="store_true",
                    help="skip the whole-file SHA-256 (a large file takes minutes to hash)")
    ga.add_argument("--json", action="store_true", help="print the result as JSON")

    wa = sp.add_parser(
        "weight-audit",
        help="report GGUF tensor names, types and sizes without editing weights",
        description=(
            "Report only. Reads a GGUF header and lists tensor names, types and sizes. "
            "It does not edit, rewrite, quantize, or save a model. With no path, prints "
            "usage guidance and no model facts. Any future weight edit would be opt-in "
            "and labeled 'changes output'."
        ),
        epilog=_ex("examples:\n  saint-tuner weight-audit model.gguf\n"
                   "  saint-tuner weight-audit model.gguf --json\n"
                   "  saint-tuner weight-audit\n", prog),
        formatter_class=_Fmt,
    )
    wa.add_argument("path", nargs="?", help="GGUF file to inspect read-only")
    wa.add_argument("--json", action="store_true", help="print the report as JSON")

    wt = sp.add_parser(
        "weight-tune",
        help="report tensors by default; explicitly approve an audited output edit",
        description=(
            "Report only by default. Editing requires a tensor name, an equal-length "
            "replacement file, a new output path and typing exact y at the prompt. "
            "The source GGUF is never modified. The output is labeled 'changes output'."
        ),
        epilog=_ex("examples:\n  saint-tuner weight-tune model.gguf\n"
                   "  saint-tuner weight-tune model.gguf --tensor layer.weight "
                   "--replacement replacement.bin --output edited.gguf\n", prog),
        formatter_class=_Fmt,
    )
    wt.add_argument("path", nargs="?", help="source GGUF to inspect or copy")
    wt.add_argument("--tensor", help="exact source tensor name to replace")
    wt.add_argument("--replacement", help="file containing exactly the stored tensor bytes")
    wt.add_argument("--output", help="new output GGUF path; existing paths are refused")

    sn = sp.add_parser("snapshot", help="save, restore, verify, speedup, describe or restore-proof a bit-exact disk prefix snapshot (llama-server slot cache)",
                       description="Saves or restores a llama-server slot to a file in the server's --slot-save-path so a long "
                                   "prompt does not have to be processed again. verify checks a saved file against the SHA-256 "
                                   "in the manifest. describe is a read-only local report of what a saved file's header "
                                   "contains and never contacts a server. speedup turns two measured times into a ratio. "
                                   "restore-proof compares the original and restored token-id lists (the proof path); "
                                   "file bytes alone still cannot confirm recurrent Gated-DeltaNet state. "
                                   "Never deletes anything.",
                       epilog=_ex(SNAPSHOT_EXAMPLES, prog), formatter_class=_Fmt)
    sn.add_argument("action", choices=("save", "restore", "verify", "speedup", "describe", "restore-proof"))
    sn.add_argument("--url", default="http://127.0.0.1:18080", help="llama-server base URL (default: 127.0.0.1:18080)")
    sn.add_argument("--slot", type=int, default=0, help="slot id (default: 0)")
    sn.add_argument("--filename", default=None, help="snapshot file name inside --slot-save-path")
    sn.add_argument("--file", default=None, metavar="FILE", help="saved snapshot file path (describe, report only)")
    sn.add_argument("--manifest", default=None, metavar="FILE", help="manifest JSON (verify)")
    sn.add_argument("--slot-dir", default=None, metavar="DIR", help="server --slot-save-path directory (verify)")
    sn.add_argument("--cold-ms", type=float, default=None, help="cold time to first token in ms (speedup)")
    sn.add_argument("--warm-ms", type=float, default=None, help="restored time to first token in ms (speedup)")
    sn.add_argument("--original", default=None, metavar="TOKENS", help="comma-separated original run token ids (restore-proof)")
    sn.add_argument("--restored", default=None, metavar="TOKENS", help="comma-separated restored run token ids (restore-proof)")

    rg = sp.add_parser("reasoning-guard", help="advice only: how much context is left after reasoning, with an overflow warning",
                       description="Tracks reasoning tokens versus answer tokens against the context window and warns before "
                                   "the answer would be cut off. Advice only; changes nothing.", epilog=_ex(REASONING_GUARD_EXAMPLES, prog), formatter_class=_Fmt)
    rg.add_argument("--n-ctx", type=int, required=True)
    rg.add_argument("--prompt-tokens", type=int, default=0)
    rg.add_argument("--reasoning-tokens", type=int, default=0)
    rg.add_argument("--answer-tokens", type=int, default=0)
    rg.add_argument("--reserve", type=int, default=512, help="answer tokens to keep free (default: 512)")
    rg.add_argument("--json", action="store_true")

    tb = sp.add_parser(
        "thinking-budget",
        help="read-only, opt-in hint for a reasoning model's thinking budget",
        description=("Print the existing P17 thinking-budget hint for a model "
                     "you mark with --reasoning-model. The hint changes output "
                     "and stays opt-in. Optionally compute the remaining "
                     "reasoning-token budget from --n-ctx, --prompt-tokens and "
                     "--answer-reserve. Suggested flags are display-only: Saint "
                     "does not apply --reasoning-budget or --logit-bias, start "
                     "an engine, or edit weights. Measure wall-clock time to a "
                     "finished answer, not tokens per second; no measured "
                     "speedup is claimed. If OS support cannot be confirmed, "
                     "prints exactly: Saint could not confirm support on this "
                     "machine, so it will not recommend this. Tier 1 (safe stock-weight "
                     "profile) can be written only after explicit y on a TTY, or via --yes."),
        epilog=_ex("examples:\n"
                   "  saint-tuner thinking-budget --reasoning-model\n"
                   "  saint-tuner thinking-budget --reasoning-model --budget-tokens 1024\n"
                   "  saint-tuner thinking-budget --reasoning-model --n-ctx 8192 "
                   "--prompt-tokens 4000 --answer-reserve 512\n", prog),
        formatter_class=_Fmt)
    tb.add_argument("--reasoning-model", action="store_true",
                    help="mark the selected model as a reasoning model")
    tb.add_argument("--budget-tokens", type=int, default=None, metavar="N",
                    help="optional thinking-token limit (advice only)")
    tb.add_argument("--think-end-token-id", type=int, default=None, metavar="ID",
                    help="optional end-of-thinking token id; requires --bias")
    tb.add_argument("--bias", type=float, default=None, metavar="VALUE",
                    help="optional logit bias paired with --think-end-token-id")
    tb.add_argument("--n-ctx", type=int, default=None, metavar="N",
                    help="context size for remaining-budget calculation")
    tb.add_argument("--prompt-tokens", type=int, default=None, metavar="N",
                    help="prompt tokens for remaining-budget calculation")
    tb.add_argument("--answer-reserve", type=int, default=None, metavar="N",
                    help="answer tokens to reserve in remaining-budget calculation")

    gu = sp.add_parser("gpu-unlock", help="opt-in, at your own risk: detailed per-GPU power, core clock and memory clock report with yes-or-no undo flow (advice only)",
                       description="Reads your GPU limits (read only) and prints a highly detailed report per GPU and per component "
                                   "(power limit, core clock, memory clock) with published results and sources. It never tells you "
                                   "to run commands, never runs power or clock changes, and never uses sudo. The interactive CLI UI "
                                   "(saint-tuner cli-ui, expert GPU unlock) asks yes or no for each part and yes or no to undo. "
                                   "Without --i-accept-the-risk it shows only the warning.", epilog=_ex(GPU_UNLOCK_EXAMPLES, prog), formatter_class=_Fmt)
    gu.add_argument("--i-accept-the-risk", dest="accept", action="store_true")
    gu.add_argument("--power-limit", type=int, default=None, metavar="WATTS")
    gu.add_argument("--lock-sm", type=int, default=None, metavar="MHZ")

    be = sp.add_parser("bench-engines", help="compare head-to-head engine results (decode, prefill, identical output)",
                       description="Reads a JSON file mapping engine name to a list of per-prompt run results (as written by "
                                   "the engine runner) and prints a table against a baseline engine, followed by per-feature "
                                   "OS notes. Changes nothing.",
                       epilog=_ex(BENCH_ENGINES_EXAMPLES, prog), formatter_class=_Fmt)
    be.add_argument("--results", default=None, metavar="FILE")
    be.add_argument("--baseline", default="llama-server")
    be.add_argument("--list", action="store_true", help="list the engines the runner knows")

    rt = sp.add_parser("route", help="advice only: which warm server (short or long draft) should take a request",
                       description="Advice only. Given two warm local servers (one with a short draft length, one with a "
                                   "long draft length) it says which one a request should go to and why, in plain English. "
                                   "It never forwards a request, never starts or stops a server and never changes a setting. "
                                   "Exit code: 0 decision printed, 2 bad input or no usable backend.",
                       epilog=_ex(ROUTE_EXAMPLES, prog), formatter_class=_Fmt)
    rt.add_argument("--config", default=None, metavar="FILE",
                    help="JSON file with the warm pair (default: built-in 127.0.0.1:8081 short and :8082 long)")
    rt.add_argument("--workload", default="auto", help="auto, code, json, agentic, math, prose or long_prefill (default: auto)")
    rt.add_argument("--max-tokens", type=int, default=256, metavar="N", help="expected answer length in tokens (default: 256)")
    rt.add_argument("--down", action="append", default=[], metavar="NAME", help="mark a backend as down (repeatable)")
    rt.add_argument("--probe", action="store_true", help="check whether each warm server is listening on its loopback port; never starts a server")
    rt.add_argument("--json", action="store_true", help="print the decision as JSON")

    ex = sp.add_parser("export-results", help="opt-in: write a sanitized, shareable benchmark bundle from one measurement file",
                       description="Opt-in and local only. Reads one measurement JSON and builds a sanitized bundle with "
                                   "hardware, engine, flags, checksums and determinism notes; paths, hostnames, IP addresses "
                                   "and secrets are redacted. It never uploads anything and never overwrites a file. Without "
                                   "--out it only prints a preview. Exit code: 0 ok, 2 bad input.",
                       epilog=_ex(EXPORT_EXAMPLES, prog), formatter_class=_Fmt)
    ex.add_argument("input", help="measurement JSON file to read")
    ex.add_argument("--out", default=None, metavar="FILE", help="write the bundle to this NEW file (refuses to overwrite)")
    ex.add_argument("--format", choices=("json", "md"), default="json", help="bundle format (default: json)")
    ex.add_argument("--private", action="append", default=[], metavar="TEXT",
                    help="extra text to redact, such as your hostname or user name (repeatable)")

    ce = sp.add_parser("cold-experts", help="advice only: read-only MoE cold-expert plan for a GGUF file (cache tiers, alignment, pinning)",
                       description="Advice only, strictly read-only. Parses a GGUF header and tensor-info block (never the "
                                   "weights, never a write), finds the MoE expert tensors, reports per-layer expert bytes, "
                                   "per-expert slice bytes and 4096-byte alignment, sizes an LRU hot-expert cache (VRAM and "
                                   "RAM tiers) from your free memory, estimates the worst-case bytes streamed per token and "
                                   "prints the cold-expert pread vs mmap trade-off plus hot bucket pinning hints. It never "
                                   "changes an engine setting or edits the model. Exit code: 0 ok, 2 bad input.",
                       epilog=_ex(COLD_EXPERTS_EXAMPLES, prog), formatter_class=_Fmt)
    ce.add_argument("--model", required=True, metavar="PATH", help="the GGUF file to read (read-only)")
    ce.add_argument("--vram-free-mib", type=float, default=0, metavar="N", help="free VRAM in MiB for the VRAM cache tier (default: 0)")
    ce.add_argument("--ram-free-mib", type=float, default=0, metavar="N", help="free RAM in MiB for the RAM cache tier (default: 0)")
    ce.add_argument("--json", action="store_true", help="print the plan as JSON")

    cs = sp.add_parser("cold-stream", help="read-only in-process cold-expert streaming self-check: streamed slices vs in-memory rows (no speed claim)",
                       description="Run a built-in in-process self-check of cold-expert weight "
                                   "streaming with the Python standard library only. A small synthetic "
                                   "expert table is packed into cold byte buffers; for a routed token, "
                                   "the top-k expert slices are streamed out of the cold buffer and "
                                   "multiplied by the activations, then compared for exact equality "
                                   "against the same computation from the rows held in memory. Reports "
                                   "bytes streamed, experts touched and whether the results matched. "
                                   "Unlike cold-experts (an advice-only GGUF planner), this runs the "
                                   "streaming arithmetic itself. It starts no engine, touches no GPU, "
                                   "edits no weights and claims no speedup. "
                                   "Exit code: 0 results match, 1 they differ.",
                       epilog=_ex(COLD_STREAM_EXAMPLES, prog), formatter_class=_Fmt)
    cs.add_argument("--json", action="store_true", help="print the self-check report as JSON")

    bp = sp.add_parser("bandwidth-pool", help="advice only: pool PCIe, VRAM, DDR5 and NVMe bandwidth and pick the expert-layer split",
                       description="Advice only. Computes decode tok/s upper bounds for streaming offloaded expert weights "
                                   "over PCIe versus computing them on the CPU from DDR5 (only activations cross PCIe), "
                                   "finds the expert-layer CPU/GPU split that maximizes the min-bottleneck throughput for "
                                   "your VRAM budget, names the bottleneck link, and checks your CPU flags for AVX-512, "
                                   "AVX-512 VNNI and AVX2 low-bit kernel paths. It never touches the GPU and never changes "
                                   "a setting. Exit code: 0 ok, 2 bad input.",
                       epilog=_ex(BANDWIDTH_POOL_EXAMPLES, prog), formatter_class=_Fmt)
    bp.add_argument("--pcie-gen", type=int, default=4, metavar="N", help="PCIe generation 3, 4 or 5 (default: %(default)s)")
    bp.add_argument("--pcie-lanes", type=int, default=8, metavar="N", help="PCIe lanes to the GPU (default: %(default)s)")
    bp.add_argument("--pcie-gbs", type=float, default=None, metavar="N", help="measured PCIe bandwidth in GB/s; wins over the gen/lanes spec figure and is labeled measured")
    bp.add_argument("--measured-hardware", default=None, metavar="FILE",
                    help="JSON file with measured GB/s figures (keys: bandwidth_gbs, ram_gbs, pcie_gbs, vram_gbs, nvme_gbs); measured values win and are labeled measured")
    bp.add_argument("--vram-gbs", type=float, default=None, metavar="N", help="GPU VRAM bandwidth in GB/s (default: 448, GDDR7 on an RTX 5060 Ti)")
    bp.add_argument("--ram-gbs", type=float, default=None, metavar="N", help="DDR5 bandwidth in GB/s (default: 2-channel 6000, 96 peak x 0.75 efficiency)")
    bp.add_argument("--nvme-gbs", type=float, default=7.0, metavar="N", help="NVMe read bandwidth in GB/s (default: %(default)s)")
    bp.add_argument("--expert-bytes-per-token", type=float, default=None, metavar="N",
                    help="active expert weight bytes read per token across all MoE layers (default: 1.2e9)")
    bp.add_argument("--expert-layer-mib", type=float, default=None, metavar="N", help="expert weight MiB per layer, all experts (default: 150)")
    bp.add_argument("--n-moe-layers", type=int, default=None, metavar="N", help="number of MoE layers (default: 48)")
    bp.add_argument("--vram-budget-mib", type=float, default=4000, metavar="N", help="VRAM MiB available for resident expert layers (default: %(default)s)")
    bp.add_argument("--hidden-size", type=int, default=None, metavar="N", help="model hidden size (default: 2048)")
    bp.add_argument("--no-silicon", action="store_true",
                    help="skip the read-only hardware probe (Optane and NVMe tiers, idle iGPU, second GPU)")
    bp.add_argument("--json", action="store_true", help="print the plan as JSON")

    brt = sp.add_parser("bandwidth-runtime", help="read-only runtime self-check: two expert-offload schemes, same result, bytes moved (no speed claim)",
                        description="Run a built-in, in-process runtime self-check of heterogeneous "
                                    "bandwidth pooling with the Python standard library only. Expert "
                                    "weight rows stay pinned in memory while scheme 1 streams the "
                                    "offloaded expert weights across the link and computes with the "
                                    "streamed copy, and scheme 2 computes the offloaded experts where "
                                    "the rows stay pinned and ships only the activations and partial "
                                    "sums. Both schemes must produce the exactly equal numeric result "
                                    "for the same inputs, and the bytes moved are counted for each. "
                                    "It never touches the GPU, never starts an engine, reads or changes "
                                    "no model weights, and claims no measured speedup. "
                                    "Exit code: 0 schemes match, 1 they differ.",
                        epilog=_ex(BANDWIDTH_RUNTIME_EXAMPLES, prog), formatter_class=_Fmt)

    rf = sp.add_parser("roofline", help="advice only: memory-bandwidth speed ceiling, fraction reached and the drafting break-even guard",
                       description="Advice only, pure arithmetic. Divides your memory bandwidth by the weight bytes read per "
                                   "generated token to get the decode speed ceiling, shows what fraction of it your measured "
                                   "speed reaches, and checks whether drafting is above its break-even acceptance. Saint has no "
                                   "measured bandwidth source and never invents one: pass --bandwidth-gbs or pick a card from "
                                   "the spec-sheet table with --gpu. It never touches the GPU or changes a setting. "
                                   "Exit code: 0 ok, 2 bad input.",
                       epilog=_ex(ROOFLINE_EXAMPLES, prog), formatter_class=_Fmt)
    rf.add_argument("--model", default=None, metavar="PATH_OR_NAME", help="label only, the model is never opened")
    rf.add_argument("--active-gib", type=float, default=None, metavar="X", help="GiB of weights read per generated token")
    rf.add_argument("--bandwidth-gbs", type=float, default=None, metavar="X", help="memory bandwidth in GB/s (decimal), supplied by you")
    rf.add_argument("--measured-hardware", default=None, metavar="FILE",
                    help="JSON file with measured GB/s figures (bandwidth_gbs is used here); measured values win over the spec-sheet table and are labeled measured")
    rf.add_argument("--gpu", default=None, metavar="NAME", help="nvidia-smi GPU name to look up in the spec-sheet table")
    rf.add_argument("--measured-tps", type=float, default=None, metavar="X", help="your measured decode tok/s")
    rf.add_argument("--acceptance", type=float, default=None, metavar="X", help="measured draft acceptance, 0 to 1 (needs --draft-cost)")
    rf.add_argument("--draft-cost", type=float, default=None, metavar="X", help="cost of one drafted token as a fraction of a plain decode step (needs --acceptance)")
    rf.add_argument("--draft-k", type=int, default=3, metavar="N", help="drafted tokens per round (default: %(default)s)")
    rf.add_argument("--json", action="store_true", help="print the result as JSON")

    fm = sp.add_parser("find-models", help="read-only: find the local models on this PC and say whether each one fits",
                       description="Strictly read-only. Searches the usual model places (Ollama, LM Studio, "
                                   "Hugging Face cache, ~/models, ~/Downloads, plus any --dirs) for local model "
                                   "files, groups multi-part GGUF shards into one model, and estimates each "
                                   "model's fit against your GPU (a read-only nvidia-smi query when it exists) "
                                   "and RAM (/proc/meminfo). Missing or unreadable folders are skipped and "
                                   "listed in the notes. It never opens a file for writing and never changes "
                                   "or deletes anything. Exit code: 0 ok, 2 bad input.",
                       epilog=_ex(FIND_MODELS_EXAMPLES, prog), formatter_class=_Fmt)
    fm.add_argument("--dirs", action="append", default=None, metavar="DIR",
                    help="extra folder to search for models; repeatable")
    fm.add_argument("--json", action="store_true", help="print the result as JSON")
    fm.add_argument("--max-depth", type=int, default=6, metavar="N",
                    help="how deep to descend into each folder (default: %(default)s)")

    af = sp.add_parser(
        "autofit",
        help="advice-only auto-fit plan for a caller-supplied GGUF file",
        description=("Reuse the read-only auto-fit planner to compare expert-layer "
                     "splits, KV type, context, load mode and batch against your "
                     "caller-supplied VRAM and memory cap. Requires --model, "
                     "--vram-mib and --cap-gib; --total-ram-mib and --context "
                     "are optional. Reads GGUF header and tensor-info metadata, "
                     "not weight data. It never launches "
                     "an engine, runs a measured check, changes a setting or "
                     "edits weights, and claims no measured speedup. If OS "
                     "support cannot be confirmed, prints exactly: Saint could "
                     "not confirm support on this machine, so it will not "
                     "recommend this. Exit code: 0 plan or withheld advice, "
                     "2 bad or missing input."),
        epilog=_ex(
            "examples:\n"
            "  saint-tuner autofit --model model.gguf --vram-mib 16384 --cap-gib 14\n"
            "  saint-tuner autofit --model model.gguf --vram-mib 8192 --cap-gib 10 "
            "--total-ram-mib 32768 --context 4096\n", prog),
        formatter_class=_Fmt)
    af.add_argument("--model", default=None, metavar="PATH",
                    help="caller-supplied GGUF file to inspect read-only")
    af.add_argument("--vram-mib", type=float, default=None, metavar="MIB",
                    help="total GPU memory in MiB, supplied by you")
    af.add_argument("--cap-gib", type=float, default=None, metavar="GIB",
                    help="RAM memory cap in GiB, supplied by you")
    af.add_argument("--total-ram-mib", type=float, default=None, metavar="MIB",
                    help="optional total system RAM in MiB, supplied by you")
    af.add_argument("--context", type=int, default=None, metavar="TOKENS",
                    help="optional requested context size in tokens (also targets the context/quant balancer)")
    af.add_argument("--goal", default=None, metavar="GOAL",
                    help="optional goal: ssd-moe forces big-MoE SSD streaming mode")
    af.add_argument("--big-moe", action="store_true",
                    help="force big-MoE SSD streaming mode (mmap, cold experts, KV split)")
    af.add_argument("--technical", action="store_true", default=False,
                    help="show optional technical detail inline (the strict no-streaming answer)")

    cr = sp.add_parser(
        "cuda-runtime-check",
        help="check whether an engine binary can see the GPU (CUDA runtime mismatch)",
        description=("Check a llama.cpp engine binary for a CUDA runtime mismatch: "
                     "the libcudart it resolves through ldd, any bundled libcudart "
                     "next to the engine, and whether the engine lists CUDA devices via "
                     "--list-devices. Advice only. Requires --engine PATH; optional "
                     "--bundled PATH for a bundled CUDA runtime directory and --technical "
                     "for technical detail. It does not install a runtime, change an "
                     "engine setting, start an engine or run a benchmark. If OS support "
                     "cannot be confirmed, prints exactly: Saint could not confirm support "
                     "on this machine, so it will not recommend this. Exit code: 0 advice, "
                     "2 bad or missing input."),
        epilog=_ex(
            "examples:\n"
            "  saint-tuner cuda-runtime-check --engine /home/jin/llama.cpp/opt/llama-b12977/llama-server\n"
            "  saint-tuner cuda-runtime-check --engine /path/to/llama-server --bundled /path/to/cuda-libs\n", prog),
        formatter_class=_Fmt)
    cr.add_argument("--engine", default=None, metavar="PATH",
                    help="llama.cpp engine binary to inspect read-only")
    cr.add_argument("--bundled", default=None, metavar="PATH",
                    help="optional bundled CUDA runtime directory, e.g. libcudart.so.12 files")
    cr.add_argument("--technical", action="store_true", default=False,
                    help="show optional technical detail inline")

    sc = sp.add_parser(
        "speedcheck",
        help="replay caller-supplied recorded A/B pairs through the confidence sequence (read-only)",
        description=("Replay caller-supplied recorded A and B pairs with prompt_tps and decode_tps "
                     "through speedcheck's confidence sequence and verdict. Requires --inputs PATH "
                     "(a JSON list or object of pairs); --metric is decode_tps (default) or "
                     "prompt_tps. Never runs a live benchmark, starts a server, touches the GPU, "
                     "changes a setting, or invents pairs. The verdict comes from the "
                     "caller-supplied pairs, not a new measurement. Stock weights only. If OS "
                     "support cannot be confirmed, prints exactly: Saint could not confirm "
                     "support on this machine, so it will not recommend this. "
                     "Exit code: 0 replay printed, 2 missing or bad input."),
        epilog=_ex("examples:\n"
                   "  saint-tuner speedcheck --inputs recorded-pairs.json\n"
                   "  saint-tuner speedcheck --inputs recorded-pairs.json "
                   "--metric prompt_tps\n", prog),
        formatter_class=_Fmt)
    sc.add_argument("--inputs", default=None, metavar="PATH",
                    help="caller-supplied JSON list or object of recorded pairs with A and B prompt_tps and decode_tps")
    sc.add_argument("--metric", choices=("decode_tps", "prompt_tps"), default="decode_tps",
                    help="metric for the verdict (default: %(default)s)")

    ar = sp.add_parser(
        "ab33-replay",
        help="read-only replay of a saved looped-model storage A/B result",
        description=("Replay one or more caller-supplied saved item 33 "
                     "ab_result.json files by "
                     "reusing the existing offline analysis. Reports output "
                     "identity, speed intervals, abort reasons, and a storage "
        "decision separate from the speed verdict. It pools only "
        "complete pairs with matching launch configuration and "
        "per-prompt output identity. Intervals crossing zero stay "
        "inconclusive. No engine, service, or benchmark is started."),
        epilog=_ex("examples:\n"
                   "  saint-tuner ab33-replay /path/to/ab_result.json\n"
                   "  saint-tuner ab33-replay /path/to/one.json /path/to/two.json\n", prog),
        formatter_class=_Fmt)
    ar.add_argument("inputs", metavar="AB_RESULT_JSON", nargs="+",
                    help="one or more saved result JSON files from bench/ab_step33")

    st = sp.add_parser("start", help="guided walkthrough: hardware, your models, then a numbered tuning plan",
                       description="A guided walkthrough for a first tuned run: your hardware, the models on "
                                   "this PC, then an ordered plan (model, engine, CPU threads, cache advice), "
                                   "every step with what, pros, cons and who in plain English. Without --apply "
                                   "it is advice only and changes nothing. With --apply it saves the plan as a "
                                   "profile JSON in the state directory, and only after your explicit approval "
                                   "(--yes, or a y typed on a real terminal); a timestamped backup record and "
                                   "an audit log line come first, the undo command is printed, and nothing is "
                                   "ever overwritten or deleted. It never touches model weights and never "
                                   "starts, stops or enables anything. Exit code: 0 ok, 2 bad input or refused.",
                       epilog=_ex(START_EXAMPLES, prog), formatter_class=_Fmt)
    st.add_argument("--dirs", action="append", default=None, metavar="DIR",
                    help="extra folder to search for models; repeatable")
    st.add_argument("--model", default=None, metavar="PATH",
                    help="build the plan around this model file instead of the best-fitting one found")
    mode = st.add_mutually_exclusive_group()
    mode.add_argument("--expert", action="store_true",
                      help="add the numbers (sizes, tok/s ceilings, cache budgets) to each step")
    mode.add_argument("--simple", action="store_true",
                      help="short plain words only (this is the default)")
    st.add_argument("--apply", action="store_true",
                    help="save the plan as a profile JSON (needs --yes or a terminal)")
    st.add_argument("--yes", action="store_true",
                    help="approve the --apply write without a terminal question")
    st.add_argument("--json", action="store_true", help="print the plan as JSON")
    st.add_argument("--memory-cap-gib", type=float, default=None,
                    metavar="N",
                    help="override the memory cap of the printed engine launch "
                         "scope, in GiB; default scales with your RAM (total "
                         "minus a desktop reserve), and values above the hard "
                         "ceiling (total RAM minus 0.5 GiB) are refused")
    st.add_argument("--swift", action="store_true",
                    help="opt in to the Swift pack in the Basalt advice: a "
                         "fine-tune of the stock attention weights (different "
                         "model, changes output), never a default")
    st.add_argument("--state-dir", default=None, metavar="DIR",
                    help="where --apply writes (default: $SAINT_STATE_DIR, else "
                         "$XDG_STATE_HOME/saint-inference-tuner/apply)")

    ui = sp.add_parser("ui", help="legacy manual loopback preview command (terminal menu is the default)",
                       description="Legacy manual-only local preview command kept for compatibility. "
                                   "The primary Saint v0.2.0 interface is the terminal menu (saint, saint "
                                   "cli-ui, saint studio, saint ascend). This loopback-only command binds "
                                   "127.0.0.1 by default, serves no file from disk, and never deletes "
                                   "anything. Its optional settings writes require confirmation in the page. "
                                   "Nothing is enabled on boot. Stop with Ctrl-C. Exit code: 0 ok, 2 bad input.",
                       epilog=_ex(UI_EXAMPLES, prog), formatter_class=_Fmt)
    ui.add_argument("--host", default="127.0.0.1", metavar="HOST",
                    help="address to bind (default: %(default)s; only 127.0.0.1, localhost or ::1 "
                         "unless --allow-non-local)")
    ui.add_argument("--port", type=int, default=8765, metavar="N",
                    help="port to listen on (default: %(default)s)")
    ui.add_argument("--no-browser", action="store_true",
                    help="do not open a browser (this is the default)")
    ui.add_argument("--open", dest="launch_browser", action="store_true",
                    help="open the UI in your browser after it starts")
    ui.add_argument("--allow-non-local", action="store_true",
                    help="allow binding a non-loopback --host (prints a warning)")
    ui.add_argument("--dirs", action="append", default=None, metavar="DIR",
                    help="extra folder to search for models; repeatable")

    fi = sp.add_parser("findings", help="advice only: Update 2 verified Laplace numbers, bounded open evidence, the --defer-ple rule and TensorFold-inspired hints",
                       description="Advice and recorded data only. Prints the Update 2 rows measured on Laplace (RTX 5060 Ti 16 GB, "
                                   "Qwen4-35B-A3B): Base, Update 1 and Update 2 on the same Q4_K_M file, plus the engine-swap rows "
                                   "on stock NVFP4 weights, each labeled when it changes output. Also prints bounded open evidence "
                                   "for items 22, 23, 24, 33, 35, and the roadmap line as not accepted yet, with no general identity, "
                                   "speed win, or tuned-weights claim. Also prints the --defer-ple rule "
                                   "for ik_llama.cpp with NVFP4 and TensorFold-inspired advice (expert-hit telemetry, next-layer "
                                   "prefetch, layer-major prefill), each with plain-English what, pros, cons and who it suits. "
                                   "It never starts, stops or changes anything. Exit code: 0 ok, 1 a bench file disagrees (--check).",
                       epilog=_ex(FINDINGS_EXAMPLES, prog), formatter_class=_Fmt)
    fi.add_argument("--json", action="store_true", help="print the findings as JSON")
    fi.add_argument("--check", default=None, metavar="REPO_ROOT",
                    help="compare the recorded numbers with the bench summary.json files under REPO_ROOT (read-only)")

    mem = sp.add_parser("memory", help="the memory size setting: a bar of your RAM, the recommended size, the safe max and the hard ceiling",
                        description="Advice only by default. Shows a 50-character bar of your RAM (system and apps, "
                                    "/tmp, what Saint can use, and what stays free for your desktop), the recommended "
                                    "size, the safe max and the hard ceiling in GiB, and with --model what of that "
                                    "model fits in VRAM, RAM and on disk at the current size. --set saves a size (0.5 "
                                    "GiB steps, 4 GiB up to the hard ceiling) only after an explicit y typed on a real "
                                    "terminal, and logs the change with old and new values; --reset goes back to the "
                                    "recommended size the same way. Every launch plan Saint prints then uses the saved "
                                    "size; --memory-cap-gib and SAINT_MEMORY_CAP_GIB still override it. Exit code: 0 "
                                    "ok, 2 bad input or refused.",
                        epilog=_ex(MEMORY_EXAMPLES, prog), formatter_class=_Fmt)
    mem.add_argument("--set", type=float, default=None, dest="set_gib", metavar="GIB",
                     help="save this memory size in GiB (0.5 steps, 4 to the hard ceiling); asks for your y")
    mem.add_argument("--reset", action="store_true",
                     help="save the recommended size again; asks for your y")
    mem.add_argument("--model", default=None, metavar="PATH",
                     help="also show what of this .basalt pack or GGUF fits in VRAM, RAM and on disk at the current size")
    mem.add_argument("--json", action="store_true", help="print the view as JSON")

    dg = sp.add_parser("diagnose", help="advice first: name the current bottleneck from measured data, with a fix and an estimated gain",
                       description="Reads the measured data Saint already has (bench and findings rows, the launch "
                                   "plan, cgroup peaks, memory pressure and swap samples) and names the current "
                                   "bottleneck, each with its evidence lines, a concrete fix and an estimated gain "
                                   "labeled with its basis: experts read from SSD, the memory cap too low, a slower "
                                   "KV type, low draft acceptance, thinking bloat, offload limits, swap or memory "
                                   "pressure, or the wrong pack. Default is advice only: nothing is changed. "
                                   "--fix <id> shows the exact change, asks y/N on a real terminal every time, "
                                   "applies through the logged and reversible setting path, re-measures, and "
                                   "reverts by itself (logged) when the change is not faster. Exit code: 0 ok, "
                                   "2 bad input or refused.",
                       epilog=_ex(DIAGNOSE_EXAMPLES, prog), formatter_class=_Fmt)
    dg.add_argument("--fix", default=None, metavar="ID",
                    help="apply one finding's fix after your explicit y (logged, reversible, re-measured)")
    dg.add_argument("--json", action="store_true", help="print the findings as JSON")

    tu = sp.add_parser("tune", help="auto-tune Basalt's or llama.cpp's knobs on your machine (bounded sweep, advice only unless --apply)",
                       description="Runs a bounded sweep of the tunable Basalt knobs on this machine: "
                                   "coordinate descent, one knob at a time from the current best, a paired "
                                   "same-window baseline before and after, the median over reps, and gains "
                                   "under the noise band ignored. The best is picked by time to a finished "
                                   "answer when measured, else tok/s, and the result is written as a "
                                   "proposal JSON in the state directory. The routing flags --route-prior "
                                   "and --route-tail-skip always change output and are swept only with "
                                   "--include-output-changing. Default is advice only: nothing is applied. "
                                   "--apply shows the exact change, asks for your explicit y every time "
                                   "(or --yes), writes through the append-only setting file plus change "
                                   "log, re-measures, and reverts by itself (logged) when there is no "
                                   "gain. Exit code: 0 ok, 2 bad input or refused. "
                                   "The llama.cpp target sweeps the launch flags (-ngl, --n-cpu-moe, -t, "
                                   "-b, -ub, -ctk, -ctv, -fa); knobs that change output are swept only "
                                   "with --include-output-changing. The real llama.cpp sweep launches "
                                   "llama-server: --engine-bin PATH picks the binary "
                                   "(default: llama-server on PATH, recorded with its --version in "
                                   "the proposal) and --log-dir holds each trial's stdout/stderr log.",
                       epilog=_ex(TUNE_EXAMPLES, prog), formatter_class=_Fmt)
    tu.add_argument("target", choices=("basalt", "llamacpp", "llama.cpp", "local-endpoint"),
                    help="what to tune (basalt, llamacpp, or local-endpoint; llama.cpp is the same target)")
    tu.add_argument("--pack", default=None, metavar="PATH",
                    help="the .basalt pack to serve during the sweep (needed for a real run)")
    tu.add_argument("--port", type=int, default=None, metavar="N",
                    help="port for the sweep's temporary server (default: the Basalt default)")
    tu.add_argument("--log-dir", default=None, metavar="DIR",
                    help="disk directory for the sweep's serve logs (never a RAM-backed folder)")
    tu.add_argument("--knobs", default=None, metavar="LIST",
                    help="comma-separated knob names to sweep (default: every auto-tunable knob)")
    tu.add_argument("--reps", type=int, default=3, metavar="N",
                    help="measurement reps per setting; the median counts (default: %(default)s)")
    tu.add_argument("--max-new", type=int, default=256, metavar="N",
                    help="tokens generated per prompt, matching the speed-bar harness (default: %(default)s)")
    tu.add_argument("--prompt", default=None, metavar="TEXT",
                    help="the prompt to measure (default: the speed-bar code prompt); greedy temperature 0")
    tu.add_argument("--noise", type=float, default=0.02, metavar="FRAC",
                    help="the noise band; smaller gains are ignored (default: %(default)s)")
    tu.add_argument("--include-output-changing", dest="include_output_changing",
                    action="store_true",
                    help="also sweep the routing flags --route-prior and --route-tail-skip "
                         "(always labeled changes output)")
    tu.add_argument("--model", default=None, metavar="PATH",
                    help="the .gguf model to serve in the llama.cpp sweep (needed for a real run)")
    tu.add_argument("--engine-bin", default=None, metavar="PATH",
                    help="the llama-server binary for the llama.cpp sweep (default: llama-server on PATH); "
                         "its path and --version are recorded in the proposal")
    tu.add_argument("--ctx-size", default=8192, type=int, metavar="N",
                    help="the context size for the llama.cpp sweep's temporary server (default: %(default)s)")
    tu.add_argument("--baseline-n-cpu-moe", default=None, metavar="N", type=int,
                    help="if the stock baseline fails to load, start the sweep from --n-cpu-moe N (expert placement on CPU); "
                         "the weights are identical either way, but moving expert layers between CPU and GPU "
                         "can change greedy output, so identity checks stay against that baseline output and "
                         "must be measured with the output md5 check, never assumed")
    tu.add_argument("--vram-mib", default=None, metavar="MIB", type=float,
                    help="total GPU memory in MiB; read-only auto-fit planner uses it to pick a fitting --n-cpu-moe "
                         "baseline when the stock baseline fails to load (needs --cap-gib)")
    tu.add_argument("--cap-gib", default=None, metavar="GIB", type=float,
                    help="memory cap in GiB; read-only auto-fit planner uses it to pick a fitting --n-cpu-moe "
                         "baseline when the stock baseline fails to load (needs --vram-mib)")
    tu.add_argument("--dry-run", dest="dry_run", action="store_true",
                    help="print the llama.cpp sweep plan without launching anything")
    tu.add_argument("--technical", action="store_true",
                    help="add the technical mechanism for each knob in the llama.cpp output")
    tu.add_argument("--apply", action="store_true",
                    help="apply the winning settings after your explicit y (logged, reversible, re-measured)")
    tu.add_argument("--yes", action="store_true",
                    help="approve the --apply write without a terminal question")
    tu.add_argument("--json", action="store_true", help="print the proposal as JSON")

    ba = sp.add_parser("basalt", help="manual controls for the Basalt knobs (show, set, reset)",
                       description="Manual controls for the same knobs the auto-tuner sweeps. show lists "
                                   "every knob with its current value, auto value, engine default, safe "
                                   "range and label. set NAME VALUE and reset NAME validate the value "
                                   "against the safe range, show the exact change, ask y/N on a real "
                                   "terminal every time (or --yes), and write through the append-only "
                                   "setting file plus change log with old and new values; every Basalt "
                                   "launch plan Saint prints then honors it. Exit code: 0 ok, 2 bad "
                                   "input or refused.",
                       epilog=_ex(BASALT_EXAMPLES, prog), formatter_class=_Fmt)
    ba.add_argument("basalt_action", choices=("show", "set", "reset"),
                    help="show the knobs, set one, or reset one back to auto")
    ba.add_argument("name", nargs="?", default=None,
                    help="the knob name (set and reset), for example adapt-swaps")
    ba.add_argument("value", nargs="?", default=None,
                    help="the new value (set only), validated against the safe range")
    ba.add_argument("--yes", action="store_true",
                    help="save without a terminal question (set and reset)")
    ba.add_argument("--json", action="store_true", help="print the show table as JSON")

    os_ = sp.add_parser("os", help="what Saint detected about this computer's OS, chip and GPU, and which features work here and why",
                        description="Detects the OS (including WSL), the CPU chip and the GPU backend "
                                    "(NVIDIA via nvidia-smi, Metal on Apple Silicon), then prints one "
                                    "plain-language block per feature with the detected OS, Linux, Windows "
                                    "and macOS differences, and why it is available, warn only, unavailable "
                                    "or unconfirmed here. Unknown detection does not recommend the feature. "
                                    "Detection is read only; nothing is changed or started. --json prints the "
                                    "sensor dict and the same explanations in os_report.",
                        epilog=_ex(OS_EXAMPLES, prog), formatter_class=_Fmt)
    os_.add_argument("--json", action="store_true", help="print the sensor dict as JSON")

    ih = sp.add_parser("idle-hardware", help="advice only: is an idle iGPU, NPU, Optane drive or second GPU here, and what could it be used for",
                       description="Read-only report of whether an idle integrated GPU, an NPU, an Optane "
                                   "drive or a second discrete GPU was detected, and what each could be used "
                                   "for. Advice only: it starts nothing, changes no setting and claims no "
                                   "speedup (none is measured). Where support could not be confirmed, "
                                   "including unknown or non-Linux systems, it says so and does not recommend "
                                   "the feature. --json prints the report as JSON.",
                       epilog=_ex(IDLE_HARDWARE_EXAMPLES, prog), formatter_class=_Fmt)
    ih.add_argument("--json", action="store_true", help="print the report as JSON")
    sp.add_parser(
        "igpu-check",
        help="read-only check for an idle integrated GPU; no drafter is run",
        description=("Check whether the existing idle-hardware probe detects an idle integrated GPU. "
                     "If detected, name it and explain that it could in principle host a small drafter, "
                     "but this check did not run one. No engine is started, no GPU is touched, stock "
                     "weights are used, and no speedup is claimed. Linux reads GPU metadata through "
                     "sysfs and nvidia-smi; Windows and macOS GPU APIs are not queried. If support "
                     "cannot be confirmed, Saint prints exactly: Saint could not confirm support "
                     "on this machine, so it will not recommend this."),
        epilog=_ex(IGPU_CHECK_EXAMPLES, prog), formatter_class=_Fmt)
    sp.add_parser(
        "npu-check",
        help="read-only NPU inventory; no engine or accelerator is run",
        description=("Read only accelerator metadata to check for an NPU. If found, name it and "
                     "explain that it could in principle run a small drafter, but Saint has no "
                     "NPU engine adapter and did not run one. No engine starts, no GPU or NPU is "
                     "touched, and no speedup is claimed. Linux reads /sys/class/accel; Windows "
                     "device APIs and macOS Neural Engine APIs are not queried. If NPU support "
                     "cannot be confirmed, Saint prints exactly: Saint could not confirm support "
                     "on this machine, so it will not recommend this."),
        epilog=_ex(NPU_CHECK_EXAMPLES, prog), formatter_class=_Fmt)
    sg = sp.add_parser(
        "second-gpu",
        help="read-only inventory of detected discrete GPUs; advice only",
        description="List detected discrete GPUs using a read-only probe. If two or more "
                    "are detected, identify the main GPU and each secondary GPU, which could "
                    "hold a drafter or part of the KV cache. It starts no engine, changes no "
                    "GPU power or clocks, uses stock weights only, and claims no speedup. "
                    "Linux uses sysfs and nvidia-smi; Windows and macOS GPU APIs are not "
                    "queried. If support cannot be confirmed, Saint says so and will not "
                    "recommend this.",
        epilog=_ex(SECOND_GPU_EXAMPLES, prog), formatter_class=_Fmt)
    sg.add_argument("--json", action="store_true", help="print the report as JSON")
    ts = sp.add_parser(
        "tensor-split",
        help="read-only tensor-split advice from caller-supplied GPU and model sizes",
        description=("Compute a simulated llama.cpp tensor-split proposal from GPU descriptions "
                     "and model/KV sizes supplied on the command line or in a JSON file. "
                     "This is output-neutral advice, untested on hardware. It never inventories "
                     "or queries a GPU, starts an engine, or applies a split; no speedup is measured. "
                     "GPU arguments use NAME,FREE_VRAM_MIB,BANDWIDTH_GBPS. A JSON input has "
                     "gpus, model_bytes, and kv_bytes fields. Without inputs it explains what is "
                     "needed and reports that tensor split is not offered."),
        epilog=_ex("examples:\n"
                   "  saint-tuner tensor-split --gpu 'GPU A,24000,900' "
                   "--gpu 'GPU B,24000,900' --model-bytes 16777216000 --kv-bytes 2097152000\n"
                   "  saint-tuner tensor-split --input-json split-input.json\n", prog),
        formatter_class=_Fmt)
    ts.add_argument("--gpu", action="append", default=None, metavar="NAME,FREE_VRAM_MIB,BANDWIDTH_GBPS",
                    help="caller-supplied GPU description; repeat for each GPU")
    ts.add_argument("--model-bytes", default=None, metavar="N",
                    help="model size in bytes")
    ts.add_argument("--kv-bytes", default=None, metavar="N",
                    help="KV cache size in bytes")
    ts.add_argument("--input-json", default=None, metavar="FILE",
                    help="JSON file with gpus, model_bytes, and kv_bytes")
    osnap = sp.add_parser(
        "optane-snapshot",
        help="read-only check whether a snapshot directory is on a detected Optane drive",
        description="Detect Optane using the silicon disk probe, without querying GPUs. With no "
                    "directory, report detection only. With a directory, use findmnt and lsblk "
                    "to report whether its backing device is a detected Optane drive. This check "
                    "never writes, moves or deletes files, starts no engine, touches no GPU and "
                    "claims no speedup. Linux uses lsblk and findmnt; Windows storage APIs and "
                    "macOS disk and mount APIs are not queried, so support cannot be confirmed there.",
        epilog=_ex(OPTANE_SNAPSHOT_EXAMPLES, prog), formatter_class=_Fmt)
    osnap.add_argument("directory", nargs="?", help="snapshot directory to check (read-only)")
    cpu_topology_parser = sp.add_parser(
        "cpu-topology",
        help="read-only CPU, NUMA and P-core placement advice (Linux sysfs only; stock weights)",
        description="Read CPU, P-core and NUMA topology from Linux sysfs and reuse the "
                    "read-only topology suggester to show llama-server thread-placement "
                    "arguments. Windows and macOS do not use Linux sysfs here, so no "
                    "placement is recommended there. It never pins threads, changes process "
                    "affinity, starts an engine, applies a setting or edits weights. Stock "
                    "weights only; no speedup is measured or claimed. The output explains "
                    "how Linux, Windows and macOS differ for this feature.",
        epilog=_ex("examples:\n  saint-tuner cpu-topology\n  saint-tuner cpu-topology --prio 2\n", prog),
        formatter_class=_Fmt)
    cpu_topology_parser.add_argument(
        "--prio", type=int, choices=range(4), default=None, metavar="0..3",
        help="optionally include llama-server priority 0 through 3")
    nh = sp.add_parser(
        "nvfp4-hints",
        help="read-only NVFP4 file hint from caller-supplied GPU, quant and published files (changes output)",
        description=("Compare a current GGUF model file and quant with caller-supplied published "
                     "NVFP4 file names using nvfp4_hints.hint. Hints only when the GPU is "
                     "Blackwell (compute capability 10.x or 12.x) and a supplied published file "
                     "names the same base model. Labeled changes output: the documented win is "
                     "prompt speed, a decode win is not established, and outputs differ from "
                     "the current quant. Stock weights only: never downloads, converts, "
                     "quantizes, merges, re-saves or edits weights, never searches the "
                     "network, runs no GPU query or engine, and claims no measured speedup. "
                     "Exit code: 0 ok, 2 missing or invalid input."),
        epilog=_ex(NVFP4_HINTS_EXAMPLES, prog), formatter_class=_Fmt)
    nh.add_argument("--gpu-name", default=None, metavar="NAME",
                    help="caller-supplied GPU name (required; never detected or invented)")
    nh.add_argument("--compute-capability", default=None, metavar="MAJOR.MINOR",
                    help="caller-supplied CUDA compute capability, for example 12.0 or 10.0 (required)")
    nh.add_argument("--model-file", default=None, metavar="FILE",
                    help="current model file name or path (required; never opened)")
    nh.add_argument("--quant", default=None, metavar="QUANT",
                    help="current GGUF quant type, for example Q4_K_M (required)")
    nh.add_argument("--published-nvfp4", action="append", default=None, metavar="FILE",
                    help="caller-supplied published NVFP4 file name; repeat for each candidate")
    nh.add_argument("--json", action="store_true", help="print the report as JSON")
    lp = sp.add_parser(
        "loop-plan",
        help="read-only shared-expert dedup plan from a caller-supplied GGUF header and optional engine log",
        description=("Report physical versus logical layers with loop_plan.loop_report and flag a "
                     "duplicated host expert cache with loop_plan.duplicate_cache_report. Reads "
                     "GGUF headers only and optionally an engine log supplied by the caller. "
                     "Stock weights only: no weights edited, no engine patched, no server "
                     "started and no Saint speedup claimed. Duplicate-cache advice quotes an "
                     "external result and never presents it as a Saint measurement. With no "
                     "GGUF path, Saint explains the inputs and invents no model. If OS support "
                     "cannot be confirmed, prints exactly: Saint could not confirm support on "
                     "this machine, so it will not recommend this. Exit code: 0 ok, 2 bad or "
                     "missing input."),
        epilog=_ex(LOOP_PLAN_EXAMPLES, prog), formatter_class=_Fmt)
    lp.add_argument("gguf", nargs="?", help="caller-supplied GGUF file to inspect read-only")
    lp.add_argument("--engine-log", default=None, metavar="FILE",
                    help="optional caller-supplied engine log to scan for a duplicated host expert cache")
    lp.add_argument("--json", action="store_true", help="print the report as JSON")
    ld = sp.add_parser(
        "loop-drafting",
        help="read-only looped-model drafting planner: pass-p agreement probe and shorter-draft defaults",
        description=("Run the loop_plan pass-p agreement probe (Update 2 item 30) on "
                     "caller-supplied draft and full-depth token id lists, and the "
                     "shorter-draft K-set defaults (Update 2 item 32) for looped or "
                     "non-looped models from --inputs PATH, --gguf PATH, --looped or "
                     "--not-looped. Reads caller-supplied files only: starts no engine, "
                     "patches no runtime, collects no tokens, changes no setting, edits "
                     "no weights, uses stock weights only, and claims no speedup. Every "
                     "kept token is verified at full depth; live self-drafting from "
                     "fewer passes (item 31) stays deferred to Update 3. Items 22, 23 "
                     "and 24 stay open for Jin: this report does not accept the bounded "
                     "identity claims. With no input, explains what is needed and exits "
                     "2. If OS support cannot be confirmed, prints exactly: Saint could "
                     "not confirm support on this machine, so it will not recommend "
                     "this. Exit code: 0 ok, 2 bad or missing input."),
        epilog=_ex(LOOP_DRAFTING_EXAMPLES, prog), formatter_class=_Fmt)
    ld.add_argument("--inputs", metavar="PATH",
                    help="caller-supplied JSON file with pass_agreement and/or shorter_drafts sections")
    ld.add_argument("--gguf", metavar="PATH",
                    help="caller-supplied GGUF header to check for loop metadata (read-only)")
    ld.add_argument("--looped", action="store_true",
                    help="compute the shorter-draft K set for a looped model")
    ld.add_argument("--not-looped", action="store_true",
                    help="compute the K set for a non-looped model")
    ld.add_argument("--json", action="store_true", help="print the report as JSON")
    mt = sp.add_parser(
        "memtruth",
        help="read-only looped-model memory truth from a caller-supplied GGUF header and optional engine log",
        description=("Report unique file bytes and unique expert bytes from the GGUF "
                     "header with memtruth.MemTruth, whether the model is looped, and "
                     "memory pressure against those unique bytes when available memory "
                     "can be read. With --log-file PATH, also report the mapped "
                     "host-expert size from the last matching log line and whether "
                     "that mapped size overstates pressure compared with unique bytes. "
                     "Reads GGUF headers only. Stock weights only: no weights edited, "
                     "no engine contacted, no server started and no Saint speedup "
                     "claimed. With no --model, Saint explains what the command needs "
                     "and invents no model. If OS support cannot be confirmed, prints "
                     "exactly: Saint could not confirm support on this machine, so it "
                     "will not recommend this. Exit code: 0 ok, 2 bad or missing input."),
        epilog=_ex(MEMTRUTH_EXAMPLES, prog), formatter_class=_Fmt)
    mt.add_argument("--model", default=None, metavar="PATH",
                    help="caller-supplied GGUF file to read the header of, read-only")
    mt.add_argument("--log-file", default=None, metavar="PATH",
                    help="optional caller-supplied engine log to scan for the mmap'd host expert line")
    mt.add_argument("--json", action="store_true", help="print the report as JSON")
    olp = sp.add_parser(
        "output-labels",
        help="read-only option list with output labels; 'changes output' stays opt-in",
        description=("List the tunable options and their output labels, reusing "
                     "output_labels.options. The default view is output-neutral: "
                     "options labeled 'changes output' (KV cache quantization "
                     "-ctk/-ctv with anything other than f16, a different quant "
                     "file) stay hidden unless you pass --include-output-changing. "
                     "Loop KV sharing is not in these builds and can never be "
                     "proposed. Optionally pass caller-supplied baseline and "
                     "candidate token lists (--baseline-tokens, "
                     "--candidate-tokens) and per-position probability lists "
                     "(--baseline-probs, --candidate-probs) so each shown "
                     "output-changing option carries the measured quality delta "
                     "from output_labels.quality_delta; Saint never invents "
                     "tokens or probabilities. put_default refuses any option "
                     "labeled 'changes output', so default proposals stay "
                     "output-neutral. Stock weights only: it edits no weights, "
                     "changes no engine setting, starts no engine and claims no "
                     "measured speedup. If OS support cannot be confirmed, it "
                     "prints exactly: Saint could not confirm support on this "
                     "machine, so it will not recommend this. "
                     "Exit code: 0 ok, 2 bad input."),
        epilog=_ex(OUTPUT_LABELS_EXAMPLES, prog), formatter_class=_Fmt)
    olp.add_argument("--include-output-changing", dest="include_output_changing",
                     action="store_true",
                     help="also list options labeled 'changes output' (opt-in); "
                          "each is marked 'changes output' and stays opt-in")
    olp.add_argument("--baseline-tokens", default=None, metavar="LIST",
                     help="caller-supplied baseline token ids (JSON list or "
                          "comma-separated); needs --candidate-tokens")
    olp.add_argument("--candidate-tokens", default=None, metavar="LIST",
                     help="caller-supplied candidate token ids (JSON list or "
                          "comma-separated); needs --baseline-tokens")
    olp.add_argument("--baseline-probs", default=None, metavar="JSON",
                     help="caller-supplied baseline per-position probabilities, "
                          "a JSON list of {token: probability} dicts; needs "
                          "--candidate-probs and both token lists")
    olp.add_argument("--candidate-probs", default=None, metavar="JSON",
                     help="caller-supplied candidate per-position probabilities, "
                          "a JSON list of {token: probability} dicts")
    olp.add_argument("--json", action="store_true", help="print the report as JSON")
    ic = sp.add_parser(
        "identity",
        help="compare caller-supplied greedy token-id JSON files (read-only)",
        description=("Compare two caller-supplied JSON files mapping prompt ids "
                     "to objects with a tokens list and optional text, reusing "
                     "identity.compare. Only identical token ids are labeled "
                     "'output unchanged'; a mismatch is labeled 'changes output'. "
                     "No server is contacted, no inference is sent, no setting is "
                     "changed, no weights are edited, and no speedup is claimed. "
                     "Uses stock weights only. If OS support cannot be confirmed, "
                     "prints exactly: Saint could not confirm support on this "
                     "machine, so it will not recommend this. Missing files are "
                     "explained without inventing token ids. Exit code: 0 compared, "
                     "2 bad or missing input."),
        epilog=_ex("examples:\n"
                   "  saint-tuner identity --baseline before.json --candidate after.json\n"
                   "  saint-tuner identity --baseline before.json "
                   "--candidate changed-output.json\n", prog),
        formatter_class=_Fmt)
    ic.add_argument("--baseline", metavar="PATH",
                    help="caller-supplied JSON map of prompt ids to token runs")
    ic.add_argument("--candidate", metavar="PATH",
                    help="caller-supplied JSON map of prompt ids to token runs")
    oexp = sp.add_parser(
        "optane-experts",
        help="read-only check whether a cold-expert or model directory is on a detected Optane drive",
        description="Detect Optane using the silicon disk probe, without querying GPUs. With no "
                    "directory, report detection only. With a directory, use findmnt and lsblk "
                    "to report whether its backing device is a detected Optane drive, and say "
                    "that Optane could hold cold expert slices. No speedup is claimed. This check "
                    "never writes, moves or deletes files, starts no engine, touches no GPU and "
                    "never formats or mounts anything. Linux uses lsblk and findmnt; Windows "
                    "storage APIs and macOS disk and mount APIs are not queried, so support "
                    "cannot be confirmed there.",
        epilog=_ex(OPTANE_EXPERTS_EXAMPLES, prog), formatter_class=_Fmt)
    oexp.add_argument("directory", nargs="?", help="cold-expert or model directory to check (read-only)")
    sp.add_parser("idle-drafter", help="advice only: CPU n-gram draft self-check next to the idle-hardware report (no speed claim)",
                        description="Read-only self-check that reuses the idle-hardware detection (an idle "
                                    "integrated GPU, an NPU or a second discrete GPU) and then proposes draft "
                                    "tokens from a fixed token history with a simple n-gram lookup, verifying "
                                    "the draft against the same lookup in pure Python standard-library code. "
                                    "The self-check runs on the CPU in this process: it starts no engine, "
                                    "touches no GPU and claims no speedup. If no idle device is detected it "
                                    "says so and still runs the CPU self-check. Where OS support cannot be "
                                    "confirmed it prints exactly: Saint could not confirm support on this "
                                    "machine, so it will not recommend this.",
                        epilog=_ex(IDLE_DRAFTER_EXAMPLES, prog), formatter_class=_Fmt)
    cr_ = sp.add_parser("cliff-replay", help="replay a log offline for the Phase 32 cliff early warning (report only)",
                        description="Reads a measurement log read-only (JSON Lines or a JSON list) "
                                    "and replays the zram approach-rate warning against the existing "
                                    "zram level thresholds: for each ttft slowdown episode it reports "
                                    "whether the new warning fired earlier, and counts false alarms "
                                    "(at most 1 per 24 h of samples is kept). Report only; no config "
                                    "is changed, nothing is restarted, the model is never edited.",
                        epilog=_ex("examples:\n  saint-tuner cliff-replay crexp/runs_prefix.jsonl\n  saint-tuner cliff-replay runs_heavy.jsonl --json\n", prog),
                        formatter_class=_Fmt)
    cr_.add_argument("logfile", nargs="?", default=None, help="path to the measurement log (read-only)")
    cr_.add_argument("--json", action="store_true", help="print the replay result as JSON")
    cr_.add_argument("--experimental-latched", action="store_true",
                     help="also replay the experimental latched combined-rate detector "
                          "(cliff32; tuned on the Dec 15 2026 crexp logs, opt-in, report only; "
                          "the shipped detector stays the default)")

    ps = sp.add_parser(
        "profile-slow",
        help="review existing llama.cpp slow-spot measurements (report only)",
        description=("Read the existing NVFP4 MoE decode and speculative-path measurement summaries under "
                     "bench/. Show measured values with their source files, or say a topic was not measured. "
                     "The data is end-to-end throughput, not kernel timing. Report only: starts no GPU, server "
                     "or model, changes no engine settings, and writes no files."),
        epilog=_ex("examples:\n  saint-tuner profile-slow\n  saint-tuner profile-slow --json\n", prog),
        formatter_class=_Fmt)
    ps.add_argument("--json", action="store_true", help="print the report as JSON")

    pstore = sp.add_parser(
        "profile-store",
        help="read-only listing of a caller-supplied profile store",
        description=("Read and list entries and keys from a caller-supplied JSONL profile store. "
                     "Optionally show the winning entry for --key HASH, including any borrowed "
                     "winner returned by the profile store. This command never creates or changes "
                     "the store and does not invent measurements."),
        epilog=_ex("examples:\n"
                   "  saint-tuner profile-store --store profiles.jsonl\n"
                   "  saint-tuner profile-store --store profiles.jsonl --key 0123abcd\n", prog),
        formatter_class=_Fmt)
    pstore.add_argument("--store", default=None, metavar="PATH",
                        help="caller-supplied JSONL profile store to read (required)")
    pstore.add_argument("--key", default=None, metavar="HASH",
                        help="print the winning entry for this key hash")

    sd = sp.add_parser(
        "specdecode",
        help="compare two caller-supplied Prometheus spec-decode metrics files (read-only)",
        description=("Read two caller-supplied local Prometheus text-format metrics files "
                     "and compare llama.cpp speculative-decoding counters. Requires both "
                     "--previous and --current files; missing counters are reported, not "
                     "invented. No server is contacted, no setting is changed, and no engine "
                     "is started. Optional cascade utility is arithmetic only and is not a "
                     "measured speedup."),
        epilog=_ex("examples:\n  saint-tuner specdecode --previous before.metrics --current after.metrics\n"
                   "  saint-tuner specdecode --previous before.metrics --current after.metrics "
                   "--tokens-per-step 4 --cost-ratio 1.5\n", prog),
        formatter_class=_Fmt)
    sd.add_argument("--previous", metavar="PATH",
                    help="caller-supplied previous Prometheus metrics text file")
    sd.add_argument("--current", metavar="PATH",
                    help="caller-supplied current Prometheus metrics text file")
    sd.add_argument("--tokens-per-step", type=float, default=None, metavar="N",
                    help="optional tokens-per-step value for cascade utility arithmetic")
    sd.add_argument("--cost-ratio", type=float, default=None, metavar="RATIO",
                    help="optional verify-step to plain-step cost ratio")

    dp = sp.add_parser(
        "draft-policy",
        help="compute a draft policy from caller-supplied sweep records (read-only)",
        description=("Compute a per-workload speculative-decoding policy by reusing "
                     "draft_policy.build_policy on caller-supplied sweep records. "
                     "Identity is checked before any candidate is considered. This "
                     "command runs no sweep, starts no server, changes no setting, "
                     "uses stock weights only, and reports no new measured speedup. "
                     "Without --records, it explains the required input and invents "
                     "no results. OS support is explained for Linux, Windows and "
                     "macOS; unknown support withholds a recommendation."),
        epilog=_ex("examples:\n"
                   "  saint-tuner draft-policy --records sweep-records.json\n"
                   "  saint-tuner draft-policy --records sweep-records.json "
                   "--min-gain-pct 5\n", prog),
        formatter_class=_Fmt)
    dp.add_argument("--records", metavar="PATH",
                    help="caller-supplied JSON file containing sweep record objects")
    dp.add_argument("--min-gain-pct", type=float, default=3.0, metavar="PCT",
                    help="minimum median decode gain percentage (default: 3.0)")

    sc = sp.add_parser(
        "spec-candidates",
        help="build speculative decoding candidates from caller-supplied inputs (read-only)",
        description=("Build the Update 2 step 15 candidate list by reusing "
                     "spec_candidates.build_candidates on a caller-supplied JSON "
                     "inputs file: the build's llama-server help text, its draft "
                     "files with sizes, and the free VRAM in MiB after the target "
                     "model and its KV cache. This command runs no llama-server, "
                     "starts no server, measures no GPU, changes no setting, uses "
                     "stock weights only, and reports no measured speedup. "
                     "Without --inputs, it explains the required input and invents "
                     "no candidates. OS support is explained for Linux, Windows "
                     "and macOS; unknown support withholds a recommendation."),
        epilog=_ex("examples:\n"
                   "  saint-tuner spec-candidates --inputs spec-inputs.json\n"
                   "  saint-tuner spec-candidates\n", prog),
        formatter_class=_Fmt)
    sc.add_argument("--inputs", metavar="PATH",
                    help="caller-supplied JSON file with help_text, draft_files "
                         "and free_vram_mib")
    cm = sp.add_parser(
        "cost-model",
        help="read-only cost model from caller-supplied numbers (estimate, not a measured speedup)",
        description=("Compute cost-model arithmetic by reusing cost_model functions on "
                     "caller-supplied numbers in a JSON file. The file may supply decode "
                     "roofline inputs, an acceptance list with step costs for best draft "
                     "length, and candidate predictions for ranking. This command does not "
                     "benchmark, start a server, change a setting, or present the arithmetic "
                     "as a measured speedup. Without --inputs, it explains the required input "
                     "and invents no numbers. OS support is explained for Linux, Windows and "
                     "macOS; unknown support withholds a recommendation."),
        epilog=_ex("examples:\n"
                   "  saint-tuner cost-model --inputs cost-inputs.json\n"
                   "  saint-tuner cost-model --inputs cost-inputs.json --json\n", prog),
        formatter_class=_Fmt)
    cm.add_argument("--inputs", metavar="PATH",
                    help="caller-supplied JSON file with decode, draft_length, or rank inputs")
    cm.add_argument("--json", action="store_true", help="print the estimate as JSON")

    spp = sp.add_parser(
        "spec-policy",
        help="replay caller-supplied per-step draft length and early-stop observations (read-only, off by default)",
        description=("Replay caller-supplied observations through spec_policy.KPolicy "
                     "and spec_policy.SessionSwitch and print the chosen K for the "
                     "next step and whether drafting stays on. Requires --inputs PATH, "
                     "a JSON file with an observations list (k, n_accepted, seconds, "
                     "plus optional tokens, t_k, t_0) and optional policy and switch "
                     "config. Report only: starts no engine, runs no measurement, "
                     "changes no setting, edits no weights, uses stock weights only, "
                     "and claims no speedup. Items 23 and 24 stay open for Jin: this "
                     "command reports the policy calculation only and does not accept "
                     "the bounded identity claims. Both features stay off by default; "
                     "this is a report of the policy calculation, not a change to "
                     "generation. Without --inputs, explains what is needed and "
                     "exits 2 without inventing observations. If OS support cannot "
                     "be confirmed, prints exactly: Saint could not confirm support "
                     "on this machine, so it will not recommend this. "
                     "Exit code: 0 ok, 2 bad or missing input."),
        epilog=_ex(SPEC_POLICY_EXAMPLES, prog),
        formatter_class=_Fmt)
    spp.add_argument("--inputs", metavar="PATH",
                     help="caller-supplied JSON file with policy observations")
    spp.add_argument("--json", action="store_true", help="print the replay report as JSON")

    sr = sp.add_parser(
        "spec-run",
        help="preview or explicitly run a caller-supplied saint-spec executable",
        description=("Run a caller-supplied saint-spec executable only after explicit "
                     "approval with --yes; without it, preview only. K defaults to 0 "
                     "with drafting disabled. Fixed K>0 requires --enable-drafting; "
                     "adaptive mode is explicit opt-in, requires a draft model, spec "
                     "type, positive --max-k, and a K set containing 0. Drafting "
                     "changes output."),
        epilog=_ex("examples:\n"
                   "  saint-tuner spec-run --engine ./saint-spec --model model.gguf "
                   "--prompt 'Hello' --n-predict 64\n"
                   "  saint-tuner spec-run --engine ./saint-spec --model model.gguf "
                   "--prompt 'Hello' --yes\n"
                   "  saint-tuner spec-run --engine ./saint-spec --model model.gguf "
                   "--prompt 'Hello' --k 3 --enable-drafting --draft-model draft.gguf "
                   "--spec-type draft-mtp --max-k 4 --yes\n"
                   "  saint-tuner spec-run --engine ./saint-spec --model model.gguf "
                   "--prompt 'Hello' --mode adaptive --draft-model draft.gguf "
                   "--spec-type draft-mtp --max-k 7 --yes\n", prog),
        formatter_class=_Fmt)
    sr.add_argument("--engine", required=True, metavar="PATH",
                    help="caller-supplied saint-spec executable")
    sr.add_argument("--model", required=True, metavar="PATH",
                    help="caller-supplied target model file")
    sr.add_argument("--prompt", required=True,
                    help="prompt text to send to saint-spec")
    sr.add_argument("--n-predict", type=int, default=128, metavar="N",
                    help="maximum generated tokens (default: 128)")
    sr.add_argument("--k", type=int, default=0,
                    help="fixed draft length; default 0 disables drafting")
    sr.add_argument("--mode", choices=("fixed", "adaptive"), default="fixed",
                    help="fixed K (default) or explicit adaptive per-step K selection")
    sr.add_argument("--k-set", metavar="WIDTHS",
                    help="adaptive comma-separated K widths; must include 0 and positive K")
    sr.add_argument("--enable-drafting", action="store_true",
                    help="explicitly opt in to K>0 drafting (changes output)")
    sr.add_argument("--draft-model", metavar="PATH",
                    help="caller-supplied draft model required for K>0")
    sr.add_argument("--spec-type", metavar="TYPE",
                    help="llama.cpp speculative type required for K>0")
    sr.add_argument("--max-k", type=int, metavar="N",
                    help="positive llama.cpp --spec-draft-n-max required for K>0")
    sr.add_argument("--ctx-size", type=int, metavar="N",
                    help="optional context size passed through to saint-spec")
    sr.add_argument("--threads", type=int, metavar="N",
                    help="optional CPU thread count passed through to saint-spec")
    sr.add_argument("--n-gpu-layers", type=int, metavar="N",
                    help="optional llama.cpp GPU layer count (0 keeps model layers on CPU)")
    sr.add_argument("--result", metavar="PATH",
                    help="engine JSON result path (default: unique safe path; /tmp is refused)")
    sr.add_argument("--yes", action="store_true",
                    help="run the caller-supplied executable (default: preview only)")

    rm = sp.add_parser(
        "restart-manager",
        help="report restart rules (default) or manage an explicitly approved local server",
        description=("Explain the restart manager rules. Saint starts and stops only "
                     "llama-server processes that Saint started itself in this session, "
                     "and every start or restart needs explicit approval. This command "
                     "is report-only by default and does not create a run directory. "
                     "Optional --manage starts one loopback llama-server process owned "
                     "by this command; --approve-start is required, each restart and "
                     "stop is confirmed interactively, 'restart auto' selects a draft "
                     "length from this server's measured acceptance, and --run-dir "
                     "must be fresh. "
                     "It never uses systemd or port 8080. Optional --journal PATH reads "
                     "a caller-supplied restarts journal and summarizes events. If OS support cannot be "
                     "confirmed, prints exactly: Saint could not confirm support on "
                     "this machine, so it will not recommend this."),
        epilog=_ex("examples:\n  saint-tuner restart-manager\n"
                   "  saint-tuner restart-manager --journal restarts.jsonl\n"
                   "  saint-tuner restart-manager --manage --approve-start --model model.gguf "
                   "--port 18190 --draft-length 4 --run-dir restarts-run\n"
                   "  managed prompt: restart auto\n", prog),
        formatter_class=_Fmt)
    rm.add_argument("--manage", action="store_true",
                    help="start an owned loopback server and accept manual or measured draft-length restarts")
    rm.add_argument("--approve-start", action="store_true",
                    help="explicitly approve starting the server when --manage is selected")
    rm.add_argument("--model", metavar="PATH", help="existing GGUF model for managed mode")
    rm.add_argument("--port", type=int, metavar="N", help="managed server loopback port (never 8080)")
    rm.add_argument("--draft-length", type=int, metavar="N",
                    help="initial non-negative --spec-draft-n-max value")
    rm.add_argument("--gpu-layers", type=int, metavar="N",
                    help="optional non-negative llama-server GPU layer count")
    rm.add_argument("--gpu-layers-draft", type=int, metavar="N",
                    help="optional non-negative llama-server draft-model GPU layer count")
    rm.add_argument("--spec-type", choices=SPEC_TYPES, default="none",
                    help="speculative decoding type (default: none)")
    rm.add_argument("--draft-model", metavar="PATH",
                    help="existing draft GGUF required for draft-* speculative types")
    rm.add_argument("--run-dir", metavar="PATH",
                    help="fresh directory for managed server logs and append-only journal")
    rm.add_argument("--journal", default=None, metavar="PATH",
                    help="caller-supplied restart journal to summarize read-only")
    rm.add_argument("--json", action="store_true", help="print the report as JSON")

    ms = sp.add_parser(
        "metrics-source",
        help="parse caller-supplied local Prometheus metrics and llama.cpp log files (read-only)",
        description=("Parse one or both caller-supplied local files: Prometheus text metrics "
                     "and/or a llama.cpp timing log. Also prints the ordered metrics-path "
                     "fallback chain for reference only. Does not contact a server, scrape "
                     "the network, start an engine, or invent metrics."),
        epilog=_ex("examples:\n  saint-tuner metrics-source --metrics-file server.metrics\n"
                   "  saint-tuner metrics-source --log-file server.log\n"
                   "  saint-tuner metrics-source --metrics-file server.metrics "
                   "--log-file server.log\n", prog),
        formatter_class=_Fmt)
    ms.add_argument("--metrics-file", metavar="PATH",
                    help="caller-supplied local Prometheus text metrics file")
    ms.add_argument("--log-file", metavar="PATH",
                    help="caller-supplied local llama.cpp timing log")
    dc = sp.add_parser(
        "dio-check",
        help="replay caller-supplied direct I/O A/B measurements (read-only)",
        description=("Replay already recorded paired current and direct-I/O prompt_tps and "
                     "decode_tps measurements from a caller-supplied JSON file. Each pair "
                     "also needs identity_ok. This does not benchmark, start an engine, use "
                     "the GPU, apply a setting, or restart anything."),
        epilog=_ex("examples:\n  saint-tuner dio-check --measurements recorded-pairs.json\n", prog),
        formatter_class=_Fmt)
    dc.add_argument("--measurements", metavar="PATH",
                    help="caller-supplied JSON file of at least 3 paired recorded measurements")

    hp = sp.add_parser(
        "headroom",
        help="read-only speculation headroom check from caller-supplied byte counts",
        description=("Pass caller-supplied free VRAM after target model weights and KV, "
                     "draft weights, draft KV, and verify-buffer sizes in bytes. "
                     "The optional safety margin defaults to 512 MiB. Direct-I/O or "
                     "page-cache churn flags prevent speculation from being offered. "
                     "The check reuses headroom.check and does not measure a GPU, start "
                     "a server, change a setting, read or modify weights, or claim a "
                     "measured speedup. Stock weights only. If OS support cannot be "
                     "confirmed, prints exactly: Saint could not confirm support on "
                     "this machine, so it will not recommend this. Exit code: 0 ok, "
                     "2 missing or invalid input."),
        epilog=_ex("examples:\n"
                   "  saint-tuner headroom --free-vram 4294967296 --draft-weights 536870912 --draft-kv 268435456 --verify-buffer 134217728\n"
                   "  saint-tuner headroom --free-vram 4294967296 --draft-weights 536870912 --draft-kv 268435456 --verify-buffer 134217728 --direct-io\n",
                   prog),
        formatter_class=_Fmt)
    hp.add_argument("--free-vram", type=int, default=None, metavar="BYTES",
                    help="caller-supplied free VRAM after target model weights and KV")
    hp.add_argument("--draft-weights", type=int, default=None, metavar="BYTES",
                    help="caller-supplied draft weight size")
    hp.add_argument("--draft-kv", type=int, default=None, metavar="BYTES",
                    help="caller-supplied draft KV and compute buffer size")
    hp.add_argument("--verify-buffer", type=int, default=None, metavar="BYTES",
                    help="caller-supplied verify buffer size for maximum K")
    hp.add_argument("--safety-margin", type=int, default=None, metavar="BYTES",
                    help="safety margin in bytes (default: 536870912)")
    hp.add_argument("--direct-io", action="store_true",
                    help="mark direct I/O as active; speculation is not offered")
    hp.add_argument("--page-cache-churn", action="store_true",
                    help="mark page-cache churn; speculation is not offered")

    tta = sp.add_parser(
        "time-to-answer",
        help="report time to a finished answer from saved completion responses",
        description=("Read one or more saved llama.cpp /completion or OpenAI-style completion "
                     "response JSON files and report their time to a finished answer. Uses only "
                     "timings present in the files, or a saved wall_s value. Does not send requests, "
                     "start a server or model, change settings, or write files."),
        epilog=_ex("examples:\n  saint-tuner time-to-answer response.json\n"
                   "  saint-tuner time-to-answer run-a.json run-b.json --json\n", prog),
        formatter_class=_Fmt)
    tta.add_argument("responses", nargs="+", help="saved completion response JSON file")
    tta.add_argument("--json", action="store_true", help="print the report as JSON")

    sl = sp.add_parser(
        "speed-levers",
        help="advice only: four ways to get past about 350 tok/s with stock weights",
        description=("Lists four speed levers in plain language: smaller packs, accepting more tokens "
                     "per check with better drafts or deeper drafting such as DFlash, fitting more of "
                     "the model in VRAM, and serving several requests at once. Each lever says whether "
                     "it changes output and whether it is opt-in, shows existing measurements from "
                     "matching bench files when present, or says a topic was not measured. Output-changing "
                     "options are labeled changes output and stay opt-in. Advice only: starts no GPU, "
                     "server or model and changes no engine setting."),
        epilog=_ex(SPEED_LEVERS_EXAMPLES, prog), formatter_class=_Fmt)
    sl.add_argument("--json", action="store_true", help="print the report as JSON")

    tq = sp.add_parser(
        "turboquant",
        help="read-only: report TurboQuant KV support per engine from the upgrade stacker",
        description=("Read-only report of TurboQuant KV cache compression (turbo3 or turbo4) "
                     "support for every engine the upgrade stacker knows, reusing the stacker's "
                     "applicability verdicts and reasons without inventing support. TurboQuant KV "
                     "changes output and stays opt-in. Saint does not apply it, edit weights, start "
                     "an engine or claim a measured speedup. If OS support cannot be confirmed, Saint "
                     "prints exactly: Saint could not confirm support on this machine, so it will not "
                     "recommend this."),
        epilog=_ex(TURBOQUANT_EXAMPLES, prog), formatter_class=_Fmt)
    tq.add_argument("--json", action="store_true", help="print the report as JSON")

    us = sp.add_parser(
        "upgrade-stacker",
        help="read-only: stackable upgrade methods per engine (applicability matrix and stack result)",
        description=("Read-only front end for the upgrade stacker. Requires --engine NAME, an "
                     "engine adapter name the stacker knows (for example llama.cpp); Saint does "
                     "not invent an engine name. With only --engine it prints the applicability "
                     "matrix and the stackable combinations for that engine. With --methods and "
                     "comma-separated method ids it prints the stack result instead. Output-changing "
                     "methods are marked changes output and stay opt-in. This command takes no "
                     "measurements, so nothing it prints is ever labeled verified: an estimate is "
                     "never presented as verified, and a stacked combination is never presented as "
                     "verified without a caller-supplied measurement of that exact combination. "
                     "It never measures, installs, starts or switches anything, and it uses stock "
                     "weights only. If OS support cannot be confirmed, it prints exactly: Saint "
                     "could not confirm support on this machine, so it will not recommend this. "
                     "Exit code: 0 report printed, 2 missing or invalid input."),
        epilog=_ex(UPGRADE_STACKER_EXAMPLES, prog), formatter_class=_Fmt)
    us.add_argument("--engine", default=None, metavar="NAME",
                    help="engine adapter name the stacker knows (required; Saint does not invent one)")
    us.add_argument("--methods", default=None, metavar="IDS",
                    help="comma-separated method ids to print a stack result instead of the matrix")
    us.add_argument("--json", action="store_true", help="print the report as JSON")

    pc = sp.add_parser(
        "prompt-cache",
        help="read-only: advise on prompt cache reuse (cache_prompt, n_cache_reuse, --slot-save-path)",
        description=("Read-only analysis of recent request prompts from one workload, passed in "
                     "by the caller. Reuses prompt_cache.analyze to advise on the cache_prompt "
                     "and n_cache_reuse per-request fields and the --slot-save-path restart "
                     "flag. Every knob is labeled output-neutral: cache reuse returns the same "
                     "tokens for the same prompt. Use --replay PATH instead to compare equivalent recorded runs with "
                     "token and tool checks. Replay only ranks recorded runs and changes nothing. Prompt analysis accepts one or more --prompt "
                     "arguments or --prompt-file PATH with one prompt per line; with no prompts "
                     "it explains what the command needs. Saint does not invent prompts, does "
                     "not send a request, restart a server, apply a setting or edit weights, and "
                     "claims no measured speedup. If OS support cannot be confirmed, Saint "
                     "prints exactly: Saint could not confirm support on this machine, so it "
                     "will not recommend this."),
        epilog=_ex(PROMPT_CACHE_EXAMPLES, prog), formatter_class=_Fmt)
    pc.add_argument("--replay", metavar="PATH",
                    help="rank recorded cache runs by total time to first token, requiring "
                         "identical greedy tokens and successful tool checks. Read JSON "
                         "from PATH or - for stdin. See docs/cache-replay.md")
    pc.add_argument("--replay-convert", metavar="TRACES",
                    help="convert recorded MLX traces into replay JSON and print it. "
                         "Requires --manifest TURNS. Does not rank unless you pass the output to --replay")
    pc.add_argument("--manifest", metavar="TURNS",
                    help="turn id to kind JSON for --replay-convert, or - for stdin")
    pc.add_argument("--replay-baseline", metavar="NAME", default="cache",
                    help="baseline run name for --replay-convert (default: cache)")
    pc.add_argument("--memory-cap-gb", type=float, default=None, metavar="GB",
                    help="reject replay runs whose recorded peak_gb exceeds this cap")
    pc.add_argument("--write-card", metavar="PATH", default=None,
                    help="write a descriptive build card from the winning replay run. "
                         "PATH ending in .json writes the profile JSON, PATH ending in .png writes the card PNG, "
                         "otherwise PATH.json and PATH.png are written. Existing files are not overwritten")
    pc.add_argument("--prompt", action="append", default=None, metavar="TEXT",
                    help="one recent request prompt; repeatable")
    pc.add_argument("--prompt-file", action="append", default=None, metavar="PATH",
                    help="file with one prompt per line; repeatable")
    pc.add_argument("--restarts-seen", type=int, default=0, metavar="N",
                    help="server restarts this workload has lived through (default: 0)")
    pc.add_argument("--json", action="store_true", help="print the report as JSON")

    from . import reuse_hints_cli
    rh = sp.add_parser(
        "reuse-hints",
        help="read-only advice for n-gram RAM residency and prefix reuse",
        description=("Print the existing n-gram RAM residency and prefix reuse "
                     "hints for caller-supplied workload facts. Advice only: "
                     "nothing is started or changed and no speedup is claimed. "
                     "An unconfirmed OS withholds both recommendations."),
        epilog=_ex(reuse_hints_cli.EXAMPLES, prog), formatter_class=_Fmt)
    rh.add_argument("--spec-type", default=None, metavar="TYPE",
                    help="caller-supplied speculative drafting type")
    rh.add_argument("--agent-loop", action="store_true",
                    help="the caller's workload is an agent loop")
    rh.add_argument("--shared-prefix-tokens", type=reuse_hints_cli.non_negative_int, default=0,
                    metavar="COUNT",
                    help="caller-measured or estimated shared prefix length (default: %(default)s)")
    rh.add_argument("--min-prefix-tokens", type=reuse_hints_cli.non_negative_int, default=512,
                    metavar="COUNT",
                    help="minimum shared prefix for the hint (default: %(default)s)")

    from . import graph_bar_cli
    graph_bar_cli.add_cli_parser(sp, prog)

    from . import cliff_cli
    cliff_cli.add_cli_parser(sp, prog)

    bt = sp.add_parser(
        "batch-tuning",
        help="read-only: propose batch, thread and flash-attention candidates for a paired A/B",
        description=("Read-only candidate grid for -b/--batch-size, -ub/--ubatch-size, "
                     "-t/--threads, -tb/--threads-batch and -fa/--flash-attn, reusing "
                     "batch_tuning.suggest. Accepts --p-cores, --e-cores and --offload "
                     "gpu|partial|cpu_experts. When core counts are omitted on Linux, "
                     "reads cpu_topology.detect (/sys) and never invents counts when "
                     "topology cannot be read. With missing --offload it explains what "
                     "the command needs. Candidates are labeled output-neutral, and the "
                     "flash-attention toggle is output-neutral, identity-checked; no "
                     "measured speedup is claimed. Saint does not start an engine, "
                     "restart a server, apply a setting or edit weights. If OS support "
                     "cannot be confirmed, Saint prints exactly: Saint could not confirm "
                     "support on this machine, so it will not recommend this."),
        epilog=_ex(BATCH_TUNING_EXAMPLES, prog), formatter_class=_Fmt)
    bt.add_argument("--p-cores", type=int, default=None, metavar="N",
                    help="physical performance-core count (default: cpu_topology.detect on Linux)")
    bt.add_argument("--e-cores", type=int, default=None, metavar="N",
                    help="physical efficiency-core count (default: cpu_topology.detect on Linux)")
    bt.add_argument("--offload", choices=batch_tuning.OFFLOAD_STATES, default=None,
                    help="GPU offload state: gpu, partial or cpu_experts (default: explain what is needed)")
    bt.add_argument("--current-flash-attn", choices=("on", "off", "auto"), default=None,
                    help="current -fa/--flash-attn value (default: not on)")
    bt.add_argument("--json", action="store_true", help="print the report as JSON")

    ec = sp.add_parser(
        "engine-catalog",
        help="advice only: list semi-trusted inference engines and their trust/output labels",
        description=("Print the semi-trusted engine catalog with trust tier, hardware, formats, "
                     "speculative-decoding support, winning regime and source for each entry. "
                     "Optionally provide a local GGUF to include a machine/model-aware, "
                     "advice-only engine choice. "
                     "It helps by naming which engines are plausible for this hardware and "
                     "model in plain words, with pros and cons shown by default; optional "
                     "technical detail is available with --technical. OS notes explain how "
                     "Linux, Windows and macOS differ for the engines the catalog names; an "
                     "unknown OS withholds the recommendation. "
                     "This is advice only: Saint never launches, downloads, installs or switches "
                     "an engine."),
        epilog=_ex(ENGINE_CATALOG_EXAMPLES, prog), formatter_class=_Fmt)
    ec.add_argument("model", nargs="?", metavar="GGUF",
                    help="optional local GGUF for a hardware-aware advice-only choice")
    ec.add_argument("--json", action="store_true", help="print the catalog as JSON")

    cu = sp.add_parser(
        "check-updates",
        help="explicit engine update check (network only on this command, report only)",
        description=("Check upstream releases or tags for every cataloged engine "
                     "and PyPI versions where configured, compare with the "
                     "cataloged baseline and locally detected Python package or "
                     "known binary version (--version, read-only), and report "
                     "up to date, update available, catalog behind, upstream "
                     "checked catalog unpinned, no upstream releases or tags, "
                     "upstream not found, no upstream check or offline/unavailable. Uses a "
                     "6 hour local cache (XDG_CACHE_HOME or ~/.cache) bypassable "
                     "with --refresh. GitHub requests use GITHUB_TOKEN or GH_TOKEN "
                     "when set and never print tokens. Normal tuning, ascend, "
                     "studio, share, import and benchmark runs never phone home. "
                     "Report only: never edits the catalog or installs anything. "
                     "Offline, timeout and rate-limit states exit 0."),
        epilog=_ex("examples:\n  saint-tuner check-updates\n"
                   "  saint-tuner check-updates --json\n"
                   "  saint-tuner check-updates --refresh\n", prog),
        formatter_class=_Fmt)
    cu.add_argument("--json", action="store_true", help="print the update report as JSON")
    cu.add_argument("--refresh", action="store_true",
                    help="bypass the 6 hour cache and fetch upstream again")
    cu.add_argument("--timeout", type=float, default=5.0, metavar="SECONDS",
                    help="per-request network timeout in seconds (default: 5.0)")

    en = sp.add_parser(
        "engines",
        help="list catalog engines offline, or check updates with --check-updates",
        description=("Without --check-updates, print the offline catalog engine "
                     "name list (zero network). With --check-updates, run the "
                     "explicit upstream release scanner with a 6 hour cache, "
                     "optional --json and --refresh, and report-only output."),
        epilog=_ex("examples:\n  saint-tuner engines\n"
                   "  saint-tuner engines --check-updates\n"
                   "  saint-tuner engines --check-updates --json --refresh\n", prog),
        formatter_class=_Fmt)
    en.add_argument("--check-updates", action="store_true",
                    help="explicitly check upstream engine releases online")
    en.add_argument("--json", action="store_true", help="print JSON output")
    en.add_argument("--refresh", action="store_true",
                    help="with --check-updates, bypass the 6 hour cache")
    en.add_argument("--timeout", type=float, default=5.0, metavar="SECONDS",
                    help="per-request timeout with --check-updates (default: 5.0)")
    en.add_argument("--launch-commands", action="store_true",
                    help="print runnable launch commands from the engine adapter registry")
    en.add_argument("--model", default=None, metavar="PATH",
                    help="model path (optional) for --launch-commands")
    en.add_argument("--engine", default=None, metavar="NAME",
                    help="restrict --launch-commands to one canonical engine")

    ad = sp.add_parser(
        "ascend",
        help="one-command upgrade scan with live progress, Best of Saint summary, and safe apply",
        description=("Run every upgrade check in one read-only pass "
                     "(os, find-models, memory cap, engine-catalog/engine-recommender, "
                     "autofit, big-MoE SSD streaming, context/quant balance, cold-experts, "
                     "prompt-cache, roofline, idle hardware, and opt-in output levers) with "
                     "a live TTY progress bar and a dynamic Best of Saint summary. Tier 1 "
                     "keeps stock weights and f16 KV (MoE CPU placement can change greedy output), tier 2 is opt-in changes output, and "
                     "tier 3 is manual at-your-own-risk hardware. Nothing is written or "
                     "launched on --dry-run or --json. Piped stdin never prompts or launches "
                     "(explicit --yes can still save the stock Tier 1 profile). After "
                     "Apply? y/N saves a profile, timestamped backups and an OS-appropriate "
                     "launcher script with undo instructions, an installed engine can be "
                     "offered a separate Launch now? y/N prompt. Windows and macOS are "
                     "runnable macOS and Windows commands are built and unit-tested, with live GPU benchmarks post-release; Linux is live. Unknown OS prints exactly: Saint could not "
                     "confirm support on this machine, so it will not recommend this."),
        epilog=_ex(ASCEND_EXAMPLES, prog), formatter_class=_Fmt)
    ad.add_argument("--model", metavar="PATH", default=None,
                    help="optional local GGUF model for the model-aware checks")
    ad.add_argument("--dirs", action="append", metavar="DIR", default=None,
                    help="directory to scan for local models; repeatable")
    ad.add_argument("--technical", action="store_true",
                    help="print technical details for each checked record")
    ad.add_argument("--json", action="store_true", help="print the plan as JSON")
    ad.add_argument("--engine-path", metavar="PATH", default=None,
                    help="optional engine binary path for the cuda-runtime-check")
    ad.add_argument("--prompt", action="append", metavar="TEXT", default=None,
                    help="prompt text for prompt-cache analysis; repeatable")
    ad.add_argument("--prompt-file", action="append", metavar="PATH", default=None,
                    help="prompt JSON file for prompt-cache analysis; repeatable")
    ad.add_argument("--restarts-seen", type=int, default=0, metavar="N",
                    help="number of cache restarts seen by prompt-cache (default 0)")
    ad.add_argument("--active-gib", type=float, default=None, metavar="GIB",
                    help="active-weight gib for the roofline check")
    ad.add_argument("--bandwidth-gbs", type=float, default=None, metavar="GB/S",
                    help="bandwidth in GiB/s for the roofline check")
    ad.add_argument("--measured-tps", type=float, default=None, metavar="TPS",
                    help="measured tokens per second for the roofline check")
    ad.add_argument("--acceptance", type=float, default=None, metavar="P",
                    help="draft acceptance rate for the roofline check")
    ad.add_argument("--draft-cost", type=float, default=None, metavar="C",
                    help="draft cost for the roofline check (paired with --acceptance)")
    ad.add_argument("--draft-k", type=int, default=None, metavar="K",
                    help="draft lookahead for the roofline check")
    ad.add_argument("--spec-type", default="ngram", metavar="SPEC",
                    help="n-gram spec type for the output-changing residency hint")
    ad.add_argument("--shared-prefix-tokens", type=int, default=512, metavar="N",
                    help="shared prefix tokens for the prefix-reuse hint")
    ad.add_argument("--is-reasoning-model", action="store_true",
                    help="enable the thinking-budget hint for a reasoning model")
    ad.add_argument("--budget-tokens", type=int, default=None, metavar="N",
                    help="thinking budget tokens for a reasoning model")
    ad.add_argument("--n-cpu-moe", action="store_true",
                    help="opt-in: keep some MoE experts on CPU (changes output)")
    ad.add_argument("--goal", default=None, metavar="GOAL",
                    help="optional goal: ssd-moe forces big-MoE SSD streaming mode")
    ad.add_argument("--big-moe", action="store_true",
                    help="force big-MoE SSD streaming mode (mmap, cold experts, KV split)")
    ad.add_argument("--context", type=int, default=None, metavar="TOKENS",
                    help="optional target context tokens for the context/quant balancer")
    ad.add_argument("--dry-run", action="store_true",
                    help="print the full plan and never prompt or write anything")
    ad.add_argument("--no-prompt", action="store_true",
                    help="print the full plan and skip the interactive Apply? y/N prompt")
    ad.add_argument("--yes", "-y", action="store_true",
                    help="non-interactive confirmation for Tier 1 (never applies Tier 2 or Tier 3)")
    ad.add_argument("--apply-dir", metavar="PATH", default=None,
                    help="directory where the applied profile, timestamped backups and audit log are written (default: SAINT_ASCEND_DIR or ~/.config/saint-tuner/ascend)")
    ad.add_argument("--launch", action="store_true",
                    help="offer Launch now? y/N after Apply decision when the recommended engine binary is installed (never auto-launches)")
    ad.add_argument("--no-progress", action="store_true",
                    help="disable the live TTY progress bar (non-TTY and --json already emit no progress)")
    ad.add_argument("--full", action="store_true",
                    help="print the full per-check detail and technical values")

    from . import terminal_studio as _tstudio
    st = sp.add_parser(
        "studio",
        help="interactive Custom Build Studio with live tradeoff bars and reproducible specs",
        description=("Explore and dial in a custom model build in the terminal: model selection, "
                     "MemoryMax RAM cap, context length, stock f16 KV vs opt-in q8_0/q4_0 KV "
                     "(changes output), GPU/CPU layer split (MoE -ngl 99 --n-cpu-moe N; dense "
                     "-ngl 99 full including output layer or partial -ngl N with zero --n-cpu-moe), and engine comparison across the 44-engine "
                     "catalog. Redraws VRAM fit, RAM/SSD spill and context-cliff tradeoff bars. "
                     "Exports deterministic JSON manifests with SHA-256 spec digests and offline "
                     "SAINT1 codes that omit hardware specs, paths, usernames and hostnames by "
                     "default. Linux is live-verified; runnable macOS and Windows commands are built and unit-tested, with live GPU benchmarks post-release; unknown "
                     "OS prints: Saint could not confirm support on this machine, so it will "
                     "not recommend this."),
        epilog=_ex(STUDIO_EXAMPLES, prog), formatter_class=_Fmt)
    st.add_argument("--model", default=None, metavar="PATH",
                    help="explicit model file (GGUF header read read-only when present)")
    st.add_argument("--dirs", action="append", default=None, metavar="DIR",
                    help="extra folder to scan for local models (repeatable)")
    st.add_argument("--no-scan", action="store_true",
                    help="skip local model directory scan and use --model or defaults")
    mode_grp = st.add_mutually_exclusive_group()
    mode_grp.add_argument("--moe", dest="moe", action="store_true", default=None,
                          help="treat model as MoE and use -ngl 99 --n-cpu-moe N")
    mode_grp.add_argument("--dense", dest="moe", action="store_false",
                          help="treat model as dense and emit -ngl 99 for full offload or -ngl N partial, with zero --n-cpu-moe")
    st.add_argument("--context", type=int, default=None,
                    choices=list(_tstudio.CONTEXT_CHOICES), metavar="TOKENS",
                    help="context tokens: 2048, 4096, 8192, 16384, 32768 or 65536")
    st.add_argument("--memory-cap-gib", "--cap-gib", type=float, default=None, metavar="GIB",
                    help="MemoryMax RAM cap in GiB (wraps Linux launch in systemd-run scope)")
    st.add_argument("--load-mode", dest="load_mode", default=None,
                    choices=["auto", "mmap", "mmap+mlock"],
                    help="override model load mode (-lm); default matches the ascend recommendation")
    st.add_argument("--kv-type", default=None, choices=list(_tstudio.KV_CHOICES), metavar="KV",
                    help="KV cache type: f16 stock default, q8_0 or q4_0 (changes output)")
    st.add_argument("--quant-label", default=None, metavar="QUANT",
                    help="weight quant label (default: model quant; alternate quant changes output)")
    st.add_argument("--gpu-layers", type=int, default=None, metavar="N",
                    help="dense model -ngl layer count (>= block_count means full offload via -ngl 99)")
    st.add_argument("--cpu-layers", type=int, default=None, metavar="N",
                    help="MoE model --n-cpu-moe CPU expert layer count")
    st.add_argument("--engine", default=None, choices=list(_tstudio.ENGINE_NAMES), metavar="NAME",
                    help="engine from the 44-engine catalog (default: llama.cpp)")
    st.add_argument("--ssd-streaming", action="store_true",
                    help="force MoE SSD expert streaming mode for tradeoff exploration")
    st.add_argument("--include-hardware", action="store_true",
                    help="opt-in: include GPU name, VRAM, RAM and OS summary in the SAINT1 code")
    st.add_argument("--technical", action="store_true",
                    help="show canonical profile and technical detail")
    st.add_argument("--summary", action="store_true",
                    help="print one non-interactive Studio summary with tradeoff bars and exit")
    st.add_argument("--json", action="store_true",
                    help="print one deterministic JSON manifest on stdout and exit")
    st.add_argument("--export-spec", action="store_true",
                    help="print the reproducible JSON spec manifest (with SAINT1 code) and exit")
    st.add_argument("--qr", action="store_true",
                    help="include Unicode half-block terminal QR for the SAINT1 code")
    st.add_argument("--vram-gib", type=float, default=None, metavar="GIB",
                    help="lab planning override for total VRAM GiB (estimates only, not exported by default)")
    st.add_argument("--ram-gib", type=float, default=None, metavar="GIB",
                    help="lab planning override for total RAM GiB (estimates only, not exported by default)")

    sh = sp.add_parser(
        "share",
        help="offline SAINT1-... setup code and QR SVG from the Ascend plan (zero network)",
        description=("Generate a compact, checksummed SAINT1-... setup sharing code "
                     "offline from the current Ascend plan with optional explicit "
                     "overrides. Uses a strict typed allowlist of safe tuning "
                     "parameters only; never includes file paths, usernames or "
                     "hostnames. PC hardware specs are omitted by default and "
                     "included only with --include-hardware. Never applies, "
                     "launches or writes anything."),
        epilog=_ex(SHARE_EXAMPLES, prog), formatter_class=_Fmt)
    sh.add_argument("--model", default=None, metavar="PATH",
                    help="optional model path for the read-only Ascend plan")
    sh.add_argument("--dirs", action="append", default=None, metavar="DIR",
                    help="extra model scan directory (repeatable)")
    sh.add_argument("--no-plan", action="store_true",
                    help="skip running Ascend and start from hardware-based defaults plus overrides")
    sh.add_argument("--context", type=int, default=None, metavar="TOKENS",
                    help="override context length")
    sh.add_argument("--gpu-layers", type=int, default=None, metavar="N",
                    help="override GPU layer count")
    sh.add_argument("--cpu-layers", type=int, default=None, metavar="N",
                    help="override CPU layer count")
    sh.add_argument("--memory-cap-gib", type=float, default=None, metavar="GIB",
                    help="override memory cap in GiB")
    sh.add_argument("--engine", default=None, metavar="NAME",
                    help="override engine (must be on the share allowlist)")
    sh.add_argument("--quant-label", default=None, metavar="QUANT",
                    help="override weight quant label (allowlisted token)")
    sh.add_argument("--load-mode", default=None, metavar="MODE",
                    help="load mode: auto, mmap or mmap+mlock")
    sh.add_argument("--kv-type", default=None, metavar="KV",
                    help="KV cache type for both K and V: f16, q8_0 or q4_0 (q8_0/q4_0 changes output)")
    sh.add_argument("--opt-in", action="append", default=None, metavar="KEY",
                    help="opt-in allowlisted flag key from share_profile.OPT_IN_FLAG_ARGV (repeatable)")
    sh.add_argument("--include-hardware", action="store_true",
                    help="opt-in: include GPU name, VRAM, RAM and OS summary (never paths, usernames or hostnames)")
    sh.add_argument("--qr", action="store_true",
                    help="also print a Unicode half-block terminal QR code")
    sh.add_argument("--json", action="store_true", help="print JSON with code and QR SVG")
    sh.add_argument("--technical", action="store_true",
                    help="include the full per-OS engine notes block in text output")
    sh.add_argument("--card", action="store_true",
                    help="also write a 1200x1200 social-media share card PNG")
    sh.add_argument("--card-out", default=None, metavar="PATH",
                    help="write the card PNG to PATH (implies --card; if PATH is a directory, a non-overwriting saint-share-card name inside it is used)")
    sh.add_argument("--card-title", default=None, metavar="TEXT",
                    help="optional name for your build, printed as the LED headline on the share card PNG (implies --card; use | to split two lines)")
    sh.add_argument("--descriptive", default=None, metavar="PATH",
                    help="read a descriptive build profile JSON and print it labeled descriptive, not applied")

    im = sp.add_parser(
        "import",
        help="inspect a SAINT1-... code offline with strict anti-nuke checks (never auto-applies)",
        description=("Decode and verify a SAINT1-... setup code or a file containing one, "
                     "show a plain-English Build Inspector, detect hardware hazards "
                     "against this machine's VRAM, RAM and OS, and compute a Safe "
                     "Auto-Adapted Build side by side. Rejects tampered checksums, "
                     "shell strings, paths, unknown flags and clock/power options. "
                     "Never auto-applies or auto-launches; changes output options "
                     "always require separate explicit confirmation."),
        epilog=_ex(IMPORT_EXAMPLES, prog), formatter_class=_Fmt)
    im.add_argument("code", nargs="?", default=None, metavar="CODE_OR_FILE",
                    help="SAINT1-... code string or path to a local file containing one")
    im.add_argument("--qr", action="store_true",
                    help="also print the code's QR as Unicode half-blocks")
    im.add_argument("--json", action="store_true", help="print full inspector JSON")
    im.add_argument("--technical", action="store_true",
                    help="include the full per-OS engine notes block in text output")

    from . import buckwell_cli
    from .engines import buckwell
    bw = sp.add_parser(
        "buckwell",
        help="advice-only Buckwell launch plan, or explicit one-shot generation with --run",
        description=("Print an advice-only launch plan for the Buckwell patch on Basalt. "
                     "Without --run, Saint never starts Buckwell. The plan requires an "
                     "existing binary named by SAINT_BUCKWELL_BIN, an existing explicit "
                     "--model .basalt path and explicit --tokens. With --run, Saint executes "
                     "that exact one-shot command once under a bounded timeout and parses the "
                     "returned token IDs and engine-reported timings. Buckwell changes output; "
                     "Saint claims no speedup or output identity."),
        epilog=_ex(BUCKWELL_EXAMPLES, prog), formatter_class=_Fmt)
    bw.add_argument("--model", default=None, metavar="PATH",
                    help="explicit existing .basalt model pack; Saint does not guess a model path")
    bw.add_argument("--tokens", default=None, type=buckwell_cli.parse_token_ids,
                    metavar="ID,ID,...",
                    help="explicit comma-separated non-negative token IDs; no IDs are invented")
    bw.add_argument("--max-new", default=None,
                    type=buckwell_cli.parse_int_in_range(1, buckwell.MAX_NEW_LIMIT, "--max-new"),
                    metavar="N", help="tokens to generate (1..65536; engine default 16)")
    bw.add_argument("--max-context", default=None,
                    type=buckwell_cli.parse_int_in_range(1, buckwell.MAX_CONTEXT_LIMIT, "--max-context"),
                    metavar="N", help="KV/state context capacity that must fit prompt plus --max-new")
    bw.add_argument("--kv", default=None, choices=buckwell.KV_TYPES,
                    help="KV cache storage format (engine default fp16)")
    bw.add_argument("--spec", default=None,
                    type=buckwell_cli.parse_int_in_range(0, buckwell.MAX_SPEC, "--spec"),
                    metavar="N", help="speculative verify window (0 or 1 disables drafting)")
    bw.add_argument("--seed", default=None,
                    type=buckwell_cli.parse_int_in_range(0, buckwell.MAX_SEED, "--seed"),
                    metavar="S", help="unsigned 64-bit sampling seed (enables sampling)")
    bw.add_argument("--temperature", default=None,
                    type=buckwell_cli.parse_float_in_range(0.0, 100.0, "--temperature"),
                    metavar="F", help="sampling temperature >= 0 (0 is greedy)")
    bw.add_argument("--top-k", default=None,
                    type=buckwell_cli.parse_int_in_range(0, 1000000, "--top-k"),
                    metavar="N", help="top-k sampling limit (0 keeps the whole vocabulary)")
    bw.add_argument("--top-p", default=None,
                    type=buckwell_cli.parse_float_in_range(0.0, 1.0, "--top-p", lo_open=True),
                    metavar="F", help="nucleus sampling probability in (0, 1]")
    bw.add_argument("--stop-eos", action="store_true",
                    help="stop generation when the model emits an end-of-turn token")
    bw.add_argument("--reproducible", action="store_true",
                    help="use fixed costs for repeatable greedy replay")
    bw.add_argument("--route-tail-skip", default=None,
                    type=buckwell_cli.parse_int_in_range(1, buckwell.MAX_ROUTE_TAIL_SKIP, "--route-tail-skip"),
                    metavar="R", help="opt-in lossy expert tail skip rank (changes output)")
    bw.add_argument("--relaxed-drafting", default=None,
                    type=buckwell_cli.parse_float_in_range(0.0, 1.0, "--relaxed-drafting", lo_open=True),
                    metavar="P", help="opt-in lossy draft acceptance probability in (0, 1] (changes output)")
    run_or_compare = bw.add_mutually_exclusive_group()
    run_or_compare.add_argument("--run", action="store_true",
                                help="explicitly execute the one-shot generation command once instead of printing advice only")
    run_or_compare.add_argument("--matched-plan", action="store_true",
                                help="print a read-only one-shot/resident request plan with shared prompt IDs and --max-new")
    bw.add_argument("--timeout", default=buckwell.DEFAULT_TIMEOUT_S,
                    type=buckwell_cli.parse_float_in_range(0.0, 86400.0, "--timeout", lo_open=True),
                    metavar="SECONDS", help="bounded timeout for --run (default 180 seconds)")
    bw.add_argument("--memory-cap-gib", default=None,
                    type=buckwell_cli.parse_float_in_range(0.5, 4096.0, "--memory-cap-gib"),
                    metavar="GIB", help="wrap --run in a systemd user scope with this MemoryMax cap")
    bw.add_argument("--json", action="store_true", help="print the launch plan or --run result as JSON")
    from . import engine_recommender_cli
    er = sp.add_parser(
        "engine-recommender",
        help="recommend compatible engines and show the speed ladder (advice only)",
        description=("Read a local GGUF header and detect installed engine adapters, "
                     "optionally read recorded ladder results, then print compatibility "
                     "advice and the speed ladder. Saint "
                     "does not start or install an engine. Plain-language reasons, "
                     "pros and cons are shown by default; optional technical detail "
                     "is available with --technical. OS notes explain Linux, Windows "
                     "and macOS differences and unknown support."),
        epilog=_ex(ENGINE_RECOMMENDER_EXAMPLES, prog),
        formatter_class=_Fmt)
    engine_recommender_cli.add_arguments(er)

    sp.add_parser(
        "ternary-kernel",
        help="read-only packed ternary kernel self-check (no speed claim)",
        description=("Run a built-in self-check comparing packed ternary "
                     "matrix-vector results with an unpacked reference for "
                     "integer and simple float activations. Uses Python "
                     "standard-library code only. It reads or changes no "
                     "model weights, starts no engine, and makes no speed "
                     "claim; it is not integrated into llama.cpp."),
        epilog=_ex("examples:\n  saint-tuner ternary-kernel\n", prog),
        formatter_class=_Fmt)

    sp.add_parser(
        "launch-snippets",
        help="print copy-only snippets for a local OpenAI-compatible server",
        description="Print ready-to-copy local agent CLI snippets only. The snippets point to an "
                    "OpenAI-compatible server at 127.0.0.1 that you already started. Saint does not "
                    "start a server or agent, change settings, or claim a speedup. Uses stock weights only.",
        epilog=_ex(LAUNCH_SNIPPETS_EXAMPLES, prog),
        formatter_class=_Fmt,
    )

    cui = sp.add_parser("cli-ui", help="interactive terminal CLI UI (standard library only, simple and expert views)",
                        description="Open the interactive terminal CLI UI with numbered prompts, using the "
                                    "Python standard library only. The default simple view shows your detected "
                                    "hardware and models, the guided plan in short plain words, plain 'what to "
                                    "try' advice when a model does not fit, and a numbered choice to open expert "
                                    "settings. Expert settings cover operating system notes, the memory size "
                                    "setting, Basalt knobs, measured base vs update 1 vs update 2 benchmarks, "
                                    "slow-spot review, the read-only caller-supplied profile store, the semi-trusted engine catalog, roofline and drafting "
                                    "break-even, cliff log replay, the opt-in GPU unlock yes-or-no flow, idle "
                                    "hardware advice, the idle-drafter CPU self-check, the read-only second-GPU inventory, CPU topology and NUMA placement advice, tensor-split advice, read-only NVFP4 file hints, the read-only shared-expert dedup loop plan, the read-only looped-model drafting planner (pass-p agreement probe and shorter-draft defaults), the opt-in output-labels list, Optane snapshot placement, a sanitize-and-preview export, bottleneck diagnosis, the "
                                    "Update 2 findings and bounded open evidence view, the engine recommender "
                                    "and speed ladder, paired speed check replay from caller-supplied recorded pairs, read-only looped-model storage A/B replay from a saved item 33 result, speed levers, the read-only upgrade stacker, prompt cache reuse, batch/threads/flash-attention advice, time to answer, output identity from two caller-supplied token files, warm-pair "
                                    "routing advice, the reasoning context guard, cold-expert and bandwidth-pool "
                                    "advice, the cold-stream cold-expert streaming self-check, the bandwidth-runtime two-scheme self-check, the opt-in thinking-budget hint, head-to-head engine results, GGUF integrity and weight audits, "
                                    "the read-only specdecode counter comparison, local metrics-path fallback parsing, direct-I/O recorded-pair keep-or-revert check, caller-supplied speculation memory headroom check, read-only per-workload draft policy from caller-supplied sweep records, read-only speculative decoding candidates from caller-supplied build inputs, read-only per-step draft length policy and live early stop replay from caller-supplied observations, snapshot contents, restore-proof, verify and speedup helpers, caller-supplied n-gram RAM residency and prefix reuse hints, the read-only "
                                    "copy-only local agent-CLI launch snippets, "
                                    "server adapter contract check, the preview-only daily observer report, "
                                    "find-models, the Ascend upgrade plan with confirmed apply (ascend), dry-run log rotation, the describe JSON manifest, and one "
                                    "observer sample printed once. "
                                    "Advice only by default: "
                                    "nothing is started, stopped or changed, and every save asks for your "
                                    "explicit approval. Engine-recommender rows show the lay explanation, pros "
                                    "and cons by default; a numbered technical detail dropdown reveals optional "
                                    "technical text. Pass --technical to show it inline when available. When stdin is not a terminal, prints the simple plan or "
                                    "a clear message and exits. Works on Linux, Windows and macOS terminals. "
                                    "Exit code: 0 ok, 2 bad input.",
                        epilog=_ex(CLI_UI_EXAMPLES, prog), formatter_class=_Fmt)
    cui.add_argument("--dirs", action="append", default=None, metavar="DIR",
                     help="extra folder to search for models; repeatable")
    cui.add_argument("--model", default=None, metavar="PATH",
                     help="build the plan around this model file instead of the best-fitting one found")
    cui.add_argument("--state-dir", default=None, metavar="DIR",
                     help="where approved settings and saved profiles are written "
                          "(default: $SAINT_STATE_DIR, else the platform state folder)")
    cui.add_argument("--technical", action="store_true",
                     help="show optional technical explanations inline in the engine recommender")

    sp.add_parser("describe", help="print a JSON manifest describing this tool (for agents)",
                  description="Print a JSON manifest (schema_version 1) describing the whole tool: "
                              "subcommands and flags, environment variables, files written, exit codes "
                              "and installed engine adapters.",
                  epilog=_ex(DESCRIBE_EXAMPLES, prog), formatter_class=_Fmt)
    from . import why_coverage
    for command in list(why_coverage.CLI_FEATURES) + list(why_coverage.WORDING_PASS_CLI):
        feature_parser = sp.choices.get(command)
        if feature_parser is None:
            continue
        if any("--technical" in action.option_strings for action in feature_parser._actions):
            continue
        if True:
            feature_parser.add_argument(
                "--technical", action="store_true",
                help="also print the technical detail section")
    return ap


def _subparser_map(ap):
    for a in ap._actions:
        if isinstance(a, argparse._SubParsersAction):
            return a.choices
    return {}


def _gguf_audit_main(a, ap):
    """Run the read-only GGUF audit; exit 0 ok, 1 warnings, 2 alerts."""
    from . import gguf_audit, osport
    row_pins = None
    try:
        pin = gguf_audit.normalize_pin(a.pin) if a.pin else None
        if a.row_pins:
            with open(a.row_pins, encoding="utf-8") as f:
                row_pins = json.load(f)
    except (ValueError, OSError) as e:
        print("\n".join(gguf_audit.os_notes(osport.platform_name())), file=sys.stderr)
        _SaintParser._saint_notes_printed = True
        ap.error(str(e))
    result = gguf_audit.audit(a.path, pin=pin, row_pins=row_pins, hash_file=not a.no_hash)
    print(gguf_audit.render_json(result) if a.json else gguf_audit.render_text(result))
    return {"ok": 0, "warn": 1}.get(result["verdict"], 2)


def _route_main(a, ap):
    """Print a warm-pair routing decision (advice only); exit 0 ok, 2 bad input."""
    from . import oslayer, warm_router
    sensor = oslayer.detect()
    try:
        cfg = warm_router.load_config_file(a.config) if a.config else warm_router.DEFAULT_CONFIG
        healthy = {n: False for n in a.down} if a.down else None
        probe_note = None
        if getattr(a, "probe", False):
            from . import warm_probe
            probed, probe_note = warm_probe.probe_pair(cfg)
            if healthy is None:
                healthy = {}
            for name, up in probed.items():
                if up is False and sum(1 for value in probed.values() if value) == 1:
                    healthy[name] = False
                elif name in healthy and healthy[name] is False:
                    pass
            if not any(probed.values()):
                # Both silent: keep the routing advice, and say the pair was not confirmed.
                healthy = {n: False for n in a.down} if a.down else None
        decision = warm_router.route(cfg, workload=a.workload, max_tokens=a.max_tokens, healthy=healthy)
    except (ValueError, OSError, warm_router.NoBackendError) as e:
        print(f"error: {e}", file=sys.stderr)
        print("\n".join(oslayer.engine_notes(sensor, warm_router.ROUTE_OS_FEATURES)),
              file=sys.stderr)
        print(warm_router.os_explanation(sensor), file=sys.stderr)
        return 2
    if a.json:
        decision = dict(decision)
        decision["os"] = sensor.get("os", "unknown")
        decision["os_explanation"] = warm_router.os_explanation(sensor)
        if probe_note is not None:
            decision["listen_check"] = probe_note
        print(warm_router.render_json(decision))
    else:
        print(warm_router.render_text(decision))
        if probe_note is not None:
            print(probe_note)
        print(warm_router.os_explanation(sensor))
    return 0


def _snapshot_main(a, ap):
    from . import prefix_snapshot as ps
    from . import oslayer
    os_explanations = {
        "save": ps.save_os_explanation,
        "restore": ps.restore_os_explanation,
        "verify": ps.verify_os_explanation,
        "speedup": ps.speedup_os_explanation,
        "restore-proof": ps.restore_proof_os_explanation,
    }
    try:
        if a.action == "speedup":
            if a.cold_ms is None or a.warm_ms is None:
                ap.error("speedup needs --cold-ms and --warm-ms")
            print("Restored prefix is %.1fx faster to first token (%.0f ms cold, %.0f ms restored)."
                  % (ps.ttft_speedup(a.cold_ms, a.warm_ms), a.cold_ms, a.warm_ms))
            print(ps.speedup_os_explanation(oslayer.detect()))
            return 0
        if a.action == "restore-proof":
            if a.original is None or a.restored is None:
                ap.error("restore-proof needs --original and --restored token-id lists")
            result = ps.compare_restore_tokens(
                ps.parse_token_ids(a.original),
                ps.parse_token_ids(a.restored),
                sensor=oslayer.detect(),
            )
            print(ps.render_restore_proof_text(result))
            return 0 if result["matched"] else 1
        if a.action == "describe":
            if not a.file:
                ap.error("describe needs --file")
            sensor = oslayer.detect()
            platform = sensor.get("os", "unknown") if isinstance(sensor, dict) else "unknown"
            result = ps.describe_snapshot(a.file, platform=platform)
            print(ps.render_describe_text(result))
            if result["container"] != "llama-seq-state" or result.get("error"):
                return 1
            return 0
        if not a.filename:
            ap.error("--filename is required")
        if a.action == "verify":
            if not (a.manifest and a.slot_dir):
                ap.error("verify needs --manifest and --slot-dir")
            if os.path.isdir(a.manifest):
                raise ValueError(
                    "manifest path is a directory, not a manifest file: %s"
                    % a.manifest)
            if not os.path.isfile(a.manifest):
                raise ValueError("manifest file not found: %s" % a.manifest)
            snapshot_path = os.path.join(a.slot_dir, a.filename)
            if os.path.isdir(snapshot_path):
                raise ValueError(
                    "snapshot path is a directory, not a snapshot file: %s"
                    % snapshot_path)
            if not os.path.isfile(snapshot_path):
                raise ValueError("snapshot file not found: %s" % snapshot_path)
            manifest = ps.SnapshotManifest(a.manifest)
            if not any(entry["name"] == a.filename
                       for entry in manifest.entries):
                raise ValueError(
                    "snapshot name is not in the manifest: %s" % a.filename)
            ok = manifest.verify(a.filename, a.slot_dir)
            print("verified: SHA-256 matches" if ok else "MISMATCH: file differs from the manifest")
            print(ps.verify_os_explanation(oslayer.detect()))
            return 0 if ok else 1
        fn = ps.save_snapshot if a.action == "save" else ps.restore_snapshot
        result = fn(a.url, a.slot, a.filename)
        os_fn = os_explanations[a.action]
        sensor = oslayer.detect()
        if isinstance(result, dict):
            result["os"] = sensor.get("os", "unknown") if isinstance(sensor, dict) else "unknown"
            result["os_notes"] = os_fn(sensor)
            print(json.dumps(result, indent=2))
        else:
            print(json.dumps(result, indent=2))
            print(os_fn(sensor))
        return 0
    except (ValueError, OSError) as e:
        print("snapshot: %s" % e, file=sys.stderr)
        os_fn = os_explanations.get(a.action)
        if os_fn is not None:
            print(os_fn(oslayer.detect()), file=sys.stderr)
        return 2


def _reasoning_guard_main(a, ap):
    from . import oslayer
    from . import reasoning_guard as rgm
    sensor = oslayer.detect()
    try:
        t = rgm.ReasoningTracker(a.n_ctx, reserve_answer_tokens=a.reserve)
        t.add_prompt(a.prompt_tokens); t.add_reasoning(a.reasoning_tokens); t.add_answer(a.answer_tokens)
        res = t.check()
    except ValueError as e:
        print("reasoning-guard: %s" % e, file=sys.stderr)
        print("\n".join(oslayer.engine_notes(sensor, rgm.REASONING_GUARD_OS_FEATURES)),
              file=sys.stderr)
        print(rgm.os_explanation(sensor), file=sys.stderr)
        return 2
    if a.json:
        res = dict(res)
        res["os"] = sensor.get("os", "unknown")
        res["os_explanation"] = rgm.os_explanation(sensor)
        print(json.dumps(res, indent=2))
    else:
        print(rgm.render_text(res))
        print(rgm.os_explanation(sensor))
    return 0


def _gpu_unlock_main(a, ap):
    from . import gpu_unlock, oslayer
    info = gpu_unlock.preflight()
    try:
        print(gpu_unlock.main_flow(a.accept, info, sensor=oslayer.detect(), power_limit_w=a.power_limit, lock_sm_mhz=a.lock_sm))
    except ValueError as e:
        print("gpu-unlock: %s" % e, file=sys.stderr)
        return 2
    return 0


def _bench_engines_main(a, ap):
    from . import engine_runner as er
    from . import oslayer
    sensor = oslayer.detect()
    if a.list or not a.results:
        for k, v in er.ENGINES.items():
            print("%s: %s" % (k, v))
        print("")
        print("\n".join(oslayer.engine_notes(sensor)))
        return 0
    try:
        with open(a.results) as f:
            data = json.load(f)
        table = er.compare_table(er.summarize(data), a.baseline)
    except (ValueError, OSError, KeyError) as e:
        print("bench-engines: %s" % e, file=sys.stderr)
        print("\n".join(oslayer.engine_notes(sensor)), file=sys.stderr)
        return 2
    print(table)
    print("")
    print("\n".join(oslayer.engine_notes(sensor)))
    return 0


def _export_results_main(a, ap):
    """Build (and optionally write to a NEW file) a sanitized results bundle; nothing is uploaded."""
    from . import results_export
    from . import oslayer
    sensor = oslayer.detect()
    try:
        with open(a.input, "r", encoding="utf-8") as f:
            measurement = json.load(f)
        bundle = results_export.build_bundle(measurement, private=tuple(a.private), os_sensor=sensor)
        text = results_export.to_markdown(bundle, os_sensor=sensor) if a.format == "md" else results_export.to_json(bundle)
        if a.out:
            results_export.write_new_file(a.out, text)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        print(results_export.os_notes_text(sensor), file=sys.stderr)
        return 2
    if a.out:
        print(f"wrote {a.out}. Nothing was uploaded. You choose whether to share this file.")
    else:
        print(text)
        print("preview only: nothing was written or uploaded; add --out FILE to save it")
    return 0


def _cold_experts_main(a, ap):
    """Print the read-only cold-expert plan (advice only); exit 0 ok, 2 bad input."""
    from . import cold_expert_tuner as cet
    from . import oslayer
    sensor = oslayer.detect()
    notes = cet.os_notes(sensor)
    try:
        plan = cet.analyze(a.model, vram_free_mib=a.vram_free_mib,
                           ram_free_mib=a.ram_free_mib)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        print("\n".join(notes), file=sys.stderr)
        return 2
    if a.json:
        d = plan.to_dict() if hasattr(plan, "to_dict") else dict(plan)
        d["os"] = sensor.get("os", "unknown")
        d["os_notes"] = notes
        print(json.dumps(d, indent=2, sort_keys=True))
    else:
        print(cet.render_text(plan))
        print("")
        print("\n".join(notes))
    return 0


def _cpu_topology_main(a):
    from . import cpu_topology, oslayer
    sensor = {"os": "unknown", "features": {}}
    try:
        sensor = oslayer.detect(which=lambda _name: None,
                                run=lambda _argv: None)
        report = cpu_topology.build_report(sensor=sensor, prio=a.prio)
    except (ValueError, OSError) as e:
        print("cpu-topology: %s" % e, file=sys.stderr)
        print(cpu_topology.usage_error_os_explanation(sensor), file=sys.stderr)
        return 2
    print(cpu_topology.render_text(report))
    return 0


def _findings_main(a, ap):
    """Print the Update 2 findings (advice only); exit 0 ok, 1 when --check finds a mismatch."""
    from . import update2_findings as uf
    from . import oslayer
    sensor = oslayer.detect()
    if a.check:
        problems = uf.check_against_bench(a.check)
        for p in problems:
            print(p, file=sys.stderr)
        if problems:
            print("\n".join(oslayer.engine_notes(sensor, uf.FINDINGS_OS_FEATURES)),
                  file=sys.stderr)
            return 1
    print(uf.as_json(os_sensor=sensor) if a.json
          else uf.render_text(os_sensor=sensor))
    return 0


def _read_measured_hw(a):
    """The --measured-hardware JSON as a validated dict, or None."""
    if not getattr(a, "measured_hardware", None):
        return None
    from . import gpu_bandwidth
    return gpu_bandwidth.read_measured_hardware(a.measured_hardware)


def _roofline_main(a, ap):
    """Print the roofline ceiling and draft guard (advice only); exit 0 ok, 2 bad input."""
    from . import roofline_cmd as rc
    from . import oslayer
    sensor = oslayer.detect()
    try:
        res = rc.analyze(model=a.model, active_gib=a.active_gib, bandwidth_gbs=a.bandwidth_gbs,
                         gpu=a.gpu, measured_tps=a.measured_tps, acceptance=a.acceptance,
                         draft_cost=a.draft_cost, draft_k=a.draft_k,
                         measured_hardware=_read_measured_hw(a),
                         os_sensor=sensor)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        print("\n".join(rc.os_notes(sensor)), file=sys.stderr)
        return 2
    print(rc.render_json(res) if a.json else rc.render_text(res))
    return 0


def _bandwidth_pool_main(a, ap):
    """Print the bandwidth-pooling plan (advice only); exit 0 ok, 2 bad input."""
    from . import bandwidth_pool as bp
    from . import oslayer
    kwargs = {}
    for flag, key in (("vram_gbs", "vram_gbs"), ("ram_gbs", "ram_gbs"),
                      ("pcie_gbs", "pcie_gbs"),
                      ("expert_bytes_per_token", "expert_bytes_per_token"),
                      ("expert_layer_mib", "expert_layer_mib"),
                      ("n_moe_layers", "n_moe_layers"),
                      ("hidden_size", "hidden_size")):
        v = getattr(a, flag)
        if v is not None:
            kwargs[key] = v
    sensor = oslayer.detect()
    notes = bp.os_notes(sensor)
    try:
        measured = _read_measured_hw(a)
        if measured:
            for key in ("pcie_gbs", "ram_gbs", "vram_gbs", "nvme_gbs"):
                if key in measured and key not in kwargs:
                    kwargs[key] = measured[key]
        silicon = None if a.no_silicon else bp.silicon_section(sensor=sensor)
        plan = bp.plan(pcie_gen=a.pcie_gen, pcie_lanes=a.pcie_lanes,
                       nvme_gbs=kwargs.pop("nvme_gbs", a.nvme_gbs),
                       vram_budget_mib=a.vram_budget_mib,
                       silicon=silicon, **kwargs)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        print("\n".join(notes), file=sys.stderr)
        return 2
    if a.json:
        d = plan.to_dict() if hasattr(plan, "to_dict") else dict(plan)
        d["os"] = sensor.get("os", "unknown")
        d["os_notes"] = notes
        print(json.dumps(d, indent=2, sort_keys=True))
    else:
        print(bp.render_text(plan))
        print("")
        print("\n".join(notes))
    return 0


def _find_models_main(a, ap):
    """Print the read-only model scan; exit 0 ok, 2 bad input."""
    from . import find_models
    from . import oslayer
    sensor = oslayer.detect()
    try:
        result = find_models.scan(dirs=a.dirs, max_depth=a.max_depth)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        print("\n".join(oslayer.engine_notes(sensor, find_models.FIND_MODELS_OS_FEATURES)),
              file=sys.stderr)
        return 2
    print(find_models.render_json(result, os_sensor=sensor) if a.json
          else find_models.render_text(result, os_sensor=sensor))
    return 0


def _start_main(a, ap):
    """Guided start; advice only unless --apply is approved. Exit 0 ok, 2 refused."""
    from . import guided_start
    return guided_start.run(a)


def _ui_main(a, ap):
    """Serve the local web UI until Ctrl-C; exit 0 ok, 2 bad input."""
    from . import web_ui
    return web_ui.serve(a)


def _ascend_main(a, ap):
    """Print the full upgrade plan; writes Tier 1 profile only after explicit y."""
    from . import ascend
    return ascend.cmd_ascend(a)


def _engine_catalog_main(a, ap):
    """Print the semi-trusted engine catalog as advice only."""
    from . import engine_recommender, oslayer
    sensor = oslayer.detect()
    try:
        if a.model:
            from . import find_models, guided_start
            hardware = find_models.detect_hardware()
            machine = guided_start._machine_from_hardware(hardware)
            model = engine_recommender.model_facts_from_gguf(a.model)
            result = engine_recommender.semi_trusted_catalog(
                sensor, machine=machine, model=model)
        else:
            result = engine_recommender.semi_trusted_catalog(sensor)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print("error: could not build the engine catalog choice: %s" % exc,
              file=sys.stderr)
        print("\n".join(oslayer.engine_notes(sensor)), file=sys.stderr)
        return 2
    if a.json:
        from .engines import catalog
        rows = list(result["general"]) + list(result["specialized"])
        output = json.loads(catalog.catalog_json(rows))
        for key in ("buckwell_note", "os_notes", "machine", "model",
                    "choice"):
            if key in result:
                output[key] = result[key]
        print(json.dumps(output, indent=2))
    else:
        print(result["text"])
        if a.technical and result.get("recommendation") is not None:
            print("Technical detail for the advice-only choice:")
            print(engine_recommender.render_technical_text(
                result["recommendation"]))
    return 0


def _main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = build_parser()
    if not argv or argv in (["-h"], ["--help"]):
        print(f"Product: {PRODUCT_NAME}")
        ap.print_help()
        return 0
    a = ap.parse_args(argv)
    cmd = a.command
    if cmd is None:
        print(f"Product: {PRODUCT_NAME}")
        ap.print_help()
        return 0
    if cmd in ("run", "once", "check", "apply", "rollback"):
        try:
            adapters.load(a)
        except ValueError as e:
            from . import oslayer
            sensor = oslayer.detect()
            if cmd == "check":
                from . import check
                print("\n".join(check.os_notes(sensor)), file=sys.stderr)
            elif cmd in ("run", "once"):
                from . import observer
                print("\n".join(observer.os_support_notes(sensor)), file=sys.stderr)
            else:
                print("\n".join(oslayer.engine_notes(
                    sensor, ("systemd_dropin_settings",))), file=sys.stderr)
            _SaintParser._saint_notes_printed = True
            ap.error(str(e))
    if cmd == "check":
        from . import check
        return check.main(a)
    if cmd in ("apply", "rollback"):
        from . import apply
        return apply.main(a, cmd)
    if cmd == "gguf-audit":
        return _gguf_audit_main(a, ap)
    if cmd == "weight-audit":
        from . import weight_audit
        return weight_audit.cmd_weight_audit(a)
    if cmd == "weight-tune":
        from . import weight_tune
        return weight_tune.cmd_weight_tune(a)
    if cmd == "route":
        return _route_main(a, ap)
    if cmd == "snapshot":
        return _snapshot_main(a, ap)
    if cmd == "reasoning-guard":
        return _reasoning_guard_main(a, ap)
    if cmd == "thinking-budget":
        from . import thinking_budget_cmd
        return thinking_budget_cmd.cmd_thinking_budget(a)
    if cmd == "loop-plan":
        from . import loop_plan_cli
        return loop_plan_cli.cmd_loop_plan(a)
    if cmd == "loop-drafting":
        from . import loop_drafting_cli
        return loop_drafting_cli.cmd_loop_drafting(a)
    if cmd == "autofit":
        from . import autofit_cli, oslayer
        return autofit_cli.cmd_autofit(a, sensor=oslayer.detect())
    if cmd == "cuda-runtime-check":
        from . import cuda_runtime_cli, oslayer
        return cuda_runtime_cli.cmd_cuda_runtime_check(a, sensor=oslayer.detect())
    if cmd == "speedcheck":
        from . import speedcheck_cli
        return speedcheck_cli.cmd_speedcheck(a)
    if cmd == "ab33-replay":
        from . import ab33_cli
        return ab33_cli.cmd_ab33_replay(a)
    if cmd == "memtruth":
        from . import memtruth_cli, oslayer
        return memtruth_cli.cmd_memtruth(a, os_sensor=oslayer.detect())
    if cmd == "gpu-unlock":
        return _gpu_unlock_main(a, ap)
    if cmd == "bench-engines":
        return _bench_engines_main(a, ap)
    if cmd == "export-results":
        return _export_results_main(a, ap)
    if cmd == "cold-experts":
        return _cold_experts_main(a, ap)
    if cmd == "cold-stream":
        from . import cold_stream, oslayer
        return cold_stream.cmd_cold_stream(os_sensor=oslayer.detect(),
                                           as_json=a.json)
    if cmd == "bandwidth-pool":
        return _bandwidth_pool_main(a, ap)
    if cmd == "bandwidth-runtime":
        from . import bandwidth_runtime
        return bandwidth_runtime.cmd_bandwidth_runtime()
    if cmd == "roofline":
        return _roofline_main(a, ap)
    if cmd == "findings":
        return _findings_main(a, ap)
    if cmd == "memory":
        from . import memory_cap
        return memory_cap.cmd_memory(a)
    if cmd == "cliff-replay":
        from . import cliff_warning
        return cliff_warning.cmd_cliff_replay(a)
    if cmd == "profile-slow":
        from . import profile_slow
        return profile_slow.cmd_profile_slow(a)
    if cmd == "profile-store":
        from . import profile_store_cli
        return profile_store_cli.cmd_profile_store(a)
    if cmd == "restart-manager":
        from . import restart_manager_cli, oslayer
        return restart_manager_cli.cmd_restart_manager(a, os_sensor=oslayer.detect())
    if cmd == "specdecode":
        from . import specdecode_cli, oslayer
        return specdecode_cli.cmd_specdecode(a, os_sensor=oslayer.detect())
    if cmd == "draft-policy":
        from . import draft_policy_cli
        return draft_policy_cli.cmd_draft_policy(a)
    if cmd == "cost-model":
        from . import cost_model_cli
        return cost_model_cli.cmd_cost_model(a)
    if cmd == "spec-candidates":
        from . import spec_candidates_cli
        return spec_candidates_cli.cmd_spec_candidates(a)
    if cmd == "spec-policy":
        from . import spec_policy_cli
        return spec_policy_cli.show_spec_policy(a)
    if cmd == "spec-run":
        from . import spec_run_cli
        return spec_run_cli.cmd_spec_run(a)
    if cmd == "metrics-source":
        from . import metrics_source_cli, oslayer
        return metrics_source_cli.cmd_metrics_source(a, os_sensor=oslayer.detect())
    if cmd == "dio-check":
        from . import dio_check_cli, oslayer
        return dio_check_cli.cmd_dio_check(a, os_sensor=oslayer.detect())
    if cmd == "headroom":
        from . import headroom_cli
        return headroom_cli.cmd_headroom(a)
    if cmd == "time-to-answer":
        from . import time_to_answer_cmd
        return time_to_answer_cmd.cmd_time_to_answer(a)

    if cmd == "speed-levers":
        from . import speed_levers
        return speed_levers.cmd_speed_levers(a)
    if cmd == "turboquant":
        from . import turboquant
        return turboquant.cmd_turboquant(a)
    if cmd == "upgrade-stacker":
        from . import oslayer, upgrade_stacker_cli
        return upgrade_stacker_cli.show_upgrade_stacker(a, sensor=oslayer.detect())
    if cmd == "prompt-cache":
        from . import oslayer, prompt_cache
        return prompt_cache.cmd_prompt_cache(a, sensor=oslayer.detect())
    if cmd == "reuse-hints":
        from . import oslayer, reuse_hints_cli
        return reuse_hints_cli.show_reuse_hints(a, sensor=oslayer.detect())
    if cmd == "graph-bar":
        from . import graph_bar_cli
        return graph_bar_cli.cmd_graph_bar(a)
    if cmd == "cache-miss-warning":
        from . import cliff_cli
        return cliff_cli.cmd_cache_miss_warning(a)
    if cmd == "cliff-sampler":
        from . import cliff_cli
        return cliff_cli.cmd_cliff_sampler(a)
    if cmd == "batch-tuning":
        from . import batch_tuning, oslayer
        return batch_tuning.cmd_batch_tuning(a, sensor=oslayer.detect())
    if cmd == "engine-catalog":
        return _engine_catalog_main(a, ap)
    if cmd == "check-updates":
        from . import engine_updates, oslayer
        return engine_updates.cmd(a, os_sensor=oslayer.detect())
    if cmd == "engines":
        from . import oslayer
        sensor = oslayer.detect()
        if getattr(a, "launch_commands", False):
            from . import engine_exec
            model = getattr(a, "model", None)
            engine_name = getattr(a, "engine", None)
            try:
                active = engine_exec.active_engines_dict_safe()
                if engine_name:
                    canon = engine_exec.canonical_engine_name_strict(engine_name)
                    launch = engine_exec.build_launch(canon, model=model, sensor=sensor)
                    if a.json:
                        out = dict(launch)
                        if active is not None:
                            out["active_engines"] = active
                        print(json.dumps(out, indent=2))
                    else:
                        if engine_exec.active_engines_prefix_text():
                            sys.stdout.write(engine_exec.active_engines_prefix_text())
                        if engine_exec.active_engine_first_line(active, engine_name):
                            sys.stdout.write(engine_exec.active_engine_first_line(active, engine_name))
                        print(engine_exec.render_launch_text(
                                launch, heading="Runnable launch commands"))
                        if engine_exec.strata_shown_in_launch_set(None, engine_name):
                            ctx = getattr(a, "context", None) or 131072
                            ctx_default = getattr(a, "context", None) is None
                            if engine_exec.strata_guard_lines(
                                engine_exec.sensor_vram_mib(sensor),
                                ctx,
                                sensor.get("os"),
                                ctx_default,
                                False):
                                sys.stdout.write(engine_exec.strata_guard_lines(
                                    engine_exec.sensor_vram_mib(sensor),
                                    ctx,
                                    sensor.get("os"),
                                    ctx_default,
                                    False))
                    return 0
                else:
                    lset = engine_exec.platform_launch_set(sensor=sensor, model=model)
                    if a.json:
                        out = dict(lset)
                        if active is not None:
                            out["active_engines"] = active
                        print(json.dumps(out, indent=2))
                    else:
                        if engine_exec.active_engines_prefix_text():
                            sys.stdout.write(engine_exec.active_engines_prefix_text())
                        if engine_exec.active_engine_first_line(active, engine_name):
                            sys.stdout.write(engine_exec.active_engine_first_line(active, engine_name))
                        print(engine_exec.render_platform_set_text(lset))
                        if engine_exec.strata_shown_in_launch_set(lset, engine_name):
                            ctx = getattr(a, "context", None) or 131072
                            ctx_default = getattr(a, "context", None) is None
                            if engine_exec.strata_guard_lines(
                                engine_exec.sensor_vram_mib(sensor),
                                ctx,
                                sensor.get("os"),
                                ctx_default,
                                False):
                                sys.stdout.write(engine_exec.strata_guard_lines(
                                    engine_exec.sensor_vram_mib(sensor),
                                    ctx,
                                    sensor.get("os"),
                                    ctx_default,
                                    False))
            except ValueError as exc:
                print("error: %s" % exc, file=sys.stderr)
                return 2
            return 0
        if getattr(a, "check_updates", False):
            from . import engine_updates
            return engine_updates.cmd(a, os_sensor=sensor)
        from .engines import catalog as engine_catalog
        from . import engine_exec
        names = [row["name"] for row in engine_catalog.CATALOG]
        os_summary = [
            oslayer.detected_os_phrase(sensor),
            "OS framing: Linux live-verified; runnable macOS and Windows commands are built and unit-tested, with live GPU benchmarks post-release.",
        ]
        active = engine_exec.active_engines_dict_safe()
        if a.json:
            out = {
                "advice": "offline engine name list; pass --check-updates to check upstream releases",
                "count": len(names),
                "engines": names,
                "os_summary": os_summary,
                "os_notes": [oslayer.detected_os_phrase(sensor)]
                + list(oslayer.engine_notes(sensor)),
            }
            if active is not None:
                out["active_engines"] = active
            print(json.dumps(out, indent=2))
            return 0
        import textwrap
        try:
            import shutil
            cols = max(40, min(int(shutil.get_terminal_size((80, 24)).columns), 100))
        except Exception:
            cols = 80
        if engine_exec.active_engines_prefix_text():
            sys.stdout.write(engine_exec.active_engines_prefix_text())
        if engine_exec.active_engine_first_line(active, None):
            sys.stdout.write(engine_exec.active_engine_first_line(active, None))
        print("Engines (%d catalog rows, advice only; offline list, no network used):"
              % len(names))
        for line in os_summary:
            print(line)
        print("Pass --check-updates to run an explicit online update check.")
        print(textwrap.fill(", ".join(names), width=cols))
        return 0
    if cmd == "ascend":
        return _ascend_main(a, ap)
    if cmd == "studio":
        from . import terminal_studio
        return terminal_studio.cmd_studio(a)
    if cmd == "share":
        from . import share_profile
        return share_profile.cmd_share(a)
    if cmd == "import":
        from . import share_profile
        return share_profile.cmd_import(a)
    if cmd == "buckwell":
        from . import buckwell_cli, oslayer
        sensor = oslayer.detect()
        if getattr(a, "json", False):
            text, rc = buckwell_cli.render_json_with_status(a, sensor=sensor)
        else:
            text, rc = buckwell_cli.render_with_status(a, sensor=sensor)
        print(text)
        return rc
    if cmd == "engine-recommender":
        from . import engine_recommender_cli
        return engine_recommender_cli.cmd_engine_recommender(a)
    if cmd == "ternary-kernel":
        from . import ternary_kernel
        return ternary_kernel.cmd_ternary_kernel()
    if cmd == "launch-snippets":
        from . import launch_snippets, oslayer
        print(launch_snippets.render_text(oslayer.detect()))
        return 0
    if cmd == "os":
        from . import oslayer
        sensor = oslayer.detect()
        if getattr(a, "json", False):
            print(json.dumps({**sensor, "os_report": oslayer.render_os_report(sensor)}, indent=2))
        else:
            print(oslayer.render_os_report(sensor))
        return 0
    if cmd == "idle-hardware":
        from . import idle_hardware
        rep = idle_hardware.report()
        print(json.dumps(rep, indent=2) if getattr(a, "json", False) else idle_hardware.render_text(rep))
        return 0
    if cmd == "igpu-check":
        from . import igpu_check
        print(igpu_check.render_text(igpu_check.report()))
        return 0
    if cmd == "npu-check":
        from . import npu_check
        print(npu_check.render_text(npu_check.report()))
        return 0
    if cmd == "second-gpu":
        from . import second_gpu
        rep = second_gpu.report()
        print(json.dumps(rep, indent=2) if getattr(a, "json", False) else second_gpu.render_text(rep))
        return 0
    if cmd == "tensor-split":
        from . import tensor_split_cli
        return tensor_split_cli.cmd_tensor_split(a)
    if cmd == "optane-snapshot":
        from . import optane_snapshot
        print(optane_snapshot.render_text(optane_snapshot.report(directory=a.directory)))
        return 0
    if cmd == "optane-experts":
        from . import optane_experts
        print(optane_experts.render_text(optane_experts.report(directory=a.directory)))
        return 0
    if cmd == "idle-drafter":
        from . import idle_drafter
        return idle_drafter.cmd_idle_drafter()
    if cmd == "cpu-topology":
        return _cpu_topology_main(a)
    if cmd == "nvfp4-hints":
        from . import nvfp4_hints_cli
        return nvfp4_hints_cli.cmd_nvfp4_hints(a)
    if cmd == "output-labels":
        from . import oslayer, output_labels_cli
        return output_labels_cli.cmd_output_labels(a, sensor=oslayer.detect())
    if cmd == "identity":
        from . import identity_cli, oslayer
        return identity_cli.cmd_identity(a, os_sensor=oslayer.detect())
    if cmd == "diagnose":
        from . import diagnose
        return diagnose.cmd_diagnose(a)
    if cmd == "tune":
        from . import oslayer
        if a.target == "basalt":
            from . import basalt_tune
            return basalt_tune.cmd_tune(a, os_sensor=oslayer.detect())
        if a.target == "local-endpoint":
            from . import local_endpoint_tune
            return local_endpoint_tune.cmd_tune(a, os_sensor=oslayer.detect())
        from . import llama_cpp_tune
        return llama_cpp_tune.cmd_tune(a, os_sensor=oslayer.detect())
    if cmd == "basalt":
        from . import basalt_tune
        return basalt_tune.cmd_basalt(a)
    if cmd == "find-models":
        return _find_models_main(a, ap)
    if cmd == "start":
        return _start_main(a, ap)
    if cmd == "ui":
        return _ui_main(a, ap)
    if cmd == "cli-ui":
        from . import cli_ui
        return cli_ui.cmd_cli_ui(a)
    if cmd == "describe":
        from .describe import build_manifest
        print(json.dumps(build_manifest(ap), indent=2))
        return 0
    if cmd == "rotate-logs":
        from . import logrotate
        return logrotate.main(parser=_subparser_map(ap)["rotate-logs"], parsed=a)
    if cmd == "report":
        from . import report
        result = report.main(parsed=a)
        return result if isinstance(result, int) else 0
    from . import observer
    if cmd == "run":
        observer.run(a)
        return 0
    if cmd == "once":
        observer.once(a)
        return 0
    ap.print_help()
    return 2


def _is_saint_program_name(program):
    base = os.path.basename(str(program or "")).lower()
    if base.endswith(".exe"):
        base = base[:-4]
    return base == "saint"


def _graphical_desktop_from_env(env=None, platform=None):
    """Pure GUI check: DISPLAY/WAYLAND on Linux, or desktop OS with no bare SSH."""
    env = os.environ if env is None else env
    plat = sys.platform if platform is None else platform
    has_display = bool(env.get("DISPLAY") or env.get("WAYLAND_DISPLAY"))
    ssh = bool(env.get("SSH_CONNECTION") or env.get("SSH_TTY")
               or env.get("SSH_CLIENT"))
    if plat.startswith("linux"):
        return has_display
    if plat in ("win32", "darwin"):
        return bool(has_display or not ssh)
    return has_display


def _graphical_desktop_available(env=None):
    """Runtime GUI check, disabled under pytest unless explicitly mocked."""
    env = os.environ if env is None else env
    prog = os.path.basename(str(sys.argv[0] or "")).lower()
    if env.get("PYTEST_CURRENT_TEST") or "pytest" in prog:
        return False
    return _graphical_desktop_from_env(env=env)


def _boot_web_start_menu(out=None):
    """Deprecated compatibility name; bare start now opens only the terminal UI."""
    return _main(["cli-ui"])


def _dispatch_bare_start(flags):
    flags = list(flags or [])
    stdin_tty = sys.stdin is not None and sys.stdin.isatty()
    stdout_tty = sys.stdout is not None and sys.stdout.isatty()
    if stdin_tty and stdout_tty:
        return _main(["cli-ui"])
    return _main([])


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    bare_flags_only = bool(argv) and all(
        arg in ("--cli", "--no-browser") for arg in argv)
    bare_flag_lead = bool(argv) and argv[0] in ("--cli", "--no-browser")
    bare_saint = not argv and _is_saint_program_name(
        sys.argv[0] if sys.argv else "")
    if bare_flag_lead and not bare_flags_only:
        rest = [a for a in argv if a not in ("--cli", "--no-browser")]
        return _main(["cli-ui"] + rest)
    if bare_flags_only or bare_saint:
        return _dispatch_bare_start(argv if bare_flags_only else [])
    if not argv or any(arg in ("-h", "--help") for arg in argv):
        return _main(argv)
    if argv[0] == "prompt-cache" and "--replay-convert" in argv:
        # Converter stdout is replay JSON. Keep it pure so a pipe or redirect stays valid.
        result = _main(argv)
        if result is None:
            result = 0
        if result == 0:
            from . import why_coverage
            feature = why_coverage.CLI_FEATURES.get("prompt-cache")
            if feature is not None:
                sys.stderr.write(why_coverage.render_text(
                    feature, sensor=why_coverage.os_sensor_no_probe(),
                    technical="--technical" in argv) + "\n")
        return result or 0
    from . import why_coverage
    if argv[0] in why_coverage.SELF_EXPLAINED:
        return _main(argv)
    feature = why_coverage.CLI_FEATURES.get(argv[0])
    wording_only = False
    if feature is None and argv[0] in why_coverage.WORDING_PASS_CLI \
            and argv[0] not in why_coverage.SELF_EXPLAINED:
        feature = argv[0]
        wording_only = True
    if feature is None:
        return _main(argv)
    technical = "--technical" in argv
    json_output = "--json" in argv
    # The real command always runs, on every OS; the why/pros/cons
    # explanation is appended on success and never replaces command output.
    captured = io.StringIO()
    captured_err = io.StringIO()
    try:
        with contextlib.redirect_stdout(captured), \
                (contextlib.redirect_stderr(captured_err) if wording_only else contextlib.nullcontext()):
            result = _main(argv)
    except SystemExit as exit_error:
        sys.stdout.write(captured.getvalue())
        sys.stderr.write(captured_err.getvalue())
        code = exit_error.code
        if wording_only and code not in (0, None) and not json_output \
                and argv[0] not in ("describe",) and not any(a in ("-h", "--help") for a in argv) \
                and (captured.getvalue() or captured_err.getvalue()):
            target = sys.stdout if captured.getvalue() else sys.stderr
            if captured.getvalue() and not captured.getvalue().endswith("\n"):
                target.write("\n")
            target.write(why_coverage.render_text(
                feature, sensor=why_coverage.os_sensor_no_probe(), technical=technical) + "\n")
        raise
    if result is None:
        result = 0
    output = captured.getvalue()
    if wording_only:
        sys.stderr.write(captured_err.getvalue())
        sys.stdout.write(output)
        is_json = json_output
        if not is_json:
            try:
                json.loads(output)
                is_json = True
            except ValueError:
                is_json = False
        if result not in (0, None) or is_json or argv[0] == "describe":
            # JSON output stays byte for byte the same; the explanation is text only.
            if result not in (0, None) and not is_json and argv[0] != "describe" \
                    and (output or captured_err.getvalue()):
                # Unavailable or refused runs still get the plain explanation.
                fail_target = sys.stdout if output else sys.stderr
                if output and not output.endswith("\n"):
                    fail_target.write("\n")
                fail_target.write(why_coverage.render_text(
                    feature, sensor=why_coverage.os_sensor_no_probe(), technical=technical) + "\n")
            if result in (0, None) and argv[0] == "describe":
                sys.stderr.write(why_coverage.render_text(feature, sensor=why_coverage.os_sensor_no_probe(),
                                                          technical=technical) + "\n")
            return result or 0
        if output and not output.endswith("\n"):
            sys.stdout.write("\n")
        sys.stdout.write(why_coverage.render_text(
            feature, sensor=why_coverage.os_sensor_no_probe(), technical=technical) + "\n")
        return 0
    if wording_only and result not in (0, None) and not json_output and argv[0] != "describe":
        # Unavailable or refused runs still get the plain explanation.
        sys.stderr.write(captured_err.getvalue())
        sys.stdout.write(output)
        try:
            json.loads(output)
            failed_json = True
        except ValueError:
            failed_json = False
        if not output and captured_err.getvalue():
            text = why_coverage.render_text(
                feature, sensor=why_coverage.os_sensor_no_probe(), technical=technical) + "\n"
            if not technical:
                text += "Add --technical for the technical detail.\n"
            sys.stderr.write(text)
        elif output and not failed_json:
            if not output.endswith("\n"):
                sys.stdout.write("\n")
            sys.stdout.write(why_coverage.render_text(
                feature, sensor=why_coverage.os_sensor_no_probe(), technical=technical) + "\n")
        return result
    if result != 0 or feature == "graph-bar":
        sys.stdout.write(output)
        return result
    sensor = why_coverage.os_sensor()
    if json_output:
        try:
            report = json.loads(output)
        except json.JSONDecodeError:
            sys.stdout.write(output)
            print("why-coverage: the command did not produce a JSON object "
                  "for explanation metadata", file=sys.stderr)
            return 2
        try:
            enriched = why_coverage.attach_json(
                report, feature, sensor=sensor, technical=technical)
        except ValueError as error:
            print("why-coverage: %s" % error, file=sys.stderr)
            return 2
        print(json.dumps(enriched, indent=2))
    else:
        sys.stdout.write(output)
        if output and not output.endswith("\n"):
            sys.stdout.write("\n")
        sys.stdout.write(why_coverage.render_text(
            feature, sensor=sensor, technical=technical) + "\n")
    return result


if __name__ == "__main__":
    sys.exit(main())
