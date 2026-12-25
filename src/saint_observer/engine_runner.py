"""
engine_runner.py - Head-to-head engine benchmark runner for saint_observer.

Provides utilities to configure, launch, and compare local inference engines
(llama-server, ik_llama, lamq) in a deterministic, reproducible manner.

Delete-nothing rule (verbatim): "nothing under the project directories and
nothing derived from measurements is ever deleted, and self-created scratch
is not deleted either. Leave it in place and let /tmp reap itself on reboot.
The rule stays absolute with zero cleanup actions."

Strictly forbidden: any removal of any kind including removal commands,
unlink, os.remove, shutil.rmtree, remove-if-exists guards,
list .remove(), or moving files out to empty a folder. Always create a fresh
uniquely named directory instead. Never write to /tmp. No sudo. No subprocess
calls that mutate anything.
"""

from __future__ import annotations

import hashlib
import json
import statistics
import tempfile
import time
import urllib.request
import urllib.error
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from . import time_to_answer


ENGINE_RUNNER_LAY: dict[str, str] = {
    "what": "Head-to-head engine benchmark runner that measures decode and prefill throughput across multiple local inference engines.",
    "pros": "Deterministic results via fixed seed and sampling params, injectable network layer for testing, no process lifecycle management, pure functions throughout.",
    "cons": "Requires engines to be started externally by a caller-provided launcher, does not handle GPU memory allocation or model loading itself.",
    "who": "Users who want to compare inference engine performance on their local hardware before committing to a configuration.",
}

ENGINES: dict[str, str] = {
    "llama-server": "Official llama.cpp HTTP server with OpenAI-compatible API.",
    "ik_llama": "Community fork with speculative decoding and quantization extras.",
    "lamq": "Lightweight quantized inference engine focused on minimal VRAM usage.",
}


@dataclass
class EngineConfig:
    """Configuration for a single inference engine instance."""

    name: str
    binary: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)


def build_command(cfg: EngineConfig, model: str, port: int, extra: Optional[list[str]] = None) -> list[str]:
    """Build the full command-line argument list for launching an engine.

    Args:
        cfg: The engine configuration dataclass.
        model: Path or identifier of the model to load.
        port: TCP port for the HTTP server.
        extra: Optional additional arguments to append.

    Returns:
        A list of strings representing the full command.
    """
    cmd: list[str] = [cfg.binary]
    cmd.extend(cfg.args)
    cmd.extend(["--model", model])
    cmd.extend(["--port", str(port)])
    if extra:
        cmd.extend(extra)
    return cmd


def run_prompt(
    url: str,
    prompt: str,
    n_predict: int,
    post: Optional[Callable[..., Any]] = None,
) -> dict[str, Any]:
    """Send a completion request to a running engine and extract metrics.

    Args:
        url: Base URL of the engine server (e.g. http://127.0.0.1:8080).
        prompt: The text prompt to send.
        n_predict: Maximum number of tokens to generate.
        post: Injectable callable for HTTP POST. Signature:
              post(url: str, data: bytes, headers: dict) -> bytes.
              Defaults to urllib.request.urlopen if not provided.

    Returns:
        A dict with keys: decode_tps, prefill_tps, tokens_md5, n_predicted,
        wall_s and tta (the time-to-a-finished-answer record from
        time_to_answer.py; fields are None when the response does not
        carry them).
    """
    if post is None:
        def post(url: str, data: bytes, headers: dict[str, str]) -> bytes:
            req = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(req) as resp:
                return resp.read()

    payload: dict[str, Any] = {
        "prompt": prompt,
        "temperature": 0,
        "top_k": 1,
        "seed": 1,
        "ignore_eos": True,
        "cache_prompt": False,
        "n_predict": n_predict,
        "return_tokens": True,
    }

    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}

    t0 = time.monotonic()
    raw = post(url.rstrip("/") + "/completion", data, headers)
    wall_s = time.monotonic() - t0
    result = json.loads(raw)

    timings = result.get("timings", {})
    decode_tps = timings.get("predicted_per_second", 0.0)
    prefill_tps = timings.get("prompt_per_second", 0.0)

    token_ids = result.get("tokens", [])
    if isinstance(token_ids, list):
        token_str = ",".join(str(t) for t in token_ids)
    else:
        token_str = str(token_ids)
    tokens_md5 = hashlib.md5(token_str.encode("utf-8")).hexdigest()

    n_predicted = result.get("tokens_evaluated", len(token_ids) if isinstance(token_ids, list) else 0)

    return {
        "decode_tps": decode_tps,
        "prefill_tps": prefill_tps,
        "tokens_md5": tokens_md5,
        "n_predicted": n_predicted,
        "wall_s": round(wall_s, 3),
        "tta": time_to_answer.from_llamacpp_completion(result,
                                                       wall_s=wall_s),
    }


def summarize(results_by_engine: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """Compute per-engine summary statistics from repeated benchmark runs.

    Args:
        results_by_engine: Mapping of engine name to a list of result dicts
                           (each produced by run_prompt).

    Returns:
        A dict mapping engine name to a summary dict with keys:
        median_decode_tps, median_prefill_tps, median_tta_s (the median
        time to a finished answer, None when no run carried one),
        deterministic (bool),
        identical_to (dict mapping baseline name to bool per prompt).
    """
    summary: dict[str, dict[str, Any]] = {}

    for engine_name, results in results_by_engine.items():
        if not results:
            summary[engine_name] = {
                "median_decode_tps": 0.0,
                "median_prefill_tps": 0.0,
                "median_tta_s": None,
                "deterministic": True,
                "identical_to": {},
            }
            continue

        decode_values = [r["decode_tps"] for r in results]
        prefill_values = [r["prefill_tps"] for r in results]

        median_decode = statistics.median(decode_values)
        median_prefill = statistics.median(prefill_values)

        tta_values = [r["tta"]["total_s"] for r in results
                      if isinstance(r.get("tta"), dict)
                      and isinstance(r["tta"].get("total_s"),
                                     (int, float))]
        median_tta = statistics.median(tta_values) if tta_values else None

        md5_values = [r["tokens_md5"] for r in results]
        deterministic = len(set(md5_values)) == 1

        summary[engine_name] = {
            "median_decode_tps": median_decode,
            "median_prefill_tps": median_prefill,
            "median_tta_s": median_tta,
            "deterministic": deterministic,
            "identical_to": {},
        }

    # Compute identical_to for each engine against every other engine
    for engine_name in summary:
        for baseline_name in results_by_engine:
            if engine_name == baseline_name:
                continue
            baseline_md5s = [r["tokens_md5"] for r in results_by_engine.get(baseline_name, [])]
            engine_md5s = [r["tokens_md5"] for r in results_by_engine.get(engine_name, [])]
            if baseline_md5s and engine_md5s:
                identical = engine_md5s == baseline_md5s
            else:
                identical = False
            summary[engine_name]["identical_to"][baseline_name] = identical

    return summary


def compare_table(summary: dict[str, dict[str, Any]], baseline: str) -> str:
    """Generate a markdown comparison table with speedup ratios.

    Args:
        summary: Output from summarize().
        baseline: The engine name to use as the baseline for speedup ratios.

    Returns:
        A markdown-formatted table string.
    """
    if baseline not in summary:
        return f"| engine | decode_tps | prefill_tps | time_to_answer_s | decode_speedup | prefill_speedup | deterministic |\n|---|---|---|---|---|---|---|\n| {baseline} (baseline not found) | - | - | - | - | - | - |"

    baseline_decode = summary[baseline]["median_decode_tps"]
    baseline_prefill = summary[baseline]["median_prefill_tps"]

    lines: list[str] = []
    lines.append("| engine | decode_tps | prefill_tps | time_to_answer_s | decode_speedup | prefill_speedup | deterministic |")
    lines.append("|--------|-----------|------------|------------------|---------------|----------------|--------------|")

    for engine_name in sorted(summary.keys()):
        s = summary[engine_name]
        decode_ratio = (
            f"{s['median_decode_tps'] / baseline_decode:.2f}x"
            if baseline_decode > 0
            else "n/a"
        )
        prefill_ratio = (
            f"{s['median_prefill_tps'] / baseline_prefill:.2f}x"
            if baseline_prefill > 0
            else "n/a"
        )
        tta = s.get("median_tta_s")
        tta_txt = f"{tta:.2f}" if isinstance(tta, (int, float)) \
            else "not measured"
        det = "yes" if s["deterministic"] else "no"
        lines.append(
            f"| {engine_name} | {s['median_decode_tps']:.2f} | {s['median_prefill_tps']:.2f} | {tta_txt} | {decode_ratio} | {prefill_ratio} | {det} |"
        )

    return "\n".join(lines)


def parse_vram_mib(nvidia_smi_csv_text: str) -> int:
    """Parse nvidia-smi CSV output and return total VRAM used in MiB.

    Expects CSV lines with at least a memory usage column. Handles the
    standard nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
    output format where each line is a single integer (MiB per GPU).

    Args:
        nvidia_smi_csv_text: Raw text output from nvidia-smi.

    Returns:
        Total VRAM used across all reported GPUs in MiB.
    """
    total = 0
    for line in nvidia_smi_csv_text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        # Handle possible CSV with commas (take last numeric field)
        parts = [p.strip() for p in line.split(",")]
        for part in reversed(parts):
            try:
                total += int(part)
                break
            except ValueError:
                continue
    return total


def make_scratch_dir() -> str:
    """Create a fresh uniquely named temporary directory for scratch use.

    Uses TMPDIR environment variable as the parent. Never deletes anything.

    Returns:
        Path to the newly created directory.
    """
    import os
    parent = os.environ.get("TMPDIR", os.getcwd())
    return tempfile.mkdtemp(prefix="saint_engine_", dir=parent)
