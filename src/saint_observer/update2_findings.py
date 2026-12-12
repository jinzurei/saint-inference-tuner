"""Saint Update 2 verified findings for the saint_observer package.

This module holds the verified Laplace findings from Saint Update 2, measured
on an RTX 5060 Ti 16 GB with Qwen4-35B-A3B, across the GPU windows P23, P25
and P26. It also carries the --defer-ple rule for ik_llama.cpp when it runs
NVFP4 tensors, and a set of TensorFold-inspired advice hints (credit:
TensorFold by ThinkOffApp, Apache 2.0).

Everything here is advice and recorded data only. This module never starts,
stops or changes anything running. A live per-expert compute cache inside the
engine is Update 3 engine work and is deliberately not part of this module.
"""

import json
import os

from saint_observer import hints

ADVICE_ONLY = hints.ADVICE_ONLY

CHANGES_OUTPUT = "changes output"

DEFER_PLE_PEAK_GIB = 8.93
DEFER_PLE_RESIDENT_AFTER_GIB = 0.07
DEFER_PLE_CAP_GIB = 10.0


def defer_ple_hint(engine, model_quant, has_separate_ple_table, cgroup_cap_gib=None):
    """Say whether --defer-ple is the right flag for this engine and quant.

    Advice only: nothing is started, stopped or changed here.
    """
    if cgroup_cap_gib is not None:
        if isinstance(cgroup_cap_gib, bool) or not isinstance(cgroup_cap_gib, (int, float)):
            raise ValueError("cgroup_cap_gib must be a number (GiB) or None")
        if cgroup_cap_gib <= 0:
            raise ValueError("cgroup_cap_gib must be greater than 0")

    engine_is_ik = "ik_llama" in str(engine).lower()
    quant_is_nvfp4 = "nvfp4" in str(model_quant).lower()

    if not engine_is_ik:
        return {
            "applies": False,
            "advice": ADVICE_ONLY,
            "reason": "The engine is not ik_llama.cpp, so --defer-ple does not apply.",
        }
    if not quant_is_nvfp4:
        return {
            "applies": False,
            "advice": ADVICE_ONLY,
            "reason": "The model quant is not NVFP4, so --defer-ple does not apply.",
        }
    if not has_separate_ple_table:
        return {
            "applies": False,
            "advice": ADVICE_ONLY,
            "reason": "The GGUF has no separate PLE / n-gram table, so there is nothing to defer.",
        }

    if cgroup_cap_gib is None:
        fits_cap = None
    else:
        fits_cap = DEFER_PLE_PEAK_GIB <= cgroup_cap_gib

    return {
        "applies": True,
        "advice": ADVICE_ONLY,
        "flag": "--defer-ple",
        "changes_output": False,
        "hint": (
            "Pass --defer-ple so the PLE / n-gram table stays file-backed with "
            "MADV_RANDOM and MADV_DONTNEED instead of being copied into anonymous "
            "RAM when ik_llama.cpp converts NVFP4 tensors at load."
        ),
        "reason": (
            "On Laplace without it the 20.27 GiB n-gram table was pulled into RAM "
            "and tripped a 10 GiB cgroup cap; with it the peak was 8.93 GiB and "
            "0.07 GiB stayed resident afterward. Measured once on one machine."
        ),
        "measured": {
            "peak_gib": DEFER_PLE_PEAK_GIB,
            "resident_after_gib": DEFER_PLE_RESIDENT_AFTER_GIB,
            "cap_gib": DEFER_PLE_CAP_GIB,
            "oom_events": 0,
            "source": "bench/speedup-p26-20261211",
        },
        "fits_cap": fits_cap,
        "lay": hints.lay("hint:defer_ple"),
    }


VERIFIED_LAPLACE_ROWS = [
    {
        "id": "base",
        "group": "same-file",
        "title": "Base: stock llama.cpp b12977",
        "engine": "llama.cpp b12977",
        "model_file": "Qwen4-35B-A3B-Q4_K_M.gguf",
        "flags": "-ngl 99 --n-cpu-moe 22 -fa on --cache-ram 0",
        "decode_tps": 33.7,
        "long_prefill_tps": 331.0,
        "svgjs_tps": None,
        "changes_output": False,
        "source": "bench/graph-baseline-20261210-gpu3/base/summary.json",
        "svgjs_source": None,
        "note": "graph-v1, 3 reps",
    },
    {
        "id": "update1",
        "group": "same-file",
        "title": "Update 1: crossover build + 3 GiB VRAM expert cache",
        "engine": "llama.cpp crossover 0c602eb6",
        "model_file": "Qwen4-35B-A3B-Q4_K_M.gguf",
        "flags": "-ngl 99 --n-cpu-moe 22 -fa on --cache-ram 0 --moe-cache-mib 3072 --moe-cache-cpu-share 0",
        "decode_tps": 38.09,
        "long_prefill_tps": 471.1,
        "svgjs_tps": None,
        "changes_output": False,
        "source": "bench/speedup-p22-20261211/u1-control-scoped-nohigh/summary.json",
        "svgjs_source": None,
        "note": "same-session Update 1 control, 2 reps, MemoryMax=10G scope",
    },
    {
        "id": "update2-ik-q4km",
        "group": "same-file",
        "title": "Update 2: ik_llama.cpp Q4_K_M -ncmoe 14, KV q8_0",
        "engine": "ik_llama.cpp 40d4ad0",
        "model_file": "Qwen4-35B-A3B-Q4_K_M.gguf",
        "flags": "-ngl 99 -ncmoe 14 -fa on -ctk q8_0 -ctv q8_0",
        "decode_tps": 63.47,
        "long_prefill_tps": 1014.2,
        "svgjs_tps": 63.46,
        "changes_output": True,
        "source": "bench/speedup-p23-20261211/ikd-ncm14-kvq8/summary.json",
        "svgjs_source": "bench/speedup-p25-20261211/ik-q4km-ncm14-kvq8-ref-b-svgjs/summary.json",
        "note": (
            "different engine and KV q8_0: tokens can differ from stock llama.cpp, "
            "so it is opt-in and labeled changes output; 2 reps"
        ),
    },
    {
        "id": "nvfp4-llamacpp-ncm12",
        "group": "engine-swap",
        "title": "llama.cpp b12977, stock NVFP4, -ncmoe 12",
        "engine": "llama.cpp b12977",
        "model_file": "Qwen4-35B-A3B-NVFP4 (Avifenesh GGUF, stock weights)",
        "flags": "--ple <ngram-table> -ot per_layer_token_embd=CPU -ngl 99 --n-cpu-moe 12 -fa on --cache-ram 0 -ctk q8_0 -ctv q8_0",
        "decode_tps": 55.99,
        "long_prefill_tps": 1233.5,
        "svgjs_tps": 57.39,
        "changes_output": True,
        "source": "bench/speedup-p25-20261211/sb-nvfp4-ncm12/summary.json",
        "svgjs_source": "bench/speedup-p25-20261211/sb-nvfp4-ncm12-svgjs/summary.json",
        "note": "NVFP4 is a different quant file than Q4_K_M, so output differs; 2 reps",
    },
    {
        "id": "nvfp4-ik-deferple-ncm14",
        "group": "engine-swap",
        "title": "ik_llama.cpp, stock NVFP4, --defer-ple -ncmoe 14",
        "engine": "ik_llama.cpp 40d4ad0",
        "model_file": "Qwen4-35B-A3B-NVFP4 (Avifenesh GGUF, stock weights)",
        "flags": "--ngram-file <ngram-table> --defer-ple -ot per_layer_token_embd=CPU -ngl 99 -ncmoe 14 -fa on -ctk q8_0 -ctv q8_0",
        "decode_tps": 59.03,
        "long_prefill_tps": 1008.7,
        "svgjs_tps": 59.10,
        "changes_output": True,
        "source": "bench/speedup-p26-20261211/ik-nvfp4-dple-ncm14/summary.json",
        "svgjs_source": "bench/speedup-p26-20261211/ik-nvfp4-dple-ncm14-svgjs/summary.json",
        "note": "runs under a 10 GiB cgroup cap thanks to --defer-ple (peak 8.93 GiB); 2 reps",
    },
    {
        "id": "nvfp4-dflash2-ncm18",
        "group": "engine-swap",
        "title": "llama.cpp b12977 NVFP4 -ncmoe 18 + DFlash2 n-max 4, p-min 0.5",
        "engine": "llama.cpp b12977",
        "model_file": "Qwen4-35B-A3B-NVFP4 (Avifenesh GGUF, stock weights)",
        "flags": "--ple <ngram-table> -ot per_layer_token_embd=CPU -ngl 99 --n-cpu-moe 18 -fa on --cache-ram 0 -ctk q8_0 -ctv q8_0 -md <DFlash2-Q8_0> --spec-type draft-dflash2 --spec-draft-n-max 4 --spec-draft-p-min 0.5 --spec-draft-ngl 99",
        "decode_tps": 49.36,
        "long_prefill_tps": 472.6,
        "svgjs_tps": 69.43,
        "changes_output": True,
        "source": "bench/speedup-p25-20261211/sb-nvfp4-ncm18-df2-n4-pmin05/summary.json",
        "svgjs_source": "bench/speedup-p25-20261211/sb-nvfp4-ncm18-df2-n4-pmin05-svgjs/summary.json",
        "note": (
            "drafting wins on the SVG+JS prompt (acceptance 0.63) but is slower on "
            "the graph-v1 mix, and its output was not identical across reps; 2 reps"
        ),
    },
]


def _row_by_id(row_id):
    for row in VERIFIED_LAPLACE_ROWS:
        if row["id"] == row_id:
            return row
    raise ValueError("no verified row with id " + repr(row_id))


def speedups():
    """Turn the recorded rows into plain percentage and multiple comparisons."""
    a = _row_by_id("base")
    b = _row_by_id("update1")
    c = _row_by_id("update2-ik-q4km")
    d = _row_by_id("nvfp4-llamacpp-ncm12")
    f = _row_by_id("nvfp4-dflash2-ncm18")

    return {
        "u2_vs_u1_decode_pct": round((c["decode_tps"] / b["decode_tps"] - 1) * 100, 1),
        "u2_vs_u1_prefill_x": round(c["long_prefill_tps"] / b["long_prefill_tps"], 2),
        "u2_vs_base_decode_pct": round((c["decode_tps"] / a["decode_tps"] - 1) * 100, 1),
        "u2_vs_base_prefill_x": round(c["long_prefill_tps"] / a["long_prefill_tps"], 2),
        "nvfp4_prefill_vs_u1_x": round(d["long_prefill_tps"] / b["long_prefill_tps"], 2),
        "dflash2_svgjs_vs_ik_pct": round((f["svgjs_tps"] / c["svgjs_tps"] - 1) * 100, 1),
    }


def check_against_bench(repo_root, strict=False):
    """Compare the recorded numbers against the saved bench summary.json files.

    Returns a list of plain problem strings; empty means everything matched.
    Nothing is written, moved or deleted by this check.
    """
    problems = []

    def _read(path):
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    def _compare(path, data, key, expected, row_id):
        if key not in data:
            problems.append("%s: %s has no %r" % (row_id, path, key))
            return
        value = data[key]
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            problems.append("%s: %s in %s is not a number (%r)" % (row_id, key, path, value))
            return
        if abs(value - expected) > 0.05:
            problems.append(
                "%s: %s in %s is %s but the recorded value is %s"
                % (row_id, key, path, round(value, 2), expected)
            )

    for row in VERIFIED_LAPLACE_ROWS:
        source = row["source"]
        if source:
            path = os.path.join(repo_root, source)
            if not os.path.exists(path):
                if strict:
                    problems.append("missing: " + path)
            else:
                try:
                    data = _read(path)
                except (OSError, ValueError) as exc:
                    problems.append("unreadable: %s (%s)" % (path, exc))
                else:
                    _compare(source, data, "decode_tps_median_all", row["decode_tps"], row["id"])
                    _compare(
                        source,
                        data,
                        "prompt_tps_median_long",
                        row["long_prefill_tps"],
                        row["id"],
                    )

        svgjs_source = row["svgjs_source"]
        if svgjs_source and row["svgjs_tps"] is not None:
            path = os.path.join(repo_root, svgjs_source)
            if not os.path.exists(path):
                if strict:
                    problems.append("missing: " + path)
            else:
                try:
                    data = _read(path)
                except (OSError, ValueError) as exc:
                    problems.append("unreadable: %s (%s)" % (path, exc))
                else:
                    _compare(
                        svgjs_source,
                        data,
                        "decode_tps_median",
                        row["svgjs_tps"],
                        row["id"],
                    )

    return problems


TENSORFOLD_HINT_IDS = ("expert_telemetry", "next_layer_prefetch", "layer_major_prefill")

_TENSORFOLD_TITLES = {
    "expert_telemetry": "Log expert routing so the hottest experts can stay in VRAM",
    "next_layer_prefetch": "Start reading the next layer's experts early",
    "layer_major_prefill": "Read each expert once per layer during prompt prefill",
}

_TENSORFOLD_HINTS = {
    "expert_telemetry": (
        "Log which experts each token routes to and how often, so the hottest "
        "experts can be kept in VRAM."
    ),
    "next_layer_prefetch": (
        "Use the router's forecast of the next layer's experts to start reading "
        "them from disk early, which is lossless because it only changes timing."
    ),
    "layer_major_prefill": (
        "During prompt prefill, process the prompt layer by layer so each expert's "
        "weights are read once per layer instead of once per token; TensorFold "
        "measured 147.7 to 51.0 MB per token on its phone engine."
    ),
}


def tensorfold_hints():
    """Advice hints inspired by TensorFold. Advice only, nothing is changed."""
    out = []
    for hint_id in TENSORFOLD_HINT_IDS:
        out.append(
            {
                "id": hint_id,
                "title": _TENSORFOLD_TITLES[hint_id],
                "advice": ADVICE_ONLY,
                "changes_output": False,
                "update": "Update 2 advice only",
                "update3_note": "a live per-expert compute cache inside the engine is Update 3 engine work",
                "hint": _TENSORFOLD_HINTS[hint_id],
                "source": "TensorFold (ThinkOffApp, Apache 2.0), study note 2026-12-11",
                "lay": hints.lay("hint:" + hint_id),
            }
        )
    return out


def _lay_block(lay_lines):
    if not lay_lines:
        return []
    return ["  " + line for line in lay_lines]


def render_text():
    """Plain text summary of the Update 2 findings, for humans."""
    lines = []
    lines.append("Saint Update 2 verified findings (Laplace, RTX 5060 Ti 16 GB)")
    lines.append("")

    lines.append("Measured rows")
    for row in VERIFIED_LAPLACE_ROWS:
        parts = [
            "%s: decode %s tok/s, long prefill %s tok/s"
            % (row["title"], row["decode_tps"], row["long_prefill_tps"])
        ]
        line = parts[0]
        if row["svgjs_tps"] is not None:
            line += ", SVG+JS %s tok/s" % row["svgjs_tps"]
        if row["changes_output"]:
            line += ", changes output"
        lines.append(line)
    lines.append("")

    lines.append("Speedups")
    for key, value in speedups().items():
        lines.append("  %s: %s" % (key, value))
    lines.append("")

    lines.append("--defer-ple rule")
    defer = defer_ple_hint("ik_llama.cpp", "NVFP4", True)
    lines.append("  flag: %s" % defer["flag"])
    lines.append("  hint: %s" % defer["hint"])
    lines.append("  reason: %s" % defer["reason"])
    lines.append("  measured: peak %s GiB, resident after %s GiB, cap %s GiB, oom_events %s"
                 % (
                     defer["measured"]["peak_gib"],
                     defer["measured"]["resident_after_gib"],
                     defer["measured"]["cap_gib"],
                     defer["measured"]["oom_events"],
                 ))
    lines.append("  in plain terms:")
    lines.extend(_lay_block(hints.lay_lines("hint:defer_ple")))
    lines.append("")

    lines.append("TensorFold-inspired advice")
    for item in tensorfold_hints():
        lines.append("  %s: %s" % (item["id"], item["hint"]))
        lines.append("    %s" % item["update3_note"])
        lines.append("  in plain terms:")
        lines.extend(_lay_block(hints.lay_lines("hint:" + item["id"])))

    return "\n".join(lines)


def as_json():
    """The same findings as a JSON string, for tools that want data."""
    return json.dumps(
        {
            "rows": VERIFIED_LAPLACE_ROWS,
            "speedups": speedups(),
            "defer_ple": defer_ple_hint("ik_llama.cpp", "NVFP4", True),
            "tensorfold_hints": tensorfold_hints(),
        },
        indent=2,
    )
