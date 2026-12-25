"""Saint Update 2 verified findings for the saint_observer package.

This module holds the verified Laplace findings from Saint Update 2, measured
on an RTX 5060 Ti 16 GB with Qwen4-35B-A3B, across the GPU windows P23, P25
and P26. It also carries the --defer-ple rule for ik_llama.cpp when it runs
NVFP4 tensors, and a set of TensorFold-inspired advice hints (credit:
TensorFold by ThinkOffApp, Apache 2.0). P31 added the Basalt pack table (one
table on purpose, so the reviewer updates every Basalt number in one place),
the measured hardware bandwidths, the Qwen3-8B same-family draft row, the
Qwen3-30B-A3B "already near optimal" verdict and the --moe-cache-mib
negative finding.

Everything here is advice and recorded data only. This module never starts,
stops or changes anything running. A live per-expert compute cache inside the
engine is Update 3 engine work and is deliberately not part of this module.
"""

import json
import os

from saint_observer import hints

ADVICE_ONLY = hints.ADVICE_ONLY

CHANGES_OUTPUT = "changes output"

# The OS features these findings talk about, each explained per feature.
FINDINGS_OS_FEATURES = ("hard_memory_cap", "direct_io", "basalt",
                        "llama_cpp_cuda", "llama_cpp_metal", "mlx")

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

for _finding_row in VERIFIED_LAPLACE_ROWS:
    _finding_row["label"] = (
        "changes output" if _finding_row.get("changes_output", True)
        else "lossless"
    )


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


# P31: measured hardware bandwidths for Laplace, verified (P30 run
# H-hardware, basalt-bench --hardware). The spec-sheet figures Saint used
# before are listed for contrast.
LAPLACE_MEASURED_HARDWARE = [
    {
        "id": "ddr5-read",
        "label": "DDR5 read bandwidth",
        "measured_gbs": 55.3,
        "spec_sheet_gbs": 72.0,
        "verified": True,
        "source": "p30-ceiling-and-models-20261211-232349 (run H-hardware)",
    },
    {
        "id": "pcie-h2d",
        "label": "PCIe host-to-device bandwidth",
        "measured_gbs": 14.2,
        "spec_sheet_gbs": 15.75,
        "verified": True,
        "source": "p30-ceiling-and-models-20261211-232349 (run H-hardware)",
    },
]

# P31: the Basalt engine numbers for Qwen4-35B-A3B on Laplace. ONE table
# on purpose: the reviewer updates every Basalt number here and nowhere
# else. The leading rows are the newest Dec 14 measurements: the P31-3
# max-cap runs (13.5 and 14 GiB, with the --ram-reserve-mib 512 row the
# best NVFP4 so far), then the 13 GiB cap (run p31b-cap13g-20261214-025106)
# and the old 10 GiB cap (run p31-postreboot-20261214-021821), and the
# STQ 2.75-bit pack with and without --spec 12. The pre-reboot rows stay
# as history, labeled with the day they were measured. Every row changes
# output. Lay text for the table lives at hints key "hint:basalt_packs".
BASALT_ROWS = [
    {
        "id": "swift-qwen4-35b-a3b-nvfp4",
        "title": "Swift-Qwen4-35B-A3B NVFP4 pack (opt-in; different "
                 "model, changes output)",
        "engine": "basalt 0.7.3",
        "model_file": "Swift-Qwen4-35B-A3B-NVFP4.basalt",
        "flags": "--kv int8 --max-context 8192 --ple-io direct "
                 "--vram-reserve-mib 256 --ram-reserve-mib 512",
        "cap_gib": 14,
        "svgjs_tps": 317.95,
        "svgjs_best_tps": 335.6,
        "bench_conv_tps": None,
        "bench_struct_tps": None,
        "bench_prose_tps": None,
        "std_decode_tps": 241.15,
        "long_prefill_tps": 1566.5,
        "community_decode_tps": None,
        "top1_pct": None,
        "experts_ram_gib": 6.2,
        "experts_ssd_gib": 0.0,
        "cgroup_peak_gib": 11.6,
        "oom_kills": 0,
        "tta_median_s": 1.545,
        "tta_total_s": 48.6,
        "tta_thinking_median": 188,
        "tta_runs": 30,
        "changes_output": True,
        "opt_in": True,
        "different_model": True,
        "verified": "verified (post-reboot, Dec 14, opt-in pack)",
        "source": "swift-test-20261214-034029 (Swift runs)",
        "note": "a fine-tune of the Qwen4-35B-A3B attention weights, not "
                "stock weights, so it is opt-in and never a default: "
                "317.95 median versus stock 311.85 in the same window "
                "(about run-to-run noise), but the time to a finished "
                "answer was only about 1.08x faster (median 1.545 s "
                "versus 1.81 s over 30 runs) and long prefill was about "
                "12 percent lower in a single 2-rep sample (unconfirmed); "
                "correctness 22/24 versus 21/24, safety spot check 4 "
                "refusals out of 4 on both; needs Basalt 0.7.0 or newer "
                "(verified loading on 0.7.3)",
    },
    {
        "id": "qwen4-35b-a3b-nvfp4-samewindow",
        "title": "Basalt NVFP4 pack, 14 GiB cap, --ram-reserve-mib 512 "
                 "(same window as the Swift run)",
        "engine": "basalt 0.7.3",
        "model_file": "Qwen4-35B-A3B-NVFP4.basalt",
        "flags": "--kv int8 --max-context 8192 --ple-io direct "
                 "--vram-reserve-mib 256 --ram-reserve-mib 512",
        "cap_gib": 14,
        "svgjs_tps": 311.85,
        "svgjs_best_tps": 330.5,
        "bench_conv_tps": None,
        "bench_struct_tps": None,
        "bench_prose_tps": None,
        "std_decode_tps": 225.1,
        "long_prefill_tps": 1780.0,
        "community_decode_tps": None,
        "top1_pct": 93.7,
        "experts_ram_gib": None,
        "experts_ssd_gib": 0.0,
        "cgroup_peak_gib": 11.3,
        "oom_kills": 0,
        "tta_median_s": 1.81,
        "tta_total_s": 59.3,
        "tta_thinking_median": 240,
        "tta_runs": 30,
        "changes_output": True,
        "verified": "verified (post-reboot, Dec 14)",
        "source": "swift-test-20261214-034029 (stock runs)",
        "note": "the stock reference of the Swift window; above the "
                "earlier 288.7 best because the GPU was otherwise idle "
                "here, so compare Swift against this row, not the older "
                "one; time to a finished answer median 1.81 s over 30 "
                "runs (thinking median 240 tokens)",
    },
    {
        "id": "qwen4-35b-a3b-nvfp4-cap14g-ramreserve512",
        "title": "Basalt NVFP4 pack, 14 GiB cap, --ram-reserve-mib 512 "
                 "(best NVFP4 so far)",
        "engine": "basalt (P29 build)",
        "model_file": "Qwen4-35B-A3B-NVFP4.basalt",
        "flags": "--kv int8 --max-context 8192 --ple-io direct "
                 "--vram-reserve-mib 256 --ram-reserve-mib 512",
        "cap_gib": 14,
        "svgjs_tps": 288.7,
        "svgjs_best_tps": 301.8,
        "bench_conv_tps": None,
        "bench_struct_tps": None,
        "bench_prose_tps": None,
        "std_decode_tps": None,
        "long_prefill_tps": None,
        "community_decode_tps": None,
        "top1_pct": 93.7,
        "experts_ram_gib": 6.1,
        "experts_ssd_gib": 0.0,
        "cgroup_peak_gib": 11.2,
        "oom_kills": 0,
        "changes_output": True,
        "verified": "verified (post-reboot, Dec 14)",
        "source": "p31c-maxcap-20261214-031416 (run L1)",
        "note": "best NVFP4 result so far: 6.1 GiB of experts in RAM, "
                "none left on SSD, cgroup peak 11.2 GiB; this reserve is "
                "now Saint's default at caps at or above the recommended "
                "size; 4 reps",
    },
    {
        "id": "qwen4-35b-a3b-nvfp4-cap14g",
        "title": "Basalt NVFP4 pack, 14 GiB memory cap (post-reboot)",
        "engine": "basalt (P29 build)",
        "model_file": "Qwen4-35B-A3B-NVFP4.basalt",
        "flags": "--kv int8 --max-context 8192 --ple-io direct "
                 "--vram-reserve-mib 256 --ram-reserve-mib 1024",
        "cap_gib": 14,
        "svgjs_tps": 281.95,
        "svgjs_best_tps": 293.6,
        "bench_conv_tps": None,
        "bench_struct_tps": None,
        "bench_prose_tps": None,
        "std_decode_tps": None,
        "long_prefill_tps": None,
        "community_decode_tps": None,
        "top1_pct": 93.7,
        "experts_ram_gib": 5.6,
        "experts_ssd_gib": 0.1,
        "cgroup_peak_gib": 11.6,
        "oom_kills": 0,
        "changes_output": True,
        "verified": "verified (post-reboot, Dec 14)",
        "source": "p31c-maxcap-20261214-031416 (run C2)",
        "note": "zero OOM kills and zero swap, memory pressure (PSI full "
                "avg10) at most 0.75, the desktop stayed calm; 4 reps",
    },
    {
        "id": "qwen4-35b-a3b-nvfp4-cap13g5",
        "title": "Basalt NVFP4 pack, 13.5 GiB memory cap (post-reboot)",
        "engine": "basalt (P29 build)",
        "model_file": "Qwen4-35B-A3B-NVFP4.basalt",
        "flags": "--kv int8 --max-context 8192 --ple-io direct "
                 "--vram-reserve-mib 256 --ram-reserve-mib 1024",
        "cap_gib": 13.5,
        "svgjs_tps": 240.4,
        "svgjs_best_tps": 255.4,
        "bench_conv_tps": None,
        "bench_struct_tps": None,
        "bench_prose_tps": None,
        "std_decode_tps": None,
        "long_prefill_tps": None,
        "community_decode_tps": None,
        "top1_pct": 93.7,
        "experts_ram_gib": 4.8,
        "experts_ssd_gib": 0.9,
        "cgroup_peak_gib": 11.4,
        "oom_kills": 0,
        "changes_output": True,
        "verified": "verified (post-reboot, Dec 14)",
        "source": "p31c-maxcap-20261214-031416 (run C1)",
        "note": "4 reps; in this window it held less expert RAM and ran "
                "slower than both the 13 and the 14 GiB rows",
    },
    {
        "id": "qwen4-35b-a3b-nvfp4-cap13g",
        "title": "Basalt NVFP4 pack, 13 GiB memory cap (post-reboot)",
        "engine": "basalt (P29 build)",
        "model_file": "Qwen4-35B-A3B-NVFP4.basalt",
        "flags": "--kv int8 --max-context 8192 --ple-io direct "
                 "--vram-reserve-mib 256 --ram-reserve-mib 1024",
        "cap_gib": 13,
        "svgjs_tps": 276.05,
        "svgjs_best_tps": 287.3,
        "bench_conv_tps": 189.0,
        "bench_struct_tps": 387.0,
        "bench_prose_tps": 141.0,
        "std_decode_tps": 199.8,
        "long_prefill_tps": 1416.5,
        "community_decode_tps": None,
        "top1_pct": 93.7,
        "experts_ram_gib": 5.7,
        "experts_ssd_gib": 0.1,
        "cgroup_peak_gib": 11.6,
        "oom_kills": 0,
        "changes_output": True,
        "verified": "verified (post-reboot, Dec 14)",
        "source": "p31b-cap13g-20261214-025106",
        "note": "5.7 GiB of experts kept in RAM, 0.1 GiB on SSD; cgroup "
                "peak 11.6 GiB, zero OOM kills; --community still "
                "refused (it would read 4.4 GiB of experts from SSD "
                "while Basalt keeps its own 7 GiB RAM safety headroom), "
                "so there is no community row",
    },
    {
        "id": "qwen4-35b-a3b-nvfp4-cap10g",
        "title": "Basalt NVFP4 pack, 10 GiB memory cap (post-reboot)",
        "engine": "basalt (P29 build)",
        "model_file": "Qwen4-35B-A3B-NVFP4.basalt",
        "flags": "--kv int8 --max-context 8192 --ple-io direct "
                 "--vram-reserve-mib 256 --ram-reserve-mib 1024",
        "cap_gib": 10,
        "svgjs_tps": 211.25,
        "svgjs_best_tps": 235.9,
        "bench_conv_tps": 124.0,
        "bench_struct_tps": 327.0,
        "bench_prose_tps": 101.0,
        "std_decode_tps": 99.0,
        "long_prefill_tps": 1006.0,
        "community_decode_tps": None,
        "top1_pct": 93.7,
        "experts_ram_gib": 2.9,
        "experts_ssd_gib": 2.7,
        "cgroup_peak_gib": 10.0,
        "oom_kills": 0,
        "changes_output": True,
        "verified": "verified (post-reboot, Dec 14)",
        "source": "p31-postreboot-20261214-021821",
        "note": "2.9 GiB of experts in RAM, 2.7 GiB on SSD; the cgroup "
                "peak hit the 10 GiB cap; same flags as the 13 GiB row, "
                "so the pair shows what the larger cap is worth",
    },
    {
        "id": "qwen4-35b-a3b-nvfp4-prereboot",
        "title": "Basalt NVFP4 pack, pre-reboot (history row)",
        "engine": "basalt (P29 build)",
        "model_file": "Qwen4-35B-A3B-NVFP4.basalt",
        "flags": "--kv int8 --max-context 8192 --ple-io direct "
                 "--vram-reserve-mib 256 --ram-reserve-mib 1024",
        "cap_gib": 10,
        "svgjs_tps": 140.2,
        "svgjs_best_tps": None,
        "bench_conv_tps": 72.0,
        "bench_struct_tps": 242.0,
        "bench_prose_tps": 82.0,
        "std_decode_tps": 48.5,
        "long_prefill_tps": 698.5,
        "community_decode_tps": None,
        "top1_pct": 93.7,
        "experts_ram_gib": None,
        "experts_ssd_gib": None,
        "cgroup_peak_gib": None,
        "oom_kills": None,
        "changes_output": True,
        "verified": "verified (measured Dec 12 before the reboot, P29/P30 "
                    "runs); kept as a history row",
        "source": "p29-moecache-basalt-20261211-213800 and p30-ceiling-and-models-20261211-232349",
        "note": "same flags as the post-reboot rows; the community "
                "model list refused to load while about 6 GiB of "
                "experts sat on SSD",
    },
    {
        "id": "qwen4-35b-a3b-stq-3.0",
        "title": "Basalt STQ 3.0-bit pack (all experts in VRAM)",
        "engine": "basalt (P29 build)",
        "model_file": "Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt",
        "flags": "--kv int8 --max-context 8192 --ple-io direct",
        "cap_gib": 10,
        "svgjs_tps": 273.7,
        "svgjs_best_tps": None,
        "bench_conv_tps": 165.0,
        "bench_struct_tps": 353.0,
        "bench_prose_tps": 128.0,
        "std_decode_tps": None,
        "long_prefill_tps": None,
        "community_decode_tps": 267.2,
        "top1_pct": 91.2,
        "experts_ram_gib": None,
        "experts_ssd_gib": None,
        "cgroup_peak_gib": None,
        "oom_kills": None,
        "changes_output": True,
        "verified": "verified (measured Dec 12 before the reboot, P29/P30 "
                    "runs)",
        "source": "p29-moecache-basalt-20261211-213800 and p30-ceiling-and-models-20261211-232349",
        "note": "every expert fits in VRAM",
    },
    {
        "id": "qwen4-35b-a3b-stq-2.75",
        "title": "Basalt STQ 2.75-bit pack, post-reboot (all experts in "
                 "VRAM)",
        "engine": "basalt (P29 build)",
        "model_file": "Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt",
        "flags": "--kv int8 --max-context 8192 --ple-io direct",
        "cap_gib": 10,
        "svgjs_tps": 322.5,
        "svgjs_best_tps": 323.1,
        "bench_conv_tps": 188.0,
        "bench_struct_tps": 400.0,
        "bench_prose_tps": 150.0,
        "std_decode_tps": None,
        "long_prefill_tps": None,
        "community_decode_tps": None,
        "top1_pct": 90.0,
        "experts_ram_gib": None,
        "experts_ssd_gib": 0.0,
        "cgroup_peak_gib": None,
        "oom_kills": 0,
        "changes_output": True,
        "verified": "verified (post-reboot, Dec 14)",
        "source": "p31-postreboot-20261214-021821",
        "note": "every expert fits in VRAM; identical output across "
                "reps; fastest verified pack",
    },
    {
        "id": "qwen4-35b-a3b-stq-2.75-spec12",
        "title": "Basalt STQ 2.75-bit pack with --spec 12 (all experts in "
                 "VRAM)",
        "engine": "basalt (P29 build)",
        "model_file": "Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt",
        "flags": "--kv int8 --max-context 8192 --ple-io direct --spec 12",
        "cap_gib": 10,
        "svgjs_tps": 325.7,
        "svgjs_best_tps": 326.2,
        "bench_conv_tps": None,
        "bench_struct_tps": None,
        "bench_prose_tps": None,
        "std_decode_tps": None,
        "long_prefill_tps": None,
        "community_decode_tps": None,
        "top1_pct": 90.0,
        "experts_ram_gib": None,
        "experts_ssd_gib": 0.0,
        "cgroup_peak_gib": None,
        "oom_kills": 0,
        "changes_output": True,
        "verified": "verified (post-reboot, Dec 14)",
        "source": "p31c-maxcap-20261214-031416 (STQ --spec 12 lever run)",
        "note": "the new best on Laplace; 6 reps with identical output "
                "across reps for this pack; Saint's launch plan adds "
                "--spec 12 for it",
    },
]

for _finding_row in BASALT_ROWS:
    _finding_row["label"] = "changes output"

# P31-3: the measured ceiling for the memory size setting on Laplace.
BASALT_MAX_CAP_NOTE = (
    "the most RAM Saint can give on Laplace is 14 GiB (tested safe at "
    "13.5 and 14 GiB: zero OOM kills, zero swap, memory pressure PSI "
    "full avg10 at most 0.75, desktop stayed calm); Basalt used at most "
    "about 12.4 GiB even with a 14 GiB cap, because it keeps its own "
    "RAM floor, so above about 12.5 GiB the extra cap is not used by "
    "this model"
)

BASALT_QUALITY_NOTE = (
    "smaller packs are faster because every expert fits in VRAM, but "
    "they agree with the full model's top token less often (93.7 vs "
    "91.2 vs 90.0 percent)"
)

# P31: same-family draft pair, verified (P30 run M1-*). Output was
# byte-identical to stock llama-server under greedy settings.
QWEN3_DRAFT_ROW = {
    "id": "qwen3-8b-draft-0.6b",
    "title": "Qwen3-8B Q4_K_M with same-family draft Qwen3-0.6B Q8_0",
    "model_file": "Qwen3-8B-Q4_K_M.gguf",
    "draft_file": "Qwen3-0.6B-Q8_0.gguf",
    "stock_tps": 64.6,
    "draft_tps": 134.3,
    "speedup_x": 2.08,
    "output": "byte-identical to stock llama-server (greedy settings)",
    "changes_output": False,
    "verified": True,
    "source": "p30-ceiling-and-models-20261211-232349 (runs M1-*)",
}

# P31: the "already near optimal" verdict, verified (P30 run M2-*).
NEAR_OPTIMAL_ROWS = [
    {
        "id": "qwen3-30b-a3b-autofit",
        "title": "Qwen3-30B-A3B on stock llama-server auto-fit",
        "model_file": "Qwen3-30B-A3B",
        "stock_autofit_tps": 76.9,
        "saint_tuned_tps": 75.9,
        "ratio": 0.99,
        "verdict": "already near optimal",
        "verified": True,
        "source": "p30-ceiling-and-models-20261211-232349 (runs M2-*)",
        "note": "Saint's offload tuning did not beat stock auto-fit, so "
                "the honest advice is to leave the settings alone",
    },
]

for _finding_row in NEAR_OPTIMAL_ROWS:
    _finding_row["label"] = "advice only"

# P31: the --moe-cache-mib negative finding, verified (P29 runs). Saint
# never recommends the flag as a speed option on this hardware class.
MOE_CACHE_MIB_ROWS = {
    "id": "moe-cache-mib-negative",
    "title": "--moe-cache-mib expert cache on a 16 GB card with PCIe x8",
    "rows": [
        {"engine": "llama.cpp", "stock_tps": 71.8,
         "best_with_flag_tps": 49.9},
        {"engine": "ik_llama.cpp", "stock_tps": 63.7,
         "best_with_flag_tps": 42.5},
    ],
    "cache_hit_pct": 0.0,
    "pcie_uploads_gib": 8.8,
    "verified": True,
    "source": "p29-moecache-basalt-20261211-213800",
    "verdict": ("slower in every measured configuration; never recommend "
                "it as a speed option on cards with 16 GB or less VRAM, "
                "tight RAM and a PCIe x8 or narrower link"),
}

for _finding_row in MOE_CACHE_MIB_ROWS["rows"]:
    _finding_row["label"] = "changes output"


# P31-4: the verified auto-fit evidence for oversized models (run folder
# p31d-inkling-fit-20261214-033040, Dec 14, MemoryMax=14G, llama.cpp
# b12977, -ngl 99 -fa on -np 1 --cache-ram 0, 2 prompts x 128 tokens).
# The model is Inkling-2-Mini IQ4_NL, a looped MoE (16.42 GiB file:
# experts 14.64 GiB over 24 layers, other 1.69 GiB; loop layers 6-18 run
# 3 times per token). Placement keeps the same weights either way, but
# moving expert layers between CPU and GPU can change greedy output because
# CPU and GPU kernels accumulate floating point in a different order; identity
# must be measured with the output md5 check, never assumed. The KV q8_0 rows
# change output and are labeled.
INKLING_AUTOFIT_ROW = {
    "id": "inkling2-mini-autofit",
    "title": "Auto-fit: Inkling-2-Mini IQ4_NL (looped MoE) made to work "
             "on a 16 GB card",
    "model_file": "Inkling-2-Mini-IQ4_NL.gguf",
    "before": "about 1.5 to 6.6 decode tok/s with the old step 33 "
              "layout (--n-cpu-moe 22, disk-bound, stopped by the "
              "watchdog)",
    "after": "49.83 decode tok/s with --n-cpu-moe 4 and KV q8_0 "
             "(changes output); 49.39 with --n-cpu-moe 6 and load mode "
             "dio (output unchanged, about half the RAM)",
    "rows": [
        {"config": "--n-cpu-moe 22 -lm mmap (old step 33 layout)",
         "decode_tps": "1.5 to 6.6", "vram_peak_mib": 11588,
         "ram_peak_gib": 11.25,
         "note": "disk-bound, memory pressure, stopped by the watchdog"},
        {"config": "--n-cpu-moe 8 mmap", "decode_tps": 41.45,
         "vram_peak_mib": 14758, "ram_peak_gib": 11.57, "note": None},
        {"config": "--n-cpu-moe 6 mmap", "decode_tps": 47.09,
         "vram_peak_mib": 15124, "ram_peak_gib": 11.23, "note": None},
        {"config": "--n-cpu-moe 4 -ctk q8_0 -ctv q8_0 mmap",
         "decode_tps": 49.83, "vram_peak_mib": 15804,
         "ram_peak_gib": 10.67,
         "note": "best decode; KV q8_0 changes output"},
        {"config": "-ot layers 20-23 experts =CPU mmap",
         "decode_tps": 45.27, "vram_peak_mib": 14442,
         "ram_peak_gib": 10.98, "note": None},
        {"config": "-ot 20-23 + q8_0 KV mmap", "decode_tps": 40.61,
         "vram_peak_mib": 14216, "ram_peak_gib": 11.0,
         "note": "KV q8_0 changes output"},
        {"config": "-ot layers 0-5 and 20-23 =CPU mmap",
         "decode_tps": 28.84, "vram_peak_mib": 11347,
         "ram_peak_gib": 11.31, "note": "too much on CPU"},
        {"config": "-c 4096 -ot 22-23 q8_0 KV mmap",
         "decode_tps": None, "vram_peak_mib": 15163, "ram_peak_gib": None,
         "note": "failed to create its context: over the VRAM limit"},
        {"config": "--n-cpu-moe 6 -lm dio", "decode_tps": 49.39,
         "vram_peak_mib": 15125, "ram_peak_gib": 5.51,
         "note": "same speed, half the RAM"},
        {"config": "-ot 20-23 -lm dio", "decode_tps": 48.14,
         "vram_peak_mib": 14444, "ram_peak_gib": 5.53, "note": None},
        {"config": "-ot 20-23 -lm none", "decode_tps": 48.39,
         "vram_peak_mib": 14442, "ram_peak_gib": 10.18, "note": None},
        {"config": "-ot 20-23 -b 2048 -ub 2048 mmap",
         "decode_tps": 39.31, "vram_peak_mib": 14985,
         "ram_peak_gib": 10.98, "note": "bigger batch slower here"},
    ],
    "lesson": ("put as many expert layers in VRAM as fit after the KV "
               "and compute buffers (fewer CPU layers wins), shrink the "
               "KV (q8_0, changes output) to buy one or two more layers, "
               "and prefer dio when RAM is tight (same speed, about half "
               "the RAM)"),
    "verified": "verified (Dec 14)",
    "source": "p31d-inkling-fit-20261214-033040",
    "changes_output_note": ("the layer placement keeps the same weights "
                            "either way, but moving expert layers between CPU "
                            "and GPU can change greedy output because CPU and "
                            "GPU kernels accumulate floating point in a different "
                            "order; identity must be measured with the output md5 "
                            "check, never assumed. The KV q8_0 rows change output "
                            "and are labeled"),
}

INKLING_AUTOFIT_ROW["label"] = "changes output"
for _finding_row in INKLING_AUTOFIT_ROW["rows"]:
    _finding_row["label"] = (
        "changes output" if "changes output" in (_finding_row.get("note") or "")
        else "lossless"
    )


# P31-7: the Basalt knob sweep findings table. Seeded only from measured
# data: the P32 sweep window (speed-sweep-p32-20261215-0100, window tag
# s3) is parsed by saint_observer.basalt_sweep.build_findings, which
# reads launch-s3.log, cmds-s3/ and the per-config folders (svgjs.log,
# svgjs/runs.jsonl, conc/conc.jsonl, server.log) and gates
# recommendations on the baseline-to-baseline noise (D0/E0/E1 for NVFP4,
# U0 for STQ). The rows land here once that window has actually run;
# until then the table is empty and renders nothing, because a
# "verified" table may only hold measured numbers. Row schema (per
# config label): knobs changed versus the same-pack baseline argv,
# decode_tps_median / decode_tps_max, wall_1024_s (time to answer),
# acc_pct_median, label ("lossless" only when the output md5 equals the
# same-window baseline's, else "changes output") with label_basis,
# failed/clamped marks, gain_frac versus the baseline median,
# noise_frac, and recommended.
BASALT_KNOB_SWEEP_TITLE = "Basalt knob sweep on Laplace (verified)"
BASALT_KNOB_SWEEP_SOURCE = "speed-sweep-p32-20261215-0100 (window s3)"
BASALT_KNOB_SWEEP_ROWS = [{'config': 'A1-nvfp4-adapt-2-256-070',
  'pack': 'nvfp4',
  'baseline': False,
  'knobs': {'adapt-decay': {'value': '0.70', 'baseline': None},
            'adapt-every': {'value': '2', 'baseline': None},
            'adapt-swaps': {'value': '256', 'baseline': None}},
  'decode_tps_median': None,
  'decode_tps_max': None,
  'wall_1024_s': None,
  'acc_pct_median': None,
  'identical_across_reps': None,
  'label': 'changes output',
  'label_basis': 'never loaded, so output identity is unmeasured; unknown '
                 'counts as changes output until measured',
  'loaded': False,
  'failed': True,
  'fail_note': 'stopped by the heavy swap guard (only about 6.5 GiB of RAM '
               'was free); not measured',
  'svg_exit': 1,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': 0,
  'vram_peak_mib': 15552,
  'baseline_median_tps': None,
  'noise_frac': None,
  'noise_basis': 'no loaded same-pack baseline',
  'gain_frac': None,
  'recommended': False,
  'conc': None},
 {'config': 'A2-nvfp4-adapt-every2',
  'pack': 'nvfp4',
  'baseline': False,
  'knobs': {'adapt-every': {'value': '2', 'baseline': None}},
  'decode_tps_median': None,
  'decode_tps_max': None,
  'wall_1024_s': None,
  'acc_pct_median': None,
  'identical_across_reps': None,
  'label': 'changes output',
  'label_basis': 'never loaded, so output identity is unmeasured; unknown '
                 'counts as changes output until measured',
  'loaded': False,
  'failed': True,
  'fail_note': 'stopped by the heavy swap guard (only about 6.5 GiB of RAM '
               'was free); not measured',
  'svg_exit': 1,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': 0,
  'vram_peak_mib': 15597,
  'baseline_median_tps': None,
  'noise_frac': None,
  'noise_basis': 'no loaded same-pack baseline',
  'gain_frac': None,
  'recommended': False,
  'conc': None},
 {'config': 'A3-nvfp4-adapt-swaps256',
  'pack': 'nvfp4',
  'baseline': False,
  'knobs': {'adapt-swaps': {'value': '256', 'baseline': None}},
  'decode_tps_median': None,
  'decode_tps_max': None,
  'wall_1024_s': None,
  'acc_pct_median': None,
  'identical_across_reps': None,
  'label': 'changes output',
  'label_basis': 'never loaded, so output identity is unmeasured; unknown '
                 'counts as changes output until measured',
  'loaded': False,
  'failed': True,
  'fail_note': 'stopped by the heavy swap guard (only about 6.5 GiB of RAM '
               'was free); not measured',
  'svg_exit': 1,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': None,
  'vram_peak_mib': 15561,
  'baseline_median_tps': None,
  'noise_frac': None,
  'noise_basis': 'no loaded same-pack baseline',
  'gain_frac': None,
  'recommended': False,
  'conc': None},
 {'config': 'A4-nvfp4-adapt-decay070',
  'pack': 'nvfp4',
  'baseline': False,
  'knobs': {'adapt-decay': {'value': '0.70', 'baseline': None}},
  'decode_tps_median': None,
  'decode_tps_max': None,
  'wall_1024_s': None,
  'acc_pct_median': None,
  'identical_across_reps': None,
  'label': 'changes output',
  'label_basis': 'never loaded, so output identity is unmeasured; unknown '
                 'counts as changes output until measured',
  'loaded': False,
  'failed': True,
  'fail_note': 'stopped by the heavy swap guard (only about 6.5 GiB of RAM '
               'was free); not measured',
  'svg_exit': 1,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': 0,
  'vram_peak_mib': 15712,
  'baseline_median_tps': None,
  'noise_frac': None,
  'noise_basis': 'no loaded same-pack baseline',
  'gain_frac': None,
  'recommended': False,
  'conc': None},
 {'config': 'A5-nvfp4-adapt-off',
  'pack': 'nvfp4',
  'baseline': False,
  'knobs': {'adapt-every': {'value': '0', 'baseline': None}},
  'decode_tps_median': 184.25,
  'decode_tps_max': 187.7,
  'wall_1024_s': 5.5775,
  'acc_pct_median': 77.0,
  'identical_across_reps': True,
  'label': 'changes output',
  'label_basis': 'memory starved (1.9 to 4.2 GiB of experts read from '
                 'SSD), no same-window baseline finished, so this is not a '
                 'finding and is never recommended',
  'loaded': True,
  'failed': False,
  'fail_note': None,
  'svg_exit': 0,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': 0,
  'vram_peak_mib': 15534,
  'baseline_median_tps': None,
  'noise_frac': None,
  'noise_basis': 'no loaded same-pack baseline',
  'gain_frac': None,
  'recommended': False,
  'conc': None},
 {'config': 'C1-nvfp4-maxrun4',
  'pack': 'nvfp4',
  'baseline': False,
  'knobs': {'max-running': {'value': '4', 'baseline': None}},
  'decode_tps_median': None,
  'decode_tps_max': None,
  'wall_1024_s': None,
  'acc_pct_median': None,
  'identical_across_reps': None,
  'label': 'changes output',
  'label_basis': 'never loaded, so output identity is unmeasured; unknown '
                 'counts as changes output until measured',
  'loaded': False,
  'failed': True,
  'fail_note': 'stopped by the heavy swap guard (only about 6.5 GiB of RAM '
               'was free); not measured',
  'svg_exit': 1,
  'conc_exit': 0,
  'clamped': [],
  'oom_kills': None,
  'vram_peak_mib': 15568,
  'baseline_median_tps': None,
  'noise_frac': None,
  'noise_basis': 'no loaded same-pack baseline',
  'gain_frac': None,
  'recommended': False,
  'conc': {'streams': [1, 2, 4], 'aggregate_tps_best': 0.0}},
 {'config': 'C2-stq275-maxrun4',
  'pack': 'stq',
  'baseline': False,
  'knobs': {'max-running': {'value': '4', 'baseline': None}},
  'decode_tps_median': None,
  'decode_tps_max': 0,
  'wall_1024_s': None,
  'acc_pct_median': None,
  'identical_across_reps': True,
  'label': 'changes output',
  'label_basis': 'concurrent requests: output identity was not checked, '
                 'and unknown counts as changes output until measured; '
                 'total throughput 1 stream 322.1, 2 streams 446.4, 4 '
                 'streams 608.7 tok/s (each single chat gets slower, 155 '
                 'tok/s at 4)',
  'loaded': True,
  'failed': False,
  'fail_note': None,
  'svg_exit': 0,
  'conc_exit': 0,
  'clamped': [],
  'oom_kills': 0,
  'vram_peak_mib': 15623,
  'baseline_median_tps': 328.25,
  'noise_frac': 0.0551,
  'noise_basis': 'a single same-pack baseline; the noise is its rep-to-rep '
                 'spread',
  'gain_frac': None,
  'recommended': False,
  'conc': {'streams': [1, 2, 4], 'aggregate_tps_best': 608.7}},
 {'config': 'D0-nvfp4-base',
  'pack': 'nvfp4',
  'baseline': True,
  'knobs': {},
  'decode_tps_median': None,
  'decode_tps_max': None,
  'wall_1024_s': None,
  'acc_pct_median': None,
  'identical_across_reps': None,
  'label': 'baseline',
  'label_basis': 'same-window reference config',
  'loaded': False,
  'failed': True,
  'fail_note': 'stopped by the heavy swap guard (only about 6.5 GiB of RAM '
               'was free); not measured',
  'svg_exit': 1,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': 0,
  'vram_peak_mib': 15551,
  'baseline_median_tps': None,
  'noise_frac': None,
  'noise_basis': 'no loaded same-pack baseline',
  'gain_frac': None,
  'recommended': False,
  'conc': None},
 {'config': 'D1-nvfp4-spec6',
  'pack': 'nvfp4',
  'baseline': False,
  'knobs': {'spec': {'value': '6', 'baseline': None}},
  'decode_tps_median': None,
  'decode_tps_max': None,
  'wall_1024_s': None,
  'acc_pct_median': None,
  'identical_across_reps': None,
  'label': 'changes output',
  'label_basis': 'never loaded, so output identity is unmeasured; unknown '
                 'counts as changes output until measured',
  'loaded': False,
  'failed': True,
  'fail_note': 'stopped by the heavy swap guard (only about 6.5 GiB of RAM '
               'was free); not measured',
  'svg_exit': 1,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': None,
  'vram_peak_mib': 15553,
  'baseline_median_tps': None,
  'noise_frac': None,
  'noise_basis': 'no loaded same-pack baseline',
  'gain_frac': None,
  'recommended': False,
  'conc': None},
 {'config': 'D2-nvfp4-spec10',
  'pack': 'nvfp4',
  'baseline': False,
  'knobs': {'spec': {'value': '10', 'baseline': None}},
  'decode_tps_median': 209.9,
  'decode_tps_max': 224.2,
  'wall_1024_s': 4.903,
  'acc_pct_median': 78.0,
  'identical_across_reps': False,
  'label': 'changes output',
  'label_basis': 'memory starved (1.9 to 4.2 GiB of experts read from '
                 'SSD), no same-window baseline finished, so this is not a '
                 'finding and is never recommended',
  'loaded': True,
  'failed': False,
  'fail_note': None,
  'svg_exit': 0,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': 0,
  'vram_peak_mib': 15553,
  'baseline_median_tps': None,
  'noise_frac': None,
  'noise_basis': 'no loaded same-pack baseline',
  'gain_frac': None,
  'recommended': False,
  'conc': None},
 {'config': 'D3-nvfp4-dflash2',
  'pack': 'nvfp4',
  'baseline': False,
  'knobs': {'drafter': {'value': 'dflash2', 'baseline': None}},
  'decode_tps_median': None,
  'decode_tps_max': None,
  'wall_1024_s': None,
  'acc_pct_median': None,
  'identical_across_reps': None,
  'label': 'changes output',
  'label_basis': 'never loaded, so output identity is unmeasured; unknown '
                 'counts as changes output until measured',
  'loaded': False,
  'failed': True,
  'fail_note': 'stopped by the heavy swap guard (only about 6.5 GiB of RAM '
               'was free); not measured',
  'svg_exit': 1,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': None,
  'vram_peak_mib': 15557,
  'baseline_median_tps': None,
  'noise_frac': None,
  'noise_basis': 'no loaded same-pack baseline',
  'gain_frac': None,
  'recommended': False,
  'conc': None},
 {'config': 'D4-nvfp4-mtp',
  'pack': 'nvfp4',
  'baseline': False,
  'knobs': {'drafter': {'value': 'mtp', 'baseline': None}},
  'decode_tps_median': None,
  'decode_tps_max': None,
  'wall_1024_s': None,
  'acc_pct_median': None,
  'identical_across_reps': None,
  'label': 'changes output',
  'label_basis': 'never loaded, so output identity is unmeasured; unknown '
                 'counts as changes output until measured',
  'loaded': False,
  'failed': True,
  'fail_note': 'stopped by the heavy swap guard (only about 6.5 GiB of RAM '
               'was free); not measured',
  'svg_exit': 1,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': None,
  'vram_peak_mib': 15541,
  'baseline_median_tps': None,
  'noise_frac': None,
  'noise_basis': 'no loaded same-pack baseline',
  'gain_frac': None,
  'recommended': False,
  'conc': None},
 {'config': 'D5-nvfp4-nosuffix',
  'pack': 'nvfp4',
  'baseline': False,
  'knobs': {'suffix-draft': {'value': '0', 'baseline': None}},
  'decode_tps_median': 198.25,
  'decode_tps_max': 225.3,
  'wall_1024_s': 5.186,
  'acc_pct_median': 76.5,
  'identical_across_reps': False,
  'label': 'changes output',
  'label_basis': 'memory starved (1.9 to 4.2 GiB of experts read from '
                 'SSD), no same-window baseline finished, so this is not a '
                 'finding and is never recommended',
  'loaded': True,
  'failed': False,
  'fail_note': None,
  'svg_exit': 0,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': 0,
  'vram_peak_mib': 15555,
  'baseline_median_tps': None,
  'noise_frac': None,
  'noise_basis': 'no loaded same-pack baseline',
  'gain_frac': None,
  'recommended': False,
  'conc': None},
 {'config': 'E0-nvfp4-base-b',
  'pack': 'nvfp4',
  'baseline': True,
  'knobs': {},
  'decode_tps_median': None,
  'decode_tps_max': None,
  'wall_1024_s': None,
  'acc_pct_median': None,
  'identical_across_reps': None,
  'label': 'baseline',
  'label_basis': 'same-window reference config',
  'loaded': False,
  'failed': True,
  'fail_note': 'stopped by the heavy swap guard (only about 6.5 GiB of RAM '
               'was free); not measured',
  'svg_exit': 1,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': 0,
  'vram_peak_mib': 15562,
  'baseline_median_tps': None,
  'noise_frac': None,
  'noise_basis': 'no loaded same-pack baseline',
  'gain_frac': None,
  'recommended': False,
  'conc': None},
 {'config': 'E1-nvfp4-base-c',
  'pack': 'nvfp4',
  'baseline': True,
  'knobs': {},
  'decode_tps_median': None,
  'decode_tps_max': None,
  'wall_1024_s': None,
  'acc_pct_median': None,
  'identical_across_reps': None,
  'label': 'baseline',
  'label_basis': 'same-window reference config',
  'loaded': False,
  'failed': True,
  'fail_note': 'stopped by the heavy swap guard (only about 6.5 GiB of RAM '
               'was free); not measured',
  'svg_exit': 1,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': 0,
  'vram_peak_mib': 15556,
  'baseline_median_tps': None,
  'noise_frac': None,
  'noise_basis': 'no loaded same-pack baseline',
  'gain_frac': None,
  'recommended': False,
  'conc': None},
 {'config': 'F1-nvfp4-prefillcpu0',
  'pack': 'nvfp4',
  'baseline': False,
  'knobs': {'prefill-cpu-share': {'value': '0', 'baseline': None}},
  'decode_tps_median': None,
  'decode_tps_max': None,
  'wall_1024_s': None,
  'acc_pct_median': None,
  'identical_across_reps': None,
  'label': 'changes output',
  'label_basis': 'never loaded, so output identity is unmeasured; unknown '
                 'counts as changes output until measured',
  'loaded': False,
  'failed': True,
  'fail_note': 'stopped by the heavy swap guard (only about 6.5 GiB of RAM '
               'was free); not measured',
  'svg_exit': 1,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': 0,
  'vram_peak_mib': 15557,
  'baseline_median_tps': None,
  'noise_frac': None,
  'noise_basis': 'no loaded same-pack baseline',
  'gain_frac': None,
  'recommended': False,
  'conc': None},
 {'config': 'K1-nvfp4-ckpool1024',
  'pack': 'nvfp4',
  'baseline': False,
  'knobs': {'checkpoint-pool-mib': {'value': '1024', 'baseline': None}},
  'decode_tps_median': None,
  'decode_tps_max': None,
  'wall_1024_s': None,
  'acc_pct_median': None,
  'identical_across_reps': None,
  'label': 'changes output',
  'label_basis': 'never loaded, so output identity is unmeasured; unknown '
                 'counts as changes output until measured',
  'loaded': False,
  'failed': True,
  'fail_note': 'stopped by the heavy swap guard (only about 6.5 GiB of RAM '
               'was free); not measured',
  'svg_exit': 1,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': 0,
  'vram_peak_mib': 15552,
  'baseline_median_tps': None,
  'noise_frac': None,
  'noise_basis': 'no loaded same-pack baseline',
  'gain_frac': None,
  'recommended': False,
  'conc': None},
 {'config': 'R1-nvfp4-plerowcache4m',
  'pack': 'nvfp4',
  'baseline': False,
  'knobs': {'ple-row-cache': {'value': '4194304', 'baseline': None}},
  'decode_tps_median': None,
  'decode_tps_max': None,
  'wall_1024_s': None,
  'acc_pct_median': None,
  'identical_across_reps': None,
  'label': 'changes output',
  'label_basis': 'never loaded, so output identity is unmeasured; unknown '
                 'counts as changes output until measured',
  'loaded': False,
  'failed': True,
  'fail_note': 'stopped by the heavy swap guard (only about 6.5 GiB of RAM '
               'was free); not measured',
  'svg_exit': 1,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': 0,
  'vram_peak_mib': 15498,
  'baseline_median_tps': None,
  'noise_frac': None,
  'noise_basis': 'no loaded same-pack baseline',
  'gain_frac': None,
  'recommended': False,
  'conc': None},
 {'config': 'S1-nvfp4-suffix15',
  'pack': 'nvfp4',
  'baseline': False,
  'knobs': {'suffix-draft': {'value': '15', 'baseline': None}},
  'decode_tps_median': None,
  'decode_tps_max': None,
  'wall_1024_s': None,
  'acc_pct_median': None,
  'identical_across_reps': None,
  'label': 'changes output',
  'label_basis': 'never loaded, so output identity is unmeasured; unknown '
                 'counts as changes output until measured',
  'loaded': False,
  'failed': True,
  'fail_note': 'stopped by the heavy swap guard (only about 6.5 GiB of RAM '
               'was free); not measured',
  'svg_exit': 1,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': None,
  'vram_peak_mib': 15553,
  'baseline_median_tps': None,
  'noise_frac': None,
  'noise_basis': 'no loaded same-pack baseline',
  'gain_frac': None,
  'recommended': False,
  'conc': None},
 {'config': 'S2-nvfp4-spec16',
  'pack': 'nvfp4',
  'baseline': False,
  'knobs': {'spec': {'value': '16', 'baseline': None}},
  'decode_tps_median': None,
  'decode_tps_max': None,
  'wall_1024_s': None,
  'acc_pct_median': None,
  'identical_across_reps': None,
  'label': 'changes output',
  'label_basis': 'never loaded, so output identity is unmeasured; unknown '
                 'counts as changes output until measured',
  'loaded': False,
  'failed': True,
  'fail_note': 'stopped by the heavy swap guard (only about 6.5 GiB of RAM '
               'was free); not measured',
  'svg_exit': 1,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': 0,
  'vram_peak_mib': 15553,
  'baseline_median_tps': None,
  'noise_frac': None,
  'noise_basis': 'no loaded same-pack baseline',
  'gain_frac': None,
  'recommended': False,
  'conc': None},
 {'config': 'T0-stq275-spec12',
  'pack': 'stq',
  'baseline': False,
  'knobs': {},
  'decode_tps_median': 327.85,
  'decode_tps_max': 328.2,
  'wall_1024_s': 3.1405,
  'acc_pct_median': 84.0,
  'identical_across_reps': True,
  'label': 'lossless',
  'label_basis': 'verified identical output tokens/md5 versus the '
                 'same-window baseline in a paired run',
  'loaded': True,
  'failed': False,
  'fail_note': None,
  'svg_exit': 0,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': 0,
  'vram_peak_mib': 14950,
  'baseline_median_tps': 328.25,
  'noise_frac': 0.0551,
  'noise_basis': 'a single same-pack baseline; the noise is its rep-to-rep '
                 'spread',
  'gain_frac': -0.0012,
  'recommended': False,
  'conc': None},
 {'config': 'T1-stq275-dflash2',
  'pack': 'stq',
  'baseline': False,
  'knobs': {'drafter': {'value': 'dflash2', 'baseline': None}},
  'decode_tps_median': 328.15,
  'decode_tps_max': 328.5,
  'wall_1024_s': 3.1385,
  'acc_pct_median': 84.0,
  'identical_across_reps': True,
  'label': 'lossless',
  'label_basis': 'verified identical output tokens/md5 versus the '
                 'same-window baseline in a paired run',
  'loaded': True,
  'failed': False,
  'fail_note': None,
  'svg_exit': 0,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': 0,
  'vram_peak_mib': 14950,
  'baseline_median_tps': 328.25,
  'noise_frac': 0.0551,
  'noise_basis': 'a single same-pack baseline; the noise is its rep-to-rep '
                 'spread',
  'gain_frac': -0.0003,
  'recommended': False,
  'conc': None},
 {'config': 'T2-stq275-kvq40',
  'pack': 'stq',
  'baseline': False,
  'knobs': {'kv': {'value': 'q4_0', 'baseline': 'int8'}},
  'decode_tps_median': 312.2,
  'decode_tps_max': 312.4,
  'wall_1024_s': 3.298,
  'acc_pct_median': 81.0,
  'identical_across_reps': True,
  'label': 'changes output',
  'label_basis': '4 bit KV cache; output differed from the same-window '
                 'baseline',
  'loaded': True,
  'failed': False,
  'fail_note': None,
  'svg_exit': 0,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': 0,
  'vram_peak_mib': 14932,
  'baseline_median_tps': 328.25,
  'noise_frac': 0.0551,
  'noise_basis': 'a single same-pack baseline; the noise is its rep-to-rep '
                 'spread',
  'gain_frac': -0.0489,
  'recommended': False,
  'conc': None},
 {'config': 'T3-stq275-vres0',
  'pack': 'stq',
  'baseline': False,
  'knobs': {'vram-reserve-mib': {'value': '0', 'baseline': '256'}},
  'decode_tps_median': 326.65,
  'decode_tps_max': 328.6,
  'wall_1024_s': 3.1525,
  'acc_pct_median': 84.0,
  'identical_across_reps': True,
  'label': 'lossless',
  'label_basis': 'verified identical output tokens/md5 versus the '
                 'same-window baseline in a paired run',
  'loaded': True,
  'failed': False,
  'fail_note': None,
  'svg_exit': 0,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': 0,
  'vram_peak_mib': 14950,
  'baseline_median_tps': 328.25,
  'noise_frac': 0.0551,
  'noise_basis': 'a single same-pack baseline; the noise is its rep-to-rep '
                 'spread',
  'gain_frac': -0.0049,
  'recommended': False,
  'conc': None},
 {'config': 'T4-stq275-routeprior',
  'pack': 'stq',
  'baseline': False,
  'knobs': {'route-prior': {'value': '0.5', 'baseline': None}},
  'decode_tps_median': 329.25,
  'decode_tps_max': 329.6,
  'wall_1024_s': 3.1275,
  'acc_pct_median': 84.0,
  'identical_across_reps': True,
  'label': 'changes output',
  'label_basis': '--route-prior changes which experts are chosen by '
                 'design; identical text on this one prompt does not make '
                 'it lossless',
  'loaded': True,
  'failed': False,
  'fail_note': None,
  'svg_exit': 0,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': 0,
  'vram_peak_mib': 14950,
  'baseline_median_tps': 328.25,
  'noise_frac': 0.0551,
  'noise_basis': 'a single same-pack baseline; the noise is its rep-to-rep '
                 'spread',
  'gain_frac': 0.003,
  'recommended': False,
  'conc': None},
 {'config': 'U0-stq275-spec12-base-b',
  'pack': 'stq',
  'baseline': True,
  'knobs': {},
  'decode_tps_median': 328.25,
  'decode_tps_max': 328.8,
  'wall_1024_s': 3.137,
  'acc_pct_median': 84.0,
  'identical_across_reps': True,
  'label': 'baseline',
  'label_basis': 'same-window reference config',
  'loaded': True,
  'failed': False,
  'fail_note': None,
  'svg_exit': 0,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': 0,
  'vram_peak_mib': 14896,
  'baseline_median_tps': 328.25,
  'noise_frac': 0.0551,
  'noise_basis': 'a single same-pack baseline; the noise is its rep-to-rep '
                 'spread',
  'gain_frac': None,
  'recommended': False,
  'conc': None},
 {'config': 'U1-stq275-adapt-2-256-070',
  'pack': 'stq',
  'baseline': False,
  'knobs': {'adapt-decay': {'value': '0.70', 'baseline': None},
            'adapt-every': {'value': '2', 'baseline': None},
            'adapt-swaps': {'value': '256', 'baseline': None}},
  'decode_tps_median': 328.2,
  'decode_tps_max': 328.4,
  'wall_1024_s': 3.1375,
  'acc_pct_median': 84.0,
  'identical_across_reps': True,
  'label': 'lossless',
  'label_basis': 'verified identical output tokens/md5 versus the '
                 'same-window baseline in a paired run',
  'loaded': True,
  'failed': False,
  'fail_note': None,
  'svg_exit': 0,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': 0,
  'vram_peak_mib': 14898,
  'baseline_median_tps': 328.25,
  'noise_frac': 0.0551,
  'noise_basis': 'a single same-pack baseline; the noise is its rep-to-rep '
                 'spread',
  'gain_frac': -0.0002,
  'recommended': False,
  'conc': None},
 {'config': 'U2-stq275-suffix15',
  'pack': 'stq',
  'baseline': False,
  'knobs': {'suffix-draft': {'value': '15', 'baseline': None}},
  'decode_tps_median': 327.05,
  'decode_tps_max': 328.3,
  'wall_1024_s': 3.1485,
  'acc_pct_median': 84.0,
  'identical_across_reps': True,
  'label': 'lossless',
  'label_basis': 'verified identical output tokens/md5 versus the '
                 'same-window baseline in a paired run',
  'loaded': True,
  'failed': False,
  'fail_note': None,
  'svg_exit': 0,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': 0,
  'vram_peak_mib': 14896,
  'baseline_median_tps': 328.25,
  'noise_frac': 0.0551,
  'noise_basis': 'a single same-pack baseline; the noise is its rep-to-rep '
                 'spread',
  'gain_frac': -0.0037,
  'recommended': False,
  'conc': None},
 {'config': 'U3-stq275-spec16',
  'pack': 'stq',
  'baseline': False,
  'knobs': {'spec': {'value': '16', 'baseline': '12'}},
  'decode_tps_median': 328.05,
  'decode_tps_max': 328.4,
  'wall_1024_s': 3.139,
  'acc_pct_median': 84.0,
  'identical_across_reps': True,
  'label': 'lossless',
  'label_basis': 'verified identical output tokens/md5 versus the '
                 'same-window baseline in a paired run',
  'loaded': True,
  'failed': False,
  'fail_note': None,
  'svg_exit': 0,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': 0,
  'vram_peak_mib': 14902,
  'baseline_median_tps': 328.25,
  'noise_frac': 0.0551,
  'noise_basis': 'a single same-pack baseline; the noise is its rep-to-rep '
                 'spread',
  'gain_frac': -0.0006,
  'recommended': False,
  'conc': None},
 {'config': 'V1-nvfp4-vres0',
  'pack': 'nvfp4',
  'baseline': False,
  'knobs': {'vram-reserve-mib': {'value': '0', 'baseline': '256'}},
  'decode_tps_median': None,
  'decode_tps_max': None,
  'wall_1024_s': None,
  'acc_pct_median': None,
  'identical_across_reps': None,
  'label': 'changes output',
  'label_basis': 'never loaded, so output identity is unmeasured; unknown '
                 'counts as changes output until measured',
  'loaded': False,
  'failed': True,
  'fail_note': 'stopped by the heavy swap guard (only about 6.5 GiB of RAM '
               'was free); not measured',
  'svg_exit': 1,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': None,
  'vram_peak_mib': 15681,
  'baseline_median_tps': None,
  'noise_frac': None,
  'noise_basis': 'no loaded same-pack baseline',
  'gain_frac': None,
  'recommended': False,
  'conc': None},
 {'config': 'V2-nvfp4-kvq40',
  'pack': 'nvfp4',
  'baseline': False,
  'knobs': {'kv': {'value': 'q4_0', 'baseline': 'int8'}},
  'decode_tps_median': None,
  'decode_tps_max': None,
  'wall_1024_s': None,
  'acc_pct_median': None,
  'identical_across_reps': None,
  'label': 'changes output',
  'label_basis': 'never loaded, so output identity is unmeasured; unknown '
                 'counts as changes output until measured',
  'loaded': False,
  'failed': True,
  'fail_note': 'stopped by the heavy swap guard (only about 6.5 GiB of RAM '
               'was free); not measured',
  'svg_exit': 1,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': None,
  'vram_peak_mib': 15629,
  'baseline_median_tps': None,
  'noise_frac': None,
  'noise_basis': 'no loaded same-pack baseline',
  'gain_frac': None,
  'recommended': False,
  'conc': None},
 {'config': 'V3-nvfp4-kvk8v4',
  'pack': 'nvfp4',
  'baseline': False,
  'knobs': {'kv': {'value': 'k8v4', 'baseline': 'int8'}},
  'decode_tps_median': None,
  'decode_tps_max': None,
  'wall_1024_s': None,
  'acc_pct_median': None,
  'identical_across_reps': None,
  'label': 'changes output',
  'label_basis': 'never loaded, so output identity is unmeasured; unknown '
                 'counts as changes output until measured',
  'loaded': False,
  'failed': True,
  'fail_note': 'stopped by the heavy swap guard (only about 6.5 GiB of RAM '
               'was free); not measured',
  'svg_exit': 1,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': 0,
  'vram_peak_mib': 15593,
  'baseline_median_tps': None,
  'noise_frac': None,
  'noise_basis': 'no loaded same-pack baseline',
  'gain_frac': None,
  'recommended': False,
  'conc': None},
 {'config': 'V4-nvfp4-swaps192',
  'pack': 'nvfp4',
  'baseline': False,
  'knobs': {'adapt-swaps': {'value': '192', 'baseline': None}},
  'decode_tps_median': None,
  'decode_tps_max': None,
  'wall_1024_s': None,
  'acc_pct_median': None,
  'identical_across_reps': None,
  'label': 'changes output',
  'label_basis': 'never loaded, so output identity is unmeasured; unknown '
                 'counts as changes output until measured',
  'loaded': False,
  'failed': True,
  'fail_note': 'stopped by the heavy swap guard (only about 6.5 GiB of RAM '
               'was free); not measured',
  'svg_exit': 1,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': 0,
  'vram_peak_mib': 15553,
  'baseline_median_tps': None,
  'noise_frac': None,
  'noise_basis': 'no loaded same-pack baseline',
  'gain_frac': None,
  'recommended': False,
  'conc': None},
 {'config': 'V5-nvfp4-routeprior',
  'pack': 'nvfp4',
  'baseline': False,
  'knobs': {'route-prior': {'value': '0.5', 'baseline': None}},
  'decode_tps_median': None,
  'decode_tps_max': None,
  'wall_1024_s': None,
  'acc_pct_median': None,
  'identical_across_reps': None,
  'label': 'changes output',
  'label_basis': 'never loaded, so output identity is unmeasured; unknown '
                 'counts as changes output until measured',
  'loaded': False,
  'failed': True,
  'fail_note': 'stopped by the heavy swap guard (only about 6.5 GiB of RAM '
               'was free); not measured',
  'svg_exit': 1,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': None,
  'vram_peak_mib': 15571,
  'baseline_median_tps': None,
  'noise_frac': None,
  'noise_basis': 'no loaded same-pack baseline',
  'gain_frac': None,
  'recommended': False,
  'conc': None},
 {'config': 'V6-nvfp4-tailskip',
  'pack': 'nvfp4',
  'baseline': False,
  'knobs': {'route-tail-skip': {'value': 'on', 'baseline': None}},
  'decode_tps_median': None,
  'decode_tps_max': None,
  'wall_1024_s': None,
  'acc_pct_median': None,
  'identical_across_reps': None,
  'label': 'changes output',
  'label_basis': 'never loaded, so output identity is unmeasured; unknown '
                 'counts as changes output until measured',
  'loaded': False,
  'failed': True,
  'fail_note': 'stopped by the heavy swap guard (only about 6.5 GiB of RAM '
               'was free); not measured',
  'svg_exit': 1,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': None,
  'vram_peak_mib': 15552,
  'baseline_median_tps': None,
  'noise_frac': None,
  'noise_basis': 'no loaded same-pack baseline',
  'gain_frac': None,
  'recommended': False,
  'conc': None},
 {'config': 'W1-nvfp4-poolworkers6',
  'pack': 'nvfp4',
  'baseline': False,
  'knobs': {'pool-workers': {'value': '6', 'baseline': None}},
  'decode_tps_median': None,
  'decode_tps_max': None,
  'wall_1024_s': None,
  'acc_pct_median': None,
  'identical_across_reps': None,
  'label': 'changes output',
  'label_basis': 'never loaded, so output identity is unmeasured; unknown '
                 'counts as changes output until measured',
  'loaded': False,
  'failed': True,
  'fail_note': 'stopped by the heavy swap guard (only about 6.5 GiB of RAM '
               'was free); not measured',
  'svg_exit': 1,
  'conc_exit': None,
  'clamped': [],
  'oom_kills': None,
  'vram_peak_mib': 15554,
  'baseline_median_tps': None,
  'noise_frac': None,
  'noise_basis': 'no loaded same-pack baseline',
  'gain_frac': None,
  'recommended': False,
  'conc': None}]

for _finding_row in BASALT_KNOB_SWEEP_ROWS:
    if _finding_row.get("label") == "baseline":
        _finding_row["label"] = "advice only"


def near_optimal_verdict(stock_tps, tuned_tps, tolerance=0.05):
    """Say whether tuning is even worth it, from two measured numbers.

    stock_tps: the stock engine auto-fit decode tok/s. tuned_tps: the
    tuned plan's decode tok/s. When the tuned plan is within tolerance
    (default 5 percent) of stock, the verdict is "already near optimal":
    the honest advice is to leave the settings alone. Numbers must be
    measured; Saint never invents them.
    """
    for name, value in (("stock_tps", stock_tps), ("tuned_tps", tuned_tps)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or value <= 0:
            raise ValueError("%s must be a positive measured number, got "
                             "%r" % (name, value))
    ratio = tuned_tps / stock_tps
    near = ratio <= 1.0 + tolerance
    return {
        "near_optimal": near,
        "ratio": round(ratio, 3),
        "verdict": "already near optimal" if near else "tuning may help",
        "explanation": (
            "the tuned plan reached %.1f tok/s versus %.1f tok/s for "
            "stock auto-fit, so there is nothing worth changing"
            % (tuned_tps, stock_tps) if near else
            "the tuned plan reached %.1f tok/s versus %.1f tok/s for "
            "stock auto-fit, so tuning may be worth it"
            % (tuned_tps, stock_tps)),
    }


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


UPDATE2_NODRAFT_ROW = {
    "id": "update2-nodraft",
    "title": "Update 2 lossless no-draft crossover cache (P14)",
    "decode_tps": 39.74,
    "long_prefill_tps": 469.6,
    "changes_output": False,
    "label": "lossless",
    "source": "bench/graph-update2-20261211-p14/update2-control-nodraft/summary.json",
}

DISK_SNAPSHOT_TTFT_ROW = {
    "id": "disk-snapshot-ttft",
    "title": "Disk snapshot repeat long prompt (stock b12977)",
    "cold_ttft_ms": 15701.1,
    "restored_ttft_ms": 144.8,
    "cold_speedup_x": 108.5,
    "u1_warm_speedup_x": 50.0,
    "changes_output": False,
    "label": "lossless",
    "source": "bench/speedup-p20-20261211/snapshot/result.json",
}

STACK_NO_COMBINED_SPEEDUP = (
    "No combined multiplier: these rows measure separate pieces (and some "
    "different prompt types). They are never multiplied into one stacked "
    "speedup, so Update 2 as a whole is not claimed to be 3x, 10x or 50x "
    "faster than Update 1."
)


BOUNDED_OPEN_EVIDENCE = [
    {
        "id": "22-23-24-spec-identity",
        "items": "22, 23, 24",
        "title": "Saint-spec identity (bounded, not accepted)",
        "status": "not accepted yet",
        "evidence": (
            "Saint matched stock speculative output for all 256 tokens on "
            "code, prose, and long at K=3 and K=7 when both used the same "
            "draft width. K greater than 0 still differs from no-draft "
            "output, and stock llama.cpp does that too. No speedup is "
            "claimed."
        ),
        "not_claimed": "not a completed general identity claim; not a speedup claim",
        "source": "docs/notes/SPEC7-20261215-2051.md",
    },
    {
        "id": "33-looped-storage-ab",
        "items": "33",
        "title": "Looped-model storage A/B (bounded, not accepted)",
        "status": "not accepted yet",
        "evidence": (
            "The clean four-pair run matched output on all six prompts, but "
            "the speed result was inconclusive."
        ),
        "not_claimed": "not a speed win",
        "source": "docs/notes/AB33-20261215-2033.md",
    },
    {
        "id": "35-buckwell-adapter",
        "items": "35",
        "title": "Adapter for fawn's engine (bounded smoke test, not accepted)",
        "status": "not accepted yet",
        "evidence": (
            "The adapter ran live and generated token IDs 4 5 6 from "
            "1 2 3. That is a bounded smoke test, not a speed or identity "
            "claim."
        ),
        "not_claimed": "not a speed claim; not an identity claim",
        "source": "docs/notes/BUCKWELL-LIVE-20261215-2024.md",
    },
    {
        "id": "roadmap-bounded-gaps",
        "items": "roadmap",
        "title": "Roadmap bounded status (not accepted as complete)",
        "status": "not accepted yet",
        "evidence": (
            "Opt-in GPU unlock is built with yes or no per GPU and per "
            "component. Weight audit is report only. Opt-in weight-tune "
            "writes a new file only after exact y and leaves the source "
            "GGUF unchanged. Disk snapshots cover llama-server slot files, "
            "and restore-proof compares original and restored token IDs. "
            "The bandwidth-pool command is an advice planner. The "
            "bandwidth-runtime command runs an in-process two-scheme "
            "self-check and claims no speedup. The ternary-kernel command "
            "runs a packed ternary self-check and is not a llama.cpp "
            "integration."
        ),
        "not_claimed": "not a speedup claim; not a llama.cpp ternary integration; not engine runtime pooling",
        "source": "docs/notes/ROADMAP-GAP-20261215-2239.md",
    },
]


def _basalt_by_id(row_id):
    for row in BASALT_ROWS:
        if row["id"] == row_id:
            return row
    raise ValueError("no Basalt row with id " + repr(row_id))


def _sweep_by_config(config):
    for row in BASALT_KNOB_SWEEP_ROWS:
        if row["config"] == config:
            return row
    raise ValueError("no sweep row with config " + repr(config))


def _optional_sweep_by_config(config):
    for row in BASALT_KNOB_SWEEP_ROWS:
        if row["config"] == config:
            return row
    return None


def _tps_stack_row(row_id, piece, title, metric, value, u1_value, u1_metric,
                   changes_output, source, reference=False, approx=None,
                   extra_vs=None, note=None):
    ratio = round(value / u1_value, 2) if u1_value else None
    if reference:
        comparison = "Update 1 reference"
    elif ratio is not None:
        comparison = "%.2fx vs Update 1 %s" % (ratio, u1_metric)
        if approx:
            comparison += " (about %s)" % approx
        if extra_vs:
            comparison += "; " + extra_vs
    else:
        comparison = "not compared: units differ or no Update 1 measurement"
    return {
        "id": row_id,
        "piece": piece,
        "title": title,
        "metric": metric,
        "value": value,
        "unit": "tok/s",
        "measured": "%s tok/s" % value,
        "u1_value": u1_value,
        "u1_unit": "tok/s" if u1_value is not None else None,
        "ratio": ratio,
        "u1_comparison": comparison,
        "changes_output": bool(changes_output),
        "label": CHANGES_OUTPUT if changes_output else "lossless",
        "note": note,
        "source": source,
    }


def build_stack_rows():
    """Recorded Update 2 speed pieces as separate results, never multiplied.

    Each row names the measured piece, its units, the Update 1 comparison
    only where the units match, and whether output changes versus Update 1.
    """
    u1 = _row_by_id("update1")
    u1_decode = u1["decode_tps"]
    u1_prefill = u1["long_prefill_tps"]
    nodraft = UPDATE2_NODRAFT_ROW
    ik = _row_by_id("update2-ik-q4km")
    nvfp4 = _basalt_by_id("qwen4-35b-a3b-nvfp4-samewindow")
    stq = _basalt_by_id("qwen4-35b-a3b-stq-2.75")
    stq_spec = _basalt_by_id("qwen4-35b-a3b-stq-2.75-spec12")
    stq_dec = _optional_sweep_by_config("U1-stq275-adapt-2-256-070")
    conc = _optional_sweep_by_config("C2-stq275-maxrun4")
    snap = DISK_SNAPSHOT_TTFT_ROW

    rows = [
        _tps_stack_row(
            "u1-decode", "decode", "Update 1 (crossover + 3 GiB cache)",
            "decode_tps", u1_decode, u1_decode, "decode", False,
            u1["source"], reference=True),
        _tps_stack_row(
            "u1-long-prefill", "long prefill",
            "Update 1 (crossover + 3 GiB cache)", "long_prefill_tps",
            u1_prefill, u1_prefill, "long prefill", False, u1["source"],
            reference=True),
        _tps_stack_row(
            "u2-nodraft-decode", "decode",
            "Update 2 no-draft crossover cache (P14)", "decode_tps",
            nodraft["decode_tps"], u1_decode, "decode", False,
            nodraft["source"], extra_vs="about flat"),
        _tps_stack_row(
            "u2-nodraft-long-prefill", "long prefill",
            "Update 2 no-draft crossover cache (P14)",
            "long_prefill_tps", nodraft["long_prefill_tps"], u1_prefill,
            "long prefill", False, nodraft["source"], extra_vs="about flat"),
        _tps_stack_row(
            "ik-q4km-decode", "decode", "ik_llama.cpp Q4_K_M -ncmoe 14, KV q8_0",
            "decode_tps", ik["decode_tps"], u1_decode, "decode", True,
            ik["source"], extra_vs="+66.6%"),
        _tps_stack_row(
            "ik-q4km-long-prefill", "long prefill",
            "ik_llama.cpp Q4_K_M -ncmoe 14, KV q8_0",
            "long_prefill_tps", ik["long_prefill_tps"], u1_prefill,
            "long prefill", True, ik["source"]),
        _tps_stack_row(
            "basalt-nvfp4-long-prefill", "long prefill",
            "Basalt NVFP4 pack (14 GiB cap)", "long_prefill_tps",
            nvfp4["long_prefill_tps"], u1_prefill, "long prefill", True,
            nvfp4["source"], approx="3.8x"),
        _tps_stack_row(
            "basalt-stq-structured", "structured",
            "Basalt STQ 2.75-bit (structured)", "structured_tps",
            stq["bench_struct_tps"], u1_decode, "decode", True,
            stq["source"], approx="10.5x",
            note=("structured-output decode prompt compared with Update 1 "
                  "graph-v1 median decode; the prompt mix differs")),
    ]
    if stq_dec is not None and stq_dec.get("decode_tps_median") is not None:
        rows.append(_tps_stack_row(
            "basalt-stq-decode", "decode",
            "Basalt STQ 2.75-bit decode (P32 U1)", "decode_tps",
            stq_dec["decode_tps_median"], u1_decode, "decode", True,
            BASALT_KNOB_SWEEP_SOURCE, approx="8.6x"))
    rows.append(_tps_stack_row(
        "basalt-stq-svgjs-spec12", "SVG+JS",
        "Basalt STQ 2.75-bit + --spec 12", "svgjs_tps",
        stq_spec["svgjs_tps"], u1_decode, "decode", True,
        stq_spec["source"], approx="8.6x",
        note=("SVG+JS prompt compared with Update 1 graph-v1 median "
              "decode; Update 1 has no SVG+JS row")))
    if (conc is not None and conc.get("conc")
            and conc["conc"].get("aggregate_tps_best") is not None):
        rows.append({
            "id": "basalt-stq-concurrent-4",
            "piece": "concurrent aggregate",
            "title": "Basalt STQ 2.75-bit, 4 requests",
            "metric": "concurrent_aggregate_tps",
            "value": conc["conc"]["aggregate_tps_best"],
            "unit": "tok/s",
            "measured": "608.7 tok/s total (155 tok/s one chat)",
            "u1_value": None,
            "u1_unit": None,
            "ratio": None,
            "u1_comparison": "not compared: Update 1 ran one request at a time",
            "changes_output": True,
            "label": CHANGES_OUTPUT,
            "note": ("aggregate of 4 chats, not one chat; single chat was "
                     "155 tok/s; output identity unchecked, which counts as "
                     "changes output"),
            "source": BASALT_KNOB_SWEEP_SOURCE,
        })
    rows.append({
        "id": snap["id"],
        "piece": "time to first token",
        "title": "Disk snapshot repeat long prompt",
        "metric": "ttft_ms",
        "value": snap["restored_ttft_ms"],
        "unit": "ms",
        "measured": "%.1f ms restored (%.1f ms cold)"
                    % (snap["restored_ttft_ms"], snap["cold_ttft_ms"]),
        "u1_value": None,
        "u1_unit": "ms",
        "ratio": None,
        "u1_comparison": "about 50x start vs Update 1 warm; 108x vs cold",
        "changes_output": False,
        "label": "lossless",
        "note": ("start time for a repeated long prompt, not generation "
                 "speed; greedy tokens after restore matched in P20"),
        "source": snap["source"],
    })
    return rows


def _stack_os_lines(os_sensor):
    from saint_observer import oslayer
    sensor = os_sensor if isinstance(os_sensor, dict) else {
        "os": "unknown", "features": {}}
    os_name = sensor.get("os", "unknown")
    lines = ["OS notes for this stack view:"]
    lines.append("  " + oslayer.detected_os_phrase(sensor))
    lines.append(
        "  Linux: every row above was measured on Laplace, one Linux machine "
        "with an RTX 5060 Ti running Qwen4-35B-A3B, using CUDA builds of stock "
        "llama.cpp, the crossover build, ik_llama.cpp and Basalt under systemd "
        "memory scopes; disk snapshots used the llama-server slot API.")
    lines.append(
        "  Windows: CUDA builds of llama.cpp and Basalt can run on NVIDIA "
        "Blackwell on Windows, but Windows has no systemd memory scopes or "
        "Linux direct I/O, so memory-cap and cold-expert behavior differ. "
        "No speed in this stack view was measured on a real Windows machine.")
    lines.append(
        "  macOS: Basalt and CUDA do not run on Apple Silicon; a Mac would use "
        "llama.cpp Metal or MLX with unified memory, a different performance "
        "profile. No speed in this stack view was measured on a real macOS "
        "machine.")
    if os_name == "unknown":
        lines.append("  No row in this stack view is recommended here.")
    else:
        lines.append(
            "  Windows and macOS support was checked on simulated sensors "
            "only, never on a real Windows or macOS machine.")
    return lines


def render_bounded_evidence_text(os_sensor=None):
    """Render bounded open evidence without claiming acceptance or wins."""
    lines = [
        "Update 2 bounded evidence (not accepted yet)",
        ("These entries report bounded evidence only. No item is marked "
         "accepted, no general identity is claimed, no speed win is "
         "claimed, and no tuned weights are claimed."),
        "",
    ]
    for row in BOUNDED_OPEN_EVIDENCE:
        lines.append("%s: %s (%s)" % (row["items"], row["title"], row["status"]))
        lines.append("  evidence: %s" % row["evidence"])
        lines.append("  not claimed: %s" % row["not_claimed"])
        lines.append("  source: %s" % row["source"])
        lines.append("")
    if os_sensor is not None:
        from saint_observer import oslayer
        lines.append("OS notes:")
        lines.extend(oslayer.engine_notes(os_sensor, FINDINGS_OS_FEATURES))
    return "\n".join(lines).rstrip()


def render_stack_text(os_sensor=None):
    """Render the measured Update 2 pieces as a stack of separate results."""
    widths = (20, 42, 36, 50, 15)
    headers = ("piece", "configuration", "measured", "vs Update 1", "output")
    lines = [
        "Update 2 measured stack view (Laplace RTX 5060 Ti, Qwen4-35B-A3B)",
        STACK_NO_COMBINED_SPEEDUP,
        "",
        " ".join(h.ljust(w) for h, w in zip(headers, widths)),
        " ".join("-" * w for w in widths),
    ]
    for row in build_stack_rows():
        cells = (row["piece"], row["title"], row["measured"],
                 row["u1_comparison"], row["label"])
        lines.append(" ".join(str(c).ljust(w) for c, w in zip(cells, widths)).rstrip())
        if row.get("note"):
            lines.append("  note: " + row["note"])
    lines.append("")
    lines.extend(_stack_os_lines(os_sensor))
    return "\n".join(lines)


def _lay_block(lay_lines):
    if not lay_lines:
        return []
    return ["  " + line for line in lay_lines]


def render_text(os_sensor=None):
    """Plain text summary of the Update 2 findings, for humans.

    os_sensor: an oslayer.detect() dict, or None to skip the OS notes. When
    given, the text ends with per-feature notes on how Linux, Windows and
    macOS differ and why a feature may not work or may only warn."""
    lines = render_stack_text(os_sensor=os_sensor).splitlines()
    lines.append("")
    lines.append(render_bounded_evidence_text(os_sensor=None))
    lines.append("")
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

    lines.append("Measured hardware bandwidths (verified)")
    for row in LAPLACE_MEASURED_HARDWARE:
        lines.append("  %s: measured %.1f GB/s (spec sheet %.2f GB/s), "
                     "verified, source %s"
                     % (row["label"], row["measured_gbs"],
                        row["spec_sheet_gbs"], row["source"]))
    lines.append("  in plain terms:")
    lines.extend(_lay_block(hints.lay_lines("hint:measured_bandwidth")))
    lines.append("")

    lines.append("Basalt packs for Qwen4-35B-A3B (verified, changes output)")
    for row in BASALT_ROWS:
        line = "  %s: SVG+JS %s tok/s" % (row["title"], row["svgjs_tps"])
        extras = []
        if row.get("svgjs_best_tps") is not None:
            extras.append("best %s" % row["svgjs_best_tps"])
        if row.get("std_decode_tps") is not None:
            extras.append("std decode %s" % row["std_decode_tps"])
        if row.get("long_prefill_tps") is not None:
            extras.append("long prefill %s" % row["long_prefill_tps"])
        if row.get("community_decode_tps") is not None:
            extras.append("community decode %s" % row["community_decode_tps"])
        bench = (row.get("bench_conv_tps"), row.get("bench_struct_tps"),
                 row.get("bench_prose_tps"))
        if all(v is not None for v in bench):
            extras.append("bench conv %s / struct %s / prose %s" % bench)
        if row.get("cap_gib") is not None:
            extras.append("%s GiB cap" % row["cap_gib"])
        if row.get("cgroup_peak_gib") is not None:
            extras.append("cgroup peak %s GiB" % row["cgroup_peak_gib"])
        if row.get("oom_kills") is not None:
            extras.append("%s OOM kills" % row["oom_kills"])
        if row.get("tta_median_s") is not None:
            extras.append("time to answer %s s median (%s runs)"
                          % (row["tta_median_s"], row.get("tta_runs")))
        if extras:
            line += ", " + ", ".join(extras)
        if row.get("top1_pct") is not None:
            line += ", top-1 %.1f%%" % row["top1_pct"]
        line += ", changes output"
        lines.append(line)
        lines.append("    %s; source %s" % (row["verified"], row["source"]))
        if row.get("note"):
            lines.append("    note: %s" % row["note"])
    lines.append("  quality tradeoff: " + BASALT_QUALITY_NOTE)
    lines.append("  memory ceiling: " + BASALT_MAX_CAP_NOTE)
    lines.append("  in plain terms:")
    lines.extend(_lay_block(hints.lay_lines("hint:basalt_packs")))
    lines.append("")

    if BASALT_KNOB_SWEEP_ROWS:
        from saint_observer import basalt_sweep
        lines.extend(basalt_sweep.render_rows(BASALT_KNOB_SWEEP_ROWS,
                                              title=BASALT_KNOB_SWEEP_TITLE))
        lines.append("    source %s" % BASALT_KNOB_SWEEP_SOURCE)
        lines.append("")

    lines.append("Auto-fit for oversized models (verified)")
    a = INKLING_AUTOFIT_ROW
    lines.append("  %s" % a["title"])
    lines.append("    before: %s" % a["before"])
    lines.append("    after: %s" % a["after"])
    for r in a["rows"]:
        line = "    %s: decode %s tok/s" % (r["config"], r["decode_tps"])
        bits = []
        if r.get("vram_peak_mib") is not None:
            bits.append("VRAM peak %s MiB" % r["vram_peak_mib"])
        if r.get("ram_peak_gib") is not None:
            bits.append("RAM peak %s GiB" % r["ram_peak_gib"])
        if bits:
            line += " (" + ", ".join(bits) + ")"
        if r.get("note"):
            line += "; " + r["note"]
        lines.append(line)
    lines.append("    lesson: %s" % a["lesson"])
    lines.append("    %s; %s" % (a["verified"], a["source"]))
    lines.append("    " + a["changes_output_note"])
    lines.append("  in plain terms:")
    lines.extend(_lay_block(hints.lay_lines("hint:autofit")))
    lines.append("")

    lines.append("Same-family draft (verified)")
    d = QWEN3_DRAFT_ROW
    lines.append("  %s: %.1f tok/s versus %.1f stock (%.2fx), %s"
                 % (d["title"], d["draft_tps"], d["stock_tps"],
                    d["speedup_x"], d["output"]))
    lines.append("    source %s" % d["source"])
    lines.append("  in plain terms:")
    lines.extend(_lay_block(hints.lay_lines("hint:qwen3_draft")))
    lines.append("")

    lines.append("Already near optimal (verified)")
    for row in NEAR_OPTIMAL_ROWS:
        lines.append("  %s: stock auto-fit %.1f tok/s, Saint tuned %.1f "
                     "tok/s (%.2fx) -> %s"
                     % (row["title"], row["stock_autofit_tps"],
                        row["saint_tuned_tps"], row["ratio"],
                        row["verdict"]))
        lines.append("    source %s" % row["source"])
    lines.append("  in plain terms:")
    lines.extend(_lay_block(hints.lay_lines("hint:near_optimal")))
    lines.append("")

    lines.append("--moe-cache-mib warning (verified negative)")
    m = MOE_CACHE_MIB_ROWS
    for row in m["rows"]:
        lines.append("  %s: %.1f tok/s stock, %.1f best with the flag"
                     % (row["engine"], row["stock_tps"],
                        row["best_with_flag_tps"]))
    lines.append("  cache hit rate %.0f%%, about %.1f GiB of PCIe "
                 "uploads per run; %s"
                 % (m["cache_hit_pct"], m["pcie_uploads_gib"],
                    m["verdict"]))
    lines.append("    source %s" % m["source"])
    lines.append("  in plain terms:")
    lines.extend(_lay_block(hints.lay_lines("hint:moe_cache_mib_warn")))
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

    if os_sensor is not None:
        from saint_observer import oslayer
        lines.append("")
        lines.extend(oslayer.engine_notes(os_sensor, FINDINGS_OS_FEATURES))

    return "\n".join(lines)


def as_json(os_sensor=None):
    """The same findings as a JSON string, for tools that want data.

    os_sensor: an oslayer.detect() dict, or None to skip the OS notes."""
    data = {
            "stack_rows": build_stack_rows(),
            "stack_no_combined_speedup": STACK_NO_COMBINED_SPEEDUP,
            "bounded_open_evidence": BOUNDED_OPEN_EVIDENCE,
            "rows": VERIFIED_LAPLACE_ROWS,
            "speedups": speedups(),
            "defer_ple": defer_ple_hint("ik_llama.cpp", "NVFP4", True),
            "tensorfold_hints": tensorfold_hints(),
            "measured_hardware": LAPLACE_MEASURED_HARDWARE,
            "basalt_rows": BASALT_ROWS,
            "basalt_quality_note": BASALT_QUALITY_NOTE,
            "basalt_max_cap_note": BASALT_MAX_CAP_NOTE,
            "basalt_knob_sweep": {
                "title": BASALT_KNOB_SWEEP_TITLE,
                "source": BASALT_KNOB_SWEEP_SOURCE,
                "rows": BASALT_KNOB_SWEEP_ROWS,
            },
            "inkling_autofit": INKLING_AUTOFIT_ROW,
            "qwen3_draft": QWEN3_DRAFT_ROW,
            "near_optimal": NEAR_OPTIMAL_ROWS,
            "moe_cache_mib": MOE_CACHE_MIB_ROWS,
        }
    if os_sensor is not None:
        from saint_observer import oslayer
        data["os_notes"] = oslayer.engine_notes(os_sensor, FINDINGS_OS_FEATURES)
    return json.dumps(data, indent=2)
