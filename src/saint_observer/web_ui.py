"""Zero-dependency local web UI for Saint (Phase 22).

Saint v0.2.0 is the multi-engine, multi-OS tool. Linux is verified live; Windows and macOS are simulated until after release.

A single-page Angel / Saint themed UI served by the Python standard
library only (http.server). It binds to loopback only and is never
enabled on boot: the UI is manual-start only.

Routes (JSON APIs under /api/):
  GET  /                          the single-page app
  GET  /api/hardware-and-models   the find-models scan as JSON
  GET  /api/plan                  the guided-start plan (advice only)
  GET  /api/os                    the detected OS and per-feature OS notes
  GET  /api/benchmarks            the measured Base vs U1 vs U2 table
  GET  /api/profile-slow          read-only review of existing slow-spot measurements
  GET  /api/roofline              supplied-input roofline calculation (advice only)
  GET  /api/cliff-replay           replay a user-selected log file (read-only)
  GET  /api/memory                the memory size setting: the bar
                                  segments, recommended / safe max /
                                  hard ceiling, the saved setting and
                                  the per-model what-fits split
  POST /api/memory                save the memory size; only with
                                  "confirm": true in the body (the page
                                  shows a confirm dialog with the old
                                  and new value first). Writes the
                                  append-only setting file and a change
                                  log line in the state directory.
  GET  /api/basalt-knobs          the Basalt knob controls: every knob
                                  with its plain explanation, current
                                  value, auto value, engine default,
                                  safe range and label
  POST /api/basalt-knobs          save one knob (or reset it to auto
                                  with a null value); only with
                                  "confirm": true in the body (the page
                                  shows a confirm dialog first).
                                  Validated against the safe range and
                                  written to the same kind of
                                  append-only setting file plus change
                                  log as the memory size.
  GET  /api/gpu-unlock            the gpu-unlock advisory data, with the
                                  red warning; the page reveals commands
                                  only after a checkbox is ticked
  GET  /api/idle-hardware         advice only: whether an idle iGPU, NPU,
                                  Optane drive or second GPU was
                                  detected; starts nothing, claims no
                                  speedup
  POST /api/export-results        sanitize one measurement JSON and
                                  return the bundle; writes no file

Unknown paths get 404, a wrong method gets 405, a body over 1 MiB gets
413. No path is ever served from disk, and the page loads zero external
resources: no CDN, no web fonts, no remote script, style or image. All
CSS and JS is inline. The only writes the UI can make are the memory
size setting and the Basalt knob settings above, each only after the
in-page confirm; nothing is ever deleted.

Delete-nothing rule (verbatim): "nothing under the project directories
and nothing derived from measurements is ever deleted, and self-created
scratch is not deleted either. Leave it in place and let /tmp reap itself
on reboot. The rule stays absolute with zero cleanup actions."
"""
import http.server
import json
import os
import sys
import threading
from urllib.parse import parse_qs, urlsplit

MAX_BODY = 1024 * 1024          # POST body cap: 1 MiB
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")
DEFAULT_PORT = 8765

# Measured numbers, copied by hand from the named source files. Nothing
# here is invented; an unknown figure is null. Machine: Laplace (RTX
# 5060 Ti 16 GB), Qwen4-35B-A3B Q4_K_M, graph-v1 prompts.
BENCHMARKS = {
    "machine": "Laplace, RTX 5060 Ti 16 GB, Qwen4-35B-A3B Q4_K_M, "
               "graph-v1 prompts, greedy",
    "sources": [
        "docs/notes/UPDATE-2-NOTES.md (measured tables, Dec 10 and Dec 11)",
        "bench/graph-update2-20261211-p14/RESULT.md",
        "bench/speedup-p21-20261211 (P21 GPU window 21)",
    ],
    "rows": [
        {"bar": "base", "build": "stock b12977, -ngl 99 --n-cpu-moe 22",
         "decode_tps": 33.7, "long_prefill_tps": 331.0,
         "identical_output": True,
         "source": "docs/notes/UPDATE-2-NOTES.md measured table (Dec 10)"},
        {"bar": "update1",
         "build": "crossover build + 3 GiB expert cache, direct I/O off",
         "decode_tps": 39.1, "long_prefill_tps": 481.9,
         "identical_output": True,
         "source": "docs/notes/UPDATE-2-NOTES.md phase 3 table (Dec 10)"},
        {"bar": "update1-control-p21",
         "build": "crossover cache 3072, direct I/O off, same window",
         "decode_tps": 37.22, "long_prefill_tps": 472.0,
         "identical_output": True,
         "source": "docs/notes/UPDATE-2-NOTES.md P21 window table (Dec 11)"},
        {"bar": "update2",
         "build": "graph-v1, no-draft crossover cache (P14 window)",
         "decode_tps": 39.74, "long_prefill_tps": 469.6,
         "identical_output": True,
         "source": "bench/graph-update2-20261211-p14/RESULT.md"},
        {"bar": "update2-candidate-dflash2-n8",
         "build": "crossover cache 2560 + DFlash2 Q8_0 draft, n-max 8",
         "decode_tps": 17.22, "long_prefill_tps": 457.6,
         "identical_output": False,
         "source": "docs/notes/UPDATE-2-NOTES.md P21 window table (Dec 11)",
         "note": "disqualified from the lossless bar: output mismatch "
                 "(0 of 6 prompts)"},
        {"bar": "update2-candidate-ik-llama",
         "build": "ik_llama.cpp 40d4ad0, -ncmoe 14, KV q8_0 (P23 window)",
         "decode_tps": 63.47, "long_prefill_tps": 1014.2,
         "identical_output": False,
         "source": "bench/speedup-p23-20261211/ikd-ncm14-kvq8/summary.json",
         "note": "changes output: a different engine plus KV q8_0, so "
                 "tokens can differ from stock llama.cpp; opt-in, 2 reps"},
        {"bar": "engine-swap-nvfp4-llamacpp",
         "build": "llama.cpp b12977, stock NVFP4, --n-cpu-moe 12 (P25)",
         "decode_tps": 55.99, "long_prefill_tps": 1233.5,
         "identical_output": False,
         "source": "bench/speedup-p25-20261211/sb-nvfp4-ncm12/summary.json",
         "note": "changes output: NVFP4 is a different quant file; 2 reps"},
        {"bar": "engine-swap-nvfp4-ik-defer-ple",
         "build": "ik_llama.cpp, stock NVFP4, --defer-ple -ncmoe 14 (P26)",
         "decode_tps": 59.03, "long_prefill_tps": 1008.7,
         "identical_output": False,
         "source": "bench/speedup-p26-20261211/ik-nvfp4-dple-ncm14/summary.json",
         "note": "changes output; fits a 10 GiB memory cap with "
                 "--defer-ple (peak 8.93 GiB); 2 reps"},
    ],
    "note": "Only bars marked identical_output are candidates for the "
            "lossless Update 2 bar. Numbers from different windows are "
            "not strictly comparable.",
}

# P31 verified advice rows (Laplace; P29, P30 and the Dec 14
# post-reboot P31-2 runs). Every row is labeled verified with its run
# folder; Basalt rows change output. The numbers live once in
# update2_findings.py; these are display copies the reviewer refreshes
# from that table.
ADVICE_ROWS = [
    {"title": "Qwen3-8B with same-family draft Qwen3-0.6B (llama.cpp)",
     "label": "verified", "changes_output": False,
     "text": ("134.3 tok/s versus 64.6 stock (2.08x), output "
              "byte-identical to stock under greedy settings"),
     "source": "p30-ceiling-and-models-20261211-232349 (runs M1-*)"},
    {"title": "Qwen3-30B-A3B on stock llama-server auto-fit",
     "label": "verified", "changes_output": False,
     "text": ("76.9 tok/s stock auto-fit versus 75.9 Saint offload "
              "tuning (0.99x): already near optimal, no tuning needed"),
     "source": "p30-ceiling-and-models-20261211-232349 (runs M2-*)"},
    {"title": "Basalt NVFP4 pack of Qwen4-35B-A3B (Blackwell)",
     "label": "verified", "changes_output": True,
     "text": ("276.05 tok/s median (best 287.3) on the SVG+JS prompt "
              "under a 13 GiB memory cap, top-1 agreement 93.7 percent; "
              "5.7 GiB of experts in RAM and 0.1 GiB on SSD, cgroup peak "
              "11.6 GiB, zero OOM kills; post-reboot, Dec 14. At the "
              "14 GiB hard ceiling with --ram-reserve-mib 512 it reached "
              "288.7 (best single run 301.8), the best NVFP4 so far"),
     "source": "p31b-cap13g-20261214-025106"},
    {"title": "Basalt STQ 3.0-bit pack (all experts in VRAM)",
     "label": "verified", "changes_output": True,
     "text": ("273.7 tok/s on the SVG+JS prompt, top-1 agreement 91.2 "
              "percent; measured Dec 12 before the reboot"),
     "source": "p29-moecache-basalt-20261211-213800"},
    {"title": "Basalt STQ 2.75-bit pack (all experts in VRAM)",
     "label": "verified", "changes_output": True,
     "text": ("322.5 tok/s median (best 323.1) on the SVG+JS prompt, "
              "identical output across reps, top-1 agreement 90.0 "
              "percent; post-reboot, Dec 14. With --spec 12 it reached "
              "325.7 (best 326.2), the new best on Laplace"),
     "source": "p31-postreboot-20261214-021821"},
    {"title": "Do not turn on --moe-cache-mib on this card",
     "label": "verified", "changes_output": False,
     "text": ("slower in every measured P29 configuration: llama.cpp "
              "71.8 to 49.9 tok/s, ik_llama.cpp 63.7 to 42.5, zero cache "
              "hits, about 8.8 GiB of PCIe uploads per run"),
     "source": "p29-moecache-basalt-20261211-213800"},
    {"title": "Auto-fit: Inkling-2-Mini IQ4_NL (looped MoE) made to work "
              "on a 16 GB card",
     "label": "verified", "changes_output": False,
     "text": ("from about 1.5 to 6.6 tok/s with the old layout "
              "(disk-bound, stopped by the watchdog) to 49.83 tok/s with "
              "20 expert layers on the GPU and 4 on the CPU (the q8_0 KV "
              "variant changes output and is labeled); 49.39 tok/s with "
              "direct I/O at about half the RAM, output unchanged. The "
              "placement keeps the same weights either way: the weights are "
              "identical either way, but moving expert layers between CPU and GPU "
              "can change greedy output because CPU and GPU kernels accumulate "
              "floating point in a different order, so identity must be measured "
              "with the output md5 check, never assumed"),
     "source": "p31d-inkling-fit-20261214-033040"},
]

GPU_WARNING_TEXT = (
    "WARNING: Changing GPU power limits and clock speeds can crash your "
    "system, cause overheating, void your warranty, and may result in "
    "hardware damage. You accept full responsibility for any hardware damage, "
    "overheating, crashes, data loss, or a voided warranty from a GPU power "
    "or clock change. Proceed only if you fully understand the risks. "
    "Saint never changes memory clock, voltage, or firmware."
)

GPU_OWNERSHIP = {
    "saint_code": (
        "Apache 2.0 Saint code: the saint-tuner gpu-unlock advisor and "
        "this page. They show details only and never use administrator privileges."
    ),
    "external": (
        "External Linux kernel or driver patches are NOT Saint code and "
        "are NOT covered by Saint's Apache 2.0 license or its tests. You "
        "must find, review, trust and install any such kernel or driver "
        "patch on your own; Saint never downloads, installs or applies "
        "them."
    ),
}


def os_panel_payload(sensor=None):
    """The read-only OS panel payload: the detected OS and the per-feature
    explanations of how Linux, Windows and macOS differ and why a feature
    may not work or may only warn. Tests pass a simulated sensor."""
    from . import oslayer
    if sensor is None:
        sensor = oslayer.detect()
    return {"sensor": sensor,
            "notes": oslayer.engine_notes(sensor, oslayer.FEATURE_IDS),
            "report": oslayer.render_os_report(sensor)}


_ASCEND_LIVE_LOCK = threading.Lock()
_ASCEND_LIVE = {
    "running": False, "done": 0, "total": 25,
    "label": "Ready to run Ascend checks", "steps": [],
}


def ascend_progress_snapshot():
    with _ASCEND_LIVE_LOCK:
        snap = dict(_ASCEND_LIVE)
        snap["steps"] = list(_ASCEND_LIVE.get("steps") or ())[-25:]
        return snap


def _single_param(value):
    if isinstance(value, list):
        return value[-1] if value else None
    return value


def _web_ascend_payload(params=None, dirs=None):
    """Run read-only run_ascend with live stage tracking; never applies or prompts."""
    from . import ascend
    params = dict(params or {})
    if params.get("apply"):
        raise ValueError(
            "refused: web Ascend runs are read-only and never apply silently; "
            "confirm the memory cap in the explicit dialog instead")
    raw_ctx = _single_param(params.get("context"))
    context = None
    if raw_ctx is not None and str(raw_ctx).strip() != "":
        try:
            context = int(raw_ctx)
        except (TypeError, ValueError):
            raise ValueError("context must be a positive integer")
        if context < 1 or context > 1048576:
            raise ValueError("context must be between 1 and 1048576")
    raw_model = _single_param(params.get("model"))
    model = str(raw_model) if raw_model else None

    from . import cli as _cli
    args = _cli.build_parser().parse_args(
        ["ascend", "--dry-run", "--no-prompt", "--no-progress", "--json"])
    if context is not None:
        args.context = context
    if model:
        args.model = model

    try:
        from .engines import catalog as engine_catalog
        engine_count = len(engine_catalog.CATALOG)
    except Exception:
        engine_count = 44

    total_stages = len(ascend.PROGRESS_STAGES)
    with _ASCEND_LIVE_LOCK:
        _ASCEND_LIVE.update({
            "running": True, "done": 0, "total": total_stages,
            "label": ascend.PROGRESS_STAGES[0], "steps": [],
        })

    steps = []

    def on_step(done, total, label):
        row = {"done": int(done), "total": int(total), "label": str(label)}
        with _ASCEND_LIVE_LOCK:
            steps.append(row)
            _ASCEND_LIVE.update({
                "running": True, "done": int(done), "total": int(total),
                "label": str(label), "steps": list(steps),
            })

    try:
        plan = ascend.run_ascend(
            args, dirs=dirs if dirs is not None else None, progress=on_step)
    except Exception as exc:
        with _ASCEND_LIVE_LOCK:
            _ASCEND_LIVE.update({"running": False, "label": "Ascend stopped: %s" % exc})
        raise

    if plan.get("engine_pick") is None:
        plan["engine_pick"] = ascend._fallback_engine_pick(
            plan, {"os": plan.get("os", "unknown")})
    if plan.get("launch_plan") is None:
        plan["launch_plan"] = ascend._build_launch_plan(
            plan, args, engine_path=getattr(args, "engine_path", None))

    with _ASCEND_LIVE_LOCK:
        _ASCEND_LIVE.update({
            "running": False, "done": total_stages, "total": total_stages,
            "label": "Complete", "steps": list(steps),
        })

    summary_text = ascend.render_text(plan)
    af = plan.get("autofit_summary") or {}
    af_top = af.get("top") or {}
    ctxq = plan.get("context_quant") or {}
    stock = ctxq.get("stock_recommendation") or {}
    machine = plan.get("machine") or {}
    cap_info = plan.get("memory_cap") or {}
    ssd = plan.get("ssd_moe") or {}
    pick = plan.get("engine_pick") or {}
    launch = plan.get("launch_plan") or {}

    gpu_layers = af_top.get("n_gpu_layers")
    cpu_layers = af_top.get("n_cpu_layers")
    if gpu_layers is None or cpu_layers is None:
        gpu_layers = stock.get("gpu_layers")
        cpu_layers = stock.get("cpu_layers")
    split_context = stock.get("context") or af_top.get("context") \
        or ctxq.get("recommended_context")
    if stock.get("context") is not None and stock.get("gpu_layers") is not None:
        split_context = stock["context"]
        gpu_layers = stock["gpu_layers"]
        cpu_layers = stock["cpu_layers"]

    cur_quant = stock.get("quant") or ctxq.get("current_quant") or "current quant"
    sweet = None
    if stock:
        sweet = {
            "quant": stock.get("quant"), "context": stock.get("context"),
            "gpu_layers": stock.get("gpu_layers"),
            "cpu_layers": stock.get("cpu_layers"),
            "changes_output": False,
        }

    from . import share_profile as _sp_card
    stock_points = [
        "Stock weights (%s) and KV f16: weight and KV precision unchanged." % cur_quant,
        "Placement %s GPU / %s CPU layers at context %s tokens uses stock weights only."
        % (gpu_layers if gpu_layers is not None else "?",
           cpu_layers if cpu_layers is not None else "?", split_context or "?"),
    ]
    if cpu_layers and int(cpu_layers) > 0:
        stock_points.append(_sp_card.MOE_PLACEMENT_NOTE)
    cap_gib = cap_info.get("cap_gib") or af.get("cap_gib")
    if cap_gib is not None:
        stock_points.append("Memory cap %.1f GiB; saved only after your explicit confirmation." % float(cap_gib))

    optin_points = []
    for rec in (plan.get("sections", {}).get(2) or ()):
        if rec.get("status") == "ok":
            optin_points.append("%s: changes output (opt-in, off by default)." % rec.get("name"))
    if ctxq.get("recommendation") and ctxq["recommendation"].get("changes_output"):
        rq = ctxq["recommendation"]
        optin_points.append(
            "Weight quant %s at context %s: changes output relative to %s."
            % (rq.get("quant"), rq.get("context"), cur_quant))
    optin_points.append("Quantized KV cache (q8_0/q4_0) changes output and stays off by default.")
    optin_points = optin_points[:6]

    card = {
        "model_path": plan.get("model_path"),
        "model_name": (os.path.basename(str(plan.get("model_path") or "")) if plan.get("model_path") else None),
        "gpu_name": machine.get("gpu_name"),
        "gpu_layers": gpu_layers,
        "cpu_layers": cpu_layers,
        "split": ("%d GPU / %d CPU" % (gpu_layers, cpu_layers)
                  if gpu_layers is not None and cpu_layers is not None else "unavailable"),
        "context": split_context,
        "quant": cur_quant,
        "engine": pick.get("name"),
        "engine_count": engine_count,
        "engine_changes_output": bool(pick.get("changes_output")),
        "cap_gib": float(cap_gib) if cap_gib is not None else None,
        "ssd_active": bool(ssd.get("active")),
        "ssd_label": ("Active (mmap expert streaming)" if ssd.get("active") else "Standby (not needed for this fit)"),
        "sweet_spot": sweet,
        "stock_points": stock_points,
        "changes_output_points": optin_points,
        "vram_gib": (round(float(machine.get("vram_mb")) / 1024.0, 2) if machine.get("vram_mb") else None),
        "ram_gib": (round(float(machine.get("ram_mb")) / 1024.0, 2) if machine.get("ram_mb") else None),
        "model_size_gib": ssd.get("model_gib"),
        "expected_speed_label": (ssd.get("expected_speed_label") if ssd.get("active") else None),
        "command": launch.get("command"),
        "ready": bool(launch.get("ready")),
        "applied": False,
    }
    return {
        "advice_only": True,
        "applied": False,
        "ascend_summary": summary_text,
        "summary": summary_text,
        "summary_lines": summary_text.splitlines(),
        "card": card,
        "gpu_layers": gpu_layers,
        "cpu_layers": cpu_layers,
        "engine": pick.get("name"),
        "autofit_summary": af,
        "context_quant": ctxq,
        "ssd_moe": ssd,
        "engine_pick": pick,
        "launch_plan": launch,
        "progress": ascend_progress_snapshot(),
        "steps": list(steps),
    }


STUDIO_CONTEXTS = (2048, 4096, 8192, 16384, 32768, 65536)


def _local_hw_for_deps(deps=None):
    from . import share_profile
    fn = (deps or {}).get("local_hardware")
    if callable(fn):
        try:
            return share_profile.local_hardware_summary(fn())
        except Exception:
            pass
    return share_profile.local_hardware_summary()


def tuning_preview(params=None, local_hw=None):
    """Pure live tuning math for the interactive studio sliders (advice only)."""
    from . import share_profile
    params = dict(params or {})
    hw = share_profile.local_hardware_summary(local_hw)

    def num(key, default, lo, hi, cast=float):
        raw = params.get(key, default)
        try:
            v = cast(raw)
        except (TypeError, ValueError):
            raise ValueError("%s must be a number" % key)
        if v < lo or v > hi:
            raise ValueError("%s must be between %s and %s" % (key, lo, hi))
        return v

    vram_gib = float(params.get("vram_gib") or hw["vram_gib"] or 16.0)
    ram_gib = float(params.get("ram_gib") or hw["ram_gib"] or 32.0)
    vram_gib = max(1.0, vram_gib)
    ram_gib = max(2.0, ram_gib)
    cap = num("memory_cap_gib", min(16.0, ram_gib * 0.65), 1.0, 1024.0)
    raw_ctx = params.get("context_length", params.get("context", 8192))
    try:
        ctx = int(raw_ctx)
    except (TypeError, ValueError):
        raise ValueError("context_length must be an integer")
    ctx = max(512, min(131072, ctx))
    kv_mode = str(params.get("kv_mode") or params.get("kv") or "f16")
    if kv_mode not in ("f16", "q8_0", "q4_0", "alt_q6k", "alt_iq4nl"):
        raise ValueError("kv_mode must be f16, q8_0, q4_0, alt_q6k or alt_iq4nl")
    size_gib = float(params.get("size_gib") or 20.0)
    size_gib = max(0.5, min(4096.0, size_gib))
    total_layers = int(params.get("total_layers") or 48)
    total_layers = max(1, min(1000, total_layers))
    default_gpu_layers = min(total_layers, max(1, int(total_layers * (vram_gib * 0.65) / size_gib)))
    gpu_layers = int(num("gpu_layers", default_gpu_layers, 0, 1000, int))
    gpu_layers = min(gpu_layers, total_layers)
    cpu_layers = total_layers - gpu_layers

    kv_k = kv_mode if kv_mode in ("q8_0", "q4_0") else "f16"
    kv_v = kv_k
    weight_scale = {"alt_q6k": 6.56 / 4.85, "alt_iq4nl": 4.5 / 4.85}.get(kv_mode, 1.0)
    changes_output = kv_mode != "f16"

    scaled_size = size_gib * weight_scale
    gpu_w = scaled_size * (gpu_layers / float(total_layers))
    cpu_w = scaled_size - gpu_w
    kv_gib = share_profile.kv_gib_estimate(ctx, kv_k, kv_v)
    vram_used = gpu_w + kv_gib + 1.2
    ram_used = min(cap, cpu_w + 3.0)
    ssd_spill = max(0.0, cpu_w - max(0.0, cap - 3.0))
    ssd_active = bool(ssd_spill > 0.05 or vram_used > vram_gib)

    base_speed = 48.0
    vram_limit = vram_gib * 0.92
    curve = []
    sweet_ctx = None
    for c in STUDIO_CONTEXTS:
        kv_c = share_profile.kv_gib_estimate(c, kv_k, kv_v)
        need = gpu_w + kv_c + 1.2
        if need <= vram_limit:
            spd = base_speed * (1.0 - 0.002 * (c / 1024.0))
            if sweet_ctx is None or c > sweet_ctx:
                sweet_ctx = c
        else:
            spd = max(0.4, base_speed * ((vram_limit / need) ** 2) * 0.55)
        curve.append({"context": c, "est_tps": round(spd, 2),
                      "past_cliff": bool(need > vram_limit)})

    cur_kv = kv_gib
    cur_need = vram_used
    cur_speed = next(r["est_tps"] for r in curve if r["context"] == ctx) \
        if ctx in STUDIO_CONTEXTS else (
            base_speed * (1.0 - 0.002 * (ctx / 1024.0)) if cur_need <= vram_limit
            else max(0.4, base_speed * ((vram_limit / cur_need) ** 2) * 0.55))
    if ssd_active:
        speed_label = "SSD-bound (unmeasured; warm-cache upper bound only, real SSD spill decode is much lower until benchmarked)"
    else:
        speed_label = "warm-cache estimate %.1f tok/s (unmeasured; benchmark on your build)" % round(cur_speed, 1)

    why_parts = []
    pros = []
    cons = []
    if kv_mode == "f16":
        why_parts.append("Stock f16 KV cache keeps attention values at full precision.")
        pros.append("Stock weights and f16 KV stay unchanged in precision.")
        cons.append("Uses more VRAM than quantized KV at long contexts.")
        if cpu_layers > 0:
            cons.append(share_profile.MOE_PLACEMENT_NOTE)
    elif kv_mode in ("q8_0", "q4_0"):
        why_parts.append("Quantized KV cache (%s) stores each cached token in fewer bytes so longer context or more GPU layers fit in VRAM, but it changes output." % kv_mode)
        pros.append("Saves KV memory (%.2f GiB at this context) to push the slowdown cliff further right." % kv_gib)
        cons.append("Changes output and can slightly reduce precision on hard prompts.")
    else:
        alt_name = "Q6_K" if kv_mode == "alt_q6k" else "IQ4_NL"
        why_parts.append("Alternate weight quant %s changes weight size per layer, which shifts how many layers fit in VRAM before offloading to CPU." % alt_name)
        pros.append("Can trade weight quality for memory fit or speed.")
        cons.append("Loads a different quant file than stock (%s), which changes output." % alt_name)
    why_parts.append("Memory cap %.1f GiB bounds host RAM use; GPU/CPU split %d/%d decides how many layers use fast VRAM vs CPU offload." % (cap, gpu_layers, cpu_layers))
    pros.append("Moving GPU layers up speeds up layers kept on the GPU when VRAM is free.")
    cons.append("Pushing GPU layers too high overflows VRAM and triggers CPU/SSD spill slowdowns; too low wastes GPU compute.")
    if ssd_active:
        why_parts.append("SSD streaming is active because CPU-side weights exceed the RAM cache budget, so cold experts are read from SSD each token.")
        cons.append("SSD spill decode is SSD-bound and much slower than warm-cache estimates until benchmarked.")

    tech = (
        "VRAM used = gpu_weight %.2f GiB + KV %.2f GiB (%s) + 1.20 GiB compute = %.2f GiB vs %.2f GiB VRAM; "
        "RAM used = min(cap %.2f, cpu_weight %.2f + 3.0 GiB base) = %.2f GiB; SSD spill estimate %.2f GiB. "
        "Cliff curve uses vram_limit = 0.92 * vram_gib and quadratic bandwidth penalty past the fit point."
        % (gpu_w, cur_kv, kv_k, vram_used, vram_gib, cap, cpu_w, ram_used, ssd_spill))

    return {
        "advice_only": True,
        "applied": False,
        "memory_cap_gib": round(cap, 2),
        "context_length": ctx,
        "kv_mode": kv_mode,
        "kv_cache_k": kv_k,
        "kv_cache_v": kv_v,
        "gpu_layers": gpu_layers,
        "cpu_layers": cpu_layers,
        "total_layers": total_layers,
        "vram_gib_total": round(vram_gib, 2),
        "ram_gib_total": round(ram_gib, 2),
        "vram_used_gib": round(vram_used, 2),
        "ram_used_gib": round(ram_used, 2),
        "kv_gib": round(kv_gib, 3),
        "ssd_spill_gib": round(ssd_spill, 2),
        "ssd_active": ssd_active,
        "ssd_status": ("SSD spill ACTIVE (streaming experts from SSD)" if ssd_active else "SSD spill: not active for this fit"),
        "cliff_curve": curve,
        "sweet_spot_context": sweet_ctx,
        "operating_point": {"context": ctx, "est_tps": round(cur_speed, 2)},
        "changes_output": changes_output,
        "badge": ("changes output" if changes_output else "Stock (stock weights + f16 KV)"),
        "speed_label": speed_label,
        "why": " ".join(why_parts),
        "pros": pros,
        "cons": cons,
        "technical": tech,
    }


def encode_share_response(data=None, local_hw=None):
    """Pure JSON-safe response for /api/share-encode (writes and launches nothing)."""
    from . import share_profile
    data = data or {}
    if not isinstance(data, dict):
        raise ValueError("share-encode body must be a JSON object")
    if data.get("apply") or data.get("launch"):
        raise ValueError("refused: share-encode only encodes offline text and never applies or launches")
    include_hw = data.get("include_hardware_specs", False)
    if not isinstance(include_hw, bool):
        raise ValueError("include_hardware_specs must be true or false")
    hw_summary = share_profile.local_hardware_summary(local_hw)
    base = share_profile.default_share_profile(hw_summary)
    prof_in = data.get("profile")
    if prof_in is not None:
        if not isinstance(prof_in, dict):
            raise ValueError("profile must be a JSON object")
        base.update(prof_in)
    else:
        allowed_keys = set(share_profile.ALL_KEYS)
        for k in data.keys():
            if k == "hardware":
                continue
            if k in allowed_keys:
                base[k] = data[k]
            elif k not in ("include_hardware_specs",):
                raise ValueError("unknown parameter key(s) rejected: %s" % k)
    hw_in = data.get("hardware")
    code = share_profile.encode_profile(base, include_hardware_specs=include_hw, hardware=hw_in)
    decoded = share_profile.decode_profile(code)
    co = share_profile.profile_changes_output(decoded)
    qr_note = None
    try:
        svg = share_profile.qr_svg(code, ecc="L")
    except ValueError as exc:
        svg = None
        qr_note = "QR omitted: %s. Copy the SAINT1 code text instead." % exc
    resp = {
        "ok": True,
        "code": code,
        "profile": decoded,
        "qr_svg": svg,
        "changes_output": co,
        "stock_label": ("changes output" if co else
                        ("stock weights and f16 KV (CPU MoE placement can change greedy output)"
                         if share_profile.has_cpu_moe_split(decoded)
                         else "stock weights and f16 KV")),
        "include_hardware_specs": include_hw,
        "privacy_note": (
            "Included GPU/VRAM/RAM/OS summary by explicit opt-in; never paths, usernames or hostnames."
            if include_hw else
            "Privacy-first default: ZERO file paths, usernames, hostnames or personal PC hardware specs included."),
        "written": False,
        "applied": False,
        "launched": False,
    }
    if qr_note:
        resp["qr_note"] = qr_note
    return resp


def import_share_response(data=None, local_hw=None):
    """Pure JSON-safe response for /api/share-import (never applies or launches)."""
    from . import share_profile
    data = data or {}
    if not isinstance(data, dict):
        raise ValueError("share-import body must be a JSON object")
    if data.get("apply") or data.get("launch"):
        raise ValueError("refused: importing a build never auto-applies or auto-launches; explicit confirmation is always required")
    code = data.get("code")
    if code is None:
        code = data.get("code_or_file")
    if not isinstance(code, str) or not code.strip():
        raise ValueError("provide a non-empty SAINT1-... code string in 'code'")
    report = share_profile.inspect_profile(code.strip(), local_hw=local_hw)
    report["code"] = code.strip()
    try:
        report["qr_svg"] = share_profile.qr_svg(code.strip(), ecc="L")
    except ValueError as exc:
        report["qr_svg"] = None
        report["qr_note"] = "QR omitted: %s. Copy the SAINT1 code text instead." % exc
    report["ok"] = True
    report["written"] = False
    report["applied"] = False
    report["launched"] = False
    report["confirmation_policy"] = (
        "Never auto-apply or auto-launch. Explicit confirmation required"
        + (" plus separate changes-output confirmation." if report["changes_output"] else "."))
    return report


def _call_ascend_dep(deps, params):
    fn = deps.get("ascend")
    if not callable(fn):
        return _web_ascend_payload(params)
    if not params:
        return fn()
    try:
        return fn(params)
    except TypeError:
        return fn()


def default_deps(dirs=None):
    """The real (read-only) data providers. Tests inject fakes."""
    def find_models_json():
        from . import find_models
        return find_models.scan(dirs=dirs).to_dict()

    def plan_json():
        from . import guided_start, oslayer
        return guided_start.build_plan(dirs=dirs,
                                       os_sensor=oslayer.detect()).to_dict()

    def os_json():
        return os_panel_payload()

    def profile_slow_json():
        from . import profile_slow
        report = profile_slow.build_report()
        return {"report": report, "text": profile_slow.render_text(report),
                "advice_only": True}

    def engine_catalog_json():
        from . import engine_recommender, oslayer
        result = engine_recommender.semi_trusted_catalog(oslayer.detect())
        return {
            "advice": result["advice"],
            "general": list(result["general"]),
            "specialized": list(result["specialized"]),
            "text": result["text"],
            "advice_only": True,
            **({"buckwell_note": result["buckwell_note"]}
               if "buckwell_note" in result else {}),
            **({"os_notes": result["os_notes"]}
               if "os_notes" in result else {}),
        }

    def roofline_json(query):
        from . import oslayer, roofline_cmd

        def value(name, convert=str):
            values = query.get(name, [])
            if len(values) > 1:
                raise ValueError("use only one %s value" % name)
            if not values:
                return None
            try:
                return convert(values[0])
            except ValueError:
                raise ValueError("%s must be a valid %s" %
                                 (name, "number" if convert is float else "integer"))

        allowed = {"model", "active_gib", "bandwidth_gbs", "gpu",
                   "measured_tps", "acceptance", "draft_cost", "draft_k"}
        unknown = set(query) - allowed
        if unknown:
            raise ValueError("unknown roofline input: %s" % sorted(unknown)[0])
        model = value("model")
        gpu = value("gpu")
        draft_k = value("draft_k", int)
        if draft_k is not None and draft_k < 1:
            raise ValueError("draft_k must be a positive integer")
        sensor = oslayer.detect()
        result = roofline_cmd.analyze(
            model=model,
            active_gib=value("active_gib", float),
            bandwidth_gbs=value("bandwidth_gbs", float),
            gpu=gpu,
            measured_tps=value("measured_tps", float),
            acceptance=value("acceptance", float),
            draft_cost=value("draft_cost", float),
            draft_k=(roofline_cmd.DEFAULT_DRAFT_K if draft_k is None else draft_k),
            os_sensor=sensor)
        os_explanation = (
            "The roofline arithmetic itself is OS-independent when you supply the required "
            "values. The calculation does not check or start an engine; supply your own "
            "bandwidth, bytes per token and optional measured speed.\n" +
            "\n".join(oslayer.engine_notes(
                sensor, ("llama_cpp_cuda", "llama_cpp_metal", "mlx"))))
        return {"result": result,
                "text": roofline_cmd.render_text(result) + "\n\nOS notes: " + os_explanation,
                "os_explanation": os_explanation,
                "advice_only": True}

    def cliff_replay_json(log_path):
        from . import cliff_warning, oslayer
        if not log_path:
            raise ValueError("provide a local log path as ?logfile=PATH")
        samples = cliff_warning.parse_log(log_path)
        sensor = oslayer.detect()
        os_explanation = (
            "Offline replay reads a log file and works on Linux, Windows and macOS.\n" +
            "\n".join(oslayer.engine_notes(sensor, ("zram",))))
        return {
            "replay": cliff_warning.replay(samples),
            "advice_only": True,
            "report_only": True,
            "log_path": log_path,
            "real_log_acceptance": {
                "status": "failed",
                "note": ("The real-log replay did not warn earlier than the current "
                         "zram thresholds. Acceptance failed; Saint does not recommend "
                         "the approach-rate early warning."),
            },
            "os_notes": oslayer.engine_notes(sensor, ("zram",)),
            "os_explanation": os_explanation,
            "offline_replay_note": (
                "Offline replay reads the selected log and works on Linux, Windows "
                "and macOS. Live zram sampling is Linux-only."),
        }

    def gpu_unlock_json():
        from . import gpu_unlock, oslayer
        sensor = oslayer.detect()
        gate = gpu_unlock.os_gate(sensor)
        info = gpu_unlock.preflight()
        return {"ok": True, "warning": GPU_WARNING_TEXT,
                "lay": dict(gpu_unlock.GPU_UNLOCK_LAY),
                "preflight": info,
                "availability": gate,
                "requires_opt_in": True,
                "no_measured_speedup": gpu_unlock.NO_MEASURED_SPEEDUP,
                "ownership": dict(GPU_OWNERSHIP),
                "details_only": True,
                "never_uses_sudo": True,
                "memory_clock_changed": False,
                "safety_net": gpu_unlock.fallback_lines(info)}

    def idle_hardware_json():
        from . import idle_hardware
        return idle_hardware.report()

    def export_bundle(measurement):
        from . import results_export
        return results_export.build_bundle(measurement)

    def memory_json():
        from . import find_models, hints, memory_cap, oslayer
        view = memory_cap.memory_view(memory_cap.MemoryIo(),
                                      os_sensor=oslayer.detect())
        snap = view["snapshot"]
        vram_free = None
        if snap.get("vram_total_gib") is not None:
            vram_free = max(0.0, snap["vram_total_gib"]
                            - (snap.get("vram_used_gib") or 0.0))
        fits = []
        try:
            scan = find_models.scan(dirs=dirs)
            models = sorted(scan.models,
                            key=lambda m: 0 if m.format == "basalt" else 1)
            for m in models[:6]:
                fits.append(memory_cap.what_fits(
                    view["cap_gib"], model_path=m.path,
                    size_bytes=m.size_bytes, vram_free_gib=vram_free))
        except Exception as e:
            view["what_fits_error"] = ("the model scan for the what-fits "
                                       "split failed (%s)" % e)
        view["models_what_fits"] = fits
        view["lay"] = hints.lay("control:memory")
        return view

    def memory_save(cap):
        from . import memory_cap
        total = memory_cap.total_ram_mib_from_meminfo()
        new = memory_cap.parse_cap_value(cap, "the web UI save", total)
        old = memory_cap.saved_setting_gib()
        return memory_cap.save_setting_gib(new, old)

    def basalt_knobs_json():
        from . import basalt_tune
        return {"knobs": basalt_tune.show_rows(),
                "advice": basalt_tune.ADVICE_ONLY}

    def basalt_knob_save(knob, value):
        from . import basalt_tune
        k = basalt_tune.get_knob(knob)
        old = basalt_tune.saved_knobs().get(k["name"])
        new = None if value is None \
            else basalt_tune.validate_value(k, value)
        return basalt_tune.save_knob(k["name"], new, old,
                                     via="reset" if new is None
                                     else "set")

    def local_hardware_json():
        from . import share_profile
        return share_profile.local_hardware_summary()

    return {"find_models": find_models_json, "plan": plan_json,
            "os": os_json, "local_hardware": local_hardware_json,
            "profile_slow": profile_slow_json,
            "engine_catalog": engine_catalog_json, "roofline": roofline_json,
            "cliff_replay": cliff_replay_json,
            "gpu_unlock": gpu_unlock_json, "export": export_bundle,
            "idle_hardware": idle_hardware_json,
            "memory": memory_json, "memory_save": memory_save,
            "basalt_knobs": basalt_knobs_json,
            "basalt_knob_save": basalt_knob_save,
            "ascend": lambda params=None: _web_ascend_payload(params, dirs=dirs),
            "ascend_progress": ascend_progress_snapshot}


def _boot_assets_json():
    from . import visual_assets
    return json.dumps({
        "PALETTE": visual_assets.PALETTE,
        "LATTICE": visual_assets.LATTICE,
        "ANGEL_MAP": visual_assets.ANGEL_MAP,
        "ANGEL_COLS": visual_assets.ANGEL_COLS,
        "ANGEL_ROWS": visual_assets.ANGEL_ROWS,
        "BORDER_CORNER_28X28": visual_assets.BORDER_CORNER_28X28,
        "BORDER_HORIZ_64X28": visual_assets.BORDER_HORIZ_64X28,
    }, separators=(",", ":"))


PAGE = r"""<!DOCTYPE html>
<html lang="en" data-view="simple">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Saint</title>
<style>
:root {
  --gold: #d4af37;
  --gold-soft: #e8d591;
  --bg: #fbfaf5;
  --card: #f7f3e8;
  --ink: #26231a;
  --muted: #6b6350;
  --line: #ddd2ae;
  --danger-bg: #fbe9e7;
  --danger-ink: #8f1d1d;
  --danger-line: #c0392b;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0e0e12;
    --card: #17171d;
    --ink: #e9e5d8;
    --muted: #a79f8a;
    --line: #3b3524;
    --danger-bg: #2b1114;
    --danger-ink: #ff9d9d;
    --danger-line: #c0392b;
  }
}
html[data-theme="light"] {
  --bg: #fbfaf5; --card: #f7f3e8; --ink: #26231a; --muted: #6b6350;
  --line: #ddd2ae; --danger-bg: #fbe9e7; --danger-ink: #8f1d1d;
  --danger-line: #c0392b;
}
html[data-theme="dark"] {
  --bg: #0e0e12; --card: #17171d; --ink: #e9e5d8; --muted: #a79f8a;
  --line: #3b3524; --danger-bg: #2b1114; --danger-ink: #ff9d9d;
  --danger-line: #c0392b;
}
* { box-sizing: border-box; }
body {
  margin: 0; padding: 1.5rem; background: var(--bg); color: var(--ink);
  font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  line-height: 1.5;
}
header { display: flex; align-items: center; gap: 1rem; margin-bottom: 1.5rem; }
.halo {
  width: 52px; height: 52px; border-radius: 50%;
  border: 3px solid var(--gold);
  box-shadow: 0 0 16px var(--gold-soft), inset 0 0 8px var(--gold-soft);
  flex: none;
}
h1 { font-size: 1.6rem; margin: 0; color: var(--gold); letter-spacing: 0.04em; }
.subtitle { color: var(--muted); margin: 0; font-size: 0.95rem; }
button {
  background: var(--card); color: var(--ink); border: 1px solid var(--gold);
  border-radius: 8px; padding: 0.45rem 0.9rem; cursor: pointer;
  font: inherit;
}
button:hover { border-color: var(--gold); box-shadow: 0 0 8px var(--gold-soft); }
.card {
  background: var(--card); border: 1px solid var(--line);
  border-radius: 12px; padding: 1rem 1.25rem; margin-bottom: 1.25rem;
}
.card h2 { margin-top: 0; color: var(--gold); font-size: 1.15rem; }
table { border-collapse: collapse; width: 100%; font-size: 0.92rem; }
th, td { border-bottom: 1px solid var(--line); padding: 0.35rem 0.5rem; text-align: left; }
th { color: var(--gold); }
.muted { color: var(--muted); }
.danger {
  background: var(--danger-bg); color: var(--danger-ink);
  border: 2px solid var(--danger-line); border-radius: 10px;
  padding: 0.9rem 1rem; font-weight: 700;
}
.hidden { display: none !important; }
html[data-view="simple"] .expert-only { display: none; }
code, pre {
  font-family: ui-monospace, "Cascadia Mono", Menlo, Consolas, monospace;
  background: var(--bg); border-radius: 6px; padding: 0.1rem 0.35rem;
}
pre { padding: 0.75rem; overflow-x: auto; }
ul { padding-left: 1.2rem; }
.pill {
  display: inline-block; border: 1px solid var(--gold); border-radius: 999px;
  padding: 0.05rem 0.6rem; font-size: 0.8rem; color: var(--gold);
}
textarea {
  width: 100%; min-height: 7rem; background: var(--bg); color: var(--ink);
  border: 1px solid var(--line); border-radius: 8px; font: inherit;
}
.membar {
  display: flex; height: 1.7rem; border: 1px solid var(--line);
  border-radius: 8px; overflow: hidden; margin: 0.5rem 0;
}
.membar > div { height: 100%; }
.mem-sys { background: var(--muted); }
.mem-tmp { background: var(--gold-soft); }
.mem-saint { background: var(--gold); }
.mem-warn { background: var(--danger-line); }
.mem-free { background: transparent; }
.memlegend { font-size: 0.9rem; }
.memlegend .sw {
  display: inline-block; width: 0.9rem; height: 0.9rem;
  border: 1px solid var(--line); border-radius: 3px;
  vertical-align: -0.1rem; margin-right: 0.3rem;
}
.memtrack { position: relative; height: 0.5rem; border-radius: 4px; margin: 0.4rem 0 1.6rem 0; }
.memtick { position: absolute; top: 0.55rem; transform: translateX(-50%); font-size: 0.78rem; color: var(--muted); white-space: nowrap; }
input[type="range"] { width: 100%; }
.memwarn { color: var(--danger-ink); font-weight: 700; }
:root, html[data-theme="dark"] {
  --bg: #161616; --card: #1e1c1a; --ink: #F3EFE6; --muted: #b9b1a3;
  --line: #3d352a; --gold: #C59B38; --gold-soft: #d4af37;
  --danger-bg: #2b1114; --danger-ink: #ffb3b3; --danger-line: #C62828;
}
html[data-theme="light"] {
  --bg: #F3EFE6; --card: #faf7ef; --ink: #1A1715; --muted: #5a5148;
  --line: #d5cbb8; --gold: #C59B38; --gold-soft: #d4af37;
  --danger-bg: #fbe9e7; --danger-ink: #8f1d1d; --danger-line: #C62828;
}
body { padding: 46px 44px 32px 44px; background: var(--bg); }
.orthodox-dither-border {
  position: fixed; left: 0; top: 0; width: 100vw; height: 100vh;
  pointer-events: none; z-index: 60; image-rendering: pixelated;
}
header {
  max-width: 1180px; margin: 0 auto 1.2rem auto; padding: 0.6rem 0.8rem;
  border-bottom: 1px solid var(--line); flex-wrap: wrap;
}
header .halo { width: 24px; height: 24px; border-width: 2px; box-shadow: none; }
header h1 { font-size: 1.05rem; letter-spacing: 0.18em; text-transform: uppercase; }
.boot-wrap { max-width: 1180px; margin: 0 auto; }
.boot-hero {
  background: linear-gradient(180deg, rgba(198,40,40,0.08), rgba(197,155,56,0.03)), var(--card);
  border: 1px solid var(--line); border-radius: 18px; padding: 1.5rem 1.8rem 1.2rem;
  box-shadow: 0 18px 50px rgba(0,0,0,0.28); margin-bottom: 1.1rem;
}
.boot-showcase {
  display: grid; grid-template-columns: auto 1fr; gap: 2rem;
  align-items: center; justify-items: center;
}
.angel-frame {
  background: #161616; border: 1px solid #C59B38; border-radius: 12px;
  padding: 10px; box-shadow: inset 0 0 28px rgba(197,155,56,0.12), 0 10px 32px rgba(0,0,0,0.4);
}
#angel-emblem-canvas {
  display: block; height: 400px; width: auto; background: #161616; border-radius: 6px;
}
.boot-identity { width: 100%; text-align: center; }
#saint-wordmark { width: 100%; max-width: 560px; height: auto; display: block; margin: 0 auto; }
.wm-crimson { fill: #C62828; stroke: #C62828; }
.wm-ink { fill: var(--ink); stroke: var(--ink); }
.wm-gold { fill: #C59B38; }
.boot-subtitle {
  margin: 0.2rem 0 0.6rem; font-size: 1.15rem; letter-spacing: 0.34em;
  text-transform: uppercase; color: var(--ink); font-weight: 600;
}
.boot-badges { display: flex; gap: 0.7rem; justify-content: center; align-items: center; flex-wrap: wrap; }
.version-badge {
  display: inline-block; background: #C62828; color: #F3EFE6; font-weight: 700;
  padding: 0.18rem 0.7rem; border-radius: 4px; letter-spacing: 0.12em; font-size: 0.85rem;
}
.catalog-badge {
  display: inline-block; border: 1px solid #C59B38; color: #C59B38;
  padding: 0.16rem 0.65rem; border-radius: 4px; font-size: 0.8rem; letter-spacing: 0.08em;
}
.ascend-primary {
  margin: 1.2rem auto 0.7rem; display: block; width: min(440px, 100%);
  background: #C62828; color: #FFFFFF; border: 2px solid #C59B38;
  font-size: 1.45rem; font-weight: 800; letter-spacing: 0.42em; text-indent: 0.42em;
  padding: 0.85rem 1.5rem; border-radius: 10px; cursor: pointer;
  box-shadow: 0 6px 26px rgba(198,40,40,0.38);
}
.ascend-primary:hover { background: #d63434; box-shadow: 0 8px 32px rgba(220,20,60,0.5); }
.ascend-primary:disabled { opacity: 0.65; cursor: wait; }
.knot-stage { margin-top: 0.4rem; text-align: center; }
#celtic-knot-bar { width: 100%; max-width: 980px; height: 78px; display: block; margin: 0 auto; }
#knot-status-line { font-size: 0.88rem; color: var(--muted); letter-spacing: 0.04em; }
.boot-tabs {
  display: flex; gap: 0.45rem; flex-wrap: wrap; margin: 0.4rem 0 1rem 0;
  border-bottom: 2px solid var(--line); padding-bottom: 0.55rem;
}
.boot-tabs button { border-color: var(--line); font-weight: 600; letter-spacing: 0.03em; }
.boot-tabs button[aria-selected="true"] {
  background: #C62828; color: #FFFFFF; border-color: #C59B38;
}
.boot-tab-hidden { display: none !important; }
html[data-view] .boot-tab-visible.expert-only { display: block; }
.card h2, .card h3 { color: #C59B38; }
.split-hero {
  font-size: 1.7rem; font-weight: 800; color: var(--ink); letter-spacing: 0.04em;
  padding: 0.55rem 0 0.9rem; border-bottom: 1px solid var(--line); margin-bottom: 0.9rem;
}
.metric-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 0.8rem; }
.metric { background: var(--bg); border: 1px solid var(--line); border-radius: 8px; padding: 0.7rem 0.85rem; }
.metric-label { display: block; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); margin-bottom: 0.25rem; }
.memory-inline { margin: 1rem 0; padding: 0.8rem; background: var(--bg); border: 1px solid var(--line); border-radius: 8px; }
.memory-inline label { display: block; font-weight: 600; margin-bottom: 0.35rem; }
.memory-inline output { font-weight: 700; color: #C59B38; margin-left: 0.6rem; }
.output-columns { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 1rem; margin-top: 1rem; }
.output-col { border-radius: 10px; padding: 0.8rem 1rem; border: 1px solid var(--line); background: var(--bg); }
.stock-col { border-top: 4px solid #C59B38; }
.optin-col { border-top: 4px solid #C62828; }
.output-col h3 { margin: 0.1rem 0 0.5rem; font-size: 1rem; }
.output-col ul { margin: 0; }
.ascend-actions { display: flex; gap: 0.7rem; flex-wrap: wrap; margin-top: 1rem; }
.secondary-btn { border-color: #C59B38; }
.modal-backdrop {
  position: fixed; inset: 0; background: rgba(10,10,10,0.72); z-index: 100;
  display: flex; align-items: center; justify-content: center; padding: 1rem;
}
.modal-backdrop.hidden { display: none !important; }
.studio-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 0.7rem 1.2rem; margin: 0.8rem 0 1rem; }
.studio-control label { display: block; font-weight: 600; margin-bottom: 0.2rem; }
.studio-control output { color: #C59B38; font-weight: 700; margin-left: 0.35rem; }
.studio-select { width: 100%; padding: 0.4rem; background: var(--bg); color: var(--ink); border: 1px solid var(--line); border-radius: 6px; font: inherit; }
.studio-graph { width: 100%; height: auto; background: var(--bg); border: 1px solid var(--line); border-radius: 8px; margin-bottom: 0.6rem; display: block; }
.badge-stock { background: rgba(197,155,56,0.2); color: var(--gold); border-color: var(--gold); font-weight: 700; }
.badge-optin { background: #C62828; color: #FFFFFF; border-color: #C62828; font-weight: 700; }
#share-qr-box svg { max-width: 280px; width: 100%; height: auto; display: block; margin: 0.6rem auto; background: #FFFFFF; border: 2px solid #C59B38; border-radius: 8px; }
#share-code-out { width: 100%; min-height: 5.5rem; font-size: 0.85rem; word-break: break-all; }
.proof-actions { display: flex; gap: 0.6rem; flex-wrap: wrap; margin-top: 0.6rem; }
.pros-cons-list { margin: 0.4rem 0; padding-left: 1.2rem; }
.modal-box { max-width: 520px; width: 100%; background: var(--card); color: var(--ink); border: 2px solid #C59B38; border-radius: 12px; padding: 1.3rem; }
.modal-actions { display: flex; gap: 0.6rem; margin-top: 1rem; }
.modal-actions button:first-child { background: #C62828; color: #FFFFFF; border-color: #C59B38; font-weight: 700; }
.modal-actions button:disabled { opacity: 0.5; cursor: not-allowed; }
@media (max-width: 760px) {
  body { padding: 36px 20px 24px 20px; }
  .boot-showcase { grid-template-columns: 1fr; gap: 1rem; }
  #angel-emblem-canvas { height: 220px; }
}
</style>
</head>
<body>
<canvas id="orthodox-dither-border" class="orthodox-dither-border" data-pattern="orthodox-knotwork" data-dither="bayer-4x4" aria-hidden="true"></canvas>
<header>
  <div class="halo" aria-hidden="true"></div>
  <div>
    <h1>Saint</h1>
    <p class="subtitle">Local control menu - simple by default, expert settings optional.</p>
  </div>
  <div style="margin-left:auto">
    <button id="simple-view" type="button" aria-pressed="true">Simple view</button>
    <button id="expert-view" type="button" aria-pressed="false">Expert settings</button>
    <button id="theme-toggle" type="button">Dark Charcoal / Warm Parchment</button>
  </div>
</header>

<div class="boot-wrap">
<section class="boot-hero" aria-label="Saint boot-up start menu">
  <div class="boot-showcase">
    <div class="angel-frame">
      <canvas id="angel-emblem-canvas" class="angel-emblem-canvas" width="927" height="1531"
              data-cols="48" data-rows="42" data-px="19.313" data-py="36.437"
              aria-label="0xSero angel wings dot emblem"></canvas>
    </div>
    <div class="boot-identity">
      <svg id="saint-wordmark" class="vyaz-wordmark" viewBox="0 0 730 210" role="img" aria-label="SAINT">
        <title>SAINT</title>
        <path class="wm-crimson" d="M136 46 L114 26 H54 L36 44 V82 L54 98 H118 L138 116 V164 L120 182 H52 L34 164"
              fill="none" stroke-width="23" stroke-linecap="square" stroke-linejoin="miter"/>
        <rect class="wm-gold" x="130" y="18" width="8" height="20" transform="rotate(35 134 28)"/>
        <rect class="wm-gold" x="24" y="160" width="8" height="20" transform="rotate(35 28 170)"/>
        <path class="wm-ink" d="M178 182 V58 L228 22 L278 58 V182"
              fill="none" stroke-width="23" stroke-linecap="square" stroke-linejoin="miter"/>
        <rect class="wm-gold" x="190" y="114" width="76" height="13"/>
        <rect class="wm-gold" x="222" y="10" width="12" height="12" transform="rotate(45 228 16)"/>
        <path class="wm-ink" d="M328 26 V182" fill="none" stroke-width="24"/>
        <rect class="wm-gold" x="302" y="20" width="52" height="12"/>
        <rect class="wm-gold" x="302" y="176" width="52" height="12"/>
        <path class="wm-ink" d="M382 182 V26 L486 182 V26"
              fill="none" stroke-width="23" stroke-linecap="square" stroke-linejoin="miter"/>
        <rect class="wm-gold" x="376" y="30" width="4" height="146"/>
        <path class="wm-ink" d="M542 32 H700" fill="none" stroke-width="24" stroke-linecap="square"/>
        <path class="wm-ink" d="M621 32 V182" fill="none" stroke-width="24" stroke-linecap="square"/>
        <rect class="wm-gold" x="536" y="14" width="12" height="12" transform="rotate(45 542 20)"/>
        <rect class="wm-gold" x="694" y="14" width="12" height="12" transform="rotate(45 700 20)"/>
        <rect class="wm-crimson" x="615" y="176" width="12" height="12" transform="rotate(45 621 182)"/>
      </svg>
      <p class="boot-subtitle">The Ascend Update</p>
      <div class="boot-badges">
        <span class="version-badge">v0.2.0</span>
        <span class="catalog-badge" id="catalog-count-badge">44-engine catalog</span>
      </div>
    </div>
  </div>
  <button id="ascend-run" class="ascend-primary" type="button" data-action="ascend">ASCEND</button>
  <div class="knot-stage">
    <canvas id="celtic-knot-bar" class="celtic-knot-bar" width="1080" height="88"
            data-knots="16" aria-label="Growing Celtic knot loading bar"></canvas>
    <div id="knot-status-line" aria-live="polite">0/25 - press ASCEND to run live checks</div>
  </div>
</section>

<nav class="boot-tabs" role="tablist" aria-label="Saint start menu tabs">
  <button type="button" role="tab" data-boot-tab="overview" aria-selected="true">Overview / Ascend</button>
  <button type="button" role="tab" data-boot-tab="models" aria-selected="false">Models</button>
  <button type="button" role="tab" data-boot-tab="engines" aria-selected="false">Engines (44-engine catalog)</button>
  <button type="button" role="tab" data-boot-tab="memory" aria-selected="false">Memory Slider</button>
  <button type="button" role="tab" data-boot-tab="share" aria-selected="false">Share / Import</button>
  <button type="button" role="tab" data-boot-tab="technical" aria-selected="false">Technical Details</button>
</nav>

<section class="card" id="ascend-summary-card" data-boot-panel="overview">
  <h2>Best of Saint</h2>
  <p class="muted" id="best-of-saint-sub">Machine-tailored stock plan. Read-only until you confirm an explicit setting change.</p>
  <div class="split-hero" id="summary-split">GPU / CPU split: run ASCEND to compute</div>
  <div class="metric-grid">
    <div class="metric"><span class="metric-label">Top engine (44-engine catalog)</span><b id="summary-engine">not run yet</b></div>
    <div class="metric"><span class="metric-label">Memory cap</span><b id="summary-cap">not run yet</b></div>
    <div class="metric"><span class="metric-label">Big-MoE SSD streaming</span><b id="summary-ssd">not run yet</b></div>
    <div class="metric"><span class="metric-label">Dynamic Context vs Quant sweet spot</span><b id="summary-sweet">not run yet</b></div>
  </div>
  <div class="memory-inline">
    <label for="ascend-memory-slider">Interactive Memory Slider / Cap (GiB) <output id="ascend-memory-value" for="ascend-memory-slider">16.0 GiB</output></label>
    <input type="range" id="ascend-memory-slider" min="4" max="128" step="0.5" value="16">
    <p class="muted" style="margin:0.35rem 0 0">Preview only until you confirm in the Apply dialog; ASCEND reads the saved cap.</p>
  </div>
  <div class="output-columns">
    <div class="output-col stock-col">
      <h3>Stock weights + f16 KV</h3>
      <ul id="stock-list"><li>Stock weights with KV f16 (changes output: no).</li></ul>
    </div>
    <div class="output-col optin-col">
      <h3>Opt-in ("changes output")</h3>
      <ul id="optin-list"><li>Quant weight or KV cache changes are listed separately and never enabled silently.</li></ul>
    </div>
  </div>
  <div class="ascend-actions">
    <button type="button" id="open-apply-modal" class="secondary-btn">Apply reviewed memory cap...</button>
    <button type="button" id="show-engines-btn" class="secondary-btn">Open 44-engine catalog</button>
  </div>
  <details class="ascend-raw"><summary>Ascend Summary text</summary><pre id="ascend-summary-text">Press ASCEND to build the live machine summary.</pre></details>
</section>

<section class="card tuning-studio" id="tuning-studio-card" aria-label="Interactive Tuning Studio">
  <h2>Tuning Studio (live interactive preview)</h2>
  <p class="muted">Move any slider or selector to re-render the budget, slowdown cliff and layer split graphs instantly in your browser. Preview only: nothing is applied or launched until you explicitly confirm elsewhere.</p>
  <div class="studio-grid">
    <div class="studio-control">
      <label for="studio-cap">Memory Cap (GiB) <output id="studio-cap-val" for="studio-cap">16.0 GiB</output></label>
      <input type="range" id="studio-cap" min="4" max="64" step="0.5" value="16">
    </div>
    <div class="studio-control">
      <label for="studio-context">Context Length <output id="studio-context-val" for="studio-context">8192 tokens</output></label>
      <input type="range" id="studio-context" min="0" max="5" step="1" value="2" data-contexts="2048,4096,8192,16384,32768,65536">
    </div>
    <div class="studio-control">
      <label for="studio-kv-quant">Quantization / Stock vs Opt-in</label>
      <select id="studio-kv-quant" class="studio-select">
        <option value="f16">Stock current quant + f16 KV (stock weights; CPU MoE offload can change greedy output)</option>
        <option value="q8_0">Opt-in KV q8_0 (changes output)</option>
        <option value="q4_0">Opt-in KV q4_0 (changes output)</option>
        <option value="alt_q6k">Alternate weight quant Q6_K (changes output)</option>
        <option value="alt_iq4nl">Alternate weight quant IQ4_NL (changes output)</option>
      </select>
    </div>
    <div class="studio-control">
      <label for="studio-gpu-layers">GPU / CPU Layer Split <output id="studio-gpu-val" for="studio-gpu-layers">32 GPU / 16 CPU</output></label>
      <input type="range" id="studio-gpu-layers" min="0" max="48" step="1" value="20">
    </div>
  </div>
  <div class="boot-badges" style="justify-content:flex-start">
    <span id="studio-badge" class="pill badge-stock">Stock (stock weights + f16 KV)</span>
    <span id="studio-ssd-status" class="pill">SSD spill: checking</span>
  </div>
  <h3>VRAM / RAM / SSD Spill Budget</h3>
  <svg id="studio-budget-svg" class="studio-graph" viewBox="0 0 640 120" role="img" aria-label="VRAM RAM and SSD spill budget bar"></svg>
  <h3>Context-vs-Quant Slowdown Cliff</h3>
  <svg id="studio-cliff-svg" class="studio-graph" viewBox="0 0 640 220" role="img" aria-label="Context versus quant slowdown cliff curve"></svg>
  <h3>GPU / CPU Split and SSD Spill Status</h3>
  <svg id="studio-split-svg" class="studio-graph" viewBox="0 0 640 110" role="img" aria-label="GPU and CPU layer split indicator"></svg>
  <p id="studio-plain"></p>
  <div class="output-columns" style="margin-top:0.4rem">
    <div class="output-col stock-col"><h3>Pros</h3><ul id="studio-pros" class="pros-cons-list"></ul></div>
    <div class="output-col optin-col"><h3>Cons</h3><ul id="studio-cons" class="pros-cons-list"></ul></div>
  </div>
  <details id="studio-tech"><summary>Technical explanation</summary><p id="studio-tech-body" class="muted"></p></details>
</section>

<section class="card" id="share-card" aria-label="Offline setup sharing and safe import">
  <h2>Share Setup Offline (SAINT1) and Safe Import</h2>
  <p class="muted">Zero-internet sharing: encode this build as a compact checksummed SAINT1-... code with a scannable QR code. Stock weights stay default and every changes-output option stays explicit.</p>
  <label><input type="checkbox" id="share-hw-check"> Include my PC hardware specs (GPU/VRAM/RAM/OS)</label>
  <p class="muted" style="margin:0.3rem 0">Unchecked by default. Even when checked, Saint never includes file paths, usernames or hostnames.</p>
  <div class="ascend-actions" style="margin-top:0.4rem">
    <button type="button" id="share-generate-btn" class="secondary-btn">Generate SAINT1 Code &amp; QR</button>
    <button type="button" id="share-copy-btn" class="secondary-btn">Copy SAINT1 Code</button>
  </div>
  <textarea id="share-code-out" readonly placeholder="SAINT1-... code appears here"></textarea>
  <div id="share-qr-box"></div>
  <div class="proof-actions">
    <button type="button" id="share-dl-svg" class="secondary-btn">Download Shareable Proof Card (SVG)</button>
    <button type="button" id="share-dl-png" class="secondary-btn">Download Shareable Proof Card (PNG)</button>
  </div>
  <p id="share-status" class="muted" aria-live="polite"></p>

  <hr style="border:0;border-top:1px solid var(--line);margin:1.2rem 0">
  <h3>Import a SAINT1 Build (inspect only, never auto-applies)</h3>
  <p class="muted">Paste a friend's SAINT1-... code below. Saint verifies the checksum, runs anti-nuke checks and compares Imported Build vs Safe for Your Machine before anything touches your preview.</p>
  <textarea id="import-code-in" placeholder="Paste SAINT1-... code here"></textarea>
  <div class="ascend-actions">
    <button type="button" id="import-run-btn" class="secondary-btn">Inspect Imported Build</button>
  </div>
  <div id="import-result" class="hidden">
    <h3>Plain-English Build Inspector</h3>
    <pre id="import-plain-text"></pre>
    <h3>Imported Build vs Safe for Your Machine</h3>
    <table id="import-compare-table"><thead><tr><th>Setting</th><th>Imported Build</th><th>Safe for Your Machine</th></tr></thead><tbody id="import-compare-body"></tbody></table>
    <div id="import-confirm-wrap" style="margin-top:0.8rem">
      <label><input type="checkbox" id="import-confirm-check"> I confirm loading the Safe Auto-Adapted Build into my local preview (does not launch or save).</label>
    </div>
    <div id="import-output-confirm-wrap" class="hidden" style="margin-top:0.4rem">
      <label><input type="checkbox" id="import-output-confirm-check"> This build contains "changes output" options. I separately confirm that I understand and accept changed model output.</label>
    </div>
    <p><button type="button" id="import-load-preview-btn" class="secondary-btn" disabled>Load Safe Build into Preview</button></p>
    <p id="import-status" class="muted"></p>
  </div>
</section>
</div>

<nav class="expert-only" aria-label="Expert settings">
  <a href="#memory-card">Memory setting</a> |
  <a href="#basalt-knobs-card">Basalt knobs</a> |
  <a href="#gpu-card">GPU unlock advice</a> |
  <a href="#os-card">Operating system notes</a>
</nav>

<section class="card" id="hardware-card">
  <h2>Your hardware and models</h2>
  <div id="hardware">loading...</div>
</section>

<section class="card expert-only" id="os-card">
  <h2>Operating system</h2>
  <p class="muted">Saint detected this OS and explains per feature how Linux, Windows and macOS differ and why a feature may not work or may only warn. Advice only; nothing is changed.</p>
  <div id="os-panel">loading...</div>
</section>

<section class="card" id="plan-card">
  <h2>The guided plan</h2>
  <p class="muted">Advice only. Saint never installs, starts or stops anything; every change needs your explicit approval each time.</p>
  <div id="plan">loading...</div>
</section>

<section class="card expert-only" id="memory-card">
  <h2>Memory for Saint</h2>
  <p class="muted">One number: the most RAM Saint's engine launch may use. Saving asks for your confirmation and is logged with the old and new values; nothing else changes.</p>
  <div id="memory">loading...</div>
</section>

<section class="card expert-only" id="basalt-knobs-card">
  <h2>Basalt knobs</h2>
  <p class="muted">The same knobs the auto-tuner sweeps (saint-tuner tune basalt), as manual controls. Each save asks for your confirmation, validates against the safe range and is logged with the old and new values; every Basalt launch plan Saint prints then honors it. "reset to auto" hands the knob back to the engine and Saint defaults.</p>
  <div id="basalt-knobs">loading...</div>
</section>

<section class="card expert-only" id="bench-card">
  <h2>Benchmarks: base vs update 1 vs update 2</h2>
  <div id="bench">loading...</div>
</section>

<section class="card expert-only" id="profile-slow-card">
  <h2>Slow-spot review (existing measurements only)</h2>
  <p class="muted">Reads existing local bench summaries. It starts no profiler, GPU, server or model, creates no files, and does not infer a cause when measurements are missing.</p>
  <div id="profile-slow">loading...</div>
</section>

<section class="card expert-only" id="engine-catalog-card">
  <h2>Semi-trusted engine catalog (advice only)</h2>
  <p class="muted">Catalog entries retain their trust tier and changes-output labels. Saint never launches, downloads, installs or switches an engine.</p>
  <div id="engine-catalog">loading...</div>
</section>

<section class="card expert-only" id="roofline-card">
  <h2>Roofline and drafting break-even (advice only)</h2>
  <p class="muted">Enter values you already know. Blank inputs stay unknown. A spec-sheet GPU lookup is labeled as an estimate, not a measurement. Saint does not start a GPU, server or model.</p>
  <form id="roofline-form">
    <label>Active weight GiB per token <input name="active_gib" type="number" step="any"></label>
    <label>Memory bandwidth GB/s <input name="bandwidth_gbs" type="number" step="any"></label>
    <label>GPU name for spec-sheet lookup <input name="gpu" type="text"></label>
    <label>Your measured decode tok/s <input name="measured_tps" type="number" step="any"></label>
    <label>Draft acceptance <input name="acceptance" type="number" step="any" min="0" max="1"></label>
    <label>Draft cost <input name="draft_cost" type="number" step="any"></label>
    <label>Draft tokens per round <input name="draft_k" type="number" step="1" min="1" value="3"></label>
    <button type="submit">calculate advice</button>
  </form>
  <div id="roofline">loading...</div>
</section>

<section class="card expert-only" id="cliff-replay-card">
  <h2>Cliff log replay (report only, not accepted)</h2>
  <p class="danger">The real-log replay did not warn earlier than the current zram thresholds. Acceptance failed. Saint does not recommend the approach-rate early warning.</p>
  <p class="muted">Select a local log path to replay its existing samples. The log is read only; nothing is written. The replay itself is offline.</p>
  <form id="cliff-replay-form">
    <label>Local log path <input name="logfile" type="text" required></label>
    <button type="submit">replay log</button>
  </form>
  <div id="cliff-replay">No log replay requested.</div>
</section>

<section class="card expert-only" id="gpu-card">
  <h2>GPU unlock (opt-in, at your own risk)</h2>
  <div class="danger" id="gpu-warning">WARNING: changing GPU power limits and clock speeds can crash your system, cause overheating, void your warranty, and may damage hardware.</div>
  <div id="gpu-ownership">
    <p><b>Apache 2.0 Saint code: the saint-tuner gpu-unlock advisor and this page. They show details only and never use administrator privileges.</b></p>
    <p>External Linux kernel or driver patches are NOT Saint code and are NOT covered by Saint's Apache 2.0 license or its tests. You must find, review, trust and install any such kernel or driver patch on your own; Saint never downloads, installs or applies them.</p>
  </div>
  <p>
    <label><input type="checkbox" id="gpu-confirm">
    I understand the risk and I want to see the GPU unlock details.</label>
  </p>
  <div id="gpu-availability" class="muted"></div>
  <div id="gpu-commands" class="hidden"></div>
</section>

<section class="card expert-only" id="idle-card">
  <h2>Idle hardware (advice only)</h2>
  <p class="muted">Whether an idle integrated GPU, NPU, Optane drive or second GPU was found. Saint starts nothing, changes nothing and has not measured any speedup from them.</p>
  <div id="idle-hardware">loading...</div>
</section>

<section class="card expert-only" id="export-card">
  <h2>Export a result</h2>
  <p class="muted">Paste one measurement JSON. It is sanitized here (paths, hosts and secrets redacted) and shown back to you. Nothing is uploaded and no file is written.</p>
  <textarea id="export-input" placeholder='{"hardware": {...}, "engine": {...}, "model": {...}, "results": [...]}'></textarea>
  <p><button id="export-go" type="button">sanitize and preview</button></p>
  <pre id="export-out" class="hidden"></pre>
</section>

<div id="apply-modal" class="modal-backdrop hidden" role="dialog" aria-modal="true" aria-labelledby="apply-modal-title">
  <div class="modal-box">
    <h2 id="apply-modal-title">Confirm Apply</h2>
    <p>Nothing is applied silently. Confirming saves only the reviewed memory cap through Saint's logged memory setting. Model weights are never edited and no engine is started.</p>
    <p>New memory cap: <b id="apply-modal-cap">16.0 GiB</b></p>
    <label><input type="checkbox" id="apply-modal-check"> I explicitly confirm applying this memory cap.</label>
    <div class="modal-actions">
      <button type="button" id="apply-confirm-btn" disabled>Confirm Apply</button>
      <button type="button" id="apply-cancel-btn">Cancel</button>
    </div>
    <p id="apply-result" class="muted"></p>
  </div>
</div>

<footer class="muted">
  <p>Saint web UI, served locally only. Manual start; nothing is enabled on boot.</p>
</footer>

<script>
(function () {
  var root = document.documentElement;
  var VIEW_KEY = "saint-view";
  function rememberView(mode) {
    try { window.localStorage.setItem(VIEW_KEY, mode); } catch (e) {}
  }
  function recalledView() {
    try { return window.localStorage.getItem(VIEW_KEY); }
    catch (e) { return null; }
  }
  if (!root.dataset.theme) { root.dataset.theme = "dark"; }
  function setView(mode) {
    root.dataset.view = mode;
    rememberView(mode);
    document.getElementById("simple-view").setAttribute(
      "aria-pressed", mode === "simple" ? "true" : "false");
    document.getElementById("expert-view").setAttribute(
      "aria-pressed", mode === "expert" ? "true" : "false");
    if (planData) {
      document.getElementById("plan").innerHTML = drawPlan(planData);
    }
    if (window.saintBootAfterView) { window.saintBootAfterView(mode); }
  }
  document.getElementById("simple-view").addEventListener("click", function () {
    setView("simple");
  });
  document.getElementById("expert-view").addEventListener("click", function () {
    setView("expert");
  });
  document.getElementById("theme-toggle").addEventListener("click", function () {
    root.dataset.theme = (root.dataset.theme === "dark") ? "light" : "dark";
  });

  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function getJSON(url, target, draw) {
    fetch(url).then(function (r) { return r.json(); }).then(function (d) {
      document.getElementById(target).innerHTML = draw(d);
    }).catch(function (e) {
      document.getElementById(target).textContent = "could not load: " + e;
    });
  }

  function layHtml(lay) {
    if (!lay) { return ""; }
    return "<ul class=\"muted\"><li><b>what:</b> " + esc(lay.what) + "</li>" +
      "<li><b>pros:</b> " + esc(lay.pros) + "</li>" +
      "<li><b>cons:</b> " + esc(lay.cons) + "</li>" +
      "<li><b>who:</b> " + esc(lay.who) + "</li></ul>";
  }

  getJSON("/api/hardware-and-models", "hardware", function (d) {
    var hw = d.hardware || {};
    var out = "<p>GPU: <b>" + esc(hw.gpu_name || "no NVIDIA GPU data") + "</b>" +
      (hw.vram_total_mib ? " (" + (hw.vram_total_mib / 1024).toFixed(1) + " GiB VRAM)" : "") +
      " &middot; RAM: " + (hw.ram_total_mib ? (hw.ram_total_mib / 1024).toFixed(1) + " GiB" : "unknown") + "</p>";
    if (!d.models || !d.models.length) {
      return out + "<p class=\"muted\">No model files found in the searched folders.</p>";
    }
    out += "<table><tr><th>model</th><th>size</th><th>format</th><th>source</th><th>fit</th></tr>";
    d.models.forEach(function (m) {
      out += "<tr><td>" + esc(m.label) + "</td><td>" + esc(m.size_human) + "</td><td>" +
        esc(m.format) + "</td><td>" + esc(m.source) + "</td><td><span class=\"pill\">" +
        esc(m.fit.verdict) + "</span></td></tr>";
    });
    return out + "</table>";
  });

  getJSON("/api/os", "os-panel", function (d) {
    var s = d.sensor || {};
    var out = "<p>detected OS: <b>" + esc(s.os || "unknown") + "</b>" +
      " &middot; chip: " + esc(s.chip || "unknown") +
      " &middot; GPU backend: " + esc(s.gpu_backend || "unknown") + "</p>";
    out += "<pre class=\"muted os-notes\">" + esc((d.notes || []).join("\n")) + "</pre>";
    return out;
  });

  var planData = null;
  function drawPlan(d) {
    if (!d.actions || !d.actions.length) { return "<p class=\"muted\">No plan steps.</p>"; }
    var out = "<ol>";
    d.actions.forEach(function (a) {
      out += "<li><b>" + esc(a.title) + "</b>" +
        (a.what ? "<p>" + esc(a.what) + "</p>" : "");
      if (a.why) {
        out += "<p><b>Why it helps:</b> " + esc(a.why) + "</p>";
      }
      if (a.plain) {
        out += "<p>" + esc(a.plain).replace(/\n/g, "<br>") + "</p>";
      }
      if (a.pros || a.cons || a.who) {
        out += "<details><summary>Why this step?</summary><ul class=\"muted\">" +
          (a.pros ? "<li><b>Good:</b> " + esc(a.pros) + "</li>" : "") +
          (a.cons ? "<li><b>Trade-off:</b> " + esc(a.cons) + "</li>" : "") +
          (a.who ? "<li><b>For:</b> " + esc(a.who) + "</li>" : "") +
          "</ul></details>";
      }
      var technical = typeof a.technical === "string" && a.technical.trim()
        ? a.technical : "technical detail is not written yet";
      out += "<details><summary>Technical detail</summary><p class=\"muted\">" +
        esc(technical) + "</p></details>";
      if (a.command || a.expert) {
        out += "<div class=\"expert-only\"><b>Expert details</b>";
        if (a.command) {
          out += "<p>Command (you run it; Saint never does): <code>" +
            esc(a.command) + "</code></p>";
        }
        if (a.expert) {
          out += "<p>" + esc(a.expert) + "</p>";
        }
        out += "</div>";
      }
      out += "</li>";
    });
    return out + "</ol>";
  }
  getJSON("/api/plan", "plan", function (d) {
    planData = d;
    return drawPlan(d);
  });
  setView(recalledView() === "expert" ? "expert" : "simple");

  function fmtG(x) {
    return (Math.round(Number(x) * 100) / 100).toString();
  }

  var memView = null;

  function memSegs(v) {
    var snap = memView.snapshot;
    var total = snap.total_gib;
    var sys = Math.max(0, snap.system_and_apps_gib || 0);
    var tmp = Math.max(0, snap.tmpfs_held_gib || 0);
    if (tmp <= 0.1) { sys += tmp; tmp = 0; }
    var room = Math.max(0, total - sys - tmp);
    var saint = Math.min(Math.max(0, v), room);
    var kept = Math.max(0, room - saint);
    var parts = [{label: "system and apps", cls: "mem-sys", gib: sys}];
    if (tmp > 0.1) { parts.push({label: "/tmp", cls: "mem-tmp", gib: tmp}); }
    parts.push({label: "Saint can use", cls: "mem-saint", gib: saint});
    parts.push({label: "kept free for your desktop", cls: "mem-free", gib: kept});
    return parts;
  }

  function refreshMemoryBar(v) {
    var total = memView.snapshot.total_gib;
    var parts = memSegs(v);
    var bar = "";
    parts.forEach(function (s) {
      bar += "<div class=\"" + s.cls + "\" style=\"width:" + (s.gib / total * 100) +
        "%\" title=\"" + esc(s.label) + ": " + fmtG(s.gib) + " GiB\"></div>";
    });
    document.getElementById("membar").innerHTML = bar;
    var leg = "";
    parts.forEach(function (s) {
      leg += "<div><span class=\"sw " + s.cls + "\"></span>" + esc(s.label) +
        ": " + fmtG(s.gib) + " GiB</div>";
    });
    document.getElementById("memlegend").innerHTML = leg;
    document.getElementById("mem-val").textContent = fmtG(v);
    var w = document.getElementById("mem-warning");
    if (v > memView.safe_max_gib) {
      w.textContent = "warning: " + memView.warning_text;
      w.classList.remove("hidden");
    } else {
      w.classList.add("hidden");
    }
  }

  function drawMemory(d) {
    memView = d;
    var sl = d.slider;
    var out = "<p>your RAM: <b>" + fmtG(d.snapshot.total_gib) + " GiB</b>";
    if (d.snapshot.available_gib !== null && d.snapshot.available_gib !== undefined) {
      out += ", " + fmtG(d.snapshot.available_gib) + " GiB available right now";
    }
    out += "</p>";
    out += "<div class=\"membar\" id=\"membar\"></div>";
    out += "<div class=\"memlegend\" id=\"memlegend\"></div>";
    var safePct = (d.safe_max_gib - sl.min_gib) / (sl.max_gib - sl.min_gib) * 100;
    out += "<input type=\"range\" id=\"mem-slider\" min=\"" + sl.min_gib +
      "\" max=\"" + sl.max_gib + "\" step=\"" + sl.step_gib +
      "\" value=\"" + d.cap_gib + "\">";
    out += "<div class=\"memtrack\" style=\"background: linear-gradient(to right, var(--gold-soft) " +
      safePct + "%, var(--danger-line) " + safePct + "%);\">";
    function tick(v, label) {
      var pct = (v - sl.min_gib) / (sl.max_gib - sl.min_gib) * 100;
      return "<span class=\"memtick\" style=\"left:" + pct + "%\">" +
        esc(label) + " " + fmtG(v) + "</span>";
    }
    out += tick(d.recommended_gib, "recommended") +
      tick(d.safe_max_gib, "safe max") +
      tick(d.hard_ceiling_gib, "hard ceiling");
    out += "</div>";
    out += "<p>chosen size: <b><span id=\"mem-val\"></span> GiB</b> &middot; " +
      "recommended " + fmtG(d.recommended_gib) + " GiB &middot; safe max " +
      fmtG(d.safe_max_gib) + " GiB &middot; hard ceiling " +
      fmtG(d.hard_ceiling_gib) + " GiB (the most Saint allows)</p>";
    out += "<p id=\"mem-saved\">" +
      (d.saved_gib === null ?
        "current saved setting: none (the recommended size is used)" :
        "current saved setting: " + fmtG(d.saved_gib) + " GiB") + "</p>";
    out += "<p class=\"memwarn hidden\" id=\"mem-warning\"></p>";
    out += "<p class=\"muted\">" + esc(d.going_higher) + "</p>";
    out += "<p><button id=\"mem-save\" type=\"button\">save this size</button> " +
      "<span class=\"muted\" id=\"mem-save-out\"></span></p>";
    if (d.models_what_fits && d.models_what_fits.length) {
      out += "<h3>What fits at this size</h3><ul>";
      d.models_what_fits.forEach(function (f) {
        var bits = ["in VRAM " + (f.experts_vram_gib === null ? "unknown" : fmtG(f.experts_vram_gib) + " GiB"),
                    "in RAM " + (f.experts_ram_gib === null ? "unknown" : fmtG(f.experts_ram_gib) + " GiB"),
                    "on disk " + (f.experts_disk_gib === null ? "unknown" : fmtG(f.experts_disk_gib) + " GiB")];
        out += "<li><b>" + esc(f.model || "model") + "</b>" +
          (f.label ? " <span class=\"pill\">" + esc(f.label) + "</span>" : "") +
          "<br>" + esc(bits.join(", ")) +
          (f.placement_basis ? " <span class=\"muted\">(" + esc(f.placement_basis) + ")</span>" : "");
        if (f.speed_tps !== null && f.speed_tps !== undefined) {
          out += "<br>speed: " + esc(f.speed_tps) + " tok/s <span class=\"muted\">(" +
            esc(f.speed_basis) + ")</span>";
        }
        (f.notes || []).forEach(function (n) {
          out += "<br><span class=\"muted\">" + esc(n) + "</span>";
        });
        out += "</li>";
      });
      out += "</ul>";
    }
    out += layHtml(d.lay);
    return out;
  }

  fetch("/api/memory").then(function (r) { return r.json(); }).then(function (d) {
    if (!d.ok) { document.getElementById("memory").textContent = "could not load: " + d.error; return; }
    document.getElementById("memory").innerHTML = drawMemory(d);
    refreshMemoryBar(d.cap_gib);
    document.getElementById("mem-slider").addEventListener("input", function (ev) {
      refreshMemoryBar(parseFloat(ev.target.value));
    });
    document.getElementById("mem-save").addEventListener("click", function () {
      var v = parseFloat(document.getElementById("mem-slider").value);
      var oldTxt = memView.saved_gib === null ?
        "none (recommended " + fmtG(memView.recommended_gib) + " GiB is used)" :
        fmtG(memView.saved_gib) + " GiB";
      if (!window.confirm("Save memory for Saint?\n\nold: " + oldTxt +
          "\nnew: " + fmtG(v) + " GiB\n\nEvery launch plan Saint prints will " +
          "use this size. The change is logged and reversible.")) { return; }
      fetch("/api/memory", {method: "POST",
        body: JSON.stringify({cap_gib: v, confirm: true}),
        headers: {"Content-Type": "application/json"}})
        .then(function (r) { return r.json(); }).then(function (res) {
          var el = document.getElementById("mem-save-out");
          if (res.ok) {
            memView.saved_gib = res.change.new_cap_gib;
            el.textContent = "saved " + fmtG(res.change.new_cap_gib) + " GiB (was " +
              (res.change.old_cap_gib === null ? "none" : fmtG(res.change.old_cap_gib) + " GiB") +
              "); logged in " + res.change.log_path;
            document.getElementById("mem-saved").textContent =
              "current saved setting: " + fmtG(res.change.new_cap_gib) + " GiB";
          } else {
            el.textContent = "not saved: " + res.error;
          }
        }).catch(function (e) {
          document.getElementById("mem-save-out").textContent = "request failed: " + e;
        });
    });
  }).catch(function (e) {
    document.getElementById("memory").textContent = "could not load: " + e;
  });

  function drawKnobs(d) {
    var out = "<table><tr><th>knob</th><th>current</th><th>auto</th><th>engine default</th>" +
      "<th>safe range</th><th>label</th><th>set</th></tr>";
    (d.knobs || []).forEach(function (k) {
      var id = "knob-" + k.name;
      out += "<tr><td><b>" + esc(k.name) + "</b> <span class=\"muted\">" + esc(k.flag) + "</span>" +
        "<br><span class=\"muted\">" + esc(k.explain.what) + "</span>" +
        "<details class=\"muted\"><summary>pros / cons / who</summary>" +
        "<b>pros:</b> " + esc(k.explain.pros) + "<br><b>cons:</b> " + esc(k.explain.cons) +
        "<br><b>who:</b> " + esc(k.explain.who) + "</details></td>" +
        "<td><b>" + esc(k.current) + "</b>" + (k.current_is_auto ? " <span class=\"muted\">(auto)</span>" : "") + "</td>" +
        "<td>" + esc(k.auto) + "</td><td>" + esc(k.engine_default) + "</td>" +
        "<td>" + esc(k.safe_range) + "</td>" +
        "<td><span class=\"pill\">" + esc(k.label) + "</span></td>" +
        "<td><input type=\"text\" id=\"" + id + "\" size=\"8\" placeholder=\"value\">" +
        " <button type=\"button\" data-knob=\"" + esc(k.name) + "\" class=\"knob-save\">save</button>" +
        " <button type=\"button\" data-knob=\"" + esc(k.name) + "\" class=\"knob-reset\">reset to auto</button></td></tr>";
    });
    out += "</table><p class=\"muted\" id=\"knob-save-out\"></p>";
    return out;
  }

  function knobPost(name, value, done) {
    fetch("/api/basalt-knobs", {method: "POST",
      body: JSON.stringify({knob: name, value: value, confirm: true}),
      headers: {"Content-Type": "application/json"}})
      .then(function (r) { return r.json(); }).then(done)
      .catch(function (e) {
        document.getElementById("knob-save-out").textContent = "request failed: " + e;
      });
  }

  fetch("/api/basalt-knobs").then(function (r) { return r.json(); }).then(function (d) {
    if (!d.ok) { document.getElementById("basalt-knobs").textContent = "could not load: " + d.error; return; }
    document.getElementById("basalt-knobs").innerHTML = drawKnobs(d);
    function refresh() {
      fetch("/api/basalt-knobs").then(function (r) { return r.json(); }).then(function (d2) {
        if (d2.ok) { document.getElementById("basalt-knobs").innerHTML = drawKnobs(d2); wire(); }
      });
    }
    function wire() {
      Array.prototype.forEach.call(document.querySelectorAll(".knob-save"), function (btn) {
        btn.addEventListener("click", function () {
          var name = btn.getAttribute("data-knob");
          var raw = document.getElementById("knob-" + name).value;
          if (!raw) { document.getElementById("knob-save-out").textContent = "type a value first (validated against the safe range)"; return; }
          if (!window.confirm("Save Basalt knob " + name + " = " + raw + "?\n\nThe change is validated against the safe range, logged with the old and new values, and every Basalt launch plan Saint prints will honor it.")) { return; }
          knobPost(name, raw, function (res) {
            var el = document.getElementById("knob-save-out");
            if (res.ok) { el.textContent = "saved " + name + " = " + raw + " (logged in " + res.change.log_path + ")"; refresh(); }
            else { el.textContent = "not saved: " + res.error; }
          });
        });
      });
      Array.prototype.forEach.call(document.querySelectorAll(".knob-reset"), function (btn) {
        btn.addEventListener("click", function () {
          var name = btn.getAttribute("data-knob");
          if (!window.confirm("Reset Basalt knob " + name + " to auto?\n\nLogged like every change; the engine and Saint defaults apply again.")) { return; }
          knobPost(name, null, function (res) {
            var el = document.getElementById("knob-save-out");
            if (res.ok) { el.textContent = name + " is back to auto (logged in " + res.change.log_path + ")"; refresh(); }
            else { el.textContent = "not reset: " + res.error; }
          });
        });
      });
    }
    wire();
  }).catch(function (e) {
    document.getElementById("basalt-knobs").textContent = "could not load: " + e;
  });

  getJSON("/api/benchmarks", "bench", function (d) {
    var out = "<p class=\"muted\">" + esc(d.machine) + "</p>" +
      "<table><tr><th>bar</th><th>decode tok/s</th><th>long prefill tok/s</th><th>time to answer</th><th>same output</th></tr>";
    (d.rows || []).forEach(function (r) {
      out += "<tr><td>" + esc(r.bar) + "</td><td>" +
        (r.decode_tps === null ? "unknown" : esc(r.decode_tps)) + "</td><td>" +
        (r.long_prefill_tps === null ? "unknown" : esc(r.long_prefill_tps)) + "</td><td>" +
        ((r.tta_s === null || r.tta_s === undefined) ? "not measured" : esc(r.tta_s) + " s") + "</td><td>" +
        (r.identical_output === null ? "n/a" : (r.identical_output ? "yes" : "no")) + "</td></tr>";
    });
    out += "</table><p class=\"muted\">" + esc(d.note || "") +
      " Time to answer is the wall-clock seconds to a finished answer; it is shown next to tok/s where the run folders have the data, and the older windows did not record it. Sources: " +
      esc((d.sources || []).join("; ")) + "</p>";
    if (d.advice_rows && d.advice_rows.length) {
      out += "<h3>Verified advice (measured on this machine)</h3><ul>";
      d.advice_rows.forEach(function (r) {
        out += "<li><b>" + esc(r.title) + "</b> [" + esc(r.label) + "]" +
          (r.changes_output ? " <span class=\"pill\">changes output</span>" : "") +
          "<br>" + esc(r.text) +
          "<br><span class=\"muted\">source: " + esc(r.source) + "</span></li>";
      });
      out += "</ul>";
    }
    return out;
  });

  getJSON("/api/profile-slow", "profile-slow", function (d) {
    if (!d.ok) { return "<p>could not load: " + esc(d.error) + "</p>"; }
    return "<pre>" + esc(d.text || "") + "</pre>";
  });

  getJSON("/api/engine-catalog", "engine-catalog", function (d) {
    if (!d.ok) { return "<p>could not load: " + esc(d.error) + "</p>"; }
    return "<pre>" + esc(d.text || "") + "</pre>";
  });

  function runRoofline(query) {
    var target = document.getElementById("roofline");
    target.textContent = "calculating advice...";
    var suffix = query.toString();
    fetch("/api/roofline" + (suffix ? "?" + suffix : ""))
      .then(function (r) { return r.json(); }).then(function (d) {
        target.textContent = d.ok ? d.text : "could not calculate: " + d.error;
      }).catch(function (e) { target.textContent = "request failed: " + e; });
  }
  runRoofline(new URLSearchParams());
  document.getElementById("roofline-form").addEventListener("submit", function (ev) {
    ev.preventDefault();
    var query = new URLSearchParams();
    Array.prototype.forEach.call(ev.target.elements, function (field) {
      if (field.name && field.value !== "") { query.set(field.name, field.value); }
    });
    runRoofline(query);
  });

  document.getElementById("cliff-replay-form").addEventListener("submit", function (ev) {
    ev.preventDefault();
    var path = ev.target.elements.logfile.value;
    var target = document.getElementById("cliff-replay");
    target.textContent = "replaying read-only log...";
    fetch("/api/cliff-replay?logfile=" + encodeURIComponent(path))
      .then(function (r) { return r.json(); }).then(function (d) {
        target.textContent = d.ok ? JSON.stringify(d, null, 2) : "could not replay: " + d.error;
      }).catch(function (e) { target.textContent = "request failed: " + e; });
  });

  getJSON("/api/gpu-unlock", "gpu-warning", function (d) {
    document.getElementById("gpu-ownership").innerHTML =
      "<p><b>" + esc(d.ownership.saint_code) + "</b></p><p>" + esc(d.ownership.external) + "</p>";
    var avail = d.availability || {status: "unknown", lines: []};
    var availBox = document.getElementById("gpu-availability");
    var availHtml = "";
    if (avail.status !== "available") {
      availHtml = "<p><b>" + (avail.status === "unavailable" ?
        "gpu-unlock is not available here." :
        "Saint could not confirm support on this machine, so it will not recommend this.") + "</b></p>";
    }
    availBox.innerHTML = availHtml + "<p>" + (avail.lines || []).map(esc).join("<br>") + "</p>";
    var box = document.getElementById("gpu-commands");
    var confirm = document.getElementById("gpu-confirm");
    if (avail.status !== "available") { confirm.disabled = true; }
    confirm.addEventListener("change", function (ev) {
      if (!ev.target.checked) { box.classList.add("hidden"); return; }
      var html = "<p><b>Safety net if a change does not work out:</b></p><ul>";
      (d.safety_net || []).forEach(function (line) {
        html += "<li>" + esc(line) + "</li>";
      });
      html += "</ul>";
      html += "<p class=\"muted\"><b>How to proceed:</b> Open <code>saint-tuner cli-ui</code> and choose GPU unlock. Saint asks yes or no for each GPU and for each part that can be updated: power limit, core clock, and memory clock. Saint never uses administrator privileges and never changes memory clock, voltage, or firmware.</p>";
      html += "<p class=\"muted\">" + esc(d.no_measured_speedup || "") + "</p>";
      box.innerHTML = html;
      box.classList.remove("hidden");
    });
    return "<span>" + esc(d.warning) + "</span>";
  });

  getJSON("/api/idle-hardware", "idle-hardware", function (d) {
    var out = "<p class=\"muted\">" + esc(d.os_note || "") + "</p><ul>";
    (d.items || []).forEach(function (it) {
      var label = it.status === "detected" ? "detected" :
        (it.status === "not_detected" ? "not detected" : "could not confirm");
      out += "<li><b>" + esc(it.title) + ":</b> " + label;
      if (it.detail) { out += "<br>" + esc(it.detail); }
      if (it.status === "detected") {
        out += "<br><b>could be used for:</b> " + esc(it.could_be_used_for) +
          "<br><b>caution:</b> " + esc(it.caution) +
          "<br><b>speedup:</b> " + esc(it.speedup);
      } else if (it.status === "unknown") {
        out += "<br>Not recommended: unknown means unavailable.";
      }
      out += "</li>";
    });
    return out + "</ul>";
  });

  document.getElementById("export-go").addEventListener("click", function () {
    var out = document.getElementById("export-out");
    var text = document.getElementById("export-input").value;
    fetch("/api/export-results", {method: "POST", body: text,
      headers: {"Content-Type": "application/json"}}).then(function (r) {
      return r.json();
    }).then(function (d) {
      out.classList.remove("hidden");
      out.textContent = d.ok ? JSON.stringify(d.bundle, null, 2) : ("error: " + d.error);
    }).catch(function (e) {
      out.classList.remove("hidden");
      out.textContent = "request failed: " + e;
    });
  });
})();

(function () {
  var ASSETS = __SAINT_ASSETS_JSON__;
  var root = document.documentElement;
  var PAL = ASSETS.PALETTE, LAT = ASSETS.LATTICE;
  var CORNER = ASSETS.BORDER_CORNER_28X28, HORIZ = ASSETS.BORDER_HORIZ_64X28;
  var AMAP = ASSETS.ANGEL_MAP, ACOLS = ASSETS.ANGEL_COLS, AROWS = ASSETS.ANGEL_ROWS;
  var BAYER4 = [[0,8,2,10],[12,4,14,6],[3,11,1,9],[15,7,13,5]];

  function escHtml(s) {
    return String(s == null ? "" : s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }
  function hexRgb(hex) {
    var h = String(hex || "#000000").replace("#", "");
    return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
  }

  var borderCanvas = document.getElementById("orthodox-dither-border");
  var bctx = borderCanvas.getContext("2d");
  var lastBorderMs = 0;
  var cCrimson = hexRgb(PAL.crimson), cGold = hexRgb(PAL.gold), cInk = hexRgb(PAL.ink);
  var reduceMotionQuery = (window.matchMedia ? window.matchMedia("(prefers-reduced-motion: reduce)") : null);
  function prefersReducedMotion() { return !!(reduceMotionQuery && reduceMotionQuery.matches); }
  var borderCache = { w: 0, h: 0, light: null, img: null, stripMasks: null, stripOffsets: null };

  function borderBitAt(x, y, w, h, B) {
    if (x < B && y < B) { return CORNER[y].charAt(x) === "1" ? 1 : 0; }
    if (x >= w - B && y < B) { return CORNER[y].charAt(w - 1 - x) === "1" ? 1 : 0; }
    if (x < B && y >= h - B) { return CORNER[h - 1 - y].charAt(x) === "1" ? 1 : 0; }
    if (x >= w - B && y >= h - B) { return CORNER[h - 1 - y].charAt(w - 1 - x) === "1" ? 1 : 0; }
    if (y < B) { return HORIZ[y].charAt(((x - B) % 64 + 64) % 64) === "1" ? 1 : 0; }
    if (y >= h - B) { return HORIZ[h - 1 - y].charAt(((x - B) % 64 + 64) % 64) === "1" ? 1 : 0; }
    if (x < B) { return HORIZ[x].charAt(((y - B) % 64 + 64) % 64) === "1" ? 1 : 0; }
    return HORIZ[w - 1 - x].charAt(((y - B) % 64 + 64) % 64) === "1" ? 1 : 0;
  }

  function ensureBorderCache(w, h, B, light) {
    if (borderCache.img && borderCache.w === w && borderCache.h === h && borderCache.light === light) {
      return;
    }
    var rects = [
      [0, 0, w, B], [0, h - B, w, h], [0, B, B, h - B], [w - B, B, w, h - B]
    ];
    var masks = [], offsets = [], total = 0;
    for (var r = 0; r < rects.length; r++) {
      var rc = rects[r], sw = rc[2] - rc[0], sh = rc[3] - rc[1];
      var m = new Uint8Array(sw * sh);
      for (var yy = 0; yy < sh; yy++) {
        for (var xx = 0; xx < sw; xx++) {
          m[yy * sw + xx] = borderBitAt(rc[0] + xx, rc[1] + yy, w, h, B);
        }
      }
      offsets.push({ rect: rc, mask: m, base: total, stride: sw });
      total += sw * sh;
      masks.push(m);
    }
    var packed = new ImageData(w, h);
    var data = packed.data, i;
    for (i = 0; i < w * h; i++) { data[i * 4 + 3] = 0; }
    for (var r = 0; r < rects.length; r++) {
      var rr = rects[r];
      for (var ry = rr[1]; ry < rr[3]; ry++) {
        for (var rx = rr[0]; rx < rr[2]; rx++) {
          data[(ry * w + rx) * 4 + 3] = 255;
        }
      }
    }
    borderCache = { w: w, h: h, B: B, light: light, img: packed, strips: offsets, band: (light ? [0xe8, 0xe1, 0xd3] : [0x24, 0x20, 0x1d]) };
  }

  function drawDitherBorder(now) {
    if (prefersReducedMotion()) { now = 0; }
    if (now - lastBorderMs < 80 || document.hidden) { return; }
    lastBorderMs = now;
    var w = window.innerWidth, h = window.innerHeight;
    if (borderCanvas.width !== w || borderCanvas.height !== h) {
      borderCanvas.width = w; borderCanvas.height = h;
    }
    var B = 28;
    if (w <= 2 * B || h <= 2 * B) { return; }
    var light = root.dataset.theme === "light";
    ensureBorderCache(w, h, B, light);
    var data = borderCache.img.data, band = borderCache.band;
    function put(x, y, rgb) {
      var i = (y * w + x) * 4;
      data[i] = rgb[0]; data[i + 1] = rgb[1]; data[i + 2] = rgb[2]; data[i + 3] = 255;
    }
    for (var s = 0; s < borderCache.strips.length; s++) {
      var st = borderCache.strips[s], rc = st.rect, m = st.mask;
      for (var y = rc[1], yy = 0; y < rc[3]; y++, yy++) {
        for (var x = rc[0], xx = 0; x < rc[2]; x++, xx++) {
          if (m[yy * st.stride + xx] === 1) {
            var th = (BAYER4[y & 3][x & 3] + 0.5) / 16.0;
            var wave = 0.5 + 0.5 * Math.sin((x + y) * 0.05 - now * 0.0016);
            var v = 0.62 * th + 0.38 * wave;
            put(x, y, v < 0.34 ? cCrimson : (v < 0.70 ? cGold : cInk));
          } else {
            put(x, y, band);
          }
        }
      }
    }
    bctx.putImageData(borderCache.img, 0, 0);
  }

  var angelCanvas = document.getElementById("angel-emblem-canvas");
  var actx = angelCanvas.getContext("2d");
  var logicalW = ACOLS * LAT.px, logicalH = AROWS * LAT.py;
  var brightDots = [], midDots = [], latticeDots = [], dust = [], specks = [];
  var seed = 0x5a17;
  function rand() { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; }
  var yOffset = LAT.dim_dy + LAT.r_big + 1;
  for (var r = 0; r < AROWS; r++) {
    for (var c = 0; c < ACOLS; c++) {
      var ch = AMAP[r] ? AMAP[r].charAt(c) : " ";
      var x = c * LAT.px + LAT.px * 0.5;
      var yBig = r * LAT.py + (LAT.py - yOffset) * 0.5;
      var yDim = yBig + yOffset;
      latticeDots.push({x: x, y: yDim, hasBig: ch !== " "});
      if (ch === "#" || ch === "@") {
        brightDots.push({x: x, y: yBig, row: r, col: c, core: ch === "@"});
      } else if (ch === ".") {
        midDots.push({x: x, y: yBig, row: r, col: c});
      }
    }
  }
  for (var d = 0; d < 220; d++) {
    var leftSide = rand() < 0.5;
    dust.push({
      x: leftSide ? rand() * logicalW * 0.3 : logicalW * (0.7 + 0.3 * rand()),
      y: rand() * logicalH * 0.62,
      r: 0.65 + rand() * 1.25, speed: 5 + rand() * 14, phase: rand() * 6.283
    });
  }
  for (var s = 0; s < 12; s++) {
    specks.push({
      x: logicalW * (0.06 + 0.88 * rand()), y: rand() * logicalH,
      r: 1.5 + rand() * 1.5, speed: 18 + rand() * 26, phase: rand() * 6.283
    });
  }
  var ANGEL_WAVE_HEX = ["#F5C666", "#DA9244", "#BA56D6", "#52D4E0"];
  var ANGEL_RAMP = [];
  for (var stop = 0; stop < ANGEL_WAVE_HEX.length; stop++) {
    var hexA = ANGEL_WAVE_HEX[stop], hexB = ANGEL_WAVE_HEX[(stop + 1) % ANGEL_WAVE_HEX.length];
    var rA = parseInt(hexA.slice(1, 3), 16), gA = parseInt(hexA.slice(3, 5), 16), bA = parseInt(hexA.slice(5, 7), 16);
    var rB = parseInt(hexB.slice(1, 3), 16), gB = parseInt(hexB.slice(3, 5), 16), bB = parseInt(hexB.slice(5, 7), 16);
    for (var stepIdx = 0; stepIdx < 64; stepIdx++) {
      var mix = stepIdx / 64;
      var rr = Math.round(rA + (rB - rA) * mix);
      var gg = Math.round(gA + (gB - gA) * mix);
      var bb = Math.round(bA + (bB - bA) * mix);
      ANGEL_RAMP.push("rgb(" + rr + "," + gg + "," + bb + ")");
    }
  }
  var waveOriginX = logicalW * 0.47, waveOriginY = logicalH * 0.52;
  var waveDots = brightDots.concat(midDots, latticeDots);
  for (var wd = 0; wd < waveDots.length; wd++) {
    var wdx = waveDots[wd].x - waveOriginX, wdy = waveDots[wd].y - waveOriginY;
    waveDots[wd].waveDist = Math.sqrt(wdx * wdx + wdy * wdy);
    waveDots[wd].waveAngle = Math.atan2(wdy, wdx);
  }
  function angelWaveColor(p, now, shift) {
    var phase = p.waveDist / (logicalW * 0.56) - now * 0.00022 + shift +
      0.09 * Math.sin(p.waveAngle * 3 + now * 0.00045);
    phase -= Math.floor(phase);
    return ANGEL_RAMP[Math.floor(phase * ANGEL_RAMP.length) % ANGEL_RAMP.length];
  }
  function resizeAngel() {
    var dpr = window.devicePixelRatio || 1;
    angelCanvas.width = Math.round(logicalW * dpr);
    angelCanvas.height = Math.round(logicalH * dpr);
    actx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  resizeAngel();
  window.addEventListener("resize", resizeAngel);

  function drawAngel(now) {
    actx.fillStyle = "#161616";
    actx.fillRect(0, 0, logicalW, logicalH);
    var i, p, pulse, color;
    actx.shadowBlur = 0;
    for (i = 0; i < latticeDots.length; i++) {
      p = latticeDots[i];
      actx.fillStyle = angelWaveColor(p, now, 0.18);
      actx.globalAlpha = p.hasBig ? 0.3 + 0.08 * (0.5 + 0.5 * Math.sin(now * 0.001 + i)) : 0.16;
      actx.beginPath(); actx.arc(p.x, p.y, LAT.r_dim * 0.72, 0, 6.2832); actx.fill();
    }
    actx.shadowBlur = 4;
    for (i = 0; i < midDots.length; i++) {
      p = midDots[i];
      pulse = 0.5 + 0.5 * Math.sin(6.2832 * (p.waveDist / (logicalW * 0.38) - now * 0.0003) + p.waveAngle);
      color = angelWaveColor(p, now, 0);
      actx.fillStyle = color;
      actx.shadowColor = color;
      actx.globalAlpha = 0.58 + 0.34 * pulse;
      actx.beginPath(); actx.arc(p.x, p.y, LAT.r_dim * (1.02 + 0.34 * pulse), 0, 6.2832); actx.fill();
    }
    actx.shadowBlur = 10;
    for (i = 0; i < brightDots.length; i++) {
      p = brightDots[i];
      pulse = 0.5 + 0.5 * Math.sin(6.2832 * (p.waveDist / (logicalW * 0.42) - now * 0.00028) + p.waveAngle * 0.7);
      color = angelWaveColor(p, now, 0);
      actx.fillStyle = color;
      actx.shadowColor = color;
      actx.globalAlpha = (p.core ? 0.9 : 0.82) + 0.08 * pulse;
      actx.beginPath(); actx.arc(p.x, p.y, LAT.r_big * (0.92 + 0.1 * pulse + (p.core ? 0.04 : 0)), 0, 6.2832); actx.fill();
    }
    actx.shadowBlur = 0;
    actx.globalAlpha = 1;
    for (i = 0; i < dust.length; i++) {
      p = dust[i];
      var dy = (p.y - (now * 0.001) * p.speed) % (logicalH * 0.62);
      if (dy < 0) { dy += logicalH * 0.62; }
      actx.globalAlpha = 0.22 + 0.34 * (0.5 + 0.5 * Math.sin(now * 0.0015 + p.phase));
      actx.fillStyle = ANGEL_WAVE_HEX[i % ANGEL_WAVE_HEX.length];
      actx.beginPath(); actx.arc(p.x + 3 * Math.sin(now * 0.0008 + p.phase), dy, p.r, 0, 6.2832); actx.fill();
    }
    actx.shadowBlur = 5;
    for (i = 0; i < specks.length; i++) {
      p = specks[i];
      var sy = (p.y - (now * 0.001) * p.speed) % logicalH;
      if (sy < 0) { sy += logicalH; }
      actx.globalAlpha = 0.55 + 0.4 * Math.sin(now * 0.002 + p.phase);
      actx.fillStyle = "#DC143C";
      actx.shadowColor = "#DC143C";
      actx.beginPath(); actx.arc(p.x + 12 * Math.sin(now * 0.0007 + p.phase), sy, p.r, 0, 6.2832); actx.fill();
    }
    actx.shadowBlur = 0;
    actx.globalAlpha = 1;
  }

  var knotCanvas = document.getElementById("celtic-knot-bar");
  var kctx = knotCanvas.getContext("2d");
  var KNOTS = 16;
  var knotTarget = 0.0, knotCurrent = 0.0;
  var weaveRank = [];
  for (var k = 0; k < KNOTS; k++) { weaveRank.push(k); }

  function ellipsePath(ctx, x, y, rx, ry) {
    ctx.beginPath();
    if (ctx.ellipse) { ctx.ellipse(x, y, rx, ry, 0, 0, Math.PI * 2); }
    else { ctx.arc(x, y, Math.max(rx, ry), 0, Math.PI * 2); }
  }

  function drawKnotSegment(x, cy, bg, prog, now) {
    var partial = prog < 1;
    kctx.lineCap = "round";
    ellipsePath(kctx, x, cy, 25, 14);
    kctx.strokeStyle = PAL.gold; kctx.lineWidth = 6; kctx.stroke();
    ellipsePath(kctx, x, cy, 13, 25);
    kctx.strokeStyle = PAL.crimson; kctx.lineWidth = 6; kctx.stroke();
    if (!partial) {
      kctx.save();
      ellipsePath(kctx, x, cy, 13, 25);
      kctx.setLineDash([9, 22]); kctx.lineDashOffset = 6;
      kctx.strokeStyle = PAL.crimson_motion; kctx.lineWidth = 2.2; kctx.stroke();
      kctx.restore();
      kctx.strokeStyle = bg; kctx.lineWidth = 8;
      kctx.beginPath(); kctx.moveTo(x - 13, cy - 15); kctx.lineTo(x - 13, cy - 9); kctx.stroke();
      kctx.strokeStyle = PAL.crimson; kctx.lineWidth = 6;
      kctx.beginPath(); kctx.moveTo(x - 13, cy - 15); kctx.lineTo(x - 13, cy - 9); kctx.stroke();
    } else {
      ellipsePath(kctx, x, cy, 29, 18);
      kctx.save();
      kctx.setLineDash([14, 12]); kctx.lineDashOffset = -now * 0.08;
      kctx.strokeStyle = PAL.crimson_motion; kctx.lineWidth = 2.5; kctx.stroke();
      kctx.restore();
    }
  }

  function drawKnotBar(now) {
    if (prefersReducedMotion() || Math.abs(knotTarget - knotCurrent) > 0.99) {
      knotCurrent = knotTarget;
    } else {
      knotCurrent += (knotTarget - knotCurrent) * 0.14;
      if (Math.abs(knotTarget - knotCurrent) < 0.001) { knotCurrent = knotTarget; }
    }
    var dpr = window.devicePixelRatio || 1;
    var cssW = knotCanvas.clientWidth || 960, cssH = 88;
    if (knotCanvas.width !== Math.round(cssW * dpr)) {
      knotCanvas.width = Math.round(cssW * dpr); knotCanvas.height = Math.round(cssH * dpr);
    }
    kctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    var light = root.dataset.theme === "light";
    var bg = light ? "#faf7ef" : "#1e1c1a";
    kctx.clearRect(0, 0, cssW, cssH);
    var left = 42, right = cssW - 42, step = (right - left) / (KNOTS - 1), cy = cssH / 2;
    var i, x, doneUnits = knotCurrent * KNOTS;
    kctx.strokeStyle = light ? "#d8cfc0" : "#3b342c";
    kctx.lineWidth = 3;
    kctx.beginPath(); kctx.moveTo(left - 22, cy); kctx.lineTo(right + 22, cy); kctx.stroke();
    for (i = 0; i < KNOTS; i++) {
      var reach = doneUnits - weaveRank[i];
      if (reach > 0) {
        var px = left + i * step;
        kctx.strokeStyle = PAL.gold; kctx.lineWidth = 4;
        kctx.beginPath(); kctx.moveTo(px - step * 0.5, cy); kctx.lineTo(px - Math.min(step * 0.5, reach * step * 0.5), cy); kctx.stroke();
      }
    }
    for (i = 0; i < KNOTS; i++) {
      x = left + i * step;
      var prog = doneUnits - weaveRank[i];
      if (prog <= 0) {
        kctx.strokeStyle = light ? "#d5cbb8" : "#3b342c"; kctx.lineWidth = 1.4;
        ellipsePath(kctx, x, cy, 17, 17); kctx.stroke();
      } else {
        drawKnotSegment(x, cy, bg, Math.min(1, prog), now);
      }
    }
  }

  function tick(now) {
    drawDitherBorder(now);
    drawAngel(prefersReducedMotion() ? 0 : now);
    drawKnotBar(now);
    if (!prefersReducedMotion()) { window.requestAnimationFrame(tick); }
  }
  window.requestAnimationFrame(tick);
  if (reduceMotionQuery && reduceMotionQuery.addEventListener) {
    reduceMotionQuery.addEventListener("change", function () {
      if (!prefersReducedMotion()) { window.requestAnimationFrame(tick); }
      else { lastBorderMs = 0; drawDitherBorder(0); drawAngel(0); drawKnotBar(0); }
    });
  }

  var TAB_CARDS = {
    overview: ["plan-card"],
    models: ["hardware-card", "idle-card"],
    engines: ["engine-catalog-card", "bench-card"],
    memory: ["memory-card", "basalt-knobs-card"],
    technical: ["os-card", "profile-slow-card", "roofline-card", "cliff-replay-card", "gpu-card", "export-card"],
    share: []
  };
  var allTabCards = [];
  Object.keys(TAB_CARDS).forEach(function (k) { allTabCards = allTabCards.concat(TAB_CARDS[k]); });

  function setBootTab(name) {
    if (!TAB_CARDS[name]) { name = "overview"; }
    var tabBtns = document.querySelectorAll("[data-boot-tab]");
    for (var i = 0; i < tabBtns.length; i++) {
      tabBtns[i].setAttribute("aria-selected", tabBtns[i].getAttribute("data-boot-tab") === name ? "true" : "false");
    }
    for (var j = 0; j < allTabCards.length; j++) {
      var el = document.getElementById(allTabCards[j]);
      if (!el) { continue; }
      var isShown = TAB_CARDS[name].indexOf(allTabCards[j]) !== -1;
      el.classList.toggle("boot-tab-hidden", !isShown);
      el.classList.toggle("boot-tab-visible", isShown);
    }
    var ascPanel = document.getElementById("ascend-summary-card");
    if (ascPanel) {
      ascPanel.classList.toggle("boot-tab-hidden", name !== "overview");
    }
    var studioPanel = document.getElementById("tuning-studio-card");
    if (studioPanel) { studioPanel.classList.toggle("boot-tab-hidden", name !== "overview"); }
    var sharePanel = document.getElementById("share-card");
    if (sharePanel) { sharePanel.classList.toggle("boot-tab-hidden", !(name === "overview" || name === "share")); }
  }
  window.setBootTab = setBootTab;
  window.saintBootAfterView = function (mode) {
    if (mode === "expert") {
      for (var j = 0; j < allTabCards.length; j++) {
        var el = document.getElementById(allTabCards[j]);
        if (el) { el.classList.remove("boot-tab-hidden"); el.classList.add("boot-tab-visible"); }
      }
      var ascPanel = document.getElementById("ascend-summary-card");
      if (ascPanel) { ascPanel.classList.remove("boot-tab-hidden"); }
      var studioP = document.getElementById("tuning-studio-card");
      if (studioP) { studioP.classList.remove("boot-tab-hidden"); }
      var shareP = document.getElementById("share-card");
      if (shareP) { shareP.classList.remove("boot-tab-hidden"); }
      var tabBtns = document.querySelectorAll("[data-boot-tab]");
      for (var i = 0; i < tabBtns.length; i++) { tabBtns[i].setAttribute("aria-selected", "false"); }
    } else {
      setBootTab("overview");
    }
  };
  var tabBtns = document.querySelectorAll("[data-boot-tab]");
  for (var tb = 0; tb < tabBtns.length; tb++) {
    tabBtns[tb].addEventListener("click", function () {
      setBootTab(this.getAttribute("data-boot-tab"));
    });
  }
  var expertNavLinks = document.querySelectorAll("nav.expert-only a");
  for (var en = 0; en < expertNavLinks.length; en++) {
    expertNavLinks[en].addEventListener("click", function () {
      var targetId = this.getAttribute("href").slice(1);
      for (var key in TAB_CARDS) {
        if (TAB_CARDS[key].indexOf(targetId) !== -1) { setBootTab(key); }
      }
    });
  }
  setBootTab("overview");

  var slider = document.getElementById("ascend-memory-slider");
  var modal = document.getElementById("apply-modal");
  var modalCap = document.getElementById("apply-modal-cap");
  var modalCheck = document.getElementById("apply-modal-check");
  var modalConfirm = document.getElementById("apply-confirm-btn");
  var modalResult = document.getElementById("apply-result");
  function syncSlider() {
    var v = parseFloat(slider.value).toFixed(1) + " GiB";
    document.getElementById("ascend-memory-value").textContent = v;
    modalCap.textContent = v;
  }
  slider.addEventListener("input", syncSlider);
  syncSlider();

  function closeModal() { modal.classList.add("hidden"); }
  document.getElementById("open-apply-modal").addEventListener("click", function () {
    syncSlider(); modalCheck.checked = false; modalConfirm.disabled = true;
    modalResult.textContent = ""; modal.classList.remove("hidden");
  });
  document.getElementById("apply-cancel-btn").addEventListener("click", closeModal);
  document.addEventListener("keydown", function (ev) {
    if (ev.key === "Escape" && modal && !modal.classList.contains("hidden")) { closeModal(); }
  });
  if (modal) {
    modal.addEventListener("click", function (ev) {
      if (ev.target === modal) { closeModal(); }
    });
  }
  modalCheck.addEventListener("change", function () { modalConfirm.disabled = !modalCheck.checked; });
  modalConfirm.addEventListener("click", function () {
    if (!modalCheck.checked) { return; }
    modalConfirm.disabled = true;
    modalResult.textContent = "Saving confirmed memory cap...";
    fetch("/api/memory", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({confirm: true, cap_gib: parseFloat(slider.value)})
    }).then(function (r) { return r.json(); }).then(function (d) {
      if (d.ok) {
        modalResult.textContent = "Saved confirmed memory cap. Run ASCEND again to refresh the layer split.";
        modalCheck.checked = false;
      } else {
        modalResult.textContent = "Not saved: " + (d.error || "refused");
        modalConfirm.disabled = false;
      }
    }).catch(function (e) {
      modalResult.textContent = "Request failed: " + e; modalConfirm.disabled = false;
    });
  });
  document.getElementById("show-engines-btn").addEventListener("click", function () {
    setBootTab("engines");
  });

  fetch("/api/engine-catalog").then(function (r) { return r.json(); }).then(function (d) {
    var n = (d.general || []).length + (d.specialized || []).length;
    if (n > 0) {
      document.getElementById("catalog-count-badge").textContent = n + "-engine catalog";
    }
  }).catch(function () {});

  var ascendRunning = false, pollTimer = null;
  function renderAscend(d) {
    var c = d.card || {};
    if (c.gpu_layers !== undefined && c.gpu_layers !== null && c.cpu_layers !== undefined && c.cpu_layers !== null) {
      document.getElementById("summary-split").textContent = c.gpu_layers + " GPU / " + c.cpu_layers + " CPU layers (context " + (c.context || "?") + ")";
    } else {
      document.getElementById("summary-split").textContent = "GPU / CPU split unavailable (no runnable local model)";
    }
    document.getElementById("summary-engine").textContent = (c.engine || "unconfirmed") + " (" + (c.engine_count || 44) + "-engine catalog)";
    document.getElementById("summary-cap").textContent = c.cap_gib !== null && c.cap_gib !== undefined ? c.cap_gib.toFixed(1) + " GiB RAM cap" : "unavailable";
    document.getElementById("summary-ssd").textContent = c.ssd_label || (c.ssd_active ? "Active" : "Standby");
    var sw = c.sweet_spot;
    document.getElementById("summary-sweet").textContent = sw
      ? (sw.quant + " at " + sw.context + " tokens (" + sw.gpu_layers + " GPU / " + sw.cpu_layers + " CPU, KV f16)")
      : "no stock fast-side layout found; try lower context";
    if (c.cap_gib !== null && c.cap_gib !== undefined) {
      slider.max = String(Math.max(32, Math.ceil(c.cap_gib * 2)));
      slider.value = String(c.cap_gib); syncSlider();
    }
    document.getElementById("stock-list").innerHTML = (c.stock_points || []).map(function (s) { return "<li>" + escHtml(s) + "</li>"; }).join("");
    document.getElementById("optin-list").innerHTML = (c.changes_output_points || []).map(function (s) { return "<li>" + escHtml(s) + "</li>"; }).join("");
    document.getElementById("ascend-summary-text").textContent = d.ascend_summary || d.summary || "";
    if (c.vram_gib) { studioBase.vramGib = c.vram_gib; }
    if (c.ram_gib) { studioBase.ramGib = c.ram_gib; }
    if (c.model_size_gib) { studioBase.sizeGib = c.model_size_gib; }
    if (c.gpu_layers !== null && c.gpu_layers !== undefined && c.cpu_layers !== undefined) {
      var tot = Number(c.gpu_layers) + Number(c.cpu_layers);
      if (tot > 0) { studioBase.totalLayers = tot; }
      document.getElementById("studio-gpu-layers").max = String(tot);
      document.getElementById("studio-gpu-layers").value = String(Math.max(0, Math.min(tot, Number(c.gpu_layers))));
    }
    if (c.engine && document.getElementById("studio-kv-quant")) { studioBase.engine = c.engine; }
    if (c.cap_gib !== null && c.cap_gib !== undefined) {
      document.getElementById("studio-cap").max = String(Math.max(64, Math.ceil(c.cap_gib * 1.5)));
      document.getElementById("studio-cap").value = String(c.cap_gib);
    }
    updateStudio();
  }

  function runAscend() {
    if (ascendRunning) { return; }
    ascendRunning = true;
    setBootTab("overview");
    var btn = document.getElementById("ascend-run");
    btn.disabled = true; btn.textContent = "WEAVING ASCEND...";
    knotTarget = 0.0;
    var status = document.getElementById("knot-status-line");
    status.textContent = "0/25 - starting Ascend checks";
    pollTimer = window.setInterval(function () {
      fetch("/api/ascend-progress").then(function (r) { return r.json(); }).then(function (p) {
        if (p && typeof p.done === "number" && p.total) {
          knotTarget = Math.max(0.0, Math.min(0.99, p.done / p.total));
          status.textContent = p.done + "/" + p.total + " - " + (p.label || "checking");
        }
      }).catch(function () {});
    }, 200);
    fetch("/api/ascend", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: "{}"
    }).then(function (r) { return r.json(); }).then(function (d) {
      if (pollTimer) { window.clearInterval(pollTimer); pollTimer = null; }
      if (!d.ok) {
        status.textContent = "Ascend unavailable: " + (d.error || "request failed");
        knotTarget = 0.0;
      } else {
        knotTarget = 1.0;
        knotCurrent = 1.0;
        renderAscend(d);
        var st = (d.progress && d.progress.total) || 25;
        status.textContent = st + "/" + st + " - complete";
      }
    }).catch(function (e) {
      if (pollTimer) { window.clearInterval(pollTimer); pollTimer = null; }
      status.textContent = "Ascend request failed: " + e;
      knotTarget = 0.0;
    }).then(function () {
      ascendRunning = false; btn.disabled = false; btn.textContent = "ASCEND";
    });
  }
  document.getElementById("ascend-run").addEventListener("click", runAscend);

  // Interactive Tuning Studio (local instant math, zero page reload)
  var STUDIO_CONTEXTS = [2048, 4096, 8192, 16384, 32768, 65536];
  var studioBase = { vramGib: 16, ramGib: 32, sizeGib: 20, totalLayers: 48, engine: "llama.cpp" };
  function studioKvGib(ctx, kvType) {
    var scale = kvType === "q8_0" ? 0.53 : (kvType === "q4_0" ? 0.28 : 1.0);
    return ctx * 131072.0 * scale / 1073741824.0;
  }
  function currentStudioModel() {
    var cap = parseFloat(document.getElementById("studio-cap").value) || 16;
    var ctxIdx = parseInt(document.getElementById("studio-context").value, 10) || 0;
    ctxIdx = Math.max(0, Math.min(STUDIO_CONTEXTS.length - 1, ctxIdx));
    var ctx = STUDIO_CONTEXTS[ctxIdx];
    var mode = document.getElementById("studio-kv-quant").value;
    var total = studioBase.totalLayers || 48;
    var gSlider = document.getElementById("studio-gpu-layers");
    gSlider.max = String(total);
    var gpuL = parseInt(gSlider.value, 10);
    if (isNaN(gpuL)) { gpuL = Math.min(total, 32); }
    gpuL = Math.max(0, Math.min(total, gpuL));
    var cpuL = total - gpuL;
    var kvType = (mode === "q8_0" || mode === "q4_0") ? mode : "f16";
    var wScale = mode === "alt_q6k" ? (6.56 / 4.85) : (mode === "alt_iq4nl" ? (4.5 / 4.85) : 1.0);
    var changes = mode !== "f16";
    var sizeG = studioBase.sizeGib * wScale;
    var gpuW = sizeG * (gpuL / Math.max(1, total));
    var cpuW = sizeG - gpuW;
    var kvG = studioKvGib(ctx, kvType);
    var vramUsed = gpuW + kvG + 1.2;
    var ramUsed = Math.min(cap, cpuW + 3.0);
    var ssdSpill = Math.max(0, cpuW - Math.max(0, cap - 3.0));
    var vramLim = studioBase.vramGib * 0.92;
    var ssdActive = ssdSpill > 0.05 || vramUsed > studioBase.vramGib;
    var baseSpeed = 48.0, curve = [], sweet = null;
    for (var i = 0; i < STUDIO_CONTEXTS.length; i++) {
      var c = STUDIO_CONTEXTS[i], need = gpuW + studioKvGib(c, kvType) + 1.2, spd;
      if (need <= vramLim) { spd = baseSpeed * (1 - 0.002 * (c / 1024)); sweet = c; }
      else { spd = Math.max(0.4, baseSpeed * Math.pow(vramLim / need, 2) * 0.55); }
      curve.push({ context: c, est_tps: spd, past_cliff: need > vramLim });
    }
    var curSpd = curve[ctxIdx].est_tps;
    return {
      cap: cap, ctx: ctx, ctxIdx: ctxIdx, mode: mode, kvType: kvType,
      gpuL: gpuL, cpuL: cpuL, total: total, changes: changes,
      vramUsed: vramUsed, ramUsed: ramUsed, ssdSpill: ssdSpill, ssdActive: ssdActive,
      curve: curve, sweet: sweet, curSpd: curSpd, vramLim: vramLim
    };
  }

  function renderStudioSvgs(m) {
    var vTot = Math.max(1, studioBase.vramGib), rTot = Math.max(4, Math.min(m.cap, studioBase.ramGib));
    var vPct = Math.min(100, (m.vramUsed / vTot) * 100), rPct = Math.min(100, (m.ramUsed / Math.max(1, m.cap)) * 100);
    var sPct = Math.min(100, (m.ssdSpill / Math.max(1, m.vramUsed)) * 100);
    var bSvg = '<rect width="640" height="120" fill="transparent"/>';
    bSvg += '<text x="14" y="24" fill="#C59B38" font-size="13">VRAM: ' + m.vramUsed.toFixed(1) + ' / ' + studioBase.vramGib.toFixed(1) + ' GiB</text>';
    bSvg += '<rect x="14" y="32" width="600" height="16" rx="4" fill="#3d352a"/><rect x="14" y="32" width="' + (600 * vPct / 100).toFixed(1) + '" height="16" rx="4" fill="' + (m.vramUsed > studioBase.vramGib ? "#C62828" : "#C59B38") + '"/>';
    bSvg += '<text x="14" y="68" fill="#C59B38" font-size="13">RAM (cap): ' + m.ramUsed.toFixed(1) + ' / ' + m.cap.toFixed(1) + ' GiB</text>';
    bSvg += '<rect x="14" y="76" width="600" height="16" rx="4" fill="#3d352a"/><rect x="14" y="76" width="' + (600 * rPct / 100).toFixed(1) + '" height="16" rx="4" fill="#7c9ec4"/><rect x="' + (14 + 600 * rPct / 100).toFixed(1) + '" y="76" width="' + (600 * sPct / 100).toFixed(1) + '" height="16" rx="4" fill="#C62828"/>';
    bSvg += '<text x="14" y="110" fill="#b9b1a3" font-size="11">Red segment = SSD spill (' + m.ssdSpill.toFixed(1) + ' GiB); KV f16/quant cache included in VRAM bar</text>';
    document.getElementById("studio-budget-svg").innerHTML = bSvg;

    var left = 52, right = 610, top = 20, bottom = 180;
    var maxSpd = 55.0;
    var pts = m.curve.map(function (p, i) {
      var x = left + (right - left) * (i / (m.curve.length - 1));
      var y = bottom - (bottom - top) * Math.min(1, p.est_tps / maxSpd);
      return [x, y];
    });
    var pathD = pts.map(function (p, i) { return (i ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1); }).join(" ");
    var cSvg = '<line x1="' + left + '" y1="' + top + '" x2="' + left + '" y2="' + bottom + '" stroke="#b9b1a3" stroke-width="1.5"/>';
    cSvg += '<line x1="' + left + '" y1="' + bottom + '" x2="' + right + '" y2="' + bottom + '" stroke="#b9b1a3" stroke-width="1.5"/>';
    cSvg += '<text x="8" y="26" fill="#b9b1a3" font-size="10">tok/s est</text>';
    cSvg += '<path d="' + pathD + '" fill="none" stroke="#C59B38" stroke-width="3"/>';
    for (var j = 0; j < STUDIO_CONTEXTS.length; j++) {
      var cx = left + (right - left) * (j / (STUDIO_CONTEXTS.length - 1));
      cSvg += '<text x="' + (cx - 14) + '" y="197" fill="#b9b1a3" font-size="10">' + STUDIO_CONTEXTS[j] + '</text>';
      if (m.curve[j].past_cliff) { cSvg += '<circle cx="' + pts[j][0] + '" cy="' + pts[j][1] + '" r="3" fill="#C62828"/>'; }
    }
    if (m.sweet !== null) {
      var sIdx = STUDIO_CONTEXTS.indexOf(m.sweet);
      if (sIdx >= 0) { cSvg += '<circle id="studio-sweet-marker" cx="' + pts[sIdx][0] + '" cy="' + pts[sIdx][1] + '" r="7" fill="#C59B38" stroke="#fff" stroke-width="2"/><text x="' + (pts[sIdx][0] - 26) + '" y="' + (pts[sIdx][1] - 12) + '" fill="#C59B38" font-size="10">sweet spot</text>'; }
    }
    cSvg += '<circle id="studio-op-marker" cx="' + pts[m.ctxIdx][0] + '" cy="' + pts[m.ctxIdx][1] + '" r="7" fill="#C62828" stroke="#fff" stroke-width="2"/><text x="' + Math.min(520, Math.max(50, pts[m.ctxIdx][0] - 30)) + '" y="' + Math.max(14, pts[m.ctxIdx][1] - 14) + '" fill="#F3EFE6" font-size="11">current</text>';
    document.getElementById("studio-cliff-svg").innerHTML = cSvg;

    var gpuW = 560 * (m.gpuL / Math.max(1, m.total)), cpuW = 560 - gpuW;
    var sSvg = '<rect x="40" y="18" width="' + gpuW.toFixed(1) + '" height="34" fill="#C59B38"/><rect x="' + (40 + gpuW).toFixed(1) + '" y="18" width="' + cpuW.toFixed(1) + '" height="34" fill="#7c9ec4"/>';
    sSvg += '<text x="44" y="40" fill="#161616" font-size="13" font-weight="bold">' + m.gpuL + ' GPU</text>';
    sSvg += '<text x="' + Math.min(540, 46 + gpuW).toFixed(1) + '" y="40" fill="#161616" font-size="13" font-weight="bold">' + m.cpuL + ' CPU</text>';
    sSvg += '<text x="40" y="76" fill="' + (m.ssdActive ? "#ff8080" : "#C59B38") + '" font-size="13">' + escHtml(m.ssdActive ? ("SSD spill ACTIVE: about " + m.ssdSpill.toFixed(1) + " GiB streamed cold from SSD (SSD-bound decode)") : "SSD spill: not active (fits within VRAM + RAM budget)") + '</text>';
    document.getElementById("studio-split-svg").innerHTML = sSvg;
  }

  function updateStudio() {
    var m = currentStudioModel();
    document.getElementById("studio-cap-val").textContent = m.cap.toFixed(1) + " GiB";
    document.getElementById("studio-context-val").textContent = m.ctx + " tokens";
    document.getElementById("studio-gpu-val").textContent = m.gpuL + " GPU / " + m.cpuL + " CPU";
    var badge = document.getElementById("studio-badge");
    badge.textContent = m.changes ? "changes output" : "Stock (stock weights + f16 KV)";
    badge.className = m.changes ? "pill badge-optin" : "pill badge-stock";
    document.getElementById("studio-ssd-status").textContent = m.ssdActive ? "SSD spill ACTIVE" : "SSD spill: standby";
    renderStudioSvgs(m);
    var why, pros, cons;
    if (m.kvType !== "f16") {
      why = "KV cache " + m.kvType + " shrinks cached attention bytes per token so higher contexts or more GPU layers stay inside VRAM before hitting the offload cliff.";
      pros = ["Cuts KV memory use to delay CPU or SSD offloading at long context."];
      cons = ["Changes output (labeled opt-in), and may slightly shift token choices."];
    } else if (m.mode !== "f16") {
      why = "Alternate weight quant " + (m.mode === "alt_q6k" ? "Q6_K" : "IQ4_NL") + " changes weight file size per layer, shifting the GPU/CPU balance point.";
      pros = ["Lets you compare quality or size trade-offs directly against stock."];
      cons = ["Changes output because it uses a different weight quantization file."];
    } else {
      why = "Stock current quant with f16 KV keeps weights and attention cache at default precision; sliders only trade placement, context and RAM budget.";
      pros = ["No output-changing options enabled (stock weights, f16 KV).", "Context slider finds the sweet spot before the VRAM offload cliff."];
      cons = ["f16 KV and heavier weights use more VRAM than quantized alternatives."];
    }
    why += " Memory cap " + m.cap.toFixed(1) + " GiB caps host RAM and changes GPU/CPU placement " + m.gpuL + "/" + m.cpuL + " keeps hot layers on the GPU when VRAM allows.";
    if (m.ssdActive) {
      why += " Because CPU weights exceed the RAM cache budget, BIG-MoE SSD streaming is active and decode speed is SSD-bound (unmeasured) until benchmarked, not the warm-cache number.";
      cons.push("SSD streaming from disk sharply lowers decode tok/s on cold experts.");
    }
    var curPointLabel = m.ssdActive ? "SSD-bound estimate, unmeasured; real SSD spill decode is much lower" : "warm-cache estimate, not measured";
    pros.push("Estimated current point: " + m.curSpd.toFixed(1) + " tok/s (" + curPointLabel + "); sweet spot context " + (m.sweet || "none on VRAM") + ".");
    cons.push("Pushing context or GPU layers past the curve cliff moves work to slower CPU RAM or SSD.");
    document.getElementById("studio-plain").textContent = why;
    document.getElementById("studio-pros").innerHTML = pros.map(function (s) { return "<li>" + escHtml(s) + "</li>"; }).join("");
    document.getElementById("studio-cons").innerHTML = cons.map(function (s) { return "<li>" + escHtml(s) + "</li>"; }).join("");
    document.getElementById("studio-tech-body").textContent = "VRAM used = gpu weights + KV (" + m.kvType + ") + 1.2 GiB compute = " + m.vramUsed.toFixed(2) + " GiB vs " + studioBase.vramGib.toFixed(1) + " GiB VRAM; RAM used = min(cap, cpu weights + 3 GiB) = " + m.ramUsed.toFixed(2) + " GiB; SSD spill = " + m.ssdSpill.toFixed(2) + " GiB. Curve penalizes need above 0.92 * VRAM quadratically.";
    if (typeof window.saintStudioChanged === "function") { window.saintStudioChanged(); }
  }
  ["studio-cap", "studio-context", "studio-kv-quant", "studio-gpu-layers"].forEach(function (id) {
    var el = document.getElementById(id);
    if (el) {
      el.addEventListener("input", updateStudio);
      el.addEventListener("change", updateStudio);
    }
  });
  updateStudio();

  // Offline SAINT1 share + proof cards
  var lastShareCode = "", lastShareSvg = "", lastShareProfile = null;
  function studioShareProfile() {
    var m = currentStudioModel();
    return {
      engine: "llama.cpp",
      context_length: m.ctx,
      gpu_layers: m.gpuL,
      cpu_layers: m.cpuL,
      memory_cap_gib: Math.round(m.cap * 100) / 100,
      load_mode: m.ssdActive ? "mmap" : "auto",
      kv_cache_k: m.kvType,
      kv_cache_v: m.kvType,
      quant_label: "Q4_K_M",
      ssd_streaming: m.ssdActive,
      stock_only: !m.changes,
      opt_in_flags: []
    };
  }

  function generateShareCode() {
    var includeHw = document.getElementById("share-hw-check").checked === true;
    var body = studioShareProfile();
    body.include_hardware_specs = includeHw;
    fetch("/api/share-encode", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)
    }).then(function (r) { return r.json(); }).then(function (d) {
      if (!d.ok) { document.getElementById("share-status").textContent = "Share failed: " + (d.error || "refused"); return; }
      lastShareCode = d.code; lastShareSvg = d.qr_svg; lastShareProfile = d.profile;
      document.getElementById("share-code-out").value = d.code;
      document.getElementById("share-qr-box").innerHTML = d.qr_svg;
      document.getElementById("share-status").textContent = (d.changes_output ? "changes output" : "Stock weights + f16 KV") + " | " + d.privacy_note;
    }).catch(function (e) {
      document.getElementById("share-status").textContent = "Share request failed: " + e;
    });
  }
  window.saintStudioChanged = function () { generateShareCode(); };
  document.getElementById("share-generate-btn").addEventListener("click", generateShareCode);
  document.getElementById("share-hw-check").addEventListener("change", generateShareCode);
  document.getElementById("share-copy-btn").addEventListener("click", function () {
    var st = document.getElementById("share-status");
    if (!lastShareCode) { generateShareCode(); }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(document.getElementById("share-code-out").value).then(function () {
        st.textContent = "Copied SAINT1 code to clipboard. Share it offline however you like.";
      }).catch(function () {
        document.getElementById("share-code-out").select(); st.textContent = "Selected code above; press Ctrl+C or Cmd+C to copy.";
      });
    } else {
      document.getElementById("share-code-out").select(); st.textContent = "Selected code above; press Ctrl+C or Cmd+C to copy.";
    }
  });

  function downloadBlob(blob, filename) {
    var url = URL.createObjectURL(blob);
    var a = document.createElement("a");
    a.href = url; a.download = filename;
    document.body.appendChild(a); a.click(); document.body.removeChild(a);
    setTimeout(function () { URL.revokeObjectURL(url); }, 1500);
  }

  function proofSummaryLines() {
    var p = lastShareProfile || studioShareProfile();
    return [
      "Engine: " + p.engine + "  |  Quant: " + p.quant_label,
      "Context: " + p.context_length + " tokens  |  Split: " + p.gpu_layers + " GPU / " + p.cpu_layers + " CPU",
      "Memory cap: " + p.memory_cap_gib + " GiB  |  Load mode: -lm " + p.load_mode,
      "KV cache: " + p.kv_cache_k + "/" + p.kv_cache_v + "  |  SSD streaming: " + (p.ssd_streaming ? "on" : "off"),
      "Output status: " + (lastShareProfile && p.stock_only === false ? "changes output" : (Number(p.cpu_layers || 0) > 0 ? "Stock weights + f16 KV (CPU MoE placement can change greedy output)" : "Stock weights + f16 KV")),
      "Checksum: " + (lastShareCode ? lastShareCode.slice(-8) : ""),
      "Offline SAINT1 code - no paths, usernames or hostnames included."
    ];
  }

  document.getElementById("share-dl-svg").addEventListener("click", function () {
    if (!lastShareCode || !lastShareSvg) { generateShareCode(); }
    var vb = (lastShareSvg.match(/viewBox="0 0 (\d+) (\d+)"/) || ["", 300, 300]);
    var inner = lastShareSvg.replace(/^[\s\S]*?<svg[^>]*>/, "").replace(/<\/svg>\s*$/, "");
    var lines = proofSummaryLines(), textParts = "";
    for (var i = 0; i < lines.length; i++) {
      textParts += '<text x="50" y="' + (110 + i * 34) + '" fill="#F3EFE6" font-family="sans-serif" font-size="19">' + escHtml(lines[i]) + '</text>';
    }
    var svgNs = "http:" + "//www.w3.org/2000/svg";
    var svg = '<svg xmlns="' + svgNs + '" width="1000" height="980" viewBox="0 0 1000 980">'
      + '<rect width="1000" height="980" fill="#1e1c1a"/><rect x="20" y="20" width="960" height="940" fill="none" stroke="#C59B38" stroke-width="5"/>'
      + '<text x="50" y="72" fill="#C59B38" font-family="serif" font-size="32" font-weight="bold">Saint Offline Build Proof Card</text>'
      + textParts
      + '<svg x="265" y="400" width="470" height="470" viewBox="0 0 ' + vb[1] + ' ' + vb[2] + '">' + inner + '</svg></svg>';
    downloadBlob(new Blob([svg], {type: "image/svg+xml"}), "saint-proof-card.svg");
  });

  document.getElementById("share-dl-png").addEventListener("click", function () {
    if (!lastShareCode || !lastShareSvg) { generateShareCode(); }
    var canvas = document.createElement("canvas");
    canvas.width = 1000; canvas.height = 980;
    var ctx = canvas.getContext("2d");
    ctx.fillStyle = "#1e1c1a"; ctx.fillRect(0, 0, 1000, 980);
    ctx.strokeStyle = "#C59B38"; ctx.lineWidth = 5; ctx.strokeRect(20, 20, 960, 940);
    ctx.fillStyle = "#C59B38"; ctx.font = "bold 32px serif";
    ctx.fillText("Saint Offline Build Proof Card", 50, 72);
    ctx.fillStyle = "#F3EFE6"; ctx.font = "19px sans-serif";
    var lines = proofSummaryLines();
    for (var i = 0; i < lines.length; i++) { ctx.fillText(lines[i], 50, 110 + i * 34); }
    var img = new Image();
    img.onload = function () {
      ctx.drawImage(img, 265, 400, 470, 470);
      var a = document.createElement("a");
      a.href = canvas.toDataURL("image/png"); a.download = "saint-proof-card.png";
      document.body.appendChild(a); a.click(); document.body.removeChild(a);
    };
    img.setAttribute("src", "data:image/svg+xml;charset=utf-8," + encodeURIComponent(lastShareSvg));
  });

  // Import inspector (never auto-applies or launches)
  var lastImportReport = null;
  function syncImportButton() {
    if (!lastImportReport) { return; }
    var c1 = document.getElementById("import-confirm-check").checked;
    var c2 = document.getElementById("import-output-confirm-check").checked;
    var need2 = lastImportReport.changes_output === true;
    document.getElementById("import-load-preview-btn").disabled = !(c1 && (!need2 || c2));
  }
  document.getElementById("import-run-btn").addEventListener("click", function () {
    var code = document.getElementById("import-code-in").value.trim();
    var box = document.getElementById("import-result");
    box.classList.remove("hidden");
    fetch("/api/share-import", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({code: code})
    }).then(function (r) { return r.json(); }).then(function (d) {
      if (!d.ok) {
        lastImportReport = null;
        document.getElementById("import-plain-text").textContent = "Rejected by anti-nuke checks (nothing applied or launched): " + (d.error || "invalid code");
        document.getElementById("import-compare-body").innerHTML = "";
        document.getElementById("import-load-preview-btn").disabled = true;
        document.getElementById("import-status").textContent = "";
        return;
      }
      lastImportReport = d;
      document.getElementById("import-plain-text").textContent = d.plain_text;
      var rows = (d.comparison || []).map(function (row) {
        return "<tr><td>" + escHtml(row.label) + "</td><td>" + escHtml(String(row.imported)) + "</td><td>" + escHtml(String(row.safe)) + "</td></tr>";
      }).join("");
      document.getElementById("import-compare-body").innerHTML = rows;
      document.getElementById("import-confirm-check").checked = false;
      document.getElementById("import-output-confirm-check").checked = false;
      var outWrap = document.getElementById("import-output-confirm-wrap");
      outWrap.classList.toggle("hidden", d.changes_output !== true);
      document.getElementById("import-load-preview-btn").disabled = true;
      document.getElementById("import-status").textContent = "Hazards flagged: " + (d.hazards || []).length + ". Explicit confirmation is required; nothing was applied or launched.";
    }).catch(function (e) {
      document.getElementById("import-plain-text").textContent = "Import request failed: " + e;
    });
  });
  document.getElementById("import-confirm-check").addEventListener("change", syncImportButton);
  document.getElementById("import-output-confirm-check").addEventListener("change", syncImportButton);
  document.getElementById("import-load-preview-btn").addEventListener("click", function () {
    if (!lastImportReport || document.getElementById("import-load-preview-btn").disabled) { return; }
    var sp = lastImportReport.safe_profile;
    document.getElementById("studio-cap").value = String(sp.memory_cap_gib);
    var idx = STUDIO_CONTEXTS.indexOf(Number(sp.context_length));
    document.getElementById("studio-context").value = String(idx >= 0 ? idx : 2);
    var kvMode = sp.kv_cache_k === "q8_0" ? "q8_0" : (sp.kv_cache_k === "q4_0" ? "q4_0" : "f16");
    document.getElementById("studio-kv-quant").value = kvMode;
    document.getElementById("studio-gpu-layers").max = String(sp.gpu_layers + sp.cpu_layers || sp.gpu_layers);
    document.getElementById("studio-gpu-layers").value = String(sp.gpu_layers);
    studioBase.totalLayers = sp.gpu_layers + sp.cpu_layers || sp.gpu_layers;
    updateStudio();
    setBootTab("overview");
    document.getElementById("import-status").textContent = "Loaded Safe Auto-Adapted Build into local preview only. Nothing was saved, applied or launched.";
  });
  generateShareCode();
})();
</script>
</body>
</html>
""".replace("__SAINT_ASSETS_JSON__", _boot_assets_json())


def is_local_host(host):
    """True for the loopback names Saint may bind."""
    return host in LOCAL_HOSTS


def open_browser(url):
    """Open the UI in the user's browser (only when --open was given)."""
    import webbrowser
    webbrowser.open_new_tab(url)


def _make_handler(deps):
    class Handler(http.server.BaseHTTPRequestHandler):
        server_version = "SaintUI/0.2.0"
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _send(self, code, body, content_type):
            if isinstance(body, str):
                body = body.encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def _json(self, code, obj):
            self._send(code, json.dumps(obj, indent=2, sort_keys=True),
                       "application/json")

        def _error(self, code, message):
            self._json(code, {"ok": False, "error": message})

        def _call(self, name):
            try:
                data = deps[name]()
            except Exception as e:
                self._error(500, "%s failed: %s" % (name, e))
                return
            out = {"ok": True}
            out.update(data if isinstance(data, dict)
                       else {"data": data})
            self._json(200, out)

        def _feature_call(self, name, *args):
            try:
                data = deps[name](*args)
            except ValueError as e:
                self._error(400, str(e))
                return
            except OSError as e:
                self._error(400, str(e))
                return
            except Exception as e:
                self._error(500, "%s failed: %s" % (name, e))
                return
            out = {"ok": True}
            out.update(data if isinstance(data, dict)
                       else {"data": data})
            self._json(200, out)

        def do_GET(self):
            parsed = urlsplit(self.path)
            path = parsed.path
            if path == "/":
                self._send(200, PAGE, "text/html; charset=utf-8")
            elif path == "/api/hardware-and-models":
                self._call("find_models")
            elif path == "/api/plan":
                self._call("plan")
            elif path == "/api/os":
                self._call("os")
            elif path == "/api/benchmarks":
                self._json(200, dict({"ok": True}, **BENCHMARKS,
                                     advice_rows=ADVICE_ROWS))
            elif path == "/api/profile-slow":
                self._feature_call("profile_slow")
            elif path == "/api/engine-catalog":
                self._feature_call("engine_catalog")
            elif path == "/api/roofline":
                self._feature_call("roofline", parse_qs(parsed.query))
            elif path == "/api/cliff-replay":
                self._feature_call("cliff_replay",
                                   parse_qs(parsed.query).get("logfile", [None])[0])
            elif path == "/api/gpu-unlock":
                self._call("gpu_unlock")
            elif path == "/api/idle-hardware":
                self._call("idle_hardware")
            elif path == "/api/memory":
                self._call("memory")
            elif path == "/api/basalt-knobs":
                self._call("basalt_knobs")
            elif path == "/api/ascend":
                query = parse_qs(parsed.query)
                params = {k: v[-1] for k, v in query.items() if v}
                try:
                    data = _call_ascend_dep(deps, params)
                except ValueError as e:
                    self._error(400, str(e))
                    return
                except Exception as e:
                    self._error(500, "ascend failed: %s" % e)
                    return
                out = {"ok": True}
                out.update(data if isinstance(data, dict) else {"data": data})
                self._json(200, out)
            elif path in ("/api/ascend-progress", "/api/ascend/progress"):
                fn = deps.get("ascend_progress")
                snap = fn() if callable(fn) else ascend_progress_snapshot()
                out = {"ok": True}
                out.update(snap)
                self._json(200, out)
            elif path == "/api/tuning-preview":
                params = {k: v[-1] for k, v in parse_qs(parsed.query).items() if v}
                try:
                    prev = tuning_preview(params, local_hw=_local_hw_for_deps(deps))
                except ValueError as e:
                    self._error(400, str(e))
                    return
                out = {"ok": True}
                out.update(prev)
                self._json(200, out)
            elif path == "/api/share-encode":
                query = parse_qs(parsed.query)
                include_q = (query.get("include_hardware_specs") or ["false"])[-1].lower() in ("1", "true", "yes")
                try:
                    out = encode_share_response({"include_hardware_specs": include_q}, _local_hw_for_deps(deps))
                except ValueError as e:
                    self._error(400, str(e))
                    return
                self._json(200, out)
            elif path in ("/api/share-import", "/api/export-results"):
                self._error(405, "%s takes a POST" % path)
            else:
                self._error(404, "unknown path")

        def do_POST(self):
            path = self.path.split("?", 1)[0].split("#", 1)[0]
            if path in ("/", "/api/hardware-and-models", "/api/plan",
                        "/api/os", "/api/benchmarks", "/api/gpu-unlock",
                        "/api/idle-hardware", "/api/profile-slow",
                        "/api/engine-catalog", "/api/roofline",
                        "/api/cliff-replay"):
                self._error(405, "this route is read-only (GET)")
                return
            if path == "/api/ascend":
                self._ascend_post()
                return
            if path == "/api/memory":
                self._memory_post()
                return
            if path == "/api/basalt-knobs":
                self._basalt_knob_post()
                return
            if path in ("/api/share-encode", "/api/share-import", "/api/tuning-preview"):
                data = self._read_json_body()
                if data is None:
                    return
                try:
                    if path == "/api/share-encode":
                        out = encode_share_response(data, _local_hw_for_deps(deps))
                    elif path == "/api/share-import":
                        out = import_share_response(data, _local_hw_for_deps(deps))
                    else:
                        prev = tuning_preview(data, local_hw=_local_hw_for_deps(deps))
                        out = dict({"ok": True}, **prev)
                except ValueError as e:
                    self._error(400, str(e))
                    return
                except Exception as e:
                    self._error(500, "%s failed: %s" % (path, e))
                    return
                self._json(200, out)
                return
            if path != "/api/export-results":
                self._error(404, "unknown path")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._error(400, "bad Content-Length")
                return
            if length > MAX_BODY:
                remaining = length
                while remaining > 0:            # drain, never stored
                    chunk = self.rfile.read(min(65536, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                self._error(413, "body too large (cap: 1 MiB)")
                return
            body = self.rfile.read(length)
            try:
                measurement = json.loads(body.decode("utf-8", "replace"))
            except ValueError as e:
                self._error(400, "body is not valid JSON: %s" % e)
                return
            try:
                bundle = deps["export"](measurement)
            except ValueError as e:
                self._error(400, str(e))
                return
            except Exception as e:
                self._error(500, "export failed: %s" % e)
                return
            self._json(200, {"ok": True, "bundle": bundle,
                             "written": False,
                             "note": "nothing was uploaded and no file "
                                     "was written"})

        def _ascend_post(self):
            try:
                length = int(self.headers.get("Content-Length", "0") or 0)
            except ValueError:
                self._error(400, "bad Content-Length")
                return
            if length <= 0:
                data = {}
            else:
                data = self._read_json_body()
                if data is None:
                    return
            if not isinstance(data, dict):
                self._error(400, "body must be a JSON object")
                return
            if data.get("apply") is True:
                self._error(400, "refused: Ascend never applies silently or on a bare POST; use the confirmed memory dialog")
                return
            try:
                result = _call_ascend_dep(deps, data)
            except ValueError as e:
                self._error(400, str(e))
                return
            except Exception as e:
                self._error(500, "ascend failed: %s" % e)
                return
            out = {"ok": True}
            out.update(result if isinstance(result, dict) else {"data": result})
            self._json(200, out)

        def _memory_post(self):
            """Save the memory size; only after the in-page confirm."""
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._error(400, "bad Content-Length")
                return
            if length > MAX_BODY:
                self._error(413, "body too large (cap: 1 MiB)")
                return
            try:
                data = json.loads(self.rfile.read(length)
                                  .decode("utf-8", "replace"))
            except ValueError as e:
                self._error(400, "body is not valid JSON: %s" % e)
                return
            if not isinstance(data, dict) or data.get("confirm") is not True:
                self._error(400, "refused: the save needs the in-page "
                                 "confirm step, which shows the old and "
                                 "the new value; nothing was written")
                return
            if "cap_gib" not in data:
                self._error(400, "missing cap_gib")
                return
            try:
                change = deps["memory_save"](data["cap_gib"])
            except ValueError as e:
                self._error(400, str(e))
                return
            except Exception as e:
                self._error(500, "the save failed: %s" % e)
                return
            self._json(200, {"ok": True, "change": change,
                             "note": "saved and logged with the old and "
                                     "new values; every launch plan "
                                     "Saint prints now uses this size"})

        def _read_json_body(self):
            """The POST body as a dict, or None after sending the error."""
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._error(400, "bad Content-Length")
                return None
            if length > MAX_BODY:
                self._error(413, "body too large (cap: 1 MiB)")
                return None
            try:
                data = json.loads(self.rfile.read(length)
                                  .decode("utf-8", "replace"))
            except ValueError as e:
                self._error(400, "body is not valid JSON: %s" % e)
                return None
            return data

        def _basalt_knob_post(self):
            """Save one Basalt knob (or reset it to auto); only after
            the in-page confirm, validated against the safe range."""
            data = self._read_json_body()
            if data is None:
                return
            if not isinstance(data, dict) or data.get("confirm") is not True:
                self._error(400, "refused: the save needs the in-page "
                                 "confirm step, which shows the old and "
                                 "the new value; nothing was written")
                return
            if "knob" not in data:
                self._error(400, "missing knob")
                return
            try:
                change = deps["basalt_knob_save"](data["knob"],
                                                  data.get("value"))
            except ValueError as e:
                self._error(400, str(e))
                return
            except Exception as e:
                self._error(500, "the save failed: %s" % e)
                return
            self._json(200, {"ok": True, "change": change,
                             "note": "saved and logged with the old and "
                                     "new values; every Basalt launch "
                                     "plan Saint prints now honors it"})

        def _method_not_allowed(self):
            self._error(405, "method not allowed")

        do_PUT = do_DELETE = do_PATCH = do_HEAD = do_OPTIONS = \
            _method_not_allowed

    return Handler


def make_server(host="127.0.0.1", port=DEFAULT_PORT, deps=None,
                allow_non_local=False):
    """Create (but do not start) the UI server.

    Binds loopback only unless allow_non_local is set; anything else is a
    ValueError before a socket is opened. deps is the dict from
    default_deps(), or a test's fakes with the same keys.
    """
    if not is_local_host(host) and not allow_non_local:
        raise ValueError(
            "refusing to bind %r: the Saint UI binds 127.0.0.1 (or "
            "localhost / ::1) unless you pass --allow-non-local" % (host,))
    if deps is None:
        deps = default_deps()
    server = http.server.ThreadingHTTPServer((host, port),
                                             _make_handler(deps))
    server.daemon_threads = True
    return server


def serve(args, out=None, err=None):
    """The ui command: create the server, print the URL, serve until
    Ctrl-C. Returns the exit code."""
    out = out if out is not None else sys.stdout
    err = err if err is not None else sys.stderr
    host = getattr(args, "host", "127.0.0.1")
    port = getattr(args, "port", DEFAULT_PORT)
    dirs = getattr(args, "dirs", None)
    try:
        server = make_server(host, port, deps=default_deps(dirs),
                             allow_non_local=getattr(args,
                                                     "allow_non_local",
                                                     False))
    except ValueError as e:
        print("error: %s" % e, file=err)
        return 2
    except OSError as e:
        print("error: could not bind %s:%s (%s)" % (host, port, e),
              file=err)
        return 2
    if not is_local_host(host):
        print("WARNING: the UI is listening on a non-local address (%s). "
              "Anyone who can reach it can read the pages it serves."
              % host, file=err)
    url = "http://%s:%d/" % (host if ":" not in host else "[%s]" % host,
                             server.server_address[1])
    print("Saint UI listening on %s (Ctrl-C to stop). Manual start; "
          "nothing is enabled on boot." % url, file=out)
    print("The UI never writes a file except the memory size setting "
          "and the Basalt knob settings "
          "(only after your confirm in the page, logged with old and "
          "new values); it never runs a printed command, serves no file "
          "from disk and never deletes anything.", file=out)
    print("Press Ctrl+C to stop (%s)" % url, file=out)
    if getattr(args, "launch_browser", False) and \
            not getattr(args, "no_browser", False):
        open_browser(url)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        print("stopping (Ctrl-C); nothing was written", file=out)
    finally:
        server.server_close()
    return 0
