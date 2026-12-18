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
import sys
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
        "UPDATE-2-NOTES.md (measured tables, Dec 10 and Dec 11)",
        "bench/graph-update2-20261211-p14/RESULT.md",
        "bench/speedup-p21-20261211 (P21 GPU window 21)",
    ],
    "rows": [
        {"bar": "base", "build": "stock b12977, -ngl 99 --n-cpu-moe 22",
         "decode_tps": 33.7, "long_prefill_tps": 331.0,
         "identical_output": True,
         "source": "UPDATE-2-NOTES.md measured table (Dec 10)"},
        {"bar": "update1",
         "build": "crossover build + 3 GiB expert cache, direct I/O off",
         "decode_tps": 39.1, "long_prefill_tps": 481.9,
         "identical_output": True,
         "source": "UPDATE-2-NOTES.md phase 3 table (Dec 10)"},
        {"bar": "update1-control-p21",
         "build": "crossover cache 3072, direct I/O off, same window",
         "decode_tps": 37.22, "long_prefill_tps": 472.0,
         "identical_output": True,
         "source": "UPDATE-2-NOTES.md P21 window table (Dec 11)"},
        {"bar": "update2",
         "build": "graph-v1, no-draft crossover cache (P14 window)",
         "decode_tps": 39.74, "long_prefill_tps": 469.6,
         "identical_output": True,
         "source": "bench/graph-update2-20261211-p14/RESULT.md"},
        {"bar": "update2-candidate-dflash2-n8",
         "build": "crossover cache 2560 + DFlash2 Q8_0 draft, n-max 8",
         "decode_tps": 17.22, "long_prefill_tps": 457.6,
         "identical_output": False,
         "source": "UPDATE-2-NOTES.md P21 window table (Dec 11)",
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

    return {"find_models": find_models_json, "plan": plan_json,
            "os": os_json,
            "profile_slow": profile_slow_json,
            "engine_catalog": engine_catalog_json, "roofline": roofline_json,
            "cliff_replay": cliff_replay_json,
            "gpu_unlock": gpu_unlock_json, "export": export_bundle,
            "idle_hardware": idle_hardware_json,
            "memory": memory_json, "memory_save": memory_save,
            "basalt_knobs": basalt_knobs_json,
            "basalt_knob_save": basalt_knob_save}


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
.hidden { display: none; }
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
</style>
</head>
<body>
<header>
  <div class="halo" aria-hidden="true"></div>
  <div>
    <h1>Saint</h1>
    <p class="subtitle">A simple plan first. Expert details and controls are optional.</p>
  </div>
  <div style="margin-left:auto">
    <button id="simple-view" type="button" aria-pressed="true">Simple view</button>
    <button id="expert-view" type="button" aria-pressed="false">Expert settings</button>
    <button id="theme-toggle" type="button">toggle light / dark</button>
  </div>
</header>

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
</script>
</body>
</html>
"""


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
            elif path == "/api/export-results":
                self._error(405, "export-results takes a POST")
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
            if path == "/api/memory":
                self._memory_post()
                return
            if path == "/api/basalt-knobs":
                self._basalt_knob_post()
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
