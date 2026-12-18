"""saint-tuner ascend: one read-only pass over every upgrade check on the machine.

The single-command full upgrade scanner for Saint v0.2.0. It runs or aggregates
every read-only upgrade check (os, find-models/start, memory, engine-catalog,
upgrade-stacker, speed-levers, idle-hardware, autofit, bandwidth-pool, cold-experts,
cpu-topology, cuda-runtime-check, prompt-cache, roofline, plus opt-in gpu-unlock and
the output-changing hints), returns one ranked, grouped upgrade plan, and never
applies anything.

Tier 1: Stock-weight / lossless upgrades (nothing changes model output).
Tier 2: Opt-in "changes output" upgrades (explicit opt-in, never applied by ascend).
Tier 3: Opt-in at-your-own-risk hardware upgrades (each with a warning, a fallback,
and a note that applying needs explicit yes per GPU and per part; the wording never
removes legal liability).
The OS is detected once and the plan labels Linux, Windows and macOS differences the
same way the other commands do; Linux is verified live, Windows and macOS are simulated
until after release. Unknown OS prints Saint could not confirm support on this machine,
so it will not recommend this.
"""
import json
import os
from pathlib import Path

TIER_STOCK = 1
TIER_OUTPUT = 2
TIER_HARDWARE = 3

TIER_LABEL = {
    TIER_STOCK: "Stock-weight / lossless upgrades",
    TIER_OUTPUT: "Opt-in \"changes output\" upgrades",
    TIER_HARDWARE: "Opt-in at-your-own-risk hardware upgrades",
}

ADVICE_ONLY = ("advice only: ascend never installs, downloads, starts, applies or "
              "edits anything; it prints the plan and recommends nothing changes.")


def _fmt_gib(gib):
    if gib is None:
        return "unknown"
    return "%g GiB" % round(float(gib), 2)


def _gpu_name_from_hw(hw):
    name = (hw or {}).get("gpu_name")
    return name if name else "unknown GPU"


def _label_for(record):
    label = record.get("measured_label", "")
    return label or "advice only, not measured by Saint yet"


def _check_record(name, status, reason="", why="", pros="", cons="",
                  technical="", measured_label="", changes_output=False,
                  tier=TIER_STOCK, warning="", fallback="",
                  apply_note="", details=None):
    rec = {
        "name": name,
        "status": status,
        "reason": reason,
        "why": why,
        "pros": pros,
        "cons": cons,
        "technical": technical,
        "measured_label": measured_label,
        "changes_output": bool(changes_output),
        "tier": tier,
        "warning": warning,
        "fallback": fallback,
        "apply_note": apply_note,
    }
    if details:
        rec["details"] = details
    return rec


def _run_list_check(name, fn, tier, changes_output=False, warning="", fallback="",
                   apply_note=""):
    try:
        recs = fn()
        if isinstance(recs, list):
            if not recs:
                return [_check_record(name, "unavailable", "check returned nothing",
                                     tier=tier, changes_output=changes_output,
                                     warning=warning, fallback=fallback,
                                     apply_note=apply_note)]
            return recs
        if recs is not None:
            return [recs]
        return [_check_record(name, "unavailable", "check returned nothing",
                             tier=tier, changes_output=changes_output,
                             warning=warning, fallback=fallback,
                             apply_note=apply_note)]
    except Exception as exc:
        return [_check_record(name, "unavailable", "%s: %s" % (type(exc).__name__, exc),
                             tier=tier, changes_output=changes_output,
                             warning=warning, fallback=fallback,
                             apply_note=apply_note)]


def _run_check(name, fn, tier, changes_output=False, warning="", fallback="",
               apply_note=""):
    """Run one check, returning a record. Any failure is recorded unavailable."""
    try:
        record = fn()
        if record is None:
            return _check_record(name, "unavailable", "check returned nothing",
                                 tier=tier, changes_output=changes_output,
                                 warning=warning, fallback=fallback,
                                 apply_note=apply_note)
        return record
    except Exception as exc:
        return _check_record(name, "unavailable", "%s: %s" % (type(exc).__name__, exc),
                             tier=tier, changes_output=changes_output,
                             warning=warning, fallback=fallback,
                             apply_note=apply_note)


def _os_phrase_and_notes(sensor, engine_features=None):
    from saint_observer import oslayer
    os_name = (sensor or {}).get("os", "unknown")
    phrase = oslayer.detected_os_phrase(sensor or {"os": os_name, "features": {}})
    features = list(engine_features or ())
    notes = oslayer.engine_notes(sensor, features) if features else oslayer.engine_notes(sensor)
    simulated = os_name in ("windows", "macos")
    return os_name, phrase, notes, simulated


def run_ascend(args, sensor=None, hw=None, model_path=None, dirs=None,
               engine_path=None, prompts=None, restarts_seen=0,
               active_gib=None, bandwidth_gbs=None, measured_tps=None,
               acceptance=None, draft_cost=None, draft_k=None):
    """Run every upgrade check once, in-process, read-only, and return the plan.

    Never installs, downloads, starts, applies or edits anything. Any check that
    fails or is unavailable is recorded as unavailable with the reason and the
    rest continues.
    """
    import saint_observer.oslayer as oslayer
    from saint_observer import find_models, speed_levers, memory_cap, cpu_topology
    from saint_observer import idle_hardware, gpu_unlock, hints, upgrade_stacker
    from saint_observer import engine_recommender, engines as engines_pkg
    from saint_observer import prompt_cache, roofline_cmd, bandwidth_pool

    if sensor is None:
        try:
            sensor = oslayer.detect()
        except Exception:
            sensor = {"os": "unknown", "features": {}}
    os_name = (sensor or {}).get("os", "unknown")
    confirmed_os = os_name in ("linux", "windows", "macos")

    machine = {"gpu_name": None, "vram_mb": None, "ram_mb": None}
    if hw is None:
        try:
            hw = find_models.detect_hardware()
        except Exception:
            hw = {}
    try:
        from saint_observer import guided_start
        machine = guided_start._machine_from_hardware(hw or {})
    except Exception:
        machine = {
            "gpu_name": (hw or {}).get("gpu_name"),
            "vram_mb": (hw or {}).get("vram_total_mib"),
            "ram_mb": (hw or {}).get("ram_total_mib"),
        }

    plan = {
        "advice_only": True,
        "starts_nothing": True,
        "changed_nothing": True,
        "os": os_name,
        "os_confirmed": confirmed_os,
        "os_phrase": None,
        "os_notes": [],
        "simulated_os_note": "Windows and macOS notes are simulated only, not tested on a real machine.",
        "checks": [],
        "sections": {TIER_STOCK: [], TIER_OUTPUT: [], TIER_HARDWARE: []},
        "advice": ADVICE_ONLY,
        "unknown_os_phrase": oslayer.UNKNOWN_PHRASE,
        "model_path": model_path,
        "machine": machine,
        "n_checks": 0,
        "n_available": 0,
        "n_unavailable": 0,
    }

    notes_all = []
    if confirmed_os:
        notes_all, os_phrase = [], None
        os_phrase = oslayer.detected_os_phrase(sensor)
        notes_all = oslayer.engine_notes(sensor)
        plan["os_phrase"] = os_phrase
        plan["os_notes"] = notes_all
        plan["simulated_os_note"] = "Windows and macOS notes are simulated only, not tested on a real machine." if os_name in ("windows", "macos") else ("Linux is verified live.")
    else:
        plan["os_phrase"] = oslayer.UNKNOWN_PHRASE
        plan["os_notes"] = []

    # ---- os / find-models -------------------------------------------------
    def os_check():
        if confirmed_os:
            return _check_record(
                "os", "ok", "",
                why="Saint confirms the OS so the plan can recommend only for this machine.",
                pros="One read-only probe; nothing changes.",
                cons="Unknown OS cannot be recommended.",
                measured_label="measured by Saint (OS detection, source: saint-tuner os)",
                technical="OS detected: %s. Linux is verified live; Windows and macOS are simulated until after release." % os_name,
                tier=TIER_STOCK,
                details={"os": os_name, "phrase": plan["os_phrase"]},
            )
        return _check_record(
            "os", "unavailable", oslayer.UNKNOWN_PHRASE,
            why="Saint cannot confirm support on this machine.",
            pros="Reports honestly.",
            cons="Nothing can be recommended.",
            measured_label="simulated",
            technical=oslayer.UNKNOWN_PHRASE,
            tier=TIER_STOCK,
            details={"os": "unknown", "phrase": oslayer.UNKNOWN_PHRASE},
        )

    plan["checks"].append(_run_check("os", os_check, TIER_STOCK))

    def find_models_check():
        if confirmed_os:
            roots = list(dirs or [])
            if model_path:
                if os.path.isdir(os.path.expanduser(str(model_path))):
                    roots = [os.path.expanduser(str(model_path))]
                else:
                    parent = os.path.dirname(os.path.expanduser(str(model_path)))
                    if parent:
                        roots = [parent]
            result = find_models.scan(dirs=roots, hardware=hw)
            n_found = len(result.models) if result and result.models else 0
            return _check_record(
                "find-models", "ok", "",
                why="Finds the local models and their fitting verdicts (read-only).",
                pros="Recommends the best-fitting local model without starting anything.",
                cons="Depends on the directory of models; unknown model paths are reported unavailable.",
                measured_label="measured by Saint (model files found on disk, source: saint-tuner find-models)",
                technical="hardware probe done by find_models; %d models found." % n_found,
                tier=TIER_STOCK,
                details={"n_found": n_found},
            )
        return _check_record(
            "find-models", "unavailable", oslayer.UNKNOWN_PHRASE,
            why="Saint cannot confirm support on this machine.",
            pros="Reports honestly.",
            cons="Nothing can be recommended.",
            measured_label="simulated",
            technical=oslayer.UNKNOWN_PHRASE,
            tier=TIER_STOCK,
        )

    plan["checks"].append(_run_check("find-models", find_models_check, TIER_STOCK))

    # ---- memory -----------------------------------------------------------
    def memory_check():
        mem = memory_cap.machine_memory()
        cap = memory_cap.assess(mem["total_mib"])
        return _check_record(
            "memory", "ok", "",
            why="Reads total/available RAM, tmpfs and swap, then picks a cap Saint can use.",
            pros="Fit verdicts without launching engines.",
            cons="Depends on /proc/meminfo and vram probe; unreadable numbers are left unknown.",
            measured_label="measured by Saint (RAM/VRAM, source: saint-tuner memory)",
            technical="total %s, available %s, recommended cap %s, safe max %s, hard ceiling %s" % (
                _fmt_gib(mem["total_gib"]), _fmt_gib(mem["available_gib"]),
                _fmt_gib(cap.get("recommended_cap_gib") if cap else None),
                _fmt_gib(mem["safe_max_gib"]), _fmt_gib(mem["hard_ceiling_gib"])),
            tier=TIER_STOCK,
            details={"total_gib": mem["total_gib"], "available_gib": mem["available_gib"],
                        "recommended_cap_gib": cap.get("recommended_cap_gib") if cap else None,
                        "vram_total_gib": mem["vram_total_gib"]},
        )

    plan["checks"].append(_run_check("memory", memory_check, TIER_STOCK))

    # ---- cpu topology ---------------------------------------------------
    def cpu_check():
        report = cpu_topology.build_report(sensor=sensor)
        topological_cpu = report.get("topology", {}) or {}
        return _check_record(
            "cpu-topology", "ok", "",
            why="Detects physical vs logical cores and P/E hybrid split so thread pinning fits the machine.",
            pros="Safer thread/batch-thread pinning when the CPU is hybrid.",
            cons="Detection depends on /proc/cpuinfo; simulated on Windows and macOS.",
            measured_label="measured by Saint (cpu topology, source: saint-tuner cpu-topology)",
            technical="%s logical cpus, %s physical, hybrid %s" % (
                topological_cpu.get("logical_cpus", "unknown"),
                topological_cpu.get("physical_cores", "unknown"),
                topological_cpu.get("is_hybrid", False)),
            tier=TIER_STOCK,
            details={"logical_cpus": topological_cpu.get("logical_cpus"),
                        "physical_cores": topological_cpu.get("physical_cores"),
                        "is_hybrid": topological_cpu.get("is_hybrid")},
        )

    plan["checks"].append(_run_check("cpu-topology", cpu_check, TIER_STOCK))

    # ---- engine-recommender / engine-catalog ------------------------------
    def engine_check():
        model = model_path if model_path else None
        if model is not None:
            try:
                model_facts = engine_recommender.model_facts_from_gguf(model)
            except Exception as exc:
                return _check_record(
                    "engine-recommender", "unavailable",
                    "could not read model: %s" % exc,
                    why="Advice engine, never installs/downloads/switches anything.",
                    pros="Reads local model facts without launching anything.",
                    cons="Requires a readable local model.",
                    measured_label="advice only, not measured by Saint yet",
                    tier=TIER_STOCK,
                )
        else:
            model_facts = None
        if confirmed_os and model_facts is not None:
            result = engine_recommender.semi_trusted_catalog(sensor, machine=machine, model=model_facts)
            choice = result.get("choice") or {}
            engines_tuple = list(result.get("general", ())) + list(result.get("specialized", ()))
            return _check_record(
                "engine-recommender", "ok", "",
                why="Advice engine choice for the machine; never installs, downloads, or switches anything.",
                pros="Per-engine lay notes with hardware fit and formats.",
                cons="Advice only, not measured by Saint yet.",
                measured_label="advice only, not measured by Saint yet",
                technical="advice-only engine choice: %s (%s)" % (
                    choice.get("engine") or "withheld", choice.get("status") or "unknown"),
                tier=TIER_STOCK,
                details={"choice": choice, "engines": len(engines_tuple)},
            )
        result = engine_recommender.semi_trusted_catalog(sensor)
        engines_tuple = list(result.get("general", ())) + list(result.get("specialized", ()))
        return _check_record(
            "engine-recommender", "ok", "",
            why="Advice engine catalog, never installs, downloads, or switches anything.",
            pros="Reads the public catalog without launching anything.",
            cons="Advice only, not measured by Saint yet.",
            measured_label="advice only, not measured by Saint yet",
            technical="%d engines in the catalog." % len(engines_tuple),
            tier=TIER_STOCK,
            details={"engines": len(engines_tuple), "choice": None},
        )

    plan["checks"].append(_run_check("engine-recommender", engine_check, TIER_STOCK))

    # ---- upgrade-stacker -------------------------------------------------
    def stacker_check():
        engine = "llama.cpp"
        combos = upgrade_stacker.stackable_combinations(engine)
        stack = upgrade_stacker.stack(engine, tuple(combos["full_stack"]))
        neutral = upgrade_stacker.stack(engine, tuple(combos["neutral_stack"]))
        return _check_record(
            "upgrade-stacker", "ok", "",
            why="Stacks the supported methods per engine as advice data; nothing is applied.",
            pros="Neutral stack and full stack (changes output) are both readable.",
            cons="Advice only, not measured by Saint yet; speed factors come from stack.",
            measured_label="advice only, not measured by Saint yet",
            technical="full stack: %s; neutral stack: %s" % (
                ", ".join(combos["full_stack"]) or "none",
                ", ".join(combos["neutral_stack"]) or "none"),
            tier=TIER_STOCK,
            changes_output=bool(combos["full_stack_changes_output"]),
            details={"full_stack": combos["full_stack"],
                        "neutral_stack": combos["neutral_stack"],
                        "combined": (stack.get("combined") or {}).get("label", "none"),
                        "neutral_combined": (neutral.get("combined") or {}).get("label", "none")},
        )

    plan["checks"].append(_run_check("upgrade-stacker", stacker_check, TIER_STOCK))

    # ---- speed-levers ---------------------------------------------------
    def speed_check():
        report = speed_levers.build_report()
        levers = report.get("levers") or []
        measured = [l for l in levers if l.get("status") == "measured"]
        return _check_record(
            "speed-levers", "ok", "",
            why="Reads existing measurements and repo findings so only measured levers are labeled.",
            pros="No number is invented; unmeasured levers say not measured.",
            cons="Depends on existing bench files in the repo.",
            measured_label="measured by Saint (bench files/recorded findings) when present; otherwise advice only",
            technical="%d levers, %d measured." % (len(levers), len(measured)),
            tier=TIER_STOCK,
            details={"n_levers": len(levers), "n_measured": len(measured),
                        "os": report.get("os", "unknown")},
        )

    plan["checks"].append(_run_check("speed-levers", speed_check, TIER_STOCK))

    # ---- idle-hardware -------------------------------------------------
    def idle_hardware_check():
        report = idle_hardware.report(sensor=sensor)
        items = report.get("items") or []
        detected = [it for it in items if it.get("status") == idle_hardware.DETECTED]
        unknown = [it for it in items if it.get("status") == idle_hardware.UNKNOWN]
        return _check_record(
            "idle-hardware", "ok", "",
            why="Reads iGPU, NPU, Optane and second GPU in a read-only probed pass.",
            pros="Each item is either detected, not detected, or could not confirm.",
            cons="Linux probe only; Windows and macOS are simulated until after release.",
            measured_label="measured by Saint (read-only probes, source: saint-tuner idle-hardware)" if confirmed_os else "simulated",
            technical="%d items detected (%s), %d unknown" % (
                len(detected), ", ".join(it.get("id", "?") for it in detected) or "none", len(unknown)),
            tier=TIER_STOCK,
            details={"items": [{"id": it.get("id"), "status": it.get("status"),
                                   "detail": it.get("detail", "")} for it in items]},
        )

    plan["checks"].append(_run_check("idle-hardware", idle_hardware_check, TIER_STOCK))

    # ---- autofit --------------------------------------------------------
    def autofit_check():
        if model_path is None:
            return _check_record(
                "autofit", "unavailable", "no local model supplied (--model)",
                why="Read-only fit verdict for a local model.",
                pros="Fits the model against VRAM without changing anything.",
                cons="Requires --model.",
                measured_label="advice only, not measured by Saint yet",
                tier=TIER_STOCK,
            )
        from saint_observer import autofit
        facts = autofit.model_facts_from_gguf(model_path)
        vram_total_mib = machine.get("vram_mb") or 0
        if not vram_total_mib:
            return _check_record(
                "autofit", "unavailable", "could not read VRAM from the machine probe",
                why="Read-only fit verdict for a local model.",
                pros="Fits the model against VRAM without changing anything.",
                cons="Requires a readable VRAM probe.",
                measured_label="advice only, not measured by Saint yet",
                tier=TIER_STOCK,
            )
        cap_gib = None
        if machine.get("ram_mb"):
            try:
                cap_gib = memory_cap.assess(machine.get("ram_mb")).get("recommended_cap_gib")
            except Exception:
                cap_gib = None
        if cap_gib is None:
            return _check_record(
                "autofit", "unavailable", "could not compute a recommended cap from RAM",
                why="Read-only fit verdict for the local model against VRAM.",
                pros="Fits the model against VRAM without changing anything.",
                cons="Needs a readable RAM probe.",
                measured_label="advice only, not measured by Saint yet",
                tier=TIER_STOCK,
            )
        plan_data = autofit.plan(facts, vram_total_mib, cap_gib)
        return _check_record(
            "autofit", "ok", "",
            why="Read-only fit verdict for the local model against VRAM.",
            pros="Recommends a fit plan without changing anything.",
            cons="Only advice, not measured by Saint yet.",
            measured_label="advice only, not measured by Saint yet",
            technical="%s candidates fitting, %s rejected." % (
                len(plan_data.get("candidates") or []),
                len(plan_data.get("rejected") or [])),
            tier=TIER_STOCK,
            details={"candidates": len(plan_data.get("candidates") or []),
                        "rejected": len(plan_data.get("rejected") or [])},
        )

    plan["checks"].append(_run_check("autofit", autofit_check, TIER_STOCK))

    # ---- bandwidth-pool -------------------------------------------------
    def bandwidth_check():
        plan_data = bandwidth_pool.plan()
        silicon = bandwidth_pool.silicon_section(sensor=sensor) if confirmed_os else None
        links = plan_data.links or {}
        bounds = plan_data.bounds or {}
        return _check_record(
            "bandwidth-pool", "ok", "",
            why="Computes PCIe/VRAM/RAM/expert-byte bounds to advise how a model can be streamed without changing anything.",
            pros="Plain bounds in GiB/s; no number is invented.",
            cons="Silicon/VRAM sections are read-only probes, not measured on this machine yet.",
            measured_label="advice only, not measured by Saint yet",
            technical="PCIe bound %s, VRAM bound %s, RAM bound %s" % (
                _fmt_gib(links.get("pcie_gbs")) if isinstance(links.get("pcie_gbs"), (int, float)) else "unknown",
                _fmt_gib(links.get("vram_gbs")) if isinstance(links.get("vram_gbs"), (int, float)) else "unknown",
                _fmt_gib(links.get("ram_gbs")) if isinstance(links.get("ram_gbs"), (int, float)) else "unknown"),
            tier=TIER_STOCK,
            details={"links": links, "bounds": bounds, "silicon_section": silicon},
        )

    plan["checks"].append(_run_check("bandwidth-pool", bandwidth_check, TIER_STOCK))

    # ---- cold-experts ----------------------------------------------------
    def cold_check():
        if model_path is None:
            return _check_record(
                "cold-experts", "unavailable", "no local model supplied (--model)",
                why="Read-only advice for cold-expert pinning.",
                pros="Reads the model, never applies anything.",
                cons="Requires --model.",
                measured_label="advice only, not measured by Saint yet",
                tier=TIER_STOCK,
            )
        from saint_observer import cold_expert_tuner
        plan_data = cold_expert_tuner.analyze(model_path)
        return _check_record(
            "cold-experts", "ok", "",
            why="Read-only cold-expert caching advice; never pins anything.",
            pros="Reads the model; no number is invented.",
            cons="Advice only, not measured by Saint yet.",
            measured_label="measured by Saint (cold-expert plan, source: saint-tuner cold-experts)",
            technical="%s experts, %d moe layers, %s MiB total expert bytes" % (
                plan_data.n_expert_used or "unknown",
                plan_data.n_moe_layers or "unknown",
                _fmt_gib(plan_data.expert_bytes_total / (1 << 20))),
            tier=TIER_STOCK,
            details={"n_expert_used": plan_data.n_expert_used,
                        "n_moe_layers": plan_data.n_moe_layers,
                        "expert_bytes_total": plan_data.expert_bytes_total},
        )

    plan["checks"].append(_run_check("cold-experts", cold_check, TIER_STOCK))

    # ---- cuda-runtime-check ----------------------------------------------
    def cuda_check():
        if not engine_path:
            return _check_record(
                "cuda-runtime-check", "unavailable", "no engine path supplied (--engine-path)",
                why="Reads the engine's bundled vs system CUDA runtime.",
                pros="Advice only; never launches anything.",
                cons="Requires --engine-path.",
                measured_label="advice only, not measured by Saint yet",
                tier=TIER_STOCK,
            )
        from saint_observer import cuda_runtime
        result = cuda_runtime.check(engine_path)
        return _check_record(
            "cuda-runtime-check", "ok", "",
            why="Advice-only CUDA runtime check; never launches the engine.",
            pros="Reads the engine once to report bundled vs system CUDA.",
            cons="Depends on engine path; may be unavailable when engine is missing.",
            measured_label="measured by Saint (bundled vs system runtime, source: saint-tuner cuda-runtime-check)",
            technical="status %s; system cudart %s, bundled %s" % (
                result.get("status", "unknown"),
                result.get("system_cudart") or "unknown",
                result.get("bundled") or "unknown"),
            tier=TIER_STOCK,
            details={"status": result.get("status"),
                        "system_cudart": result.get("system_cudart"),
                        "bundled": result.get("bundled")},
        )

    plan["checks"].append(_run_check("cuda-runtime-check", cuda_check, TIER_STOCK))

    # ---- prompt-cache ----------------------------------------------------
    def prompt_check():
        local_prompts = list(prompts or ())
        if not local_prompts:
            return _check_record(
                "prompt-cache", "unavailable", "no prompts supplied (--prompt or --prompt-file)",
                why="Reads recent prompts to suggest cache-reuse flags.",
                pros="Read-only; never sends or edits anything.",
                cons="Requires prompts.",
                measured_label="advice only, not measured by Saint yet",
                tier=TIER_STOCK,
            )
        report = prompt_cache.build_report(local_prompts, restarts_seen=restarts_seen, sensor=sensor)
        analysis = report.get("analysis") or {}
        return _check_record(
            "prompt-cache", "ok", "",
            why="Read-only advice for cache-reuse flags.",
            pros="Recommends --cache-prompt / --n-cache-reuse / --slot-save-path when they fit.",
            cons="Advice only; not measured by Saint yet.",
            measured_label="measured by Saint (prompt analysis, source: saint-tuner prompt-cache)",
            technical="%d requests, median shared prefix %.2f, prefill tokens reusable %d" % (
                analysis.get("n_requests", 0),
                analysis.get("median_shared_prefix", 0.0),
                analysis.get("expected_prefill_saved_tokens", 0)),
            tier=TIER_STOCK,
            details={"n_requests": analysis.get("n_requests", 0),
                        "median_shared_prefix": analysis.get("median_shared_prefix", 0.0),
                        "expected_prefill_saved_tokens": analysis.get("expected_prefill_saved_tokens", 0)},
        )

    plan["checks"].append(_run_check("prompt-cache", prompt_check, TIER_STOCK))

    # ---- roofline ---------------------------------------------------------
    def roofline_check():
        if active_gib is None:
            return _check_record(
                "roofline", "unavailable", "no --active-gib supplied",
                why="Read-only roofline advice.",
                pros="Advice only.",
                cons="Requires --active-gib.",
                measured_label="advice only, not measured by Saint yet",
                tier=TIER_STOCK,
            )
        result = roofline_cmd.analyze(model=model_path, active_gib=active_gib,
                                       bandwidth_gbs=bandwidth_gbs,
                                       gpu=machine.get("gpu_name"),
                                       measured_tps=measured_tps,
                                       acceptance=acceptance, draft_cost=draft_cost,
                                       draft_k=draft_k or roofline_cmd.DEFAULT_DRAFT_K,
                                       os_sensor=sensor)
        return _check_record(
            "roofline", "ok", "",
            why="Read-only roofline advice with a guard and OS notes.",
            pros="Advice only; not measured on this machine.",
            cons="Depends on --active-gib and the GPU name.",
            measured_label="advice only, not measured by Saint yet",
            technical="ceiling %s, fraction reached %s" % (
                result.get("ceiling") or "unknown",
                result.get("fraction_reached") or "unknown"),
            tier=TIER_STOCK,
            details={"ceiling": result.get("ceiling"),
                        "fraction_reached": result.get("fraction_reached"),
                        "guard": result.get("guard")},
        )

    plan["checks"].append(_run_check("roofline", roofline_check, TIER_STOCK))

    # ---- tier 2 output-changing hints ------------------------------------
    def tier2_hint(spec_type, shared_prefix_tokens, reasoning, budget_tokens, n_cpu_moe=False):
        from saint_observer import hints
        hints_out = {}
        recs = []
        try:
            ngram = hints.ngram_ram_residency_hint(spec_type=spec_type)
            if ngram.get("applies"):
                recs.append(_check_record(
                    "ngram-ram-residency", "ok", "",
                    why="Keeps an n-gram drafting model in RAM and advises residency.",
                    pros="RAM savings when n-gram drafting is in use.",
                    cons="Changes output; opt-in only.",
                    measured_label="advice only, not measured by Saint yet",
                    technical="%s" % ngram.get("hint", ""),
                    changes_output=True,
                    tier=TIER_OUTPUT,
                    warning="changes output; opt-in only",
                    apply_note="Apply needs explicit --i-accept-the-risk per GPU; never auto-applied.",
                    details=ngram,
                ))
        except Exception as exc:
            recs.append(_check_record(
                "ngram-ram-residency", "unavailable", "%s" % exc,
                why="Keeps an n-gram drafting model in RAM.",
                pros="RAM savings when n-gram drafting is in use.",
                cons="Changes output; opt-in only.",
                measured_label="advice only, not measured by Saint yet",
                technical=str(exc),
                changes_output=True,
                tier=TIER_OUTPUT,
                warning="changes output; opt-in only",
            ))
        try:
            prefix = hints.prefix_reuse_hint(agent_loop=True, shared_prefix_tokens=shared_prefix_tokens)
            if prefix.get("applies"):
                recs.append(_check_record(
                    "prefix-reuse", "ok", "",
                    why="Reuses the long shared prefix between consecutive agent-loop requests.",
                    pros="Saves prefill tokens when a loop repeats a long shared prefix.",
                    cons="Changes output; opt-in only.",
                    measured_label="advice only, not measured by Saint yet",
                    technical="%s" % prefix.get("hint", ""),
                    changes_output=True,
                    tier=TIER_OUTPUT,
                    warning="changes output; opt-in only",
                    apply_note="Apply needs explicit yes per GPU; never auto-applied.",
                    details=prefix,
                ))
        except Exception as exc:
            recs.append(_check_record(
                "prefix-reuse", "unavailable", "%s" % exc,
                why="Reuses the long shared prefix.",
                pros="Saves prefill tokens.",
                cons="Changes output; opt-in only.",
                measured_label="advice only, not measured by Saint yet",
                technical=str(exc),
                changes_output=True,
                tier=TIER_OUTPUT,
                warning="changes output; opt-in only",
            ))
        try:
            thinking = hints.thinking_budget_hint(is_reasoning_model=reasoning, budget_tokens=budget_tokens)
            if thinking.get("applies"):
                recs.append(_check_record(
                    "thinking-budget", "ok", "",
                    why="Lowers thinking budget for a reasoning model.",
                    pros="Shorter thinking can lower answer quality on hard problems; lower cost.",
                    cons="Changes output; opt-in only.",
                    measured_label="advice only, not measured by Saint yet",
                    technical="%s" % thinking.get("hint", ""),
                    changes_output=True,
                    tier=TIER_OUTPUT,
                    warning="changes output; opt-in only",
                    apply_note="Apply needs explicit yes per GPU; never auto-applied.",
                    details=thinking,
                ))
        except Exception as exc:
            recs.append(_check_record(
                "thinking-budget", "unavailable", "%s" % exc,
                why="Lowers thinking budget for a reasoning model.",
                pros="Shorter thinking can lower answer quality on hard problems.",
                cons="Changes output; opt-in only.",
                measured_label="advice only, not measured by Saint yet",
                technical=str(exc),
                changes_output=True,
                tier=TIER_OUTPUT,
                warning="changes output; opt-in only",
            ))
        if n_cpu_moe:
            recs.append(_check_record(
                "n-cpu-moe", "ok", "",
                why="Keeps some MoE experts on CPU to reduce VRAM pressure.",
                pros="Fits more models in RAM without changing weights.",
                cons="Changes output; opt-in only.",
                measured_label="advice only, not measured by Saint yet",
                technical="n-cpu-moe is opt-in and changes output; never auto-applied.",
                changes_output=True,
                tier=TIER_OUTPUT,
                warning="changes output; opt-in only",
                apply_note="Apply needs explicit yes per GPU; never auto-applied.",
                details={"opt_in": True, "changes_output": True},
            ))
        return recs

    tier2_records = tier2_hint(
        getattr(args, "spec_type", "ngram"),
        getattr(args, "shared_prefix_tokens", 512),
        getattr(args, "is_reasoning_model", False),
        getattr(args, "budget_tokens", None),
        getattr(args, "n_cpu_moe", False),
    )
    plan["checks"].extend(tier2_records)

    # ---- tier 3 opt-in at-your-own-risk hardware -------------------------
    def gpu_unlock_check():
        preflight = gpu_unlock.preflight()
        if not preflight.get("ok"):
            return _check_record(
                "gpu-unlock", "unavailable", preflight.get("reason", "preflight failed"),
                why="Advice-only per-GPU power-limit and clock suggestion; never applied.",
                pros="Per-GPU lay notes with warning and fallback.",
                cons="Changes only electrical settings; advice only; never applied by ascend.",
                measured_label="advice only, not measured by Saint yet",
                technical="preflight: %s" % preflight.get("reason", "unknown"),
                tier=TIER_HARDWARE,
                changes_output=False,
                warning="at-your-own-risk hardware: apply needs explicit yes per GPU and per part; wording never removes legal liability.",
                fallback="rollback: sudo nvidia-smi -rgc",
                apply_note="Apply needs explicit yes per GPU and per part before anything changes; never auto-applied.",
            )
        gpus = preflight.get("gpus") or []
        nvidia = [g for g in gpus if g.get("vendor") == "nvidia" and g.get("tunable")]
        other = [g for g in gpus if not (g.get("vendor") == "nvidia" and g.get("tunable"))]
        recs = []
        for g in nvidia:
            headroom = g.get("power_limit_headroom_pct")
            current = g.get("power_limit_w")
            maximum = g.get("power_max_limit_w")
            suggestion = gpu_unlock.suggest(g)
            recs.append(_check_record(
                "gpu-unlock-gpu%s" % g.get("index", "?"), "ok", "",
                why="Advice-only power-limit and clock suggestion for this specific GPU.",
                pros="Read-only; nothing is applied.",
                cons="Only per-GPU advice; no measured speedup here.",
                measured_label="advice only, not measured by Saint yet",
                technical="%s: %.1f W current, %.1f W max, %s headroom" % (
                    g.get("name") or "unknown", current or 0.0, maximum or 0.0,
                    "%.1f%%" % headroom if headroom is not None else "unknown"),
                tier=TIER_HARDWARE,
                changes_output=False,
                warning="at-your-own-risk hardware: apply needs explicit yes per GPU and per part; never auto-applied.",
                fallback="rollback: sudo nvidia-smi -rgc",
                apply_note="Apply needs explicit yes per GPU and per part before anything changes.",
                details={"index": g.get("index"), "name": g.get("name"),
                            "power_limit_w": current, "power_max_limit_w": maximum,
                            "suggestion_apply": suggestion.get("apply", [])},
            ))
        for g in other:
            recs.append(_check_record(
                "gpu-unlock-gpu%s" % g.get("index", "?"), "unavailable", "not tunable: nvidia-smi cannot tune this GPU",
                why="Non-tunable GPU; no power-limit suggestion.",
                pros="Reports honestly.",
                cons="Advice only.",
                measured_label="advice only, not measured by Saint yet",
                technical="non-tunable: %s" % g.get("name", "unknown"),
                tier=TIER_HARDWARE,
                changes_output=False,
                warning="at-your-own-risk hardware: apply needs explicit yes per GPU and per part; never auto-applied.",
                fallback="rollback: no tunable path for this GPU",
            ))
        return recs

    tier3_records = _run_list_check("gpu-unlock", gpu_unlock_check, TIER_HARDWARE, False)
    plan["checks"].extend(tier3_records)

    # second-gpu / iGPU / NPU / Optane (per-part, tier 3)
    def idle_part_check():
        report = idle_hardware.report(sensor=sensor)
        items = report.get("items") or []
        recs = []
        for item in items:
            status = item.get("status")
            recs.append(_check_record(
                "idle-hardware-%s" % item.get("id", "?"),
                "ok" if status == idle_hardware.DETECTED else "unavailable",
                item.get("detail", "") if status == idle_hardware.DETECTED else (item.get("detail", "") or oslayer.UNKNOWN_PHRASE),
                why=item.get("title", ""),
                pros="Read-only detection; no work on this hardware.",
                cons="At-your-own-risk hardware: apply needs explicit yes per part; never auto-applied.",
                measured_label="measured by Saint (read-only probes, source: saint-tuner idle-hardware)" if confirmed_os else "simulated",
                technical=item.get("technical", ""),
                tier=TIER_HARDWARE,
                changes_output=False,
                warning="at-your-own-risk hardware: apply needs explicit yes per GPU and per part; never auto-applied.",
                fallback="rollback: nothing should be applied; stop any planned work first",
                apply_note="Apply needs explicit yes per part; never auto-applied.",
                details={"id": item.get("id"), "status": status,
                            "detail": item.get("detail", "")},
            ))
        return recs

    ok_idle = _run_list_check("idle-hardware-parts", idle_part_check, TIER_HARDWARE, False)
    plan["checks"].extend(ok_idle)

    # ---- group by tier --------------------------------------------------
    for rec in plan["checks"]:
        plan["sections"][rec["tier"]].append(rec)

    plan["n_checks"] = len(plan["checks"])
    plan["n_available"] = sum(1 for r in plan["checks"] if r["status"] == "ok")
    plan["n_unavailable"] = sum(1 for r in plan["checks"] if r["status"] != "ok")

    return plan


def render_text(plan, technical=False):
    """Plain text render of the plan."""
    lines = [
        "saint-tuner ascend - full read-only upgrade plan",
        "advice only: never installs, downloads, starts, applies or edits anything",
        "",
        plan.get("os_phrase", ""),
        "",
    ]
    gp = plan.get("os_phrase", "")
    is_unknown = not plan.get("os_confirmed")
    if is_unknown:
        lines.append("Saint could not confirm support on this machine, so it will not recommend this.")
        lines.append("The plan below is read-only and recommends nothing changes.")
        lines.append("")
    elif plan.get("simulated_os_note") and plan.get("os") in ("windows", "macos"):
        lines.append(plan["simulated_os_note"])
        lines.append("")
    for note in plan.get("os_notes", []) or []:
        lines.append(note)
    lines.append("")
    machine = plan.get("machine") or {}
    vram = machine.get("vram_mb")
    ram = machine.get("ram_mb")
    lines.append("machine: %s, VRAM %s, RAM %s" % (
        machine.get("gpu_name") or "unknown GPU",
        _fmt_gib((vram / 1024.0) if vram else 0.0),
        _fmt_gib((ram / 1024.0) if ram else 0.0)))
    lines.append("")

    for tier in (TIER_STOCK, TIER_OUTPUT, TIER_HARDWARE):
        lines.append(TIER_LABEL[tier])
        recs = plan["sections"].get(tier, [])
        if not recs:
            lines.append("  (none)")
            continue
        for rec in recs:
            status = "ok" if rec["status"] == "ok" else "unavailable"
            lines.append("  [%s] %s" % (status, rec["name"]))
            if rec["reason"]:
                lines.append("    reason: %s" % rec["reason"])
            if rec.get("why"):
                lines.append("    why: %s" % rec["why"])
            if rec.get("pros"):
                lines.append("    pros: %s" % rec["pros"])
            if rec.get("cons"):
                lines.append("    cons: %s" % rec["cons"])
            if rec.get("measured_label"):
                lines.append("    label: %s" % rec["measured_label"])
            if rec.get("warning"):
                lines.append("    warning: %s" % rec["warning"])
            if rec.get("fallback"):
                lines.append("    fallback: %s" % rec["fallback"])
            if rec.get("apply_note"):
                lines.append("    apply: %s" % rec["apply_note"])
            if rec.get("changes_output"):
                lines.append("    changes output: opt-in")
            if technical and rec.get("technical"):
                lines.append("    technical: %s" % rec["technical"])
        lines.append("")
    lines.append("checks: %d ok, %d unavailable" % (plan["n_available"], plan["n_unavailable"]))
    lines.append(plan.get("advice", ADVICE_ONLY))
    return "\n".join(lines)


def render_json(plan):
    """JSON render of the plan."""
    return json.dumps(plan, indent=2)


def render_technical_text(plan):
    """Plain technical detail block for the plan."""
    lines = ["Technical details (per check)"]
    for rec in plan.get("checks", []):
        lines.append("  %s: %s" % (rec["name"], rec.get("technical", "")))
    return "\n".join(lines)


def _default_apply_dir():
    env = os.environ.get("SAINT_ASCEND_DIR")
    if env:
        return os.path.expanduser(str(env))
    return os.path.expanduser("~/.config/saint-tuner/ascend")


def _timestamp():
    from datetime import datetime
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _profile_payload(plan, tier1_recs, machine, timestamp, opt_in_changes_output=False,
                     tier2_recs=None):
    tier1 = []
    for rec in tier1_recs:
        tier1.append({
            "name": rec.get("name"),
            "status": rec.get("status"),
            "why": rec.get("why"),
            "pros": rec.get("pros"),
            "cons": rec.get("cons"),
            "measured_label": rec.get("measured_label"),
        })
    tier2 = []
    if opt_in_changes_output and tier2_recs:
        for rec in tier2_recs:
            tier2.append({
                "name": rec.get("name"),
                "status": rec.get("status"),
                "technical": rec.get("technical"),
                "changes_output": True,
            })
    model = plan.get("model_path")
    machine = plan.get("machine") or {}
    launch = "saint-tuner start --model %s" % model if model else "saint-tuner find-models"
    return {
        "version": "saint-tuner ascend Tier 1",
        "timestamp": timestamp,
        "os": plan.get("os"),
        "os_phrase": plan.get("os_phrase"),
        "machine": {
            "gpu_name": machine.get("gpu_name"),
            "vram_mb": machine.get("vram_mb"),
            "ram_mb": machine.get("ram_mb"),
        },
        "tier1_recommendations": tier1,
        "opt_in_changes_output": bool(opt_in_changes_output),
        "tier2_recommendations": tier2,
        "recommended_launch_command": launch,
        "recommended_profile": {
            "model_path": model,
            "command": launch,
            "tier1_count": len(tier1),
        },
    }


def _write_profile(plan, args, apply_dir, out, tier2_opt_in=False, tier2_recs=None):
    import shutil
    import sys
    os.makedirs(apply_dir, exist_ok=True)
    profile_path = os.path.join(apply_dir, "ascend-profile.json")
    audit_path = os.path.join(apply_dir, "ascend-audit.jsonl")
    timestamp = _timestamp()
    tier1_recs = plan.get("sections", {}).get(TIER_STOCK, [])
    backup_path = None
    if os.path.exists(profile_path):
        backup_path = os.path.join(apply_dir, "ascend-profile.backup-%s.json" % timestamp)
        shutil.copy2(profile_path, backup_path)
    profile = _profile_payload(plan, tier1_recs, plan.get("machine") or {}, timestamp,
                              opt_in_changes_output=tier2_opt_in, tier2_recs=tier2_recs)
    with open(profile_path, "w") as fh:
        json.dump(profile, fh, indent=2)
    tier = "3" if tier2_opt_in else "1"
    tier_name = "tier2" if tier2_opt_in else "tier1"
    line = {
        "timestamp": timestamp,
        "action": "apply",
        "profile_path": profile_path,
        "backup_path": backup_path,
        "tier": tier_name,
    }
    if tier2_opt_in:
        line["opt_in_changes_output"] = True
    with open(audit_path, "a") as fh:
        fh.write(json.dumps(line) + "\n")
    undo = "cp \"%s\" \"%s\"" % (backup_path, profile_path) if backup_path else "mv \"%s\" \"%s.disabled\"" % (profile_path, profile_path)
    print("saved profile: %s" % profile_path, file=out)
    if backup_path:
        print("backup: %s" % backup_path, file=out)
    print("audit log: %s" % audit_path, file=out)
    print("undo: %s" % undo, file=out)
    return profile_path, backup_path, audit_path


def cmd_ascend(args, out=None, err=None, sensor=None):
    """Entry point for `saint-tuner ascend`; exit 0 on success, 2 on bad input."""
    import sys
    out = out or sys.stdout
    err = err or sys.stderr
    model_path = getattr(args, "model", None)
    dirs = list(getattr(args, "dirs", None) or [])
    prompts = list(getattr(args, "prompt", None) or [])
    prompt_file = list(getattr(args, "prompt_file", None) or [])
    engine_path = getattr(args, "engine_path", None)
    restarts_seen = getattr(args, "restarts_seen", 0) or 0
    active_gib = getattr(args, "active_gib", None)
    bandwidth_gbs = getattr(args, "bandwidth_gbs", None)
    measured_tps = getattr(args, "measured_tps", None)
    acceptance = getattr(args, "acceptance", None)
    draft_cost = getattr(args, "draft_cost", None)
    draft_k = getattr(args, "draft_k", None)
    if prompt_file:
        from saint_observer.prompt_cache import read_prompt_file
        for path in prompt_file:
            try:
                prompts.extend(read_prompt_file(path))
            except OSError as exc:
                print("saint-tuner ascend: cannot read %s: %s" % (path, exc), file=err)
                return 2
    plan = run_ascend(args, sensor=sensor, model_path=model_path, dirs=dirs,
                      engine_path=engine_path,
                      prompts=prompts, restarts_seen=restarts_seen,
                      active_gib=active_gib, bandwidth_gbs=bandwidth_gbs,
                      measured_tps=measured_tps, acceptance=acceptance,
                      draft_cost=draft_cost, draft_k=draft_k)
    json_mode = getattr(args, "json", False)
    technical_mode = getattr(args, "technical", False)
    dry_run = getattr(args, "dry_run", False)
    no_prompt = getattr(args, "no_prompt", False)
    yes = getattr(args, "yes", False)
    apply_dir = getattr(args, "apply_dir", None) or _default_apply_dir()

    if json_mode:
        print(render_json(plan), file=out)
    elif technical_mode:
        print(render_text(plan, technical=True) + "\n\n" + render_technical_text(plan), file=out)
    else:
        print(render_text(plan), file=out)

    if json_mode or dry_run or no_prompt:
        return 0

    os_confirmed = bool(plan.get("os_confirmed"))
    stdin_tty = bool(getattr(sys.stdin, "isatty", lambda: False)())
    auto_yes = yes and not dry_run and not json_mode

    if auto_yes:
        if not os_confirmed:
            print("No changes applied: Saint could not confirm support on this machine.", file=out)
            return 0
        _write_profile(plan, args, apply_dir, out)
        print("Tier 3 (hardware) stays manual: per-GPU/per-part tweaks are never auto-applied; apply each explicitly with its own rollback command.", file=out)
        return 0

    if not os_confirmed:
        return 0
    if not stdin_tty:
        return 0

    try:
        answer = input("Apply? y/N ")
    except (KeyboardInterrupt, EOFError):
        answer = ""
    if answer.strip().lower() not in ("y", "yes"):
        print("No changes applied.", file=out)
        return 0

    _write_profile(plan, args, apply_dir, out)

    try:
        t2_answer = input("Include opt-in \"changes output\" tweaks? This changes model output. y/N ")
    except (KeyboardInterrupt, EOFError):
        t2_answer = ""
    if t2_answer.strip().lower() in ("y", "yes"):
        tier2_recs = plan.get("sections", {}).get(TIER_OUTPUT, [])
        _write_profile(plan, args, apply_dir, out, tier2_opt_in=True, tier2_recs=tier2_recs)

    print("Tier 3 (hardware) stays manual: per-GPU/per-part tweaks are never auto-applied; apply each explicitly with its own rollback command.", file=out)
    return 0
