"""Engine recommender (build step 41): advice only, never an action.

Reads the machine (GPU name, VRAM, RAM), the model (GGUF facts via
gguf_bytes), and the installed engines (build step 40 detection), checks
support per engine (architecture, quant, VRAM), and prints the estimate
table: prompt/decode tok/s with a low-high range, the basis, the memory fit,
the "changes output" flag, and the restart flag, followed by the speed
ladder rows (step: speed_ladder.py) when upgrades are supplied.

Saint never installs, starts, or switches an engine. Every number is labeled
"estimate" unless it was measured on this machine; published numbers and
priors are caller-supplied (Saint never invents them). An optional timing
plan lists the steps to time the top candidates with the step-5 A/B speed
check; it is text, never executed.

All inputs are plain dicts so tests inject them; this module never queries a
GPU, a network, or a running server on its own.
"""
from saint_observer import engines, gguf_bytes, gpu_bandwidth, hints, ladder_defaults, speed_ladder, upgrade_stacker
from saint_observer.engines import base as engine_base
from saint_observer.engines import catalog as engine_catalog

ADVICE_ONLY = ("advice only: Saint never installs, starts, or switches an "
               "engine, and every change needs your explicit approval each "
               "time")

# Engines whose rows are labeled "changes output": qwengine runs the stock
# NVFP4 file, whose numerics differ from the GGUF the user runs today.
CHANGES_OUTPUT_ENGINES = ("qwengine",)

# Engines that can spill weights to host RAM llama.cpp-style.
OFFLOAD_ENGINES = ("llama.cpp", "llama.cpp-crossover")


def model_facts_from_gguf(path, parse=None, unique=None):
    """GGUF facts for the recommender. Readers are injectable; the defaults
    read only the file header plus tensor offsets (gguf_bytes)."""
    parse = parse or gguf_bytes.parse_gguf
    unique = unique or gguf_bytes.unique_bytes
    info = parse(path)
    meta = info["metadata"]
    ub = unique(path)
    ft = meta.get("general.file_type")
    loop = gguf_bytes.detect_looped(meta)
    file_name = str(path).replace("\\", "/").rsplit("/", 1)[-1]
    return {
        "format": "gguf",
        "file_name": file_name,
        "name": meta.get("general.basename") or meta.get("general.name"),
        "architecture": meta.get("general.architecture"),
        "quant": gguf_bytes.quant_label(ft, file_name),
        "file_size": info["file_size"],
        "unique_total_b": ub["total"],
        "unique_expert_b": ub["expert"],
        "looped": loop["looped"],
    }


def _first_number(d, *keys):
    """The first non-None value among keys (additive aliases only: the
    vram_mib / ram_mib spellings mean the same MiB unit as vram_mb /
    ram_mb, so no conversion happens)."""
    for k in keys:
        v = d.get(k)
        if v is not None:
            return v
    return None


def _flat_machine(machine):
    if not isinstance(machine, dict):
        raise ValueError("machine must be a dict, got %r" % (machine,))
    if "gpu" in machine or "cpu" in machine:  # a profile_store fingerprint
        gpu = machine.get("gpu") or {}
        return {"gpu_name": gpu.get("name"),
                "vram_mb": _first_number(gpu, "vram_mb", "vram_mib"),
                "ram_mb": _first_number(machine, "ram_mb", "ram_mib")}
    return {"gpu_name": machine.get("gpu_name"),
            "vram_mb": _first_number(machine, "vram_mb", "vram_mib"),
            "ram_mb": _first_number(machine, "ram_mb", "ram_mib")}


def _fit_for(name, model, machine):
    # Real on-disk file bytes, each file counted once: never the mapped size
    # the engine reports (a looped model can map tensors more than once) and
    # never a doubled count, so the file size wins over the unique-byte sum.
    model_bytes = model.get("file_size") or model.get("unique_total_b")
    if name in OFFLOAD_ENGINES:
        return engine_base.ram_offload_fit(model_bytes, machine.get("vram_mb"),
                                           machine.get("ram_mb"))
    if name == "qwengine":
        # qwengine loads its own stock NVFP4 file, whose size Saint does not
        # know; the 24 GB+ rule in supports() is the fit check.
        return {"verdict": "unknown",
                "detail": ("qwengine loads its own stock NVFP4 file, not the "
                           "current GGUF; that file's size is not known to "
                           "Saint")}
    return engine_base.vram_fit(model_bytes, machine.get("vram_mb"))


def _measured_upgrade_for(name, upgrades):
    """The ladder upgrade whose absolute numbers were measured on engine
    build `name` (the upgrade carries "engine": name), or None. Only
    measured rows qualify: a cost-model factor row says nothing about the
    engine build itself."""
    for up in upgrades or ():
        if up.get("engine") != name:
            continue
        if up.get("basis") in speed_ladder.MEASURED_BASES and \
                up.get("prompt_tps") is not None and \
                up.get("decode_tps") is not None:
            return up
    return None


def _engine_row(name, det, verdict, reason, model, machine,
                measured_current, priors, current_engine, upgrades=()):
    row = {"engine": name,
           "installed": det.get("installed") if det else False,
           "support": verdict,
           "memory_fit": _fit_for(name, model, machine),
           "changes_output": name in CHANGES_OUTPUT_ENGINES,
           "note": None}
    if verdict != "yes":
        row["note"] = reason
    if name == current_engine and measured_current is not None:
        row["prompt_tps"] = measured_current["prompt_tps"]
        row["decode_tps"] = measured_current["decode_tps"]
        row["basis"] = speed_ladder.BASIS_MEASURED_HERE
        # Saint measured this setup running, so it fits by observation; the
        # static VRAM+RAM check does not model mmap paging of CPU experts.
        row["memory_fit"] = {"verdict": "yes",
                             "detail": "observed running on this machine"}
        return row
    meas = _measured_upgrade_for(name, upgrades)
    if meas is not None:
        # A measured ladder level ran on this engine build (e.g. the expert
        # cache level is the crossover build), so the engine row reuses those
        # measured numbers, labeled measured, and the build fits by
        # observation: Saint timed it running on this machine.
        row["prompt_tps"] = meas["prompt_tps"]
        row["decode_tps"] = meas["decode_tps"]
        row["basis"] = meas["basis"]
        row["memory_fit"] = {"verdict": "yes",
                             "detail": ("observed running on this machine as "
                                        "the measured %s ladder level"
                                        % meas.get("id", "upgrade"))}
        row["note"] = ((row["note"] + "; ") if row["note"] else "") + \
            ("numbers are the measured %s ladder level (this engine build)"
             % meas.get("id", "upgrade"))
        return row
    prior = (priors or {}).get(name)
    if prior:
        basis = prior.get("basis")
        if basis not in speed_ladder.BASES:
            raise ValueError("prior for %s: basis must be one of %s, got %r"
                             % (name, ", ".join(speed_ladder.BASES), basis))
        row["prompt_tps"] = prior["prompt_tps"]
        row["decode_tps"] = prior["decode_tps"]
        row["basis"] = basis
        src = prior.get("source")
        row["note"] = ((row["note"] + "; ") if row["note"] else "") + \
            ("source: " + src if src else "caller-supplied prior")
        return row
    row["no_estimate"] = ("not measured on this machine and no published or "
                          "prior numbers were supplied; the timing plan below "
                          "is how Saint would measure it")
    return row


def _timing_plan(rows, model):
    """Text plan to time the top candidates with the A/B speed check.
    Returned as data; Saint never executes it."""
    cands = [r for r in rows
             if r.get("support") == "yes" and r.get("installed")
             and r.get("no_estimate")]
    if not cands:
        return None
    steps = []
    for r in cands:
        argv = None
        try:
            argv = engines.build_argv(r["engine"], model.get("file_name") or "MODEL.gguf")
        except ValueError:
            pass
        if isinstance(argv, dict):  # a config sketch with a note (qwengine)
            argv = argv.get("argv")
        steps.append({
            "engine": r["engine"],
            "launch_config": argv,
            "steps": [
                "you start the engine yourself with the launch config above "
                "(Saint never starts it)",
                "Saint times it with the step-5 A/B speed check against the "
                "current engine, prompt and decode speed separately",
                "Saint keeps the recommendation only when the identity check "
                "passes (token-identical output, or a labeled quality "
                "comparison for a 'changes output' engine)",
            ],
        })
    return steps


def _is_laplace_defaults(upgrades, measured_current):
    """True when the caller passed the Laplace default ladder inputs
    (ladder_defaults.laplace_upgrades() / laplace_current())."""
    lap = ladder_defaults.laplace_upgrades()
    ids = tuple(u.get("id") for u in (upgrades or ()))
    if ids != tuple(u["id"] for u in lap):
        return False
    if not isinstance(measured_current, dict):
        return False
    cur = ladder_defaults.laplace_current()
    try:
        p = speed_ladder.as_estimate(measured_current["prompt_tps"],
                                     "prompt_tps")["value"]
        d = speed_ladder.as_estimate(measured_current["decode_tps"],
                                     "decode_tps")["value"]
    except (KeyError, TypeError, ValueError):
        return False
    return p == cur["prompt_tps"] and d == cur["decode_tps"]


def _lay_for_engine(name):
    lay = hints.lay("engine:" + name)
    if lay is not None:
        return lay
    return speed_ladder._fallback_lay(name)


def recommend(machine, model, detected=None, measured_current=None,
              priors=None, current_engine="llama.cpp", upgrades=(),
              memory=None, include_output_changing=False,
              include_timing_plan=True, bytes_per_token=None,
              measured_bandwidth_bytes_per_s=None, draft_guard=None):
    """The engine estimate table plus the speed ladder, as data and text.

    machine: {"gpu_name", "vram_mb", "ram_mb"} (a flat dict or a
      profile_store fingerprint).
    model: a model_facts_from_gguf dict, or {"path": ...} to read the GGUF
      header now, or any dict with the same fields filled by the caller.
    detected: engines.detect_all() output, or None to detect now (PATH /
      package lookups only).
    measured_current: {"prompt_tps", "decode_tps"} for the current engine,
      numbers or estimate dicts (from a profile entry via
      speed_ladder.from_profile_entry).
    detected: engines.detect_all() output (a list of dicts), a dict of
      {engine name: detect() dict}, or None to detect now (PATH / package
      lookups only).
    priors: {engine name: {"prompt_tps", "decode_tps", "basis", "source"?}}.
    memory: {"free_vram_bytes", "free_ram_bytes"} for the ladder's upgrade
      fit rows, or None. "total_vram_bytes" or "server_vram_bytes" (VRAM the
      running model server holds) give the fit check a fairer basis than a
      free-VRAM figure sampled while that server holds the card; the detail
      line says which basis was used.
    bytes_per_token: active weight bytes read per generated token (caller
      supplies it; Saint never invents it). Together with a GPU the
      gpu_bandwidth table knows (or a caller-supplied
      measured_bandwidth_bytes_per_s) this adds the roofline ceiling line
      to the ladder, with its basis label ("spec-sheet ceiling" unless
      measured).
    draft_guard: None or a draft_policy.break_even_guard verdict dict; when
      supplied the ladder prints the drafting on/off verdict (advice only).
    """
    machine = _flat_machine(machine)
    if not isinstance(model, dict):
        raise ValueError("model must be a dict (facts or {'path': ...}), got "
                         "%r" % (model,))
    if "path" in model and "architecture" not in model:
        model = model_facts_from_gguf(model["path"])
    if isinstance(detected, dict):
        det_by_name = dict(detected)
    elif detected is None:
        detected = engines.detect_all()
        det_by_name = dict((d["engine"], d) for d in detected)
    else:
        det_by_name = dict((d["engine"], d) for d in detected)

    rows = []
    not_supported = []
    not_installed = []
    for spec in engines.SPECS:
        name = spec.name
        det = det_by_name.get(name)
        if det is not None and not det["installed"] and name != current_engine:
            not_installed.append({"engine": name,
                                  "install_hint": det.get("install_hint")})
        verdict, reason = engines.supports(name, model, machine)
        if verdict == "no":
            not_supported.append({"engine": name, "reason": reason})
            continue
        rows.append(_engine_row(name, det, verdict, reason, model, machine,
                                measured_current, priors, current_engine,
                                upgrades=upgrades))

    for row in rows:
        row["lay"] = _lay_for_engine(row["engine"])

    current = None
    if measured_current is not None:
        current = {"description": "current setup (%s)" % current_engine,
                   "prompt_tps": measured_current["prompt_tps"],
                   "decode_tps": measured_current["decode_tps"],
                   "basis": speed_ladder.BASIS_MEASURED_HERE}
    roofline = None
    if bytes_per_token is not None:
        roofline = gpu_bandwidth.roofline_for(
            machine.get("gpu_name"), bytes_per_token,
            measured_bytes_per_s=measured_bandwidth_bytes_per_s)
    ladder = speed_ladder.build_ladder(
        current=current, upgrades=upgrades, engine_rows=rows, memory=memory,
        include_output_changing=include_output_changing, roofline=roofline,
        draft_guard=draft_guard)

    plan = _timing_plan(rows, model) if include_timing_plan else None

    advice = ADVICE_ONLY
    if _is_laplace_defaults(upgrades, measured_current):
        advice = (advice + "; Saint's default output-safe spec candidate for "
                  "this setup is " + ladder_defaults.DEFAULT_SPEC + " (the "
                  "ngram-mod row in the ladder above; advice only, Saint "
                  "never enables it)")

    combos = [upgrade_stacker.stackable_combinations(r["engine"])
              for r in rows]
    out = {
        "advice": advice,
        "machine": machine,
        "model": {k: model.get(k) for k in ("file_name", "architecture",
                                            "quant", "file_size", "looped")},
        "engine_rows": rows,
        "not_supported": not_supported,
        "not_installed": not_installed,
        "ladder": ladder,
        "timing_plan": plan,
        "stackable_upgrades": combos,
    }
    out["text"] = render_text(out)
    return out


def semi_trusted_catalog():
    """The semi-trusted engine catalog (engines/catalog.py) as advice data.

    ADVICE ONLY: it never installs, downloads, or switches anything. Every
    row carries its trust tier, hardware, weight formats, speculative-
    decoding support, winning regime, and the source URL from the Dec 11
    2026 research pass. Qwengine is never recommended with its default
    (abliterated) checkpoint; see engines.catalog.QWENGINE_GUARD.
    """
    return {"advice": engine_catalog.ADVICE_ONLY,
            "general": engine_catalog.GENERAL_ENGINES,
            "specialized": engine_catalog.SPECIALIZED_ENGINES,
            "text": engine_catalog.catalog_text()}


def render_text(result):
    """The recommendation as plain text (ASCII only)."""
    lines = [result["advice"], ""]
    m = result["machine"]
    mo = result["model"]
    lines.append("machine: %s, VRAM %s MiB, RAM %s MiB"
                 % (m.get("gpu_name") or "unknown GPU",
                    m.get("vram_mb"), m.get("ram_mb")))
    lines.append("model: %s (%s, %s)%s"
                 % (mo.get("file_name") or mo.get("name") or "unknown",
                    mo.get("architecture") or "arch unknown",
                    mo.get("quant") or "quant unknown",
                    ", looped" if mo.get("looped") else ""))
    lines.append("")
    lines.append(speed_ladder.render_text(result["ladder"]))
    if result["not_supported"]:
        lines.append("")
        lines.append("not supported here:")
        for x in result["not_supported"]:
            lines.append("  %s: %s" % (x["engine"], x["reason"]))
    if result["not_installed"]:
        lines.append("")
        lines.append("not installed (Saint never installs; with approval, "
                     "installs go via pip into a fresh venv):")
        for x in result["not_installed"]:
            lines.append("  %s: %s" % (x["engine"], x["install_hint"] or
                                         "no known install command"))
    if result.get("stackable_upgrades"):
        lines.append("")
        lines.append("stackable upgrades per engine (advice only; every "
                     "stack needs your approval, none is applied):")
        lines.extend(upgrade_stacker.combinations_text(
            result["stackable_upgrades"]))
        used = []
        for combo in result["stackable_upgrades"]:
            for mid in combo["supported"]:
                if mid not in used:
                    used.append(mid)
        for mid in used:
            lines.append("  method %s:" % mid)
            lines.extend(hints.lay_lines("method:" + mid, indent="    "))
    if result["timing_plan"]:
        lines.append("")
        lines.append("timing plan (text only, never executed by Saint):")
        for c in result["timing_plan"]:
            lines.append("  %s:" % c["engine"])
            if c.get("launch_config"):
                lines.append("    launch: %s" % " ".join(map(str, c["launch_config"])))
            for s in c["steps"]:
                lines.append("    - " + s)
    return "\n".join(lines)
