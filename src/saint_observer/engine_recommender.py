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
import os
import re

from saint_observer import oslayer
from saint_observer import engines, gguf_bytes, gpu_bandwidth, hints, ladder_defaults, speed_ladder, time_to_answer, upgrade_stacker
from saint_observer.engines import base as engine_base
from saint_observer.engines import catalog as engine_catalog

ADVICE_ONLY = ("advice only: Saint never installs, starts, or switches an "
               "engine, and every change needs your explicit approval each "
               "time")

# Engines whose rows are labeled "changes output": qwengine runs the stock
# NVFP4 file and Basalt serves its own .basalt packs, whose numerics both
# differ from the GGUF the user runs today.
CHANGES_OUTPUT_ENGINES = ("qwengine", "basalt", "buckwell")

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
        "path": str(path),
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
        flat = {"gpu_name": gpu.get("name"),
                "vram_mb": _first_number(gpu, "vram_mb", "vram_mib"),
                "ram_mb": _first_number(machine, "ram_mb", "ram_mib")}
        extra_src = gpu
    else:
        flat = {"gpu_name": machine.get("gpu_name"),
                "vram_mb": _first_number(machine, "vram_mb", "vram_mib"),
                "ram_mb": _first_number(machine, "ram_mb", "ram_mib")}
        extra_src = machine
    # Extended probe facts ride along only when they were actually read,
    # so the flat shape stays stable for callers that never had them.
    for key in ("compute_cap", "gpu_arch", "pcie_gen", "pcie_width"):
        if extra_src.get(key) is not None:
            flat[key] = extra_src[key]
    if machine.get("platform") is not None:
        flat["platform"] = machine["platform"]
    return flat


_MODEL_NAME_RE = re.compile(
    r"^(?P<family>[A-Za-z]+[0-9]*)-(?P<size>[0-9]+(?:\.[0-9]+)?)B"
    r"(?:-A(?P<active>[0-9]+(?:\.[0-9]+)?)B)?")


def parse_model_name(name):
    """(family, size_b, is_moe) from a model file or label name, or None.

    "Qwen3-8B-Q4_K_M.gguf" -> ("qwen3", 8.0, False);
    "Qwen3-30B-A3B-Q3_K_S.gguf" -> ("qwen3", 30.0, True). The -A<n>B
    suffix marks a Mixture-of-Experts model.
    """
    base = re.sub(r"\.[A-Za-z0-9]+$", "", str(name or "").strip())
    m = _MODEL_NAME_RE.match(base)
    if not m:
        return None
    return (m.group("family").lower(), float(m.group("size")),
            m.group("active") is not None)


def same_family_draft(model_name, available_files):
    """The smallest same-family smaller dense model among available_files.

    Returns the draft's name, or None. The main model must be dense (a
    MoE main model gets no draft advice here: the verified pair is dense).
    """
    main = parse_model_name(model_name)
    if main is None or main[2]:
        return None
    family, size, _ = main
    best = None
    for cand in available_files or ():
        parsed = parse_model_name(cand)
        if parsed is None or parsed[2]:
            continue
        cfam, csize, _ = parsed
        if cfam == family and 0 < csize < size:
            if best is None or csize < parse_model_name(best)[1]:
                best = cand
    return best


CONFIRMED_OS_NAMES = ("linux", "windows", "macos")


def is_moe_model_facts(model):
    model = model or {}
    if isinstance(model.get("unique_expert_b"), (int, float)) and model["unique_expert_b"] > 0:
        return True
    if model.get("is_moe") or model.get("moe"):
        return True
    name = model.get("file_name") or model.get("name") or ""
    parsed = parse_model_name(name)
    return bool(parsed and parsed[2])


def is_mistral5_model_facts(model):
    model = model or {}
    arch = str(model.get("architecture") or "").lower().replace("-", "").replace("_", "")
    label = (str(model.get("file_name") or "") + " " + str(model.get("name") or "")).lower()
    return arch == "mistral5" or "mistral-5" in label or "mistral5" in label


def _moe_ssd_streaming_info(model, machine, os_sensor=None):
    """Big-MoE SSD streaming plan summary for models exceeding VRAM plus RAM.

    Returns None when the model is not oversized MoE or OS support is unknown
    (an unknown OS never recommends a launch). Advice only, never launched.
    """
    if os_sensor is not None and (
            not isinstance(os_sensor, dict)
            or os_sensor.get("os") not in CONFIRMED_OS_NAMES):
        return None
    if not is_moe_model_facts(model):
        return None
    model_bytes = model.get("file_size") or model.get("unique_total_b")
    vram_mb = machine.get("vram_mb")
    ram_mb = machine.get("ram_mb")
    if not all(isinstance(v, (int, float)) and v > 0
               for v in (model_bytes, vram_mb, ram_mb)):
        return None
    total_mb = float(vram_mb) + float(ram_mb)
    if float(model_bytes) <= total_mb * float(1 << 20):
        return None

    from saint_observer import autofit
    facts = None
    path = model.get("path")
    if path and os.path.isfile(str(path)):
        try:
            facts = autofit.model_facts_from_gguf(str(path))
        except Exception:
            facts = None
    ram_gib = float(ram_mb) / 1024.0
    if facts is None:
        gib = float(1 << 30)
        n_layers = 48
        exp_bytes = float(model.get("unique_expert_b") or float(model_bytes) * 0.8)
        other_bytes = max(0.0, float(model_bytes) - exp_bytes)
        per_layer = exp_bytes / float(n_layers)
        facts = {
            "name": model.get("name") or model.get("file_name"),
            "path": path,
            "file_bytes": float(model_bytes),
            "other_bytes": other_bytes,
            "host_table_bytes": 0.0,
            "architecture": model.get("architecture") or "",
            "layers": [{"expert_bytes": per_layer} for _ in range(n_layers)],
            "kv": {"layers": n_layers},
        }
    sp = autofit.ssd_moe_plan(
        facts, vram_total_mib=float(vram_mb), cap_gib=max(1.0, ram_gib * 0.88),
        total_ram_mib=float(ram_mb), context=4096)
    split = sp.get("split") or {}
    mp = sp.get("mmap") or {}
    db = sp.get("disk_bounds") or {}
    flags = list(sp.get("launch_flags") or [])
    ncm = split.get("n_cpu_moe")
    speed_label = "SSD-bound and unmeasured (no measured tok/s claimed by Saint; cold experts stream from SSD on page-cache misses)"
    catalog_advice = []
    if is_mistral5_model_facts(model):
        catalog_advice.append(
            "Strata v0.2.38: adds project-reported Meta Muse-Glimmer 1.5 30B "
            "support across NVIDIA, AMD, Intel Arc and Apple Silicon (M1 to M5) "
            "plus updater improvements; earlier project notes reported Mistral "
            "5 Nano on 8 GB+ GPUs with long context (curated pack; catalog/"
            "advice-only). These Strata features are project-reported, not "
            "measured by Saint. Strata Mistral 5 numbers and claims are reported, "
            "not measured by Saint.")
        ram_fits = float(ram_mb) * (1 << 20) >= 47.0 * 1e9
        fit_note = (
            "it meets the about 47 GB system RAM requirement on paper only, "
            "not tested by Saint" if ram_fits else
            "so it does not fit this machine's %.2f GiB RAM" % ram_gib)
        catalog_advice.append(
            "Basalt v0.10.0 (project-reported Muse Glimmer 1.5 30B support and "
            "faster Mistral 5 Nano attention and drafter, not measured by Saint). "
            "Basalt 0.9.0: Mistral 5 Nano (95B) figures (about 80 tok/s chat and "
            "about 143 tok/s structured output on an RTX 5060 Ti 16 GB VRAM) are "
            "reported by the project, not measured by Saint; Basalt uses its own "
            ".basalt pack (changes output vs the GGUF). Basalt 0.9.0 Mistral 5 "
            "Nano needs about 47 GB of system RAM for expert weights, %s."
            % fit_note)
        catalog_advice.append(maya_advice_text(machine))
    return {
        "active": True,
        "engine": "llama.cpp",
        "model_gib": round(float(model_bytes) / float(1 << 30), 2),
        "vram_ram_gib": round(total_mb / 1024.0, 2),
        "n_cpu_moe": ncm,
        "n_gpu_moe_layers": split.get("n_gpu_moe_layers"),
        "ngl": split.get("ngl", 99),
        "load_mode": "mmap",
        "flags": flags,
        "speed_label": speed_label,
        "speed_measured": False,
        "sata_upper_tps": db.get("sata_upper_tps"),
        "nvme_upper_tps": db.get("nvme_upper_tps"),
        "page_cache_gib": mp.get("ram_cached_expert_gib"),
        "ssd_spill_gib": mp.get("ssd_spill_gib"),
        "catalog_advice": catalog_advice,
        "changes_output": False,
    }


def is_maya_relevant_model(model):
    """True for huge MoE targets Project Maya addresses (advice only)."""
    model = model or {}
    name = str(model.get("file_name") or model.get("name") or "").lower()
    if (is_mistral5_model_facts(model) or "mistral-5" in name
            or "mistral5" in name or "nemochonk" in name
            or ("deepseek" in name and ("v4" in name or "748b" in name))):
        return True
    parsed = parse_model_name(name)
    size_b = parsed[1] if parsed is not None and parsed[2] else 0.0
    file_bytes = model.get("file_size") or model.get("unique_total_b") or 0
    big_file = isinstance(file_bytes, (int, float)) and file_bytes >= 30 * (1 << 30)
    return is_moe_model_facts(model) and (size_b >= 70 or big_file)


def maya_spill_caveat(machine):
    """Compute RAM+VRAM versus Maya-L size for this machine, plus Laplace note."""
    machine = machine or {}
    vram_mb = machine.get("vram_mb") or 0.0
    ram_mb = machine.get("ram_mb") or 0.0
    vram_gib = float(vram_mb) / 1024.0
    ram_gib = float(ram_mb) / 1024.0
    total_gib = vram_gib + ram_gib
    total_gb = total_gib * (float(1 << 30) / 1e9)
    maya_l_gb = 59.96
    if total_gb >= maya_l_gb:
        fit = (
            "combined RAM + VRAM (%.1f GB) exceeds the 59.96 GB Maya-L file "
            "size on paper, but KV cache, compute buffers and OS RAM still "
            "reduce headroom; not live-verified by Saint" % total_gb)
    else:
        fit = (
            "combined RAM + VRAM (%.1f GB) is below the 59.96 GB Maya-L build, "
            "so a 60 GB Maya-L build spills to SSD on this machine; experts "
            "would have to come from SSD unless a smaller quant such as "
            "Maya-XS or Maya-M fits or RAM is upgraded" % total_gb)
    return (
        "RAM+VRAM spill caveat (computed for this machine: %.2f GiB VRAM + "
        "%.2f GiB RAM = %.2f GiB, about %.1f GB total): %s. On Laplace (16 GB "
        "VRAM + 14.7 GiB RAM, about 30.7 GiB total) a 60 GB Maya-L build "
        "(59.96 GB) still spills to SSD unless a smaller quant such as "
        "Maya-XS or Maya-M fits or RAM is upgraded. Community benchmarks "
        "report performance tanks once experts spill to SSD; keeping experts "
        "in RAM + VRAM off SSD is required."
        % (vram_gib, ram_gib, total_gib, total_gb, fit))


def maya_reported_figures_text():
    return (
        "Community-reported figures (reported/external, NOT measured by Saint "
        "on Laplace): DeepSeek V4.1 Flash 1214 (748B), Maya-XS + DSpark, 1x RTX "
        "5070 12 GB + 4-channel DDR4-2666: 32.0 tok/s decode, 1,094 tok/s 8K "
        "prefill, 128K context (PR #1812); Mistral 5 Nano (95B-A7B) Maya-M "
        "(IQ3_S experts + Q8_0 dense) + q8 KV + MTP on RTX 3090: 78 to 96.5 "
        "tok/s decode (32K to 256K) and 72.4 tok/s at 512K; Mistral 5 Nano "
        "Maya-L MXFP4 (59.96 GB), 2x V100 32 GB, v1.2.35, TP=2, q8 KV, MTP: "
        "107 tok/s at 20K, 105 tok/s at 250K, 81 tok/s at 500K."
    )


def maya_advice_text(machine):
    return (
        "Project Maya (Maya Engine) v1.2.35 [changes output, opt-in, "
        "advice-only, not live-verified by Saint]: hybrid GPU+CPU huge-MoE "
        "runner for Mistral 5 Nano / NemoChonk 95B-A7B and DeepSeek V4.1 "
        "Flash 1214 748B using custom Maya-XS / Maya-M / Maya-L (MXFP4) GGUF "
        "quants (Maya-M is IQ3_S experts + Q8_0 dense), q8 KV cache, DSpark "
        "and MTP drafting (all changes output vs stock lossless). Source: "
        "https://github.com/mw00/project-maya . %s %s Saint does not install, "
        "launch, or benchmark Maya."
        % (maya_reported_figures_text(), maya_spill_caveat(machine)))


def _external_catalog_engine_rows(machine, model, det_by_name, os_sensor):
    """Advice-only uninstalled engine rows from the catalog for this pair."""
    out = []
    notes = []
    known_os = (isinstance(os_sensor, dict)
                and os_sensor.get("os") in CONFIRMED_OS_NAMES)
    os_name = os_sensor.get("os") if isinstance(os_sensor, dict) else None
    if os_sensor is None or known_os:
        if os_name != "macos" and is_maya_relevant_model(model):
            note = maya_advice_text(machine)
            out.append({
                "engine": "project-maya",
                "installed": bool((det_by_name.get("project-maya") or {}).get("installed")),
                "support": "unknown",
                "memory_fit": {
                    "verdict": "unknown",
                    "detail": ("Maya loads its own custom quants, not the "
                               "input GGUF directly; combined RAM + VRAM "
                               "must hold experts off SSD. " + maya_spill_caveat(machine)),
                },
                "changes_output": True,
                "advice_only": True,
                "external": True,
                "reported_external": True,
                "no_estimate": ("community-reported figures only (reported/"
                                "external, not measured by Saint); no "
                                "Saint estimate invented"),
                "note": note,
                "spill_caveat": maya_spill_caveat(machine),
                "reported_figures": maya_reported_figures_text(),
                "label": "changes output",
            })
            notes.append(note)
        is_gguf = (str(model.get("format") or "").lower() == "gguf"
                   or str(model.get("file_name") or "").lower().endswith(".gguf")
                   or (not model.get("format") and not model.get("file_name")))
        if is_gguf and (os_sensor is None or os_name == "linux"):
            smdx_note = (
                "LLM-SMDX [advice-only, about 4.6 MB pure-C zero-dependency "
                "GGUF + .mtmd runtime; label: changes output per catalog "
                "policy]: Linux (x86_64) and Android/Termux only, CPU plus "
                "optional CUDA, Vulkan, OpenGL and OpenGL ES backends; "
                "llm-smdx-cli, llm-smdx-http, llm-smdx-completion, "
                "llm-smdx-mm. Author-reported speed on 5 cores: 386 tok/s vs "
                "332 (vLLM) / 161 (llama.cpp), strictly author-reported and "
                "unverified by Saint (not measured by Saint). Author README "
                "labels it a technical preview (non-production service). No "
                "official Windows or macOS build listed. Source: "
                "https://github.com/qingcaimaomao/LLM-SMDX . Saint never "
                "installs, starts or benchmarks it.")
            out.append({
                "engine": "llm-smdx",
                "installed": bool((det_by_name.get("llm-smdx") or {}).get("installed")),
                "support": "unknown",
                "memory_fit": {
                    "verdict": "unknown",
                    "detail": "GGUF footprint depends on the model and quant; tiny engine binary itself",
                },
                "changes_output": True,
                "advice_only": True,
                "external": True,
                "reported_external": True,
                "no_estimate": ("author-reported third-party figure only, "
                                "unverified by Saint; no Saint estimate"),
                "note": smdx_note,
                "label": "changes output",
            })
            notes.append(smdx_note)
    return out, notes


def _cc_major(machine):
    cc = (machine or {}).get("compute_cap")
    if cc is None:
        return None
    try:
        return int(str(cc).strip().split(".", 1)[0])
    except ValueError:
        return None


def advice_rows(machine, model, available_files=None,
                include_swift=False):
    """Verified evidence rows for this machine and model (advice only).

    Each row carries an output label and an evidence label ("verified" with
    the run folder, or "estimated" with its basis), plus plain-English what,
    pros, cons and who. Conditions:

      1. a dense model with a same-family smaller model on disk gets the
         llama.cpp draft recommendation (verified 2.08x for the Qwen3-8B
         plus Qwen3-0.6B pair, estimated otherwise);
      2. Qwen3-30B-A3B gets the "already near optimal" verdict (verified);
      3. Qwen4-35B-A3B on a compute capability 12.x GPU gets the Basalt
         pack recommendation (verified, changes output);
      4. cards with 16 GB or less VRAM and PCIe x8 or narrower get the
         --moe-cache-mib warning (verified negative).

    The Swift pack (a different model, changes output) is opt-in and
    never a default: it joins the Basalt pack list only when the caller
    passes include_swift=True (the user opted in).
    """
    from saint_observer import update2_findings as uf
    rows = []
    machine = machine or {}
    model = model or {}
    name = model.get("file_name") or model.get("name") or ""

    # 1. same-family draft
    draft = same_family_draft(name, available_files)
    if draft is not None:
        main = parse_model_name(name)
        dmain = parse_model_name(draft)
        verified_pair = uf.QWEN3_DRAFT_ROW
        is_verified = main[0] == "qwen3" and main[1] == 8.0 \
            and dmain[1] == 0.6
        command = ("llama-server -m %s -md %s --temp 0 --top-k 1"
                   % (name, draft))
        if is_verified:
            numbers = ("verified: %.1f tok/s versus %.1f stock (%.2fx), "
                       "%s; source %s"
                       % (verified_pair["draft_tps"],
                          verified_pair["stock_tps"],
                          verified_pair["speedup_x"],
                          verified_pair["output"],
                          verified_pair["source"]))
            label = "verified"
            output_note = verified_pair["output"]
        else:
            numbers = ("estimated: the same setup was verified at 2.08x "
                       "for Qwen3-8B plus Qwen3-0.6B on this machine (P30 "
                       "run M1); this pair is not measured")
            label = "estimated"
            output_note = ("expected output-identical to stock with greedy "
                           "settings, unproven for this unmeasured pair "
                           "until the identity check passes")
        rows.append({
            "id": "same-family-draft",
            "title": "Speed up %s with the same-family draft %s"
                     % (name, draft),
            "label": label,
            "output_label": ("lossless" if is_verified else "advice only"),
            "command": command,
            "numbers": numbers,
            "output_note": output_note,
            "lay": hints.lay("hint:qwen3_draft"),
        })

    # 2. already near optimal
    parsed = parse_model_name(name)
    if parsed is not None and parsed[0] == "qwen3" and parsed[1] == 30.0 \
            and parsed[2]:
        evidence = uf.NEAR_OPTIMAL_ROWS[0]
        verdict = uf.near_optimal_verdict(evidence["stock_autofit_tps"],
                                          evidence["saint_tuned_tps"])
        rows.append({
            "id": "already-near-optimal",
            "title": "%s: already near optimal, no tuning needed"
                     % name,
            "label": "verified",
            "output_label": "advice only",
            "numbers": ("verified: stock auto-fit %.1f tok/s, Saint "
                        "offload tuning %.1f tok/s (%.2fx); source %s"
                        % (evidence["stock_autofit_tps"],
                           evidence["saint_tuned_tps"], evidence["ratio"],
                           evidence["source"])),
            "verdict": verdict["verdict"],
            "lay": hints.lay("hint:near_optimal"),
        })

    # 3. Basalt for Qwen4-35B-A3B on Blackwell
    if parsed is not None and parsed[0] == "qwen4" and parsed[1] == 35.0 \
            and parsed[2]:
        major = _cc_major(machine)
        platform = str(machine.get("platform") or "linux")
        if major == 12 and platform.startswith("linux"):
            pack_lines = []
            for brow in uf.BASALT_ROWS:
                if brow.get("opt_in") and not include_swift:
                    continue    # the Swift pack shows only on opt-in
                line = "%s: SVG+JS %s tok/s" % (brow["title"],
                                                brow["svgjs_tps"])
                if brow.get("top1_pct") is not None:
                    line += ", top-1 %.1f%%" % brow["top1_pct"]
                if brow.get("tta_median_s") is not None:
                    line += ", time to answer %s s median" \
                        % brow["tta_median_s"]
                if brow.get("opt_in"):
                    line += " (opt-in; different model, changes output)"
                pack_lines.append(line)
            rows.append({
                "id": "basalt-packs",
                "title": "Run %s on the Basalt engine (Blackwell) with a "
                         "verified .basalt pack" % name,
                "label": "verified",
                "output_label": "changes output",
                "changes_output": True,
                "numbers": ("verified (Dec 14 post-reboot runs; the "
                            "history rows were measured Dec 12 before "
                            "the reboot): " + "; ".join(pack_lines)
                            + "; " + uf.BASALT_QUALITY_NOTE),
                "lay": hints.lay("hint:basalt_packs"),
            })

    # 4. --moe-cache-mib warning
    vram = machine.get("vram_mb")
    width = machine.get("pcie_width")
    if vram is not None and vram <= 16384 and \
            (width is None or width <= 8):
        neg = uf.MOE_CACHE_MIB_ROWS
        numbers = "; ".join(
            "%s %.1f -> %.1f tok/s" % (r["engine"], r["stock_tps"],
                                       r["best_with_flag_tps"])
            for r in neg["rows"])
        if width is None:
            numbers += "; PCIe link width unknown, warning shown because "
            "the VRAM size alone puts this card in the measured class"
        rows.append({
            "id": "moe-cache-mib-warning",
            "title": "Do not turn on --moe-cache-mib on this card",
            "label": "verified",
            "output_label": "advice only",
            "numbers": ("verified (P29 runs): %s; cache hit rate %.0f%%, "
                        "about %.1f GiB of PCIe uploads per run; source %s"
                        % (numbers, neg["cache_hit_pct"],
                           neg["pcie_uploads_gib"], neg["source"])),
            "warning": neg["verdict"],
            "lay": hints.lay("hint:moe_cache_mib_warn"),
        })
    return rows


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
        if measured_current.get("tta_seconds") is not None:
            row["tta_seconds"] = measured_current["tta_seconds"]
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
        if meas.get("tta_seconds") is not None:
            row["tta_seconds"] = meas["tta_seconds"]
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
        if prior.get("tta_seconds") is not None:
            row["tta_seconds"] = prior["tta_seconds"]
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
        launch_note = None
        launch_error = None
        try:
            argv = engines.build_argv(r["engine"], model.get("file_name") or "MODEL.gguf")
        except (ValueError, RuntimeError) as exc:
            launch_error = str(exc)
        if isinstance(argv, dict):  # a config sketch with a note (qwengine)
            launch_note = argv.get("note")
            argv = argv.get("argv")
        steps.append({
            "engine": r["engine"],
            "launch_config": argv,
            "launch_note": launch_note,
            "launch_error": launch_error,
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
              measured_bandwidth_bytes_per_s=None, draft_guard=None,
              available_files=None, os_sensor=None, stacked=None):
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
    stacked: None or a recorded complete run of two or more upgrade IDs,
      with absolute prompt/decode numbers and a recorded-run basis. Saint
      never constructs stacked numbers from separate upgrade rows.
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
    available_files: names of the model files found on disk; enables the
      same-family draft advice row.
    os_sensor: an oslayer.detect() dict, or None to skip the OS layer. When
      given, engines the OS gates (Basalt, qwengine, vLLM, SGLang) go to
      "not supported here" when the OS rules them out, and also when support
      could not be confirmed (unknown detection), with the sentence that
      Saint could not confirm support and will not recommend it. The result
      carries "os_notes": how Linux, Windows and macOS differ and why.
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
    os_blocked = {}
    for spec in engines.SPECS:
        name = spec.name
        det = det_by_name.get(name)
        if det is not None and not det["installed"] and name != current_engine:
            not_installed.append({"engine": name,
                                  "install_hint": det.get("install_hint")})
        verdict, reason = engines.supports(name, model, machine)
        if os_sensor is not None and name != current_engine:
            gate, sentences = oslayer.engine_gate(os_sensor, name)
            if gate is not True and gate is not None:
                verdict = "no"
                reason = " ".join(sentences)
                os_blocked[name] = gate
        if verdict == "no":
            not_supported.append({"engine": name, "reason": reason})
            continue
        row = _engine_row(name, det, verdict, reason, model, machine,
                          measured_current, priors, current_engine,
                          upgrades=upgrades)
        if name in ("sglang", "vllm"):
            d = engine_catalog.dosa_advice(name)
            row["dosa"] = d
            short_dosa = (
                "DoSA++ (flash-indexer) long-context DSA advice [changes "
                "output, opt-in]: %s Scope: %s. %s %s"
                % (engine_catalog.DOSA_BENCHMARK_TEXT, d["scope"],
                   engine_catalog.DOSA_PATCH_NOTE, engine_catalog.DOSA_SCOPE_NOTE))
            row["dosa_note"] = d["note"]
            row["note"] = ((row["note"] + "; ") if row["note"] else "") + short_dosa
        rows.append(row)

    external_rows, external_notes = _external_catalog_engine_rows(
        machine, model, det_by_name, os_sensor)
    rows.extend(external_rows)

    ssd_stream = _moe_ssd_streaming_info(model, machine, os_sensor=os_sensor)
    if ssd_stream is not None:
        model_mib = int(float(model.get("file_size") or model.get("unique_total_b")) // (1 << 20))
        total_mib = int(float(machine.get("vram_mb") or 0) + float(machine.get("ram_mb") or 0))
        mem_detail = (
            "model %d MiB exceeds VRAM+RAM %d MiB; fits to launch via big-MoE "
            "SSD streaming (-lm mmap, --n-cpu-moe %s); speed is SSD-bound and "
            "unmeasured"
            % (model_mib, total_mib, ssd_stream.get("n_cpu_moe")))
        for row in rows:
            if (row["engine"] in OFFLOAD_ENGINES
                    and (row.get("memory_fit") or {}).get("verdict") == "no"):
                row["memory_fit"] = {"verdict": "tight", "detail": mem_detail}
                row["speed_label"] = "SSD-bound (unmeasured)"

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
        draft_guard=draft_guard, stacked=stacked)

    plan = _timing_plan(rows, model) if include_timing_plan else None
    choice = engine_catalog.advice_choice(
        machine, model, rows, os_sensor=os_sensor,
        current_engine=current_engine,
        include_output_changing=include_output_changing)
    os_confirmed = isinstance(os_sensor, dict) and os_sensor.get("os") in CONFIRMED_OS_NAMES
    if ssd_stream is not None and not include_output_changing and os_confirmed:
        ll_row = next((r for r in rows if r["engine"] == "llama.cpp"), None)
        if (ll_row is not None and ll_row.get("support") == "yes"
                and ll_row.get("installed")
                and (ll_row.get("memory_fit") or {}).get("verdict") != "no"):
            choice = {
                "engine": "llama.cpp",
                "status": "big-MoE SSD streaming, stock weights",
                "reason": (
                    "installed llama.cpp supports this GGUF MoE and model exceeds "
                    "VRAM plus RAM; run it with -lm mmap and --n-cpu-moe %s so "
                    "non-expert layers and hot experts stay on GPU while cold "
                    "experts stream from SSD (stock weights, f16 KV; speed is "
                    "SSD-bound and unmeasured)"
                    % ssd_stream.get("n_cpu_moe")),
                "changes_output": False,
                "advice_only": True,
                "speed_label": ssd_stream["speed_label"],
            }

    advice = ADVICE_ONLY
    if _is_laplace_defaults(upgrades, measured_current):
        advice = (advice + "; Saint's default spec candidate for this "
                  "setup is " + ladder_defaults.DEFAULT_SPEC + " (the "
                  "ngram-mod row in the ladder above; its Dec 10 token "
                  "identity did not repeat in the later 3-repetition P14 "
                  "and P5 runs, so it is unproven and off the lossless "
                  "Update 2 bar; advice only, Saint never enables it)")

    combos = [upgrade_stacker.stackable_combinations(r["engine"])
              for r in rows]
    def _num(x):
        if isinstance(x, dict) and isinstance(x.get("value"),
                                            (int, float)):
            return x["value"]
        return x if isinstance(x, (int, float)) and \
            not isinstance(x, bool) else None
    ranked = time_to_answer.ranked(
        [{"name": r["engine"],
          "tta_seconds": _num(r.get("tta_seconds")),
          "tok_per_s": _num(r.get("decode_tps"))} for r in rows
         if _num(r.get("decode_tps")) is not None or
         _num(r.get("tta_seconds")) is not None])
    label_by_name = dict((r["name"], r["rank_label"]) for r in ranked)
    for row in rows:
        row["rank_label"] = label_by_name.get(row["engine"])
    out = {
        "advice": advice,
        "machine": machine,
        "model": {k: model.get(k) for k in ("file_name", "architecture",
                                            "quant", "file_size", "looped")},
        "engine_rows": rows,
        "choice": choice,
        "ssd_streaming": ssd_stream,
        "ranked": ranked,
        "not_supported": not_supported,
        "not_installed": not_installed,
        "ladder": ladder,
        "timing_plan": plan,
        "stackable_upgrades": combos,
        "catalog_engine_advice": external_notes,
        "dosa_advice": [engine_catalog.dosa_advice("sglang"),
                        engine_catalog.dosa_advice("vllm")],
        "advice_rows": advice_rows(machine, model,
                                   available_files=available_files),
    }
    if os_sensor is not None:
        out["os_notes"] = oslayer.engine_notes(os_sensor)
        out["os_blocked"] = os_blocked
    out["text"] = render_text(out)
    return out


def semi_trusted_catalog(os_sensor=None, machine=None, model=None,
                         detected=None, measured_current=None, priors=None,
                         current_engine="llama.cpp", upgrades=()):
    """The semi-trusted engine catalog (engines/catalog.py) as advice data.

    ADVICE ONLY: it never installs, downloads, or switches anything. Every
    row carries its trust tier, hardware, weight formats, speculative-
    decoding support, winning regime, and the source URL from the Dec 11
    2026 research pass. Qwengine is never recommended with its default
    (abliterated) checkpoint; see engines.catalog.QWENGINE_GUARD.

    os_sensor: an oslayer.detect() dict, or None. When given the text ends
    with the OS notes (which OS was detected and how Linux, Windows and macOS
    differ for the hardware and engines the catalog names).
    machine and model: optional pair of local hardware/model facts. When
    supplied, the catalog also returns the recommender's advice-only engine
    choice; an unknown OS withholds that choice.
    """
    if (machine is None) != (model is None):
        raise ValueError("machine and model must be supplied together")
    from saint_observer.engines import buckwell
    available, buckwell_note = buckwell.availability(os_sensor)
    catalog_rows = [
        row for row in engine_catalog.CATALOG
        if row["name"] != "buckwell" or available
    ]
    text = engine_catalog.catalog_text(catalog_rows)
    out = {"advice": engine_catalog.ADVICE_ONLY,
           "general": tuple(row for row in catalog_rows
                            if row["scope"] == engine_catalog.GENERAL),
           "specialized": tuple(row for row in catalog_rows
                                if row["scope"] == engine_catalog.SPECIALIZED)}
    if not available:
        out["buckwell_note"] = buckwell_note
        text += "\n\nBuckwell not recommended: " + buckwell_note
    if os_sensor is not None:
        notes = list(oslayer.engine_notes(os_sensor))
        notes.extend(engine_catalog.os_advice_notes(os_sensor))
        out["os_notes"] = notes
        text = text + "\n\n" + "\n".join(notes)
    if machine is not None:
        recommendation = recommend(
            machine, model, detected=detected,
            measured_current=measured_current, priors=priors,
            current_engine=current_engine, upgrades=upgrades,
            include_timing_plan=False, os_sensor=os_sensor)
        out["recommendation"] = recommendation
        out["machine"] = recommendation["machine"]
        out["model"] = recommendation["model"]
        out["choice"] = recommendation["choice"]
        choice = recommendation["choice"]
        text += "\n\nadvice-only engine choice: "
        if choice["engine"]:
            text += "%s (%s)" % (choice["engine"], choice["status"])
        else:
            text += "withheld (%s)" % choice["reason"]
        text += "\n  reason: " + choice["reason"]
    out["text"] = text
    return out


def render_text(result, technical=False):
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
    choice = result.get("choice")
    if choice is not None:
        if choice.get("engine"):
            lines.append("advice-only engine choice: %s (%s)"
                         % (choice["engine"], choice["status"]))
        else:
            lines.append("advice-only engine choice withheld: %s"
                         % choice["reason"])
        lines.append("  reason: %s" % choice["reason"])
    ssd = result.get("ssd_streaming")
    if ssd and ssd.get("active") and choice and choice.get("engine") == ssd.get("engine"):
        lines.append("  big-MoE SSD streaming: ACTIVE (model %.2f GiB exceeds VRAM plus RAM %.2f GiB)"
                     % (ssd["model_gib"], ssd["vram_ram_gib"]))
        lines.append("  expert split: %s MoE layers on GPU, --n-cpu-moe %s on CPU; -lm mmap on (stock weights, f16 KV)"
                     % (ssd.get("n_gpu_moe_layers"), ssd.get("n_cpu_moe")))
        lines.append("  launch flags (advice only, you run it, Saint never launches): %s"
                     % " ".join(str(x) for x in ssd.get("flags") or ()))
        lines.append("  speed label: " + ssd["speed_label"])
        if ssd.get("sata_upper_tps") is not None and ssd.get("nvme_upper_tps") is not None:
            lines.append("  SSD bandwidth upper bounds (estimates, not measured): %.2f tok/s SATA ceiling, %.2f tok/s NVMe ceiling; random expert reads can be slower"
                         % (ssd["sata_upper_tps"], ssd["nvme_upper_tps"]))
        if ssd.get("catalog_advice"):
            lines.append("  Mistral 5 Nano catalog advice (all figures reported, not measured by Saint):")
            for note in ssd["catalog_advice"]:
                lines.append("    - " + note)
    lines.append("")
    lines.append(speed_ladder.render_text(result["ladder"],
                                          technical=technical))
    ranked = result.get("ranked") or []
    if ranked:
        lines.append("")
        lines.append("ranking (what ranked each row is labeled):")
        for r in ranked:
            parts = ["  %s" % r["name"]]
            if r.get("tta_seconds") is not None:
                parts.append("time to answer %.2f s" % r["tta_seconds"])
            if r.get("tok_per_s") is not None:
                parts.append("%s tok/s" % r["tok_per_s"])
            parts.append(r["rank_label"])
            lines.append(": ".join([parts[0], ", ".join(parts[1:])]))
    if result.get("advice_rows"):
        lines.append("")
        lines.append("advice rows (each labeled verified or estimated):")
        for row in result["advice_rows"]:
            head = "  %s [%s; %s]" % (
                row["title"], row["label"],
                row.get("output_label", "changes output"))
            lines.append(head)
            if row.get("command"):
                lines.append("    command (you run it, Saint never does): "
                             "%s" % row["command"])
            if row.get("numbers"):
                lines.append("    numbers: %s" % row["numbers"])
            if row.get("output_note"):
                lines.append("    %s" % row["output_note"])
            if row.get("warning"):
                lines.append("    warning: %s" % row["warning"])
            lay = row.get("lay") or {}
            for field in ("what", "pros", "cons", "who"):
                if lay.get(field):
                    lines.append("    %s: %s" % (field, lay[field]))
    if result.get("catalog_engine_advice"):
        lines.append("")
        lines.append("external catalog engine advice (advice only, reported/"
                     "external figures not measured by Saint; changes output):")
        for note in result["catalog_engine_advice"]:
            lines.append("  - " + note)
    if result.get("dosa_advice"):
        lines.append("")
        lines.append("DoSA++ long-context DSA optimization advice on SGLang "
                     "and vLLM (not standalone engines; changes output, opt-in):")
        for d in result["dosa_advice"]:
            lines.append("  %s: %s" % (d["engine"], d["note"]))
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
    if result.get("os_notes"):
        lines.append("")
        lines.extend(result["os_notes"])
    if result["timing_plan"]:
        lines.append("")
        lines.append("timing plan (text only, never executed by Saint):")
        for c in result["timing_plan"]:
            lines.append("  %s:" % c["engine"])
            if c.get("launch_config"):
                lines.append("    launch: %s" % " ".join(map(str, c["launch_config"])))
            if c.get("launch_note"):
                lines.append("    launch note: %s" % c["launch_note"])
            if c.get("launch_error"):
                lines.append("    launch config unavailable: %s"
                             % c["launch_error"])
            for s in c["steps"]:
                lines.append("    - " + s)
    return "\n".join(lines)


def render_lay_text(result):
    """The recommendation's plain-language explanation, without ladder data."""
    lines = [result["advice"], ""]
    machine = result["machine"]
    model = result["model"]
    lines.append("For %s on %s (VRAM %s MiB, RAM %s MiB):"
                 % (model.get("file_name") or model.get("name") or "this model",
                    machine.get("gpu_name") or "this machine",
                    machine.get("vram_mb"), machine.get("ram_mb")))
    lines.append("Why it may help, with pros and cons:")
    for row in result["ladder"]["rows"]:
        if row["changes_output"]:
            label = "changes output"
        elif row.get("output_identity") == "unproven":
            label = "output identity unproven"
        else:
            label = "output unchanged"
        lines.append("  %s [%s]" % (row["name"], label))
        lay = row.get("lay") or {}
        for field in ("what", "pros", "cons", "who"):
            if lay.get(field):
                lines.append("    %s: %s" % (
                    "who it suits" if field == "who" else field, lay[field]))
    return "\n".join(lines)


def render_catalog_lay_text(result):
    """The catalog's plain-language why, pros and cons without technical data."""
    lines = [result["advice"], ""]
    general = result.get("general", ())
    specialized = result.get("specialized", ())
    catalog = list(general) + list(specialized)
    lines.append("Semi-trusted engine catalog: %d general-purpose + %d "
                 "specialized/per-model engines." %
                 (len(general), len(specialized)))
    lines.append("Why it may help, with pros and cons:")
    for row in catalog:
        lines.append("")
        lines.append("%s [%s, %s] [%s]" %
                    (row["name"], row.get("scope", ""),
                     row.get("tier", ""),
                     row.get("label", "changes output")))
        lay = row.get("lay") or engine_catalog.lay_for(row["name"])
        lines.append("  why: %s" % lay["what"])
        lines.append("  pros: %s" % lay["pros"])
        lines.append("  cons: %s" % lay["cons"])
        lines.append("  who it suits: %s" % lay["who"])
    if result.get("buckwell_note"):
        lines.extend(("", "Buckwell not recommended: " +
                     result["buckwell_note"]))
    return "\n".join(lines)

def render_technical_text(result):
    """Render only the optional technical detail for the speed ladder."""
    return speed_ladder.render_technical_text(result["ladder"])
