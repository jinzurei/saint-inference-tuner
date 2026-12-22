"""Dynamic context vs quant balancer (advice only, read-only).

Compares common weight quants (IQ4_NL, Q4_K_M, Q6_K, Q8_0) across context
tiers (or one caller-supplied --context) against a VRAM and RAM budget.
Flags when a heavier quant pushes extra layers onto the CPU and slows
decode at the chosen context, and recommends the highest-quality quant
and largest context on the fast side of that offload cliff.

Stock weights are never edited. Rows whose quant differs from the current
model file are explicitly marked "changes output" relative to that file.
Nothing here starts an engine or applies a setting.
"""
import os

MIB = float(1 << 20)
GIB = float(1 << 30)

QUANTS = ("IQ4_NL", "Q4_K_M", "Q6_K", "Q8_0")
QUANT_BPW = {"IQ4_NL": 4.5, "Q4_K_M": 4.85, "Q6_K": 6.56, "Q8_0": 8.5}
QUANT_QUALITY = {"IQ4_NL": 1, "Q4_K_M": 2, "Q6_K": 3, "Q8_0": 4}
CONTEXT_TIERS = (4096, 8192, 16384, 32768)
DEFAULT_CURRENT_QUANT = "Q4_K_M"

CHANGES_OUTPUT = "changes output"

LAY = {
    "what": (
        "A side-by-side comparison of weight quant size and context length "
        "for your VRAM and RAM, showing where the KV cache and extra weight "
        "bytes force layers off the GPU and slow decoding down."
    ),
    "pros": (
        "Finds the highest-quality quant and largest context that stay on "
        "the GPU fast path instead of falling off the CPU-offload cliff."
    ),
    "cons": (
        "Layer fit and speed are estimates from bit-widths and bandwidth, "
        "not measured runs, and a different weight quant file is a "
        "different quantization of the weights (labeled changes output "
        "relative to your current quant file)."
    ),
    "who": (
        "Anyone choosing between Q4_K_M, Q6_K, Q8_0 or IQ4_NL and a longer "
        "context window on a GPU with limited VRAM."
    ),
}

WHY = (
    "It helps because decode speed falls off a cliff once KV cache growth "
    "or heavier weights push layers from VRAM onto CPU RAM, and more "
    "context with a smaller quant often beats a heavier quant with most "
    "layers on CPU."
)

PROS = (
    "Makes the VRAM, KV-cache and RAM trade-off explicit at each context, "
    "keeps f16 KV and stock weights as the default, and names every "
    "heavier-quant CPU spill."
)

CONS = (
    "Estimates use nominal bits per weight and spec-class memory "
    "bandwidths, so real fit varies with compute buffers, context "
    "architecture and desktop VRAM use. Switching to a different weight "
    "quant file changes model output relative to the current file."
)

TECHNICAL = (
    "Estimated model bytes scale by nominal bits per weight (IQ4_NL 4.5, "
    "Q4_K_M 4.85, Q6_K 6.56, Q8_0 8.5 bpw) relative to the current quant. "
    "f16 KV bytes are 2 (K,V) x layers x kv_heads x head_dim x context x 2 "
    "bytes. Compute workspace is estimated as 900 MiB + 0.08 MiB per "
    "context token, and 10% of VRAM is reserved as headroom. Placement "
    "minimizes CPU layers with a contiguous suffix on GPU (llama.cpp "
    "--n-cpu-moe semantics for MoE, dense layer count for dense models). "
    "The fast baseline is the smallest CPU layer count among fitting "
    "Q4_K_M placements; any layout above that count (or failing VRAM/RAM "
    "fit) is marked past the cliff, and heavier quants adding CPU layers "
    "over Q4_K_M at the same context are flagged as quant offload cliffs."
)

OS_NOTES = (
    "Linux: CUDA VRAM is separate from system RAM; pinned host memory and "
    "page cache pressure affect CPU-offloaded layers, and desktop/display "
    "VRAM use reduces what is free.",
    "Windows: WDDM GPU memory paging can spill allocations into system RAM "
    "before an outright out-of-memory error, which looks like a sudden "
    "decode slowdown; the pagefile and graphics driver reserve also eat "
    "into usable VRAM.",
    "macOS: Apple silicon unified memory shares one physical RAM pool "
    "between CPU and GPU, so there is no separate VRAM pool, but Metal "
    "still has a working-set limit (often around two-thirds to three-quarters "
    "of RAM) and exceeding it swaps or compresses memory.",
)


def _as_float(value, name):
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError("%s must be a positive number" % name)
    if out != out or out <= 0:
        raise ValueError("%s must be a positive number" % name)
    return out


def _as_context(value, name="context"):
    if isinstance(value, bool):
        raise ValueError("%s must be a positive integer" % name)
    try:
        ctx = int(value)
    except (TypeError, ValueError):
        raise ValueError("%s must be a positive integer" % name)
    if isinstance(value, float) and not value.is_integer():
        raise ValueError("%s must be a positive integer" % name)
    if ctx <= 0:
        raise ValueError("%s must be a positive integer" % name)
    return ctx


EXTRA_QUANT_BPW = {
    "Q2_K": 2.63, "Q3_K_S": 3.5, "Q3_K_M": 3.9, "Q3_K_L": 4.3,
    "Q4_0": 4.5, "Q4_1": 4.9, "Q4_K_S": 4.6, "Q5_0": 5.5,
    "Q5_1": 5.9, "Q5_K_S": 5.5, "Q5_K_M": 5.69, "IQ4_XS": 4.25,
    "F16": 16.0, "BF16": 16.0, "F32": 32.0, "NVFP4": 4.25, "MXFP4": 4.25,
}


def bpw_for_quant(quant, default=None):
    q = str(quant or "").upper()
    if q in QUANT_BPW:
        return QUANT_BPW[q]
    return EXTRA_QUANT_BPW.get(q, default)


def quant_from_name(name, default=DEFAULT_CURRENT_QUANT):
    from saint_observer import gguf_bytes
    if name and str(name).lower().endswith(".gguf") and os.path.isfile(str(name)):
        header_q = gguf_bytes.quant_for_file(str(name))
        if header_q:
            return header_q
    q = gguf_bytes.quant_from_name(str(name or ""))
    if q:
        return q
    text = str(name or "").upper()
    for q in ("IQ4_NL", "Q4_K_M", "Q6_K", "Q8_0"):
        if q in text:
            return q
    return default


def expert_bytes_sum(rows):
    return sum(float(r.get("expert_bytes") or 0) for r in rows or ())


def _normalize_facts(facts, model_path=None, model_size_bytes=None,
                     model_size_gib=None, kv_layers=None, kv_heads=None,
                     head_dim=None, is_moe=None):
    path = model_path
    raw = dict(facts) if isinstance(facts, dict) else {}
    if path is None:
        path = raw.get("path") or raw.get("name")
    if not raw and model_size_bytes is None and model_size_gib is not None:
        model_size_bytes = float(model_size_gib) * GIB
    if not raw and model_size_bytes is not None:
        raw["file_bytes"] = int(model_size_bytes)
    file_bytes = float(raw.get("file_bytes") or 0)
    if file_bytes <= 0 and path and os.path.isfile(str(path)):
        try:
            file_bytes = float(os.path.getsize(str(path)))
        except OSError:
            file_bytes = 0.0
    layers = raw.get("layers")
    kv = dict(raw.get("kv") or {})
    n_kv_layers = (kv.get("layers") or kv_layers
                   or (len(layers) if layers else None) or 32)
    layer_rows = list(layers) if isinstance(layers, list) and layers else []
    if not layer_rows or (expert_bytes_sum(layer_rows) == 0
                          and len(layer_rows) < int(n_kv_layers)):
        layer_rows = [{"index": i, "expert_bytes": 0, "passes": 1}
                      for i in range(int(n_kv_layers))]
    expert_total = sum(float(l.get("expert_bytes") or 0) for l in layer_rows)
    if is_moe is None:
        moe = expert_total > 0
    else:
        moe = bool(is_moe)
        if moe and expert_total <= 0:
            per = (file_bytes or 20.0 * GIB) * 0.8 / max(1, len(layer_rows))
            layer_rows = [{"index": i, "expert_bytes": per, "passes": 1}
                          for i in range(len(layer_rows))]
            expert_total = sum(l["expert_bytes"] for l in layer_rows)
    if file_bytes <= 0:
        other_guess = float(raw.get("other_bytes") or 0)
        file_bytes = other_guess + expert_total
        if file_bytes <= 0:
            file_bytes = 20.0 * GIB
        if not moe and expert_total <= 0:
            layer_rows = [{"index": i, "expert_bytes": 0, "passes": 1}
                          for i in range(int(n_kv_layers))]
    other_bytes = raw.get("other_bytes")
    if other_bytes is None:
        other_bytes = max(0.0, file_bytes - expert_total)
    kv_layers_final = kv.get("layers") or kv_layers or int(n_kv_layers)
    return {
        "name": raw.get("name") or (os.path.basename(str(path)) if path else "model"),
        "path": path or raw.get("path"),
        "architecture": raw.get("architecture") or "",
        "file_type": raw.get("file_type"),
        "quant_label": raw.get("quant_label"),
        "file_bytes": float(file_bytes),
        "other_bytes": float(other_bytes),
        "host_table_bytes": float(raw.get("host_table_bytes") or 0),
        "active_share": raw.get("active_share"),
        "layers": layer_rows,
        "moe": moe,
        "kv": {
            "layers": int(kv_layers_final or 1),
            "kv_heads": int(kv.get("kv_heads") or kv_heads or 4),
            "head_dim": int(kv.get("head_dim") or head_dim or 128),
        },
    }


def _load_facts_input(facts, model_path, **kw):
    if isinstance(facts, (str, bytes, os.PathLike)):
        model_path = str(facts)
        facts = None
    if facts is None and model_path:
        try:
            from saint_observer import autofit
            facts = autofit.model_facts_from_gguf(model_path)
        except Exception:
            facts = None
    return _normalize_facts(facts, model_path=model_path, **kw)


def apply_layer_budget(result, layer_budget):
    """Pin stock_recommendation to an autofit layer budget for its context.

    Shared by autofit.plan and ascend so the context/quant stock pick and the
    autofit placement never quote different GPU/CPU counts for the same model
    and context. Candidate rows themselves keep their per-row math.
    """
    if not isinstance(result, dict) or not isinstance(layer_budget, dict):
        return result
    try:
        gpu_n = int(layer_budget.get("gpu_layers", layer_budget.get("n_gpu_layers")))
        cpu_n = int(layer_budget.get("cpu_layers", layer_budget.get("n_cpu_layers")))
    except (TypeError, ValueError):
        return result
    if gpu_n < 0 or cpu_n < 0:
        return result
    context_val = layer_budget.get("context")
    try:
        context_val = int(context_val) if context_val is not None else None
    except (TypeError, ValueError):
        context_val = None
    if (context_val is not None and result.get("contexts")
            and context_val not in result["contexts"]):
        return result
    cur_q = result.get("current_quant")
    quant = layer_budget.get("quant") or cur_q
    base_row = None
    for row in result.get("candidates") or ():
        if row.get("quant") == quant and (context_val is None or row.get("context") == context_val):
            base_row = row
            break
    if base_row is None:
        for row in result.get("candidates") or ():
            if row.get("quant") == cur_q:
                base_row = row
                break
    if base_row is None and result.get("comparison_quant"):
        for row in result.get("candidates") or ():
            if row.get("quant") == result["comparison_quant"] and (
                    context_val is None or row.get("context") == context_val):
                base_row = row
                break
    stock = dict(base_row or {})
    stock.update({
        "quant": quant,
        "context": context_val if context_val is not None else stock.get("context"),
        "gpu_layers": gpu_n,
        "cpu_layers": cpu_n,
        "n_cpu_moe": cpu_n if stock.get("moe", True) else None,
        "changes_output": False,
        "fits": True,
        "fast_side": True,
        "decode_slowdown": False,
        "layer_budget_source": "autofit",
    })
    result["stock_recommendation"] = stock
    budget_info = {"gpu_layers": gpu_n, "cpu_layers": cpu_n,
                   "context": stock["context"], "quant": quant}
    result["autofit_layer_budget"] = budget_info
    result["active_split"] = dict(budget_info)
    return result


def balance_context_quant(facts=None, vram_mib=None, ram_mib=None,
                          cap_gib=None, context=None, current_quant=None,
                          model_path=None, bandwidths=None,
                          vram_total_mib=None, total_ram_mib=None,
                          model_size_bytes=None, model_size_gib=None,
                          kv_layers=None, kv_heads=None, head_dim=None,
                          is_moe=None, layer_budget=None, **kwargs):
    """Evaluate QUANTS across context tiers (or context) for VRAM + RAM.

    facts may be an autofit facts dict or a GGUF path. vram_mib and RAM
    (cap_gib or ram_mib/total_ram_mib) define the memory budget. Returns a
    dict with all candidates, cliff flags and stock/quality picks.
    """
    if vram_mib is None:
        vram_mib = vram_total_mib
    vram = _as_float(vram_mib, "vram_mib")
    if ram_mib is None:
        ram_mib = total_ram_mib
    ram_total = float(ram_mib) if ram_mib is not None else None
    if cap_gib is not None:
        ram_budget = _as_float(cap_gib, "cap_gib") * 1024.0
    elif ram_total is not None and ram_total > 0:
        ram_budget = ram_total * 0.75
    else:
        ram_budget = vram * 4.0
    ram_cap_gib = ram_budget / 1024.0
    from saint_observer import autofit as _af
    norm = _load_facts_input(
        facts, model_path, model_size_bytes=model_size_bytes,
        model_size_gib=model_size_gib, kv_layers=kv_layers,
        kv_heads=kv_heads, head_dim=head_dim, is_moe=is_moe)

    cur_q = str(current_quant or norm.get("quant_label") or "").upper()
    if not cur_q or cur_q not in QUANT_BPW:
        header_q = None
        if not cur_q or cur_q not in QUANT_BPW:
            hdr_path = norm.get("path")
            if hdr_path and os.path.isfile(str(hdr_path)):
                try:
                    from saint_observer import gguf_bytes
                    header_q = gguf_bytes.quant_for_file(hdr_path)
                except Exception:
                    header_q = None
        if header_q:
            cur_q = str(header_q).upper()
        elif not cur_q or (cur_q not in QUANT_BPW and bpw_for_quant(cur_q) is None):
            cur_q = quant_from_name(norm["path"] or norm["name"])
    cur_bpw = bpw_for_quant(cur_q, QUANT_BPW[DEFAULT_CURRENT_QUANT])
    cmp_q = cur_q if cur_q in QUANTS else (
        cur_q if cur_q in QUANT_BPW else "Q4_K_M")

    if context is not None and str(context).strip() != "":
        contexts = [_as_context(context, "--context")]
    else:
        contexts = list(CONTEXT_TIERS)

    bw = dict(bandwidths or {})
    gpu_bw = float(bw.get("gpu_bw", 448.0e9))
    ram_bw = float(bw.get("ram_bw", 50.0e9))
    disk_bw = float(bw.get("disk_bw", 3.5e9))

    kv_shape = norm["kv"]
    n_layers = len(norm["layers"])
    n_moe = sum(1 for l in norm["layers"] if float(l.get("expert_bytes") or 0) > 0)
    moe = bool(norm["moe"] and n_moe > 0)
    layer_expert = [float(l.get("expert_bytes") or 0) for l in norm["layers"]]
    active_share = norm.get("active_share")
    share = (float(active_share) if isinstance(active_share, (int, float))
             and 0 < float(active_share) <= 1 else 1.0)

    rows = []
    for quant in QUANTS:
        ratio = QUANT_BPW[quant] / cur_bpw
        scaled_file = norm["file_bytes"] * ratio
        if moe:
            other_mib = norm["other_bytes"] * ratio / MIB
            exp_mib = [b * ratio / MIB for b in layer_expert]
            host_mib = norm["host_table_bytes"] * ratio / MIB
        else:
            embed_mib = scaled_file * 0.08 / MIB
            block_pool = max(0.0, scaled_file / MIB - embed_mib)
            per_block = block_pool / max(1, n_layers)
            other_mib = embed_mib
            exp_mib = [per_block for _ in range(n_layers)]
            host_mib = 0.0
        gpu_other_mib = max(0.0, other_mib - host_mib)
        vram_facts = {
            "layers": norm["layers"],
            "kv": kv_shape,
            "other_bytes": gpu_other_mib * MIB,
            "architecture": norm["architecture"],
        }
        gpu_budget = max(0.0, vram - _af.VRAM_SLACK_MIB)

        for ctx in contexts:
            kv_mib_val = _af.kv_mib(vram_facts, "f16", ctx)
            overhead_mib = _af._context_overhead_mib(vram_facts, ctx)
            compute_mib = (_af.COMPUTE_BUFFER_MIB + overhead_mib
                           + (_af.SAFETY_MARGIN_MIB if overhead_mib > 0 else 0.0))
            fixed_vram = gpu_other_mib + kv_mib_val + compute_mib
            max_cpu = len(exp_mib)
            cpu_n = max_cpu
            for cand_cpu in range(max_cpu + 1):
                gpu_part = sum(exp_mib[cand_cpu:])
                cand_vram = _af.vram_need_mib(
                    vram_facts, gpu_part * MIB, "f16", ctx)
                if cand_vram <= gpu_budget:
                    cpu_n = cand_cpu
                    break
            cpu_weight_mib = sum(exp_mib[:cpu_n])
            gpu_weight_mib = sum(exp_mib[cpu_n:])
            vram_need = _af.vram_need_mib(
                vram_facts, gpu_weight_mib * MIB, "f16", ctx)
            ram_need = _af.ram_need_gib(
                vram_facts, cpu_weight_mib * MIB, "mmap")
            fits_vram = vram_need <= gpu_budget
            fits_ram = ram_need <= ram_cap_gib
            fits = fits_vram and fits_ram

            gpu_bytes_tok = (other_mib + gpu_weight_mib) * MIB
            cpu_active_mib = cpu_weight_mib * (share if moe else 1.0)
            cpu_bytes_tok = cpu_active_mib * MIB
            ram_resident_frac = (min(1.0, ram_budget / cpu_weight_mib)
                                 if cpu_weight_mib > 0 else 1.0)
            secs = (gpu_bytes_tok / gpu_bw
                    + cpu_bytes_tok * ram_resident_frac / ram_bw
                    + cpu_bytes_tok * (1.0 - ram_resident_frac) / disk_bw)
            est_tps = round(1.0 / secs, 2) if secs > 0 else None

            rows.append({
                "quant": quant,
                "bpw": QUANT_BPW[quant],
                "context": ctx,
                "kv_type": "f16",
                "kv_mib": round(kv_mib_val, 1),
                "compute_buffer_mib": round(compute_mib, 1),
                "other_weights_mib": round(other_mib, 1),
                "vram_need_mib": round(vram_need, 1),
                "vram_budget_mib": round(gpu_budget, 1),
                "cpu_weight_mib": round(cpu_weight_mib, 1),
                "ram_need_gib": round(ram_need, 2),
                "gpu_layers": max(0, n_layers - cpu_n),
                "cpu_layers": cpu_n,
                "n_layers": n_layers,
                "moe": moe,
                "n_cpu_moe": cpu_n if moe else None,
                "fits_vram": fits_vram,
                "fits_ram": fits_ram,
                "fits": fits,
                "est_tps": est_tps,
                "speed_basis": "estimated from bandwidth bounds, not measured",
                "changes_output": quant != cur_q,
                "weight_quant_note": (
                    "stock current quant file; weights unchanged"
                    if quant == cur_q else
                    "changes output relative to the current %s weight file "
                    "(uses a different %s quant file; stock weights on disk "
                    "are never edited)" % (cur_q, quant)),
            })

    q4_rows = [r for r in rows if r["quant"] == "Q4_K_M" and r["fits"]]
    if q4_rows:
        smallest_ctx = min(r["context"] for r in q4_rows)
        baseline_fast = min(r["cpu_layers"] for r in q4_rows
                            if r["context"] == smallest_ctx)
    else:
        fitting = [r["cpu_layers"] for r in rows if r["fits"]]
        baseline_fast = min(fitting) if fitting else 0

    by_key = {(r["quant"], r["context"]): r for r in rows}
    heavy_warnings = []
    cliff_warnings = []
    for r in rows:
        ref = by_key.get(("Q4_K_M", r["context"]))
        ref_cpu = ref["cpu_layers"] if ref else baseline_fast
        ref_tps = ref.get("est_tps") if ref else None
        extra_cpu = max(0, r["cpu_layers"] - ref_cpu)
        r["reference_q4_cpu_layers"] = ref_cpu
        r["extra_cpu_layers_vs_q4"] = extra_cpu
        heavy_cliff = bool(r["quant"] in ("Q6_K", "Q8_0") and extra_cpu > 0)
        past_cliff = bool((not r["fits"]) or r["cpu_layers"] > baseline_fast
                          or extra_cpu > 0)
        slowdown = bool(extra_cpu > 0 or (r["cpu_layers"] > baseline_fast)
                        or not r["fits"])
        if not slowdown and ref_tps and r["est_tps"] and r["quant"] != "Q4_K_M":
            if r["est_tps"] < ref_tps * 0.95:
                slowdown = True
        reasons = []
        if heavy_cliff:
            layer_word = "layer" if extra_cpu == 1 else "layers"
            msg = (
                "%s at context %d pushes %d extra %s onto the CPU "
                "compared with Q4_K_M (%d vs %d CPU layers); decode moves "
                "off VRAM bandwidth onto slower CPU RAM/SSD, causing "
                "estimated decode slowdown" % (
                    r["quant"], r["context"], extra_cpu, layer_word,
                    r["cpu_layers"], ref_cpu))
            reasons.append(msg)
            heavy_warnings.append(msg)
        elif past_cliff and r["fits"]:
            reasons.append(
                "%s at context %d uses %d CPU layers, above the %d-layer "
                "fast baseline (extra CPU offload slows decode)" % (
                    r["quant"], r["context"], r["cpu_layers"],
                    baseline_fast))
        if not r["fits"]:
            why_not = []
            if not r["fits_vram"]:
                why_not.append("needs about %.1f GiB VRAM vs %.1f GiB usable budget"
                               % (r["vram_need_mib"] / 1024.0, gpu_budget / 1024.0))
            if not r["fits_ram"]:
                why_not.append("CPU-resident weights plus mmap base need about %.1f GiB RAM vs %.1f GiB budget"
                               % (float(r.get("ram_need_gib") or 0.0), ram_cap_gib))
            reasons.append("does not fit budget: %s" % "; ".join(why_not))
            slowdown = True
        r["cliff"] = past_cliff
        r["quant_offload_cliff"] = heavy_cliff
        r["decode_slowdown"] = slowdown
        r["fast_side"] = bool(r["fits"] and not past_cliff and not slowdown)
        r["cliff_reasons"] = reasons
        if past_cliff and reasons:
            cliff_warnings.append(reasons[0])

    fast_rows = [r for r in rows if r["fast_side"]]
    recommended = (max(fast_rows, key=lambda r: (
        QUANT_QUALITY[r["quant"]], r["context"])) if fast_rows else None)
    stock_rows = [r for r in fast_rows if r["quant"] == cmp_q]
    stock_rec = (max(stock_rows, key=lambda r: r["context"])
                 if stock_rows else None)
    if stock_rec is not None and cmp_q != cur_q:
        stock_rec = dict(stock_rec, quant=cur_q, grid_quant=cmp_q)
    max_fast_ctx = max((r["context"] for r in fast_rows), default=None)
    largest_ctx_rec = None
    if max_fast_ctx is not None:
        at_max = [r for r in fast_rows if r["context"] == max_fast_ctx]
        largest_ctx_rec = max(at_max, key=lambda r: QUANT_QUALITY[r["quant"]])

    result = {
        "model": norm["name"],
        "model_path": norm.get("path") or model_path,
        "current_quant": cur_q,
        "quant_source": ("gguf_header" if (norm.get("quant_label") or norm.get("file_type") is not None) else "filename_or_argument"),
        "comparison_quant": cmp_q,
        "vram_mib": vram,
        "ram_budget_mib": round(ram_budget, 1),
        "contexts": contexts,
        "quants": list(QUANTS),
        "baseline_fast_cpu_layers": baseline_fast,
        "candidates": rows,
        "results": rows,
        "recommendation": recommended,
        "recommended_quant": recommended["quant"] if recommended else None,
        "recommended_context": recommended["context"] if recommended else None,
        "stock_recommendation": stock_rec,
        "largest_context_recommendation": largest_ctx_rec,
        "cliff_warnings": cliff_warnings,
        "heavy_quant_warnings": heavy_warnings,
        "changes_output": False,
        "stock_weights_default": True,
        "lay": dict(LAY),
        "why": WHY,
        "pros": PROS,
        "cons": CONS,
        "technical": TECHNICAL,
        "os_notes": list(OS_NOTES),
        "kv_note": (
            "KV cache stays f16 by default (stock, no output change). "
            "Quantized KV such as -ctk q8_0 -ctv q8_0 or -ctk q4_0 -ctv q4_0 "
            "shrinks KV memory but changes output and is opt-in only."),
        "advice": (
            "Advice only: nothing was downloaded, converted, launched or "
            "applied. Stock weights are never edited."),
    }
    if layer_budget is not None:
        apply_layer_budget(result, layer_budget)
    return result


def context_quant_plan(*args, **kwargs):
    return balance_context_quant(*args, **kwargs)


def render_context_quant(result, technical=False):
    """Plain-text lines for a balance_context_quant result."""
    lines = ["dynamic context vs quant balance for %s" % (result.get("model") or "model")]
    lines.append("  budget: VRAM %.1f GiB, RAM budget %.1f GiB, current quant %s"
                 % (result["vram_mib"] / 1024.0,
                    result["ram_budget_mib"] / 1024.0,
                    result["current_quant"]))
    stock = result.get("stock_recommendation")
    if stock:
        lines.append("  stock-weight default: %s at context %d tokens, %d GPU layers / %d CPU layers, KV f16 (stock weights, no output change)"
                     % (stock["quant"], stock["context"], stock["gpu_layers"],
                        stock["cpu_layers"]))
    else:
        lines.append("  stock-weight default: no %s layout on the fast side fits this budget at the evaluated context(s); try a smaller context or lighter quant (changes output if quant file changes)"
                     % result.get("current_quant"))
    rec = result.get("recommendation")
    if rec:
        suffix = ("; " + rec["weight_quant_note"]) if rec.get("changes_output") else " (stock current weights)"
        lines.append("  highest-quality fast-side pick: %s at context %d tokens%s"
                     % (rec["quant"], rec["context"], suffix))
    lcr = result.get("largest_context_recommendation")
    if lcr:
        suffix = ("; " + lcr["weight_quant_note"]) if lcr.get("changes_output") else " (stock current weights)"
        lines.append("  largest fast-side context pick: context %d tokens with %s%s"
                     % (lcr["context"], lcr["quant"], suffix))
    lines.append("  evaluated layouts (KV f16):")
    for r in result.get("candidates", []):
        verdict = "fast side of cliff" if r["fast_side"] else (
            "PAST CLIFF / decode slowdown" if r["decode_slowdown"] else "not on fast side")
        flag = ", changes output vs current quant" if r.get("changes_output") else ", stock quant file"
        lines.append("    %s @ %d: %d GPU / %d CPU layers, VRAM est %.1f GiB, %s%s%s"
                     % (r["quant"], r["context"], r["gpu_layers"], r["cpu_layers"],
                        r["vram_need_mib"] / 1024.0, verdict, flag,
                        "" if r["fits"] else ", over memory budget"))
        if technical and r.get("est_tps") is not None:
            lines.append("      technical speed index: %.2f tok/s (bandwidth bound, not measured)" % r["est_tps"])
    for w in result.get("heavy_quant_warnings", []):
        lines.append("  heavy-quant cliff warning: %s" % w)
    other_cliffs = [w for w in result.get("cliff_warnings", [])
                    if w not in set(result.get("heavy_quant_warnings", []))]
    for w in other_cliffs[:8]:
        lines.append("  cliff warning: %s" % w)
    lines.append("  why it helps: %s" % result["why"])
    lines.append("  pros: %s" % result["pros"])
    lines.append("  cons: %s" % result["cons"])
    lines.append("  KV note: %s" % result["kv_note"])
    lines.append("  weights on disk: never edited or converted; "
                 "quant file alternatives above are opt-in and labeled where they change output.")
    for note in result.get("os_notes", []):
        lines.append("  OS note: %s" % note)
    if technical:
        lines.append("  technical: %s" % result["technical"])
    lines.append("  " + result["advice"])
    return lines
