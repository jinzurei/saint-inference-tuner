"""Engine-agnostic upgrade stacker (update 2, P15).

The stackable upgrade methods Saint knows (a smaller weight file, the KV
cache data type, the attention kernel, prefix/prompt reuse, speculative
drafting, and the MoE expert/weight cache), checked against every engine
adapter in saint_observer.engines. Each (engine, method) pair gets an
explicit applicability verdict:

  supported       the engine has the feature, with a short honest reason
  not supported   the engine does not have it, with the reason (an engine
                  with no speculative decoding says so)
  unknown         Saint does not know; an unknown engine fails safe to
                  "unknown" for every method instead of guessing

Numbers: every factor the stacker shows is labeled "verified" (measured by
Saint on this machine; the caller passes the run id) or "estimated" (with
its basis, for example "cost model"). An estimate is never presented as
verified, and a stacked combination stays "estimated" unless the caller
passes the run id of a measurement of that exact combination.

Conflicts and ordering: each method declares the aspects it touches (its
"lanes"); two methods that share a lane cannot stack (for example the KV
cache type and the attention variant both change the KV layout), and the
stack is reported with the conflict instead of a made-up number. Applied
methods are listed in a fixed canonical order (weights first, then the
cache, then decode). A method that changes output marks the whole stack as
output-changing.

Pure functions on caller-supplied data. This module never measures,
installs, starts, or switches anything.
"""

from saint_observer import hints

VERDICT_SUPPORTED = "supported"
VERDICT_NOT_SUPPORTED = "not supported"
VERDICT_UNKNOWN = "unknown"
VERDICTS = (VERDICT_SUPPORTED, VERDICT_NOT_SUPPORTED, VERDICT_UNKNOWN)

LABEL_VERIFIED = "verified"
LABEL_ESTIMATED = "estimated"

# Canonical stacking order: weights first, then the KV cache, then decode.
ORDER = ("quantization", "expert_cache", "kv_cache_type", "turboquant_kv",
         "attention_variant", "prefix_reuse", "speculative_drafting",
         "thinking_budget")


def _method(mid, title, changes_output, lanes):
    return {"id": mid, "title": title, "changes_output": bool(changes_output),
            "lanes": tuple(lanes)}


METHODS = (
    _method("quantization", "a smaller weight format (a different quant file)",
            True, ("weights",)),
    _method("expert_cache", "MoE expert weights cached in VRAM, the rest in RAM",
            False, ("weight_residency",)),
    _method("kv_cache_type", "KV cache data type (the stored keys and values "
                             "of past tokens)", True, ("kv_layout",)),
    _method("attention_variant", "attention kernel variant (for example flash "
                                 "attention)", True, ("kv_layout",)),
    _method("prefix_reuse", "prefix / prompt cache reuse", False, ("prefix",)),
    _method("speculative_drafting", "speculative drafting (a drafter proposes, "
                                    "the target verifies)", False, ("draft",)),
    _method("turboquant_kv", "TurboQuant KV cache compression (turbo3 or "
                             "turbo4), opt-in", True, ("kv_layout",)),
    _method("thinking_budget", "a cap on how long a reasoning model thinks "
                               "(runtime flag, opt-in)", True,
            ("reasoning_length",)),
)

_BY_ID = dict((m["id"], m) for m in METHODS)

_NOT_MEASURED = "not measured on this machine yet"

# (verdict, reason) per (engine, method). The reasons name their source: the
# reference llama-server help text in bench/kimi-prompts/ref/, the Dec 11
# 2026 research pass behind engines/catalog.py, or a measurement on this
# machine. Nothing here invents support.
_SUPPORT = {
    "llama.cpp": {
        "quantization": (VERDICT_SUPPORTED,
                         "llama.cpp runs GGUF files; a different quant file "
                         "of the same model is the path, and it changes "
                         "output"),
        "expert_cache": (VERDICT_UNKNOWN,
                         "the --moe-cache-mib flag string is in the reference "
                         "help text of this build, but Saint only measured "
                         "the expert cache on the crossover build"),
        "kv_cache_type": (VERDICT_SUPPORTED,
                          "-ctk/--cache-type-k and -ctv/--cache-type-v are in "
                          "the reference help text; any type other than f16 "
                          "quantizes the cache and changes output"),
        "attention_variant": (VERDICT_SUPPORTED,
                              "-fa/--flash-attn on/off/auto is in the "
                              "reference help text; numerics can differ, so "
                              "the identity check decides"),
        "prefix_reuse": (VERDICT_SUPPORTED,
                         "--cache-prompt is on by default and --cache-reuse "
                         "covers shifted reuse; the same prompt returns the "
                         "same tokens"),
        "speculative_drafting": (VERDICT_SUPPORTED,
                                 "--spec-type is in the reference help text; "
                                 "the ngram-mod level was measured "
                                 "token-identical on 6/6 prompts on this "
                                 "machine in the Dec 10 one-repetition "
                                 "sweep, but the later 3-repetition P14 and "
                                 "P5 runs were not repeatable, so identity "
                                 "is unproven for stacking"),
    },
    "llama.cpp-crossover": {
        "quantization": (VERDICT_SUPPORTED,
                         "same GGUF path as stock llama.cpp; a different "
                         "quant file changes output"),
        "expert_cache": (VERDICT_SUPPORTED,
                         "measured on this machine as the expert-cache-3gib "
                         "ladder level (39.1 decode tok/s, direct I/O off)"),
        "kv_cache_type": (VERDICT_SUPPORTED,
                          "same -ctk/-ctv flags as stock llama.cpp; any type "
                          "other than f16 changes output"),
        "attention_variant": (VERDICT_SUPPORTED,
                              "same -fa/--flash-attn flag as stock llama.cpp; "
                              "numerics can differ, so the identity check "
                              "decides"),
        "prefix_reuse": (VERDICT_SUPPORTED,
                         "same --cache-prompt / --cache-reuse path as stock "
                         "llama.cpp; the same prompt returns the same tokens"),
        "speculative_drafting": (VERDICT_SUPPORTED,
                                 "same --spec-type path as stock llama.cpp; "
                                 "the Dec 10 sweep on this machine swept "
                                 "ngram, MTP and DFlash2 types"),
    },
    "qwengine": {
        "quantization": (VERDICT_SUPPORTED,
                         "loads its own stock NVFP4 file with zero "
                         "conversion; NVFP4 numerics differ from the current "
                         "GGUF, so it changes output"),
        "expert_cache": (VERDICT_UNKNOWN,
                         "nothing in the repo's data says whether qwengine "
                         "has an expert cache"),
        "kv_cache_type": (VERDICT_SUPPORTED,
                          "K8V8/K8V4 KV cache options per the Dec 11 2026 "
                          "research pass; quantizing the cache changes "
                          "output; " + _NOT_MEASURED),
        "attention_variant": (VERDICT_UNKNOWN,
                              "no attention-variant option is known to Saint "
                              "for qwengine"),
        "prefix_reuse": (VERDICT_SUPPORTED,
                         "a prefix cache is listed in the research pass; "
                         + _NOT_MEASURED),
        "speculative_drafting": (VERDICT_SUPPORTED,
                                 "DFlash2 (auto) and MTP per the research "
                                 "pass; " + _NOT_MEASURED),
    },
    "basalt": {
        "quantization": (VERDICT_SUPPORTED,
                         "its own NVFP4 packs; different numerics from the "
                         "current GGUF, so it changes output"),
        "expert_cache": (VERDICT_SUPPORTED,
                         "experts in system RAM per its README (Dec 11 2026 "
                         "research pass); " + _NOT_MEASURED),
        "kv_cache_type": (VERDICT_UNKNOWN,
                          "the repo's data does not list KV cache type "
                          "options for Basalt"),
        "attention_variant": (VERDICT_UNKNOWN,
                              "no attention-variant option is known to Saint "
                              "for Basalt"),
        "prefix_reuse": (VERDICT_UNKNOWN,
                         "the repo's data does not list prefix reuse for "
                         "Basalt"),
        "speculative_drafting": (VERDICT_SUPPORTED,
                                 "DFlash2 auto-selected on Qwen4 per its "
                                 "README; Basalt 0.9.0 also combines expert "
                                 "offloading with speculative decoding on "
                                 "Mistral 5 Nano (95B), reported ~80 tok/s "
                                 "chat and ~143 tok/s structured on an RTX "
                                 "5060 Ti 16 GB, but needing ~47 GB system "
                                 "RAM for expert weights (catalog/advice-only "
                                 "for 0.9.0 Mistral 5 Nano, not live-measured "
                                 "by Saint); " + _NOT_MEASURED),
    },
    "vllm": {
        "quantization": (VERDICT_SUPPORTED,
                         "AWQ, NVFP4 and FP8 weight formats per the research "
                         "pass; a different weight format changes output"),
        "expert_cache": (VERDICT_NOT_SUPPORTED,
                         "vLLM keeps the weights on the GPU; no host-RAM "
                         "expert offload is known"),
        "kv_cache_type": (VERDICT_UNKNOWN,
                          "the repo's data does not list KV cache type "
                          "options for vLLM"),
        "attention_variant": (VERDICT_UNKNOWN,
                              "vLLM picks its own attention backend; no "
                              "user-facing variant choice is known to Saint"),
        "prefix_reuse": (VERDICT_SUPPORTED,
                         "automatic prefix caching; the same prompt returns "
                         "the same tokens"),
        "speculative_drafting": (VERDICT_SUPPORTED,
                                 "EAGLE-3, MTP, n-gram and suffix decoding "
                                 "per the research pass; " + _NOT_MEASURED),
    },
    "sglang": {
        "quantization": (VERDICT_SUPPORTED,
                         "NVFP4 and FP8 weight formats per the research "
                         "pass; a different weight format changes output"),
        "expert_cache": (VERDICT_UNKNOWN,
                         "a KTransformers hybrid integration (sglang-kt) "
                         "exists, but the specific methods are unverified"),
        "kv_cache_type": (VERDICT_UNKNOWN,
                          "the repo's data does not list KV cache type "
                          "options for SGLang"),
        "attention_variant": (VERDICT_UNKNOWN,
                              "SGLang picks its own attention backend; no "
                              "user-facing variant choice is known to Saint"),
        "prefix_reuse": (VERDICT_SUPPORTED,
                         "automatic prefix caching; the same prompt returns "
                         "the same tokens"),
        "speculative_drafting": (VERDICT_SUPPORTED,
                                 "EAGLE-3 and DFlash2 per the research pass; "
                                 + _NOT_MEASURED),
    },
}


_TURBO_STOCK = ("stock llama.cpp has no turbo3 or turbo4 cache type in the "
                "reference help text; Atomic Chat's llama.cpp fork adds them")
_BUDGET_FLAG = ("--reasoning-budget N and --logit-bias are in the reference "
                "help text; the cap changes output and stays opt-in")
_BUDGET_UNKNOWN = ("the repo's data does not say whether this engine has a "
                   "thinking-budget option")
_TURBO_UNKNOWN = ("the repo's data does not list TurboQuant KV support for "
                  "this engine")

# P17 additions: two new methods for the six adapter engines, plus the Atomic
# Chat llama.cpp fork (the one catalog engine whose method support is known).
_EXTRA_SUPPORT = {
    "llama.cpp": {
        "turboquant_kv": (VERDICT_NOT_SUPPORTED, _TURBO_STOCK),
        "thinking_budget": (VERDICT_SUPPORTED, _BUDGET_FLAG),
    },
    "llama.cpp-crossover": {
        "turboquant_kv": (VERDICT_NOT_SUPPORTED, _TURBO_STOCK),
        "thinking_budget": (VERDICT_SUPPORTED, _BUDGET_FLAG),
    },
    "qwengine": {
        "turboquant_kv": (VERDICT_UNKNOWN, _TURBO_UNKNOWN),
        "thinking_budget": (VERDICT_UNKNOWN, _BUDGET_UNKNOWN),
    },
    "basalt": {
        "turboquant_kv": (VERDICT_UNKNOWN, _TURBO_UNKNOWN),
        "thinking_budget": (VERDICT_UNKNOWN, _BUDGET_UNKNOWN),
    },
    "vllm": {
        "turboquant_kv": (VERDICT_UNKNOWN, _TURBO_UNKNOWN),
        "thinking_budget": (VERDICT_UNKNOWN, _BUDGET_UNKNOWN),
    },
    "sglang": {
        "turboquant_kv": (VERDICT_UNKNOWN, _TURBO_UNKNOWN),
        "thinking_budget": (VERDICT_UNKNOWN, _BUDGET_UNKNOWN),
    },
}
for _name, _extra in _EXTRA_SUPPORT.items():
    _SUPPORT[_name].update(_extra)

_SUPPORT["ollama"] = {
    "quantization": (VERDICT_UNKNOWN,
                     "Ollama is a wrapper around llama.cpp / mlx-lm, so the "
                     "weight path is whatever its backend does; Saint has not "
                     "measured it on this machine"),
    "expert_cache": (VERDICT_UNKNOWN,
                     "the repo's data does not list an expert cache for "
                     "Ollama"),
    "kv_cache_type": (VERDICT_UNKNOWN,
                      "the repo's data does not list KV cache type options "
                      "for Ollama"),
    "attention_variant": (VERDICT_UNKNOWN,
                          "the repo's data does not list an attention "
                          "variant option for Ollama"),
    "prefix_reuse": (VERDICT_UNKNOWN,
                     "the repo's data does not list prefix reuse for "
                     "Ollama"),
    "speculative_drafting": (VERDICT_UNKNOWN,
                             "the repo's data does not list drafting options "
                             "for Ollama"),
    "turboquant_kv": (VERDICT_UNKNOWN, _TURBO_UNKNOWN),
    "thinking_budget": (VERDICT_UNKNOWN, _BUDGET_UNKNOWN),
}
_SUPPORT["lm-studio"] = {
    "quantization": (VERDICT_UNKNOWN,
                     "LM Studio is a wrapper around llama.cpp / mlx-lm, so "
                     "the weight path is whatever its bundled backend does; "
                     "Saint has not measured it on this machine"),
    "expert_cache": (VERDICT_UNKNOWN,
                     "the repo's data does not list an expert cache for "
                     "LM Studio"),
    "kv_cache_type": (VERDICT_UNKNOWN,
                      "the repo's data does not list KV cache type options "
                      "for LM Studio"),
    "attention_variant": (VERDICT_UNKNOWN,
                          "the repo's data does not list an attention "
                          "variant option for LM Studio"),
    "prefix_reuse": (VERDICT_UNKNOWN,
                     "the repo's data does not list prefix reuse for "
                     "LM Studio"),
    "speculative_drafting": (VERDICT_UNKNOWN,
                             "the repo's data does not list drafting options "
                             "for LM Studio"),
    "turboquant_kv": (VERDICT_UNKNOWN, _TURBO_UNKNOWN),
    "thinking_budget": (VERDICT_UNKNOWN, _BUDGET_UNKNOWN),
}
_SUPPORT["mlx-lm"] = {
    "quantization": (VERDICT_UNKNOWN,
                     "mlx-lm runs MLX safetensors weights; a different quant "
                     "changes output, and Saint has not measured it here"),
    "expert_cache": (VERDICT_UNKNOWN,
                     "the repo's data does not list an expert cache for "
                     "mlx-lm"),
    "kv_cache_type": (VERDICT_UNKNOWN,
                      "the repo's data does not list KV cache type options "
                      "for mlx-lm"),
    "attention_variant": (VERDICT_UNKNOWN,
                          "the repo's data does not list an attention "
                          "variant option for mlx-lm"),
    "prefix_reuse": (VERDICT_UNKNOWN,
                     "the repo's data does not list prefix reuse for "
                     "mlx-lm"),
    "speculative_drafting": (VERDICT_UNKNOWN,
                             "mlx-lm supports a draft model; the repo's "
                             "data does not list the specific draft paths"),
    "turboquant_kv": (VERDICT_UNKNOWN, _TURBO_UNKNOWN),
    "thinking_budget": (VERDICT_UNKNOWN, _BUDGET_UNKNOWN),
}
_SUPPORT["localai"] = {
    "quantization": (VERDICT_UNKNOWN,
                     "localai serves backed-up weights through its endpoint; "
                     "Saint has not measured its weight path on this machine"),
    "expert_cache": (VERDICT_UNKNOWN,
                     "the repo's data does not list an expert cache for "
                     "localai"),
    "kv_cache_type": (VERDICT_UNKNOWN,
                      "the repo's data does not list KV cache type options "
                      "for localai"),
    "attention_variant": (VERDICT_UNKNOWN,
                          "the repo's data does not list an attention "
                          "variant option for localai"),
    "prefix_reuse": (VERDICT_UNKNOWN,
                     "the repo's data does not list prefix reuse for "
                     "localai"),
    "speculative_drafting": (VERDICT_UNKNOWN,
                             "the repo's data does not list drafting options "
                             "for localai"),
    "turboquant_kv": (VERDICT_UNKNOWN, _TURBO_UNKNOWN),
    "thinking_budget": (VERDICT_UNKNOWN, _BUDGET_UNKNOWN),
}
_SUPPORT["tgi"] = {
    "quantization": (VERDICT_UNKNOWN,
                     "tgi loads safetensors / AWQ / GPTQ weights; different "
                     "weight formats change output, and Saint has not measured "
                     "it here"),
    "expert_cache": (VERDICT_UNKNOWN,
                     "the repo's data does not list an expert cache for "
                     "tgi"),
    "kv_cache_type": (VERDICT_UNKNOWN,
                      "the repo's data does not list KV cache type options "
                      "for tgi"),
    "attention_variant": (VERDICT_UNKNOWN,
                          "the repo's data does not list an attention "
                          "variant option for tgi"),
    "prefix_reuse": (VERDICT_UNKNOWN,
                     "the repo's data does not list prefix reuse for "
                     "tgi"),
    "speculative_drafting": (VERDICT_UNKNOWN,
                             "the repo's data does not list drafting options "
                             "for tgi"),
    "turboquant_kv": (VERDICT_UNKNOWN, _TURBO_UNKNOWN),
    "thinking_budget": (VERDICT_UNKNOWN, _BUDGET_UNKNOWN),
}
_SUPPORT["atomic-llama-cpp-turboquant"] = {
    "quantization": (VERDICT_SUPPORTED,
                     "runs GGUF files like llama.cpp; a different quant file "
                     "changes output"),
    "expert_cache": (VERDICT_UNKNOWN,
                     "the repo's data does not say whether this fork has an "
                     "expert cache; " + _NOT_MEASURED),
    "kv_cache_type": (VERDICT_UNKNOWN,
                      "a llama.cpp fork, so the usual cache type flags are "
                      "likely, but Saint has not read this fork's help text"),
    "turboquant_kv": (VERDICT_SUPPORTED,
                      "turbo3 and turbo4 KV cache types per Atomic Chat's "
                      "README (up to about 4.3x smaller KV cache); output "
                      "changes; " + _NOT_MEASURED),
    "attention_variant": (VERDICT_UNKNOWN,
                          "the repo's data does not list an attention "
                          "variant option for this fork"),
    "prefix_reuse": (VERDICT_UNKNOWN,
                     "the repo's data does not list prefix reuse for this "
                     "fork"),
    "speculative_drafting": (VERDICT_UNKNOWN,
                             "the repo's data does not list drafting options "
                             "for this fork"),
    "thinking_budget": (VERDICT_UNKNOWN, _BUDGET_UNKNOWN),
}


TREE_DRAFT_LONG_CONTEXT_NOTE = hints.TREE_DRAFT_LONG_CONTEXT_NOTE

_SUPPORT["ult"] = {
    "quantization": (VERDICT_UNKNOWN,
                     "Ult v0.2 weight formats are not verified by Saint; "
                     "catalog/advice-only row"),
    "expert_cache": (VERDICT_UNKNOWN,
                     "the catalog/advice-only notes do not list an expert "
                     "cache for Ult v0.2"),
    "kv_cache_type": (VERDICT_UNKNOWN,
                      "KV cache type options for Ult v0.2 are not verified "
                      "by Saint"),
    "turboquant_kv": (VERDICT_UNKNOWN, _TURBO_UNKNOWN),
    "attention_variant": (VERDICT_UNKNOWN,
                          "no attention-variant option is verified by Saint "
                          "for Ult v0.2"),
    "prefix_reuse": (VERDICT_UNKNOWN,
                     "prefix reuse options for Ult v0.2 are not verified "
                     "by Saint"),
    "speculative_drafting": (VERDICT_SUPPORTED,
                             "Ult v0.2 reports fast speculative decoding on "
                             "small models; catalog/advice-only, Windows-first "
                             "C++ server, not live-benchmarked on Linux by "
                             "Saint; " + _NOT_MEASURED),
    "thinking_budget": (VERDICT_UNKNOWN, _BUDGET_UNKNOWN),
}

_SUPPORT["qwengine-2"] = {
    "quantization": (VERDICT_UNKNOWN,
                     "Qwengine 2.3 weight pack format list is not re-verified "
                     "by Saint; catalog/advice-only row"),
    "expert_cache": (VERDICT_UNKNOWN,
                     "the Qwengine 2.3 notes list host-RAM KV spill, not a "
                     "host-RAM expert cache"),
    "kv_cache_type": (VERDICT_UNKNOWN,
                      "Qwengine 2.3 adds opt-in --idx-keys fp8/fp4 indexer "
                      "block keys; full KV cache type support is not "
                      "verified by Saint"),
    "turboquant_kv": (VERDICT_UNKNOWN, _TURBO_UNKNOWN),
    "attention_variant": (VERDICT_UNKNOWN,
                          "no attention-variant option is verified by Saint "
                          "for Qwengine 2.3"),
    "prefix_reuse": (VERDICT_UNKNOWN,
                     "Qwengine 2.3 lists a suffix cache and 2.2 prefix cache "
                     "reuse fixes; suffix-cache hit rate (~40% reported on "
                     "repeated code) is catalog/advice-only"),
    "speculative_drafting": (VERDICT_SUPPORTED,
                             "DFlash2 plus suffix cache per Qwengine 2.3 "
                             "project notes; NVIDIA-only, high-VRAM "
                             "(3090/4090/5090), not directly comparable to "
                             "16 GB cards; catalog/advice-only, not "
                             "live-benchmarked on Linux by Saint; "
                             + _NOT_MEASURED),
    "thinking_budget": (VERDICT_UNKNOWN, _BUDGET_UNKNOWN),
}


def engines():
    """The engines the stacker knows, in registry order."""
    return tuple(_SUPPORT)


def method(method_id):
    """The method entry for method_id, or ValueError for an unknown id."""
    try:
        return dict(_BY_ID[method_id])
    except KeyError:
        raise ValueError("unknown method %r (known: %s)"
                         % (method_id, ", ".join(m["id"] for m in METHODS)))


def methods():
    """The method catalog, as copies, in canonical stacking order."""
    return [dict(_BY_ID[mid]) for mid in ORDER]


def applicability(engine, method_id):
    """{"engine", "method", "verdict", "reason"} for one pair.

    An unknown engine fails safe to "unknown" for every method instead of
    guessing; an unknown method id is a caller error (ValueError).
    """
    method(method_id)  # validate the method id first
    per = _SUPPORT.get(engine)
    if per is None:
        return {"engine": engine, "method": method_id,
                "verdict": VERDICT_UNKNOWN,
                "reason": ("engine %r is not in Saint's adapter registry, so "
                           "support is unknown rather than guessed" % engine)}
    verdict, reason = per[method_id]
    return {"engine": engine, "method": method_id, "verdict": verdict,
            "reason": reason}


def applicability_matrix(engine):
    """Every method's applicability for one engine, in canonical order."""
    return [applicability(engine, mid) for mid in ORDER]


def _check_factor(factor, where):
    from saint_observer import speed_ladder
    return speed_ladder._check_factor(factor, where)


def _factor_entry(engine, mid, fac):
    """One applied method's factor with its verified/estimated label."""
    out = applicability(engine, mid)
    out["changes_output"] = _BY_ID[mid]["changes_output"]
    fd = fac.get("factor_decode")
    fp = fac.get("factor_prompt")
    out["factor_decode"] = _check_factor(fd, "method %s factor_decode" % mid) \
        if fd is not None else None
    out["factor_prompt"] = _check_factor(fp, "method %s factor_prompt" % mid) \
        if fp is not None else None
    run_id = fac.get("run_id")
    if run_id:
        out["label"] = LABEL_VERIFIED
        out["basis"] = ("measured by Saint on this machine, run %s" % run_id)
        out["run_id"] = str(run_id)
    else:
        out["label"] = LABEL_ESTIMATED
        out["basis"] = fac.get("basis") or "cost model"
        out["run_id"] = None
    return out


def _find_conflicts(engine, ids):
    """Pairs of methods that share a lane and so cannot stack."""
    out = []
    listed = list(ids)
    for i in range(len(listed)):
        for j in range(i + 1, len(listed)):
            a, b = _BY_ID[listed[i]], _BY_ID[listed[j]]
            shared = sorted(set(a["lanes"]) & set(b["lanes"]))
            if shared:
                out.append({"methods": (a["id"], b["id"]),
                            "lane": shared[0],
                            "reason": ("both change the %s, so Saint refuses "
                                       "to stack them on %s"
                                       % (shared[0], engine))})
    return out


def stack(engine, method_ids, factors=None, base=None,
          combo_measurement=None):
    """Compose stackable upgrade methods on one engine.

    engine: an engine adapter name (engines.SPECS); an unknown engine fails
      safe: nothing is applied, every method is listed with verdict
      "unknown".
    method_ids: the methods to stack (method ids from METHODS).
    factors: {method_id: {"factor_decode": (low, mid, high),
      "factor_prompt": (low, mid, high) or None, "run_id": str or None,
      "basis": str}}. A factor with a run id was measured by Saint on this
      machine and is labeled "verified"; without a run id it is "estimated"
      with its basis. A method with no factor joins the applied list but
      contributes nothing to the combined number.
    base: None or {"prompt_tps", "decode_tps"} (numbers or speed_ladder
      estimate dicts) the factors scale; without it the combined row holds
      factors only.
    combo_measurement: None or {"run_id": str}: Saint measured this exact
      combination on this machine, so the combined row is "verified".
      Without it the combined row stays "estimated" even when every factor
      is verified, because the interaction is unmeasured.

    Returns {"engine", "ok", "applied", "skipped", "conflicts",
    "changes_output", "combined"}. On a conflict ok is False and combined is
    None: Saint reports the conflict instead of inventing a number.
    """
    from saint_observer import speed_ladder

    for mid in method_ids:
        method(mid)  # validate ids first
    factors = factors or {}
    for mid in factors:
        method(mid)

    if engine not in _SUPPORT:
        return {"engine": engine, "ok": False,
                "applied": [],
                "skipped": [applicability(engine, mid) for mid in ORDER
                            if not method_ids or mid in method_ids],
                "conflicts": [],
                "changes_output": False,
                "combined": None,
                "reason": ("engine %r is not in Saint's adapter registry, so "
                           "every method's applicability is unknown rather "
                           "than guessed" % engine)}

    ordered = [mid for mid in ORDER if mid in method_ids]
    applied, skipped = [], []
    for mid in ordered:
        ap = applicability(engine, mid)
        if ap["verdict"] == VERDICT_SUPPORTED:
            entry = _factor_entry(engine, mid, factors.get(mid) or {})
            applied.append(entry)
        else:
            skipped.append(ap)

    # only methods that actually apply can conflict; a skipped method never
    # blocks the stack
    conflicts = _find_conflicts(engine, [a["method"] for a in applied])
    changes_output = any(_BY_ID[mid]["changes_output"] for mid in ordered)

    combined = None
    if conflicts:
        ok = False
    else:
        ok = True
        with_factors = [a for a in applied if a["factor_decode"] is not None
                        or a["factor_prompt"] is not None]
        if with_factors:
            fd = (1.0, 1.0, 1.0)
            fp = (1.0, 1.0, 1.0)
            for a in with_factors:
                if a["factor_decode"] is not None:
                    fd = tuple(x * y for x, y in zip(fd, a["factor_decode"]))
                if a["factor_prompt"] is not None:
                    fp = tuple(x * y for x, y in zip(fp, a["factor_prompt"]))
            combined = {"factor_decode": fd, "factor_prompt": fp,
                        "methods": [a["method"] for a in with_factors]}
            if combo_measurement and combo_measurement.get("run_id"):
                combined["label"] = LABEL_VERIFIED
                combined["basis"] = ("measured by Saint on this machine as "
                                     "this exact combination, run %s"
                                     % combo_measurement["run_id"])
                combined["run_id"] = str(combo_measurement["run_id"])
            else:
                combined["label"] = LABEL_ESTIMATED
                combined["basis"] = "cost model"
                combined["run_id"] = None
                combined["note"] = ("factors multiplied; the interaction "
                                    "between methods is unmeasured, so the "
                                    "combination stays an estimate even "
                                    "when every factor is verified")
            if base is not None:
                bp = speed_ladder.as_estimate(base["prompt_tps"],
                                              "base.prompt_tps")
                bd = speed_ladder.as_estimate(base["decode_tps"],
                                              "base.decode_tps")
                combined["prompt_tps"] = speed_ladder.estimate(
                    bp["value"] * fp[1], bp["low"] * fp[0], bp["high"] * fp[2])
                combined["decode_tps"] = speed_ladder.estimate(
                    bd["value"] * fd[1], bd["low"] * fd[0], bd["high"] * fd[2])

    policy_notes = []
    if "speculative_drafting" in ORDER and any(
            a["method"] == "speculative_drafting" for a in applied):
        policy_notes.append(TREE_DRAFT_LONG_CONTEXT_NOTE + " (advice only, "
                            "not a live measurement on this machine)")
    return {"engine": engine, "ok": ok, "applied": applied,
            "skipped": skipped, "conflicts": conflicts,
            "changes_output": changes_output, "combined": combined,
            "policy_notes": policy_notes}


def stackable_combinations(engine):
    """Which supported methods can stack on one engine, as advice data.

    Walks the supported methods in canonical order and keeps each one that
    shares no lane with a method already kept; a method left out names the
    kept method it clashes with. "neutral_stack" holds only the methods not
    flagged as changes output; on llama.cpp speculative_drafting output
    identity is unproven after the Dec 10 one-repetition ngram-mod result
    did not repeat. No speed numbers here: factors come from stack().
    """
    supported = [mid for mid in ORDER
                 if applicability(engine, mid)["verdict"] == VERDICT_SUPPORTED]
    kept, left_out = [], []
    for mid in supported:
        clash = next((k for k in kept
                      if set(_BY_ID[k]["lanes"]) & set(_BY_ID[mid]["lanes"])),
                     None)
        if clash is None:
            kept.append(mid)
        else:
            left_out.append({"method": mid, "clashes_with": clash})
    neutral = [mid for mid in kept if not _BY_ID[mid]["changes_output"]]
    return {"engine": engine, "supported": supported, "full_stack": kept,
            "neutral_stack": neutral, "left_out": left_out,
            "full_stack_changes_output": any(_BY_ID[mid]["changes_output"]
                                             for mid in kept)}


def combinations_text(combos):
    """One short block per engine for the recommender text (ASCII only)."""
    lines = []
    for c in combos:
        lines.append("  %s:" % c["engine"])
        if not c["supported"]:
            lines.append("    no supported stackable method is known")
            continue
        lines.append("    output-neutral stack: %s"
                     % (", ".join(c["neutral_stack"]) or "none"))
        if "speculative_drafting" in c["neutral_stack"] and \
                "unproven" in applicability(c["engine"], "speculative_drafting")["reason"]:
            lines.append("    note: speculative_drafting output identity is "
                         "unproven on %s: the Dec 10 one-repetition ngram-mod "
                         "result did not repeat in the later 3-repetition P14 "
                         "and P5 runs, so this stack is not established as "
                         "lossless" % c["engine"])
        lines.append("    full stack%s: %s"
                     % (" (changes output, opt-in)"
                        if c["full_stack_changes_output"] else "",
                        ", ".join(c["full_stack"])))
        if "speculative_drafting" in c["supported"]:
            lines.append("    policy note: %s" % TREE_DRAFT_LONG_CONTEXT_NOTE)
        for lo in c["left_out"]:
            lines.append("    left out: %s (shares a lane with %s)"
                         % (lo["method"], lo["clashes_with"]))
    return lines


def render_text(result):
    """A stack result as plain text (ASCII only)."""
    lines = ["upgrade stack for %s (%s)"
             % (result["engine"],
                "ok" if result["ok"] else "not stackable as requested")]
    if result.get("reason"):
        lines.append("  " + result["reason"])
    for a in result["applied"]:
        fac = a["factor_decode"]
        fac_s = ("decode x%.3f (%.3f-%.3f)" % (fac[1], fac[0], fac[2])
                 if fac is not None else "no speed factor supplied")
        lines.append("  %s: %s [%s: %s] (%s)%s"
                     % (a["method"], a["verdict"], a["label"], a["basis"],
                        fac_s,
                        ", changes output" if a["changes_output"] else ""))
        lines.append("    reason: " + a["reason"])
    for s in result["skipped"]:
        lines.append("  %s: %s (%s)" % (s["method"], s["verdict"],
                                        s["reason"]))
    for c in result["conflicts"]:
        lines.append("  conflict: %s and %s: %s"
                     % (c["methods"][0], c["methods"][1], c["reason"]))
    comb = result.get("combined")
    if comb is not None:
        line = "  combined [%s: %s]: decode x%.3f (%.3f-%.3f)" % (
            comb["label"], comb["basis"],
            comb["factor_decode"][1], comb["factor_decode"][0],
            comb["factor_decode"][2])
        if comb.get("decode_tps") is not None:
            line += " -> %.1f decode tok/s" % comb["decode_tps"]["value"]
        lines.append(line)
        if comb.get("note"):
            lines.append("    " + comb["note"])
    lines.append("  stack changes output: %s"
                 % ("yes" if result["changes_output"] else "no"))
    if any(a["method"] == "speculative_drafting" and
           "unproven" in a["reason"] for a in result["applied"]):
        lines.append("  output identity: unproven for speculative_drafting "
                     "(the Dec 10 one-repetition ngram-mod result did not "
                     "repeat in the later 3-repetition P14 and P5 runs); "
                     "run the identity check before relying on the stack")
    for note in result.get("policy_notes", ()):
        lines.append("  policy note: " + note)
    return "\n".join(lines)
