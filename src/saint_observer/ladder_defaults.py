"""Laplace-specific default speed ladder inputs (RTX 5060 Ti 16 GB, Qwen4-35B-A3B Q4_K_M, -ngl 99 --n-cpu-moe 22 -fa on, Dec 10 2026).

Returns current setup and upgrade rows for build_ladder(). Only the current row and the VRAM expert cache row carry absolute numbers measured on this machine; the factor-based rows are cost-model estimates scaled from ratios measured on this machine in the Dec 10 spec sweep.

The default spec candidate is ngram-mod. Its token identity held only in the
Dec 10 one-repetition sweep; the later 3-repetition runs (P14 and P5) did not
repeat it, so the level stays the default estimate row but its identity is
unproven and it is excluded from the lossless Update 2 bar.
"""

DEFAULT_SPEC = "ngram-mod"

# Measured baseline: stock llama.cpp b12977
_BASELINE_DECODE = 33.7
_BASELINE_PROMPT = 331.0


def laplace_current():
    """The current measured setup row for build_ladder()."""
    return {
        "description": "stock llama.cpp b12977",
        "prompt_tps": _BASELINE_PROMPT,
        "decode_tps": _BASELINE_DECODE,
        "basis": "measured on this machine",
    }


def laplace_upgrades():
    """Upgrade rows for build_ladder(), each in the format _upgrade_row accepts.

    RTX 5060 Ti 16 GB, Qwen4-35B-A3B Q4_K_M, -ngl 99 --n-cpu-moe 22 -fa on,
    Dec 10 2026. Ratios come from the Dec 10 spec sweep run on this machine.
    """
    # ngram-mod: separate sweep, no drafting 29.4/258.9, ngram-mod 35.8/388.6.
    # Drafting speeds decode only, so no prompt factor: the prompt estimate
    # stays the current row's.
    ngram_decode_factor = 35.8 / 29.4

    # ngram-mod + MTP stack measured in the same sweep (decode only)
    stack_decode_factor = 36.3 / 29.4

    upgrades = [
        {
            "id": "ngram-mod",
            "title": "ngram-mod drafting",
            "factor_decode": (ngram_decode_factor, ngram_decode_factor, ngram_decode_factor),
            "basis": "cost model",
            "restart": True,
            "changes_output": False,
            "output_identity": "unproven",
            "note": "Saint's DEFAULT spec candidate; token identity held only in the Dec 10 one-repetition sweep (6/6 prompts) and not repeatable in the later 3-repetition P14 and P5 runs (repetitions 1 and 2 diverged on 5 of 6 prompts), so identity is unproven and this level is excluded from the lossless Update 2 bar; ratio measured on this machine in the Dec 10 spec sweep, applied to the current row",
        },
        {
            "id": "expert-cache-3gib",
            "title": "VRAM expert cache 3 GiB, direct I/O off",
            "prompt_tps": 481.9,
            "decode_tps": 39.1,
            "basis": "measured on this machine",
            # These numbers were measured on the llama.cpp-crossover build, so
            # the recommender's crossover engine row reuses them (labeled
            # measured) instead of showing "no estimate possible".
            "engine": "llama.cpp-crossover",
            "needs_vram_bytes": 3072 * (1 << 20),
            "restart": True,
            "changes_output": False,
            "note": "crossover build (--moe-cache-mib 3072 --moe-cache-cpu-share 0)",
        },
        {
            "id": "mtp-drafting",
            "title": "greedy MTP drafting",
            "factor_decode": (38.2 / 29.4, 38.2 / 29.4, 38.2 / 29.4),
            "basis": "cost model",
            "restart": True,
            "changes_output": True,
            "stackable": False,
            "note": "changes output on this build (1 of 6 prompts identical); ratio measured on this machine in the Dec 10 spec sweep, applied to the current row",
        },
        {
            "id": "dflash2-drafting",
            "title": "greedy DFlash2 drafting",
            "factor_decode": (29.3 / 29.4, 29.3 / 29.4, 29.3 / 29.4),
            "basis": "cost model",
            "restart": True,
            "stackable": False,  # measured stack with ngram-mod was slower (26.1 vs 29.4 tok/s)
            "changes_output": True,
            "note": "changes output on this build (1 of 6 prompts identical); ratio measured on this machine in the Dec 10 spec sweep, applied to the current row",
        },
        {
            "id": "ngram-mod-mtp-stack",
            "title": "ngram-mod + greedy MTP (measured stack)",
            "factor_decode": (stack_decode_factor, stack_decode_factor, stack_decode_factor),
            "basis": "cost model",
            "restart": True,
            "changes_output": True,
            "stackable": False,
            "note": "changes output (1 of 6 prompts identical); ratio measured on this machine in the Dec 10 spec sweep, applied to the current row",
        },
    ]
    return upgrades
