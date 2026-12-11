"""Prompt cache reuse advice (build step 16).

Pure analysis on a list of recent request prompts from one workload, passed
in by the caller. Nothing here sends a request, restarts a server, or reads
the machine. The advice maps to three existing pieces of llama-server:

  cache_prompt      per-request JSON field (knobs.py); the server side is
                    --cache-prompt, on by default in both ref builds.
  n_cache_reuse     per-request JSON field (knobs.py); the server side is
                    --cache-reuse N, "min chunk size to attempt reusing from
                    the cache via KV shifting".
  --slot-save-path PATH   restart flag; saves slot KV to disk so a prompt
                    survives a server restart.

All three strings were checked against bench/kimi-prompts/ref/ (the two ref
help files are byte-identical, so none of them is single-build).

Everything here is labeled "output-neutral": cache reuse returns the same
tokens for the same prompt. Saint only builds the candidate and the numbers;
the restart manager applies behind approval.
"""

from statistics import median

LABEL = "output-neutral"

DEFAULT_CHUNK_SIZE = 256
SHARED_PREFIX_THRESHOLD = 0.3
SYSTEM_PREFIX_MIN_TOKENS = 512

MEASUREMENT_PLAN = (
    "measure prompt t/s and time-to-first-token on repeated-prefix workloads, "
    "before and after, on the same prompts, and keep the change only when both "
    "improve and the identity check passes")


def as_tokens(prompt):
    """A prompt as a token list. Token lists pass through; strings are split
    on whitespace as a rough proxy (the caller with a real tokenizer should
    pass token lists for exact numbers)."""
    if isinstance(prompt, str):
        return prompt.split()
    try:
        return list(prompt)
    except TypeError:
        raise ValueError("prompt must be a string or a token list, got %r"
                         % (prompt,))


def common_prefix_len(a, b):
    """Length of the longest common prefix of two token lists."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def shared_prefix_fraction(a, b):
    """Longest common prefix over the longer prompt's length; 0.0 when both
    are empty."""
    if not a and not b:
        return 0.0
    denom = max(len(a), len(b))
    return common_prefix_len(a, b) / float(denom)


def best_chunk_match(a, b, chunk_size):
    """Detect a shifted edit between two token lists: a chunk of chunk_size
    tokens from b that appears verbatim in a at a different offset (an
    insertion or deletion shifted the tail, so a plain prefix match misses
    it). Returns (offset_in_a, offset_in_b) of the best shifted match, or
    None. Exact identity is not a shift and returns None."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1, got %r" % (chunk_size,))
    if len(a) < chunk_size or len(b) < chunk_size:
        return None
    index = {}
    for i in range(0, len(a) - chunk_size + 1):
        index.setdefault(tuple(a[i:i + chunk_size]), i)
    best = None
    for j in range(0, len(b) - chunk_size + 1):
        i = index.get(tuple(b[j:j + chunk_size]))
        if i is not None and i != j:
            if best is None or j < best[1]:
                best = (i, j)
    return best


def analyze(prompts, chunk_size=DEFAULT_CHUNK_SIZE,
            shared_prefix_threshold=SHARED_PREFIX_THRESHOLD,
            system_prefix_min_tokens=SYSTEM_PREFIX_MIN_TOKENS,
            restarts_seen=0):
    """Advise on prompt cache reuse for one workload.

    prompts: recent request prompts in arrival order (strings or token
    lists). restarts_seen: how many server restarts this workload has lived
    through (the caller counts; --slot-save-path only pays off across
    restarts).

    Returns a dict with the measured numbers, a plain reason, one entry per
    knob, and the measurement plan. Every knob entry carries the
    "output-neutral" label.
    """
    toks = [as_tokens(p) for p in prompts]
    n = len(toks)

    pairs = []
    shifted = False
    saved = 0
    for i in range(1, n):
        a, b = toks[i - 1], toks[i]
        pairs.append(shared_prefix_fraction(a, b))
        saved += common_prefix_len(a, b)
        if best_chunk_match(a, b, chunk_size) is not None:
            shifted = True
    med = median(pairs) if pairs else 0.0

    # A system prompt shared by every request: the prefix common to all.
    all_prefix = 0
    if n:
        all_prefix = len(toks[0])
        for t in toks[1:]:
            all_prefix = common_prefix_len(toks[0][:all_prefix], t)

    cache_prompt_on = med >= shared_prefix_threshold
    reuse_on = shifted and n >= 2
    slot_save = (all_prefix >= system_prefix_min_tokens and restarts_seen >= 1)

    reasons = []
    if cache_prompt_on:
        reasons.append(
            "median shared prefix between consecutive requests is %.2f (>= %.2f), "
            "so cache_prompt reuse should pay" % (med, shared_prefix_threshold))
    else:
        reasons.append(
            "median shared prefix between consecutive requests is %.2f (< %.2f), "
            "so prompt caching has little to reuse" % (med, shared_prefix_threshold))
    if reuse_on:
        reasons.append(
            "a shifted edit was found (a %d-token chunk matches at a different "
            "offset), so n_cache_reuse=%d lets the server shift-reuse it"
            % (chunk_size, chunk_size))
    if slot_save:
        reasons.append(
            "all requests share a %d-token prefix and the server has restarted "
            "%d time(s), so --slot-save-path would carry it across restarts"
            % (all_prefix, restarts_seen))

    return {
        "label": LABEL,
        "n_requests": n,
        "pair_fractions": pairs,
        "median_shared_prefix": med,
        "expected_prefill_saved_tokens": saved,
        "shared_prefix_all_requests": all_prefix,
        "shifted_edit_detected": shifted,
        "cache_prompt": {
            "recommended": cache_prompt_on,
            "kind": "per-request field",
            "field": "cache_prompt",
            "label": LABEL,
        },
        "n_cache_reuse": {
            "recommended": reuse_on,
            "kind": "per-request field",
            "field": "n_cache_reuse",
            "value": chunk_size if reuse_on else None,
            "label": LABEL,
        },
        "slot_save_path": {
            "recommended": slot_save,
            "kind": "restart flag",
            "argv": ["--slot-save-path", "SLOT_DIR"] if slot_save else [],
            "label": LABEL,
            "note": ("only for a repeated identical long system prompt across "
                     "restarts; SLOT_DIR is a placeholder the restart manager "
                     "fills with a fresh uniquely named directory"),
        },
        "reason": "; ".join(reasons),
        "measurement_plan": MEASUREMENT_PLAN,
    }
