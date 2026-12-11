"""Advice-only speed hints (update 2, P14).

Two small hints, both text and data only; nothing here changes a setting,
and every change needs your explicit approval each time:

  ngram_ram_residency_hint   when n-gram drafting is in use, advise keeping
                             the n-gram table resident in RAM rather than
                             memory-mapped. Labeled as an observed
                             single-run community result, not a guarantee.
  prefix_reuse_hint          for agent loops with repeated long shared
                             prefixes, advise enabling prompt-prefix
                             caching. Output-neutral: the same prompt
                             returns the same tokens.
"""

ADVICE_ONLY = ("advice only: no setting is changed; every change needs "
               "your explicit approval each time")

NGRAM_RAM_LABEL = "observed single-run community result, not a guarantee"

PREFIX_LABEL = "output-neutral"


def ngram_ram_residency_hint(spec_type=None, config=None):
    """The Qwen4 n-gram RAM residency hint.

    spec_type: the drafting spec type in use (for example "ngram-mod" from
    a sweep config or ladder row), or pass config={"spec_type": ...}. The
    hint applies only when an n-gram spec type is in use; otherwise it
    returns applies=False with the reason.
    """
    st = spec_type
    if st is None and isinstance(config, dict):
        st = config.get("spec_type")
    if not (isinstance(st, str) and "ngram" in st):
        return {"applies": False, "advice": ADVICE_ONLY,
                "reason": ("no n-gram spec type in use (got %r), so the "
                           "n-gram RAM residency hint does not apply"
                           % (st,))}
    return {
        "applies": True,
        "spec_type": st,
        "label": NGRAM_RAM_LABEL,
        "advice": ADVICE_ONLY,
        "hint": ("keep the n-gram table resident in RAM rather than "
                 "memory-mapped while n-gram drafting is in use"),
        "reason": ("an observed single-run community result on Qwen4 found "
                   "the memory-mapped n-gram table slower than keeping it "
                   "resident in RAM; that is one run on one machine, so "
                   "this is a hint, not a guarantee; if you try it, keep it "
                   "only when the A/B speed check confirms it and the "
                   "identity check passes"),
    }


def prefix_reuse_hint(agent_loop=False, shared_prefix_tokens=0,
                      min_prefix_tokens=512):
    """The prefix / conversation-state reuse hint for agent loops.

    agent_loop: the workload is an agent loop (many requests re-sending one
    long shared prefix: system prompt, tool results, conversation state).
    shared_prefix_tokens: length of the shared prefix the requests carry
    (the caller measures or estimates it; a rough count is fine). The hint
    applies when an agent loop repeats a prefix of at least
    min_prefix_tokens.
    """
    if isinstance(shared_prefix_tokens, bool) or \
            not isinstance(shared_prefix_tokens, (int, float)) or \
            shared_prefix_tokens < 0:
        raise ValueError("shared_prefix_tokens must be a non-negative "
                         "number, got %r" % (shared_prefix_tokens,))
    if not agent_loop:
        return {"applies": False, "advice": ADVICE_ONLY,
                "reason": ("not an agent loop workload, so the prefix reuse "
                           "hint does not apply")}
    if shared_prefix_tokens < min_prefix_tokens:
        return {"applies": False, "advice": ADVICE_ONLY,
                "reason": ("the shared prefix is %d tokens (< %d), too "
                           "short for prefix caching to pay"
                           % (shared_prefix_tokens, min_prefix_tokens))}
    return {
        "applies": True,
        "label": PREFIX_LABEL,
        "advice": ADVICE_ONLY,
        "shared_prefix_tokens": shared_prefix_tokens,
        "hint": ("enable prompt-prefix caching so the repeated long shared "
                 "prefix is prefilled once and reused instead of "
                 "re-processed on every request"),
        "how": ("llama.cpp: --cache-prompt (on by default) and "
                "--cache-reuse N for shifted reuse; vLLM and SGLang: "
                "automatic prefix caching; Saint changes nothing itself"),
        "reason": ("an agent loop re-sends a %d-token shared prefix every "
                   "request; prefix caching skips re-prefilling it and "
                   "returns the same tokens for the same prompt, so it is "
                   "output-neutral"
                   % shared_prefix_tokens),
    }
