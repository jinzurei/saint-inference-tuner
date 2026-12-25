"""Time to a finished answer (P31-4): the number people actually feel.

Jin's words: "Saint should measure time to a finished answer, not just
tok/s. That's the number people actually feel." A reasoning model can be
fast in tok/s and still feel slow because it spends most of the clock
thinking. This module turns one completion response (plus its timings)
into one record: prefill seconds, thinking tokens, answer tokens, decode
seconds and the total wall seconds, and takes the median over seeds and
reps. It reads llama.cpp /completion responses and OpenAI-style
/v1/completions and /v1/chat/completions responses (Basalt and others),
and degrades to "thinking unknown" when the thinking part cannot be
separated from the answer.

Pure functions, standard library only. Nothing here sends a request or
changes anything.
"""
import math
import re

THINKING_UNKNOWN = "thinking unknown"

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)

# Rough chars-per-token fallback when a response carries no token count
# for its thinking part; always labeled estimated.
CHARS_PER_TOKEN = 4.0


def split_thinking(text):
    """Split generated text into (thinking_text, answer_text).

    The thinking part is whatever sits inside <think>...</think> blocks;
    everything else is the answer. Without a block both come back empty
    and None respectively so the caller can say thinking unknown."""
    if not text:
        return "", None
    parts = _THINK_RE.findall(text)
    answer = _THINK_RE.sub("", text).strip()
    if not parts:
        return "", None
    return "\n".join(p.strip() for p in parts), answer


def _est_tokens(text):
    """Estimated token count from text length, labeled estimated."""
    if not text:
        return 0
    return int(math.ceil(len(text) / CHARS_PER_TOKEN))


def _ms_to_s(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or value < 0:
        return None
    return float(value) / 1000.0


def _int_or_none(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or value < 0:
        return None
    return int(value)


def from_llamacpp_completion(resp, wall_s=None):
    """One record from a llama.cpp /completion response dict.

    Uses the timings block (prompt_ms, predicted_ms, predicted_n) and
    the content (thinking inside <think> tags or a reasoning_content
    field). wall_s is the caller-measured wall clock; without it the
    total is prefill plus decode. Thinking tokens are exact only when
    the server reports them; otherwise they are estimated from text
    length and labeled, or "thinking unknown" when nothing is
    separable."""
    if not isinstance(resp, dict):
        raise ValueError("response must be a dict, got %r" % (resp,))
    timings = resp.get("timings") or {}
    prefill_s = _ms_to_s(timings.get("prompt_ms"))
    decode_s = _ms_to_s(timings.get("predicted_ms"))
    predicted_n = _int_or_none(timings.get("predicted_n"))
    reasoning = resp.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning.strip():
        thinking_text = reasoning
        answer_text = resp.get("content")
        thinking_known = True
    else:
        thinking_text, answer_text = split_thinking(resp.get("content"))
        thinking_known = answer_text is not None
    return _record(prefill_s, decode_s, predicted_n, thinking_text,
                   answer_text if thinking_known else None,
                   thinking_known, wall_s)


def from_openai_response(resp, wall_s=None):
    """One record from an OpenAI-style /v1/completions or
    /v1/chat/completions response dict (Basalt and others).

    The chat shape carries message.content and, for reasoning models,
    message.reasoning_content; OpenAI's usage may carry
    completion_tokens_details.reasoning_tokens (exact). Timings are
    often absent: then prefill and decode stay None and the total is the
    caller-measured wall clock only."""
    if not isinstance(resp, dict):
        raise ValueError("response must a dict, got %r" % (resp,))
    choices = resp.get("choices") or []
    choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    message = choice.get("message") if isinstance(choice.get("message"),
                                                  dict) else None
    if message is not None:
        content = message.get("content")
        reasoning = message.get("reasoning_content")
    else:
        content = choice.get("text")
        reasoning = choice.get("reasoning_content")
    usage = resp.get("usage") or {}
    predicted_n = _int_or_none(usage.get("completion_tokens"))
    exact_reasoning = None
    details = usage.get("completion_tokens_details")
    if isinstance(details, dict):
        exact_reasoning = _int_or_none(details.get("reasoning_tokens"))
    if isinstance(reasoning, str) and reasoning.strip():
        thinking_text = reasoning
        thinking_known = True
    else:
        thinking_text, answer_text = split_thinking(content)
        thinking_known = answer_text is not None
    timings = resp.get("timings") or {}
    prefill_s = _ms_to_s(timings.get("prompt_ms"))
    decode_s = _ms_to_s(timings.get("predicted_ms"))
    rec = _record(prefill_s, decode_s, predicted_n, thinking_text,
                  content if thinking_known else None, thinking_known,
                  wall_s)
    if exact_reasoning is not None:
        rec["thinking_tokens"] = exact_reasoning
        rec["thinking_basis"] = "exact (server reported)"
        if predicted_n is not None:
            rec["answer_tokens"] = max(0, predicted_n - exact_reasoning)
    return rec


def _record(prefill_s, decode_s, predicted_n, thinking_text,
            answer_text, thinking_known, wall_s):
    thinking_tokens = _est_tokens(thinking_text) if thinking_known else None
    thinking_basis = None
    if thinking_known:
        thinking_basis = "estimated from the thinking text length"
    answer_tokens = None
    if predicted_n is not None and thinking_tokens is not None:
        answer_tokens = max(0, predicted_n - thinking_tokens)
    total_s = wall_s
    if total_s is None and prefill_s is not None and decode_s is not None:
        total_s = prefill_s + decode_s
    tps = None
    if decode_s and predicted_n:
        tps = predicted_n / decode_s
    thinking_share = None
    if total_s and decode_s and thinking_known:
        # the thinking share of the decode time, best effort
        if predicted_n and thinking_tokens is not None:
            thinking_share = min(1.0, thinking_tokens / float(predicted_n))
    return {
        "prefill_s": prefill_s,
        "decode_s": decode_s,
        "total_s": (round(total_s, 3)
                    if isinstance(total_s, (int, float)) else None),
        "thinking_tokens": thinking_tokens,
        "thinking_basis": thinking_basis,
        "answer_tokens": answer_tokens,
        "thinking_known": bool(thinking_known),
        "thinking_share": thinking_share,
        "decode_tps": (round(tps, 2) if tps else None),
        "generated_tokens": predicted_n,
    }


def median_records(records):
    """The median record over seeds and reps (median of each field)."""
    records = [r for r in records if isinstance(r, dict)]
    if not records:
        raise ValueError("need at least one record")

    def med(key):
        vals = sorted(r[key] for r in records
                      if isinstance(r.get(key), (int, float))
                      and not isinstance(r.get(key), bool))
        if not vals:
            return None
        mid = len(vals) // 2
        if len(vals) % 2:
            return vals[mid]
        return (vals[mid - 1] + vals[mid]) / 2.0

    out = {"n": len(records)}
    for key in ("prefill_s", "decode_s", "total_s", "thinking_tokens",
                "answer_tokens", "thinking_share", "decode_tps",
                "generated_tokens"):
        out[key] = med(key)
    out["thinking_known"] = any(r.get("thinking_known") for r in records)
    bases = set(r.get("thinking_basis") for r in records
                if r.get("thinking_basis"))
    out["thinking_basis"] = "; ".join(sorted(bases)) or None
    return out


def format_record(rec):
    """The record as one plain line: 'time to a finished answer: 1.8 s
    (prefill 0.4 s, thinking 240 tokens, answer 120 tokens)'."""
    if not isinstance(rec, dict) or rec.get("total_s") is None:
        if isinstance(rec, dict) and rec.get("thinking_known") is False:
            return "time to a finished answer: not measured (thinking unknown)"
        return "time to a finished answer: not measured"

    def sec(x):
        return "unknown" if x is None else ("%.2f s" % x)

    parts = ["prefill %s" % sec(rec.get("prefill_s"))]
    if rec.get("thinking_known"):
        parts.append("thinking %s tokens"
                     % (rec.get("thinking_tokens")
                        if rec.get("thinking_tokens") is not None
                        else THINKING_UNKNOWN))
    else:
        parts.append(THINKING_UNKNOWN)
    if rec.get("answer_tokens") is not None:
        parts.append("answer %s tokens" % rec["answer_tokens"])
    parts.append("decode %s" % sec(rec.get("decode_s")))
    return "time to a finished answer: %s (%s)" % (
        "%.2f s" % rec["total_s"], ", ".join(parts))


# ---------------------------------------------------------------------------
# Ranking: time to answer when measured, tok/s otherwise
# ---------------------------------------------------------------------------

RANK_TTA = "ranked by time to answer (measured)"
RANK_TPS = "ranked by tok/s; time to answer not measured"


def ranked(rows):
    """Rank result rows, labeling what ranked each row.

    Each row is a dict with a name plus either a measured tta_seconds
    (lower wins) or a tok_per_s (higher wins), or both. Rows with a
    measured time to answer are ranked by it and placed first, because
    that is the number people actually feel; the rest are ranked by
    tok/s and labeled as not having the measurement. Returns a new list,
    best first, each row carrying rank_label.
    """
    with_tta, without = [], []
    for row in rows:
        tta = row.get("tta_seconds")
        if isinstance(tta, (int, float)) and not isinstance(tta, bool) \
                and tta > 0:
            with_tta.append((True, row))
        else:
            without.append((False, row))
    with_tta.sort(key=lambda x: x[1]["tta_seconds"])
    without.sort(key=lambda x: -(x[1].get("tok_per_s") or 0.0))
    out = []
    for has_tta, row in with_tta + without:
        r = dict(row)
        r["rank_label"] = RANK_TTA if has_tta else RANK_TPS
        out.append(r)
    return out
