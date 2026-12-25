# SPDX-License-Identifier: MIT
"""Cache-miss warning for long prompts (item 32). REPORT-ONLY, EXPERIMENTAL, opt-in.

Warns BEFORE a request runs when a long prompt is likely to be re-processed from
scratch because the previous request replaced the server slot's cached prompt and
the server prompt cache (--cache-ram) cannot restore it.

Inputs available before the request runs:
  prompt tokens of this request (known after tokenizing, before prefill),
  prompt tokens of the previous request in the same slot,
  the server --cache-ram size in MiB, and a measured prompt tok/s.
It never uses this request's own cache_n or ttft.

Proxy: with one slot, the slot keeps the previous request's prompt. A long prompt
that continues the previous one is not modeled here; logs do not store prompt text,
so "previous request was a different, shorter prompt" stands in for "prefix does not
match". When --cache-ram is larger than 0 the server may restore an older prompt,
so the warning is withheld.

Two more rules (cliff misses, 2026-12-17), also checked before the request runs:
  ram-cache-evicted: --cache-ram is on but too small. A long prompt seen earlier in
    the session is sent again, and the saved prompts since then (estimated size per
    entry, ENTRY_BASE_MIB + ENTRY_PER_TOKEN_MIB x tokens) no longer fit, so the server
    has dropped it and must re-read it.
  cache-hit-baseline: the previous request was answered almost entirely from the
    cached prompt (few new tokens, many cached), so its time is a misleading baseline.
    A different prompt now needs its tokens read; estimated time is new tokens divided
    by the latest measured prompt tok/s of an uncached request, and the warning fires
    when that is at least twice the previous request's time to first token.
Both use only this request's prompt length and fields of requests that already finished.

Does not change cliff_warning.py or any detector default. Never triggers an action.
Run: python -m saint_observer.cache_miss_warning LOG.jsonl [--cache-ram MIB]
"""
import argparse
import json
import sys

from . import oslayer

LONG_PROMPT_TOKENS = 4096     # a prompt at least this long counts as long
DEFAULT_PROMPT_TPS = None     # no estimate unless a measured prompt tok/s is given
REPORT_LABEL = "report-only, experimental"
# Prompt-cache entry size estimate, measured from llama-server logs for the qwen4 test
# model (crexp logs: 213.2 MiB at about 500 tokens, 689.1 MiB at 13235 tokens).
# Model specific: other models need their own numbers.
ENTRY_BASE_MIB = 194.5
ENTRY_PER_TOKEN_MIB = 0.03736
HIT_NEW_MAX = 64          # previous request read at most this many new tokens
HIT_CACHE_MIN = 1024      # and took at least this many tokens from the cache
BASELINE_NEW_MIN = 128    # this request needs at least this many new tokens
BASELINE_FACTOR = 2.0     # same factor as cliff_warning.TTFT_JUMP_FACTOR
RULES = ("cache-miss", "ram-cache-evicted", "cache-hit-baseline")


def total_prompt_tokens(rec):
    """Prompt length in tokens: evaluated plus cached tokens, when both exist."""
    p = rec.get("prompt_n")
    c = rec.get("cache_n")
    if p is None:
        return None
    return p + (c or 0)


def predict(prompt_tokens, prev_prompt_tokens, cache_ram_mib=0,
            long_tokens=LONG_PROMPT_TOKENS, prompt_tps=DEFAULT_PROMPT_TPS):
    """Predict, before a request runs, whether a long prompt will be re-processed.

    Returns dict with warn (bool), reason, expected_delay_s (or None).
    """
    if prompt_tokens is None:
        return {"warn": False, "reason": "prompt length unknown", "expected_delay_s": None}
    if prompt_tokens < long_tokens:
        return {"warn": False, "reason": "prompt shorter than %d tokens" % long_tokens,
                "expected_delay_s": None}
    if prev_prompt_tokens is None:
        return {"warn": False, "reason": "no previous request in this slot",
                "expected_delay_s": None}
    if prev_prompt_tokens >= prompt_tokens:
        return {"warn": False, "reason": "previous prompt was not shorter; prefix may match",
                "expected_delay_s": None}
    if cache_ram_mib and cache_ram_mib > 0:
        return {"warn": False, "reason": "server prompt cache (--cache-ram %s) may restore it"
                % cache_ram_mib, "expected_delay_s": None}
    delay = (prompt_tokens / prompt_tps) if prompt_tps else None
    return {"warn": True,
            "reason": "long prompt after a different shorter prompt, prompt cache off",
            "expected_delay_s": delay}


def replay_session(records, cache_ram_mib=0, long_tokens=LONG_PROMPT_TOKENS,
                   prompt_tps=None):
    """Replay one session in order. Prediction for request i uses only request i's
    prompt length and request i-1's prompt length."""
    out = []
    prev_total = None
    tps = prompt_tps
    for i, rec in enumerate(records):
        total = total_prompt_tokens(rec)
        p = predict(total, prev_total, cache_ram_mib, long_tokens, tps)
        out.append({"index": i, "warn": p["warn"], "reason": p["reason"],
                    "expected_delay_s": p["expected_delay_s"], "prompt_tokens": total})
        if total is not None:
            prev_total = total
        # measured prompt speed of earlier requests only, for the delay estimate
        if prompt_tps is None and rec.get("pp_tps") and (rec.get("prompt_n") or 0) >= long_tokens \
                and not (rec.get("cache_n") or 0):
            tps = rec["pp_tps"]
    return out


def entry_mib(tokens, base_mib=ENTRY_BASE_MIB, per_token_mib=ENTRY_PER_TOKEN_MIB):
    """Estimated size in MiB of one saved prompt-cache entry."""
    return base_mib + per_token_mib * (tokens or 0)


def predict_baseline(prompt_tokens, prev, prompt_tps):
    """cache-hit-baseline rule. prev is the finished previous request (prompt_n,
    cache_n, ttft_s); prompt_tps is a measured tok/s of an earlier uncached request."""
    if prompt_tokens is None or not prev or not prompt_tps:
        return None
    pn, cn, ttft = prev.get("prompt_n"), prev.get("cache_n") or 0, prev.get("ttft_s")
    if pn is None or ttft is None or pn > HIT_NEW_MAX or cn < HIT_CACHE_MIN:
        return None
    prev_total = pn + cn
    if prompt_tokens == prev_total:
        return None
    new = prompt_tokens if prompt_tokens < prev_total else prompt_tokens - prev_total
    est = new / float(prompt_tps)
    if new >= BASELINE_NEW_MIN and est >= BASELINE_FACTOR * ttft:
        return {"warn": True, "rule": "cache-hit-baseline",
                "reason": "previous request came from the cache in %.2f s; about %d new tokens "
                          "need about %.2f s" % (ttft, new, est),
                "expected_delay_s": est}
    return None


def replay_session_rules(records, cache_ram_mib=0, long_tokens=LONG_PROMPT_TOKENS,
                         prompt_tps=None, rules=RULES):
    """Like replay_session, with every rule in rules. Each prediction has a rule
    field naming the rule that warned, or None."""
    base = replay_session(records, cache_ram_mib, long_tokens, prompt_tps)
    entries = {}   # prompt length -> estimated MiB, oldest first (LRU)
    seen = set()
    tps = None
    for i, rec in enumerate(records):
        p = base[i]
        p["rule"] = "cache-miss" if (p["warn"] and "cache-miss" in rules) else None
        if p["rule"] is None:
            p["warn"] = False
        total = p["prompt_tokens"]
        if (p["rule"] is None and "ram-cache-evicted" in rules and cache_ram_mib
                and cache_ram_mib > 0 and total is not None and total >= long_tokens
                and total in seen and total not in entries):
            p.update(warn=True, rule="ram-cache-evicted",
                     reason="this long prompt was sent before, but the saved prompts since then "
                            "do not fit in --cache-ram %s MiB, so it was likely dropped" % cache_ram_mib)
        if p["rule"] is None and "cache-hit-baseline" in rules and i > 0:
            b = predict_baseline(total, records[i - 1], tps)
            if b:
                p.update(b)
        # bookkeeping after the prediction: only finished requests feed later ones
        if total is not None:
            seen.add(total)
            if cache_ram_mib and cache_ram_mib > 0:
                entries.pop(total, None)
                entries[total] = entry_mib(total)
                while sum(entries.values()) > cache_ram_mib and len(entries) > 1:
                    entries.pop(next(iter(entries)))
        if (rec.get("cache_n") or 0) <= HIT_NEW_MAX and (rec.get("prompt_n") or 0) >= BASELINE_NEW_MIN                 and rec.get("pp_tps"):
            tps = prompt_tps or rec["pp_tps"]
    return base


def score_session(records, preds):
    """Score warnings against cliff_warning's episode definition (ttft at least 2x
    the previous request). Returns episodes, caught, missed, false_alarms, by_rule."""
    from . import cliff_warning
    flat = [{"ts": r.get("t"), "ttft_s": r.get("ttft_s")} for r in records]
    eps = set(i for i, _ in cliff_warning.ttft_episodes(flat))
    warned = set(p["index"] for p in preds if p["warn"])
    by_rule = {}
    for p in preds:
        if p["warn"]:
            d = by_rule.setdefault(p.get("rule") or "cache-miss", {"caught": 0, "false_alarms": 0})
            d["caught" if p["index"] in eps else "false_alarms"] += 1
    return {"episodes": len(eps), "caught": len(eps & warned), "missed": len(eps - warned),
            "false_alarms": len(warned - eps), "by_rule": by_rule}


def os_lines(sensor=None):
    sensor = sensor if sensor is not None else oslayer.detect()
    lines = [oslayer.detected_os_phrase(sensor)]
    if sensor.get("os") == "unknown":
        lines.append(oslayer.UNKNOWN_PHRASE)
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m saint_observer.cache_miss_warning",
                                 description="Cache-miss warning replay (%s)." % REPORT_LABEL)
    ap.add_argument("logfile")
    ap.add_argument("--cache-ram", type=float, default=None,
                    help="server --cache-ram in MiB; default: the arm recorded in the log, else 0")
    ap.add_argument("--long-tokens", type=int, default=LONG_PROMPT_TOKENS)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    sessions = {}
    with open(a.logfile, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            sessions.setdefault(rec.get("label", "session"), []).append(rec)
    result = {}
    for lab, recs in sessions.items():
        cr = a.cache_ram
        if cr is None:
            try:
                cr = float(recs[0].get("arm") or 0)
            except (TypeError, ValueError):
                cr = 0
        result[lab] = replay_session(recs, cr, a.long_tokens)
    if a.json:
        print(json.dumps(result, indent=1))
    else:
        print("cache-miss warning (%s): %d session(s)" % (REPORT_LABEL, len(result)))
        for lab, preds in result.items():
            w = [p for p in preds if p["warn"]]
            print("  %s: %d request(s), %d warning(s) before the request" % (lab, len(preds), len(w)))
        for line in os_lines():
            print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
