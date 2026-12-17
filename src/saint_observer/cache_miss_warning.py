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
