"""Output-identity check (build step 6).

Greedy token compare between a baseline run (same engine build, same model file, speculation off, greedy,
physical batch 1) and a candidate run, over a fixed prompt set. Pass = identical token ids on every prompt.
On a mismatch it reports the first divergent position and, if per-token top-2 log-probabilities were captured,
the margin there (near-tie flips from batched verify rounding show up as tiny margins).

A change with any mismatch is never described as "output unchanged"; it can only be offered with the label
"changes output".
"""
import hashlib
import json
import urllib.request

GREEDY = {"temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0, "seed": 1,
          "cache_prompt": False, "return_tokens": True, "stream": False}


def tokens_md5(tokens):
    return hashlib.md5(json.dumps(list(tokens)).encode()).hexdigest()


def first_divergence(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return None if len(a) == len(b) else n


def _validate_tokens(tokens, side, prompt_id=None):
    if prompt_id is None:
        label = ""
    else:
        label = "prompt %r " % (prompt_id,)
    if tokens is None:
        raise ValueError("cannot verify identity: %s%s has no token IDs" % (label, side))
    if isinstance(tokens, str) or not isinstance(tokens, list):
        raise ValueError("cannot verify identity: %s%s tokens must be a list of non-negative integers" % (label, side))
    if len(tokens) == 0:
        raise ValueError("cannot verify identity: %s%s has no token IDs" % (label, side))
    for token_id in tokens:
        if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
            raise ValueError("cannot verify identity: %s%s token ids must be non-negative integers" % (label, side))
    return tokens


def compare_one(base, cand, prompt_id=None):
    """base/cand: {"tokens": [...], "text": str, optional "top2": [[logp1, logp2], ...]}."""
    if base.get("tokens_missing"):
        _validate_tokens(None, "baseline", prompt_id)
    if cand.get("tokens_missing"):
        _validate_tokens(None, "candidate", prompt_id)
    base_tokens = _validate_tokens(base.get("tokens"), "baseline", prompt_id)
    cand_tokens = _validate_tokens(cand.get("tokens"), "candidate", prompt_id)

    i = first_divergence(base_tokens, cand_tokens)
    rec = {
        "identical": i is None,
        "tokens_md5_base": tokens_md5(base_tokens),
        "tokens_md5_cand": tokens_md5(cand_tokens),
        "text_md5_base": hashlib.md5(base.get("text", "").encode()).hexdigest(),
        "text_md5_cand": hashlib.md5(cand.get("text", "").encode()).hexdigest(),
        "generated_tokens_base": len(base_tokens),
        "generated_tokens_cand": len(cand_tokens),
    }
    if i is not None:
        rec["first_divergence"] = i
        rec["baseline_token"] = base_tokens[i] if i < len(base_tokens) else None
        rec["candidate_token"] = cand_tokens[i] if i < len(cand_tokens) else None
        if (isinstance(base.get("text"), str) or isinstance(cand.get("text"), str)) and base.get("text") != cand.get("text"):
            if isinstance(base.get("text"), str):
                rec["baseline_text_snippet"] = base.get("text")[:80]
            if isinstance(cand.get("text"), str):
                rec["candidate_text_snippet"] = cand.get("text")[:80]
        top2 = base.get("top2")
        if top2 and i < len(top2) and len(top2[i]) >= 2:
            rec["base_top2_margin"] = top2[i][0] - top2[i][1]
    if "text" in base and "text" in cand:
        rec["text_note"] = "decoded text matches" if base.get("text") == cand.get("text") else "decoded text differs"
    return rec


def compare(baseline, candidate):
    """baseline/candidate: {prompt_id: run}. Returns the report with an overall verdict and label."""
    per = {}
    for pid in sorted(baseline):
        if pid not in candidate:
            per[pid] = {"identical": False, "missing": True}
            continue
        per[pid] = compare_one(baseline[pid], candidate[pid], prompt_id=pid)
    ok = bool(per) and all(r["identical"] for r in per.values())
    return {"identical": ok, "label": "output unchanged" if ok else "changes output",
            "passed": sum(1 for r in per.values() if r["identical"]), "total": len(per), "per_prompt": per,
            "generated_tokens_base": sum(r.get("generated_tokens_base", 0) for r in per.values()),
            "generated_tokens_cand": sum(r.get("generated_tokens_cand", 0) for r in per.values())}


def collect(url, prompts, n_predict=128, extra=None, timeout=900):
    """Run each prompt greedily against a llama-server and capture tokens and top-2 log-probs."""
    out = {}
    for p in prompts:
        body = dict(GREEDY, prompt=p["prompt"], n_predict=n_predict, n_probs=2)
        if extra:
            body.update(extra)
        req = urllib.request.Request(url.rstrip("/") + "/completion", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            j = json.loads(r.read().decode())
        top2 = []
        for step in j.get("completion_probabilities") or []:
            probs = step.get("top_logprobs") or step.get("probs") or []
            vals = [x.get("logprob", x.get("prob")) for x in probs[:2]]
            if len(vals) == 2 and None not in vals:
                top2.append(vals)
        tokens = j.get("tokens")
        rec = {"tokens": tokens if isinstance(tokens, list) else [], "text": j.get("content", ""), "top2": top2}
        if not isinstance(tokens, list) or len(tokens) == 0:
            rec["tokens_missing"] = True
            rec["tokens"] = []
        out[p["id"]] = rec
    return out
